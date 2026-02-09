"""
ChiDFM Transformer Model
Based on DeFoG architecture:
- Maintains original LayerNorm + ReLU combination (proven stable configuration)
- CLG module uses Tanh activation to ensure odd symmetry for chirality control
"""

import math

import torch
import torch.nn as nn
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.linear import Linear
from torch.nn.modules.normalization import LayerNorm
from torch.nn import functional as F
from torch import Tensor

from src import utils
from flow_matching import flow_matching_utils
from models.layers import Xtoy, Etoy, masked_softmax


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm)
    
    Advantages over LayerNorm:
    - Removes mean centering, keeps only scaling
    - Reduces computation by ~10%
    - Standard choice for modern large models like LLaMA, Mistral, etc.
    
    Reference: https://arxiv.org/abs/1910.07467
    """
    def __init__(self, dim: int, eps: float = 1e-6, **kwargs):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))
    
    def forward(self, x: Tensor) -> Tensor:
        # RMS = sqrt(mean(x^2))
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.scale


class XESyTransformerLayer(nn.Module):
    """Transformer that updates node, edge, stereo and global features (XESy).
    
    This is the ChiDFM extension of XEyTransformerLayer with full stereo channel support.
    
    d_x: node features
    d_e: edge features
    ds : stereo features (0 to disable stereo channel)
    dy : global features
    n_head: the number of heads in the multi_head_attention
    
    Key design for S channel symmetry:
    - Uses Tanh activation (odd function) to preserve sign symmetry
    - Uses RMSNorm (no mean centering) to preserve symmetry
    - Uses scaled residual connections to reduce S channel influence
    """

    def __init__(
        self,
        dx: int,
        de: int,
        dy: int,
        n_head: int,
        ds: int = 0,  # Stereo hidden dimension, 0 to disable stereo channel
        dim_ffX: int = 2048,
        dim_ffE: int = 128,
        dim_ffy: int = 2048,
        dim_ffS: int = 64,  # FFN dimension for S channel
        stereo_residual_scale: float = 0.1,  # Scale for S channel residual (lower = less influence)
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        device=None,
        dtype=None,
    ) -> None:
        kw = {"device": device, "dtype": dtype}
        super().__init__()
        
        self.use_stereo = ds > 0
        self.ds = ds
        self.stereo_residual_scale = stereo_residual_scale

        self.self_attn = NodeEdgeBlock(
            dx, de, dy, n_head, ds=ds, 
            stereo_influence_scale=stereo_residual_scale,  # Pass scale to NodeEdgeBlock
            **kw
        )

        # X channel layers
        self.linX1 = Linear(dx, dim_ffX, **kw)
        self.linX2 = Linear(dim_ffX, dx, **kw)
        self.normX1 = LayerNorm(dx, eps=layer_norm_eps)
        self.normX2 = LayerNorm(dx, eps=layer_norm_eps)
        self.dropoutX1 = Dropout(dropout)
        self.dropoutX2 = Dropout(dropout)
        self.dropoutX3 = Dropout(dropout)

        # E channel layers
        self.linE1 = Linear(de, dim_ffE, **kw)
        self.linE2 = Linear(dim_ffE, de, **kw)
        self.normE1 = LayerNorm(de, eps=layer_norm_eps)
        self.normE2 = LayerNorm(de, eps=layer_norm_eps)
        self.dropoutE1 = Dropout(dropout)
        self.dropoutE2 = Dropout(dropout)
        self.dropoutE3 = Dropout(dropout)

        # y channel layers
        self.lin_y1 = Linear(dy, dim_ffy, **kw)
        self.lin_y2 = Linear(dim_ffy, dy, **kw)
        self.norm_y1 = LayerNorm(dy, eps=layer_norm_eps)
        self.norm_y2 = LayerNorm(dy, eps=layer_norm_eps)
        self.dropout_y1 = Dropout(dropout)
        self.dropout_y2 = Dropout(dropout)
        self.dropout_y3 = Dropout(dropout)

        # S channel layers (only when ds > 0)
        # Key: Use Tanh (odd function) and RMSNorm (no centering) for symmetry
        if self.use_stereo:
            self.linS1 = Linear(ds, dim_ffS, **kw)
            self.linS2 = Linear(dim_ffS, ds, **kw)
            # Use RMSNorm instead of LayerNorm to preserve sign symmetry
            self.normS1 = RMSNorm(ds, eps=layer_norm_eps)
            self.normS2 = RMSNorm(ds, eps=layer_norm_eps)
            self.dropoutS1 = Dropout(dropout)
            self.dropoutS2 = Dropout(dropout)
            self.dropoutS3 = Dropout(dropout)

        self.activation = F.relu
        self.activation_S = torch.tanh  # Odd function for S channel symmetry

    def forward(self, X: Tensor, E: Tensor, y: Tensor, node_mask: Tensor, S: Tensor = None):
        """Pass the input through the encoder layer.
        X: (bs, n, dx) - node features
        E: (bs, n, n, de) - edge features
        y: (bs, dy) - global features
        node_mask: (bs, n) - mask for the src keys per batch
        S: (bs, n, ds) - stereo features (optional, only when use_stereo=True)
        Output: newX, newE, new_y, [newS] with the same shape.
        """
        
        if self.use_stereo and S is not None:
            # Full XESy mode: S participates in attention and gets updated
            newX, newE, new_y, newS = self.self_attn(X, E, y, node_mask=node_mask, S=S)
            
            # S channel update with scaled residual (lower influence)
            newS_d = self.dropoutS1(newS)
            S = self.normS1(S + self.stereo_residual_scale * newS_d)
        else:
            # Original XEy mode
            newX, newE, new_y = self.self_attn(X, E, y, node_mask=node_mask, S=None)

        # X channel update
        newX_d = self.dropoutX1(newX)
        X = self.normX1(X + newX_d)

        # E channel update
        newE_d = self.dropoutE1(newE)
        E = self.normE1(E + newE_d)

        # y channel update
        new_y_d = self.dropout_y1(new_y)
        y = self.norm_y1(y + new_y_d)

        # FFN for X
        ff_outputX = self.linX2(self.dropoutX2(self.activation(self.linX1(X))))
        ff_outputX = self.dropoutX3(ff_outputX)
        X = self.normX2(X + ff_outputX)

        # FFN for E
        ff_outputE = self.linE2(self.dropoutE2(self.activation(self.linE1(E))))
        ff_outputE = self.dropoutE3(ff_outputE)
        E = self.normE2(E + ff_outputE)

        # FFN for y
        ff_output_y = self.lin_y2(self.dropout_y2(self.activation(self.lin_y1(y))))
        ff_output_y = self.dropout_y3(ff_output_y)
        y = self.norm_y2(y + ff_output_y)

        # FFN for S (if enabled) - use Tanh and scaled residual
        if self.use_stereo and S is not None:
            ff_outputS = self.linS2(self.dropoutS2(self.activation_S(self.linS1(S))))
            ff_outputS = self.dropoutS3(ff_outputS)
            S = self.normS2(S + self.stereo_residual_scale * ff_outputS)
            return X, E, y, S

        return X, E, y


# Alias for backward compatibility
XEyTransformerLayer = XESyTransformerLayer


class NodeEdgeBlock(nn.Module):
    """Self attention layer that also updates the representations on the edges.
    
    When ds > 0, also handles stereo features S with bidirectional coupling:
    - S influences X via FiLM modulation (S -> X)
    - S is updated from X aggregation (X -> S)
    
    S channel design for symmetry:
    - Uses Tanh activation (odd function)
    - Uses scaled FiLM modulation to reduce S influence
    - Linear layers in S path have no bias (or symmetric bias)
    """

    def __init__(self, dx, de, dy, n_head, ds=0, stereo_influence_scale=0.1, **kwargs):
        super().__init__()
        assert dx % n_head == 0, f"dx: {dx} -- nhead: {n_head}"
        self.dropout_attn = Dropout(0.1)
        self.dropout_X = Dropout(0.1)
        self.dropout_E = Dropout(0.1)

        self.dx = dx
        self.de = de
        self.dy = dy
        self.ds = ds
        self.use_stereo = ds > 0
        self.stereo_influence_scale = stereo_influence_scale  # Scale S's influence on X
        self.df = int(dx / n_head)
        self.n_head = n_head

        # Attention
        self.q = Linear(dx, dx)
        self.k = Linear(dx, dx)
        self.v = Linear(dx, dx)

        # FiLM E to X
        self.e_add = Linear(de, dx)
        self.e_mul = Linear(de, dx)

        # FiLM y to E
        self.y_e_mul = Linear(dy, dx)  # Warning: here it's dx and not de
        self.y_e_add = Linear(dy, dx)

        # FiLM y to X
        self.y_x_mul = Linear(dy, dx)
        self.y_x_add = Linear(dy, dx)

        # Process y
        self.y_y = Linear(dy, dy)
        self.x_y = Xtoy(dx, dy)
        self.e_y = Etoy(de, dy)

        # Output layers
        self.x_out = Linear(dx, dx)
        self.e_out = Linear(dx, de)
        self.y_out = nn.Sequential(nn.Linear(dy, dy), nn.ReLU(), nn.Linear(dy, dy))
        
        # S channel layers (only when ds > 0)
        # Design for symmetry: use Tanh, no bias in critical paths
        if self.use_stereo:
            # FiLM S to X: S influences X update (S -> X coupling)
            # Use bias=False for symmetric behavior when S flips sign
            self.s_x_mul = Linear(ds, dx, bias=False)
            self.s_x_add = Linear(ds, dx, bias=False)
            
            # FiLM S to attention: S influences attention weights
            self.s_attn_mul = Linear(ds, dx, bias=False)
            self.s_attn_add = Linear(ds, dx, bias=False)
            
            # Process S: aggregate from X (X -> S coupling)
            self.x_s = Xtoy(dx, ds)  # X aggregation to S
            self.s_s = Linear(ds, ds)
            # Use Tanh (odd function) for S output to preserve symmetry
            self.s_out = nn.Sequential(nn.Linear(ds, ds), nn.Tanh(), nn.Linear(ds, ds))
            
            # Initialize S->X weights to small values (reduce initial influence)
            self._init_stereo_weights()
    
    def _init_stereo_weights(self):
        """Initialize stereo channel weights to small values.
        
        This reduces the initial influence of S on X, allowing the model
        to first learn good topology before stereo affects things.
        """
        init_scale = 0.01
        
        # S -> X FiLM weights
        nn.init.normal_(self.s_x_mul.weight, mean=0.0, std=init_scale)
        nn.init.normal_(self.s_x_add.weight, mean=0.0, std=init_scale)
        
        # S -> attention weights  
        nn.init.normal_(self.s_attn_mul.weight, mean=0.0, std=init_scale)
        nn.init.normal_(self.s_attn_add.weight, mean=0.0, std=init_scale)

    def forward(self, X, E, y, node_mask, S=None):
        """
        :param X: bs, n, dx       node features
        :param E: bs, n, n, de    edge features
        :param y: bs, dy          global features
        :param node_mask: bs, n
        :param S: bs, n, ds       stereo features (optional)
        :return: newX, newE, new_y, [newS] with the same shape.
        """
        bs, n, _ = X.shape
        x_mask = node_mask.unsqueeze(-1)  # bs, n, 1
        e_mask1 = x_mask.unsqueeze(2)  # bs, n, 1, 1
        e_mask2 = x_mask.unsqueeze(1)  # bs, 1, n, 1

        # 1. Map X to keys and queries
        Q = self.q(X) * x_mask  # (bs, n, dx)
        K = self.k(X) * x_mask  # (bs, n, dx)
        flow_matching_utils.assert_correctly_masked(Q, x_mask)
        # 2. Reshape to (bs, n, n_head, df) with dx = n_head * df

        Q = Q.reshape((Q.size(0), Q.size(1), self.n_head, self.df))
        K = K.reshape((K.size(0), K.size(1), self.n_head, self.df))

        Q = Q.unsqueeze(2)  # (bs, 1, n, n_head, df)
        K = K.unsqueeze(1)  # (bs, n, 1, n head, df)

        # Compute unnormalized attentions. Y is (bs, n, n, n_head, df)
        Y = Q * K
        Y = Y / math.sqrt(Y.size(-1))

        flow_matching_utils.assert_correctly_masked(
            Y, (e_mask1 * e_mask2).unsqueeze(-1)
        )

        # Incorporate edge features to the self attention scores.
        E1 = self.e_mul(E) * e_mask1 * e_mask2  # bs, n, n, dx
        E1 = E1.reshape((E.size(0), E.size(1), E.size(2), self.n_head, self.df))
        E2 = self.e_add(E) * e_mask1 * e_mask2  # bs, n, n, dx
        E2 = E2.reshape((E.size(0), E.size(1), E.size(2), self.n_head, self.df))
        Y = Y * (E1 + 1) + E2  # (bs, n, n, n_head, df)
        
        # Incorporate S to attention scores (S -> attention coupling)
        # Uses stereo_influence_scale to reduce S's influence on attention
        if self.use_stereo and S is not None:
            # S influences attention: each node's S affects its attention pattern
            # S: (bs, n, ds) -> (bs, n, dx) -> (bs, n, 1, n_head, df)
            S_attn_mul = self.s_attn_mul(S) * x_mask  # bs, n, dx
            S_attn_add = self.s_attn_add(S) * x_mask  # bs, n, dx
            S_attn_mul = S_attn_mul.reshape((bs, n, self.n_head, self.df)).unsqueeze(2)
            S_attn_add = S_attn_add.reshape((bs, n, self.n_head, self.df)).unsqueeze(2)
            # Modulate attention with scaled influence: Y_ij is influenced by S_i
            # Scale down S's influence to preserve learned topology quality
            scale = self.stereo_influence_scale
            Y = Y * (scale * S_attn_mul + 1) + scale * S_attn_add

        # Incorporate y to E
        newE = Y.flatten(start_dim=3)  # bs, n, n, dx
        ye1 = self.y_e_add(y).unsqueeze(1).unsqueeze(1)  # bs, 1, 1, de
        ye2 = self.y_e_mul(y).unsqueeze(1).unsqueeze(1)
        newE = ye1 + (ye2 + 1) * newE

        # Output E
        newE = self.e_out(newE) * e_mask1 * e_mask2  # bs, n, n, de
        flow_matching_utils.assert_correctly_masked(newE, e_mask1 * e_mask2)

        # Compute attentions. attn is still (bs, n, n, n_head, df)
        softmax_mask = e_mask2.expand(-1, n, -1, self.n_head)  # bs, 1, n, 1
        attn = masked_softmax(Y, softmax_mask, dim=2)  # bs, n, n, n_head

        V = self.v(X) * x_mask  # bs, n, dx
        V = V.reshape((V.size(0), V.size(1), self.n_head, self.df))
        V = V.unsqueeze(1)  # (bs, 1, n, n_head, df)

        # Compute weighted values
        weighted_V = attn * V
        weighted_V = weighted_V.sum(dim=2)

        # Send output to input dim
        weighted_V = weighted_V.flatten(start_dim=2)  # bs, n, dx

        # Incorporate y to X
        yx1 = self.y_x_add(y).unsqueeze(1)
        yx2 = self.y_x_mul(y).unsqueeze(1)
        newX = yx1 + (yx2 + 1) * weighted_V
        
        # Incorporate S to X (S -> X coupling via FiLM)
        # Uses stereo_influence_scale to reduce S's influence on X
        if self.use_stereo and S is not None:
            sx1 = self.s_x_add(S)  # bs, n, dx
            sx2 = self.s_x_mul(S)  # bs, n, dx
            # Scale down S's influence to preserve learned topology quality
            scale = self.stereo_influence_scale
            newX = scale * sx1 + (scale * sx2 + 1) * newX

        # Output X
        newX = self.x_out(newX) * x_mask
        flow_matching_utils.assert_correctly_masked(newX, x_mask)

        # Process y based on X and E
        y = self.y_y(y)
        e_y = self.e_y(E)
        x_y = self.x_y(X)
        new_y = y + x_y + e_y
        new_y = self.y_out(new_y)  # bs, dy
        
        # Process S based on X (X -> S coupling)
        if self.use_stereo and S is not None:
            # Update S from X aggregation (node-level update, not global)
            x_s = self.x_s(X)  # bs, ds (global aggregation from X)
            x_s = x_s.unsqueeze(1).expand(-1, n, -1)  # bs, n, ds (broadcast to all nodes)
            s_s = self.s_s(S)  # bs, n, ds (self connection)
            newS = s_s + x_s
            newS = self.s_out(newS) * x_mask  # bs, n, ds
            return newX, newE, new_y, newS

        return newX, newE, new_y


class GraphTransformer(nn.Module):
    """
    n_layers : int -- number of layers
    dims : dict -- contains dimensions for each feature type
    
    Supports two stereo modes:
    1. use_stereo_channel=True: Full XEyS Transformer with S as independent channel
       - S_t participates in attention computation
       - S has its own update pathway in each layer
       - Recommended for chiral molecular generation
    
    2. use_stereo_channel=False (legacy): S only predicted from X_hidden at output
       - Can use CLG or ChiralStereoHead for stereo prediction
       - S_t does not influence Transformer computation
    """

    def __init__(
        self,
        n_layers: int,
        input_dims: dict,
        hidden_mlp_dims: dict,
        hidden_dims: dict,
        output_dims: dict,
        act_fn_in: nn.ReLU(),
        act_fn_out: nn.ReLU(),
        use_clg: bool = False,
        clg_config: dict = None,
        use_feedback: bool = False,  # Legacy: whether to enable legacy bidirectional coupling
        use_stereo_channel: bool = False,  # NEW: whether to enable full S channel (XEyS Transformer)
        use_chiral_head: bool = False,  # Whether to use ChiralStereoHead (architectural-level odd symmetry)
        chiral_head_config: dict = None,  # ChiralStereoHead configuration
        stereo_influence_scale: float = 0.1,  # Scale for S channel influence on X (lower = less influence)
    ):
        super().__init__()
        self.n_layers = n_layers
        self.out_dim_X = output_dims["X"]
        self.out_dim_E = output_dims["E"]
        self.out_dim_y = output_dims["y"]
        self.out_dim_S = output_dims.get("S", 0)  # Stereo dimension (0 if not chiral)
        self.use_feedback = use_feedback  # Legacy feedback switch
        self.use_stereo_channel = use_stereo_channel and self.out_dim_S > 0  # Full S channel
        self.use_chiral_head = use_chiral_head  # Whether to use ChiralStereoHead
        
        # S channel hidden dimension (only when use_stereo_channel=True)
        self.hidden_dim_S = hidden_dims.get("ds", 32) if self.use_stereo_channel else 0
        
        # CLG module (Phase B)
        # CLG and use_stereo_channel can coexist
        self.use_clg = use_clg and self.out_dim_S > 0
        self.clg_module = None
        if self.use_clg:
            from models.clg_module import CLGModule
            clg_config = clg_config or {}
            self.clg_module = CLGModule(
                hidden_dim=hidden_dims["dx"],
                z_dim=clg_config.get("z_dim", 4),
                z_embed_dim=clg_config.get("z_embed_dim", 32),
                clg_hidden_dim=clg_config.get("clg_hidden_dim", 128),
                time_embed_dim=clg_config.get("time_embed_dim", 32),
                cond_embed_dim=clg_config.get("cond_embed_dim", 128),
                raw_cond_dim=clg_config.get("raw_cond_dim", 128),
                num_stereo_classes=self.out_dim_S,
                use_feedback=use_feedback,
                feedback_scale=clg_config.get("feedback_scale", 0.1),
                stereo_scale=clg_config.get("stereo_scale", 5.0),
            )
        
        # Legacy: Stereo embedding for old bidirectional coupling (use_feedback=True)
        self.stereo_embed_dim = 0
        self.stereo_embed = None
        if use_feedback and self.out_dim_S > 0 and not self.use_stereo_channel:
            self.stereo_embed_dim = hidden_dims.get("stereo_embed_dim", 32)
            self.stereo_embed = nn.Sequential(
                nn.Linear(self.out_dim_S, self.stereo_embed_dim),
                nn.Tanh(),
            )
            input_x_dim = input_dims["X"] + self.stereo_embed_dim
        else:
            input_x_dim = input_dims["X"]

        # Input embedding layers
        self.mlp_in_X = nn.Sequential(
            nn.Linear(input_x_dim, hidden_mlp_dims["X"]),
            act_fn_in,
            nn.Linear(hidden_mlp_dims["X"], hidden_dims["dx"]),
            act_fn_in,
        )

        self.mlp_in_E = nn.Sequential(
            nn.Linear(input_dims["E"], hidden_mlp_dims["E"]),
            act_fn_in,
            nn.Linear(hidden_mlp_dims["E"], hidden_dims["de"]),
            act_fn_in,
        )

        self.mlp_in_y = nn.Sequential(
            nn.Linear(input_dims["y"] + 64, hidden_mlp_dims["y"]),
            act_fn_in,
            nn.Linear(hidden_mlp_dims["y"], hidden_dims["dy"]),
            act_fn_in,
        )
        
        # NEW: S channel input embedding (only when use_stereo_channel=True)
        self.mlp_in_S = None
        if self.use_stereo_channel:
            self.mlp_in_S = nn.Sequential(
                nn.Linear(self.out_dim_S, hidden_mlp_dims.get("S", 64)),
                act_fn_in,
                nn.Linear(hidden_mlp_dims.get("S", 64), self.hidden_dim_S),
                act_fn_in,
            )

        # Transformer layers with optional S channel (XESy = X, E, S, y)
        self.stereo_influence_scale = stereo_influence_scale
        self.tf_layers = nn.ModuleList(
            [
                XESyTransformerLayer(
                    dx=hidden_dims["dx"],
                    de=hidden_dims["de"],
                    dy=hidden_dims["dy"],
                    n_head=hidden_dims["n_head"],
                    ds=self.hidden_dim_S,  # 0 if not using stereo channel
                    dim_ffX=hidden_dims["dim_ffX"],
                    dim_ffE=hidden_dims["dim_ffE"],
                    dim_ffS=hidden_dims.get("dim_ffS", 64),
                    stereo_residual_scale=stereo_influence_scale,  # Controls S channel residual weight
                )
                for i in range(n_layers)
            ]
        )

        self.mlp_out_X = nn.Sequential(
            nn.Linear(hidden_dims["dx"], hidden_mlp_dims["X"]),
            act_fn_out,
            nn.Linear(hidden_mlp_dims["X"], output_dims["X"]),
        )

        self.mlp_out_E = nn.Sequential(
            nn.Linear(hidden_dims["de"], hidden_mlp_dims["E"]),
            act_fn_out,
            nn.Linear(hidden_mlp_dims["E"], output_dims["E"]),
        )

        self.mlp_out_y = nn.Sequential(
            nn.Linear(hidden_dims["dy"], hidden_mlp_dims["y"]),
            act_fn_out,
            nn.Linear(hidden_mlp_dims["y"], output_dims["y"]),
        )
        
        # Stereo head (only if chiral dataset)
        # Two modes:
        # 1. use_chiral_head=True: uses ChiralStereoHead (architectural-level odd symmetry)
        # 2. use_chiral_head=False: uses original mlp_out_S + CLG stereo_bias
        self.chiral_stereo_head = None
        if self.out_dim_S > 0:
            if use_chiral_head:
                # New architecture: ChiralStereoHead
                # Guarantees P(R|c) = P(S|-c) at the architectural level
                from models.chiral_stereo_head import ChiralStereoHead
                chiral_head_config = chiral_head_config or {}
                self.chiral_stereo_head = ChiralStereoHead(
                    hidden_dim=hidden_dims["dx"],
                    cond_dim=chiral_head_config.get("cond_dim", 128),  # Condition dimension
                    inner_dim=chiral_head_config.get("inner_dim", 64),
                    num_stereo_classes=self.out_dim_S,
                    # Ablation experiment config (all disabled by default, backward compatible)
                    ablation_no_odd=chiral_head_config.get("ablation_no_odd", False),
                    ablation_no_tanh=chiral_head_config.get("ablation_no_tanh", False),
                    ablation_no_gamma=chiral_head_config.get("ablation_no_gamma", False),
                    ablation_standard_mlp=chiral_head_config.get("ablation_standard_mlp", False),
                )
                self.mlp_out_S = None  # Do not use legacy mlp_out_S
            else:
                # Legacy architecture: mlp_out_S + CLG stereo_bias
                self.mlp_out_S = nn.Sequential(
                    nn.Linear(hidden_dims["dx"], hidden_mlp_dims["X"]),
                    nn.Tanh(),  # Use Tanh to preserve sign symmetry
                    nn.Linear(hidden_mlp_dims["X"], self.out_dim_S),
                )
        else:
            self.mlp_out_S = None

    def forward(self, X, E, y, node_mask, z_chiral=None, t=None, X_input=None, E_input=None, cond=None, S_t=None):
        """
        Forward pass with optional stereo channel (XEyS Transformer).
        
        Args:
            X: Node features (bs, n, dx)
            E: Edge features (bs, n, n, de)
            y: Global features including time (bs, dy+1)
            node_mask: Node mask (bs, n)
            z_chiral: Chiral latent variable for CLG (bs, n, z_dim), optional
            t: Time for CLG (bs,), optional. If None, extracted from y[:, -1]
            X_input: Original X for mask computation (bs, n, num_atom_types), optional
            E_input: Original E for mask computation (bs, n, n, num_edge_types), optional
            cond: Condition vector for CLG/ChiralStereoHead (bs, cond_dim), optional
            S_t: Current stereo state (bs, n, num_stereo), optional
                 - When use_stereo_channel=True: S participates as independent channel in Transformer
                 - When use_feedback=True (legacy): S is embedded and concatenated to X input
        """
        bs, n = X.shape[0], X.shape[1]

        diag_mask = torch.eye(n)
        diag_mask = ~diag_mask.type_as(E).bool()
        diag_mask = diag_mask.unsqueeze(0).unsqueeze(-1).expand(bs, -1, -1, -1)

        X_to_out = X[..., : self.out_dim_X]
        E_to_out = E[..., : self.out_dim_E]
        y_to_out = y[..., : self.out_dim_y]

        new_E = self.mlp_in_E(E)
        new_E = (new_E + new_E.transpose(1, 2)) / 2

        # encode time steps additionally
        t_from_y = y[:, -1]
        time_emb = timestep_embedding(t_from_y.unsqueeze(-1), 64)
        y = torch.hstack([y, time_emb])

        # ========================================
        # MODE 1: Full XEyS Transformer (use_stereo_channel=True)
        # S participates as independent channel with bidirectional coupling
        # ========================================
        if self.use_stereo_channel and self.mlp_in_S is not None:
            # Embed S_t into hidden dimension
            if S_t is not None:
                S_hidden = self.mlp_in_S(S_t.float())
                # Apply node mask
                x_mask = node_mask.unsqueeze(-1)
                S_hidden = S_hidden * x_mask
            else:
                # Initialize with zeros if S_t not provided (e.g., initial sampling step)
                S_hidden = torch.zeros(bs, n, self.hidden_dim_S, device=X.device)
            
            # Input embeddings
            after_in = utils.PlaceHolder(
                X=self.mlp_in_X(X), E=new_E, y=self.mlp_in_y(y)
            ).mask(node_mask)
            X_hidden, E, y = after_in.X, after_in.E, after_in.y
            
            # XEyS Transformer layers: S participates in each layer
            for layer in self.tf_layers:
                result = layer(X_hidden, E, y, node_mask, S=S_hidden)
                if len(result) == 4:
                    X_hidden, E, y, S_hidden = result
                else:
                    X_hidden, E, y = result
            
            # Output layers
            X_out = self.mlp_out_X(X_hidden)
            E = self.mlp_out_E(E)
            y = self.mlp_out_y(y)
            
            X_out = X_out + X_to_out
            E = (E + E_to_out) * diag_mask
            y = y + y_to_out
            E = 1 / 2 * (E + torch.transpose(E, 1, 2))
            
            # ========================================
            # CLG for MODE 1: compute stereo_bias
            # Only used during unconditional generation to learn the R:S imbalance distribution in the dataset
            # Conditional generation uses ChiralStereoHead's odd symmetry design
            # ========================================
            stereo_bias = None
            feedback_feat = None
            
            # Determine whether this is unconditional generation (cond is None or all zeros)
            is_unconditional = (cond is None) or (cond.abs().sum() < 1e-6)
            
            if is_unconditional and self.use_clg and self.clg_module is not None:
                if t is None:
                    t = t_from_y
                
                if z_chiral is None:
                    z_dim = self.clg_module.z_dim
                    z_chiral = torch.zeros(bs, n, z_dim, device=X_hidden.device)
                
                if X_input is not None and E_input is not None:
                    from models.clg_module import compute_potential_chiral_mask
                    chiral_mask = compute_potential_chiral_mask(X_input, E_input, node_mask)
                else:
                    chiral_mask = node_mask.float()
                
                stereo_bias, feedback_feat = self.clg_module(X_hidden, z_chiral, t, chiral_mask, cond=cond)
            
            # Stereo output: use ChiralStereoHead if available, otherwise mlp_out_S
            S = None
            if self.chiral_stereo_head is not None:
                # ChiralStereoHead: uses odd symmetry design for conditional generation
                X_hidden_for_stereo = X_hidden
                if self.use_feedback and feedback_feat is not None:
                    X_hidden_for_stereo = X_hidden + feedback_feat
                S = self.chiral_stereo_head(X_hidden_for_stereo, cond=cond, node_mask=node_mask)
            elif self.mlp_out_S is not None:
                # mlp_out_S: applies CLG stereo_bias during unconditional generation
                S = self.mlp_out_S(X_hidden)
                if stereo_bias is not None:
                    S = S + stereo_bias  # Only applied during unconditional generation
            
            return utils.PlaceHolder(X=X_out, E=E, y=y, S=S).mask(node_mask)

        # ========================================
        # MODE 2: Legacy XEy Transformer (use_stereo_channel=False)
        # S is predicted from X_hidden at output layer only
        # ========================================
        
        # Legacy: legacy bidirectional coupling (use_feedback=True)
        X_input_features = X
        if self.use_feedback and self.stereo_embed is not None:
            if S_t is not None:
                stereo_emb = self.stereo_embed(S_t.float())
            else:
                stereo_emb = torch.zeros(bs, n, self.stereo_embed_dim, device=X.device)
            X_input_features = torch.cat([X, stereo_emb], dim=-1)

        after_in = utils.PlaceHolder(
            X=self.mlp_in_X(X_input_features), E=new_E, y=self.mlp_in_y(y)
        ).mask(node_mask)
        X_hidden, E, y = after_in.X, after_in.E, after_in.y

        # XEy Transformer layers (no S channel)
        for layer in self.tf_layers:
            X_hidden, E, y = layer(X_hidden, E, y, node_mask)

        # Legacy CLG: compute stereo bias and feedback
        # Only used during unconditional generation to learn the R:S imbalance distribution in the dataset
        stereo_bias = None
        feedback_feat = None
        
        # Determine whether this is unconditional generation (cond is None or all zeros)
        is_unconditional = (cond is None) or (cond.abs().sum() < 1e-6)
        
        if is_unconditional and self.use_clg and self.clg_module is not None:
            if t is None:
                t = t_from_y
            
            if z_chiral is None:
                z_dim = self.clg_module.z_dim
                z_chiral = torch.zeros(bs, n, z_dim, device=X_hidden.device)
            
            if X_input is not None and E_input is not None:
                from models.clg_module import compute_potential_chiral_mask
                chiral_mask = compute_potential_chiral_mask(X_input, E_input, node_mask)
            else:
                chiral_mask = node_mask.float()
            
            stereo_bias, feedback_feat = self.clg_module(X_hidden, z_chiral, t, chiral_mask, cond=cond)
        
        # Legacy feedback: update X_hidden
        X_hidden_updated = X_hidden
        if self.use_feedback and feedback_feat is not None:
            X_hidden_updated = X_hidden + feedback_feat

        # Output layers
        X_out = self.mlp_out_X(X_hidden_updated)
        E = self.mlp_out_E(E)
        y = self.mlp_out_y(y)

        X_out = X_out + X_to_out
        E = (E + E_to_out) * diag_mask
        y = y + y_to_out
        E = 1 / 2 * (E + torch.transpose(E, 1, 2))

        # Stereo prediction
        S = None
        if self.chiral_stereo_head is not None:
            S = self.chiral_stereo_head(X_hidden_updated, cond=cond, node_mask=node_mask)
        elif self.mlp_out_S is not None:
            S = self.mlp_out_S(X_hidden_updated)
            if stereo_bias is not None:
                S = S + stereo_bias

        return utils.PlaceHolder(X=X_out, E=E, y=y, S=S).mask(node_mask)


def timestep_embedding(timesteps, dim, max_period=10000):
    """
    Create sinusoidal timestep embeddings.
    :param timesteps: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32)
        / half
    ).to(device=timesteps.device)
    args = timesteps.float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)

    # import pdb; pdb.set_trace()
    return embedding
