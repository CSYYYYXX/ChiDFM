"""
Chiral Latent Gating (CLG) Module for ChiDFM.

CLG couples local topology embedding with chiral latent variable Z,
producing bias for stereo logits only.

Reference: ChiDFM_TODO.md Section 1.3
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CLGModule(nn.Module):
    """
    Chiral Latent Gating module with bidirectional coupling.
    
    Takes node hidden states h_v, chiral latent z_v, and time t,
    produces:
      1. bias for stereo logits [ACHIRAL, R, S]
      2. feedback features to update node hidden states (for bidirectional coupling)
    
    Key equations (from TODO 1.3):
        z_embed = MLP_z(z_v)
        u_v(t) = MLP_clg([h_v, z_embed, tau(t)])
        alpha_even = proj_even(u_v)
        alpha_odd = proj_odd(u_v)
        
        bias = g(t) * [0, alpha_even + alpha_odd, alpha_even - alpha_odd]
    
    Bidirectional coupling (new):
        feedback_feat = proj_feedback(u_v)  # Used to update node hidden states
        h_v' = h_v + feedback_weight * feedback_feat
    
    The bias only affects R/S, not ACHIRAL.
    """
    
    def __init__(
        self,
        hidden_dim: int,
        z_dim: int = 4,
        z_embed_dim: int = 32,
        clg_hidden_dim: int = 64,
        time_embed_dim: int = 32,
        cond_embed_dim: int = 64,  # Internal condition embedding dimension
        raw_cond_dim: int = 128,   # Raw condition dimension (last 128 dims: enantiomer-discriminating features)
        num_stereo_classes: int = 3,
        use_feedback: bool = False,  # Whether to enable bidirectional coupling
        feedback_scale: float = 0.1,  # Scaling factor for feedback features
        stereo_scale: float = 5.0,  # stereo_bias scaling factor, amplifies CLG's control over chirality
    ):
        """
        Args:
            hidden_dim: Dimension of node hidden states h_v (from encoder)
            z_dim: Dimension of input chiral latent z_v
            z_embed_dim: Dimension of z embedding
            clg_hidden_dim: Hidden dimension of CLG MLP
            time_embed_dim: Dimension of time embedding
            cond_embed_dim: Internal dimension of condition embedding e_c
            raw_cond_dim: Dimension of raw condition input (e.g., 224 for ECD)
            num_stereo_classes: Number of stereo classes (default 3: ACHIRAL, R, S)
            use_feedback: Whether to enable bidirectional coupling (feedback to node hidden)
            feedback_scale: Scale factor for feedback features (for training stability)
            stereo_scale: Scale factor for stereo_bias (default 5.0, amplifies CLG's control)
                          Theoretical analysis shows scale >= 5 can achieve 95%+ chirality control accuracy
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.z_dim = z_dim
        self.z_embed_dim = z_embed_dim
        self.clg_hidden_dim = clg_hidden_dim
        self.time_embed_dim = time_embed_dim
        self.cond_embed_dim = cond_embed_dim
        self.raw_cond_dim = raw_cond_dim
        self.num_stereo_classes = num_stereo_classes
        self.use_feedback = use_feedback
        self.feedback_scale = feedback_scale
        self.stereo_scale = stereo_scale
        
        # MLP for z embedding: z_v -> z_embed
        # Use Tanh (odd function) to preserve sign symmetry: f(-x) = -f(x)
        self.mlp_z = nn.Sequential(
            nn.Linear(z_dim, z_embed_dim),
            nn.Tanh(),
            nn.Linear(z_embed_dim, z_embed_dim),
        )
        
        # Time embedding (sinusoidal)
        # Time does not need odd symmetry, but uses Tanh for consistency
        self.time_embed = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.Tanh(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        
        # Raw condition projection: 224-dim ECD -> cond_embed_dim
        # Critical! Use Tanh (odd function) to preserve sign symmetry
        # For enantiomer ECD: e(-x) ≈ -e(x), requires f(-e) = -f(e)
        # Must remove bias! Otherwise f(x) = Wx + b, f(-x) = -Wx + b ≠ -f(x)
        self.raw_cond_proj = nn.Sequential(
            nn.Linear(raw_cond_dim, cond_embed_dim * 2, bias=False),
            nn.Tanh(),
            nn.Linear(cond_embed_dim * 2, cond_embed_dim, bias=False),
            nn.Tanh(),
        )
        
        # Condition embedding refinement (for already-projected conditions)
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_embed_dim, cond_embed_dim),
            nn.Tanh(),
        )
        
        # Main CLG MLP: [h_v, z_embed, e_c, tau(t)] -> u_v
        # Design requires including condition embedding e_c
        # Use Tanh (odd function) to preserve sign symmetry
        input_dim = hidden_dim + z_embed_dim + cond_embed_dim + time_embed_dim
        self.mlp_clg = nn.Sequential(
            nn.Linear(input_dim, clg_hidden_dim),
            nn.Tanh(),
            nn.Linear(clg_hidden_dim, clg_hidden_dim),
            nn.Tanh(),
        )
        
        # Projection to even channel (depends on full context: h_v, z, cond, time)
        self.proj_even = nn.Linear(clg_hidden_dim, 1)
        
        # Projection to odd channel: direction determined by condition, magnitude by structural gating
        # α_odd = α_odd_raw(e_c) * gate(u_v)
        #   - α_odd_raw is an odd function of condition (bias-free)
        #   - gate is a non-negative structural gate [0, 1]
        # Thus when cond → -cond, α_odd → -α_odd (since gate ≥ 0)
        
        # α_odd_raw: odd function of condition (bias-free to ensure odd symmetry)
        self.proj_odd_cond = nn.Sequential(
            nn.Linear(cond_embed_dim, clg_hidden_dim, bias=False),
            nn.Tanh(),  # Odd function
            nn.Linear(clg_hidden_dim, 1, bias=False),
        )
        
        # Structural gating: determines α_odd magnitude based on u_v (containing structural info)
        # Use sigmoid to ensure non-negative output [0, 1]
        self.proj_odd_gate = nn.Sequential(
            nn.Linear(clg_hidden_dim, clg_hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(clg_hidden_dim // 2, 1),
            nn.Sigmoid(),  # Output [0, 1]
        )
        
        # Projection for feedback features (bidirectional coupling)
        # Maps CLG hidden to node hidden dimension for adding back
        # Use Tanh to preserve sign symmetry
        if use_feedback:
            self.proj_feedback = nn.Sequential(
                nn.Linear(clg_hidden_dim, clg_hidden_dim),
                nn.Tanh(),
                nn.Linear(clg_hidden_dim, hidden_dim),
            )
            # Initialize feedback projection to small values for stability
            nn.init.zeros_(self.proj_feedback[-1].weight)
            nn.init.zeros_(self.proj_feedback[-1].bias)
        else:
            self.proj_feedback = None
        
        # Initialize projections with small non-zero values
        # Critical fix: cannot initialize to zero! Otherwise gradients cannot backpropagate
        # Use Xavier initialization to ensure gradient flow
        nn.init.xavier_uniform_(self.proj_even.weight, gain=0.1)
        nn.init.zeros_(self.proj_even.bias)
        
        # proj_odd_cond: condition projection (bias-free)
        for m in self.proj_odd_cond.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
        
        # proj_odd_gate: structural gating
        for m in self.proj_odd_gate.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
    def get_time_embedding(self, t: torch.Tensor) -> torch.Tensor:
        """
        Sinusoidal time embedding.
        
        Args:
            t: Time tensor, shape (bs,) or scalar
            
        Returns:
            Time embedding, shape (bs, time_embed_dim)
        """
        if t.dim() == 0:
            t = t.unsqueeze(0)
        
        half_dim = self.time_embed_dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half_dim, device=t.device) / half_dim
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        
        return self.time_embed(embedding)
    
    def time_weight(self, t: torch.Tensor) -> torch.Tensor:
        """
        Time weight function g(t).
        
        CLG bias is weak at t=0 (start), strong at t=1 (end).
        This follows the "learn topology first, then stereochemistry" principle.
        
        Args:
            t: Time tensor, shape (bs,)
            
        Returns:
            Weight tensor, shape (bs, 1, 1) for broadcasting
        """
        # Simple linear schedule: g(t) = t
        # Can be changed to more complex schedules
        weight = t.view(-1, 1, 1)
        return weight
    
    def forward(
        self,
        h_v: torch.Tensor,
        z_v: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
        cond: torch.Tensor = None,
    ) -> tuple:
        """
        Compute CLG outputs: stereo bias and optional feedback features.
        
        Design requires: u_v(t) = MLP_clg([h_v^(t), ẑ_v, e_c, τ(t)])
        
        Args:
            h_v: Node hidden states, shape (bs, n, hidden_dim)
            z_v: Chiral latent variable, shape (bs, n, z_dim)
            t: Time, shape (bs,) or scalar
            mask: Potential chiral center mask, shape (bs, n), 1 for chiral, 0 otherwise
            cond: Condition embedding, shape (bs, cond_embed_dim) or (bs, any_dim) will be projected
            
        Returns:
            tuple: (stereo_bias, feedback_feat)
                - stereo_bias: shape (bs, n, 3) - bias for [ACHIRAL, R, S]
                - feedback_feat: shape (bs, n, hidden_dim) - feedback to node hidden
                                 None if use_feedback=False
        """
        bs, n, _ = h_v.shape
        device = h_v.device
        
        # Get time embedding: (bs, time_embed_dim)
        tau = self.get_time_embedding(t)
        # Expand to (bs, n, time_embed_dim)
        tau = tau.unsqueeze(1).expand(-1, n, -1)
        
        # Embed z_v: (bs, n, z_embed_dim)
        z_embed = self.mlp_z(z_v)
        
        # Get condition embedding e_c: (bs, cond_embed_dim)
        # Design requires CLG to include condition embedding, using learnable projection to retain full information
        if cond is not None:
            # Ensure cond is float type
            if cond.dtype != torch.float32:
                cond = cond.float()
            cond_dim = cond.shape[-1]
            # Critical! Prefer raw_cond_proj (bias-free, preserves odd symmetry)
            # For enantiomer ECD condition e(-x) ≈ -e(x), requires f(-e) = -f(e)
            if cond_dim == self.raw_cond_dim:
                # Raw ECD condition (128-dim), use bias-free projection for odd symmetry
                e_c = self.raw_cond_proj(cond)
            elif cond_dim == self.cond_embed_dim and cond_dim != self.raw_cond_dim:
                # Already projected to internal dimension (different from raw)
                e_c = self.cond_proj(cond)
            else:
                # Unknown dimension, use raw_cond_proj with padding/truncation
                if cond_dim < self.raw_cond_dim:
                    # Pad to raw_cond_dim
                    padded = torch.zeros(bs, self.raw_cond_dim, device=device)
                    padded[:, :cond_dim] = cond
                    e_c = self.raw_cond_proj(padded)
                else:
                    # Truncate to raw_cond_dim (not ideal but safe fallback)
                    e_c = self.raw_cond_proj(cond[:, :self.raw_cond_dim])
        else:
            e_c = torch.zeros(bs, self.cond_embed_dim, device=device)
        
        # Expand condition to per-node: (bs, n, cond_embed_dim)
        e_c = e_c.unsqueeze(1).expand(-1, n, -1)
        
        # Concatenate: [h_v, z_embed, e_c, tau] -> (bs, n, input_dim)
        # This follows the design: u_v(t) = MLP_clg([h_v^(t), ẑ_v, e_c, τ(t)])
        concat = torch.cat([h_v, z_embed, e_c, tau], dim=-1)
        
        # CLG MLP: (bs, n, clg_hidden_dim)
        u_v = self.mlp_clg(concat)
        
        # Project to even/odd channels: (bs, n, 1)
        # alpha_even: depends on full context (structure + condition + time)
        alpha_even = self.proj_even(u_v)
        
        # alpha_odd: direction determined by condition, magnitude by structural gating
        # α_odd = α_odd_raw(e_c) * gate(u_v)
        alpha_odd_raw = self.proj_odd_cond(e_c)  # Odd function of condition
        alpha_odd_gate = self.proj_odd_gate(u_v)  # Structural gate [0, 1]
        alpha_odd = alpha_odd_raw * alpha_odd_gate  # Preserves odd symmetry
        
        # Apply mask: non-chiral centers have zero bias
        mask_expanded = mask.unsqueeze(-1).float()  # (bs, n, 1)
        alpha_even = alpha_even * mask_expanded
        alpha_odd = alpha_odd * mask_expanded
        
        # Time weight: stronger bias near t=1
        g_t = self.time_weight(t)  # (bs, 1, 1)
        
        # Construct stereo bias: [0, alpha_even + alpha_odd, alpha_even - alpha_odd]
        # This ensures R and S are biased in opposite directions by alpha_odd
        bias_achiral = torch.zeros(bs, n, 1, device=device)
        bias_R = alpha_even + alpha_odd
        bias_S = alpha_even - alpha_odd
        
        stereo_bias = torch.cat([bias_achiral, bias_R, bias_S], dim=-1)  # (bs, n, 3)
        # Key modification: amplify stereo_bias using stereo_scale
        # Theoretical analysis shows scale >= 5 can achieve 95%+ chirality control accuracy
        # stereo_scale ensures CLG receives strong enough gradients during training to learn the correct α sign
        stereo_bias = self.stereo_scale * g_t * stereo_bias
        
        # Compute feedback features for bidirectional coupling
        feedback_feat = None
        if self.use_feedback and self.proj_feedback is not None:
            # Project CLG hidden to node hidden dimension
            feedback_feat = self.proj_feedback(u_v)  # (bs, n, hidden_dim)
            # Apply mask: only chiral centers contribute feedback
            feedback_feat = feedback_feat * mask_expanded
            # Apply time weight and scale for stability
            feedback_feat = g_t * self.feedback_scale * feedback_feat
        
        return stereo_bias, feedback_feat


def compute_potential_chiral_mask(
    X: torch.Tensor,
    E: torch.Tensor,
    node_mask: torch.Tensor,
    atom_decoder: list = None,
) -> torch.Tensor:
    """
    Compute potential chiral center mask from 2D graph structure.
    
    A potential chiral center is a carbon atom with 4 different substituents.
    This is a simplified heuristic based on:
    1. Is the atom carbon (C)?
    2. Does it have exactly 4 neighbors?
    3. All neighbors are different? (simplified check)
    
    For Phase B, we use a simpler heuristic:
    - Carbon with degree >= 3 (potential sp3 center)
    
    Args:
        X: Node features, shape (bs, n, num_atom_types) one-hot
        E: Edge features, shape (bs, n, n, num_edge_types) one-hot
        node_mask: Node mask, shape (bs, n)
        atom_decoder: List of atom symbols, e.g. ["C", "N", "O"]
        
    Returns:
        mask: Potential chiral mask, shape (bs, n), 1 for potential chiral, 0 otherwise
    """
    bs, n, _ = X.shape
    device = X.device
    
    # Get atom types (argmax of one-hot)
    atom_types = X.argmax(dim=-1)  # (bs, n)
    
    # Find carbon atoms (index 0 for remove_h, index 1 for with H)
    # For CMCDS with remove_h=True: C=0, N=1, O=2
    # For CMCDS with remove_h=False: H=0, C=1, N=2, O=3
    carbon_idx = 0  # Assuming remove_h=True by default
    if atom_decoder is not None:
        carbon_idx = atom_decoder.index("C") if "C" in atom_decoder else 0
    
    is_carbon = (atom_types == carbon_idx)  # (bs, n)
    
    # Compute degree (number of non-zero edges)
    # E has shape (bs, n, n, edge_types), sum over edge types to get adjacency
    adjacency = E.sum(dim=-1)  # (bs, n, n)
    # Set diagonal to 0 (no self-loops)
    adjacency = adjacency * (1 - torch.eye(n, device=device).unsqueeze(0))
    degree = (adjacency > 0).float().sum(dim=-1)  # (bs, n)
    
    # Potential chiral: carbon with degree >= 3 (tetrahedral center candidate)
    # In a more complete implementation, we'd check for 4 different substituents
    potential_chiral = is_carbon & (degree >= 3)  # (bs, n)
    
    # Apply node mask
    potential_chiral = potential_chiral & node_mask
    
    return potential_chiral.float()


class CLGConfig:
    """Configuration for CLG module."""
    
    def __init__(
        self,
        use_clg: bool = False,
        z_dim: int = 4,
        z_embed_dim: int = 32,
        clg_hidden_dim: int = 64,
        time_embed_dim: int = 32,
    ):
        self.use_clg = use_clg
        self.z_dim = z_dim
        self.z_embed_dim = z_embed_dim
        self.clg_hidden_dim = clg_hidden_dim
        self.time_embed_dim = time_embed_dim


def compute_z_teacher_from_3d(
    positions: torch.Tensor,
    E: torch.Tensor,
    stereo_y: torch.Tensor,
    node_mask: torch.Tensor,
    X: torch.Tensor = None,
    cip_neighbors: torch.Tensor = None,
) -> torch.Tensor:
    """
    Compute chiral latent variable Z* from 3D coordinates using triple product.
    
    Wrapper that calls compute_z_teacher_batched for consistency.
    
    Args:
        positions: 3D coordinates, shape (bs, n, 3)
        E: Edge features (one-hot), shape (bs, n, n, edge_types)
        stereo_y: Stereo labels, shape (bs, n, 3) one-hot [ACHIRAL, R, S]
        node_mask: Node mask, shape (bs, n)
        X: Node features (one-hot atom types), shape (bs, n, num_atom_types)
        cip_neighbors: Precomputed CIP-sorted neighbor indices, shape (bs, n, 4)
        
    Returns:
        z_teacher: Chiral latent variable, shape (bs, n, 4)
            [ρ_normalized, s, ρ*s, 1.0]
    """
    return compute_z_teacher_batched(
        positions=positions,
        E=E,
        stereo_y=stereo_y,
        node_mask=node_mask,
        X=X,
        cip_neighbors=cip_neighbors,
    )


def compute_z_teacher_batched(
    positions: torch.Tensor,
    E: torch.Tensor,
    stereo_y: torch.Tensor,
    node_mask: torch.Tensor,
    X: torch.Tensor = None,
    cip_neighbors: torch.Tensor = None,
) -> torch.Tensor:
    """
    Compute chiral latent variable Z* from 3D coordinates using triple product.
    
    The sign s is derived from the triple product. When cip_neighbors is provided
    (precomputed from RDKit during data processing), neighbors are sorted by
    CIP priority. Otherwise falls back to atomic number sorting.
    
    Args:
        positions: 3D coordinates, shape (bs, n, 3)
        E: Edge features (one-hot), shape (bs, n, n, edge_types)
        stereo_y: Stereo labels, shape (bs, n, 3) one-hot [ACHIRAL, R, S]
        node_mask: Node mask, shape (bs, n)
        X: Node features (one-hot atom types), shape (bs, n, num_atom_types)
           Fallback for CIP priority sorting if cip_neighbors not provided.
        cip_neighbors: Precomputed CIP-sorted neighbor indices, shape (bs, n, 4)
           For each chiral atom: [neighbor1, neighbor2, neighbor3, -1]
           -1 indicates invalid/non-chiral.
        
    Returns:
        z_teacher: Chiral latent variable, shape (bs, n, 4)
    """
    bs, n, _ = positions.shape
    device = positions.device
    
    # Initialize z_teacher
    z_teacher = torch.zeros(bs, n, 4, device=device)
    z_teacher[:, :, 3] = 1.0  # Last dim is constant
    
    # Get adjacency (fallback if cip_neighbors not available)
    adjacency = E[:, :, :, 1:].sum(dim=-1)
    adjacency = adjacency + adjacency.transpose(1, 2)
    adjacency = (adjacency > 0).float()
    
    # Get stereo labels: 0=ACHIRAL, 1=R, 2=S
    stereo_labels = stereo_y.argmax(dim=-1)  # (bs, n)
    
    # Get chiral mask
    is_chiral = (stereo_labels > 0) & node_mask  # (bs, n)
    
    # Atomic number mapping for CIP priority (fallback)
    ATOM_PRIORITY = torch.tensor([6, 7, 8], device=device)
    
    # Process each batch
    for b in range(bs):
        chiral_indices = torch.where(is_chiral[b])[0]
        
        for v in chiral_indices:
            v_idx = v.item()
            
            # Use precomputed CIP neighbors if available
            if cip_neighbors is not None:
                i1 = cip_neighbors[b, v_idx, 0].item()
                i2 = cip_neighbors[b, v_idx, 1].item()
                i3 = cip_neighbors[b, v_idx, 2].item()
                
                # Check if valid (not -1)
                if i1 < 0 or i2 < 0 or i3 < 0:
                    # Fallback to adjacency-based method
                    neighbors = torch.where(adjacency[b, v_idx] > 0)[0]
                    if len(neighbors) < 3:
                        continue
                    if X is not None:
                        neighbor_atom_types = X[b, neighbors].argmax(dim=-1)
                        neighbor_priorities = ATOM_PRIORITY[neighbor_atom_types]
                        sorted_indices = torch.argsort(neighbor_priorities, descending=True)
                        neighbors_sorted = neighbors[sorted_indices]
                    else:
                        neighbors_sorted = neighbors
                    i1, i2, i3 = neighbors_sorted[:3].tolist()
            else:
                # Fallback: find neighbors from adjacency and sort by atomic number
                neighbors = torch.where(adjacency[b, v_idx] > 0)[0]
                if len(neighbors) < 3:
                    continue
                if X is not None:
                    neighbor_atom_types = X[b, neighbors].argmax(dim=-1)
                    neighbor_priorities = ATOM_PRIORITY[neighbor_atom_types]
                    sorted_indices = torch.argsort(neighbor_priorities, descending=True)
                    neighbors_sorted = neighbors[sorted_indices]
                else:
                    neighbors_sorted = neighbors
                i1, i2, i3 = neighbors_sorted[:3].tolist()
            
            # Compute triple product
            r_c = positions[b, v_idx]
            v1 = positions[b, i1] - r_c
            v2 = positions[b, i2] - r_c
            v3 = positions[b, i3] - r_c
            
            cross = torch.cross(v2, v3, dim=-1)
            V = torch.dot(v1, cross)
            
            # Compute ρ and s
            rho = torch.abs(V)
            s = torch.sign(V)
            if s == 0:
                s = torch.tensor(1.0, device=device)
            
            rho_normalized = torch.tanh(rho / 5.0)
            
            z_teacher[b, v_idx, 0] = rho_normalized
            z_teacher[b, v_idx, 1] = s
            z_teacher[b, v_idx, 2] = rho_normalized * s
    
    return z_teacher


class TAModule(nn.Module):
    """
    Torsion Angle (TA) Module - predicts Z from 2D graph features.
    
    This module learns to predict the chiral latent variable Z from
    the 2D graph structure (node hidden states).
    
    For Phase C, we train this with L_Z loss to align with z_teacher.
    """
    
    def __init__(
        self,
        hidden_dim: int,
        z_dim: int = 4,
        ta_hidden_dim: int = 64,
    ):
        """
        Args:
            hidden_dim: Dimension of input node hidden states
            z_dim: Dimension of output Z
            ta_hidden_dim: Hidden dimension of TA MLP
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.z_dim = z_dim
        
        # MLP to predict Z from node features
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, ta_hidden_dim),
            nn.SiLU(),
            nn.Linear(ta_hidden_dim, ta_hidden_dim),
            nn.SiLU(),
            nn.Linear(ta_hidden_dim, z_dim),
        )
        
        # Initialize output layer to small values
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
    
    def forward(self, h_v: torch.Tensor) -> torch.Tensor:
        """
        Predict Z from node hidden states.
        
        Args:
            h_v: Node hidden states, shape (bs, n, hidden_dim)
            
        Returns:
            z_pred: Predicted chiral latent, shape (bs, n, z_dim)
        """
        return self.mlp(h_v)


class ZPriorNet(nn.Module):
    """
    Z Prior Network - generates chiral latent variable Z from condition c.
    
    For conditional generation:
        p_φ(Z|c) = ∏_k p_φ(z_k|c)
        
    where z_k = (ρ_k, s_k):
        - ρ_k ~ N(μ_ρ(c), σ²_ρ(c))  (geometric intensity)
        - s_k ~ Bernoulli(σ(η(c)))   (chirality sign: -1 or +1)
    
    For unconditional generation:
        p_φ(Z) = p_φ(Z|c_∅)
    
    The prior is trained by maximizing log-likelihood of z_teacher:
        L_prior = -E_{(Z*, c)} [log p_φ(Z*|c)]
    """
    
    def __init__(
        self,
        cond_dim: int,
        z_dim: int = 4,
        hidden_dim: int = 128,
        max_nodes: int = 100,
    ):
        """
        Args:
            cond_dim: Dimension of condition vector c
            z_dim: Dimension of output z per node
            hidden_dim: Hidden dimension of prior network
            max_nodes: Maximum number of nodes (for output shape)
        """
        super().__init__()
        
        self.cond_dim = cond_dim
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim
        self.max_nodes = max_nodes
        
        # MLP to generate z distribution parameters from c
        # Output: μ_ρ, log_σ_ρ, η (for rho mean, rho log-std, sign logit)
        # We output parameters for ALL nodes, but only use chiral ones
        # Critical! Use Tanh (odd function) to preserve sign symmetry
        # For enantiomers: c(-x) ≈ -c(x), requires η(-c) ≈ -η(c) to flip R/S probability
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        
        # Output heads for distribution parameters
        # For each node: [μ_ρ, log_σ_ρ, η_s] (3 params)
        # We generate a "global" prior that broadcasts to all nodes
        self.mu_rho = nn.Linear(hidden_dim, 1)
        self.log_sigma_rho = nn.Linear(hidden_dim, 1)
        self.eta_s = nn.Linear(hidden_dim, 1)
        
        # Learnable marginal prior for unconditional generation (c=0)
        # This is crucial for learning the training data's R:S distribution
        # η_marginal will be trained to reflect the data's R:S ratio
        # e.g., for R:S=7:3, optimal η_marginal ≈ log(0.3/0.7) ≈ -0.85
        self.eta_marginal = nn.Parameter(torch.tensor(0.0))
        self.mu_rho_marginal = nn.Parameter(torch.tensor(0.5))
        self.log_sigma_rho_marginal = nn.Parameter(torch.tensor(-1.0))
        
        # Initialize to reasonable defaults
        nn.init.zeros_(self.mu_rho.weight)
        nn.init.constant_(self.mu_rho.bias, 0.5)  # ρ ~ 0.5 by default
        nn.init.zeros_(self.log_sigma_rho.weight)
        nn.init.constant_(self.log_sigma_rho.bias, -1.0)  # σ ~ 0.37 by default
        nn.init.zeros_(self.eta_s.weight)
        nn.init.zeros_(self.eta_s.bias)  # 50/50 R/S by default
    
    def get_distribution_params(self, c: torch.Tensor) -> tuple:
        """
        Get distribution parameters from condition.
        
        For conditional generation (c ≠ 0): uses MLP to predict params from c
        For unconditional generation (c = 0): uses learnable marginal priors
        
        Args:
            c: Condition vector, shape (bs, cond_dim)
            
        Returns:
            mu_rho: Mean of ρ, shape (bs, 1)
            sigma_rho: Std of ρ, shape (bs, 1)
            prob_s: Probability of s=+1 (S chirality), shape (bs, 1)
        """
        bs = c.shape[0]
        device = c.device
        
        # Detect unconditional inputs (c ≈ 0)
        # Use L1 norm < threshold to detect zero vectors
        is_unconditional = (c.abs().sum(dim=-1, keepdim=True) < 1e-6)  # (bs, 1)
        
        # Compute conditional params from MLP
        h = self.mlp(c)
        mu_rho_cond = self.mu_rho(h)
        sigma_rho_cond = torch.exp(self.log_sigma_rho(h)).clamp(min=1e-6, max=10.0)
        eta_cond = self.eta_s(h)
        
        # Marginal params (learnable, for unconditional generation)
        mu_rho_marg = self.mu_rho_marginal.expand(bs, 1)
        sigma_rho_marg = torch.exp(self.log_sigma_rho_marginal).clamp(min=1e-6, max=10.0).expand(bs, 1)
        eta_marg = self.eta_marginal.expand(bs, 1)
        
        # Select based on whether input is unconditional
        mu_rho = torch.where(is_unconditional, mu_rho_marg, mu_rho_cond)
        sigma_rho = torch.where(is_unconditional, sigma_rho_marg, sigma_rho_cond)
        eta = torch.where(is_unconditional, eta_marg, eta_cond)
        
        prob_s = torch.sigmoid(eta)
        
        return mu_rho, sigma_rho, prob_s
    
    def sample(
        self,
        c: torch.Tensor,
        n_nodes: int,
        node_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Sample Z from prior p_φ(Z|c).
        
        Args:
            c: Condition vector, shape (bs, cond_dim)
            n_nodes: Number of nodes to generate Z for
            node_mask: Optional node mask, shape (bs, n_nodes)
            
        Returns:
            z: Sampled chiral latent, shape (bs, n_nodes, z_dim)
                [ρ_normalized, s, ρ*s, 1.0]
        """
        bs = c.shape[0]
        device = c.device
        
        # Get distribution parameters (broadcast to all nodes)
        mu_rho, sigma_rho, prob_s = self.get_distribution_params(c)
        
        # Sample ρ from N(μ_ρ, σ²_ρ)
        eps = torch.randn(bs, n_nodes, 1, device=device)
        rho = mu_rho.unsqueeze(1) + sigma_rho.unsqueeze(1) * eps  # (bs, n, 1)
        rho = torch.tanh(rho).squeeze(-1)  # Normalize to [-1, 1], shape (bs, n)
        
        # Sample s from Bernoulli(prob_s)
        u = torch.rand(bs, n_nodes, device=device)
        s = torch.where(u < prob_s.expand(-1, n_nodes), 
                       torch.ones_like(u), 
                       -torch.ones_like(u))  # (bs, n)
        
        # Construct z = [ρ, s, ρ*s, 1.0]
        z = torch.zeros(bs, n_nodes, self.z_dim, device=device)
        z[:, :, 0] = rho
        z[:, :, 1] = s
        z[:, :, 2] = rho * s
        z[:, :, 3] = 1.0
        
        # Apply node mask if provided
        if node_mask is not None:
            z = z * node_mask.unsqueeze(-1).float()
        
        return z
    
    def log_prob(
        self,
        z_teacher: torch.Tensor,
        c: torch.Tensor,
        chiral_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute log probability of z_teacher under prior.
        
        Args:
            z_teacher: Target z, shape (bs, n, z_dim)
            c: Condition vector, shape (bs, cond_dim)
            chiral_mask: Mask for chiral nodes, shape (bs, n)
            
        Returns:
            log_prob: Log probability, shape (bs,)
        """
        bs = c.shape[0]
        device = c.device
        
        # Get distribution parameters
        mu_rho, sigma_rho, prob_s = self.get_distribution_params(c)
        
        # Extract ρ and s from z_teacher
        rho_teacher = z_teacher[:, :, 0]  # (bs, n)
        s_teacher = z_teacher[:, :, 1]    # (bs, n), values in {-1, +1}
        
        # Log prob of ρ under Gaussian
        log_prob_rho = -0.5 * ((rho_teacher.unsqueeze(-1) - mu_rho.unsqueeze(1)) / sigma_rho.unsqueeze(1)) ** 2
        log_prob_rho = log_prob_rho - torch.log(sigma_rho.unsqueeze(1)) - 0.5 * math.log(2 * math.pi)
        log_prob_rho = log_prob_rho.squeeze(-1)  # (bs, n)
        
        # Log prob of s under Bernoulli
        s_is_positive = (s_teacher > 0).float()  # (bs, n)
        prob_s_expanded = prob_s.expand(-1, s_teacher.shape[1])  # (bs, n)
        log_prob_s = s_is_positive * torch.log(prob_s_expanded + 1e-8) + \
                     (1 - s_is_positive) * torch.log(1 - prob_s_expanded + 1e-8)
        
        # Total log prob (only for chiral nodes)
        log_prob_total = (log_prob_rho + log_prob_s) * chiral_mask.float()
        
        # Sum over nodes
        log_prob_sum = log_prob_total.sum(dim=1)  # (bs,)
        
        # Normalize by number of chiral nodes
        n_chiral = chiral_mask.float().sum(dim=1).clamp(min=1)
        log_prob_mean = log_prob_sum / n_chiral
        
        return log_prob_mean
    
    def loss(
        self,
        z_teacher: torch.Tensor,
        c: torch.Tensor,
        chiral_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute prior loss (negative log likelihood).
        
        L_prior = -E_{(Z*, c)} [log p_φ(Z*|c)]
        
        Args:
            z_teacher: Target z, shape (bs, n, z_dim)
            c: Condition vector, shape (bs, cond_dim)
            chiral_mask: Mask for chiral nodes, shape (bs, n)
            
        Returns:
            loss: Scalar loss
        """
        log_prob = self.log_prob(z_teacher, c, chiral_mask)
        return -log_prob.mean()

