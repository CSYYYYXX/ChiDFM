"""
ChiralStereoHead: Stereo prediction head with architecturally guaranteed odd symmetry

Core design:
- achiral_logit: depends only on structure X, predicts "whether it is a stereocenter" (even function)
- R/S logit: depends on structure X and condition c, with score_S = -score_R (odd function)

Mathematical guarantee:
  Given condition c  -> [achiral, +r, -r] -> P(R) > P(S)
  Given condition -c -> [achiral, -r, +r] -> P(S) > P(R)  ✅

This means:
  P(R|c) = P(S|-c)  (perfect odd symmetry)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChiralStereoHead(nn.Module):
    """
    Chirality-aware Stereo prediction head with architecturally guaranteed odd symmetry.
    
    Key innovations:
    1. achiral_logit depends only on structure (even function part)
    2. chiral_logit (R vs S) is fully controlled by the condition, with score_S = -score_R
    3. No contrastive loss or extra supervision needed; the architecture itself guarantees symmetry
    
    Design rationale:
    - score_R = (X_proj · e_c) = dot product of structural features and condition embedding
    - e_c(-c) = -e_c(c) (condition embedding is an odd function)
    - Therefore score_R(-c) = -score_R(c)
    - Let score_S = -score_R, guaranteeing R/S complementarity
    """
    
    def __init__(
        self,
        hidden_dim: int,
        cond_dim: int = 128,
        inner_dim: int = 64,
        num_stereo_classes: int = 3,  # [ACHIRAL, R, S]
        # ========================================
        # Ablation experiment config (all disabled by default, backward compatible)
        # ========================================
        ablation_no_odd: bool = False,      # Remove odd function constraint: bias=True + ReLU
        ablation_no_tanh: bool = False,     # Remove Tanh: use ReLU instead (keep bias=False)
        ablation_no_gamma: bool = False,    # Remove Γ_v: achiral logit = 0
        ablation_standard_mlp: bool = False,  # Use standard MLP: disable conditional R/S scores
    ):
        """
        Args:
            hidden_dim: Dimension of node hidden states (from Transformer)
            cond_dim: Dimension of the raw condition vector (128-dim after ECD)
            inner_dim: Internal projection dimension
            num_stereo_classes: Number of stereo classes (default 3: ACHIRAL, R, S)
            
            Ablation experiment parameters (disabled by default, backward compatible with existing checkpoints):
            ablation_no_odd: Remove odd function constraint (Tanh->ReLU + bias=True)
            ablation_no_tanh: Remove Tanh only (Tanh->ReLU, keep bias=False)
            ablation_no_gamma: Remove Γ_v term (achiral logit is always 0)
            ablation_standard_mlp: Use standard MLP (disable conditional R/S scores)
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.cond_dim = cond_dim
        self.inner_dim = inner_dim
        self.num_stereo_classes = num_stereo_classes
        
        # Save ablation config
        self.ablation_no_odd = ablation_no_odd
        self.ablation_no_tanh = ablation_no_tanh
        self.ablation_no_gamma = ablation_no_gamma
        self.ablation_standard_mlp = ablation_standard_mlp
        
        # ========================================
        # Even function part: predict "whether it is a stereocenter"
        # Depends only on structure X_hidden, not on condition
        # ========================================
        self.mlp_achiral = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),  # ReLU for structural prediction, no odd symmetry needed
            nn.Linear(hidden_dim // 2, 1),
        )
        
        # ========================================
        # Odd function part: distinguishing R vs S
        # Fully depends on condition, guaranteeing f(-c) = -f(c)
        # ========================================
        
        # Choose activation function and bias based on ablation config
        if ablation_no_odd:
            # Ablation: remove odd function constraint (bias=True + ReLU)
            activation = nn.ReLU
            use_bias = True
        elif ablation_no_tanh:
            # Ablation: remove Tanh only (ReLU, keep bias=False)
            activation = nn.ReLU
            use_bias = False
        else:
            # Normal: Tanh + bias=False (guarantees odd symmetry)
            activation = nn.Tanh
            use_bias = False
        
        # Condition embedding
        # e_c: cond_dim -> inner_dim
        self.cond_embed = nn.Sequential(
            nn.Linear(cond_dim, inner_dim * 2, bias=use_bias),
            activation(),
            nn.Linear(inner_dim * 2, inner_dim, bias=use_bias),
            activation(),
        )
        
        # Structural projection: X_hidden -> inner_dim
        # This part does not need odd symmetry; it only projects structural features into the same space as the condition
        self.X_proj = nn.Sequential(
            nn.Linear(hidden_dim, inner_dim),
            nn.Tanh(),  # Use Tanh to bound the range, helps stabilize training
        )
        
        # Learnable scaling factor, controls the magnitude of R/S logits
        # Initialized to a large value to ensure R/S logits can compete with achiral
        # Set to 0 for standard_mlp ablation (disables conditional R/S scores)
        initial_scale = 0.0 if ablation_standard_mlp else 5.0
        self.chiral_scale = nn.Parameter(torch.tensor(initial_scale))
        
        # Initialization
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        # achiral MLP: Xavier initialization
        for m in self.mlp_achiral.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # Condition embedding: normal initialization (not too small, otherwise score_R is too weak)
        for m in self.cond_embed.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # Structural projection: Xavier initialization
        for m in self.X_proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(
        self,
        X_hidden: torch.Tensor,
        cond: torch.Tensor = None,
        node_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Compute stereo logits.
        
        Args:
            X_hidden: Node hidden states, shape (bs, n, hidden_dim)
            cond: Condition vector, shape (bs, cond_dim)
            node_mask: Node mask, shape (bs, n), optional
            
        Returns:
            stereo_logits: shape (bs, n, 3) - [ACHIRAL, R, S]
        """
        bs, n, _ = X_hidden.shape
        device = X_hidden.device
        
        # ========================================
        # Even function part: achiral logit
        # ========================================
        if self.ablation_no_gamma:
            # Ablation: remove Γ_v term (achiral logit is always 0)
            logit_achiral = torch.zeros(bs, n, 1, device=device)
        else:
            logit_achiral = self.mlp_achiral(X_hidden)  # (bs, n, 1)
        
        # ========================================
        # Odd function part: R/S logit
        # ========================================
        if cond is not None:
            # Ensure cond is float
            if cond.dtype != torch.float32:
                cond = cond.float()
            
            # Condition embedding (odd symmetric): (bs, inner_dim)
            e_c = self.cond_embed(cond)
            
            # Expand to each node: (bs, n, inner_dim)
            e_c = e_c.unsqueeze(1).expand(-1, n, -1)
            
            # Structural projection: (bs, n, inner_dim)
            X_proj = self.X_proj(X_hidden)
            
            # R/S score: element-wise product sum (dot product) of structural features and condition embedding
            # score_R = sum(X_proj * e_c, dim=-1)
            # This guarantees: when e_c -> -e_c, score_R -> -score_R
            score_R = (X_proj * e_c).sum(dim=-1, keepdim=True)  # (bs, n, 1)
            
            # Apply scaling factor
            score_R = self.chiral_scale * score_R
            
            # S score is the negative of R score (guarantees odd symmetry)
            score_S = -score_R
        else:
            # Without condition, R/S are both 0 (no bias toward either side)
            score_R = torch.zeros(bs, n, 1, device=device)
            score_S = torch.zeros(bs, n, 1, device=device)
        
        # ========================================
        # Combine final logits: [ACHIRAL, R, S]
        # ========================================
        stereo_logits = torch.cat([logit_achiral, score_R, score_S], dim=-1)  # (bs, n, 3)
        
        # Apply node mask
        if node_mask is not None:
            stereo_logits = stereo_logits * node_mask.unsqueeze(-1).float()
        
        return stereo_logits
    
    def verify_odd_symmetry(self, X_hidden: torch.Tensor, cond: torch.Tensor) -> dict:
        """
        Verify odd symmetry: f(-c) = -f(c) for the R/S part.
        
        Args:
            X_hidden: Node hidden states
            cond: Condition vector
            
        Returns:
            dict: Dictionary containing verification results
        """
        with torch.no_grad():
            # Positive condition
            logits_pos = self.forward(X_hidden, cond)
            
            # Negative condition
            logits_neg = self.forward(X_hidden, -cond)
            
            # Extract R/S logits
            score_R_pos = logits_pos[:, :, 1]  # R with +c
            score_S_pos = logits_pos[:, :, 2]  # S with +c
            score_R_neg = logits_neg[:, :, 1]  # R with -c
            score_S_neg = logits_neg[:, :, 2]  # S with -c
            
            # Verify: score_R(+c) should equal score_S(-c)
            # Because score_R(+c) = +r, score_S(-c) = -(-r) = +r
            diff_R_to_S = (score_R_pos - score_S_neg).abs().mean().item()
            
            # Verify: score_S(+c) should equal score_R(-c)
            diff_S_to_R = (score_S_pos - score_R_neg).abs().mean().item()
            
            # achiral should remain unchanged
            achiral_pos = logits_pos[:, :, 0]
            achiral_neg = logits_neg[:, :, 0]
            achiral_diff = (achiral_pos - achiral_neg).abs().mean().item()
            
            return {
                'R_pos_to_S_neg_diff': diff_R_to_S,  # Should be close to 0
                'S_pos_to_R_neg_diff': diff_S_to_R,  # Should be close to 0
                'achiral_diff': achiral_diff,        # Should be 0 (does not depend on condition)
                'symmetry_ok': diff_R_to_S < 1e-5 and diff_S_to_R < 1e-5,
            }


class ChiralStereoHeadV2(nn.Module):
    """
    Enhanced version of ChiralStereoHead with structural gating mechanism.
    
    Design:
    - achiral_logit: depends only on structure
    - chiral_logit: score_R = alpha_raw(c) * gate(X)
      - alpha_raw(c): odd function of condition, determines direction
      - gate(X): structural gate [0, inf), determines magnitude
    - score_S = -score_R
    
    Benefits of this design:
    1. For achiral atoms, gate(X) ~ 0, score_R/S ~ 0
    2. For chiral atoms, gate(X) > 0, score_R/S is determined by condition
    """
    
    def __init__(
        self,
        hidden_dim: int,
        cond_dim: int = 128,
        inner_dim: int = 64,
        num_stereo_classes: int = 3,
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.cond_dim = cond_dim
        self.inner_dim = inner_dim
        
        # Even function part: achiral logit
        self.mlp_achiral = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        
        # Condition embedding (odd function)
        self.cond_embed = nn.Sequential(
            nn.Linear(cond_dim, inner_dim * 2, bias=False),
            nn.Tanh(),
            nn.Linear(inner_dim * 2, inner_dim, bias=False),
            nn.Tanh(),
        )
        
        # alpha_raw: compute direction from condition embedding (odd function)
        self.alpha_proj = nn.Linear(inner_dim, 1, bias=False)
        
        # Structural gate: determines the magnitude of R/S scores
        # For achiral atoms, gate ~ 0
        # For chiral atoms, gate > 0
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),  # Guarantee non-negative
        )
        
        # Scaling factor
        self.chiral_scale = nn.Parameter(torch.tensor(1.0))
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.mlp_achiral.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        for m in self.cond_embed.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
        
        nn.init.xavier_uniform_(self.alpha_proj.weight, gain=0.5)
        
        for m in self.gate_mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(
        self,
        X_hidden: torch.Tensor,
        cond: torch.Tensor = None,
        node_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        bs, n, _ = X_hidden.shape
        device = X_hidden.device
        
        # achiral logit
        logit_achiral = self.mlp_achiral(X_hidden)  # (bs, n, 1)
        
        # Structural gate
        gate = self.gate_mlp(X_hidden)  # (bs, n, 1), non-negative
        
        if cond is not None:
            if cond.dtype != torch.float32:
                cond = cond.float()
            
            # Condition embedding
            e_c = self.cond_embed(cond)  # (bs, inner_dim)
            
            # alpha_raw: odd function of condition
            alpha_raw = self.alpha_proj(e_c)  # (bs, 1)
            
            # Expand to each node
            alpha_raw = alpha_raw.unsqueeze(1).expand(-1, n, -1)  # (bs, n, 1)
            
            # score_R = alpha_raw * gate
            score_R = self.chiral_scale * alpha_raw * gate
            score_S = -score_R
        else:
            score_R = torch.zeros(bs, n, 1, device=device)
            score_S = torch.zeros(bs, n, 1, device=device)
        
        stereo_logits = torch.cat([logit_achiral, score_R, score_S], dim=-1)
        
        if node_mask is not None:
            stereo_logits = stereo_logits * node_mask.unsqueeze(-1).float()
        
        return stereo_logits
