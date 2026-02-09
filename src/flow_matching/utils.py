import torch.nn.functional as F


def p_xt_g_x1(X1, E1, t, limit_dist):
    # x1 (B, D)
    # t float
    # returns (B, D, S) for varying x_t value
    device = X1.device
    limit_dist.X = limit_dist.X.to(device)
    limit_dist.E = limit_dist.E.to(device)

    t_time = t.squeeze(-1)[:, None, None]
    X1_onehot = F.one_hot(X1, num_classes=len(limit_dist.X)).float()
    E1_onehot = F.one_hot(E1, num_classes=len(limit_dist.E)).float()

    Xt = t_time * X1_onehot + (1 - t_time) * limit_dist.X[None, None, :]
    Et = (
        t_time[:, None] * E1_onehot
        + (1 - t_time[:, None]) * limit_dist.E[None, None, None, :]
    )

    assert ((Xt.sum(-1) - 1).abs() < 1e-4).all() and (
        (Et.sum(-1) - 1).abs() < 1e-4
    ).all()

    return Xt.clamp(min=0.0, max=1.0), Et.clamp(min=0.0, max=1.0)


def dt_p_xt_g_x1(X1, E1, limit_dist):
    # x1 (B, D)
    # returns (B, D, S) for varying x_t value
    device = X1.device
    limit_dist.X = limit_dist.X.to(device)
    limit_dist.E = limit_dist.E.to(device)

    X1_onehot = F.one_hot(X1, num_classes=len(limit_dist.X)).float()
    E1_onehot = F.one_hot(E1, num_classes=len(limit_dist.E)).float()

    dX = X1_onehot - limit_dist.X[None, None, :]
    dE = E1_onehot - limit_dist.E[None, None, None, :]

    assert (dX.sum(-1).abs() < 1e-4).all() and (dE.sum(-1).abs() < 1e-4).all()

    return dX, dE


def p_xt_g_x1_single(S1, t, limit_dist_S):
    """Compute p(S_t | S_1) for stereo labels."""
    device = S1.device
    limit_dist_S = limit_dist_S.to(device)
    
    t_time = t.squeeze(-1)[:, None, None]
    S1_onehot = F.one_hot(S1, num_classes=len(limit_dist_S)).float()
    
    St = t_time * S1_onehot + (1 - t_time) * limit_dist_S[None, None, :]
    
    assert ((St.sum(-1) - 1).abs() < 1e-4).all()
    
    return St.clamp(min=0.0, max=1.0)


def dt_p_xt_g_x1_single(S1, limit_dist_S):
    """Compute time derivative of p(S_t | S_1) for stereo labels."""
    device = S1.device
    limit_dist_S = limit_dist_S.to(device)
    
    S1_onehot = F.one_hot(S1, num_classes=len(limit_dist_S)).float()
    
    dS = S1_onehot - limit_dist_S[None, None, :]
    
    assert (dS.sum(-1).abs() < 1e-4).all()
    
    return dS
