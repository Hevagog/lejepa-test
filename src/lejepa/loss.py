import torch

from src.sigreg import SIGReg


def LeJEPA(global_views, local_views, lambd, model, bs):
    """
    global_views: List of global view tensors
    local_views: List of local view tensors
    lambd: The loss trade-off hyperparameter
    model: Your Vision Transformer, ResNet, etc.
    bs: Minibatch size
    """

    g_emb = model(torch.cat(global_views))
    l_emb = model(torch.cat(local_views))

    a_emb = torch.cat([g_emb, l_emb], dim=0)

    K = g_emb.size(-1)

    centers = g_emb.view(-1, bs, K).mean(0)
    a_emb_reshaped = a_emb.view(-1, bs, K)

    sim = (centers.unsqueeze(0) - a_emb_reshaped).square().mean()

    sigreg_losses = [SIGReg(emb) for emb in a_emb_reshaped]
    sigreg = torch.stack(sigreg_losses).mean()

    loss = (1 - lambd) * sim + lambd * sigreg

    return loss
