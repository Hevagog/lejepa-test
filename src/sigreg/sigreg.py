import torch


def SIGReg(x, num_slices=1024):
    """
    SIGReg with Epps-Pulley statistic.
    x: (N, K) tensor of embeddings (Batch Size, Embedding Dimension)
    num_slices: Number of 1D projections
    """
    A = torch.randn(x.size(1), num_slices, device=x.device)
    A = A / A.norm(p=2, dim=0)  # Normalize to unit directions

    # Integration points for the Epps-Pulley test
    t = torch.linspace(-5, 5, 17, device=x.device)

    # Theoretical CF for N(0, 1) combined with Gaussian window
    exp_t = torch.exp(-0.5 * t**2)

    # Empirical CF calculation
    x_t = (x @ A).unsqueeze(2) * t  # Shape: (N, num_slices, 17)

    # ECF using complex exponentials
    ecf = (1j * x_t).exp().mean(0)

    # Weighted L2 distance (Epps-Pulley statistic)
    err = (ecf - exp_t).abs().square().mul(exp_t)

    # Integrate using the trapezoidal rule and scale by batch size
    N = x.size(0)
    T = torch.trapz(err, t, dim=1) * N

    return T.mean()
