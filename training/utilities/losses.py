import torch # type: ignore
from torch import nn # type: ignore

def standard_gan_loss(D_out_real, D_out_fake, label_smoothing=0.1):
    """Minimax BCE Loss with optional one-sided label smoothing on real targets."""
    criterion = nn.BCELoss()

    real_value = 1.0 - label_smoothing
    real_targets = torch.full_like(D_out_real, real_value)
    smooth_g_targets = torch.ones_like(D_out_fake)
    fake_targets = torch.zeros_like(D_out_fake)

    D_loss_real = criterion(D_out_real, real_targets)
    D_loss_fake = criterion(D_out_fake, fake_targets)
    D_loss = D_loss_real + D_loss_fake

    G_loss_bce = criterion(D_out_fake, smooth_g_targets)

    return D_loss, G_loss_bce, D_loss_real, D_loss_fake

def feature_matching_loss(real_data, fake_data, f_real, f_fake, lambda_1=0.1, lambda_2=1.0):
    """
    Implements Equation 2 from the MidiNet paper:
    lambda_1 || E[X] - E[G(z)] ||^2_2 + lambda_2 || E[f(X)] - E[f(G(z))] ||^2_2
    """
    # Calculate Expectations (mean across the batch dimension)
    mean_real = torch.mean(real_data, dim=0)
    mean_fake = torch.mean(fake_data, dim=0)

    mean_f_real = torch.mean(f_real, dim=0)
    mean_f_fake = torch.mean(f_fake, dim=0)

    # Calculate Squared L2 Norms
    l2_raw_data = torch.sum((mean_real - mean_fake) ** 2)
    l2_features = torch.sum((mean_f_real - mean_f_fake) ** 2)
    
    return (lambda_1 * l2_raw_data) + (lambda_2 * l2_features)

def mode_seeking_loss(z1, z2, fake1, fake2, eps=1e-5):
    """
    Encourages distinct latent vectors z1, z2 to produce distinct outputs
    under the exact same conditioning bar. Returns a loss to MINIMIZE.
    """
    lz = torch.mean(torch.abs(fake1 - fake2), dim=(1, 2)) / (
        torch.mean(torch.abs(z1 - z2), dim=1) + eps
    )
    return 1.0 / (torch.mean(lz) + eps)