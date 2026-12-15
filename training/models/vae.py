# Thanks to https://github.com/hunter-heidenreich/vae for the awesome VAE implentation template! 

from dataclasses import dataclass

import torch # type: ignore
import torch.nn as nn # type: ignore


def get_activation(activation: str) -> nn.Module:
    """Get activation function by name (non-inplace for autograd safety)."""
    activation_lower = activation.lower()
    activation_map: dict[str, nn.Module] = {
        "relu": nn.ReLU(inplace=False),
        "tanh": nn.Tanh(),
        "sigmoid": nn.Sigmoid(),
        "leaky_relu": nn.LeakyReLU(0.2, inplace=False),
        "elu": nn.ELU(inplace=False),
        "gelu": nn.GELU(),
    }
    if activation_lower not in activation_map:
        supported = ", ".join(activation_map.keys())
        raise ValueError(f"Unsupported activation '{activation}'. Supported: {supported}")
    return activation_map[activation_lower]


@dataclass
class DrumVAEConfig:
    """Configuration for bar-level drumbeat VAE ([B, C, P, W])."""

    input_shape: tuple[int, int, int] = (1, 38, 16)  # [channels, pitches (22..59), steps (16)]
    hidden_dim: int = 256
    latent_dim: int = 100
    cond_dim: int = 13  # Matches chord_condition vector size; set to 0 if unused
    use_conditioned_bar: bool = True
    activation: str = "leaky_relu"


@dataclass
class DrumVAEOutput:
    """Forward pass outputs for standalone drumbeat VAE training and inference."""

    logits: torch.Tensor
    recon: torch.Tensor
    z: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor


class DrumVAE(nn.Module):
    """
    Bar-level Variational Autoencoder for symbolic drum grids ([B, 1, 38, 16]).
    Outputs raw logits alongside sigmoid reconstructions so `train_vae` can run
    with `outputs_logits=True` and `BCEWithLogitsLoss`.
    """

    def __init__(self, config: DrumVAEConfig) -> None:
        super().__init__()
        self.config = config

        channels, pitches, steps = config.input_shape
        bar_features = channels * pitches * steps
        enc_in_dim = bar_features * (2 if config.use_conditioned_bar else 1) + config.cond_dim
        dec_in_dim = config.latent_dim + (bar_features if config.use_conditioned_bar else 0) + config.cond_dim

        act_fn = lambda: get_activation(config.activation)

        self.encoder_net = nn.Sequential(
            nn.Linear(enc_in_dim, config.hidden_dim),
            act_fn(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            act_fn(),
        )
        self.fc_mu = nn.Linear(config.hidden_dim, config.latent_dim)
        self.fc_logvar = nn.Linear(config.hidden_dim, config.latent_dim)

        self.decoder_net = nn.Sequential(
            nn.Linear(dec_in_dim, config.hidden_dim),
            act_fn(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            act_fn(),
            nn.Linear(config.hidden_dim, bar_features),
            nn.Unflatten(1, config.input_shape),
        )

    def _build_cond_vector(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        conditioned_bar: torch.Tensor | None = None,
        chords: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        parts: list[torch.Tensor] = []

        if self.config.use_conditioned_bar:
            if conditioned_bar is None:
                cond_flat = torch.zeros(
                    batch_size,
                    int(torch.prod(torch.tensor(self.config.input_shape))),
                    device=device,
                    dtype=dtype,
                )
            else:
                cond_flat = conditioned_bar.to(device=device, dtype=dtype).view(batch_size, -1)
            parts.append(cond_flat)

        if self.config.cond_dim > 0:
            if chords is None:
                chord_vec = torch.zeros(batch_size, self.config.cond_dim, device=device, dtype=dtype)
            else:
                chord_vec = chords.to(device=device, dtype=dtype)
            parts.append(chord_vec)

        return parts

    def encode(
        self,
        x: torch.Tensor,
        conditioned_bar: torch.Tensor | None = None,
        chords: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode drum bar (plus optional context) into posterior `(mu, logvar)`."""
        bsz = x.size(0)
        x_flat = x.view(bsz, -1)
        cond_parts = self._build_cond_vector(bsz, x.device, x.dtype, conditioned_bar, chords)
        enc_input = torch.cat([x_flat, *cond_parts], dim=-1) if cond_parts else x_flat

        hidden = self.encoder_net(enc_input)
        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden).clamp(-10.0, 10.0)
        return mu, logvar

    def reparameterize(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Sample latent `z` via reparameterization trick, or return `mu` when deterministic."""
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(
        self,
        z: torch.Tensor,
        conditioned_bar: torch.Tensor | None = None,
        chords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode latent `z` (plus optional context) into raw drum-grid logits `[B, C, P, W]`."""
        bsz = z.size(0)
        cond_parts = self._build_cond_vector(bsz, z.device, z.dtype, conditioned_bar, chords)
        dec_input = torch.cat([z, *cond_parts], dim=-1) if cond_parts else z
        return self.decoder_net(dec_input)

    def forward(
        self,
        x: torch.Tensor,
        conditioned_bar: torch.Tensor | None = None,
        chords: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> DrumVAEOutput:
        """Run full encode -> sample -> decode pass."""
        mu, logvar = self.encode(x, conditioned_bar=conditioned_bar, chords=chords)
        z = self.reparameterize(mu, logvar, deterministic=deterministic)
        logits = self.decode(z, conditioned_bar=conditioned_bar, chords=chords)
        recon = torch.sigmoid(logits)
        return DrumVAEOutput(logits=logits, recon=recon, z=z, mu=mu, logvar=logvar)