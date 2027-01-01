"""Networks that look at the spectrogram as a picture, and their training."""

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from whalevoice.config import CLASSES
from whalevoice.dataset import Dataset
from whalevoice.features import BANDS, FRAMES

NOISE = CLASSES.index("noise")


@dataclass(frozen=True)
class Recipe:
    """Everything that distinguishes two training runs."""

    backbone: str = "efficientnet_b0"  # or "small"
    pretrained: bool = True
    remove_background: bool = True
    mix_noise: bool = True  # add the background of another hydrophone to the clip
    epochs: int = 15
    batch: int = 64
    learning_rate: float = 1e-3
    seed: int = 0


class SmallCnn(nn.Sequential):
    """Four convolution blocks, trained from scratch: 0.4 million parameters."""

    def __init__(self) -> None:
        """Build the layers."""
        layers: list[nn.Module] = []
        channels = [1, 32, 64, 128, 256]
        for before, after in zip(channels, channels[1:], strict=False):
            layers += [
                nn.Conv2d(before, after, 3, padding=1, bias=False),
                nn.BatchNorm2d(after),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
        super().__init__(
            *layers,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, len(CLASSES)),
        )


def build(recipe: Recipe) -> nn.Module:
    """Create a network that takes ``(clips, 1, BANDS, FRAMES)``."""
    if recipe.backbone == "small":
        return SmallCnn()
    if recipe.backbone != "efficientnet_b0":
        raise ValueError(f"unknown backbone: {recipe.backbone}")
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if recipe.pretrained else None
    model = efficientnet_b0(weights=weights)
    # One input channel instead of three: the sum of the colour filters sees a grey picture.
    first = model.features[0][0]
    grey = nn.Conv2d(1, first.out_channels, 3, stride=2, padding=1, bias=False)
    grey.weight.data = first.weight.data.sum(dim=1, keepdim=True)
    model.features[0][0] = grey
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    return model


def normalise(decibels: torch.Tensor, remove_background: bool) -> torch.Tensor:
    """Same as :func:`whalevoice.features.normalise`, for a batch on the GPU."""
    if remove_background:
        level = decibels.quantile(0.5, dim=-1, keepdim=True)
    else:
        level = decibels.flatten(1).quantile(0.5, dim=1)[:, None, None]
    return ((decibels - level).clamp(-40, 60) / 20)[:, None]


def mix(decibels: torch.Tensor, noise: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Add recordings without a whale, 0 to 20 dB quieter or louder than the clip's own noise."""
    shape = (len(decibels), 1, 1)
    own = decibels.flatten(1).quantile(0.5, dim=1).view(shape)
    other = noise.flatten(1).quantile(0.5, dim=1).view(shape)
    gain = torch.rand(shape, device=decibels.device, generator=generator) * 20 - 15
    power = 10 ** (decibels / 10) + 10 ** ((noise - other + own + gain) / 10)
    return 10 * torch.log10(power)


def augment(decibels: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Shift in time, then hide a few bands and a few moments."""
    device = decibels.device
    count, bands, frames = decibels.shape
    shift = torch.randint(0, frames, (count, 1), device=device, generator=generator)
    order = (torch.arange(frames, device=device)[None] + shift) % frames
    decibels = decibels.gather(2, order[:, None].expand(-1, bands, -1))
    level = decibels.quantile(0.5, dim=-1, keepdim=True)
    hidden = torch.zeros_like(decibels, dtype=torch.bool)
    for size, widest, dimension in ((bands, 12, 1), (frames, 30, 2)):
        for _ in range(2):
            width = torch.randint(0, widest, (count, 1), device=device, generator=generator)
            first = torch.randint(0, size, (count, 1), device=device, generator=generator)
            line = torch.arange(size, device=device)[None]
            strip = (line >= first) & (line < first + width)
            hidden |= strip[:, :, None] if dimension == 1 else strip[:, None]
    return torch.where(hidden, level, decibels)


def train(data: Dataset, recipe: Recipe, device: str = "cuda") -> nn.Module:
    """Train on all given clips for a fixed number of epochs and return the final network.

    Nothing is chosen by looking at other clips: there is no early stopping and no best epoch.
    """
    torch.manual_seed(recipe.seed)
    generator = torch.Generator(device).manual_seed(recipe.seed)
    decibels = torch.from_numpy(data.decibels).to(device)
    labels = torch.from_numpy(data.labels).to(device)
    sites = torch.from_numpy(np.unique(data.sites, return_inverse=True)[1]).to(device)
    quiet = torch.nonzero(labels == NOISE).flatten()
    # Every class is drawn equally often, whatever its number of clips.
    weight = 1.0 / torch.bincount(labels, minlength=len(CLASSES)).float()[labels]

    model = build(recipe).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), recipe.learning_rate, weight_decay=0.02)
    steps = len(labels) // recipe.batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, recipe.learning_rate, total_steps=steps * recipe.epochs, pct_start=0.15
    )
    scaler = torch.amp.GradScaler(device)
    start = time.time()
    for epoch in range(recipe.epochs):
        model.train()
        total = 0.0
        for picked in torch.multinomial(
            weight, steps * recipe.batch, replacement=True, generator=generator
        ).split(recipe.batch):
            batch = decibels[picked].float()
            if recipe.mix_noise:
                other = quiet[
                    torch.randint(0, len(quiet), picked.shape, device=device, generator=generator)
                ]
                use = (sites[other] != sites[picked]) & (
                    torch.rand(picked.shape, device=device, generator=generator) < 0.6
                )
                mixed = mix(batch, decibels[other].float(), generator)
                batch = torch.where(use[:, None, None], mixed, batch)
            batch = normalise(augment(batch, generator), recipe.remove_background)
            with torch.autocast(device, torch.float16, enabled=device == "cuda"):
                loss = functional.cross_entropy(model(batch), labels[picked], label_smoothing=0.05)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            total += loss.item()
        if epoch % 5 == 4:
            print(f"  epoch {epoch + 1}: loss {total / steps:.3f}, {time.time() - start:.0f} s")
    return model.eval()


@torch.no_grad()
def predict(model: nn.Module, decibels: np.ndarray, recipe: Recipe) -> np.ndarray:
    """Logits of every clip."""
    device = next(model.parameters()).device
    result = []
    for first in range(0, len(decibels), 256):
        batch = torch.from_numpy(decibels[first : first + 256]).to(device).float()
        result.append(model(normalise(batch, recipe.remove_background)).float().cpu())
    return torch.cat(result).numpy()


def example_input() -> torch.Tensor:
    """An input with the right shape, for the export."""
    return torch.zeros(1, 1, BANDS, FRAMES)
