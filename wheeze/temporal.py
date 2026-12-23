"""Learn event timing and presence jointly from three respiratory sound collections."""

from copy import deepcopy
from dataclasses import dataclass
from math import ceil, log

import numpy as np
import torch
from scipy.special import logsumexp
from torch import nn
from torch.nn import functional as F

from .event_images import BINS, CELLS, CHANNELS, SCALE
from .timing import HEADS, Targets

BATCH = 96
EPOCHS = 14
RATE = 0.0025


def _block(inputs, outputs, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(outputs), nn.SiLU(),
    )


class EventNet(nn.Module):
    """Pool across frequencies while retaining the time axis for supervision."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            _block(CHANNELS, 16, 5, 2), _block(16, 16), nn.MaxPool2d(2),
            _block(16, 32), _block(32, 32), nn.MaxPool2d((2, 1)),
            _block(32, 48), _block(48, 48), nn.Dropout2d(0.1),
        )
        self.labels = nn.Conv2d(48, len(HEADS), 1)

    def forward(self, x):
        cells = self.labels(self.encoder(x / SCALE))
        return torch.logsumexp(cells, dim=2) - log(cells.size(2))


def _loss_terms(frames, tags, labels):
    """Return a segment loss and a separate masked loss for each local head."""
    mask = tags[:, -1]
    logits = torch.logsumexp(frames[:, 0].masked_fill(mask == 0, -torch.inf), dim=-1)
    logits = logits - mask.sum(-1).clamp(min=1).log()
    weak = F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * (1 + labels)
    known = (tags[:, :-1] >= 0).float() * mask[:, None]
    target = tags[:, :-1].clamp(min=0)
    dense = F.binary_cross_entropy_with_logits(frames, target, reduction="none")
    dense = dense * (1 + 4 * target) * known
    return weak, dense.sum(-1) / known.sum(-1).clamp(min=1)


@dataclass
class Training:
    """Only fitting examples. Recording and patient identifiers are absent."""

    pixels: torch.Tensor
    tags: torch.Tensor
    labels: torch.Tensor

    @classmethod
    def prepare(cls, targets: Targets, device):
        n = len(targets.labels)
        if (not n or targets.dense.shape != (n, len(HEADS), CELLS)
                or not np.array_equal(np.unique(targets.labels), [0, 1])):
            raise ValueError("Expected training examples of both classes with aligned targets")
        valid = targets.images.valid[:, None, :].astype(np.float32)
        tags = np.concatenate([targets.dense, valid], axis=1)
        return cls(
            torch.as_tensor(targets.images.pixels, device=device),
            torch.as_tensor(tags, device=device),
            torch.as_tensor(targets.labels, device=device, dtype=torch.float32),
        )


def _augment(x, tags, rng):
    if rng.random() < 0.5:
        x = x.flip(-1)
        tags = tags.flip(-1)
    gain = torch.rand((len(x), 1, 1, 1), device=x.device) * 0.45 + 0.78
    x = x * gain + torch.randn_like(x) * (0.12 * SCALE)
    if rng.random() < 0.5:
        width = rng.integers(1, 10)
        first = rng.integers(0, BINS - width)
        x[:, :, first:first + width] = 0
    if rng.random() < 0.5:
        shift = int(rng.integers(-3, 4))
        x = torch.roll(x, shift, 2)
        if shift > 0:
            x[:, :, :shift] = 0
        if shift < 0:
            x[:, :, shift:] = 0
    return x, tags


def fit(icbhi, stethoscope, sprsound, *, seed=230):
    """One pass per epoch over ICBHI, sampling supplemental rows with replacement."""
    return _fit(icbhi, [(stethoscope, 96), (sprsound, 48)], seed, EPOCHS, BATCH, 6)


def fit_external(stethoscope, sprsound, *, seed=230):
    """Independent acoustic reference for ICBHI. No ICBHI examples enter this fit."""
    return _fit(stethoscope, [(sprsound, 64)], seed, 8, 144, 4)


def _fit(primary, supplements, seed, epochs, batch_size, keep):
    device = primary.pixels.device
    order = np.arange(len(primary.labels))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = EventNet().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=RATE, epochs=epochs + 1,
        steps_per_epoch=ceil(len(order) / batch_size), pct_start=0.16,
    )
    snapshots = []
    for epoch in range(1, epochs + 1):
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            batches = [(primary, order[start:start + batch_size])]
            for extra, size in supplements:
                batches.append((extra, rng.choice(len(extra.labels), size)))
            rows = [(src, torch.as_tensor(ix, device=device)) for src, ix in batches]
            x, tags, y = [
                torch.cat([getattr(src, key).index_select(0, ix) for src, ix in rows]).float()
                for key in ("pixels", "tags", "labels")
            ]
            x, tags = _augment(x, tags, rng)
            optimizer.zero_grad(set_to_none=True)
            frames = model(x.contiguous(memory_format=torch.channels_last))
            weak, local = _loss_terms(frames, tags, y)
            loss = (weak + 1.6 * local[:, 0] + 0.25 * local[:, 1]
                    + 0.33 * local[:, 2] + 0.14 * local[:, 3]).mean()
            loss = loss + 0.25 * (F.softplus(frames[:, 0]) * (1 - tags[:, -1])).mean()
            loss.backward()
            optimizer.step()
            schedule.step()
        if epoch > epochs - keep:
            snapshots.append(deepcopy(model).eval().requires_grad_(False))
    return snapshots


@torch.inference_mode()
def predict(snapshots, pixels):
    """Average model snapshots and both time directions, preserving time order."""
    device = next(snapshots[0].parameters()).device
    outputs = []
    for start in range(0, len(pixels), 128):
        batch = np.ascontiguousarray(pixels[start:start + 128])
        x = torch.as_tensor(batch, device=device).float()
        x = x.contiguous(memory_format=torch.channels_last)
        h = torch.stack([
            0.5 * (net(x) + net(x.flip(-1)).flip(-1)) for net in snapshots
        ]).mean(0)
        outputs.append(h.cpu().numpy())
    return np.concatenate(outputs)


def scores(frames, valid):
    """Log-mean-exp pool on the wheeze head. Higher values favor wheeze."""
    valid = np.asarray(valid, dtype=bool)
    if (frames.shape != (len(valid), len(HEADS), CELLS) or valid.shape != (len(frames), CELLS)
            or not valid.any(axis=1).all() or not np.isfinite(frames).all()):
        raise ValueError("Expected finite frame scores with a nonempty mask per segment")
    z = frames[:, 0].astype(float)
    return logsumexp(np.where(valid, z, -np.inf), axis=1) - np.log(valid.sum(axis=1))
