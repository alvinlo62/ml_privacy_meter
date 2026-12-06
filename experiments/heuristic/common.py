"""Shared pieces for the heuristic-search RaMIA experiments on CIFAR-10.

A range is defined in transformation-parameter space. Every image in a range is
T_theta(x_src) with theta inside a box around the (secret) offset theta0, so the
range center is T_theta0(x_src) and the source image x_src = T_0(x_src) lies in
the range iff 0 is inside the box. We always draw theta0 so that this holds;
the range is IN iff x_src is a training member of the target model.

Parameters (one row per query):
    rot   rotation angle in degrees
    flip  horizontal flip (0/1)
    bri   brightness factor
    con   contrast factor
Rotation and flip are applied first (geometric), then brightness/contrast are
applied in [0, 1] pixel space and clamped.
"""

import json
import os
import pickle
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from models.utils import get_model  # noqa: E402

PARAMS = ("rot", "flip", "bri", "con")
CONTINUOUS = ("rot", "bri", "con")


class RangeSpec:
    """Half-widths of the range box for each parameter (flip is always {0, 1} or {0})."""

    def __init__(self, rot=15.0, bri=0.2, con=0.2, flip=True):
        self.half = {"rot": rot, "bri": bri, "con": con}
        self.flip = flip

    def sample_offsets(self, n, rng):
        """Draw theta0 uniformly inside the box, i.e. the center offset of each range."""
        theta0 = np.zeros((n, 4), dtype=np.float32)
        theta0[:, 0] = rng.uniform(-self.half["rot"], self.half["rot"], n)
        theta0[:, 1] = rng.integers(0, 2, n) if self.flip else 0
        theta0[:, 2] = 1 + rng.uniform(-self.half["bri"], self.half["bri"], n)
        theta0[:, 3] = 1 + rng.uniform(-self.half["con"], self.half["con"], n)
        return theta0

    def bounds(self, theta0):
        """Per-range [low, high] in absolute parameter space (shape [n, 4] each).

        The box is centered at theta0 for the continuous parameters, so the
        absolute identity parameters (rot 0, bri 1, con 1) are inside it.
        """
        low = theta0.copy()
        high = theta0.copy()
        for j, name in enumerate(PARAMS):
            if name == "flip":
                low[:, j] = 0
                high[:, j] = 1 if self.flip else 0
            else:
                low[:, j] -= self.half[name]
                high[:, j] += self.half[name]
        return low, high

    def sample_uniform(self, low, high, rng, k):
        """k uniform random points inside each range box: shape [n, k, 4]."""
        n = low.shape[0]
        u = rng.uniform(size=(n, k, 4)).astype(np.float32)
        theta = low[:, None] + u * (high - low)[:, None]
        theta[..., 1] = np.round(theta[..., 1]) if self.flip else 0
        return theta

    def clip(self, theta, low, high):
        theta = np.clip(theta, low, high)
        theta[..., 1] = np.round(theta[..., 1])
        return theta

    def to_dict(self):
        return {**self.half, "flip": self.flip}


def apply_transform(images, theta):
    """images: [n, 3, 32, 32] in [0, 1] on device; theta: [n, 4] tensor. Returns [0, 1] images."""
    rot = theta[:, 0] * (np.pi / 180.0)
    flip = theta[:, 1]
    cos, sin = torch.cos(rot), torch.sin(rot)
    sx = 1 - 2 * flip  # -1 mirrors the x axis
    zeros = torch.zeros_like(cos)
    mat = torch.stack(
        [torch.stack([cos * sx, -sin, zeros], 1), torch.stack([sin * sx, cos, zeros], 1)], 1
    )
    grid = F.affine_grid(mat, images.shape, align_corners=False)
    out = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    out = out * theta[:, 2].view(-1, 1, 1, 1)
    mean = out.mean(dim=(1, 2, 3), keepdim=True)
    out = (out - mean) * theta[:, 3].view(-1, 1, 1, 1) + mean
    return out.clamp(0, 1)


def normalize(images):
    return (images - 0.5) / 0.5  # same Normalize as dataset/utils.py


def load_cifar(data_dir=os.path.join(ROOT, "data")):
    """Returns raw [0, 1] tensors for the 50k train pool and the 10k population, plus labels."""
    with open(os.path.join(data_dir, "cifar10.pkl"), "rb") as f:
        train = pickle.load(f)
    with open(os.path.join(data_dir, "cifar10_population.pkl"), "rb") as f:
        pop = pickle.load(f)
    to_t = lambda d: torch.tensor(d.data).permute(0, 3, 1, 2).float() / 255.0
    return to_t(train), torch.tensor(train.targets), to_t(pop), torch.tensor(pop.targets)


def load_models(log_dir, device):
    with open(os.path.join(log_dir, "models", "models_metadata.json")) as f:
        meta = json.load(f)
    models = []
    for idx in sorted(meta, key=int):
        m = get_model(meta[idx]["model_name"], meta[idx]["dataset"], {})
        with open(os.path.join(ROOT, meta[idx]["model_path"]), "rb") as f:
            m.load_state_dict(pickle.load(f))
        models.append(m.to(device).eval())
    memberships = np.load(os.path.join(log_dir, "models", "memberships.npy"))
    return models, memberships


@torch.no_grad()
def true_class_probs(models, images, labels, batch_size=4096):
    """images in [0, 1]. Returns [n, num_models] softmax probability of the true label."""
    out = []
    for start in range(0, len(images), batch_size):
        x = normalize(images[start : start + batch_size])
        y = labels[start : start + batch_size]
        with torch.autocast("cuda", dtype=torch.float16):
            logits = [m(x) for m in models]
        cols = [F.softmax(l.float(), 1).gather(1, y[:, None]).squeeze(1) for l in logits]
        out.append(torch.stack(cols, 1))
    return torch.cat(out).cpu().numpy()


class RMIAScorer:
    """Offline RMIA (same formula as attacks.run_rmia) for arbitrary transformed queries.

    For a query derived from source image i, the reference signal is the mean over
    the reference models that did NOT train on i, as in attacks.get_rmia_out_signals.
    `pop_probs` holds every model's true-class probability on the population [Z, M].
    """

    def __init__(self, models, memberships, target, refs, pop_probs, offline_a=0.0):
        self.models = models
        self.target = target
        self.refs = list(refs)
        self.memberships = memberships.astype(bool)
        self.pop_probs = pop_probs
        self.target_queries = 0
        self.set_offline_a(offline_a)

    def _mean_x(self, mean_out):
        return (1 + self.offline_a) / 2 * mean_out + (1 - self.offline_a) / 2

    def set_offline_a(self, offline_a):
        self.offline_a = offline_a
        ratio_z = self.pop_probs[:, self.target] / self._mean_x(self.pop_probs[:, self.refs].mean(1))
        self.sorted_ratio_z = np.sort(ratio_z)

    def ref_mask(self, src_idx):
        """[n, len(refs)] bool: which reference models are OUT for each source image."""
        return ~self.memberships[self.refs][:, src_idx].T

    def score_probs(self, probs, src_idx):
        """probs [n, 1 + len(refs)] (target first). Returns the RMIA score per query."""
        mask = self.ref_mask(src_idx)
        mean_out = (probs[:, 1:] * mask).sum(1) / np.maximum(mask.sum(1), 1)
        ratio_x = probs[:, 0] / self._mean_x(mean_out)
        # Fraction of population z with ratio_x / ratio_z > 1
        return np.searchsorted(self.sorted_ratio_z, ratio_x, side="left") / len(self.sorted_ratio_z)

    def score(self, images, labels, src_idx):
        """images [n, 3, 32, 32] in [0, 1] on device. Returns the RMIA score per query."""
        self.target_queries += len(images)
        probs = true_class_probs(
            [self.models[self.target]] + [self.models[r] for r in self.refs], images, labels
        )
        return self.score_probs(probs, src_idx)

    def tune_offline_a(self, images, labels, src_idx, is_in):
        """Grid-search offline_a on point-level AUC, as attacks.tune_offline_a (pseudo-target only)."""
        from sklearn.metrics import roc_auc_score

        probs = true_class_probs(
            [self.models[self.target]] + [self.models[r] for r in self.refs], images, labels
        )
        best = (-1, 0.0)
        for a in np.round(np.arange(0, 1.01, 0.1), 1):
            self.set_offline_a(a)
            best = max(best, (roc_auc_score(is_in, self.score_probs(probs, src_idx)), a))
        self.set_offline_a(best[1])
        return best[1]


class RangeObjective:
    """Maps unit-space points u [n, 4] of n ranges to RMIA scores, never leaving the box."""

    def __init__(self, scorer, spec, images, labels, src_idx, low, high, device):
        self.scorer, self.spec = scorer, spec
        self.images, self.labels, self.src_idx = images, labels, src_idx
        self.low, self.high, self.device = low, high, device

    def theta(self, u):
        theta = self.low + u * (self.high - self.low)
        theta[:, 1] = np.round(theta[:, 1])
        return theta

    def __call__(self, u):
        theta = torch.tensor(self.theta(u), dtype=torch.float32, device=self.device)
        return self.scorer.score(apply_transform(self.images, theta), self.labels, self.src_idx)

    def surrogate(self, u):
        """Mean true-class probability over the reference models only (no target queries).

        Only reference models that did NOT train on the source image are used, so
        the surrogate cannot locate the source image through their memorization.
        """
        theta = torch.tensor(self.theta(u), dtype=torch.float32, device=self.device)
        refs = [self.scorer.models[r] for r in self.scorer.refs]
        probs = true_class_probs(refs, apply_transform(self.images, theta), self.labels)
        mask = self.scorer.ref_mask(self.src_idx)
        return (probs * mask).sum(1) / np.maximum(mask.sum(1), 1)

    def subset(self, mask, scorer=None):
        return RangeObjective(
            scorer or self.scorer, self.spec, self.images[torch.tensor(mask, device=self.device)],
            self.labels[torch.tensor(mask, device=self.device)], self.src_idx[mask],
            self.low[mask], self.high[mask], self.device,
        )
