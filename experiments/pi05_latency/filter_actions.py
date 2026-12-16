"""Offline command filtering. Empirical limits are not hardware safety limits."""

import numpy as np


def train_limits(action, episodes, train):
    parts = [action[episodes == ep] for ep in train]
    all_actions = np.concatenate(parts)
    speed = np.concatenate([np.abs(np.diff(p, axis=0)) for p in parts])
    return np.stack(
        [all_actions.min(0), all_actions.max(0), np.quantile(speed, 0.999, axis=0)]
    )


def smooth(current, previous, stride):
    out = current.copy()
    if previous is not None:
        out[..., :-stride, :] = (
            0.6 * current[..., :-stride, :] + 0.4 * previous[..., stride:, :]
        )
    return out


def limit(pred, state, bounds):
    lo, hi, speed = bounds
    out = np.empty_like(pred)
    prior = np.clip(state, lo, hi)
    for i in range(pred.shape[-2]):
        prior = np.clip(
            pred[..., i, :],
            np.maximum(lo, prior - speed),
            np.minimum(hi, prior + speed),
        )
        out[..., i, :] = prior
    return out
