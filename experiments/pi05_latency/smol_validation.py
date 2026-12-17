"""Fixed held-out validation rollout metrics for RoomRunner SmolVLA."""

import math
import numpy as np
import torch
from filter_actions import limit


def continuation_lr(step):
    offset = step - 20000
    if not 1 <= offset <= 40000:
        raise ValueError(step)
    if offset <= 500:
        return 2.5e-6 + (1e-5 - 2.5e-6) * offset / 500
    return 1e-6 + 4.5e-6 * (1 + math.cos(math.pi * (offset - 500) / 39500))


def measure(draws, state, truth, valid, span, bounds):
    if draws.shape != (len(state), 3, 50, 6) or not np.isfinite(draws).all():
        raise ValueError("Malformed action predictions")
    mean = draws.mean(1)
    bounded = limit(mean, state, bounds)

    def error(x):
        return np.abs(x - truth) * 100 / span

    e = error(bounded)
    return dict(
        frames=len(state),
        pairs=int(valid.sum()),
        single_pct=float(error(draws[:, 0])[valid].mean()),
        mean3_pct=float(error(mean)[valid].mean()),
        bounded_pct=float(e[valid].mean()),
        first_pct=float(e[:, 0].mean()),
        first15_pct=float(e[:, :15][valid[:, :15]].mean()),
        joint_pct=e[valid].mean(0).tolist(),
        gripper_pct=float(e[valid][:, 5].mean()),
        hold_pct=float(error(state[:, None])[valid].mean()),
    )


@torch.no_grad()
def evaluate(policy, batch, meta, split, ends, stats, states, actions, span, bounds):
    policy.eval()
    mu, sd = [np.array(stats["action"][k]) for k in ("mean", "std")]
    sm, ss = [np.array(stats["observation.state"][k]) for k in ("mean", "std")]
    result = []
    with (
        torch.random.fork_rng(devices=[0]),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        torch.manual_seed(739)
        for ep in split["validation"]:
            m = meta[ep]
            ix = np.arange(m["dataset_from_index"], m["dataset_to_index"])
            plan = []
            for i in range(0, len(ix), 16):
                b = batch(ix[i : i + 16])
                obs = {
                    k: v.repeat_interleave(3, 0)
                    for k, v in b.items()
                    if k.startswith("observation.")
                }
                pred = policy.predict_action_chunk(obs).float().cpu().numpy()
                plan.append(pred.reshape(-1, 3, 50, 6) * sd + mu)
            pos = ix[:, None] + np.arange(50)
            valid = pos <= ends[ix, None]
            truth = actions[np.minimum(pos, ends[ix, None])] * sd + mu
            row = measure(
                np.concatenate(plan), states[ix] * ss + sm, truth, valid, span, bounds
            )
            row.update(episode=ep, task=m["tasks"][0])
            print("validation episode", ep, row["bounded_pct"], flush=True)
            result.append(row)
    assert len(result) == 10 and sum(r["frames"] for r in result) == 7870
    summary = {}
    for k in result[0]:
        if not k.endswith("_pct"):
            continue
        weights = [
            r["pairs"]
            if k not in ("first_pct", "first15_pct")
            else r["frames"]
            if k == "first_pct"
            else r["frames"] * 15 - 105
            for r in result
        ]
        summary[k] = np.average(
            [r[k] for r in result], axis=0, weights=weights
        ).tolist()
    summary["episodes"] = result
    summary["beats_hold"] = sum(r["bounded_pct"] < r["hold_pct"] for r in result)
    return summary
