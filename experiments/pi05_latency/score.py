"""Summarize offline chunks against raw actions and a fixed-state prediction."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def score(folder, output):
    output.mkdir(exist_ok=True, parents=True)
    test = json.loads((folder.parent / "splits.json").read_text())["test"]
    assert len(set(test)) == 10
    rows = []
    details = []
    for ep in test:
        with np.load(folder / f"episode-{ep}.npz") as data:
            p, a, s, span = [data[k] for k in ("pred", "action", "state", "span")]
            n = len(a)
            assert p.shape == (n, 50, 6) and np.isfinite(p).all()
            assert np.all(np.diff(data["ids"]) == 1)
            ix = np.arange(n)[:, None] + np.arange(50)
            valid = ix < n
            truth = a[ix.clip(max=n - 1)]
            err = np.abs(p - truth)
            baseline = np.abs(s[:, None, :] - truth)
            details.append((ep, str(data["task"]), err, baseline, valid, span))
    assert sum(len(x[2]) for x in details) == 7204

    def report(label, task, group, horizon=None):
        def combine(index):
            return np.concatenate(
                [
                    d[index][
                        d[4] if horizon is None else (d[4] & (np.arange(50) == horizon))
                    ]
                    for d in group
                ]
            ).astype(float)

        e, b = combine(2), combine(3)
        assert all(np.array_equal(d[5], span) for d in group)
        model = (e / span).mean() * 100
        hold = (b / span).mean() * 100
        row = dict(
            group=label,
            task=task,
            frame_offset="all" if horizon is None else horizon,
            observations=sum(len(x[2]) for x in group),
            valid_pairs=len(e),
            normalized_mae_pct=model,
            hold_mae_pct=hold,
            relative_improvement_pct=100 * (1 - model / hold),
            raw_mae=e.mean(),
            raw_rmse=np.sqrt((e**2).mean()),
            hold_raw_mae=b.mean(),
        )
        for i, name in enumerate(
            ["pan", "lift", "elbow", "wrist_flex", "wrist_roll", "gripper"]
        ):
            row[name + "_mae"] = e[:, i].mean()
            row[name + "_hold_mae"] = b[:, i].mean()
        rows.append(row)
        if horizon in (None, 0, 9, 24, 49):
            print(
                label,
                task,
                horizon,
                len(e),
                round(model, 3),
                round(hold, 3),
                round(row["relative_improvement_pct"], 2),
            )

    report("overall", "both", details)
    for task in sorted({d[1] for d in details}):
        report("task", task, [d for d in details if d[1] == task])
    for d in details:
        report(d[0], d[1], [d])
    for i in range(50):
        report("horizon", "both", details, i)
    with (output / "pi05-heldout.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score(args.folder, args.output)
