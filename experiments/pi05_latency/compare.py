"""Report validation rankings, input sensitivity and paired episode errors."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validation(folder, output):
    selection = json.loads((folder / "selection.json").read_text())
    earlier = selection["earlier"]
    final = "step-020000"
    loss = {}
    if (folder / "train.log").exists():
        loss = {
            int(s): float(v)
            for s, v in re.findall(
                r"step=(\d+) validation_loss=([\d.]+)",
                (folder / "train.log").read_text(encoding="utf-8"),
            )
        }
    ref = np.load(folder / "reference.npz")
    mask, target, span = ref["valid"], ref["truth"], ref["span"]
    hold = ref["state"][:, None]

    def error(x, y=target):
        return (np.abs(x - y) / span * 100)[mask].mean()

    print("Validation hold", error(hold))
    validation_ids = json.loads((folder.parent / "splits.json").read_text())[
        "validation"
    ]
    assert len(validation_ids) == 10 and len(mask) == 320
    omissions = {}
    rows = []
    for name, measured in sorted(selection["scores"].items(), key=lambda x: x[1]):
        p = np.load(folder / (name + ".npy"))
        np.testing.assert_allclose(error(p), measured, rtol=1e-5)
        step = int(name.split("-")[1])
        by_pair = (np.abs(p - target) / span * 100).mean(2)
        grouped = np.where(mask, by_pair, 0).reshape(10, -1).sum(1)
        counts = mask.reshape(10, -1).sum(1)
        omissions[step] = (grouped.sum() - grouped) / (counts.sum() - counts)
        rows.append(
            dict(
                step=step,
                validation_mae_pct=measured,
                hold_pct=error(hold),
                first_mae_pct=(np.abs(p[:, 0] - target[:, 0]) / span * 100).mean(),
                training_validation_loss=loss.get(step, ""),
            )
        )
    write_rows(output / "checkpoint-ranking.csv", rows)
    omitted = []
    for i, ep in enumerate(validation_ids):
        winner = min(omissions, key=lambda step: omissions[step][i])
        omitted.append(
            dict(
                omitted_validation_episode=ep,
                best_step=winner,
                best_pct=omissions[winner][i],
                final_pct=omissions[20000][i],
                candidate_pct=omissions[int(earlier.split("-")[1])][i],
            )
        )
    write_rows(output / "omission-check.csv", omitted)
    print(
        "Winners when dropping one validation episode",
        [(r["omitted_validation_episode"], r["best_step"]) for r in omitted],
    )
    print(
        "Top five", [(r["step"], round(r["validation_mae_pct"], 4)) for r in rows[:5]]
    )
    probes = []
    sampling = []
    for name in (final, earlier):
        p = np.load(folder / (name + ".npy"))
        seeds = [p]
        for suffix in (
            "swap-task",
            "swap-images",
            "swap-state",
            "seed-811",
            "seed-812",
        ):
            altered = np.load(folder / f"{name}-{suffix}.npy")
            if suffix.startswith("seed"):
                seeds.append(altered)
            probes.append(
                dict(
                    checkpoint=name,
                    probe=suffix,
                    original_pct=error(p),
                    modified_pct=error(altered),
                    output_change_pct=error(altered, p),
                )
            )
            print(name, suffix, round(error(altered), 4), round(error(altered, p), 4))
        averaged = np.mean(seeds, axis=0)
        sampling.append(
            dict(
                checkpoint=name,
                hold_pct=error(hold),
                seed810=error(p),
                seed811=error(seeds[1]),
                seed812=error(seeds[2]),
                mean_single_pct=np.mean([error(x) for x in seeds]),
                averaged_prediction_pct=error(averaged),
                averaged_first_pct=(
                    np.abs(averaged[:, 0] - target[:, 0]) / span * 100
                ).mean(),
                hold_first_pct=(np.abs(hold[:, 0] - target[:, 0]) / span * 100).mean(),
            )
        )
        print(
            name,
            "mean across seeds",
            np.mean([error(x) for x in seeds]),
            "prediction average",
            error(np.mean(seeds, axis=0)),
        )
    write_rows(output / "input-checks.csv", probes)
    write_rows(output / "sampling-check.csv", sampling)
    return earlier


def paired(test, reference, label, output):
    split = json.loads((test.parent / "splits.json").read_text())
    assert len(split["test"]) == 10 and not set(split["test"]) & set(
        split["validation"] + split["train"]
    )
    rows = []
    pairs = []
    for ep in split["test"]:
        old = np.load(reference / f"episode-{ep}.npz")
        new = np.load(test / f"episode-{ep}.npz")
        for key in ("action", "state", "ids", "span", "task"):
            np.testing.assert_array_equal(old[key], new[key])
        n = len(new["ids"])
        r, c = np.where(np.arange(n)[:, None] + np.arange(50) < n)
        target = new["action"][r + c]
        e = np.stack(
            [
                np.abs(x - target) / new["span"] * 100
                for x in (new["state"][r], old["pred"][r, c], new["pred"][r, c])
            ],
            axis=-1,
        )
        assert np.isfinite(e).all()
        pairs.append((e, c))

        def record(group, x):
            h, f, b = x.reshape(-1, 3).mean(axis=0)
            rows.append(
                dict(
                    group=group,
                    comparisons=len(x),
                    hold_pct=h,
                    step_020000_pct=f,
                    earlier=label,
                    earlier_pct=b,
                    earlier_minus_final_pp=b - f,
                )
            )

        record("episode " + str(ep), e)
    e, c = [np.concatenate(x) for x in zip(*pairs)]
    assert len(e) == 347950
    record("all", e)
    record("first", e[c == 0])
    record("offsets 0-14", e[c < 15])
    record("offsets 35-49", e[c >= 35])
    motion = e[:, :, 0].mean(axis=1)
    record("movement below 5%", e[motion < 5])
    record("movement at least 5%", e[motion >= 5])
    for j, joint in enumerate(
        ["pan", "lift", "elbow", "wrist flex", "wrist roll", "gripper"]
    ):
        record(joint, e[:, j])
    write_rows(output / "paired-test.csv", rows)
    # Resample whole episodes within each task to preserve overlapping windows.
    idx = (
        np.random.default_rng(23).integers(0, 5, (10000, 2, 5))
        + np.array([0, 5])[None, :, None]
    )
    counts = np.array([r["comparisons"] for r in rows[:10]])
    delta = np.array([r["earlier_minus_final_pp"] for r in rows[:10]])
    boot = (delta * counts)[idx].sum((1, 2)) / counts[idx].sum((1, 2))
    print(
        "Earlier wins",
        sum(delta < 0),
        "of 10. Paired episode bootstrap interval",
        np.percentile(boot, [2.5, 97.5]),
    )
    for row in rows[10:]:
        print(
            row["group"],
            *(round(row[k], 4) for k in ("hold_pct", "step_020000_pct", "earlier_pct")),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("diagnosis", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    candidate = validation(args.diagnosis, args.output)
    if args.reference:
        paired(
            args.diagnosis.with_name(
                args.diagnosis.name.replace("diagnosis-", "test-")
            ),
            args.reference,
            candidate,
            args.output,
        )
