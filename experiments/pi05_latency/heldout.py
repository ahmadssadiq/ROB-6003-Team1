"""Offline open-loop action chunk evaluation. No robot devices are accessed."""

import json
import os
from pathlib import Path

import duckdb
import numpy as np
import torch
from train import encode, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
from roomrunner_data import dataset, load_frames


@torch.inference_mode()
def evaluate(policy, run, draws=1):
    root = Path("roomrunner_stack")
    meta, splits, indices, states, _, ends, stats = dataset(root)
    assert splits == json.loads((run / "splits.json").read_text())
    assert stats == json.loads((run / "stats.json").read_text())
    targets = [meta[i] for i in splits["test"]]
    assert len(targets) == 10 and len(indices["test"]) == 7204
    assert not set(splits["test"]).intersection(splits["train"] + splits["validation"])
    raw = duckdb.execute(
        'SELECT "observation.state", action FROM read_parquet(?) ORDER BY "index"',
        [str(root / "data/*/*.parquet")],
    ).fetchall()
    raw_state, raw_action = np.asarray(raw, dtype=np.float32).transpose(1, 0, 2)
    tokens, masks = encode(states, targets, policy.config.tokenizer_max_length)
    frames = load_frames(root, targets, len(states))
    low, high = [np.asarray(stats["action"][key]) for key in ("q01", "q99")]
    result = run / (
        ("test-" if draws == 1 else "ensemble-") + os.environ["SLURM_JOB_ID"]
    )
    result.mkdir()
    torch.manual_seed(739)
    size = 32 if draws == 1 else 10
    for m in targets:
        episode = m["episode_index"]
        ids = np.arange(m["dataset_from_index"], m["dataset_to_index"])
        predictions = []
        for i in range(0, len(ids), size):
            ix = ids[i : i + size]
            images = (
                torch.from_numpy(frames[ix]).cuda().permute(0, 1, 4, 2, 3).float() / 255
            )
            batch = {
                "observation.images.base_0_rgb": images[:, 0],
                "observation.images.left_wrist_0_rgb": images[:, 1],
                OBS_LANGUAGE_TOKENS: tokens[ix],
                OBS_LANGUAGE_ATTENTION_MASK: masks[ix],
            }
            if draws > 1:
                batch = {k: v.repeat_interleave(draws, dim=0) for k, v in batch.items()}
            pred = policy.predict_action_chunk(batch)[:, :, :6].float().cpu().numpy()
            assert pred.shape == (len(ix) * draws, 50, 6) and np.isfinite(pred).all()
            predictions.append(pred)
        # Undo training quantile normalization without clipping predictions or labels.
        predicted = (np.concatenate(predictions) + 1) * (high - low + 1e-6) / 2 + low
        samples = predicted.reshape(len(ids), draws, 50, 6).astype(np.float32)
        predicted = samples.mean(1)
        future = ids[:, None] + np.arange(50)
        valid = future <= ends[ids, None]
        truth = raw_action[np.minimum(future, ends[ids, None])]
        hold = raw_state[ids, None, :]
        np.savez(
            result / f"episode-{episode}.npz",
            task=m["tasks"][0],
            ids=ids,
            pred=predicted.astype(np.float32),
            action=raw_action[ids],
            state=raw_state[ids],
            span=high - low,
            **({"samples": samples} if draws > 1 else {}),
        )
        print(
            "episode",
            episode,
            len(ids),
            "mae",
            np.abs(predicted - truth)[valid].mean(),
            "hold",
            np.abs(hold - truth)[valid].mean(),
            flush=True,
        )
    print("Complete", result)
