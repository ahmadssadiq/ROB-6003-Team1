"""Compare adapters using shared validation observations and diffusion noise."""

import json
import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from train import load_model, encode, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
from roomrunner_data import dataset, load_frames
from heldout import evaluate


def main(run):
    out = run / ("diagnosis-" + os.environ["SLURM_JOB_ID"])
    out.mkdir()
    print("GPU", torch.cuda.get_device_name(), out)
    model, config = load_model()
    model.eval()
    policy = model.get_base_model()

    def select(path):
        weights = load_file(str(path / "adapter_model.safetensors"))
        set_peft_model_state_dict(model, weights)
        active = get_peft_model_state_dict(model, save_embedding_layers=False)
        assert active.keys() == weights.keys() and all(
            torch.equal(active[k].cpu(), v) for k, v in weights.items()
        )

    root = Path("roomrunner_stack")
    meta, splits, _, states, _, ends, stats = dataset(root)
    assert splits == json.loads((run / "splits.json").read_text())
    assert stats == json.loads((run / "stats.json").read_text())
    targets = [meta[i] for i in splits["validation"]]
    assert len(targets) == 10
    rng = np.random.default_rng(810)
    ids = np.concatenate(
        [
            np.sort(
                rng.choice(
                    np.arange(m["dataset_from_index"], m["dataset_to_index"]),
                    32,
                    replace=False,
                )
            )
            for m in targets
        ]
    )
    frame_data = load_frames(root, targets, len(states))
    images = (
        torch.from_numpy(frame_data[ids]).cuda().permute(0, 1, 4, 2, 3).float() / 255
    )
    del frame_data
    tasks = {m["tasks"][0] for m in targets}
    assert len(tasks) == 2
    swapped = [dict(m, tasks=list(tasks - set(m["tasks"]))) for m in targets]

    def prompts(records):
        t, m = encode(states, records, config.tokenizer_max_length)
        return t[ids], m[ids]

    tokens, masks = prompts(targets)
    reverse = prompts(swapped)
    raw = duckdb.execute(
        'SELECT "observation.state",action FROM read_parquet(?) ORDER BY "index"',
        [str(root / "data/*/*.parquet")],
    ).fetchall()
    state, action = np.asarray(raw, dtype=np.float32).transpose(1, 0, 2)
    low, high = [np.asarray(stats["action"][k]) for k in ("q01", "q99")]
    span = high - low
    ix = ids[:, None] + np.arange(50)
    valid = ix <= ends[ids, None]
    truth = action[np.minimum(ix, ends[ids, None])]

    def error(pred):
        return float((np.abs(pred - truth) / span)[valid].mean() * 100)

    print("Hold", error(state[ids, None]))
    shuffled = np.arange(len(ids)).reshape(-1, 32)[:, ::-1].copy().flatten()

    @torch.inference_mode()
    def predict(label, views=images, language=(tokens, masks), seed=810):
        torch.manual_seed(seed)
        chunks = []
        for i in range(0, len(ids), 32):
            j = slice(i, i + 32)
            batch = {
                "observation.images.base_0_rgb": views[j, 0],
                "observation.images.left_wrist_0_rgb": views[j, 1],
                OBS_LANGUAGE_TOKENS: language[0][j],
                OBS_LANGUAGE_ATTENTION_MASK: language[1][j],
            }
            chunks.append(
                policy.predict_action_chunk(batch)[:, :, :6].float().cpu().numpy()
            )
        pred = (np.concatenate(chunks) + 1) * (span + 1e-6) / 2 + low
        assert pred.shape == truth.shape and np.isfinite(pred).all()
        np.save(out / (label + ".npy"), pred.astype(np.float32))
        print(label, error(pred), flush=True)
        return pred

    np.savez(
        out / "reference.npz",
        ids=ids,
        valid=valid,
        truth=truth,
        span=span,
        state=state[ids],
    )
    final = run / "step-020000"
    scores = {}
    for path in sorted(run.glob("step-*"), reverse=True):
        select(path)
        scores[path.name] = error(predict(path.name))
    best = min((k for k in scores if k != final.name), key=scores.get)
    (out / "selection.json").write_text(
        json.dumps(dict(scores=scores, earlier=best), indent=2)
    )
    print("Earlier candidate", best)
    for path in (final, run / best):
        select(path)
        predict(path.name + "-swap-task", language=reverse)
        predict(path.name + "-swap-images", views=images[shuffled])
        predict(path.name + "-swap-state", language=(tokens[shuffled], masks[shuffled]))
        for seed in (811, 812):
            predict(path.name + f"-seed-{seed}", seed=seed)
    select(run / best)
    evaluate(policy, run)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
