"""Serve one fixed SmolVLA checkpoint inside the Torch allocation."""

import base64
import io
import json
from pathlib import Path
import sys
import time

import draccus
import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

from filter_actions import limit
from models import MODELS


def serve(name):
    if not name.startswith("smol"):
        raise ValueError(name)
    path = Path("runs") / MODELS[name]
    data = json.loads((path / "config.json").read_text())
    if (
        data.pop("type") != "smolvla"
        or data["load_vlm_weights"]
        or data["chunk_size"] != 50
    ):
        raise ValueError("Unexpected SmolVLA config")
    cfg = draccus.decode(SmolVLAConfig, data)
    cfg.device = "cuda"
    policy = SmolVLAPolicy(cfg).cuda()
    policy.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    policy.eval()
    policy.reset()
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    stats = json.loads((path.parent / "stats.json").read_text())
    bounds = np.load("training_limits.npy")

    def norm(key):
        mu, sd = [np.asarray(stats[key][k], dtype=float) for k in ("mean", "std")]
        if (
            mu.shape != (6,)
            or sd.shape != (6,)
            or not np.isfinite([mu, sd]).all()
            or (sd <= 0).any()
        ):
            raise ValueError("Invalid normalization")
        return mu, sd

    sm, sd = norm("observation.state")
    am, ad = norm("action")
    torch.manual_seed(42)
    print(f"READY {path.relative_to('runs')} bounded3", flush=True)
    for line in sys.stdin:
        if line.strip() == "UNLOAD":
            return
        start = time.perf_counter()
        if not line.startswith("TRIPLE "):
            raise ValueError("Invalid request")
        frames, state, task = json.loads(line[7:])
        state = np.asarray(state, dtype=float)
        if len(frames) != 2 or state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("Invalid observation")
        tokens = tokenizer(
            [task + "\n"],
            max_length=cfg.tokenizer_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        batch = {
            "observation.state": torch.tensor(
                (state - sm) / sd, device="cuda", dtype=torch.float32
            )[None],
            OBS_LANGUAGE_TOKENS: tokens["input_ids"].cuda(),
            OBS_LANGUAGE_ATTENTION_MASK: tokens["attention_mask"].bool().cuda(),
        }
        for i, frame in enumerate(frames, 1):
            rgb = np.array(
                Image.open(io.BytesIO(base64.b64decode(frame))).convert("RGB")
            )
            if rgb.shape != (224, 224, 3):
                raise ValueError("Invalid frame")
            batch[f"observation.images.camera{i}"] = (
                torch.from_numpy(rgb).cuda().permute(2, 0, 1)[None].float() / 255
            )
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            draws = (
                policy.predict_action_chunk(
                    {k: v.repeat_interleave(3, 0) for k, v in batch.items()}
                )
                .float()
                .cpu()
                .numpy()
            )
        if draws.shape != (3, 50, 6) or not np.isfinite(draws).all():
            raise ValueError("Invalid policy output")
        actions = limit((draws * ad + am).mean(0), state, bounds)
        result = dict(actions=actions.tolist(), ms=(time.perf_counter() - start) * 1000)
        print("RESULT " + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    serve(sys.argv[1])
