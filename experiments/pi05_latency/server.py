import base64
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import time
from io import BytesIO

import numpy as np
import sentencepiece
import torch
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from PIL import Image

print(torch.cuda.get_device_name(), flush=True)
config = PI05Config.from_pretrained("weights")
config.device = "cuda"
config.dtype = torch.bfloat16
run_dir = os.getenv("PI05_RUN")
if run_dir:
    config.output_features["action"].shape = (6,)
    config.input_features["observation.state"].shape = (6,)

log = io.StringIO()
with contextlib.redirect_stdout(log):
    policy = (
        PI05Policy.from_pretrained("weights", config=config, local_files_only=True)
        .to("cuda")
        .eval()
    )
print(log.getvalue(), file=sys.stderr)
if "All keys loaded successfully" not in log.getvalue() or any(
    marker in log.getvalue().lower()
    for marker in (
        "could not load",
        "error loading",
        "failed to load",
        "random initialization",
    )
):
    raise RuntimeError("Checkpoint load failed")
tok = sentencepiece.SentencePieceProcessor(model_file="tokenizer.model")
if run_dir:
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    run = Path(run_dir)
    checkpoint = run / (run / "best.txt").read_text().strip()
    model = PeftModel.from_pretrained(
        policy, str(checkpoint), is_trainable=False
    ).eval()
    saved = load_file(str(checkpoint / "adapter_model.safetensors"))
    actual = get_peft_model_state_dict(model, save_embedding_layers=False)
    assert actual.keys() == saved.keys()
    assert all(torch.equal(actual[k].cpu(), saved[k]) for k in saved)
    print("Verified", len(saved), "adapter tensors", checkpoint, flush=True)
    policy = model.get_base_model().eval()
    stats = json.loads((run / "stats.json").read_text())["observation.state"]
    torch.manual_seed(42)
else:
    stats = json.loads(sys.stdin.readline())
low = np.array(stats["q01"])
high = np.array(stats["q99"])


def predict(line):
    start = time.perf_counter()
    frames, state, task = json.loads(line)
    vals = np.clip(2 * (np.array(state) - low) / (high - low + 1e-6) - 1, -1, 1)
    bins = np.digitize(np.pad(vals, (0, 26)), np.linspace(-1, 1, 257)[:-1]) - 1
    prompt = f"Task: {task}, State: {' '.join(map(str, bins))};\nAction: "
    ids = tok.encode(prompt, add_bos=True)
    length = config.tokenizer_max_length
    batch = {
        OBS_LANGUAGE_TOKENS: torch.tensor(
            [(ids + [0] * length)[:length]], device="cuda"
        ),
        OBS_LANGUAGE_ATTENTION_MASK: torch.arange(length, device="cuda")[None, :]
        < len(ids),
    }
    for camera, data in zip(["base_0_rgb", "left_wrist_0_rgb"], frames):
        rgb = np.array(Image.open(BytesIO(base64.b64decode(data))).convert("RGB"))
        batch["observation.images." + camera] = (
            torch.from_numpy(rgb).permute(2, 0, 1)[None].to("cuda").float() / 255
        )
    with torch.inference_mode():
        actions = policy.predict_action_chunk(batch)[0, :, :6].float().cpu().tolist()
    return dict(actions=actions, ms=(time.perf_counter() - start) * 1000)


print("READY", flush=True)
for line in sys.stdin:
    if run_dir and line.strip() == "TEST":
        from heldout import evaluate

        evaluate(policy, run)
        break
    print("RESULT " + json.dumps(predict(line), allow_nan=False), flush=True)
