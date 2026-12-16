import argparse
import base64
import json
import shlex
import subprocess
import time
from pathlib import Path

import av
import cv2
import duckdb
import numpy as np


# The released RoomRunner archive places episode 42 first in shard 010.
def observations(root):
    path = root / "data/chunk-000/file-010.parquet"
    rows = duckdb.execute(
        'SELECT frame_index, "observation.state" FROM read_parquet(?) WHERE episode_index=42 ORDER BY frame_index',
        [str(path)],
    ).fetchall()
    if [index for index, _ in rows] != list(range(605)):
        raise ValueError("Expected the original 605-frame RoomRunner episode 42")
    views = []
    for name in ("front", "wrist"):
        path = root / f"videos/observation.images.{name}/chunk-000/file-010.mp4"
        with av.open(str(path)) as video:
            frames = []
            for index, frame in enumerate(video.decode(video=0)):
                if index % 10 == 0:
                    frames.append(frame.to_ndarray(format="bgr24"))
                if len(frames) == 53:
                    break
            if len(frames) != 53:
                raise ValueError(f"Incomplete {name} video")
            views.append(frames)
    return [(a, b, rows[i * 10][1]) for i, (a, b) in enumerate(zip(*views))]


def packet(sample):
    front, wrist, state = sample
    images = []
    for frame in (front, wrist):
        frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("JPEG encoding failed")
        images.append(base64.b64encode(data).decode())
    return (
        json.dumps(
            [images, state, "Stack the red cube on top of the yellow cube."],
            allow_nan=False,
        ).encode()
        + b"\n"
    )


def remote_command(run_id=None, ensemble=False):
    server = Path(__file__).with_name("server.py").read_text(encoding="utf-8")
    source = server
    extra = "unset PI05_RUN"
    options = "--job-name=pi05-replay --time=00:12:00 --mem=48G --cpus-per-task=4"
    if run_id is not None:
        extra = f"""export PI05_RUN=runs/pi05-{int(run_id)} HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
test -s "$PI05_RUN/best.txt"
test -s "$PI05_RUN/$(cat "$PI05_RUN/best.txt")/adapter_model.safetensors"
test -s heldout.py
test -s roomrunner_data.py
test -s train.py"""
        options = "--job-name=pi05-test --constraint=a100 --time=00:40:00 --mem=80G --cpus-per-task=8"
    if ensemble:
        if run_id is None:
            raise ValueError("Ensemble requires a training run")
        extra += '\nexport PI05_ENSEMBLE=1\ntest -s training_limits.npy\ntest -s filter_actions.py\ntest "$(cat "$PI05_RUN/best.txt")" = step-020000'
        options = "--job-name=pi05-avg --constraint=a100 --time=00:55:00 --mem=80G --cpus-per-task=8"
    return f"""set -eu
export PATH="/opt/slurm/bin:$PATH"
cd /scratch/$USER/roomrunner_latency
unset PI05_ENSEMBLE
test -x env/bin/python
test -s weights/model.safetensors
test -s weights/config.json
test -s tokenizer.model
{extra}
jobs=$(squeue -h -u "$USER")
if [ -n "$jobs" ]; then
    echo "Existing jobs, stopping: $jobs" >&2
    exit 1
fi
echo QUEUE_CLEAR
exec srun --account=torch_pr_1478_tandon_priority --gres=gpu:1 {options} env/bin/python -u -c {shlex.quote(source)}"""


def response(stream, prefix):
    for line in stream:
        if line.startswith(prefix):
            return line[len(prefix) :]
        print(line.decode(errors="replace").strip(), flush=True)
    raise RuntimeError("Remote stream closed before the expected response")


def benchmark(process, samples):
    response(process.stdout, b"READY")
    results = []
    for index, sample in enumerate(samples):
        start = time.perf_counter()
        message = packet(sample)
        encoded = time.perf_counter()
        process.stdin.write(message)
        process.stdin.flush()
        result = json.loads(response(process.stdout, b"RESULT "))
        actions = np.asarray(result["actions"])
        if actions.shape != (50, 6) or not np.isfinite(actions).all():
            raise ValueError("Invalid action chunk")
        end = time.perf_counter()
        if index >= 3:
            results.append(
                [(encoded - start) * 1000, result["ms"], (end - start) * 1000]
            )
    print("Milliseconds: encode / server / end-to-end")
    for percentile in (50, 95, 100):
        print(f"p{percentile}", np.percentile(results, percentile, axis=0).round(2))


def paired_benchmark(process, samples, output):
    response(process.stdout, b"READY")
    rows = []
    for i, obs in enumerate(samples):
        for triple in (i % 2, 1 - i % 2):
            start = time.perf_counter()
            data = (b"TRIPLE " if triple else b"") + packet(obs)
            encoded = time.perf_counter()
            process.stdin.write(data)
            process.stdin.flush()
            res = json.loads(response(process.stdout, b"RESULT "))
            actions = np.asarray(res["actions"])
            if actions.shape != (50, 6) or not np.isfinite(actions).all():
                raise ValueError("Invalid chunk")
            elapsed = (time.perf_counter() - start) * 1000
            enc = (encoded - start) * 1000
            if i >= 3:
                rows.append(
                    [i, triple, enc, res["ms"], elapsed - enc - res["ms"], elapsed]
                )
    r = np.array(rows)
    np.savetxt(
        output,
        r,
        delimiter=",",
        header="sample,filtered_triple,encode_ms,server_ms,transport_and_overhead_ms,total_ms",
        comments="",
    )
    for mode in (0, 1):
        print(mode, np.percentile(r[r[:, 1] == mode, 2:], [50, 95, 100], axis=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--netid", required=True)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument(
        "--paired-latency",
        type=Path,
        help="Run paired replay and three-sample test, writing timing CSV here",
    )
    parser.add_argument(
        "--run-id",
        type=int,
        help="Training job ID for tuned replay and held-out evaluation",
    )
    args = parser.parse_args()
    if not args.netid.isalnum():
        parser.error("Expected an NYU NetID")
    samples = observations(args.dataset)
    stats = json.loads((args.dataset / "meta/stats.json").read_text())[
        "observation.state"
    ]
    print(
        "Replay samples:",
        len(samples),
        "First request bytes:",
        len(packet(samples[0])),
        flush=True,
    )
    host = args.netid + "@login.torch.hpc.nyu.edu"
    ssh = [
        "ssh",
        "-T",
        "-o",
        "PreferredAuthentications=keyboard-interactive",
        "-o",
        "ServerAliveInterval=30",
        host,
    ]
    if not args.submit:
        subprocess.run(ssh + ['/opt/slurm/bin/squeue -u "$USER"'], check=True)
        return
    with subprocess.Popen(
        ssh + [remote_command(args.run_id, args.paired_latency is not None)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as process:
        try:
            if args.run_id is None:
                process.stdin.write(json.dumps(stats, allow_nan=False).encode() + b"\n")
                process.stdin.flush()
            if args.paired_latency is not None:
                paired_benchmark(process, samples, args.paired_latency)
            else:
                benchmark(process, samples)
            if args.run_id is not None:
                process.stdin.write(b"TEST\n")
                process.stdin.flush()
                for line in process.stdout:
                    print(line.decode(errors="replace").strip(), flush=True)
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError("SSH or Slurm failed")


if __name__ == "__main__":
    main()
