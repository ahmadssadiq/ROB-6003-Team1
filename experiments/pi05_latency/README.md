# SO-101 remote latency check

Run this from the Ubuntu machine on the network you plan to use for deployment. The client replays episode 42 of the original unmodified roomrunner_stack LeRobot v3 archive. It never opens a robot device. The base model outputs are for timing only. They are uncalibrated and must never be sent to motors.

## Prepare Torch once

In the Torch OnDemand shell, use the existing environment if available. For a fresh environment run the following first.

```bash
mkdir -p /scratch/$USER/roomrunner_latency
cd /scratch/$USER/roomrunner_latency
python3 -m venv env
env/bin/pip install uv
env/bin/uv pip install --python env/bin/python --cache-dir cache 'lerobot[pi]==0.7.1'
```

Stage the public model and tokenizer in scratch before requesting a GPU.

```bash
cd /scratch/$USER/roomrunner_latency
HF_HOME="$PWD/cache/hf" env/bin/hf download lerobot/pi05_base config.json model.safetensors --local-dir weights
curl -fL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model -o tokenizer.tmp && mv tokenizer.tmp tokenizer.model
```

## Run from Ubuntu

From this directory with the extracted dataset on Ubuntu, replace the path and NetID below. Complete NYU device login in your terminal when prompted.

```bash
python3 -m venv ~/.venvs/pi05-replay
source ~/.venvs/pi05-replay/bin/activate
pip install av duckdb numpy opencv-python-headless
DATA=/path/to/roomrunner_stack
NETID=your_netid
python replay.py "$DATA" --netid "$NETID"
```

The default command validates the sample and lists your queue. The following command checks the queue again and requests one GPU for up to 12 minutes only if it is empty. Run one instance at a time. Slurm queue wait is additional.

```bash
python replay.py "$DATA" --netid "$NETID" --submit
```

The test uses SSH standard input/output without opening a network listener. It resizes both frames to 224x224, encodes JPEG at quality 85 and sends the pair with six joint values and the task. It skips three warmups and measures 50 sequential requests. End-to-end includes encoding, transport, server processing and response validation. Camera capture, disk reads, startup, motor control and real-time scheduling are excluded. The server column includes image decoding, preprocessing, model execution and copying results back to CPU. Compare high-percentile round trips against available playback time before attempting live control.

Check active jobs with `squeue -u "$USER"` and job history with `sacct --starttime today` on Torch.
