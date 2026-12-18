# SO-101 remote latency check

For the 35k checkpoint on Ubuntu and SmolVLA fine-tuning, follow [the deployment guide](DEPLOY.md).

Run this from the Ubuntu machine on the network you plan to use for deployment. The client replays episode 42 of the original unmodified roomrunner_stack LeRobot v3 archive. It never opens a robot device. The base model outputs are for timing only. They are uncalibrated and must never be sent to motors.

## Prepare Torch once

In the Torch OnDemand shell, use the existing environment if available. For a fresh environment run the following first.

```bash
mkdir -p /scratch/$USER/roomrunner_latency
cd /scratch/$USER/roomrunner_latency
python3 -m venv env
env/bin/pip install uv
env/bin/uv pip install --python env/bin/python --cache-dir cache 'lerobot[pi]==0.7.1' peft==0.22.0 av duckdb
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

## Fine-tune on Torch

Copy train.py, roomrunner_data.py, train.sbatch and submit.sh with LF endings into the same scratch directory. Extract the original archive there so that roomrunner_stack/meta/info.json exists. This loader expects the original 100 episodes at 30 Hz with front and wrist cameras. It reads the separate camera timestamps and repeats the final available frame when a recording ends one frame early.

Once replay succeeds and exits, run the following in a Torch shell. Run only one submitter. The script checks for any queued or running job immediately before submission.

```bash
cd /scratch/$USER/roomrunner_latency
bash submit.sh
squeue -u "$USER"
```

Use the returned job ID in place of JOBID.

```bash
tail -f pi05-JOBID.log
sacct -j JOBID --format=JobID,State,Elapsed,ExitCode
cat runs/pi05-JOBID/best.txt
```

The job requests one H100 for up to 24 hours. It decodes both cameras into host memory once. LoRA rank 16 adapts the expert attention and action/time projections. Each of 20,000 updates samples 16 training frames with replacement in four microbatches. The learning rate ramps to 1e-5 over 250 updates. Targets are 50 absolute six-joint action vectors with masking past episode boundaries.

The seeded split holds out five episodes per task for validation and another five per task for testing. Training-only quantiles, episode IDs and model configuration are saved alongside adapter checkpoints. Validation uses a fixed 64-frame sample and fixed noise. Use best.txt to find the lowest sampled validation loss. For interrupted runs, pass `--resume runs/pi05-JOBID/step-002000` to submit.sh with an actual complete checkpoint directory. Preserve the original base weights, tokenizer and stats.json.

## Evaluate the tuned checkpoint

The default replay measures the base policy. To test a training run, also stage heldout.py, score.py and the current roomrunner_data.py on Torch. Run this command from the laptop using the training job ID. Keep the SSH session open through the final completion message.

```bash
python replay.py "$DATA" --netid "$NETID" --run-id "$TRAIN_JOB_ID" --submit
```

One A100 allocation runs both phases. First it checks every adapter tensor against the selected checkpoint and times the same episode 42 JPEG replay with the training state quantiles. The model uses unmerged LoRA. Then it generates one 50-step prediction at each held-out frame with the recorded state, task and decoded RGB inputs. Batch size is 32 and the sampling seed is 739. This is offline evaluation without robot control.

After completion, run the following on Torch using the training and evaluation job IDs.

```bash
cd /scratch/$USER/roomrunner_latency
env/bin/python score.py "runs/pi05-$TRAIN_JOB_ID/test-$TEST_JOB_ID" .
```

The CSV aggregates predictions over valid observation and future-frame pairs. Each joint's normalized absolute error is divided by its training 99th minus 1st percentile range and expressed as a percentage. The baseline repeats the observed state. Raw errors are in recorded units. Horizon 0 is the current action and 49 is the last prediction. Overlapping windows are correlated. Errors measure agreement with demonstrations and cannot establish physical stacking success.

## Compare saved adapters

Stage diagnose.py and compare.py alongside the training and evaluation code on Torch. The diagnostic script uses all saved adapters from one run. The following example checks the queue immediately before requesting one GPU. Use a single submitter and replace TRAIN_JOB_ID with the numeric training job ID.

```bash
cd /scratch/$USER/roomrunner_latency
export PATH="/opt/slurm/bin:$PATH"
if jobs=$(squeue -h -u "$USER") && [ -z "$jobs" ]; then
    sbatch --account=torch_pr_1478_tandon_priority --job-name=pi05-diag \
      --constraint=a100 --gres=gpu:1 --time=00:55:00 --mem=80G --cpus-per-task=8 \
      -o diag-%j.log --wrap='HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 env/bin/python -u diagnose.py runs/pi05-TRAIN_JOB_ID'
fi
```

The script checks the saved splits and quantiles and verifies each adapter tensor after loading. It ranks generated-action errors on 32 sampled observations per validation episode with a shared seed. It selects the best earlier adapter before using any test labels for scoring. It separately probes the final and selected earlier adapters with swapped task text, reversed observation order within each episode for images or state, and two additional noise seeds. These substitutions measure sensitivity and can create inconsistent inputs. They are not realistic robot trajectories.

For the paired comparison, supply the prior final-model test directory from the same run. The resampling interval uses whole episodes within task, conditional on the selected checkpoints. It does not capture selection or sampling-seed uncertainty. Replace the three job IDs below.

```bash
run=runs/pi05-TRAIN_JOB_ID
env/bin/python compare.py "$run/diagnosis-DIAGNOSTIC_JOB_ID" comparison --reference "$run/test-FINAL_TEST_JOB_ID"
```

## Test three samples per observation

Use the current heldout.py, filter_actions.py, window_eval.py and train.py on Torch. Set TRAIN_JOB_ID to the original training job number. From the scratch directory, generate the empirical bounds from the training episodes only. The experiment assumes the run's best.txt names step-020000.

```bash
env/bin/python -c 'import json,sys,numpy as np; from pathlib import Path; from window_eval import limits; np.save("training_limits.npy", limits(Path("roomrunner_stack"),json.loads(Path(sys.argv[1]).read_text())))' "runs/pi05-$TRAIN_JOB_ID/splits.json"
```

Run the following from the laptop. The queue guard covers pending and running jobs. Only one A100 allocation is requested. Keep the connection open during both phases.

```bash
python replay.py "$DATA" --netid "$NETID" --run-id "$TRAIN_JOB_ID" --paired-latency paired-latency.csv --submit
```

The first phase alternates a single draw and a batched three-draw mean on the same 53 observations from episode 42. Both skip three warmups. Each response contains 50 vectors. The three-draw path blends 60% current and 40% previous predictions where they overlap at stride 10, then applies the training min/max and the 99.9th percentile of within-episode absolute command changes per frame. These are empirical offline constraints. They do not establish robot hardware limits. The single-draw response stays in model coordinates for timing. No responses should drive motors.

The second phase stores three samples in dataset units for each frame of all 10 test episodes. To score on Torch, copy paired-latency.csv into scratch and set TEST_JOB_ID to this new evaluation ID.

```bash
env/bin/python window_eval.py "runs/pi05-$TRAIN_JOB_ID/ensemble-$TEST_JOB_ID" roomrunner_stack paired-latency.csv results
```

The CSVs use four scoring scopes. All errors use training percentile spans, lower is better.

- **all_starts** scores all valid overlapping pairs for each prediction horizon. Smoothing aligns the previous plan from ten frames earlier. **first** evaluates only the immediate command.
- **replan** selects a plan at each fixed interval, scores successive commands and skips either zero or the larger p95 delay rounded up to 30 Hz frames. Cadences faster than network latency are hypothetical.
- **measured_trace** replays the modified path's 50 measured round trips in order, starting five samples later per episode and cycling as needed. Delay -1 denotes this variable delay. It allows one outstanding request, discards stale prefixes, repeats the final available command for gaps and excludes startup before first arrival. All variants here use identical delays. Bounded variants also limit jumps across plan boundaries. Initial state is projected into the training range. Observations remain prerecorded even if predictions differ from recorded actions. This cannot measure closed-loop success.

## Plot learning curves

Install matplotlib locally. The training log and checkpoint-ranking.csv from compare.py provide the numeric data for the PDF, PNG and underlying CSV.

```bash
python plot_training.py pi05-TRAIN_JOB_ID.log comparison/checkpoint-ranking.csv figures
```

## Benchmark and continue from step 22,000 to 60,000

The RoomRunner continuation uses step 22,000 of run 26798775, descended from step 20,000 of run 26759389. Stage continue_training.py, microbatch.py, resume60.sh, train.py, roomrunner_data.py and filter_actions.py in the same scratch directory. Run `bash resume60.sh` once to check the queue and submit one H100 job. The launcher refuses to submit if any jobs are visible under the current user. A new run directory keeps the original artifacts intact.

The benchmark tests microbatches of 4, 8 and 16 with 4, 2 and 1 accumulation passes, respectively. Each trial starts at the same checkpoint with the same data and random state. The larger forwards generate noise and time in groups of four and retain the original per-group weighting of valid action targets. Every trial includes five warmups and 30 timed AdamW updates synchronized on GPU. Selection uses the lowest mean time per optimizer update after warmup.

Candidates need finite losses, weights and nonzero finite gradient norms, peak allocated tensor memory below 90% of device capacity, first-update gradient cosine similarity of at least 0.98 and mean loss and gradient norm within 5% and 15% of the size-four reference. These are short-run checks. Later validation measures generalization. The script restores trainable parameters, optimizer and random state before continuing. The benchmark updates are discarded. See benchmark.json and micro-{4,8,16}.csv inside the new run.

The script verifies the split, normalization, LoRA weights and AdamW counters. It restores the optimizer and random generators, keeps the effective batch size at 16 and linearly interpolates the learning rate through 5e-6 at 20,001, 2.5e-6 at 40,000 and 1e-6 at 60,000. It saves the adapter and resumable state every 1,000 updates. The baseline and each 5,000-step evaluation run on the same GPU and use a separate random state.

- The validation loss uses the original 64 samples. Action metrics use the original 320 validation observations, 32 per episode. Joint order is pan, lift, elbow, wrist flex, wrist roll and gripper.
- The score for selection is bounded_pct, the training-span-normalized mean absolute error of three averaged predictions with empirical range and rate limits. Sampling seeds are 810, 811 and 812. No temporal smoothing or test labels are used. The best evaluated adapter is recorded in best.txt, including the copied starting checkpoint.
- The stopping rule allows four consecutive checks without a cumulative gain of 0.01 percentage points from the last qualifying best. The best adapter still updates on smaller improvements. The maximum is 60,000 total optimizer steps.
- The batch-three latency measures local model inference with ten timed predictions after three warmups. It excludes image capture, network and command limits.

Use the continuation job ID in the following commands.

```bash
cd /scratch/$USER/roomrunner_latency
squeue -u "$USER"
tail -n 8 pi05-JOB_ID.log
cat runs/pi05-JOB_ID/validation.jsonl
cat runs/pi05-JOB_ID/best.txt
sacct -X -j JOB_ID -o JobID,State,Elapsed,ExitCode
```

## Live physical comparison

See [December 18 live trials](results-live/README.md) for the SmolVLA 55k and Pi0.5 35k latency samples, camera frames, trial logs and stacking outcomes.
