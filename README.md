# AnalyzingRobotLearning
Analyzing how RL used to train agentic models changes the model's representation space. Class Project for CS291K-UCSB

**Question:** if you train the same LLM agent on the same task with different rewards, does the reward change what the model represents inside?

**Answer:** when the agent sees the whole room, we found no detectable mark of the reward, in skill or inside the model. Part of the reason is that the two
rewards teach nearly the same thing once the agent sometimes succeeds. And much of what the agent learned was to trust hints in the text.

Everything in one place, with how far to trust each result: **[docs/PROJECT_REFERENCE.md](docs/PROJECT_REFERENCE.md)**. Report: [report/main.tex](report/main.tex).

## Main findings

**1. Different rewards, same skill.** Success on 250 unseen rooms, 5 training runs per reward:

| | untrained | distance reward | semantic reward |
|---|---|---|---|
| agent sees the whole room (full view) | 15% | 80% | 82% |
| agent sees part of the room (partial view) | 77% | 90% | 89% |

![learning curves](results/figures/paper_learning_curves.png)

**2. In the full view, we can't find the reward inside the model, and the test can find real differences.**
- A classifier names the reward of an unseen run at chance (51%), but separates early from late training at 81%.
- Switching only the reward changes the model about as much as re-rolling only the sampling (similarity 0.890 vs 0.905, where 1 = identical).
- One training run per reward would have misled us: seed 0 showed a clear effect (+6.7 points) and seed 1 reversed it (−3.4).
- Runs trained with different rewards are as alike as runs trained with the same reward, also when we compare only each state's nearest neighbours
  (CKNNA, layer 24: 0.947 vs 0.942, p = 0.87). The partial view on the right is finding 6.

![CKNNA, same vs different rewards](results/figures/cknna_same_vs_cross.png)

**3. Why the reward matters so little: the training signals mostly agree.** We scored all 156,928 training games with both rewards.
- If any of the 8 attempts in a room succeeds, both rewards push the model almost the same way (cosine 0.90–0.98). If all 8 fail, their advice is nearly unrelated
  in the full view (0.03) and weakly related in the partial view (0.24).
- The gradients agree too. On the same games, the two rewards' gradients have cosine 0.97 (full view) and 0.95 (partial view) in rooms with at least one success.
- In 144 of 250 test rooms the semantic reward's best route is a detour. Semantic-trained models take it in under 1% of games.

This is part of the explanation, not all of it: over all full-view games the signals still differ (0.65), yet the models end up alike.

![reward signal](results/figures/paper_reward_signal.png)

**4. The models trust the hint, not the coordinates (full view).**
- Success falls from 81% to 29% without each object's relative position, and to 0.4% without the "directly in front of you" line. Both can be worked out from the coordinates in the prompt.
- If the hint swaps left and right while the coordinates stay correct, the models turn the wrong way in 81% of states where turning is the best move.

![hints](results/figures/paper_hints.png)

**5. Different weights, similar models (full view).** Weight updates from different seeds are unrelated (cosine 0.00), yet two models get the same result in 93% of rooms. Ten
models together solve 88% of rooms, and one alone solves 81%.

**6. One possible exception: the partial view (exploratory).** Late in training, runs separate by reward, almost entirely along "is the target in view?" (55% of the variance at
layer 24 after distance training, 31% after semantic, 24% untrained). We found this by searching these same runs, and the two views differ in other training settings, so we can't say
that the partial view causes it.

**Limits:** one task, one main model, LoRA only, 5 runs per reward. Finding no effect does not prove there is none.

## All results in detail (2026-12-07)

**The question:** does the *kind of reward* used in RL change what an LLM agent represents internally?

**The setup:**
- **Model and method:** Qwen2.5-7B-Instruct, fine-tuned with GRPO (LoRA).
- **Task:** BabyAI **PickupDist**, a room with 5 objects ("pick up the green key"), described to the model in text.
- **Rewards compared:**
  - two dense rewards: `distance` (reward progress toward the target) and `semantic` (reward engaging objects that match the mission);
  - plain sparse success.
- **Scale:** 28 full-view training runs (below) plus 10 partial-view runs (5 seeds per reward). Full view: 5 seeds per reward, a 4× stronger contrast, a controlled branching design, and identical-config reruns.
- **Analysis:** hidden states of every model probed on the same 2,445 game states.

Details: [docs/pickupdist_grpo.md](docs/pickupdist_grpo.md) (training) · [docs/probing.md](docs/probing.md) (representations) · `results/report/REPORT.md` (auto-generated report, on styx).

The same analyses on the 1.5B runs (full view: distance vs semantic; partial view: trained vs base, with trajectory probe states): [docs/probing_1p5b.md](docs/probing_1p5b.md).
How the probe directions are arranged in each checkpoint's own PCA space, and how their angles change over training: [docs/probe_geometry.md](docs/probe_geometry.md).

**R1. Observation format decides whether RL can start.** The untrained model can't read an ASCII map (0% success). It can read a text description: 20% greedy, about 46% when sampling. So all training uses text.

![zero-shot success, grid vs text](results/figures/observation_formats.png)

**R2. Every reward teaches the task.** Greedy success on 50 unseen rooms rises from 22% to 72–92%. Sparse reward works as well as dense here.

![training curves](results/figures/training_curves.png)

**R3. The reward leaves no consistent mark on the representation.**
- **Classifier test:** trained on some seeds and tested on a held-out seed, a classifier can't tell which reward trained a model (32–39%, chance 50%).
- **Positive control:** the same classifier *can* tell the training stage (82–86%, 18/20 runs right). So the test has the power to detect a real signature.
- **Other measures agree:** probes, CKA, RSA and update geometry give the same result for distance vs semantic, for 4× stronger shaping, and for dense vs sparse.

![reward vs training stage classifier](results/figures/reward_vs_stage.png)

**R4. Controlled test: changing the reward changes the representation no more than re-rolling the sampling.**
- **The design:** runs forked from a shared warm-up, so they share weights, optimizer state and training rooms.
- **The result:** branches that differ only in reward are as similar as branches that differ only in sampling seed (CKA 0.89 vs 0.90).

![branching design similarity](results/figures/branching_similarity.png)

**R5. Why separately trained runs differ so much: a fragile first update.**
- **Same start:** identical configs give identical first rollouts.
- **Then divergence:** after one update, some runs stop using PICKUP and drop to 0% success. One identical rerun never recovered.
- **The fix:** warm-started runs never collapse, and are far more alike (CKA 0.90 vs 0.75).

![early collapse](results/figures/early_collapse.png)

**R6. What RL *does* do, the same way in every run, whatever the reward:**
- **Shared update directions.** Every run's update lies in a common subspace, mostly the base model's own dominant directions (about 2/3 of the update variance in the top 64 of 3,584 directions).
- **Where the change happens.** Early and middle layers get a constant offset, and layers 18+ are restructured.
- **Behavior.** Every model becomes invariant to irrelevant details (e.g. a recolored distractor) and responds more selectively to relevant ones.

All 10 independent full-view runs at iteration 32:

![CKA by layer, all seeds](results/figures/cka_by_layer_all_seeds.png)

**R7. The full representation-analysis runbook (Shriaan's spec) confirms it, under stricter controls.**
Details are in [docs/representation_analysis.md](docs/representation_analysis.md) and the code is in
[analysis/full/](analysis/full/README.md). It used the existing checkpoints, with no retraining. It added:
- 7 newly built and validated datasets;
- behavior on 250 unseen rooms;
- skill-matched model pairs;
- held-out-run tests;
- causal patching.

The runbook's fixed verdict is **`INCONCLUSIVE`**, only because its sparse autoencoder failed the dead-feature
quality gate. Every test that ran agrees with finding R3:
- **Same skill, no reward mark.** All rewards reach 82–84% success, and distance vs semantic models differ no
  more than same-reward copies (CKA excess −0.03 to +0.02).
- **The reward classifier is at chance** on held-out runs (0.51, p = 0.35), while training stage (0.81) and
  run identity (1.00) are easy to detect.
- **The update directions depend on the shared warm-up, not on the reward.**
- **The decision state is causal.** Patching the decision-point state from a swapped-mission prompt moves the
  choice in all 4 tested models (q < 0.05), replicated in the held-out family, with both rewards alike.

**R8. The full-view skill rests on two hints in the prompt.** The prompt states each object's relative position ("2 steps ahead")
and what is "directly in front of you". Both can be computed from the coordinates it also gives. Mean of the 10 independent runs
(iteration 32) over 250 held-out rooms, with hints deleted at test time:

| prompt | reaches the target | picks up when facing it | success |
|---|---|---|---|
| all hints | 82% | 99% | 81% |
| no relative positions | 29% | 100% | 29% |
| no "in front of you" line | 76% | 0% | 0.4% |
| neither (coordinates only) | 7% | 0% | 0.1% |

The models never trained without hints, so this shows what they rely on, not what they could learn.

**When a hint contradicts the coordinates, the models follow the hint.** With the target's left/right swapped, they turn to the false side in 81% of states (the same
rate as turning correctly with a true prompt). False coordinates with a true hint change nothing. If the "in front of you" line falsely names the target, they pick up in 90% of states.

**R9. The models represent obstacles but don't act on them (exploratory).**
- **Represented:** "an object blocks the direct route" is readable from layer 24 before and after RL (AUC 0.89 between states at equal
  distance; word patterns in the prompt alone reach 0.80).
- **Not used:** right first actions rise from 58% to 74% on open routes, but only from 27% to 29% when a detour is needed. Trained
  models solve 72% of open rooms and 5% of blocked ones at the same distances (16 blocked rooms).
- **Not computed:** with coordinates only, a probe reads the target's direction at 29% (chance 25%), against 65% with the hints.

![known, not used, not computed](results/figures/paper_know_vs_do.png)

**R10. In the partial-view setup, runs do separate by reward late in training (exploratory).**
- **The gap:** layer-24 CKA gap +0.075 (run-level p = 0.016) at iteration 80, not significant up to iteration 32. Most of it lies on one direction, "is the target
  in view?": 55% of layer-24 variance after distance training, 31% after semantic, 24% untrained.
- **How sure we are:** we found that direction by searching these same runs, and a classifier can't name a held-out run's reward
  (0.58, p = 0.24).
- **Steering:** pushing along the direction changes the top action 2.5–8.7× as often as a random push.
- **Not evidence that partial observability is the cause.** The views also differ in credit assignment (GiGPO vs episode-level), in
  malformed outputs (trained on vs dropped) and in history (none vs 4 steps).
- **Failures:** 70% of the trained models' failed games end on invalid actions such as `GO_TO blue box`.

![reward gap](results/figures/paper_reward_gap.png)

**R11. Different weights, similar models.** LoRA updates from different seeds have cosine about 0, yet two full-view models get the same
result in 93% of rooms (69% if independent). In the full view, 33–41% of the state-dependent change at layer 24 lies in the untrained
model's top 8 of 3,584 directions.

![same rooms fail](results/figures/paper_same_rooms.png)

**R12. RL keeps the information but moves the directions that read it (exploratory).** This is Victor's probe-geometry analysis
([docs/probe_geometry.md](docs/probe_geometry.md)) on the 7B runs, plus significance tests.
- **Still there:** probes refitted on the trained models work about as well as on the untrained one. At layer 24, "which way does the
  agent face?" stays at 99% (pairwise accuracy).
- **Moved:** the untrained model's own probe for it, applied unchanged, falls from 99.7% to 73% by iteration 32 (guessing: 51%).
- **More than probe noise:** after correcting for how much a probe moves when refitted on other rooms, the cosine to the original direction
  is 0.35–0.62 at layer 24 (full view; 1 = unchanged; target color left out because its probe barely works).
- **No detectable reward effect in the full view:** none of 99 drift, overlap and angle comparisons per layer survives correction for
  multiple tests, and same-reward runs don't move to more similar directions than cross-reward runs.
- **Partial view, a hint only:** "distance to the target" and "is a target closer than a wrong object?" overlap more after distance
  training (0.07 vs 0.03, p = 0.008), but not after correction (p = 0.40).
- **PCA pictures mislead here:** the top 3 components hold under 5% of each probe direction on average.

![probe rotation](results/figures/paper_probe_rotation.png)

All summary graphs: [results/figures/probe_geometry_7b/](results/figures/probe_geometry_7b/).

**R13. All-pairs similarity of 89 full-view models** (base plus 88 checkpoints; Victor's CKA matrix, [docs/probe_geometry.md](docs/probe_geometry.md)).
Models are nearly identical up to about layer 13 and differ more after that. At layer 21, pairs on the same side of 80% success are more
alike (0.87 when both are at or above it, 0.85 when both are below) than mixed pairs (0.79). Most models below 80% are early checkpoints, so
this does not separate skill from training time. Download [cka_matrix.html](results/figures/cka_matrix_7b/cka_matrix.html) and open it in a
browser for a layer slider.

![mean CKA by success group](results/figures/cka_matrix_7b/groups_thr80.png)
![CKA matrix, layer 21](results/figures/cka_matrix_7b/cka_matrix_L21.png)

**R14. Why the reward matters so little (follow-up on saved data).**
- **Similar training signals.** We scored all 156,928 training games with both rewards. When at least one of the 8 attempts in a room succeeds, the
  two rewards' advantages almost agree (cosine 0.90–0.98). They are nearly unrelated when all attempts fail (0.03 full view, 0.24 partial).
- **Similar gradients.** On a sample of the same games (20 runs, checkpoints 1–32), the two rewards' weight gradients have cosine 0.83 (full view) and 0.94 (partial
  view) over all rooms, and 0.97 and 0.95 in rooms with at least one success. Shuffled rewards give 0.03 and 0.17. When all attempts fail it is −0.23 and 0.31, from few, very
  variable batches. At iteration 32 in the full view the runs range from −1 to 1 (mean 0.53, 8 usable runs).
- **Not followed where it matters.** In 144 of 250 test rooms the semantic reward's best route is a detour. Semantic-trained models play it in under 1% of
  games and don't differ from distance-trained ones (p = 0.29 full view, 0.48 partial).
- **The partial-view gap (finding R10)** disappears when "is the target in view?" is removed, with the removal fitted on other rooms (+0.075 → +0.004).
- **Same failures.** Ten full-view models together solve 88% of rooms, one alone 81%.

Details: [docs/representation_analysis.md](docs/representation_analysis.md) and, for finding R14, [docs/PROJECT_REFERENCE.md](docs/PROJECT_REFERENCE.md) (C15).

**Caveats:**
- One task, one base model, LoRA only, one token position, 5 seeds per condition.
- Finding no reward effect doesn't prove there is none. For success, the 95% intervals rule out differences above about 6 points.
- Findings R8–R10 and R12 are exploratory: chosen after looking at the models. Only finding R12 reports p-values corrected for multiple tests.

**Next steps:**
- rerun the full view with the partial-view settings, so only observability differs;
- confirm the "target in view?" direction on new seeds;
- train with more blocked rooms, and without the hints.

Figures: `python -m analysis.readme_figures` and `python -m analysis.full.paper_figures` (→ `results/figures/`). Experiments: `./run.sh <name>` with `experiments/pickupdist_7b_{grpo,grpo_seeds,grpo_strong,noise_floor,branching_warmup,branching}.json` (training) and `experiments/{probing,probing_v2,probing_fine,representation_controls,probe_geometry_7b,probe_geometry_7b_fine}.json` (analyses).

## Baseline: a pretrained LLM acting in MiniGrid

The baseline uses a pretrained LLM (default `Qwen/Qwen2.5-1.5B-Instruct`) as the policy for a BabyAI task in MiniGrid (`BabyAI-GoToRedBallNoDists-v0`, "go to the red ball"). Each step, the model gets the instruction, a text rendering of the agent's partial view, and its recent actions, and outputs exactly one action. MiniGrid handles every state transition and decides whether the task succeeded.

Every trajectory is saved with the exact prompt, the raw output, the generated token IDs and their logprobs, rewards, and termination info, so the same rollouts can later be fed to GRPO. No training happens here yet. For the design spec see `baseline.md`; for the implementation plan see `docs/baseline_plan.md`.

```
environments/minigrid_wrapper.py      env create/reset/step; exposes only agent-visible obs
environments/observation_encoder.py   deterministic obs -> text (format documented in the file)
policy/prompt.py                      system/user prompt construction (PROMPT_VERSION)
policy/action_parser.py               JSON action parsing + validation
policy/llm.py                         VLLMPolicy (primary), HFPolicy (fallback), test policies
evaluation/run_episode.py             interaction loop; K rollouts per task condition, batched
evaluation/metrics.py                 success rate, lengths, invalid rate, latency, tokens
evaluation/__main__.py                task "evaluation": load model once, play seeds x K rollouts, save
training/                             task "training": GRPO + GiGPO, dense rewards (training/rewards.py)
analysis/                             task "analysis": probing of the GRPO checkpoints (probes, CKA, bootstrap)
runner/config.py                      every shared setting + default, defined once (stdlib only), incl. pod vs styx
runner/run.py                         the one run file: unpack a job spec, record run_info.json, run <task>/__main__.py
run.sh                                the one entry point for every experiment (experiments/<name>.json)
experiments/*.json                    experiments; "task" names the package that runs them
slurms/_job.slurm, slurms/resolve.py  the one job template + experiment validator/grouper used by run.sh
results/figures/                      README figures (python -m analysis.readme_figures); the rest of results/ is not in git
tests/                                CPU-only tests (no model needed)
docs/pickupdist_grpo.md               GRPO work: implementation, all code changes, how to run on styx, results
docs/probing.md                       probing method and results
docs/probe_geometry.md                how probe directions move over training (method; 7B results in docs/representation_analysis.md)
experiments/representation_controls.json  the reward-vs-seed analyses (update subspace, perturbation, classifier, compare, report)
analysis/compare.py, analysis/report.py   factorial reward-vs-seed comparison and the auto-generated REPORT.md
```

## Environment setup on V100 (Tesla V100, sm_70) GPUs

V100s are compute capability 7.0, and that drives a few choices:

- **fp16 only.** V100 has no bf16, so everything runs with `dtype=float16`. That is the default throughout this repo.
- **No FlashAttention-2.** FA2 needs sm_80 or newer. vLLM falls back to a Volta-compatible attention backend automatically, so there's nothing to configure.
- **Pin `vllm==0.18.1`.** Support for sm_70 differs between vLLM releases, and 0.18.1 is known to work on these nodes. It installs its own CUDA 12.8 build of torch, so don't install torch separately. The GPU driver has to support CUDA 12.8. Our nodes run driver 580.x, which does.
- **Memory.** The 1.5B model in fp16 is about 3 GB. vLLM reserves `--gpu-memory-utilization` of the card (0.85 by default) for weights plus KV cache, which is plenty on a 16 GB or 32 GB V100.

Steps:

```bash
# 1. On the login node (it has internet; GPU nodes may not)
cd AnalyzingRobotLearning
uv venv .venv --python 3.11          # or: python3.11 -m venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt   # or: pip install -r requirements.txt

# 2. Pre-download the model into the shared HF cache (~3 GB)
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct')"

# 3. Sanity checks that don't need a GPU
python -m pytest                     # all tests run on CPU
python -m evaluation --model-backend random --seeds 0-4

# 4. On a V100: a quick end-to-end check through the experiment runner
./run.sh smoke --tag setup_check      # 3 short Slurm jobs; results in results/smoke_setup_check/

# or interactively
srun -p gpu --gres=gpu:1 --mem=32G -t 60 --pty bash
source .venv/bin/activate
nvidia-smi                           # expect "Tesla V100-..."
python -m evaluation --seeds 0
```

Troubleshooting on V100:
- `Bfloat16 is only supported on GPUs with compute capability of at least 8.0`: some path didn't get `float16`. Pass `--dtype float16`, which is already the default.
- CUDA OOM when vLLM starts: lower `--gpu-memory-utilization`, for example to 0.5, especially if another process is sharing the GPU.
- `no kernel image is available for execution on the device`: the installed torch/vLLM wasn't built for sm_70. Reinstall from `requirements.txt` instead of picking up a newer vLLM.
- No GPU at all: `--model-backend hf --model-device cpu` (or `"model": {"backend": "hf", "device": "cpu"}` with `./run.sh --local`) runs the same loop on CPU in fp32. It's slow (a few seconds per step) but useful for debugging.

## Running experiments (versioned)

Every experiment goes through `./run.sh`, which follows the same layout as `rust-ML-runtime/vllm_playground`. An experiment is one file, `experiments/<name>.json`, holding everything needed to run it. Its `"task"` names the package that runs it:

| task | package | what a run is | jobs |
|---|---|---|---|
| `evaluation` | `evaluation/` | seeds × K rollouts of a frozen model | runs that share a model share **one** job (the model is loaded once) |
| `training` | `training/` | one GRPO training run | one job (one GPU) per run |
| `analysis` | `analysis/` | one probing step (`probe`, `reprobe` or `seed_compare`) | one job per run |

How a run executes: `run.sh` validates the experiment (`slurms/resolve.py`) and writes one job spec per Slurm job. Every job (`slurms/_job.slurm`) runs `python -m runner.run --spec <spec.json>`. That one run file:
1. unpacks the spec;
2. records `run_info.json` in each run directory (spec, host, GPU, Slurm job, versions, git; completed with the exit code when the job ends);
3. checks that `<task>/__init__.py` and `<task>/__main__.py` exist;
4. runs `<task>/__main__.py`'s `run_job(spec)`.

Each job compiles kernels into its own node-local cache in `/tmp`. The shared `~/.triton` cache on BeeGFS raced when two jobs compiled the same kernel at the same moment. If one evaluation run fails, the job writes `error.txt` in that run's folder and continues with the next run.

```bash
./run.sh --list                             # list experiments (with their task)
./run.sh --dry-run baseline_v1              # validate; show the jobs, the runs in each, their settings and sbatch flags
./run.sh baseline_v1                        # submit every run -> results/baseline_v1/<run>/
./run.sh baseline_v1 --only cot_greedy      # just one run (repeatable)
./run.sh baseline_v1 --tag v2               # new copy in results/baseline_v1_v2/
./run.sh --local debug_random               # run inline on this node (no Slurm)
./run.sh --after 12345 baseline_v1          # start only after job 12345 succeeds (afterok)
./run.sh --after-any 12345 pickupdist_7b_grpo --only semantic   # start when job 12345 ends, whatever the outcome
./run.sh pickupdist_7b_grpo --only distance --resume            # continue a training run that stopped
```

**Clusters.** `slurm.cluster` is `"pod"` (default: V100s on partition `gpu`, fp16 only, `--mem` allowed) or `"styx"` (shared H200 MIG slices: a typed `gpu_type` is required and `mem` must be null). The rules for each live in one place, `CLUSTERS` in `runner/config.py`. `run.sh` detects which cluster it is on from the hostname (override with `CLUSTER=pod|styx`) and refuses to submit an experiment meant for the other one. `--dry-run` works anywhere.

Results are never overwritten:
- `run.sh` refuses if `results/<name>[_<tag>]/<run>/` already exists (except with `--resume`), or if the experiment file changed since it was first submitted. Use `--tag` for a new version.
- Before submitting, `run.sh` checks that the model is in the local HF cache (jobs run offline) and asks Slurm to validate the request (`sbatch --test-only`). Inside a Slurm job, `slurms/gpu_preflight.py` checks that the job got the requested number of empty GPUs of the requested size.
- Each experiment directory keeps a copy of its experiment file as `experiment.json`.
- Each run directory gets `run_info.json`, `env.txt` (GPU, driver, package versions), `git.txt` (commit and uncommitted files, recorded at submit time), the task's own files (see below), and `error.txt` if the run failed.
- Each job gets `results/<name>[_<tag>]/_jobs/<job>_<time>/` with `spec.json` (the runs and their exact settings), `env.txt` and the Slurm log.
- Every run is appended to `experiments/runs.tsv` with its job ID.

Commit before running real experiments, so `git.txt` points at exactly the code that ran.

Experiment format. Every setting and its default is defined once, next to the code that uses it: `runner/config.py` (model, env, evaluation runs, slurm), `training/config.py` (`grpo`) and `analysis/config.py` (`analysis`). The validation in `slurms/resolve.py`, the CLI flags of `python -m evaluation` and the defaults used by the library code all come from there. To add a setting, add one field there. Unknown keys and wrong types are errors, so typos fail at submit time. An evaluation experiment:

```json
{
  "description": "one line shown by --list",
  "notes": "free text: why, what you expect, what changed",
  "task": "evaluation",
  "seed": 0,
  "model": {"id": "Qwen/Qwen2.5-1.5B-Instruct", "backend": "vllm", "dtype": "float16",
            "revision": null, "gpu_memory_utilization": 0.85, "max_model_len": 8192, "device": "cuda"},
  "env":   {"id": "BabyAI-GoToRedBallNoDists-v0", "obs_format": "grid", "history_format": "pairs",
            "history_len": null, "max_steps": 64, "max_retries": 2,
            "allowed_actions": ["TURN_LEFT", "..."]},
  "slurm": {"cluster": "pod", "partition": "gpu", "gpus": 1, "gpu_type": null, "cpus": 8, "mem": "48G", "time": "2:00:00"},
  "runs": [
    {"name": "act_greedy", "seeds": "0-19"},
    {"name": "cot_greedy", "seeds": "0-19", "reasoning": true},
    {"name": "groups_k8",  "seeds": "0-19", "k": 8, "temperature": 1.0},
    {"name": "q7b_act",    "seeds": "0-19", "model": {"id": "Qwen/Qwen2.5-7B-Instruct"}}
  ]
}
```

- `task`, `seed` and `runs` are required; every other key has a default, and those defaults are the values shown above.
- Evaluation run keys: `name`, `notes`, `seeds`, `k`, `temperature` (0 means greedy), `top_p`, `reasoning`, `max_new_tokens`, and `seed`. A run can pass its own `model` and/or `env` object to override keys of the top-level ones. A run with a different `model` goes into a different job; in the example, `q7b_act` is a second job.
- For evaluation, `slurm` sets the resources for **each job**, so `time` has to cover all the runs grouped into that job, and per-run `slurm` keys are rejected.
- Training experiments add a `grpo` section and analysis experiments an `analysis` section (see `experiments/pickupdist_7b_grpo.json` and `experiments/probing.json`). Their runs are separate jobs, so a run may override `seed`, `model`, `env`/`grpo`/`analysis` and `slurm`; a run's section is the top-level one with the run's keys on top.
- Rollout k of env seed s samples with seed `seed + 1000*s + k`, so a config fixes every sampling seed. How exactly results reproduce:
  - **Greedy runs:** identical when rerun with the same job grouping. Regrouped runs can split at near-ties; we saw one at step 33 of a CoT run.
  - **Sampled runs:** vLLM's seeded sampling isn't bit-exact across separate jobs, because tiny GPU floating-point differences can flip a token when the random draw lands near a boundary. In a check, 3 of 4 rollouts matched token for token over 64 steps, and one diverged at step 12. Compare sampled runs statistically, not token by token.

### Ad-hoc runs

For quick debugging outside the versioned system, run the evaluation package directly. It writes to `runs/<timestamp>_<tag>/` (no `run_info.json`, nothing in `results/`).

```bash
python -m evaluation --seeds 0-19 --reasoning
python -m evaluation --model-backend hf --model-device cpu --seeds 0 --env-max-steps 20
python -m evaluation --help     # every setting, generated from runner/config.py
```

Each run directory contains:
- `config.json`: args, model id and revision, generation settings, prompt/encoder versions, package versions, git commit.
- `episodes.jsonl`: one trajectory per line.
- `metrics.json`: success rate, episode length, invalid-output rate, termination reasons, per-step and per-episode latency, token usage, and the number of groups with mixed success.

`--k` runs K rollouts from the same env seed. At each step, the prompts of all active rollouts go to the model in a single batched vLLM call. `--reasoning` asks the model to think in `<think>...</think>` before giving its action. Previous thoughts are not fed back into the history.

### Observation format (`ENCODER_VERSION = "v2"`, default `obs_format: "grid"`)

MiniGrid gives the agent `obs = {"image": uint8[7,7,3], "direction": 0-3, "mission": str}` from `env.reset()` / `env.step()`. The image is the agent's egocentric 7×7 view cone, with an (object, color, state) triple per cell.

We draw that view the way MiniGrid's `pprint_grid()` draws the full map, but we crop it to what the agent can see and rotate it so north is up. Only `image` and `direction` are used; the agent's position and the full map are never included. Here is seed 0, with the agent facing west:

```
WG  AR
WG
WG
WG          <<
WG
WGWGWGWGWGWGWG
..............
You are facing: west
You are carrying: nothing
```

- Each cell is 2 characters: an object letter followed by a color letter (`WG` grey wall, `AR` red ball, `KB` blue key, `DP` closed purple door, `__` open door).
- Two spaces mean empty floor. `..` is a cell the agent can't see, either because something blocks it or because it's outside the view.
- The agent's cell is its facing arrow: `^^` north, `>>` east, `VV` south, `<<` west.
- The 7×7 window extends up to 6 cells ahead and 3 to each side, so the agent sits on the edge of the window it faces away from.
- The system prompt includes a dictionary (as JSON) of every code that can appear, such as `"AR": "red ball"` and `"  ": "empty floor"`. It's generated by `grid_legend()` from the same symbol table the encoder uses, so the two can't drift apart.
- One quirk inherited from `pprint_grid`: green and grey are both `G`, so the dictionary lists both meanings (`"AG": "green or grey ball"`). Walls are always grey (`WG`).

`obs_format: "text"` keeps the earlier prose version ("red ball: 4 steps ahead, 3 steps to your right") so the two can be compared. Both formats are deterministic, and both are documented in `environments/observation_encoder.py`.

### History (`PROMPT_VERSION = "v4"`, default `history_format: "pairs"`)

The model is stateless: every step is a fresh system + user message. Its memory is the history block in the user message: the **view it had and the action it took at every previous step** of the episode, oldest first, followed by the current view.

The history is how the model keeps track of things across many steps, such as a door it saw early on or a key it already picked up. The mission line is repeated every step, so the objective itself is never lost, but what the agent has seen and done is only available through the history.

```
Mission: go to the red ball

Previous steps (oldest first):

Step 0 view:
WG  AR
...
You are facing: west
You are carrying: nothing
Step 0 action: MOVE_FORWARD

Step 1 view:
...
Step 1 action: MOVE_FORWARD

Current step 2 view (north is up):
...
```

- `history_len: null` (the default) means all previous steps. Setting a number N shows only the last N steps, and the header then reads `Previous steps (last N of 23, oldest first):`. This is useful for comparisons or for much longer environments.
- Only executed actions appear. Invalid outputs show up only as the correction note on a retry.
- CoT thoughts are not carried over.
- Each step adds ~53 tokens. Prompts grow from ~610 tokens at step 0 to ~4,000 at step 63, the longest an episode can run in this env. That's under `max_model_len: 8192`, set in the config's `model` block; the models themselves support 32,768.
- History comes before the current view, so with full history the prompt only ever grows. vLLM reuses its prefix cache for almost all of it, which keeps long episodes cheap.
- `history_format: "actions"` gives the earlier action-names-only history, reproducing prompt v3 exactly, for comparison.

### Action format and invalid outputs

The model must output `{"action": "<NAME>"}`, where NAME is one of `TURN_LEFT, TURN_RIGHT, MOVE_FORWARD, PICKUP, DROP, TOGGLE, DONE`. These map to MiniGrid's `Actions` 0–6. In GoTo tasks only the first three do anything.

If an output doesn't parse, the env is not stepped. The model is re-prompted with a correction note up to 2 times. If it's still invalid, the episode ends as `invalid_termination`. Every attempt is logged.

### Trajectory schema (one JSON line per episode)

```
meta:    env_id, env_kwargs, env_max_steps, env_seed, group_id, rollout_idx, sample_seed,
         instruction, initial_obs_text, initial_debug_state, final_debug_state
steps[]: t, obs_text, action_name, action_id, reward, terminated, truncated, latency_s,
         attempts[]: messages, prompt_text, prompt_token_ids, raw_output, thought,
                     token_ids, logprobs, finish_reason, n_prompt_tokens,
                     n_completion_tokens, latency_s, batch_size, parse_ok, parse_error
summary: success, termination_reason, length, total_reward, invalid_count, n_attempts,
         episode_latency_s, model_latency_s, n_prompt_tokens, n_completion_tokens
```

- `logprobs[i]` is the log-probability of `token_ids[i]` under the model's raw next-token distribution, before any temperature or top-p. HF and vLLM compute it the same way.
- The `*_debug_state` fields hold the full env state for analysis only. They are never shown to the policy.
- `termination_reason` is one of `success | env_terminated | env_truncated | step_limit | invalid_termination`.
