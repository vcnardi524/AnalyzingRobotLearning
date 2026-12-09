# Running experiments

Every experiment in this repo is one JSON file in `experiments/`, launched with one command, `./run.sh <name>`.
This page covers setup, how the launcher works, step-by-step recipes for reproducing both studies, and a catalog
of every experiment. How the code fits together: [architecture.md](architecture.md).

```mermaid
flowchart LR
    E["experiments/&lt;name&gt;.json<br/>(task, model, env, grpo / analysis, slurm, runs)"] --> R["./run.sh &lt;name&gt;"]
    R --> V["slurms/resolve.py<br/>validate every key, group runs into jobs"]
    V --> S["sbatch slurms/_job.slurm<br/>(one per job)"]
    S --> P["runner/run.py<br/>record run_info.json, env.txt, git.txt"]
    P --> T["&lt;task&gt;/__main__.py run_job()<br/>evaluation / training / analysis"]
    T --> O["results/&lt;name&gt;[_&lt;tag&gt;]/&lt;run&gt;/"]
```

## Quick reference

```bash
./run.sh --list                          # every experiment, its task, and whether it validates
./run.sh --dry-run <name>                # validate and show the jobs, runs, settings and sbatch flags
./run.sh <name>                          # submit -> results/<name>/<run>/
./run.sh <name> --only <run>             # one run (repeatable)
./run.sh <name> --tag v2                 # a new copy in results/<name>_v2/ (results are never overwritten)
./run.sh <name> --after 123:456          # start when jobs 123 and 456 succeed
./run.sh <name> --only <run> --resume    # continue a training run that stopped
./run.sh --local tests/debug_random      # run inline on this node, no Slurm
```

**Pitfalls we hit:**
- **Jobs read the code when they start, not when they're submitted.** Editing files, merging, or switching
  branches in the checkout while jobs are queued changes what they run. A merge conflict left in a file
  crashed a batch of queued jobs. Keep a separate checkout (or `git worktree`) for editing while jobs wait.
- **Commit before running real experiments,** so each run's `git.txt` names the code that ran.
- **`--after` needs the dependency to succeed.** If a dependency fails, the dependents wait forever as
  `DependencyNeverSatisfied`; cancel and resubmit them.
- **Ask for realistic time limits.** Shorter jobs start sooner, because Slurm can fit them into gaps (backfill).

## Reproducing the 1.5B study (pod)

Each step reads the previous step's results. Job ids come from the output of `./run.sh`.

```bash
# 1. Train: 9 GRPO runs (full view x {distance, semantic} + partial view x distance, 3 seeds)
./run.sh pickupdist_1p5b_grpo

# 2. Hidden states + probes + CKA at base and iterations 1-80 (GPU, one job per seed)
./run.sh probing_1p5b_full
./run.sh probing_1p5b_partial

# 3. Analyses of the saved hidden states (CPU), after the probing jobs
./run.sh representation_controls_1p5b --after <probing job ids>      # Salaar's reward-vs-seed controls
./run.sh probe_geometry_1p5b --only full    --after <full probing ids>
./run.sh probe_geometry_1p5b --only partial --after <partial probing ids>
./run.sh cka_matrix_1p5b --after <probing job ids>

# 4. Reward-gap figure from the CKA matrix (seconds, local)
python -m analysis.cka_reward_gap --from results/cka_matrix_1p5b/full --out results/figures/1p5b
```

Details: [probing_1p5b.md](probing_1p5b.md), [probe_geometry.md](probe_geometry.md),
[results_1p5b.md](results_1p5b.md).

## Reproducing the 7B study (styx)

The 7B experiments are set up for styx (H200 MIG slices) and need its paths. The order:

1. **Baselines:** `pickupdist_7b_baseline`, `pickupdist_7b_text_baseline`, `pickupdist_7b_partial_baseline`,
   `pickupdist_7b_partial_h4_baseline`.
2. **Training:**
   - full view: `pickupdist_7b_grpo` (seeds 0–1) and `pickupdist_7b_grpo_seeds` (2–4);
   - controls: `pickupdist_7b_grpo_strong`, `pickupdist_7b_noise_floor`, then
     `pickupdist_7b_branching_warmup` followed by `pickupdist_7b_branching`;
   - partial view: `pickupdist_7b_partial`, `pickupdist_7b_partial_semantic`, `pickupdist_7b_partial_seeds`.
3. **Probing:** `probing`, then `probing_v2`, `probing_fine`, `representation_timecourse`.
4. **Analyses:** `representation_controls`, the `representation_analysis_*` runbook (Shriaan's spec; the
   `_retry*` files are its recorded reruns), `hint_ablation`, `hint_conflict`, `gradient_alignment`,
   `probe_geometry_7b`, `probe_geometry_7b_fine`, `cka_matrix_7b`.
5. **Figures:** `python -m analysis.readme_figures` and `python -m analysis.full.paper_figures`
   (into `results/figures/`).

Exact commands, data locations and the job record: [PROJECT_REFERENCE.md](PROJECT_REFERENCE.md), Part F.

## Setup on V100 (Tesla V100, sm_70) GPUs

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

## The launcher in detail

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

## Experiment catalog

Every file in `experiments/` (generated from the files themselves; `./run.sh --list` prints the same).
Cluster `pod` = V100s (1.5B/3B), `styx` = H200 MIG slices (7B). `experiments/manifests/` holds input lists
read by some analyses, not experiments, so `--list` marks them INVALID.

### Baselines (zero-shot, no training)

| experiment | cluster | runs | what it does |
|---|---|---|---|
| `baseline_v1` | pod | 3 | Pretrained Qwen2.5-1.5B-Instruct (fp16, vLLM, one V100) on BabyAI GoToRedBallNoDists: greedy action-only vs CoT on seeds 0-19, plus K=8 sampled groups |
| `curriculum_1p5b_zeroshot` | pod | 28 | Zero-shot Qwen2.5-1.5B, partial view, on the BabyAI curriculum levels (pod): greedy on 20 rooms + K=8 sampled groups on 8 rooms per level |
| `pickupdist_7b_baseline` | styx | 2 | Zero-shot Qwen2.5-7B on fully observed PickupDist (no history): greedy on the GRPO eval seeds + K=8 sampled groups |
| `pickupdist_7b_partial_baseline` | styx | 2 | Zero-shot Qwen2.5-7B on PickupDist with the PARTIAL view (text: the 7x7 view ahead) + full (view, action) history: greedy eval seeds + K=8 groups |
| `pickupdist_7b_partial_h4_baseline` | styx | 2 | Zero-shot Qwen2.5-7B on PickupDist, PARTIAL view + the LAST 4 (view, action) pairs of history: greedy eval seeds + K=8 groups |
| `pickupdist_7b_text_baseline` | styx | 2 | Zero-shot Qwen2.5-7B on fully observed PickupDist with the TEXT observation (full_text, no history): greedy eval seeds + K=8 groups |

### Training (GRPO)

| experiment | cluster | runs | what it does |
|---|---|---|---|
| `pickupdist_1p5b_grpo` | pod | 9 | GRPO LoRA r64 on Qwen2.5-1.5B (pod, fp16), PickupDist: full view x {distance, semantic} + partial view x distance, 3 seeds |
| `pickupdist_3b_grpo` | pod | 9 | GRPO LoRA r64 on Qwen2.5-3B (pod, fp16), PickupDist: full view x {distance, semantic} + partial view x distance, 3 seeds |
| `pickupdist_7b_branching` | styx | 12 | BRANCHING design, step 2: from each warm-up, {distance, semantic, sparse} reward x 2 sampling seeds, to iteration 40 |
| `pickupdist_7b_branching_warmup` | styx | 2 | BRANCHING design, step 1: shared sparse-reward warm-ups (8 iterations), one per family (seeds 10, 11) |
| `pickupdist_7b_grpo` | styx | 4 | GRPO (GiGPO) LoRA r64 on Qwen2.5-7B, fully observed PickupDist (text obs): DISTANCE vs SEMANTIC dense reward, 2 seeds each |
| `pickupdist_7b_grpo_seeds` | styx | 6 | GRPO (GiGPO) LoRA r64 on Qwen2.5-7B, fully observed PickupDist (text obs): seeds 2-4 of distance and semantic |
| `pickupdist_7b_grpo_strong` | styx | 6 | STRONG-CONTRAST positive control: distance (coef 2.0) vs semantic (coef 4.0) shaping, 4x the main runs, seeds 0-2 |
| `pickupdist_7b_noise_floor` | styx | 2 | NOISE FLOOR: identical reruns of distance_seed2 and semantic_seed2 (same seed, same everything) |
| `pickupdist_7b_partial` | styx | 3 | GRPO LoRA r64 on Qwen2.5-7B, PickupDist PARTIAL view + last-4-steps history, distance reward, 3 seeds (styx) |
| `pickupdist_7b_partial_pilot` | styx | 1 | PILOT for pickupdist_7b_partial: 3 full-size iterations; memory, iteration time, does learning start? |
| `pickupdist_7b_partial_seeds` | styx | 4 | PARTIAL-view seeds 3-4 for both rewards (distance + semantic), so the partial-view representation analysis has 5 vs 5 runs |
| `pickupdist_7b_partial_semantic` | styx | 3 | GRPO LoRA r64 on Qwen2.5-7B, PickupDist PARTIAL view + last-4-steps history, SEMANTIC reward, 3 seeds (styx) |

### Analysis: 1.5B

| experiment | cluster | runs | what it does |
|---|---|---|---|
| `cka_matrix_1p5b` | pod | 2 | All-pairs CKA matrix of the 1.5B GRPO models (base + every checkpoint of every reward and seed), per layer, with an interactive layer slider and mean CKA within / … |
| `probe_geometry_1p5b` | pod | 2 | Probe geometry of the 1.5B GRPO runs: probe axes in each checkpoint's own (aligned) PCA space, and how their angles change over training, across rewards and seeds (full … |
| `probing_1p5b_full` | pod | 3 | Probe the 1.5B FULL-view GRPO checkpoints (distance vs semantic, seeds 0-2): probe states -> hidden states of base + checkpoints -> probes + CKA |
| `probing_1p5b_partial` | pod | 3 | Probe the 1.5B PARTIAL-view GRPO checkpoints (distance reward, seeds 0-2) against the base model: trajectory probe states with history -> hidden states -> probes + CKA |
| `representation_controls_1p5b` | pod | 16 | Salaar's reward-vs-seed analyses (experiments/representation_controls.json) on the 1.5B GRPO runs, full and partial view |

### Analysis: 7B

| experiment | cluster | runs | what it does |
|---|---|---|---|
| `cka_matrix_7b` | styx | 1 | All-pairs CKA matrix of the 7B full-view GRPO models (base + every extracted checkpoint of 5 distance and 5 semantic runs), per layer, with an interactive layer slider |
| `gradient_alignment` | styx | 1 | Policy gradients of the distance, semantic and sparse reward on the same saved training games, 20 independent runs x 5 checkpoints |
| `hint_ablation` | styx | 1 | Whole full-view games with spatial hints removed from the prompt (offsets / front cell / both), untrained model + 10 independent runs @32 |
| `hint_conflict` | styx | 1 | Full-view prompts in which one hint contradicts the coordinates: which one does the model follow? |
| `probe_geometry_7b` | styx | 2 | Probe geometry of the 7B full-view GRPO runs: probe axes in each checkpoint's own PCA space, and how their angles change over training, across rewards and seeds |
| `probe_geometry_7b_fine` | styx | 2 | Probe geometry of the 7B runs over training: full view (iterations 1-32, 5+5 runs) and partial view (iterations 8 and 80, 5+5 runs) |
| `probing` | styx | 2 | Probe the GRPO checkpoints: probe states -> hidden states of base + distance/semantic checkpoints -> probes + CKA |
| `probing_fine` | styx | 5 | Hidden states of the 10 full-view 7B runs at iterations 1, 2, 8, 16, 24 (2,445 probe states), for probe geometry over training |
| `probing_v2` | styx | 3 | Follow-ups on saved probe runs (no model): harder semantic probes + cluster-bootstrap tests, and seed-vs-reward CKA |
| `representation_analysis_partial` | styx | 10 | Representation analysis of the 7B PARTIAL-VIEW runs: 3 distance (pickupdist_7b_partial) vs 3 semantic (pickupdist_7b_partial_semantic) |
| `representation_analysis_partial5` | styx | 11 | Representation analysis of the 7B PARTIAL-VIEW runs, 5 distance vs 5 semantic (seeds 0-4), incl. CKNNA |
| `representation_analysis_shriaan` | styx | 12 | Representation-analysis runbook (Shriaan), manageable version: behavior, activation extraction + action scores, patching, Fixed SAE, CPU analyses, report |
| `representation_analysis_shriaan_report` | styx | 1 | Final report for representation_analysis_shriaan (run name report_final: the runbook setup step pre-created an empty report/ directory) |
| `representation_analysis_shriaan_retry` | styx | 1 | Retry runs for representation_analysis_shriaan (runbook rule 12: keep the failed attempt, rerun under a new name) |
| `representation_analysis_shriaan_retry2` | styx | 1 | Second retry for representation_analysis_shriaan: activation patching with batch-independent shapes |
| `representation_analysis_shriaan_retry3` | styx | 1 | Third retry file for representation_analysis_shriaan: probes with BLAS threads limited before libraries load |
| `representation_analysis_shriaan_retry4` | styx | 1 | Fourth retry file for representation_analysis_shriaan: patching statistics on the batch-independent patching retry |
| `representation_analysis_shriaan_retry5` | styx | 1 | Fifth retry file: batch-independent patching on a 1g.35gb slice |
| `representation_analysis_shriaan_sae_auxk` | styx | 1 | Fixed SAE with the AuxK dead-feature loss (post-freeze change; the runbook-exact SAE failed its dead-feature gate) |
| `representation_analysis_shriaan_smoke` | styx | 1 | NON_SCIENTIFIC_SMOKE_TEST for the representation-analysis runbook (analysis/full): one adapter, 16-128 prompts, hooks, action scoring, same-prompt patch, throughput |
| `representation_analysis_steer` | styx | 2 | Activation steering along the 'target visible vs out of view' axis, 5 distance + 5 semantic partial-view models (layer 24, every token), random-direction control |
| `representation_analysis_stitch` | styx | 4 | Cross-model stitching (Plato's Key style: rotation + scale) between distance- and semantic-trained models, partial view (5 vs 5) and full view (5 vs 5 control) |
| `representation_controls` | styx | 13 | Reward-vs-seed analyses of the 7B GRPO runs: shared update, perturbations, reward classifier, factorial comparison, report |
| `representation_timecourse` | styx | 2 | Representation time course: every checkpoint (iterations 1-80) of the 5+5 partial-view and 5+5 full-view runs, balanced final-test states, layers 19/24 + action scores |

### Tests, smoke runs and pilots (experiments/tests/)

| experiment | cluster | runs | what it does |
|---|---|---|---|
| `tests/curriculum_smoke` | pod | 1 | SMOKE TEST of curriculum training (pod, 1.5B): 2 tiny stages + an eval-only level, built to hit every code path, not to learn |
| `tests/debug_random` | pod | 2 | No-model pipeline check with the random policy (2 runs -> 1 job); run with --local on any node (seconds, no GPU). |
| `tests/pickupdist_3b_lr_check` | pod | 2 | 3B check at learning rate 2e-6 (pod): full view 10 iterations, partial view 5 iterations, distance reward |
| `tests/pickupdist_7b_grpo_pilot` | styx | 1 | PILOT v2 (text obs): 6 full-size iterations of the distance run: does training improve instead of collapsing? |
| `tests/pickupdist_small_grpo_pilot` | pod | 4 | PILOT v2 for pickupdist_{1p5b,3b}_grpo on pod: 3 full-size iterations per view and model, after the v1 fixes (penalize invalid outputs, neutral answer example, … |
| `tests/pickupdist_small_lr_sweep` | pod | 3 | Learning-rate test on Qwen2.5-1.5B, full view, distance reward (pod): lr 2e-5 vs 5e-6 vs 2e-6, 10 iterations each |
| `tests/smoke` | pod | 3 | Quick end-to-end GPU check (~5 min, 1 GPU): one greedy episode per mode plus one K=4 group. Run with --tag <something>. |
| `tests/smoke_models` | pod | 9 | Smoke test across Qwen2.5-Instruct sizes (1.5B / 3B / 7B, fp16, one V100 each): greedy act + CoT episode and a K=4 sampled group on seed 0 |
