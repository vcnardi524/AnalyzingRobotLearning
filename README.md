# AnalyzingRobotLearning

**Does the reward used to train an LLM agent with reinforcement learning change what the model represents inside?**

A CS291K class project (UC Santa Barbara, fall 2026). We fine-tuned Qwen2.5 language models with GRPO to play a
small grid-world game from text, using two different rewards. We then compared the trained models' behaviour and
their hidden states with linear probes, representation similarity (CKA, RSA, CKNNA), probe geometry, perturbations,
activation patching and more.

```mermaid
flowchart LR
    B["Qwen2.5-Instruct<br/>(1.5B or 7B)"] --> D["GRPO + LoRA<br/>distance reward"]
    B --> S["GRPO + LoRA<br/>semantic reward"]
    T["BabyAI PickupDist<br/>'pick up the green key'<br/>full or partial view, as text"] --> D
    T --> S
    D --> M1["distance models<br/>(several seeds)"]
    S --> M2["semantic models<br/>(several seeds)"]
    M1 --> C{"same inputs,<br/>compare"}
    M2 --> C
    B --> C
    C --> O1["behaviour<br/>success, routes, perturbations"]
    C --> O2["representations<br/>probes, CKA, geometry, patching"]
```

- **Task:** BabyAI **PickupDist**: a room with 5 objects and a mission such as "pick up the green key". The model
  reads the room as text and answers with one action per step.
- **Rewards:** both keep the game's success reward and add dense shaping. **Distance** pays for getting closer to
  the target. **Semantic** pays for facing and picking objects that match the mission.
- **Views:** in the **full view** the agent is told the whole room; in the **partial view** only what is in front
  of it, plus its recent history.
- **Two studies:** **7B** on styx (the main study, 5 runs per reward and several controlled designs) and **1.5B**
  on pod (3 runs per reward, analysed at every checkpoint).

## What we found (briefly)

| | untrained | distance reward | semantic reward |
|---|---|---|---|
| 7B, full view (250 unseen rooms) | 15% | 80% | 82% |
| 7B, partial view | 77% | 90% | 89% |
| 1.5B, full view (50 unseen rooms, iteration 80) | 10% | 84–88% | 86–92% |

1. **Different rewards, same skill.** Both rewards teach the task equally well, and the models fail in the same rooms.
2. **7B, full view: no detectable mark of the reward inside the model.** A classifier can't name the reward of a
   held-out run (51%) but easily tells early from late training (81–86%). Distance and semantic models differ no
   more than two models with the same reward.
3. **1.5B, full view: a reward effect in the late layers (exploratory).** From layer ~20 on, runs with the same
   reward are more alike than runs with different rewards. The gap grows with training, and a held-out-seed
   classifier names the reward in 6 of 6 runs at layer 28. With 3 vs 3 runs this can't reach p < 0.05, and it
   conflicts with the 7B result, so it needs more seeds.
4. **Why the reward matters so little:** once any attempt in a room succeeds, both rewards push the model almost
   the same way (cosine 0.90–0.98 between their training signals).
5. **The skill is shallow.** The full-view models rely on two hints in the prompt: without them success falls
   from 81% to 29% and 0.4%. They represent obstacles but don't act on them (5% of blocked rooms vs 72% of open ones).
6. **RL keeps the information but moves it.** Probes refitted after training work as well as before, but the
   base model's own probe directions rotate away, more in later layers.
7. **7B partial view: runs separate by reward late in training,** almost entirely along "is the target in
   view?". Found by exploring the same runs, so it needs confirmation.

**Limits:** one task, one model family, LoRA only, 3–5 runs per reward. Finding no effect doesn't prove there is
none. Details and figures: [docs/findings.md](docs/findings.md). Every result with a trust label:
[docs/PROJECT_REFERENCE.md](docs/PROJECT_REFERENCE.md).

![1.5B reward gap](results/figures/1p5b/reward_gap.png)

## Resources in this repo

| resource | where |
|---|---|
| findings, with figures | [docs/findings.md](docs/findings.md) (all), [docs/results_1p5b.md](docs/results_1p5b.md) (1.5B) |
| the complete record and every number | [docs/PROJECT_REFERENCE.md](docs/PROJECT_REFERENCE.md), [docs/PROJECT_REFERENCE_DATA.md](docs/PROJECT_REFERENCE_DATA.md) |
| paper draft | [report/main.tex](report/main.tex) and [report/figures/](report/figures/) |
| how to run and reproduce experiments | [docs/running_experiments.md](docs/running_experiments.md) |
| how the code fits together (diagrams) | [docs/architecture.md](docs/architecture.md) |
| the environment, prompts and trajectory format | [docs/environment_and_prompts.md](docs/environment_and_prompts.md) |
| all documentation, with a glossary | [docs/README.md](docs/README.md) |
| summary figures | [results/figures/](results/figures/) (7B and project-wide), [results/figures/1p5b/](results/figures/1p5b/) |
| per-experiment figures | `results/<experiment>/...`: every PNG and HTML page is committed; the data (hidden states, JSON, checkpoints) stays on the clusters |
| interactive CKA matrices (download, open in a browser) | [7B](results/figures/cka_matrix_7b/cka_matrix.html), 1.5B [full](results/cka_matrix_1p5b/full/cka_matrix.html) / [partial](results/cka_matrix_1p5b/partial/cka_matrix.html) |
| every experiment, as a config | [experiments/](experiments/) (catalog in [docs/running_experiments.md](docs/running_experiments.md#experiment-catalog)) |

## Code layout

```
run.sh                 the one entry point: ./run.sh <experiment>
experiments/*.json     one file per experiment (task, model, env, training/analysis settings, Slurm resources, runs)
slurms/, runner/       validation, job grouping, the Slurm template and the run file every job executes
environments/          MiniGrid wrapper and the observation-to-text encoder
policy/                prompts, LLM backends (vLLM / HF), action parsing
evaluation/            task "evaluation": a frozen model plays rooms
training/              task "training": GRPO / GiGPO with LoRA, the reward shapings, curriculum training
analysis/              task "analysis": probe states, hidden states, probes, CKA, probe geometry, CKA matrix, controls
analysis/full/         the representation-analysis runbook and follow-up studies (hints, obstacles, steering, ...)
tests/                 CPU-only tests
results/               outputs (figures in git, data local); results/figures/ = curated summary figures
report/                paper draft
docs/                  documentation
```

## Quickstart

```bash
# setup (Python 3.11; on the login node, which has internet)
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct')"

# checks without a GPU
python -m pytest                                   # CPU-only tests
./run.sh --local tests/debug_random                # the full pipeline with a random policy

# experiments
./run.sh --list                                    # every experiment
./run.sh --dry-run pickupdist_1p5b_grpo            # validate, show jobs and settings
./run.sh pickupdist_1p5b_grpo                      # submit -> results/pickupdist_1p5b_grpo/<run>/
./run.sh probing_1p5b_full --after <job ids>       # chain steps with Slurm dependencies
```

Each experiment is one JSON file; `run.sh` validates every key, groups runs into Slurm jobs, records the exact
settings, environment and git commit next to the results, and never overwrites a result (use `--tag` for a new
copy). The step-by-step recipes for both studies, V100 notes and the experiment catalog are in
[docs/running_experiments.md](docs/running_experiments.md).

## Team

| | contribution |
|---|---|
| Victor | the baseline agent, the launcher, 1.5B and 3B training, curriculum code, the 1.5B analyses, probe geometry and the all-pairs CKA matrix |
| Salaar | 7B training (full and partial view), probing, the controlled designs, running the analyses, the report template |
| Shriaan | the representation-analysis runbook (the plan and its decision rule) |
| Sandra | the tabular reward-shaping study (branch `sandra`) |

## Acknowledgments

The 1.5B models were trained and analysed on UCSB's pod cluster and the 7B models on styx. The task is BabyAI
from the Farama Foundation's MiniGrid; the models are Alibaba's Qwen2.5-Instruct.

**On the use of Claude.** Large parts of this repository were written with Claude, Anthropic's AI model, used
through Claude Code as a coding and analysis assistant. On Victor's side, Claude wrote most of the code for the
experiment launcher, the 1.5B training and analysis setup, the probe-geometry and CKA-matrix analyses and their
interactive pages, submitted and monitored the cluster jobs, summarized the results, and wrote much of the
documentation, including this README. Salaar's work used Claude in the same way (commits marked
"Co-Authored-By: Claude"). The research question, the choice of experiments and the interpretation were
directed and checked by the team. Every number reported here comes from code and configs in this repository,
and the recorded settings and commits let it be reproduced.
