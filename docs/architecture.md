# How the code fits together

Four packages do the work, one launcher runs them, and every setting is defined once next to the code that
uses it. Running things: [running_experiments.md](running_experiments.md). The prompts and the trajectory format:
[environment_and_prompts.md](environment_and_prompts.md).

## The big picture

```mermaid
flowchart TB
    subgraph launch["Launch (run.sh, slurms/, runner/)"]
        X["experiments/&lt;name&gt;.json"] --> RS["./run.sh"] --> J["Slurm job<br/>runner/run.py"]
    end
    J --> EV["evaluation/<br/>frozen model plays rooms"]
    J --> TR["training/<br/>GRPO + LoRA"]
    J --> AN["analysis/<br/>probes, CKA, geometry, controls"]
    subgraph agent["The agent (shared by all three)"]
        ENV["environments/<br/>MiniGrid + text encoder"] <--> POL["policy/<br/>prompt, LLM, action parser"]
    end
    EV --> agent
    TR --> agent
    TR -->|"checkpoints/iter_NNNN (LoRA adapters)"| AN
    EV --> RES["results/&lt;name&gt;/&lt;run&gt;/"]
    TR --> RES
    AN --> RES
    RES --> FIG["figures, docs/, report/"]
```

## One step of the agent

The model is stateless: every step is a fresh prompt. Its only memory is the history block in the prompt.

```mermaid
sequenceDiagram
    participant Env as MiniGrid (environments/minigrid_wrapper.py)
    participant Enc as Encoder (environments/observation_encoder.py)
    participant Pr as Prompt (policy/prompt.py)
    participant LLM as LLM (policy/llm.py, vLLM)
    participant Pa as Parser (policy/action_parser.py)
    Env->>Enc: observation (what the agent may see)
    Enc->>Pr: text: objects, positions, "directly in front of you", or a 7x7 view
    Pr->>LLM: system prompt + mission + history + current view
    LLM->>Pa: {"action": "TURN_LEFT"}
    Pa->>Env: action id (invalid output: re-prompt up to 2 times)
    Env-->>Env: step: new state, reward, done?
```

- **Full view** (`obs_format: full_text`, no history): the whole room as a list of objects with their offsets
  from the agent, plus what is directly in front.
- **Partial view** (`obs_format: text` + recent history): only the 7x7 cone in front of the agent, so it has to
  remember what it saw.

## One GRPO training iteration (`training/__main__.py`)

```mermaid
flowchart LR
    A["8 rooms<br/>(seeds_per_iteration)"] --> B["8 rollouts per room<br/>with the current LoRA (vLLM)"]
    B --> C["rewards per step<br/>sparse success + shaping<br/>(training/rewards.py)"]
    C --> D["advantages vs the other 7 attempts<br/>episode + step level (GiGPO)<br/>(training/advantages.py)"]
    D --> E["clipped policy-gradient loss<br/>(training/loss.py)"]
    E --> F["update LoRA weights<br/>(training/learner.py)"]
    F --> G["sync adapter into vLLM"]
    G --> A
    F -.->|"at iterations 0, 1, 2, 4, ..., 80"| H["save checkpoint +<br/>greedy eval on 50 unseen rooms"]
```

The numbers are the 1.5B settings (`experiments/pickupdist_1p5b_grpo.json`: 8 rooms x 8 rollouts, LoRA rank 64,
learning rate 2e-6, no KL term, 80 iterations).

**The two rewards** (both keep the game's own success reward, `1 - 0.9 * steps / max_steps`, on top):

| reward | pays for | property |
|---|---|---|
| `distance` | each step that shortens the exact number of actions to face the nearest target (potential-based shaping) | leaves the best route unchanged |
| `semantic` | first facing an object that matches the mission (+0.3) or shares one attribute (+0.1); penalties for picking up a wrong object | can make a detour optimal (it does in 144 of 250 test rooms) |

## The analysis pipeline

```mermaid
flowchart TB
    CK["checkpoints of every run<br/>(base + iterations 1..80)"] --> EX
    PS["fixed probe states<br/>full view: analysis/probe_data.py (2,445)<br/>partial view: analysis/probe_data_partial.py (2,964)"] --> EX
    EX["hidden states at the last prompt token,<br/>every layer, every model<br/>(analysis/extract.py; probe mode)"] --> H[("hidden/*.npy")]
    H --> P["probes: what is readable?<br/>analysis/probes.py, reprobe.py"]
    H --> C["CKA vs base, seed vs reward<br/>analysis/probes.py, seed_compare.py"]
    H --> CM["all-pairs CKA matrix + reward gap<br/>analysis/cka_matrix.py, cka_reward_gap.py"]
    H --> G["probe geometry: drift, angles, overlap, PCA<br/>analysis/probe_geometry.py"]
    H --> R["reward vs seed controls<br/>update_subspace.py, reward_signature.py, compare.py"]
    CK --> PT["perturbations (GPU)<br/>analysis/perturb.py"]
    CK --> FULL["representation-analysis runbook<br/>analysis/full/ (behaviour, patching, SAE, hints, ...)"]
```

- **Why the last prompt token:** it is where the model decides its action.
- **Why fixed probe states:** every model sees exactly the same inputs, so their hidden states can be compared
  directly. Every checkpoint is a LoRA adapter on the same base model, so they also share coordinates.
- **Probe split:** by room (env seed % 5), so no room layout is in both the fitting and the test rows.

## Repository map

| path | what it is |
|---|---|
| `run.sh` | the one entry point for every experiment |
| `experiments/*.json` | one file per experiment ([catalog](running_experiments.md#experiment-catalog)); `experiments/tests/` holds smoke tests and pilots, `experiments/manifests/` input lists for some analyses |
| `slurms/_job.slurm`, `slurms/resolve.py`, `slurms/gpu_preflight.py` | the job template, the experiment validator and grouper, and the in-job GPU check |
| `runner/config.py`, `runner/run.py` | shared settings and defaults (incl. the pod and styx cluster rules); the run file every job executes |
| `environments/` | MiniGrid wrapper and the observation-to-text encoder |
| `policy/` | prompt construction, LLM backends (vLLM, HF, test policies), action parsing |
| `evaluation/` | task `evaluation`: play rooms with a frozen model, compute metrics |
| `training/` | task `training`: GRPO/GiGPO with LoRA, the reward shapings, curriculum training |
| `analysis/` | task `analysis`: probe states, hidden-state extraction, probes, CKA, probe geometry, CKA matrix, reward-vs-seed controls, perturbations |
| `analysis/full/` | the representation-analysis runbook and the follow-up studies (hints, obstacles, steering, stitching, reward signals); see [analysis/full/README.md](../analysis/full/README.md) |
| `tests/` | CPU-only tests (`python -m pytest`), no model download needed |
| `results/` | experiment outputs. Data stays local; PNG/HTML figures are committed. `results/figures/` holds the curated summary figures |
| `report/` | the paper draft (`main.tex`) and its figures |
| `docs/` | everything written down; start at [docs/README.md](README.md) |

## Analysis modules at a glance

| module | question it answers |
|---|---|
| `analysis/probes.py` | Can a linear readout find concept X in layer L? How similar are two models (linear CKA)? |
| `analysis/reprobe.py` | Same probes on saved hidden states, with harder concepts and bootstrap intervals |
| `analysis/seed_compare.py` | Is the difference between rewards larger than the difference between seeds? |
| `analysis/update_subspace.py` | Do all runs change the model along shared directions? What do those changes encode? |
| `analysis/reward_signature.py` | Can a classifier name the reward of a held-out seed's run from its update? |
| `analysis/compare.py`, `analysis/report.py` | Factorial reward vs seed vs sampling comparison; the auto-generated report |
| `analysis/perturb.py` | Which edits to a state change the representation and the chosen action? |
| `analysis/probe_geometry.py` | Where do probe directions point, how do they rotate over training, what does PCA show of them? |
| `analysis/cka_matrix.py` | CKA between every two models, ordered by success, with an interactive layer slider |
| `analysis/cka_reward_gap.py` | Are same-reward runs more alike than cross-reward runs, per layer and iteration? |
| `analysis/full/*` | Behaviour on 250 rooms, activation patching, SAE, prompt-hint ablations and conflicts, obstacles, steering, stitching, reward-signal and gradient agreement |
