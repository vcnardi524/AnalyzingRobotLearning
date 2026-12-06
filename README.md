# Reward shaping in BabyAI PickupDist

When does reward shaping change the optimal way to finish a task, and when does it change how quickly tabular Q-learning finds a good solution? This study compares sparse, distance-shaped, and semantic rewards in ten fixed BabyAI rooms using exact reset-state optimization and matched interaction budgets.

At discount 1, distance shaping preserved the complete sparse-optimal trajectory set under the study's endpoint conditions. Standard distance shaping reached 83.8% mean greedy success at 50,000 interactions, compared with 72.1% for sparse reward. Strong semantic shaping changed the exact optimum in eight of ten rooms at the same discount.

This is the BabyAI reward-shaping study for the UCSB CS291K AnalyzingRobotLearning class project.

## Where to start

| File or folder | Contents |
|---|---|
| [Project summary](PROJECT_SUMMARY.md) | Research question, study design, main findings, and scope |
| [Research specification](RESEARCH_SPEC.md) | Environment, state, reward definitions, and experimental protocol |
| [General theory](docs/general_theory.md) | Potential shaping, critical coefficients, and regret |
| [Final findings](docs/final_findings.md) | BabyAI applications of the theory and main experimental results |
| [Combined report](docs/combined_research_report.md) | Full learning tables and comparison with exact optima |
| [Exact optima](artifacts/exact_optima/) | Room certificates, action sequences, coefficient boundaries, and figures |
| [Exact regret](artifacts/exact_regret/) | Per-room and aggregate task and cross-reward regret |
| [Learning results](artifacts/learning/) | Study configuration, checkpoint tables, matched comparisons, and figures |
| [Source](reward_shaping/) and [tests](tests/) | Validated transition model, reward functions, exact search, and tabular learning |

The results describe independently trained policies in fixed rooms. The local research archive holds earlier phase notes, raw learning traces, saved training states, and follow-up diagnostics outside this branch.

## Setup and verification

The study used Python 3.14, MiniGrid 3.2.0, and Gymnasium 1.4.0. From the repo root, with the optional BabyAI done mode disabled:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
unset BABYAI_DONE_ACTIONS
python -m pip install -r requirements.txt
python -m pytest -q tests
```

The numerical backup tests that require optional PyTorch skip when it is unavailable.

## Reproduce the analyses

Regenerate the exact certificates and their figures from the repo root. These commands write to the published artifact paths.

```sh
python -m reward_shaping.robustness
python -m reward_shaping.parametric
python -m reward_shaping.discount_boundary
python -m reward_shaping.regret
python -m reward_shaping.plot_parametric
python -m reward_shaping.plot_robustness
python -m reward_shaping.plot_regret
```

To rerun the learning study and summarize the resulting runs, use the checked-in exact certificates and the commands below. This is the full interaction-budget study and can take substantial compute time. Fresh runs and summaries go to the ignored local reproduction directory. The existing tables and figures are available directly under the published learning folder.

```sh
python -m reward_shaping.full_learning --workers 4
python -m reward_shaping.analyze_learning
```

## Codex disclosure

Codex assisted with revising the mathematical framework, checking reported thresholds and regret values against archived certificates, and preparing the repository documentation and publication layout. The experiments use classical tabular reinforcement learning. No LLM is part of the research pipeline.
