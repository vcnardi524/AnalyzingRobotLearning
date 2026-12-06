# Research Project: Reward Shaping in Classical Reinforcement Learning

## Research objective

Investigate mathematically and empirically how different reward shaping functions affect optimal policies and learning dynamics in a BabyAI gridworld.

This is a standalone classical RL research project. Do not access or depend on any external project repository. The research pipeline uses no LLMs, neural networks, or GRPO. Local development uses CPU and NumPy. Optional PyTorch is permitted for numerical Bellman backups on the cluster.

The two main research questions are:

1. Do different reward shaping functions induce different optimal policies?
2. How do different reward shaping functions affect the learning dynamics of tabular Q-learning?

## 1. Environment

Use the existing MiniGrid/BabyAI environment:

- Environment ID: `BabyAI-PickupDist-v0`
- MiniGrid version: 3.2.0
- Gymnasium version: 1.4.0
- Grid: 7×7, with a 5×5 interior.
- Five objects, including the mission target and distractors.
- Full spatial observability.
- External episode cap: 49 actions.
- Fixed environment seeds: 0–9.
- Preserve the original environment dynamics and mission generation.

Use all five actions:

- TURN_LEFT
- TURN_RIGHT
- MOVE_FORWARD
- PICKUP
- DROP

Do not remove object manipulation or restrict the action space without my explicit approval.

Distinguish the environment's internal maximum step count from the external 49-action cap. The effective horizon is their minimum, but the sparse reward uses the environment's internal maximum step count.

## 2. State representation

Construct a hashable, reward-relevant Markov state containing:

- Agent position (x, y).
- Agent orientation.
- Object positions and persistent identities.
- Object colors and types, either explicitly or through fixed room metadata.
- Currently carried object.
- Previously faced objects, represented by a bitmask.
- Elapsed episode time.
- Mission, either explicitly or through fixed room metadata.

Object identities must persist across pickup and drop operations.

Inspect MiniGrid's internal task state and include any additional variables required to faithfully reproduce its dynamics.

Use the same augmented state representation across reward conditions for controlled comparisons.

## 3. Reward functions

Implement three reward conditions independently.

### Sparse reward

Use the original BabyAI reward:

R = 1 − 0.9 × (steps / environment_max_steps)

upon successful completion, and zero otherwise.

### Distance shaping

Define d(s) as the shortest number of navigation actions needed to reach a position and orientation facing any pickup-able object matching the mission.

Compute this distance using BFS over (x, y, orientation), accounting for obstacles. Navigation actions are turning left, turning right and moving forward.

Define:

d0 = max(d(initial_state), 1)

Phi(s) = −d(s)/d0

If no matching object is reachable, define Phi(s) = 0.

The shaping reward is:

F(s,s') = c × [Phi(s') − Phi(s)]

Set the post-transition potential to zero upon environment termination, but not merely because the external step cap is reached.

Total reward = sparse reward + shaping reward.

Coefficients:

- Standard distance: c = 0.5
- Strong distance: c = 2.0

### Semantic shaping

Classify objects relative to the mission:

- Full match: matches all specified attributes.
- Partial match: matches exactly one of color and type when both are specified.
- Nonmatch: neither.

Facing an object for the first time in an episode produces:

- Full match: +0.3
- Partial match: +0.1
- Nonmatch: 0

An object already faced at initialization is marked as encountered without awarding a bonus.

Wrong pickup penalties:

- Partial match: −0.15
- Nonmatch: −0.3

Successfully dropping a wrong object produces +0.15.

Facing bonuses occur only once per object per episode. Pickup and drop rewards are event-based.

Do not award semantic shaping terms on environment-terminated transitions.

Total reward = sparse reward + c × semantic shaping.

Coefficients:

- Standard semantic: c = 1.0
- Strong semantic: c = 4.0

## 4. Exact optimization

The study uses ten fixed room seeds, 0–9, with five movable objects per room. Reachability profiling measured growth before exact optimization. The reported exact results concern reset trajectories. The solver uses shortest-path search for the sparse comparator and bounded search with admissible continuation bounds and rational score comparisons for the general reward objectives. It retains relevant ties and representative witnesses. The set comparisons and directed regret certificates use exact reset objectives. Full-state optimal-policy agreement across every reachable state was outside the reported scope.

The original grid covers five reward conditions at discounts 1 and 0.95. The semantic envelopes cover coefficients from 0 to 4 at those discounts. Additional room-0 calculations examine the undiscounted envelope and discount sensitivity. [Exact optima](artifacts/exact_optima/) · [Exact regret](artifacts/exact_regret/)

## 5. Tabular Q-learning

Each primary condition used ten independent learning seeds per room and one million interactions per run. Training used zero Q initialization, sparse tables, learning rate 0.1, and epsilon decaying linearly from 1 to 0.05 over the first 200,000 interactions. Terminal and cutoff updates use zero continuation value. Greedy evaluation was separate from training, with 32 rollouts at each of eight common checkpoints and independent evaluation randomness.

The analysis averages rollouts within each trained policy, learning seeds within each room, and room means equally. It reports success, length, encounters, objective gaps, and cumulative and per-episode training regret separately. Additional runs compare semantic coefficients, with selected continuations to five million interactions. [Learning configuration](artifacts/learning/manifest.json) · [Combined report](docs/combined_research_report.md)

## 6. Reproducibility and scope

Keep the pinned MiniGrid and Gymnasium releases, the original mission dynamics, the shared augmented state, and the distinction between environment termination, internal truncation, and the external action cap. The independent transition model was validated against MiniGrid. Use sparse state storage and record configurations, seeds and raw records. The public artifacts contain the exact certificates and compact learning results. Detailed run histories remain in the local research archive.

The study uses classical tabular reinforcement learning on fixed rooms. The exact reset certificates and finite-budget learning measurements have separate scopes. [General theory](docs/general_theory.md) · [Final findings](docs/final_findings.md)
