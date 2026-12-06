# Reward shaping in BabyAI PickupDist · Combined research report

This document combines the scientific findings, the full tabular Q-learning results, and the learned-versus-certified transition analysis. It contains the main results and methods. The published artifacts include exact certificates, learning summaries, and figures. Full run records are held in the local research archive.

## Part 1 · Final findings

The standalone theory derives the conditions for trajectory-set preservation, semantic thresholds and directed regret. The revised findings apply those results to the certified BabyAI trajectories. [General theory](general_theory.md) · [Final findings](final_findings.md)

This study uses ten fixed 7×7 BabyAI rooms with five movable objects, five actions, a 49-action horizon and exact reset-state optimization. The learning experiment trained **1,000 primary tabular Q-learning policies**, plus **470 additional coefficient policies** and **9 continued diagnostics**. The analytical, exact computational and empirical claims below have different scopes.

### A. Reward signals that preserve optimal behavior

**Proof for undiscounted distance shaping.** Every successful trajectory from a fixed reset gets the same potential difference. An unsuccessful truncation earns no more potential difference because its outgoing potential is nonpositive. With a feasible success and positive sparse return, standard and strong distance shaping preserve the set of sparse-optimal trajectories. **Exact computation** found the same set equality at γ = 0.95 in all ten rooms. Discounted potential differences do not telescope completely, so this latter equality is room-specific. [Exact room certificates](../artifacts/exact_optima/)

### B. Reward signals that change optimal behavior

**Exact computation.** At γ = 1, standard semantic reward changes the optimum in seven rooms and strong semantic in eight. At γ = 0.95 those counts are three and seven. Some detours obtain partial-match bonuses, while others encounter additional full matches. Seed 0 under strong undiscounted semantic reward takes 14 actions versus seven under sparse reward. Seed 9 moves from four to 11 actions even though there are no partial matches. All certified optima in the original condition grid succeed. [Robustness report](../artifacts/exact_optima/)

### C. Critical coefficients and discount-dependent regimes

**Global proof for seed 0 at γ = 1.** The upper envelope is `max(61/70 + 0.3c, 26/35 + 0.4c)` for c ≥ 0. Both lengths tie at **c = 9/7**. **Exact computational certificates** establish different critical coefficients across rooms and multiple regimes in seeds 2 and 9 at γ = 0.95. For seed 0, the continuous pairwise c = 4 boundary lies near γ = 0.9813558. Global optimality around it was checked at individual rational discounts. [Theory and boundary derivation](../artifacts/exact_optima/room_0_coefficient_certificates.json)

### D. Exact task regret and cross-reward regret

The original sparse loss for a γ = 1 successful detour is **0.9 times the extra actions divided by 49**. At a breakpoint it can have a range, such as [0,9/70] in seed 0 at c = 9/7. **Exact secondary optimization** certified all 500 directed cross-reward cells. The direction matters. In seed 9 at γ = 1, sparse → strong semantic regret is 159/70 and strong semantic → sparse is 9/70. Raw cross-objective magnitudes depend on destination reward scale. [Exact regret report](../artifacts/exact_regret/)

### E. Learning efficiency and realized training regret

**Empirical results.** At 50,000 interactions and γ = 1, mean greedy success was **83.8%** for standard distance and **72.1%** for sparse reward. The report gives matched comparisons and separates run-level variability from room-level variability. Exploratory cumulative regret sums actual completed episodes. Compare it with per-episode rates and completed episode counts at the same interaction budget, and keep it separate from greedy evaluation gaps. The common original sparse objective permits comparison across reward scales. [Learning curves and training regret](#part-2--full-learning-experiment-and-regret)

### F. Discrepancies between theoretical and learned behavior

**Empirical results.** At one million interactions, seed 0 at γ = 1 and c = 4 had **100.0%** success and **0.0%** reward-optimal evaluated trajectories. The coefficient study measures success, encounter timing and optimality separately. The targeted continuation to five million tests whether selected gaps shrink. Neither finite-budget success nor failure establishes an asymptotic limitation or a sharp learned coefficient threshold. [Coefficient study and continuation](#part-3--learned-versus-certified-behavioral-transitions)

### Implications for representation experiments

Different rewards can preserve the same exact trajectory set and still change learning efficiency, as the distance comparisons illustrate. They can change the exact set while producing similar observed behavior at a finite budget, or change both. In the partner's LLM representation experiments, these cases motivate reporting reward changes, behavior changes and representation measurements separately. The classical trajectories do not establish representation differences, and the tabular objectives are not equivalent to the combined GiGPO objective.

The conclusions are for fixed rooms, the specified state representation and one learning schedule. Greedy rollout repetitions estimate behavior for a trained policy and do not supply independent training replicates. The three reports link to exact witnesses, replayable evaluation trajectories, configurations, plots and tests.

## Part 2 · Full learning experiment and regret

The primary study completed **1,000 independent training runs** across ten fixed rooms and ten reward-discount conditions. Each condition used ten learning seeds per room. Every run received exactly one million exploratory environment interactions. At each of eight common checkpoints, 32 trajectories from reset evaluated the greedy policy with uniform tie-breaking and independent evaluation RNG. Evaluation did not consume the training budget.

### Design and statistical unit

The validated deterministic transition model represents the same five objects, five actions and 49-action horizon as MiniGrid. Q-learning used the shared elapsed-time and encounter-augmented state, α = 0.1 and zero initialization. ε fell linearly from 1 to 0.05 over 200,000 interactions, then remained 0.05. Training and evaluation used separate RNG streams. The same room and training-seed labels were matched across conditions. Configurations reset the table and both streams independently. A checkpoint may interrupt an exploratory episode, and training resumes from that state after evaluation.

Each table cell first averages evaluation rollouts within a trained policy, then learning seeds within a room, then the ten room means equally. Room-specific CSV columns report sample SD across seeds. Aggregate figures show ±1 sample SD across the ten matched seed-index averages of the fixed room sample. Across-room SD of the ten room means is recorded separately. These are descriptive variability measures, not confidence intervals for unseen rooms. Mean successful length is conditional on success and excludes individual policies without any evaluated success at that checkpoint. [Room-level results](../artifacts/learning/room_learning.csv) · [Aggregate means and variability](../artifacts/learning/aggregate_learning.csv) · [Matched differences versus sparse](../artifacts/learning/matched_vs_sparse.csv)

### Greedy performance

| γ | Reward | Success at 50k | Success at 200k | Success at 1M | 1M reward-optimal | 1M task regret | 1M Q states |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1.00 | Sparse | 72.1% | 99.1% | 100.0% | 30.0% | 0.1133 | 25,340 |
| 1.00 | Distance | 83.8% | 100.0% | 100.0% | 47.0% | 0.0189 | 26,743 |
| 1.00 | Strong distance | 84.7% | 100.0% | 100.0% | 65.0% | 0.0136 | 26,989 |
| 1.00 | Semantic | 80.8% | 100.0% | 100.0% | 14.0% | 0.0891 | 22,443 |
| 1.00 | Strong semantic | 80.7% | 100.0% | 100.0% | 13.0% | 0.1038 | 22,740 |
| 0.95 | Sparse | 72.1% | 99.1% | 100.0% | 39.0% | 0.1065 | 25,415 |
| 0.95 | Distance | 84.4% | 100.0% | 100.0% | 94.0% | 0.0011 | 26,907 |
| 0.95 | Strong distance | 84.4% | 100.0% | 100.0% | 95.0% | 0.0011 | 27,101 |
| 0.95 | Semantic | 80.8% | 100.0% | 100.0% | 30.0% | 0.0812 | 22,474 |
| 0.95 | Strong semantic | 81.0% | 100.0% | 100.0% | 26.0% | 0.0827 | 22,806 |

Reward-optimality uses the exact reset-state shaped value as comparator. A replayed evaluation return must agree within 10⁻⁹. This tolerance covers floating-point accumulation across at most 49 bounded rewards and rational-to-float coefficient conversion. A successful trajectory with an optimal length may still collect the wrong reward events. Raw shaped gap is comparable across budgets for a single objective. Original-task regret uses the same undiscounted sparse comparator for all settings. [Learning curves](../artifacts/learning/figures/learning.pdf) · [Own-objective gap curves](../artifacts/learning/figures/objective_gaps.pdf)

### Exploratory training regret

For each completed exploratory episode k, we add the actual realized regret `V_c* − G_c(k)` and the undiscounted task regret `S_1* − S_1(k)`. In the latter, a failed episode has zero sparse return. Checkpoints store both sums, mean regret per completed episode, completed episode counts and the number of actions already taken in the unfinished episode. The unfinished episode enters the sum only on completion. Greedy evaluation gaps use a separate policy and separate trajectories. Neither quantity estimates expected regret without accounting for sampling.

| γ | Reward | 1M completed episodes | Cumulative original regret | Original regret per completed episode | Cumulative own-objective regret |
|---:|---|---:|---:|---:|---:|
| 1.00 | Sparse | 138,991 | 8,610.1 | 0.1552 | 8,610.1 |
| 1.00 | Distance | 162,614 | 5,794.3 | 0.0530 | 6,390.0 |
| 1.00 | Strong distance | 167,582 | 5,421.0 | 0.0496 | 7,816.3 |
| 1.00 | Semantic | 124,646 | 8,461.0 | 0.1318 | 27,651.6 |
| 1.00 | Strong semantic | 116,491 | 9,003.9 | 0.1438 | 94,750.3 |
| 0.95 | Sparse | 143,170 | 8,267.2 | 0.1484 | 13,770.1 |
| 0.95 | Distance | 181,384 | 3,951.4 | 0.0296 | 8,496.1 |
| 0.95 | Strong distance | 181,227 | 3,986.3 | 0.0307 | 13,894.2 |
| 0.95 | Semantic | 130,027 | 8,069.7 | 0.1234 | 18,318.2 |
| 0.95 | Strong semantic | 123,701 | 8,477.7 | 0.1286 | 69,481.6 |

The sums compare realized outcomes up to the same interaction budget, with different numbers of completed episodes. Report both episode counts and per-episode regret when interpreting them. A policy that completes episodes quickly can accumulate more episode terms. The mean per-episode column averages policy-level rates, giving each training run equal weight. Raw own-objective regret also changes with reward scale. [Training-regret and episode-count curves](../artifacts/learning/figures/training_regret.pdf) · [Raw checkpoint summaries](../artifacts/learning/checkpoints.csv)

### Original-task regret decomposition

For a learned greedy policy with mean undiscounted sparse return L, total original-task regret is `S* − L`. For any shaped-optimal comparator with sparse return C, the reward-induced term is `S* − C` and the learning-induced deviation is `C − L`. When the certified reward-induced range is [a,b], the possible deviations are [total−b,total−a], with paired endpoints that sum to the same total. A negative deviation means the learned policy outperforms that shaped-optimal comparator on the original task.

At one million interactions, **114 of 1,000 trained policies** had higher mean sparse return than at least one shaped-optimal comparator. **114** beat every shaped-optimal comparator for their objective. There were **250** runs whose exact reward-induced interval permitted a positive original-task loss. This compares finite greedy evaluations with deterministic exact references. It does not assert that every rollout beat the comparator.

| Seed 9 | γ | Reward-induced regret | Mean learning deviation | Mean total regret | Seeds beating every shaped optimum |
|---|---:|---:|---:|---:|---:|
| 9 | 1.00 | 0.1286 | -0.1139 | 0.0147 | 9/10 |
| 9 | 0.95 | 0.1286 | -0.1286 | 0.0000 | 10/10 |

 [Decomposition figures](../artifacts/learning/figures/decomposition.pdf) · Per-room decompositions and run-level task regret (local archive)

### Compute and artifacts

Four local CPU workers completed the primary stage in **813.1 s**. Supplemental coefficient runs took **439.8 s** and the targeted continuation took **29.5 s**. The coefficient stage overlapped with the primary stage on four additional local workers. The largest observed worker peak RSS across primary, coefficient and diagnostic stages was **118.4 MiB**, measured as per-process high-water RSS rather than simultaneous system memory. UCSB and GPU resources were unnecessary. Raw run JSON files contain per-trial metrics and one action ID per step for replay. Completeness checks require all ten seed files for each setting, all planned checkpoints and evaluation trials, and no greedy returns above a certificate beyond tolerance. The replay check matched **294 trajectories** against MiniGrid and reproduced Q-table size and episode counts at **160** overlapping budget-pilot checkpoints.

 [Manifest and exact references](../artifacts/learning/manifest.json) · Primary timing (local archive) · Raw runs and trajectories (local archive) · Tests (local archive) · MiniGrid trajectory replay check (local archive)

```sh
.venv/bin/python -m reward_shaping.full_learning
.venv/bin/python -m reward_shaping.verify_learning
MPLCONFIGDIR=.matplotlib .venv/bin/python -m reward_shaping.analyze_learning
.venv/bin/python -m pytest -q tests
```

## Part 3 · Learned versus certified behavioral transitions

The coefficient study covered **68 room-discount-coefficient settings** with ten independent learning seeds each. It reused 21 matching primary settings (c = 0, 1 and 4 at each included room-discount pair) and trained **470 additional policies**. The study includes rooms 0, 1, 2 and 9 at γ = 1, and rooms 1, 2 and 9 at γ = 0.95, where the certified envelope has a breakpoint on [0,4]. The training budget, update rule, RNG pairing and interaction schedule match the primary study.

Exact coefficient keys are rational strings. Training converts them to nearest float64 values. An evaluated trajectory counts as reward-optimal only if its return agrees within 10⁻⁹ with the certified exact rational objective at that coefficient. This rule includes every tied optimal class and rejects trajectories of an optimal length with inferior reward. Length distributions below and in the summary pool the same number of trials per policy and are descriptive. Uncertainty in plotted means uses sample SD across the ten independent training seeds.

Each pair includes c = 0, 1 and 4, the certified breakpoints, ±10% relative offsets and an interior point of each regime. Duplicate rational conditions were removed. Additional full-match frequency counts encountering more full matches than needed for one pickup, beyond any already encountered at reset. Additional partial-match frequency counts at least one new partial encounter. Neither metric requires success. Mean successful length is conditional on success.

### Matched coefficient comparisons around each breakpoint

| Room | γ | Coefficient | Exact optimal lengths | Success | Mean successful length | Extra full | New partial | Reward-optimal | Exact-objective gap (mean) | Task regret (mean) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.00 | 1.157143 | 7 | 100.0% | 11.30 | 0.0% | 0.0% | 0.0% | 0.0790 | 0.0790 |
| 0 | 1.00 | 1.285714 | 7 / 14 | 100.0% | 11.70 | 0.0% | 0.0% | 0.0% | 0.0863 | 0.0863 |
| 0 | 1.00 | 1.414286 | 14 | 100.0% | 12.20 | 0.0% | 0.0% | 0.0% | 0.1084 | 0.0955 |
| 1 | 1.00 | 0.165306 | 4 | 100.0% | 4.30 | 0.0% | 0.0% | 80.0% | 0.0055 | 0.0055 |
| 1 | 1.00 | 0.183673 | 4 / 7 | 100.0% | 4.60 | 0.0% | 0.0% | 50.0% | 0.0110 | 0.0110 |
| 1 | 1.00 | 0.202041 | 7 | 100.0% | 4.40 | 0.0% | 0.0% | 0.0% | 0.0129 | 0.0073 |
| 1 | 0.95 | 0.596309 | 4 | 100.0% | 4.10 | 0.0% | 0.0% | 90.0% | 0.0063 | 0.0018 |
| 1 | 0.95 | 0.662565 | 4 / 7 | 100.0% | 4.00 | 0.0% | 0.0% | 100.0% | 0.0000 | 0.0000 |
| 1 | 0.95 | 0.728822 | 7 | 100.0% | 4.00 | 0.0% | 0.0% | 0.0% | 0.0154 | 0.0000 |
| 2 | 1.00 | 0.330612 | 7 | 100.0% | 17.50 | 0.0% | 100.0% | 0.0% | 0.1565 | 0.1929 |
| 2 | 1.00 | 0.367347 | 7 / 9 / 11 | 100.0% | 16.80 | 0.0% | 100.0% | 0.0% | 0.1396 | 0.1800 |
| 2 | 1.00 | 0.404082 | 11 | 100.0% | 16.80 | 0.0% | 100.0% | 0.0% | 0.1429 | 0.1800 |
| 2 | 0.95 | 1.079836 | 7 | 100.0% | 15.30 | 0.0% | 100.0% | 0.0% | 0.2703 | 0.1524 |
| 2 | 0.95 | 1.199818 | 7 / 9 | 100.0% | 15.10 | 0.0% | 100.0% | 0.0% | 0.2583 | 0.1488 |
| 2 | 0.95 | 1.200785 | 9 | 100.0% | 15.10 | 0.0% | 100.0% | 0.0% | 0.2566 | 0.1488 |
| 2 | 0.95 | 1.319800 | 9 | 100.0% | 15.70 | 0.0% | 100.0% | 0.0% | 0.2849 | 0.1598 |
| 2 | 0.95 | 1.334206 | 9 / 11 | 100.0% | 15.00 | 0.0% | 100.0% | 0.0% | 0.2597 | 0.1469 |
| 2 | 0.95 | 1.467627 | 11 | 100.0% | 15.10 | 0.0% | 100.0% | 0.0% | 0.2791 | 0.1488 |
| 9 | 1.00 | 0.165306 | 4 | 100.0% | 4.60 | 0.0% | 0.0% | 60.0% | 0.0110 | 0.0110 |
| 9 | 1.00 | 0.183673 | 4 / 7 | 100.0% | 4.70 | 0.0% | 0.0% | 50.0% | 0.0129 | 0.0129 |
| 9 | 1.00 | 0.202041 | 7 | 100.0% | 4.30 | 0.0% | 0.0% | 0.0% | 0.0110 | 0.0055 |
| 9 | 1.00 | 0.220408 | 7 | 100.0% | 4.80 | 10.0% | 0.0% | 10.0% | 0.0191 | 0.0147 |
| 9 | 1.00 | 0.244898 | 7 / 11 | 100.0% | 4.50 | 0.0% | 0.0% | 0.0% | 0.0276 | 0.0092 |
| 9 | 1.00 | 0.269388 | 11 | 100.0% | 4.70 | 0.0% | 0.0% | 0.0% | 0.0459 | 0.0129 |
| 9 | 0.95 | 0.633238 | 4 | 100.0% | 4.30 | 0.0% | 0.0% | 80.0% | 0.0186 | 0.0055 |
| 9 | 0.95 | 0.703597 | 4 / 7 | 100.0% | 4.10 | 0.0% | 0.0% | 90.0% | 0.0064 | 0.0018 |
| 9 | 0.95 | 0.773957 | 7 | 100.0% | 4.00 | 0.0% | 0.0% | 0.0% | 0.0154 | 0.0000 |
| 9 | 0.95 | 0.774991 | 7 | 100.0% | 4.10 | 0.0% | 0.0% | 0.0% | 0.0221 | 0.0018 |
| 9 | 0.95 | 0.861101 | 7 / 11 | 100.0% | 4.00 | 0.0% | 0.0% | 0.0% | 0.0344 | 0.0000 |
| 9 | 0.95 | 0.947211 | 11 | 100.0% | 4.10 | 0.0% | 0.0% | 0.0% | 0.0763 | 0.0018 |

Across the **10** breakpoint neighborhoods, learned mean successful length increased in **3** when comparing 10% below with 10% above. The mean reward-optimal rollout share across neighborhoods was **32.0%** below and **0.0%** above, with each comparison using its own certified objective. In seed 0 at γ = 1, the new partial-match encounter share was **0.0%** below and **0.0%** above. The neighborhoods are descriptive paired comparisons across a fixed set of breakpoints. They do not identify a single sharp empirical threshold.

The published tables give the coefficient grid and paired estimates. Raw trial records and pooled length histograms are in the local archive. For the figure, shaded regions are the certified regimes, dashed horizontal lines show their optimal lengths, and coefficient-wise estimates describe learned behavior. An observed transition is not inferred solely from changes in average length. [Behavioral overlay](../artifacts/learning/figures/behavioral_transitions.pdf) · [Reward-optimality and task-regret overlay](../artifacts/learning/figures/transition_optimality.pdf) · [All coefficient settings](../artifacts/learning/coefficient_learning.csv) · [Paired seed differences across breakpoints](../artifacts/learning/paired_coefficient_differences.csv)

### Targeted continuation to five million interactions

The diagnostic considered rooms 0, 2 and 9 under strong semantic reward at γ = 1. For each candidate it selected the room if seeds 0–2 retained a mean exact-objective gap above 0.10 at one million interactions. The same runs resumed with their saved Q tables, current exploratory state, RNG states, episode accumulators and ε = 0.05. This targeted sample does not estimate the effect of extending training for the full study.

| Room | Continued seeds | Mean gap at 1M | At 2M | At 3M | At 5M | Reward-optimal at 5M |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3 | 0.3327 | 0.3327 | 0.3327 | 0.3327 | 0.0% |
| 2 | 3 | 0.1592 | 0.1592 | 0.1531 | 0.1469 | 0.0% |
| 9 | 3 | 2.2714 | 1.5633 | 1.5633 | 1.5633 | 0.0% |

The diagnostics ran **9 continuations**. Remaining gaps demonstrate finite-budget behavior. They do not rule out improvement under longer training or different exploration. Selection and thresholds (local archive) · Continuation records (local archive) · [Diagnostic curves](../artifacts/learning/figures/diagnostic.pdf) · Summary and length distributions (local archive)
