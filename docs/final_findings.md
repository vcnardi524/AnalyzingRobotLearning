# Final findings · Reward shaping in BabyAI PickupDist

The general framework establishes when potential differences preserve the complete set of optimal reset trajectories, how semantic rewards change that set, and how to measure the resulting loss under another objective. The sections below apply those results to the BabyAI configuration, then compare the exact optima with the learning measurements. [General theory](general_theory.md)

## Experimental configuration

The study uses ten fixed 7×7 rooms, five movable objects per room and five actions. The internal episode horizon and the external cap are both $H=49$. Sparse reward pays $R=1$ with a time penalty of $\beta=0.9$ on success. The tested discounts are $\gamma=1$ and $0.95$, with additional discounts in the exact sensitivity analysis. The semantic bonus and penalty magnitudes are $(b_f,b_p,p_p,p_n,b_d)=(0.3,0.1,0.15,0.3,0.15)$. Standard and strong semantic shaping use $c=1$ and $4$. Standard and strong distance shaping use $c=0.5$ and $2$. [Research specification](../RESEARCH_SPEC.md)

## Distance shaping and optimal trajectory sets

The implemented potential is minus the shortest navigation distance to face a matching object, normalized by the reset distance with a floor of one in the denominator. The potential is zero when no match is reachable and on environment termination. A truncation or external cap alone retains the computed potential, which is nonpositive. With feasible positive-reward success, these endpoints satisfy the undiscounted preservation conditions in the general theory. Both distance coefficients therefore preserve the complete sparse-optimal trajectory set at $\gamma=1$. Exact computation independently certified the same set equality at $\gamma=0.95$ for all ten rooms and both coefficients. [Exact room certificates](../artifacts/exact_optima/)

## Semantic thresholds in rooms 0 and 9

The general pairwise formula charges $9/490$ in sparse return per extra action at $\gamma=1$. The following certified witnesses illustrate how the net semantic gain determines the coefficient needed to offset that cost.

| Room | Successful lengths compared | Additional semantic return | Pairwise coefficient |
|---|---|---|---|
| 0 | 7 to 14 | $1/10$ from one partial encounter, with the pickup penalty and drop bonus canceling | $(9/490)\cdot 7/(1/10)=9/7$ |
| 9 | 4 to 7 | $3/10$ from one additional full encounter | $(9/490)\cdot 3/(3/10)=9/49$ |
| 9 | 7 to 11 | $3/10$ from one additional full encounter | $(9/490)\cdot 4/(3/10)=12/49$ |

**Room-specific global results.** In room 0, an exhaustive trajectory-class bound gives the envelope $\max(61/70+0.3c,\ 26/35+0.4c)$ for every $c\ge0$ at $\gamma=1$. Seven actions are optimal below $9/7$, both lengths tie at $9/7$, and 14 actions are optimal above it. In room 9, exact optimization certifies all three successive regimes on $[0,4]$ at $\gamma=1$, with adjacent lengths tying at the stated breakpoints. At $\gamma=0.95$, room 9 retains those lengths in the same order with breakpoints near $0.70360$ and $0.86110$. Room 0 retains the seven-action regime throughout that interval at $\gamma=0.95$. At $\gamma=0.99$, the room-0 certified breakpoint on $[0,4]$ is approximately $2.3717257085$. At $c=4$, the room-0 pairwise discount crossing is near $\gamma=0.9813558$. Global optimality around that crossing was checked at individual rational discounts. [Room 0 coefficient certificates and event timings](../artifacts/exact_optima/room_0_coefficient_certificates.json) · [Room 0 discount boundary](../artifacts/exact_optima/room_0_discount_boundary.json) · [Multi-room envelope certificates](../artifacts/exact_optima/)

**Across the fixed rooms.** At $\gamma=1$, standard semantic shaping changes the sparse-optimal set in seven rooms and strong semantic shaping changes it in eight. At $\gamma=0.95$, those counts are three and seven. Rooms 2 and 9 have two certified interior breakpoints at $\gamma=0.95$. All certified optima in the original condition grid succeed. [Robustness results](../artifacts/exact_optima/)

## Task and cross-reward regret

The successful-trajectory task-regret formula gives $9/70$ for seven extra actions at $\gamma=1$. In room 0, regret is zero below $9/7$ and $9/70$ above it. At the breakpoint the tie-aware bounds are $[0,9/70]$, attained by the two optimal lengths. In room 9, the four- and 11-action optima under sparse and strong semantic reward also differ by seven actions.

For sparse and strong semantic shaping, $c_i=0$ and $c_j=4$. In room 0 the semantic gain is $1/10$, so sparse → strong regret is $4(1/10)-9/70=19/70$ and strong → sparse regret is $9/70$. Their sum is $2/5$. In room 9 the gain is $3/5$, so sparse → strong regret is $4(3/5)-9/70=159/70$ and strong → sparse regret is $9/70$. Their sum is $12/5$. These are applications of the paired-witness identity at $\gamma=1$. At $\gamma=0.95$, both directions are zero in room 0. In room 9, substituting the archived discounted return differences gives approximately $1.31407$ for sparse → strong and $0.31662$ for strong → sparse. Exact secondary optimization certified all 500 directed cells in the original condition grid, including the tie-aware extrema. Raw magnitudes depend on the destination reward scale. [Exact regret report](../artifacts/exact_regret/)

## Empirical learning under matched budgets

The learning study trained 1,000 primary tabular Q-learning policies plus 470 additional coefficient policies and continued nine diagnostics. The exact trajectory-set results describe the optimization target. The learning curves measure the behavior of policies trained for finite interaction budgets.

At 50,000 interactions and $\gamma=1$, standard distance shaping reached **83.8%** mean greedy success versus **72.1%** for sparse reward, even though the objectives have the same complete optimal trajectory set. At one million interactions, aggregate greedy success was 100.0% across the original conditions. At $\gamma=1$, the fractions of evaluated trajectories attaining their own exact optimum were **30.0%** for sparse reward and **13.0%** for strong semantic shaping. The coefficient study also measures success, encounter timing and optimality separately. For example, at one million interactions in room 0 with $\gamma=1$ and $c=4$, evaluated success was 100.0% and reward optimality was 0.0%. The selected continuations extend to five million interactions. [Learning curves and training regret](combined_research_report.md#part-2--full-learning-experiment-and-regret) · [Coefficient study and continuation](combined_research_report.md#part-3--learned-versus-certified-behavioral-transitions)

Exploratory cumulative regret sums realized gaps over completed training episodes. At a matched interaction budget, completed episode counts and per-episode regret provide context for those sums. Greedy evaluation uses separate rollouts. Aggregate comparisons describe the fixed rooms and the specified training schedule. Variability across independently trained policies and variability across rooms are reported separately. Repeated rollouts measure behavior within a trained policy, and finite-budget results leave asymptotic convergence and learned coefficient thresholds open. [Learning methods and variability](combined_research_report.md#part-2--full-learning-experiment-and-regret)

## Implications for representation experiments

Distance shaping illustrates how a reward change can alter learning efficiency while preserving the exact trajectory set. Semantic shaping shows how the reward can also change the exact optimum. These results motivate measuring reward, behavior and representation changes separately in the partner experiments. Representation effects require direct measurement under those experiments' objectives.
