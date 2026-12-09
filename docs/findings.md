# Findings

Two studies with the same task and the same two rewards:

- **7B** (Qwen2.5-7B-Instruct, run on styx by Salaar): the main study, 5 training runs per reward and several
  controlled designs. Everything below "7B: main findings" is that study, moved here unchanged from the earlier
  README.
- **1.5B** (Qwen2.5-1.5B-Instruct, run on pod by Victor): 3 runs per reward, analysed with the same tools at
  every checkpoint up to iteration 80. Summary in the next section; details in [results_1p5b.md](results_1p5b.md).

The complete record, with a trust label for every result: [PROJECT_REFERENCE.md](PROJECT_REFERENCE.md).

## 1.5B: a reward effect in the late layers (exploratory)

- **Same skill:** both rewards reach 84–92% greedy success on 50 unseen rooms by iteration 80.
- **Same readable information:** probes find the same concepts equally well after either reward.
- **Different representations in the late layers:** at iteration 80, layer 28, every pair of runs trained with
  the same reward is more alike (CKA 0.87–0.94) than every pair trained with different rewards (0.77–0.85).
  The gap is zero up to layer 14, appears around iteration 8 and grows with training. A classifier trained on
  two seeds names the reward of the third seed's runs in 6 of 6 cases at layer 28.
- **How sure:** with 3 vs 3 runs no test can go below p = 0.1, and every test reached that floor. The 7B full
  view, with 5 vs 5 runs, showed no such effect. More 1.5B seeds would settle it.

![1.5B reward gap](../results/figures/1p5b/reward_gap.png)

## 7B: main findings

**Question:** if you train the same LLM agent on the same task with different rewards, does the reward change what the model represents inside?

**Answer:** when the agent sees the whole room, we found no detectable mark of the reward, in skill or inside the model. Part of the reason is that the two
rewards teach nearly the same thing once the agent sometimes succeeds. And much of what the agent learned was to trust hints in the text.

Everything in one place, with how far to trust each result: **[docs/PROJECT_REFERENCE.md](PROJECT_REFERENCE.md)**. Report: [report/main.tex](../report/main.tex).

## Main findings

**1. Different rewards, same skill.** Success on 250 unseen rooms, 5 training runs per reward:

| | untrained | distance reward | semantic reward |
|---|---|---|---|
| agent sees the whole room (full view) | 15% | 80% | 82% |
| agent sees part of the room (partial view) | 77% | 90% | 89% |

![learning curves](../results/figures/paper_learning_curves.png)

**2. In the full view, we can't find the reward inside the model, and the test can find real differences.**
- A classifier names the reward of an unseen run at chance (51%), but separates early from late training at 81%.
- Switching only the reward changes the model about as much as re-rolling only the sampling (similarity 0.890 vs 0.905, where 1 = identical).
- One training run per reward would have misled us: seed 0 showed a clear effect (+6.7 points) and seed 1 reversed it (−3.4).
- Runs trained with different rewards are as alike as runs trained with the same reward, also when we compare only each state's nearest neighbours
  (CKNNA, layer 24: 0.947 vs 0.942, p = 0.87). The partial view on the right is finding 6.

![CKNNA, same vs different rewards](../results/figures/cknna_same_vs_cross.png)

**3. Why the reward matters so little: the training signals mostly agree.** We scored all 156,928 training games with both rewards.
- If any of the 8 attempts in a room succeeds, both rewards push the model almost the same way (cosine 0.90–0.98). If all 8 fail, their advice is nearly unrelated
  in the full view (0.03) and weakly related in the partial view (0.24).
- The gradients agree too. On the same games, the two rewards' gradients have cosine 0.97 (full view) and 0.95 (partial view) in rooms with at least one success.
- In 144 of 250 test rooms the semantic reward's best route is a detour. Semantic-trained models take it in under 1% of games.

This is part of the explanation, not all of it: over all full-view games the signals still differ (0.65), yet the models end up alike.

![reward signal](../results/figures/paper_reward_signal.png)

**4. The models trust the hint, not the coordinates (full view).**
- Success falls from 81% to 29% without each object's relative position, and to 0.4% without the "directly in front of you" line. Both can be worked out from the coordinates in the prompt.
- If the hint swaps left and right while the coordinates stay correct, the models turn the wrong way in 81% of states where turning is the best move.

![hints](../results/figures/paper_hints.png)

**5. Different weights, similar models (full view).** Weight updates from different seeds are unrelated (cosine 0.00), yet two models get the same result in 93% of rooms. Ten
models together solve 88% of rooms, and one alone solves 81%.

**6. One possible exception: the partial view (exploratory).** Late in training, runs separate by reward, almost entirely along "is the target in view?" (55% of the variance at
layer 24 after distance training, 31% after semantic, 24% untrained). We found this by searching these same runs, and the two views differ in other training settings, so we can't say
that the partial view causes it.

**Limits:** one task, one main model, LoRA only, 5 runs per reward. Finding no effect does not prove there is none.

## 7B: all results in detail (2026-12-07)

**The question:** does the *kind of reward* used in RL change what an LLM agent represents internally?

**The setup:**
- **Model and method:** Qwen2.5-7B-Instruct, fine-tuned with GRPO (LoRA).
- **Task:** BabyAI **PickupDist**, a room with 5 objects ("pick up the green key"), described to the model in text.
- **Rewards compared:**
  - two dense rewards: `distance` (reward progress toward the target) and `semantic` (reward engaging objects that match the mission);
  - plain sparse success.
- **Scale:** 28 full-view training runs (below) plus 10 partial-view runs (5 seeds per reward). Full view: 5 seeds per reward, a 4× stronger contrast, a controlled branching design, and identical-config reruns.
- **Analysis:** hidden states of every model probed on the same 2,445 game states.

Details: [docs/pickupdist_grpo.md](pickupdist_grpo.md) (training) · [docs/probing.md](probing.md) (representations) · `results/report/REPORT.md` (auto-generated report, on styx).

The same analyses on the 1.5B runs (full view: distance vs semantic; partial view: trained vs base, with trajectory probe states): [docs/probing_1p5b.md](probing_1p5b.md).
How the probe directions are arranged in each checkpoint's own PCA space, and how their angles change over training: [docs/probe_geometry.md](probe_geometry.md).

**R1. Observation format decides whether RL can start.** The untrained model can't read an ASCII map (0% success). It can read a text description: 20% greedy, about 46% when sampling. So all training uses text.

![zero-shot success, grid vs text](../results/figures/observation_formats.png)

**R2. Every reward teaches the task.** Greedy success on 50 unseen rooms rises from 22% to 72–92%. Sparse reward works as well as dense here.

![training curves](../results/figures/training_curves.png)

**R3. The reward leaves no consistent mark on the representation.**
- **Classifier test:** trained on some seeds and tested on a held-out seed, a classifier can't tell which reward trained a model (32–39%, chance 50%).
- **Positive control:** the same classifier *can* tell the training stage (82–86%, 18/20 runs right). So the test has the power to detect a real signature.
- **Other measures agree:** probes, CKA, RSA and update geometry give the same result for distance vs semantic, for 4× stronger shaping, and for dense vs sparse.

![reward vs training stage classifier](../results/figures/reward_vs_stage.png)

**R4. Controlled test: changing the reward changes the representation no more than re-rolling the sampling.**
- **The design:** runs forked from a shared warm-up, so they share weights, optimizer state and training rooms.
- **The result:** branches that differ only in reward are as similar as branches that differ only in sampling seed (CKA 0.89 vs 0.90).

![branching design similarity](../results/figures/branching_similarity.png)

**R5. Why separately trained runs differ so much: a fragile first update.**
- **Same start:** identical configs give identical first rollouts.
- **Then divergence:** after one update, some runs stop using PICKUP and drop to 0% success. One identical rerun never recovered.
- **The fix:** warm-started runs never collapse, and are far more alike (CKA 0.90 vs 0.75).

![early collapse](../results/figures/early_collapse.png)

**R6. What RL *does* do, the same way in every run, whatever the reward:**
- **Shared update directions.** Every run's update lies in a common subspace, mostly the base model's own dominant directions (about 2/3 of the update variance in the top 64 of 3,584 directions).
- **Where the change happens.** Early and middle layers get a constant offset, and layers 18+ are restructured.
- **Behavior.** Every model becomes invariant to irrelevant details (e.g. a recolored distractor) and responds more selectively to relevant ones.

All 10 independent full-view runs at iteration 32:

![CKA by layer, all seeds](../results/figures/cka_by_layer_all_seeds.png)

**R7. The full representation-analysis runbook (Shriaan's spec) confirms it, under stricter controls.**
Details are in [docs/representation_analysis.md](representation_analysis.md) and the code is in
[analysis/full/](../analysis/full/README.md). It used the existing checkpoints, with no retraining. It added:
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

![known, not used, not computed](../results/figures/paper_know_vs_do.png)

**R10. In the partial-view setup, runs do separate by reward late in training (exploratory).**
- **The gap:** layer-24 CKA gap +0.075 (run-level p = 0.016) at iteration 80, not significant up to iteration 32. Most of it lies on one direction, "is the target
  in view?": 55% of layer-24 variance after distance training, 31% after semantic, 24% untrained.
- **How sure we are:** we found that direction by searching these same runs, and a classifier can't name a held-out run's reward
  (0.58, p = 0.24).
- **Steering:** pushing along the direction changes the top action 2.5–8.7× as often as a random push.
- **Not evidence that partial observability is the cause.** The views also differ in credit assignment (GiGPO vs episode-level), in
  malformed outputs (trained on vs dropped) and in history (none vs 4 steps).
- **Failures:** 70% of the trained models' failed games end on invalid actions such as `GO_TO blue box`.

![reward gap](../results/figures/paper_reward_gap.png)

**R11. Different weights, similar models.** LoRA updates from different seeds have cosine about 0, yet two full-view models get the same
result in 93% of rooms (69% if independent). In the full view, 33–41% of the state-dependent change at layer 24 lies in the untrained
model's top 8 of 3,584 directions.

![same rooms fail](../results/figures/paper_same_rooms.png)

**R12. RL keeps the information but moves the directions that read it (exploratory).** This is Victor's probe-geometry analysis
([docs/probe_geometry.md](probe_geometry.md)) on the 7B runs, plus significance tests.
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

![probe rotation](../results/figures/paper_probe_rotation.png)

All summary graphs: [results/figures/probe_geometry_7b/](../results/figures/probe_geometry_7b/).

**R13. All-pairs similarity of 89 full-view models** (base plus 88 checkpoints; Victor's CKA matrix, [docs/probe_geometry.md](probe_geometry.md)).
Models are nearly identical up to about layer 13 and differ more after that. At layer 21, pairs on the same side of 80% success are more
alike (0.87 when both are at or above it, 0.85 when both are below) than mixed pairs (0.79). Most models below 80% are early checkpoints, so
this does not separate skill from training time. Download [cka_matrix.html](../results/figures/cka_matrix_7b/cka_matrix.html) and open it in a
browser for a layer slider.

![mean CKA by success group](../results/figures/cka_matrix_7b/groups_thr80.png)
![CKA matrix, layer 21](../results/figures/cka_matrix_7b/cka_matrix_L21.png)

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

Details: [docs/representation_analysis.md](representation_analysis.md) and, for finding R14, [docs/PROJECT_REFERENCE.md](PROJECT_REFERENCE.md) (C15).

**Caveats:**
- One task, one base model, LoRA only, one token position, 5 seeds per condition.
- Finding no reward effect doesn't prove there is none. For success, the 95% intervals rule out differences above about 6 points.
- Findings R8–R10 and R12 are exploratory: chosen after looking at the models. Only finding R12 reports p-values corrected for multiple tests.

**Next steps:**
- rerun the full view with the partial-view settings, so only observability differs;
- confirm the "target in view?" direction on new seeds;
- train with more blocked rooms, and without the hints.

Figures: `python -m analysis.readme_figures` and `python -m analysis.full.paper_figures` (→ `results/figures/`). Experiments: `./run.sh <name>` with `experiments/pickupdist_7b_{grpo,grpo_seeds,grpo_strong,noise_floor,branching_warmup,branching}.json` (training) and `experiments/{probing,probing_v2,probing_fine,representation_controls,probe_geometry_7b,probe_geometry_7b_fine}.json` (analyses).
