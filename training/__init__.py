"""GRPO training on top of the baseline (task "training"; entry point training/__main__.py, see docs/grpo_plan.md).

Data flow of one iteration:

    rollouts.collect        run_group() with K samples per env seed  -> trajectories (episodes.jsonl format)
    advantages.assign       group-relative advantage per trajectory  -> one float per trajectory
    samples.build_samples   one (prompt, completion, advantage) per model call
    learner.Learner.update  clipped GRPO loss on completion tokens only (loss.grpo_loss)
    learner.save_checkpoint LoRA adapter -> loaded into the vLLM rollout engine for the next iteration
"""
