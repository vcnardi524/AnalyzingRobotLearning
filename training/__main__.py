"""Training task: GRPO on top of the baseline (see docs/grpo_plan.md, docs/pickupdist_grpo.md).

Normally run by runner/run.py from a job spec (./run.sh <experiment> with "task": "training"). Every
training run is its own job; run_job trains the spec's single run into its run directory:

    config.json                  resolved settings, versions, git
    metrics.jsonl                one line per iteration (rollout, advantage, update, eval stats)
    rollouts/iter_NNNN.jsonl.gz  training trajectories (episodes.jsonl format + step["info"]); by default
                                 only the newest iteration's file is kept (grpo.save_rollouts)
    eval/iter_0000.jsonl.gz      greedy eval trajectories at every checkpoint iteration
                                 (episode files are slim + gzipped by default: grpo.episode_files; read
                                 them with evaluation.run_episode.load_episodes)
    checkpoints/iter_0000/       untrained adapter = the pretrained model (analysis reference point)
    checkpoints/iter_NNNN/       LoRA adapter after iteration N, at checkpoint_schedule iterations
    checkpoints/latest/          adapter + optimizer state after the last finished iteration (resume)
    DONE                         written when all iterations finished

Curriculum runs (grpo.curriculum, see training/curriculum.py) train on one level per stage, in order.
Their metrics.jsonl records also hold "curriculum" (stage, level, sampled success, pass/stall event),
evals are per level (eval/iter_NNNN_<Level>.jsonl, "eval": {level: metrics}), and checkpoints follow
grpo.stage_checkpoint_schedule within each stage plus every stage's last iteration.

Resume a stopped run by rerunning the same ./run.sh command with --resume; the resolved settings must
match the run's config.json.

Exit codes: 0 finished, 3 stopped early on the time budget (resume with --resume), 4 stopped because
max_no_signal_iterations consecutive iterations had nothing to train on (collapsed policy), 5 a
curriculum stage stalled with on_stage_stall "stop", 1 error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, replace

from environments.observation_encoder import ENCODER_VERSION
from evaluation.metrics import compute_metrics
from evaluation.run_episode import save_episodes
from policy.prompt import PROMPT_VERSION
from runner.config import ConfigError, EnvConfig, ModelConfig, from_dict
from runner.run import git_info, package_versions
from training import config as TC
from training.advantages import assign_advantages, gigpo_advantages
from training.samples import build_samples, cap_samples

EXIT_TIME_BUDGET = 3
EXIT_NO_SIGNAL = 4
EXIT_STALLED = 5
RESUME_HINT = "rerun the same ./run.sh command with --resume"


def _append_jsonl(path: str, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def _read_records(run_dir: str) -> list[dict]:
    path = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_episodes(run_dir: str, sub: str, stem: str, trajs: list[dict], episode_files: str) -> str:
    """<run_dir>/<sub>/<stem>.jsonl, or .jsonl.gz without the stored prompts if episode_files is "slim"."""
    slim = episode_files == "slim"
    path = os.path.join(run_dir, sub, stem + (".jsonl.gz" if slim else ".jsonl"))
    save_episodes(path, trajs, slim=slim)
    return path


def save_rollouts(run_dir: str, it: int, trajs: list[dict], mode: str, episode_files: str = "full") -> None:
    """rollouts/iter_NNNN.jsonl[.gz] per grpo.save_rollouts: all, latest (older iterations' files removed
    once the new one is written) or none."""
    if mode == "none":
        return
    path = write_episodes(run_dir, "rollouts", f"iter_{it:04d}", trajs, episode_files)
    if mode == "latest":
        folder, name = os.path.split(path)
        for f in os.listdir(folder):
            if f.startswith("iter_") and f.endswith((".jsonl", ".jsonl.gz")) and f != name:
                os.remove(os.path.join(folder, f))


def _last_finished_iteration(run_dir: str) -> int:
    return max((r["iteration"] for r in _read_records(run_dir)), default=0)


def advantages_for(trajs, grpo):
    if grpo.advantage_mode == "gigpo":
        return gigpo_advantages(trajs, grpo.step_gamma, grpo.step_weight, grpo.advantage_scale)
    return assign_advantages(trajs, grpo.reward, grpo.advantage_scale)


def learn(learner, trajs: list[dict], grpo, it: int, seed: int, record: dict) -> list:
    """Advantages -> samples (capped at grpo.max_update_samples) -> one update. Fills ``record``;
    returns the samples trained on (empty: nothing had a non-zero advantage, so no update)."""
    advantages, record["advantages"] = advantages_for(trajs, grpo)
    samples = build_samples(trajs, advantages, grpo.invalid_attempts, grpo.drop_zero_advantage,
                            grpo.invalid_penalty)
    samples, cap = cap_samples(samples, grpo.max_update_samples, seed=seed * 1_000_003 + it)
    if cap["capped"]:
        record["cap"] = cap
    record["n_samples"] = len(samples)
    # Update (skipped if no sample has a non-zero advantage: the gradient would be 0).
    t1 = time.perf_counter()
    if samples:
        if grpo.recompute_old_logprobs:
            record["old_logprobs"] = learner.fill_old_logprobs(samples)
        record["update"] = learner.update(samples, it)
    record["update_s"] = time.perf_counter() - t1
    return samples


def settings(entry: dict):
    """The run's resolved sections, rebuilt (and re-validated) from the spec entry."""
    where = f"run {entry['name']}"
    model = from_dict(ModelConfig, entry["model"], f"{where}: model")
    env = from_dict(EnvConfig, entry["env"], f"{where}: env")
    grpo = from_dict(TC.GRPOConfig, entry["grpo"], f"{where}: grpo")
    TC.check_run(model, env, grpo, where)
    return model, env, grpo


def train(entry: dict, resume: bool = False) -> int:
    from training.learner import Learner
    from training.rollouts import LoRAVLLMPolicy, collect, evaluate

    run_dir, seed = entry["run_dir"], entry["seed"]
    model_cfg, env_cfg, grpo = settings(entry)
    budget_h = entry.get("time_budget_h") or grpo.time_budget_h
    budget_s = budget_h * 3600 if budget_h > 0 else None
    t_start = time.perf_counter()
    ckpt = lambda name: os.path.join(run_dir, "checkpoints", name)  # noqa: E731
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    resolved = {"model": asdict(model_cfg), "env": asdict(env_cfg), "grpo": asdict(grpo), "seed": seed}

    if resume:
        if os.path.exists(os.path.join(run_dir, "DONE")):
            print(f"{run_dir} is already finished")
            return 0
        if not os.path.exists(ckpt("latest")):
            raise SystemExit(f"{run_dir} has no checkpoints/latest to resume from; start a new run with --tag")
        stored = json.load(open(os.path.join(run_dir, "config.json")))
        changed = [k for k in resolved if stored.get(k) != resolved[k]]
        if changed:
            raise SystemExit(f"{run_dir}: settings {changed} differ from the run's config.json; refusing to resume "
                             f"a run with different settings (use --tag for a new run)")
        start_it = _last_finished_iteration(run_dir) + 1
        print(f"resuming {run_dir} at iteration {start_it}", flush=True)
    else:
        if os.path.exists(metrics_path):
            raise FileExistsError(f"{run_dir} already has a run; use --resume or a new --tag")
        for sub in ("rollouts", "eval", "checkpoints"):
            os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump({"name": entry["name"], **resolved, "prompt_version": PROMPT_VERSION,
                       "encoder_version": ENCODER_VERSION, "versions": package_versions(), "git": git_info()},
                      f, indent=2)
        start_it = grpo.init_iteration + 1

    # 1. vLLM FIRST: it sizes its memory pool from what is free when it starts.
    policy = LoRAVLLMPolicy(model_cfg, grpo, seed=seed)
    learner = Learner(model_cfg, grpo, seed=seed)
    if resume:
        learner.load_checkpoint(ckpt("latest"))
        policy.load_adapter(ckpt("latest"), iteration=start_it - 1)
    elif grpo.init_from:
        # branching design: continue from a shared warm-up checkpoint (weights + optimizer state)
        if not os.path.exists(os.path.join(grpo.init_from, "adapter_model.safetensors")):
            raise FileNotFoundError(f"init_from {grpo.init_from} has no adapter (did the warm-up run finish?)")
        learner.load_checkpoint(grpo.init_from)
        start = learner.save_checkpoint(ckpt(f"iter_{grpo.init_iteration:04d}"))
        policy.load_adapter(start, iteration=grpo.init_iteration)
        trajs, m = evaluate(policy, env_cfg, grpo, grpo.init_iteration)
        save_episodes(os.path.join(run_dir, "eval", f"iter_{grpo.init_iteration:04d}.jsonl"), trajs)
        _append_jsonl(metrics_path, {"iteration": grpo.init_iteration, "eval": m, "branched_from": grpo.init_from})
        print(f"branched from {grpo.init_from} at iteration {grpo.init_iteration}: eval {m['success_rate']:.3f}", flush=True)
    else:
        policy.load_adapter(learner.save_checkpoint(ckpt("iter_0000")), iteration=0)
    if grpo.curriculum:
        return train_curriculum(run_dir, seed, env_cfg, grpo, policy, learner, start_it, resume,
                                budget_s, t_start)
    if not resume:
        # 2. Iteration-0 eval = the pretrained model under exactly the eval protocol.
        trajs, m = evaluate(policy, env_cfg, grpo, 0)
        write_episodes(run_dir, "eval", "iter_0000", trajs, grpo.episode_files)
        _append_jsonl(metrics_path, {"iteration": 0, "eval": m})
        print(f"iter 0 eval: success {m['success_rate']:.3f}", flush=True)

    checkpoints = grpo.checkpoints()
    last_iter_s = None
    no_signal_streak = 0
    for it in range(start_it, grpo.iterations + 1):
        if budget_s and last_iter_s and time.perf_counter() - t_start + 1.3 * last_iter_s > budget_s:
            print(f"time budget: stopping before iteration {it}; {RESUME_HINT}", flush=True)
            return EXIT_TIME_BUDGET
        t0 = time.perf_counter()
        record: dict = {"iteration": it}

        # 3. Collect K rollouts per seed with the current policy.
        trajs = collect(policy, env_cfg, grpo, it, seed)
        save_rollouts(run_dir, it, trajs, grpo.save_rollouts, grpo.episode_files)
        record["rollouts"] = compute_metrics(trajs)
        record["collect_s"] = time.perf_counter() - t0

        # 4-5. Advantages -> one sample per model call -> update.
        samples = learn(learner, trajs, grpo, it, seed, record)

        # 6. Sync the rollout engine (every iteration: GRPO is on-policy) + resumable state.
        policy.load_adapter(learner.save_checkpoint(ckpt("latest"), with_state=True), iteration=it)
        if it in checkpoints:
            learner.save_checkpoint(ckpt(f"iter_{it:04d}"))
            eval_trajs, record["eval"] = evaluate(policy, env_cfg, grpo, it)
            write_episodes(run_dir, "eval", f"iter_{it:04d}", eval_trajs, grpo.episode_files)

        no_signal_streak = 0 if samples else no_signal_streak + 1
        record["no_signal_streak"] = no_signal_streak
        last_iter_s = record["wall_time_s"] = time.perf_counter() - t0
        _append_jsonl(metrics_path, record)  # written last: marks the iteration as finished
        a, u = record["advantages"], record.get("update", {})
        print(f"iter {it}: success {a['success_rate']:.3f}  return {a['reward_mean']:.3f}  "
              f"zero-signal groups {a['n_zero_signal_groups']}/{a['n_groups']}  samples {len(samples)}  "
              f"loss {u.get('loss', float('nan')):.4f}  clip {u.get('clip_frac', float('nan')):.3f}  "
              f"collect {record['collect_s']:.0f}s update {record['update_s']:.0f}s"
              + (f"  EVAL {record['eval']['success_rate']:.3f}" if "eval" in record else ""), flush=True)
        if grpo.max_no_signal_iterations and no_signal_streak >= grpo.max_no_signal_iterations:
            if it not in checkpoints:  # keep the final state like a scheduled checkpoint (for probing)
                learner.save_checkpoint(ckpt(f"iter_{it:04d}"))
                eval_trajs, m = evaluate(policy, env_cfg, grpo, it)
                save_episodes(os.path.join(run_dir, "eval", f"iter_{it:04d}.jsonl"), eval_trajs)
                _append_jsonl(metrics_path, {"iteration": it, "eval": m, "final_after_early_stop": True})
                print(f"final checkpoint iter_{it:04d}: EVAL {m['success_rate']:.3f}", flush=True)
            sr = record["advantages"]["success_rate"]
            why = "the task is saturated (every group got identical returns)" if sr >= 0.5 else "the policy collapsed"
            print(f"no trainable samples for {no_signal_streak} iterations in a row; likely {why} "
                  f"(training success {sr:.2f}). Stopping instead of using the GPU for nothing. "
                  f"State is in {ckpt('latest')}; kept checkpoints are in {os.path.dirname(ckpt('latest'))}.", flush=True)
            return EXIT_NO_SIGNAL

    open(os.path.join(run_dir, "DONE"), "w").close()
    return 0


def _eval_levels(policy, env_cfg, grpo, it: int, levels: list, run_dir: str) -> dict:
    """Greedy eval of each level (Stage or EvalEnv, deduplicated by name) -> {level name: metrics}."""
    from training.rollouts import evaluate, level_env

    out = {}
    for lv in levels:
        if lv.name in out:
            continue
        trajs, m = evaluate(policy, level_env(env_cfg, lv.id, lv.max_steps), grpo, it, tag=lv.name)
        write_episodes(run_dir, "eval", f"iter_{it:04d}_{lv.name}", trajs, grpo.episode_files)
        out[lv.name] = m
    return out


def _eval_str(ev: dict) -> str:
    return "  EVAL " + " ".join(f"{k} {m['success_rate']:.2f}" for k, m in ev.items())


def train_curriculum(run_dir: str, seed: int, env_cfg: EnvConfig, grpo, policy, learner, start_it: int,
                     resume: bool, budget_s: float | None, t_start: float) -> int:
    """The iteration loop of a curriculum run (training/curriculum.py has the rules)."""
    from training import curriculum as CU
    from training.rollouts import collect, level_env

    stages, eval_envs = grpo.stages(), grpo.eval_env_list()
    stage_ckpts = grpo.stage_checkpoints()
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    ckpt = lambda name: os.path.join(run_dir, "checkpoints", name)  # noqa: E731
    done = lambda: open(os.path.join(run_dir, "DONE"), "w").close()  # noqa: E731

    if resume:
        state = CU.resume_state(_read_records(run_dir), len(stages), grpo.on_stage_stall)
        if state.finished:  # the last record ended the curriculum; the job stopped before writing DONE
            done()
            return 0
        print(f"curriculum: resuming stage {state.stage} ({stages[state.stage].name}), "
              f"its iteration {CU.stage_iteration(state, start_it)}", flush=True)
    else:
        state = CU.initial_state()
        # Iteration 0 = the pretrained model, on the first two stages' levels and eval_envs.
        ev = _eval_levels(policy, env_cfg, grpo, 0, stages[:2] + eval_envs, run_dir)
        _append_jsonl(metrics_path, {"iteration": 0, "eval": ev})
        print("iter 0" + _eval_str(ev), flush=True)

    last_iter_s = None
    for it in range(start_it, grpo.iterations + 1):
        if budget_s and last_iter_s and time.perf_counter() - t_start + 1.3 * last_iter_s > budget_s:
            print(f"time budget: stopping before iteration {it}; {RESUME_HINT}", flush=True)
            return EXIT_TIME_BUDGET
        t0 = time.perf_counter()
        stage = stages[state.stage]
        j = CU.stage_iteration(state, it)
        record: dict = {"iteration": it}

        # Collect on this stage's level (its own step cap and rooms per iteration).
        env_s = level_env(env_cfg, stage.id, stage.max_steps)
        grpo_s = replace(grpo, seeds_per_iteration=stage.seeds_per_iteration or grpo.seeds_per_iteration)
        trajs = collect(policy, env_s, grpo_s, it, seed)
        save_rollouts(run_dir, it, trajs, grpo.save_rollouts, grpo.episode_files)
        record["rollouts"] = compute_metrics(trajs)
        record["collect_s"] = time.perf_counter() - t0

        samples = learn(learner, trajs, grpo, it, seed, record)

        # Pass / stall, from this stage's iterations only.
        streak = 0 if samples else state.no_signal_streak + 1
        success = record["advantages"]["success_rate"]
        successes = state.successes + [success]
        event = CU.stage_event(stage, successes, streak, grpo.stage_window, grpo.max_no_signal_iterations)
        record["curriculum"] = {"stage": stage.index, "level": stage.name, "stage_iteration": j,
                                "success": success, "window_success": CU.window_success(successes, grpo.stage_window),
                                "threshold": stage.threshold, "no_signal_streak": streak, "event": event}
        record["no_signal_streak"] = streak
        new_state = CU.advance(state, record, len(stages), grpo.on_stage_stall)
        run_over = new_state.finished or it == grpo.iterations

        # Sync the rollout engine + resumable state; keep scheduled / stage-end adapters; evals.
        policy.load_adapter(learner.save_checkpoint(ckpt("latest"), with_state=True), iteration=it)
        light_eval = bool(grpo.stage_eval_every) and j % grpo.stage_eval_every == 0
        if event or run_over or j in stage_ckpts or light_eval:
            learner.save_checkpoint(ckpt(f"iter_{it:04d}"))
            record["checkpoint"] = True
        if event or run_over:
            # every stage up to the one that comes next (all of them once the run is over) + eval_envs
            upto = len(stages) if run_over else new_state.stage + 1
            record["eval"] = _eval_levels(policy, env_cfg, grpo, it, stages[:upto] + eval_envs, run_dir)
        elif light_eval:
            record["eval"] = _eval_levels(policy, env_cfg, grpo, it, [stage] + eval_envs, run_dir)

        last_iter_s = record["wall_time_s"] = time.perf_counter() - t0
        _append_jsonl(metrics_path, record)  # written last: marks the iteration as finished
        a, u, c = record["advantages"], record.get("update", {}), record["curriculum"]
        print(f"iter {it} [stage {stage.index} {stage.name} #{j}]: success {a['success_rate']:.3f} "
              f"(last {grpo.stage_window}: {c['window_success']:.3f} / {stage.threshold})  "
              f"zero-signal groups {a['n_zero_signal_groups']}/{a['n_groups']}  samples {len(samples)}"
              + (f"/{record['cap']['n_available']}" if "cap" in record else "")
              + f"  loss {u.get('loss', float('nan')):.4f}  clip {u.get('clip_frac', float('nan')):.3f}  "
              f"collect {record['collect_s']:.0f}s update {record['update_s']:.0f}s"
              + (f"  STAGE {event.upper()}" if event else "")
              + (_eval_str(record["eval"]) if "eval" in record else ""), flush=True)

        state = new_state
        if state.finished:
            if event == "stall" and grpo.on_stage_stall == "stop":
                print(f"stage {stage.index} ({stage.name}) stalled and on_stage_stall is 'stop': ending the run",
                      flush=True)
                return EXIT_STALLED
            print(f"curriculum finished: the last stage {event}ed at iteration {it}", flush=True)
            break
        if event:
            print(f"curriculum: stage {stage.index} ({stage.name}) {event}ed after {j} iterations; "
                  f"next: stage {state.stage} ({stages[state.stage].name})", flush=True)
    else:
        print(f"iteration budget ({grpo.iterations}) used up in stage {state.stage} "
              f"({stages[state.stage].name}); the curriculum did not finish", flush=True)

    done()
    return 0


def run_job(spec: dict) -> int:
    """Train the spec's single run (training jobs hold one run each)."""
    if len(spec["runs"]) != 1:
        raise SystemExit(f"a training job holds exactly one run, got {len(spec['runs'])}")
    try:
        return train(spec["runs"][0], resume=bool(spec.get("resume")))
    except (ConfigError, FileExistsError) as e:
        raise SystemExit(str(e)) from None


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m training", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", required=True, help="job spec written by run.sh (normally run via runner/run.py)")
    args = p.parse_args(argv)
    sys.exit(run_job(json.load(open(args.spec))))


if __name__ == "__main__":
    main()
