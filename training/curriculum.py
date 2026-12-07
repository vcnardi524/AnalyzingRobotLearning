"""Curriculum training: one BabyAI level per stage, in order. Standard library only.

A training run with a non-empty ``grpo.curriculum`` trains on its stages one after another instead of
on ``env.id``:

    "grpo": {"curriculum": [
        {"id": "BabyAI-GoToLocal-v0", "max_steps": 64},
        {"id": "BabyAI-PickupLoc-v0", "max_steps": 64, "max_iterations": 50},
        {"id": "BabyAI-UnlockLocal-v0", "max_steps": 576, "seeds_per_iteration": 4}],
     "eval_envs": [{"id": "BabyAI-Unlock-v0", "max_steps": 576}]}

Each stage is a level plus, optionally, its own step cap, threshold, iteration limits and rooms per
iteration; anything it leaves out comes from the grpo.stage_* defaults (max_steps from env.max_steps).
Everything else about the environment (observation format, history, actions) comes from "env" and is
the same in every stage.

Moving on (decided after every iteration, from that stage's iterations only):
  pass   the mean SAMPLED success (the training episodes, so it costs nothing) over the last
         stage_window iterations is >= the threshold, after at least min_iterations iterations
  stall  max_iterations iterations without passing, or max_no_signal_iterations iterations in a row with
         nothing to train on (every group got identical returns, e.g. all failed)
After a pass the run moves to the next stage. After a stall it stops (on_stage_stall "stop", the
default, exit code 5) or moves on anyway (on_stage_stall "advance"). The run is finished when the last stage passes or stalls,
or when grpo.iterations iterations (the whole run's budget) are used up.

The stage of every iteration is written to metrics.jsonl, so a resumed run continues in the right stage
with the right history (resume_state).
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

STAGE_KEYS = {"id": str, "max_steps": int, "threshold": float, "min_iterations": int, "max_iterations": int,
              "seeds_per_iteration": int}
EVAL_ENV_KEYS = {"id": str, "max_steps": int}
STALL_POLICIES = ("advance", "stop")


@dataclass(frozen=True)
class Stage:
    index: int
    id: str
    max_steps: int | None       # None: env.max_steps
    threshold: float
    min_iterations: int
    max_iterations: int
    seeds_per_iteration: int | None  # None: grpo.seeds_per_iteration

    @property
    def name(self) -> str:
        return level_name(self.id)


@dataclass(frozen=True)
class EvalEnv:
    id: str
    max_steps: int | None

    @property
    def name(self) -> str:
        return level_name(self.id)


def level_name(env_id: str) -> str:
    """BabyAI-GoToLocal-v0 -> GoToLocal (used in file names and metrics keys)."""
    name = env_id.split("/")[-1]
    for prefix in ("BabyAI-", "MiniGrid-"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    if len(name) > 3 and name[-3:-1] == "-v" and name[-1].isdigit():
        name = name[:-3]
    return name


def _typed(key: str, value, kind, where: str):
    ok = (isinstance(value, str) if kind is str else
          isinstance(value, int) and not isinstance(value, bool) if kind is int else
          isinstance(value, (int, float)) and not isinstance(value, bool))
    if not ok:
        raise ValueError(f"{where}: {key} has the wrong type: {value!r}")
    return float(value) if kind is float else value


def parse_stages(raw: list[dict], threshold: float, min_iterations: int, max_iterations: int,
                 where: str = "curriculum") -> list[Stage]:
    """Stage dicts from the config -> Stages with the defaults filled in. Raises ValueError."""
    stages = []
    for i, d in enumerate(raw):
        w = f"{where}[{i}]"
        unknown = set(d) - set(STAGE_KEYS)
        if unknown:
            raise ValueError(f"{w}: unknown key(s) {sorted(unknown)} (allowed: {sorted(STAGE_KEYS)})")
        if "id" not in d:
            raise ValueError(f'{w}: "id" (the env id of the stage\'s level) is required')
        v = {k: _typed(k, d[k], kind, w) for k, kind in STAGE_KEYS.items() if k in d}
        s = Stage(index=i, id=v["id"], max_steps=v.get("max_steps"), threshold=v.get("threshold", threshold),
                  min_iterations=v.get("min_iterations", min_iterations),
                  max_iterations=v.get("max_iterations", max_iterations),
                  seeds_per_iteration=v.get("seeds_per_iteration"))
        check_stage(s, w)
        stages.append(s)
    names = [s.name for s in stages]
    if len(set(names)) != len(names):
        raise ValueError(f"{where}: a level appears twice ({names}); stages are identified by level")
    return stages


def check_stage(s: Stage, where: str) -> None:
    if not s.id:
        raise ValueError(f"{where}: id must not be empty")
    if s.max_steps is not None and s.max_steps < 1:
        raise ValueError(f"{where}: max_steps must be >= 1")
    if not 0 < s.threshold <= 1:
        raise ValueError(f"{where}: threshold must be in (0, 1] (a sampled success rate)")
    if s.min_iterations < 1 or s.max_iterations < s.min_iterations:
        raise ValueError(f"{where}: need 1 <= min_iterations <= max_iterations")
    if s.seeds_per_iteration is not None and s.seeds_per_iteration < 1:
        raise ValueError(f"{where}: seeds_per_iteration must be >= 1")


def parse_eval_envs(raw: list[dict], where: str = "eval_envs") -> list[EvalEnv]:
    out = []
    for i, d in enumerate(raw):
        w = f"{where}[{i}]"
        unknown = set(d) - set(EVAL_ENV_KEYS)
        if unknown:
            raise ValueError(f"{w}: unknown key(s) {sorted(unknown)} (allowed: {sorted(EVAL_ENV_KEYS)})")
        if "id" not in d:
            raise ValueError(f'{w}: "id" is required')
        v = {k: _typed(k, d[k], kind, w) for k, kind in EVAL_ENV_KEYS.items() if k in d}
        e = EvalEnv(id=v["id"], max_steps=v.get("max_steps"))
        if e.max_steps is not None and e.max_steps < 1:
            raise ValueError(f"{w}: max_steps must be >= 1")
        out.append(e)
    return out


# ---------------------------------------------------------------- the moving-on rule
def stage_event(stage: Stage, successes: list[float], no_signal_streak: int, window: int,
                max_no_signal_iterations: int) -> str | None:
    """'pass', 'stall' or None, after the latest of the stage's iterations.

    successes: sampled success rate of each iteration of this stage so far, oldest first.
    """
    n = len(successes)
    if n >= max(stage.min_iterations, window) and mean(successes[-window:]) >= stage.threshold:
        return "pass"
    if n >= stage.max_iterations:
        return "stall"
    if max_no_signal_iterations and no_signal_streak >= max_no_signal_iterations:
        return "stall"
    return None


def window_success(successes: list[float], window: int) -> float | None:
    return mean(successes[-window:]) if successes else None


# ---------------------------------------------------------------- resume
@dataclass
class StageState:
    stage: int                    # index of the stage the NEXT iteration trains on
    start_iteration: int          # first iteration of that stage
    successes: list[float]        # sampled success of each of its iterations so far
    no_signal_streak: int
    finished: bool                # the curriculum is over (last stage passed/stalled, or a stall stopped it)


def initial_state() -> StageState:
    return StageState(stage=0, start_iteration=1, successes=[], no_signal_streak=0, finished=False)


def advance(state: StageState, record: dict, n_stages: int, on_stall: str) -> StageState:
    """The state after one finished iteration whose metrics record has "curriculum": {...}.

    Pure function of the records, so resume_state can replay metrics.jsonl and get the same answer.
    """
    c = record["curriculum"]
    it = record["iteration"]
    successes = state.successes + [c["success"]]
    streak = c["no_signal_streak"]
    event = c.get("event")
    if event is None:
        return StageState(state.stage, state.start_iteration, successes, streak, False)
    last = state.stage + 1 >= n_stages
    if (event == "stall" and on_stall == "stop") or last:
        return StageState(state.stage, state.start_iteration, successes, streak, True)
    return StageState(state.stage + 1, it + 1, [], 0, False)


def resume_state(records: list[dict], n_stages: int, on_stall: str) -> StageState:
    """Replay the iteration records of metrics.jsonl (iteration >= 1, in order)."""
    state = initial_state()
    for r in records:
        if r.get("iteration", 0) < 1 or "curriculum" not in r:
            continue
        if r["curriculum"]["stage"] != state.stage:
            raise ValueError(f"metrics.jsonl: iteration {r['iteration']} trained stage "
                             f"{r['curriculum']['stage']}, expected {state.stage}; was the curriculum changed?")
        state = advance(state, r, n_stages, on_stall)
    return state


def stage_iteration(state: StageState, iteration: int) -> int:
    """1-based position of ``iteration`` within its stage (1 = the stage's first iteration)."""
    return iteration - state.start_iteration + 1
