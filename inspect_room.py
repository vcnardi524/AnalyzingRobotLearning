"""Record the seed-0 BabyAI room using the installed environment."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import gymnasium as gym
import minigrid
from minigrid.envs.babyai.core import verifier
from minigrid.wrappers import FullyObsWrapper

ENV_ID = "BabyAI-PickupDist-v0"
SEED = 0
EXTERNAL_CAP = 49


def inspect_room(output):
    if verifier.use_done_actions:
        raise RuntimeError("Unset BABYAI_DONE_ACTIONS for the five-action experiment.")
    env = FullyObsWrapper(gym.make(
        ENV_ID, render_mode="rgb_array", max_episode_steps=EXTERNAL_CAP
    ))
    try:
        observation, _ = env.reset(seed=SEED)
        room = env.unwrapped
        assert (room.width, room.height) == (7, 7)
        assert observation["image"].shape == (7, 7, 3)
        for x in range(room.width):
            for y in range(room.height):
                if x in (0, room.width - 1) or y in (0, room.height - 1):
                    assert room.grid.get(x, y).type == "wall"

        matching = room.instrs.desc.obj_set
        objects = []
        for y in range(1, room.height - 1):
            for x in range(1, room.width - 1):
                obj = room.grid.get(x, y)
                if obj is not None:
                    assert obj.can_pickup()
                    objects.append({
                        "id": len(objects),
                        "type": obj.type,
                        "color": obj.color,
                        "position": [x, y],
                        "mission_match": any(obj is target for target in matching),
                    })
        assert len(objects) == 5
        report = {
            "versions": {name: version(name) for name in ("minigrid", "gymnasium", "numpy")},
            "environment": ENV_ID,
            "seed": SEED,
            "grid": [room.width, room.height],
            "interior": [room.width - 2, room.height - 2],
            "observation_shape": list(observation["image"].shape),
            "mission": observation["mission"],
            "mission_descriptor": {
                attr: getattr(room.instrs.desc, attr) for attr in ("type", "color", "loc")
            },
            "agent_position": [int(value) for value in room.agent_pos],
            "agent_direction": int(room.agent_dir),
            "agent_facing": ("east", "south", "west", "north")[room.agent_dir],
            "front_position": [int(value) for value in room.front_pos],
            "objects": objects,
            "verifier": type(room.instrs).__name__,
            "verifier_strict": room.instrs.strict,
            "verifier_requires_done": bool(verifier.use_done_actions),
            "all_actions": {action.name: int(action) for action in room.actions},
            "experiment_actions": {
                name: int(getattr(room.actions, action))
                for name, action in (
                    ("TURN_LEFT", "left"), ("TURN_RIGHT", "right"),
                    ("MOVE_FORWARD", "forward"), ("PICKUP", "pickup"), ("DROP", "drop"),
                )
            },
            "internal_max_steps": int(room.max_steps),
            "external_max_steps": EXTERNAL_CAP,
            "effective_horizon": min(int(room.max_steps), EXTERNAL_CAP),
        }
        output.mkdir(parents=True, exist_ok=True)
        (output / "seed_0.json").write_text(json.dumps(report, indent=2) + "\n")

        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 5.4), layout="constrained")
        ax.imshow(env.render(), extent=(-0.5, 6.5, 6.5, -0.5), interpolation="nearest")
        ax.set(xticks=range(7), yticks=range(7), xlabel="x", ylabel="y")
        ax.set_title(f"Seed {SEED} · {observation['mission']}")
        fig.savefig(output / "seed_0.png", dpi=160)
        plt.close(fig)
    finally:
        env.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduction/room_preview"))
    print(json.dumps(inspect_room(parser.parse_args().output), indent=2))
