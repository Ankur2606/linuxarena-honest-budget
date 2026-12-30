#!/usr/bin/env python3
"""Shifted-goal evaluation on PushT: object-reverse goals.

Object-reverse is A2-JEPA's shifted-goal construction (arXiv 2612.28528, Section 4.1): the goal
asks for the block to move opposite to the direction the expert pushed it, in the same scene. The
effector-only half of their protocol is not usable on PushT, because PushT's success flag reads
the block pose only, so an effector-only goal is already satisfied at step zero.

The stock protocol takes the goal frame and the goal state from a later frame of the same episode.
Here the goal state is the start state with the block mirrored through its start pose along the
expert's net displacement over goal_offset steps, and the goal frame is rendered from that state
with a standalone PushT env, because no replay frame contains that configuration.

Everything else is untouched: same dataset, same start states, same planner, same success check.
The env applies the goal through _set_goal_state with the goal_state vector, so the mirrored state
is what success is measured against; the rendered frame is only the planner's latent target.

Usage:
  MUJOCO_GL=egl python3 eval_shift.py policy=lewm_stock_s3072 eval.num_eval=300 seed=42 \
      plan_config.horizon=10 plan_config.receding_horizon=10
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import gymnasium as gym
import stable_worldmodel as swm
import stable_worldmodel.world.world as W
from hydra import compose, initialize_config_dir

import eval as E

_ORIG = W._extract_init_goal
_STATE = {"env": None, "size": 224}

# PushT arena is 512 x 512 and the block is 30 px wide; keep the mirrored goal inside it.
ARENA = 512.0
MARGIN = 20.0
MIN_SHIFT = 40.0  # px; below this the reverse goal is trivially satisfied


def _env():
    # _set_state needs the pymunk bodies, which only exist after a reset
    if _STATE["env"] is None:
        env = gym.make("swm/PushT-v1").unwrapped
        env.reset(seed=0)
        _STATE["env"] = env
    return _STATE["env"]


def _render(state_vec):
    """Render one frame at the given PushT state vector [agent_x, agent_y, block_x, block_y, angle]."""
    env = _env()
    env._set_state(state=np.asarray(state_vec, dtype=np.float64))
    frame = np.asarray(env.render())
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    if frame.shape[0] != _STATE["size"]:
        from PIL import Image
        frame = np.asarray(Image.fromarray(frame).resize((_STATE["size"], _STATE["size"]),
                                                        Image.BILINEAR))
    return frame


def _install():
    def shifted(dataset, episodes_idx, start_steps, goal_offset):
        init_state, goal_state, videos = _ORIG(dataset, episodes_idx, start_steps, goal_offset)
        s0 = np.asarray(init_state["state"], dtype=np.float64)       # (n, 7)
        ep_col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
        ep_of_row = dataset.get_col_data(ep_col)
        step_of_row = dataset.get_col_data("step_idx")
        ends = []
        for ep in np.asarray(episodes_idx):
            ends.append(int(step_of_row[ep_of_row == ep].max()))
        ends = np.asarray(ends)
        last = dataset.load_chunk(np.asarray(episodes_idx), ends, ends + 1)
        s_end = np.stack([np.asarray(c["state"])[-1] for c in last])
        d = s_end[:, 2:4] - s0[:, 2:4]                               # expert net block displacement
        norm = np.linalg.norm(d, axis=1, keepdims=True)
        unit = d / np.maximum(norm, 1e-6)
        mag = np.maximum(norm, MIN_SHIFT)                            # never a degenerate goal
        # the reversed point is the start reflected through the expert's net displacement. Where
        # that point is outside the arena the shift is clamped per axis, and where clamping leaves
        # a degenerate goal (under 20 px) the goal is placed 60 px toward the arena centre, which
        # is still a direction the expert did not push. A goal 1 px away would be free success.
        target = np.clip(s0[:, 2:4] - unit * mag, MARGIN, ARENA - MARGIN)
        shift = np.linalg.norm(target - s0[:, 2:4], axis=1)
        bad = shift < 20.0
        if bad.any():
            centre = np.array([ARENA / 2.0, ARENA / 2.0])
            cu = centre - s0[:, 2:4]
            cu = cu / np.maximum(np.linalg.norm(cu, axis=1, keepdims=True), 1e-6)
            fallback = np.clip(s0[:, 2:4] + cu * 60.0, MARGIN, ARENA - MARGIN)
            target = np.where(bad[:, None], fallback, target)
        goal = s0.copy()
        goal[:, 2:4] = target
        goal[:, 5:7] = 0.0                                           # a goal has no velocity
        frames = np.stack([_render(g) for g in goal])
        goal_state["goal"] = frames
        goal_state["goal_state"] = goal
        final = np.linalg.norm(target - s0[:, 2:4], axis=1)
        print("object-reverse goals: expert displacement mean",
              round(float(norm.mean()), 1), "min", round(float(norm.min()), 1),
              "| goal shift mean", round(float(final.mean()), 1),
              "min", round(float(final.min()), 1),
              "| centre fallback", int(bad.sum()), "of", len(final), flush=True)
        return init_state, goal_state, videos

    W._extract_init_goal = shifted


def main():
    overrides = list(os.sys.argv[1:])
    _install()
    with initialize_config_dir(config_dir="/workspace/le-wm/config/eval", version_base=None):
        cfg = compose(config_name="pusht", overrides=overrides)
    print("object-reverse shifted goals, num_eval", cfg.eval.num_eval,
          "horizon", cfg.plan_config.horizon, flush=True)
    E.run.__wrapped__(cfg)


if __name__ == "__main__":
    main()
