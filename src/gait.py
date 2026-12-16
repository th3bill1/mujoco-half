"""Step-level rollouts and locomotion (gait) features for HalfCheetah.

The features describe *how* the cheetah moves, independently of the reward weights:

* ``mean_speed`` / ``speed_cv``  - mean forward velocity and its within-episode coefficient of variation
* ``effort_per_metre``           - sum of squared actions over the episode divided by distance travelled
                                   (a cost-of-transport proxy; comparable across reward weights)
* ``stride_hz``                  - dominant frequency of the back-thigh angle (FFT), i.e. strides per second
* ``stride_length``              - metres travelled per stride (mean_speed / stride_hz)
* ``back_duty`` / ``front_duty`` - fraction of steps in which the back / front leg touches the floor
* ``torso_contact``              - fraction of steps in which torso or head touches the floor
* ``pitch_mean`` / ``pitch_std`` - torso pitch angle (rad, wrapped to [-pi, pi]) mean and std
* ``flip_fraction``              - fraction of steps with |pitch| > pi/2 (running upside down)
* ``joint_amplitude``            - mean std of the six joint angles (how large the leg swings are)
"""

from dataclasses import dataclass
from typing import Any, Callable

import mujoco
import numpy as np

from src.metrics import reward_components

WARMUP_STEPS = 100  # ignore the acceleration phase for periodic features
BACK_LEG = ("bthigh", "bshin", "bfoot")
FRONT_LEG = ("fthigh", "fshin", "ffoot")
TORSO = ("torso", "head")


@dataclass
class EpisodeTrace:
    rewards: np.ndarray
    forward_rewards: np.ndarray
    control_costs: np.ndarray
    velocities: np.ndarray
    actions: np.ndarray  # (T, 6)
    qpos: np.ndarray  # (T, 9) incl. rootx, rootz, rooty
    back_contact: np.ndarray  # (T,) bool
    front_contact: np.ndarray
    torso_contact: np.ndarray
    initial_x: float
    final_x: float
    dt: float


def _geom_ids(model: Any, names: tuple[str, ...]) -> set[int]:
    return {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in names}


def _contacts(data: Any, floor: int, groups: list[set[int]]) -> list[bool]:
    touching = [False] * len(groups)
    for contact in data.contact[: data.ncon]:
        pair = {int(contact.geom1), int(contact.geom2)}
        if floor not in pair:
            continue
        other = (pair - {floor}).pop() if len(pair) == 2 else floor
        for index, group in enumerate(groups):
            if other in group:
                touching[index] = True
    return touching


def rollout(env: Any, policy: Callable[[np.ndarray], np.ndarray], seed: int) -> EpisodeTrace:
    """Run one full episode and record step-level data needed for gait features."""
    observation, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    base = env.unwrapped
    model, data = base.model, base.data
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    groups = [_geom_ids(model, BACK_LEG), _geom_ids(model, FRONT_LEG), _geom_ids(model, TORSO)]
    initial_x = float(data.qpos[0])
    rows: dict[str, list[Any]] = {key: [] for key in (
        "rewards", "forward", "cost", "velocity", "action", "qpos", "back", "front", "torso")}
    terminated = truncated = False
    info: dict[str, Any] = {}
    while not (terminated or truncated):
        action = np.asarray(policy(observation), dtype=np.float32)
        observation, reward, terminated, truncated, info = env.step(action)
        forward, cost = reward_components(info, reward)
        back, front, torso = _contacts(data, floor, groups)
        rows["rewards"].append(float(reward))
        rows["forward"].append(forward)
        rows["cost"].append(cost)
        rows["velocity"].append(float(info["x_velocity"]))
        rows["action"].append(action)
        rows["qpos"].append(np.array(data.qpos, copy=True))
        rows["back"].append(back)
        rows["front"].append(front)
        rows["torso"].append(torso)
    return EpisodeTrace(
        rewards=np.array(rows["rewards"]),
        forward_rewards=np.array(rows["forward"]),
        control_costs=np.array(rows["cost"]),
        velocities=np.array(rows["velocity"]),
        actions=np.array(rows["action"]),
        qpos=np.array(rows["qpos"]),
        back_contact=np.array(rows["back"], dtype=bool),
        front_contact=np.array(rows["front"], dtype=bool),
        torso_contact=np.array(rows["torso"], dtype=bool),
        initial_x=initial_x,
        final_x=float(info.get("x_position", data.qpos[0])),
        dt=float(base.dt),
    )


def dominant_frequency(signal: np.ndarray, dt: float) -> float:
    """Dominant non-zero frequency (Hz) of a signal via the real FFT; NaN if flat."""
    centred = np.asarray(signal, dtype=float) - np.mean(signal)
    if len(centred) < 8 or np.allclose(centred, 0):
        return float("nan")
    spectrum = np.abs(np.fft.rfft(centred * np.hanning(len(centred))))
    freqs = np.fft.rfftfreq(len(centred), d=dt)
    spectrum[0] = 0.0
    return float(freqs[int(np.argmax(spectrum))])


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def gait_features(trace: EpisodeTrace) -> dict[str, float]:
    steady = slice(WARMUP_STEPS, None) if len(trace.velocities) > 2 * WARMUP_STEPS else slice(None)
    velocity = trace.velocities[steady]
    pitch = wrap_angle(trace.qpos[:, 2])
    joints = trace.qpos[steady, 3:9]
    displacement = trace.final_x - trace.initial_x
    squared_sum = float(np.sum(trace.actions ** 2))
    mean_speed = float(np.mean(trace.velocities))
    stride_hz = dominant_frequency(trace.qpos[steady, 3], trace.dt)
    steady_speed = float(np.mean(velocity))
    return {
        "return": float(np.sum(trace.rewards)),
        "total_forward_reward": float(np.sum(trace.forward_rewards)),
        "total_control_cost": float(np.sum(trace.control_costs)),
        "displacement": displacement,
        "mean_speed": mean_speed,
        "speed_cv": float(np.std(velocity) / abs(steady_speed)) if abs(steady_speed) > 1e-6 else float("nan"),
        "mean_squared_action": float(np.mean(trace.actions ** 2)),
        "effort_per_metre": squared_sum / displacement if displacement > 1.0 else float("nan"),
        "stride_hz": stride_hz,
        "stride_length": steady_speed / stride_hz if stride_hz and np.isfinite(stride_hz) else float("nan"),
        "back_duty": float(np.mean(trace.back_contact[steady])),
        "front_duty": float(np.mean(trace.front_contact[steady])),
        "torso_contact": float(np.mean(trace.torso_contact)),
        "pitch_mean": float(np.mean(pitch[steady])),
        "pitch_std": float(np.std(pitch[steady])),
        "flip_fraction": float(np.mean(np.abs(pitch) > np.pi / 2)),
        "joint_amplitude": float(np.mean(np.std(joints, axis=0))),
        "episode_length": int(len(trace.rewards)),
    }
