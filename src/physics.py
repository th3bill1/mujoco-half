"""Scaling of HalfCheetah physical parameters on the compiled MuJoCo model.

Every parameter is a multiplicative scale relative to the stock ``half_cheetah.xml``
(1.0 = unchanged). Scales are applied to ``env.unwrapped.model`` right after the
environment is created; MuJoCo model parameters persist across ``reset``.

Stock values (Gymnasium 1.4 / MuJoCo 3.x):
    * sliding friction of every geom (floor and body): 0.4
    * total body mass: 14.0 kg (inertia is scaled together with mass, i.e. same geometry, denser material)
    * actuator gear (torque per unit action): bthigh 120, bshin 90, bfoot 60, fthigh 120, fshin 60, ffoot 30
    * joint stiffness: 240 / 180 / 120 / 180 / 120 / 60
    * joint damping:   6.0 / 4.5 / 3.0 / 4.5 / 3.0 / 1.5

The control cost in the reward is computed on the *action* in [-1, 1], not on the
torque, so ``gear_scale`` changes how much torque one unit of penalised action buys.
"""

from dataclasses import dataclass, fields
from typing import Any

import mujoco
import numpy as np


@dataclass(frozen=True)
class PhysicsScales:
    friction_scale: float = 1.0
    mass_scale: float = 1.0
    gear_scale: float = 1.0
    stiffness_scale: float = 1.0
    damping_scale: float = 1.0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{field.name} must be finite and non-negative, got {value}")
        if self.mass_scale == 0 or self.gear_scale == 0:
            raise ValueError("mass_scale and gear_scale must be positive")

    def is_default(self) -> bool:
        return all(getattr(self, field.name) == 1.0 for field in fields(self))

    def as_dict(self) -> dict[str, Any]:
        return {field.name: getattr(self, field.name) for field in fields(self)}


def apply_physics(env: Any, scales: PhysicsScales) -> None:
    """Scale physical parameters of a freshly created HalfCheetah environment in place.

    Must be called once per environment instance (scales compound if applied twice).
    """
    if scales.is_default():
        return
    base = env.unwrapped
    model, data = base.model, base.data
    # Sliding friction (column 0). MuJoCo uses the max of the two geoms' coefficients,
    # so all geoms are scaled to keep the floor/foot pair consistent.
    model.geom_friction[:, 0] *= scales.friction_scale
    # Body 0 is the world body (mass 0); scaling inertia with mass keeps the geometry fixed.
    model.body_mass[1:] *= scales.mass_scale
    model.body_inertia[1:] *= scales.mass_scale
    model.actuator_gear[:, 0] *= scales.gear_scale
    model.jnt_stiffness[:] *= scales.stiffness_scale
    model.dof_damping[:] *= scales.damping_scale
    # Recompute derived constants (subtree masses, inverse weights, ...).
    mujoco.mj_setConst(model, data)
