import numpy as np
import pytest

from src.envs import EnvironmentConfig, make_env
from src.gait import dominant_frequency, gait_features, rollout, wrap_angle
from src.physics import PhysicsScales


def _model(config):
    env = make_env(config, seed=0)
    return env, env.unwrapped.model


def test_default_scales_leave_stock_model_unchanged():
    env_a, stock = _model(EnvironmentConfig())
    env_b, scaled = _model(EnvironmentConfig(friction_scale=1.0, mass_scale=1.0))
    try:
        for name in ("geom_friction", "body_mass", "body_inertia", "actuator_gear", "jnt_stiffness", "dof_damping"):
            assert np.array_equal(getattr(stock, name), getattr(scaled, name)), name
    finally:
        env_a.close(); env_b.close()


@pytest.mark.parametrize("field,attr,index", [
    ("friction_scale", "geom_friction", (slice(None), 0)),
    ("mass_scale", "body_mass", slice(1, None)),
    ("gear_scale", "actuator_gear", (slice(None), 0)),
    ("stiffness_scale", "jnt_stiffness", slice(None)),
    ("damping_scale", "dof_damping", slice(None)),
])
def test_scales_are_applied_and_survive_reset(field, attr, index):
    env_a, stock = _model(EnvironmentConfig())
    env_b, scaled = _model(EnvironmentConfig(**{field: 2.0}))
    try:
        env_b.reset(seed=3)
        assert np.allclose(getattr(scaled, attr)[index], 2.0 * getattr(stock, attr)[index])
    finally:
        env_a.close(); env_b.close()


def test_invalid_scales_rejected():
    with pytest.raises(ValueError):
        PhysicsScales(mass_scale=0.0)
    with pytest.raises(ValueError):
        EnvironmentConfig(friction_scale=-1.0)


def test_dominant_frequency_and_wrap():
    dt = 0.05
    t = np.arange(800) * dt
    assert dominant_frequency(np.sin(2 * np.pi * 2.0 * t), dt) == pytest.approx(2.0, abs=0.05)
    assert np.isnan(dominant_frequency(np.zeros(100), dt))
    assert wrap_angle(np.array([2 * np.pi + 0.1]))[0] == pytest.approx(0.1)


def test_rollout_features_are_finite_for_short_episode():
    env = make_env(EnvironmentConfig(episode_horizon=50), seed=1)
    try:
        trace = rollout(env, lambda obs: np.zeros(6), seed=1)
        features = gait_features(trace)
        assert features["episode_length"] == 50
        assert features["mean_squared_action"] == 0.0
        assert 0.0 <= features["back_duty"] <= 1.0
        assert features["flip_fraction"] == 0.0
    finally:
        env.close()
