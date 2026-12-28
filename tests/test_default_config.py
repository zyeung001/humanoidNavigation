"""The default training config builds and steps on a clean checkout (standard Humanoid-v5)."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.environments.standing_curriculum import StandingCurriculumEnv
from src.environments.walking_curriculum import WalkingCurriculumEnv

CONFIG = Path(__file__).resolve().parents[1] / "config" / "training_config.yaml"


@pytest.mark.parametrize("section, env_cls, obs_dim", [
    ("standing", StandingCurriculumEnv, 1484),
    ("walking", WalkingCurriculumEnv, 1495),
])
def test_default_config_steps(section, env_cls, obs_dim):
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))[section]
    env = env_cls(render_mode=None, config=cfg)
    try:
        obs, _ = env.reset(seed=0)
        assert obs.shape == (obs_dim,)
        for _ in range(5):
            obs, reward, *_ = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
            assert np.isfinite(obs).all() and np.isfinite(reward)
    finally:
        env.close()
