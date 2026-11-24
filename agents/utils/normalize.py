from stable_baselines3.common.vec_env import VecNormalize

class SelectiveVecNormalize(VecNormalize):
    def __init__(self, venv, norm_obs=True, norm_reward=True, exclude_indices: list = None, **kwargs):
        super().__init__(venv, norm_obs=norm_obs, norm_reward=norm_reward, **kwargs)
        self.exclude_indices = list(exclude_indices) if exclude_indices else []

    def normalize_obs(self, obs):
        normed = super().normalize_obs(obs)
        normed[..., self.exclude_indices] = obs[..., self.exclude_indices]
        return normed