import gymnasium as gym
import random

class SeedRestrictorWrapper(gym.Wrapper):
    """
    A wrapper that forces the environment to only reset using a predefined list of seeds.
    This guarantees strict separation between Train and Test environments.
    """
    def __init__(self, env, allowed_seeds):
        super().__init__(env)
        self.allowed_seeds = allowed_seeds
        self.current_seed_index = 0

    def reset(self, *, seed=None, options=None):
        #Best for training
        chosen_seed = random.choice(self.allowed_seeds)
        
        # Best for testing/evaluation
        # chosen_seed = self.allowed_seeds[self.current_seed_index]
        # self.current_seed_index = (self.current_seed_index + 1) % len(self.allowed_seeds)

        return self.env.reset(seed=chosen_seed, options=options)