import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

if parent_dir not in sys.path:
    sys.path.append(parent_dir)

import gymnasium as gym
import minigrid
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
import torch

from envs.seed_wrapper import SeedRestrictorWrapper
from envs.waypoint_wrapper import DynamicWaypointWrapper

seed = 8
torch.manual_seed(seed)

from config import ENV_NAME, TRAIN_SEEDS, NUM_ENVS, K_DENSITY, TENSORBOARD_LOG, MODEL_PATH

def make_env():
    def _init():
        env = gym.make(ENV_NAME, max_episode_steps=500)
        env = SeedRestrictorWrapper(env, allowed_seeds=TRAIN_SEEDS)
        
        env = DynamicWaypointWrapper(env, K_DENSITY) 
        
        env = gym.wrappers.FlattenObservation(env) 
        return env
    return _init

if __name__ == "__main__":
    print("Initializing Environments...")
    # runs environments in parallel across CPU cores
    vec_env = make_vec_env(make_env(), n_envs=NUM_ENVS, vec_env_cls=SubprocVecEnv)
    
    print("Initializing PPO Model...")
    model = PPO(
        "MlpPolicy", 
        vec_env, 
        verbose=1, 
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        tensorboard_log=TENSORBOARD_LOG
    )
    
    print("Starting Training...")
    model.learn(total_timesteps=1000000, progress_bar=True)
    
    model.save(MODEL_PATH[:-4])
    print("Model Saved Successfully!")