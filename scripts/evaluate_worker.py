import sys
import os

# Get the absolute path to the parent directory (hrl-project-2)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

# Add it to the system path so Python knows to look there
if parent_dir not in sys.path:
    sys.path.append(parent_dir)


import gymnasium as gym
import minigrid
from stable_baselines3 import PPO
import numpy as np

from envs.seed_wrapper import SeedRestrictorWrapper
from envs.waypoint_wrapper import DynamicWaypointWrapper

# Configuration
from config import ENV_NAME, TEST_SEEDS, K_DENSITY, MODEL_PATH

def make_eval_env():
    """Creates a single testing environment for evaluation."""
    env = gym.make(ENV_NAME, max_episode_steps=500, render_mode=None)
    env = SeedRestrictorWrapper(env, allowed_seeds=TEST_SEEDS)
    env = DynamicWaypointWrapper(env, k_density=K_DENSITY)
    env = gym.wrappers.FlattenObservation(env)
    return env

if __name__ == "__main__":
    print(f"Loading environment: {ENV_NAME}")
    env = make_eval_env()
    
    print(f"Loading model from {MODEL_PATH}")
    model = PPO.load(MODEL_PATH)
    
    NUM_EPISODES = 100 # Number of testing episodes
    successes = 0
    total_steps_taken = []

    print(f"Starting Zero-Shot Evaluation on {NUM_EPISODES} unseen seeds...")
    
    for episode in range(NUM_EPISODES):
        obs, info = env.reset()
        done = False
        steps = 0
        
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            
            steps += 1
            done = terminated or truncated
            
            if terminated:
                current_pos = env.unwrapped.agent_pos
                cell = env.unwrapped.grid.get(*current_pos)
    
                if cell is not None and cell.type == 'goal':
                    successes += 1
                    total_steps_taken.append(steps)
                    break
                else:
                    break
                
        if (episode + 1) % 10 == 0:
            print(f"Evaluated {episode + 1}/{NUM_EPISODES} episodes...")

    success_rate = (successes / NUM_EPISODES) * 100
    avg_steps = np.mean(total_steps_taken) if successes > 0 else 0

    print("========================================")
    print("        EVALUATION RESULTS              ")
    print("========================================")
    print(f"Waypoint Density (k) : {K_DENSITY}")
    print(f"Zero-Shot Success Rate: {success_rate}%")
    print(f"Average Steps to Goal : {avg_steps:.1f}")
    print("========================================")