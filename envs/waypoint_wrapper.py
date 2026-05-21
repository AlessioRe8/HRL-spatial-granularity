import gymnasium as gym
from gymnasium import spaces
import numpy as np
from utils.astar import get_astar_path

class DynamicWaypointWrapper(gym.Wrapper):
    """
    Modifies the environment to guide the agent using intermediate waypoints.
    """
    def __init__(self, env, k_density=4):
        super().__init__(env)
        self.k_density = k_density
        self.waypoints = []  # List of (x, y) tuples
        self.current_wp_index = 0
        
        # 1. Modify the Observation Space
        # MiniGrid usually outputs a dict with 'image'. We add a 'vector' to it.
        original_obs_space = self.env.observation_space
        self.observation_space = spaces.Dict({
            'image': original_obs_space['image'],
            'direction': original_obs_space['direction'],
            'direction_vector': spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        })

    def _find_goal_pos(self):
        """Scans the MiniGrid layout to find the exact (x,y) of the Goal."""
        grid = self.unwrapped.grid
        for i in range(self.unwrapped.width):
            for j in range(self.unwrapped.height):
                cell = grid.get(i, j)
                if cell is not None and cell.type == 'goal':
                    return (i, j)
        return None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        start_pos = tuple(self.unwrapped.agent_pos)
        goal_pos = self._find_goal_pos()
        
        if goal_pos is not None:
            # 1. Run A* to get the full shortest path
            full_path = get_astar_path(self, start_pos, goal_pos)
            
            # 2. Slice the path based on k_density (e.g., every 4th step)
            # We skip the first element (0) because we don't want a waypoint on the agent's head
            self.waypoints = full_path[self.k_density - 1 :: self.k_density]
            
            # Ensure the final goal is always the last waypoint
            if not self.waypoints or self.waypoints[-1] != goal_pos:
                self.waypoints.append(goal_pos)
        else:
            self.waypoints = []

        self.current_wp_index = 0
        
        return self._get_custom_obs(obs), info

    # ... (Keep the step() and _get_custom_obs() methods exactly the same as your previous wrapper)
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        agent_pos = tuple(self.unwrapped.agent_pos)
        
        if self.current_wp_index < len(self.waypoints):
            target_wp = self.waypoints[self.current_wp_index]
            if agent_pos == target_wp:
                reward += 0.5  # Intrinsic reward
                self.current_wp_index += 1
                
        return self._get_custom_obs(obs), reward, terminated, truncated, info

    def _get_custom_obs(self, original_obs):
        agent_pos = np.array(self.unwrapped.agent_pos)
        if self.current_wp_index < len(self.waypoints):
            target_wp = np.array(self.waypoints[self.current_wp_index])
        else:
            target_wp = agent_pos 
            
        direction = target_wp - agent_pos
        norm = np.linalg.norm(direction)
        if norm > 0: direction = direction / norm
            
        return {
            'image': original_obs['image'],
            'direction': original_obs['direction'],
            'direction_vector': direction.astype(np.float32)
        }