
ENV_NAME = "MiniGrid-SimpleCrossingS9N2-v0"

TRAIN_SEEDS = list(range(1000, 1010))  # 10 distinct layouts
TEST_SEEDS = list(range(2000, 2100))   # 100 unseen layouts for testing

# Change this number to run a different density experiment
K_DENSITY = 12 

MODEL_PATH = f"./models/ppo_waypoint_density{K_DENSITY}.zip" 
TENSORBOARD_LOG = "./logs/ppo_waypoint_experiment/"

NUM_ENVS = 8 # How many CPU cores to use