<p align="center">
  <a href="https://www.unicam.it/">
    <img alt="Unicam Logo" src="./images/logo-unicam.svg">
  </a>
</p>


# HRL and Spatial Granularity

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Stable Baselines3](https://img.shields.io/badge/sb3-2.0.0-purple.svg)](https://stable-baselines3.readthedocs.io/)


## Abstract
Deep Reinforcement Learning (DRL) agents frequently struggle to solve long-horizon navigation tasks due to sparse rewards. While Hierarchical Reinforcement Learning (HRL) mitigates this by decomposing objectives into sub-goals, the **optimal spatial granularity** of these waypoints is critically underexplored.

This repository isolates the low-level "Worker" execution policy of a Proximal Policy Optimization (PPO) agent. By replacing the traditional learned "Manager" with a deterministic A* pathfinding oracle, we feed the agent a continuous `direction_vector` and strictly measure how the step-interval density ($k$) impacts zero-shot generalization on procedurally generated unseen maps.

This research formally identifies the **"Uncanny Valley of Spatial Guidance"** proving that intermediate reward shaping actively degrades policy robustness, and that rigid spatial granularity architectures are fundamentally brittle for autonomous navigation.

![MiniGrid Environment Screenshot](./images/MiniGrid-SimpleCrossingS11N5-v0.png)

*Fig. 1: One of the procedurally generated `MiniGrid-SimpleCrossingS11N5-v0` environment with dynamic sub-goal waypoints.*

---

## Installation & Setup

1. Clone the repository:
   ```bash
   git clone [https://github.com/AlessioRe8/HRL-spatial-granularity]
   cd HRL-spatial-granularity
2. Create a virtual environment (Recommended):
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows use: venv\Scripts\activate
3. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

    (Required packages include: gymnasium, minigrid, stable-baselines3, torch, numpy)
## Run the Experiments
This architecture is centralized around the ```config.py``` file to ensure strictly matched variables between training and evaluation, guaranteeing reproducibility over the four environments (Empty-16x16, SimpleCrossingS9N2, SimpleCrossingS11N5, FourRooms).
1. Open config.py and set your desired waypoint density interval $k\in${1,2,4,8,999};
2. Run the training script. This will utilize 8 parallel CPU cores to train the PPO agent on 100 fixed procedural seeds for 1,000,000 timesteps.
  ```python 
  python train_worker.py
  ```
  *Models are automatically saved to [models](./models/) and TensorBoard logs are generated in [logs](./logs/).*

3. Run the evaluation script to test the trained model on 100 completely unseen procedural seeds.
  ```python
  python evaluate_worker.py
  ```

# Results
#### 1. TensorBoard 
To view the training convergence, sample efficiency, and reward scaling in real-time, launch TensorBoard using the generated logs:

```bash
  tensorboard --logdir=./logs/
```
Once running, open your web browser and navigate to ```http://localhost:6006```.

#### 2. Conclusion

Our multi-phase evaluation framework tested the functionally blind MLP agent across various topological complexities. The data revealed a strict monotonic degradation in performance as sub-goal sparsity increased.

The following visualizations demonstrate the behavioral differences between agents trained with dense guidance versus an absolute global vector with no waypoints.

![Worst agent path derived from no waypoints](./images/k999_failure.gif)
![Best agent path derived from density 2](./images/k2_success.gif)


***
Alessio Re MSc Computer Science, University of Camerino If you utilize this codebase or theoretical framework in your research, please cite:
```
@misc{Re2026SpatialGranularity,
  author  = {Alessio Re},
  title   = {Hierarchical Reinforcement Learning and Sub-Goal Architecture: Evaluating the Impact of Spatial Granularity in 2D Environments},
  school  = {University of Camerino},
  year    = {2026}
}
```