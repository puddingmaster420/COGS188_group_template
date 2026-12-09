import time
import numpy as np
from rail_env import RailGridEnv

class ValueIterationPlanner:
  
  def __init__(self, env, gamma=0.99, theta=1e-4, max_iters=500):
        self.env = env
        self.gamma = gamma
        self.theta = theta
        self.max_iters = max_iters

        self.rows = env.rows
        self.cols = env.cols
        self.num_speeds = 3
        self.num_modes = 3
        self.actions = env.ACTIONS

        #Flatten index mapping to speed up array updates:
        #idx = (((r * cols + c) * 3 + speed) * 3 + mode)
        self.num_dp_states = self.rows * self.cols * self.num_speeds * self.num_modes
        self.V = np.zeros(self.num_dp_states, dtype=np.float64)
        self.policy = np.zeros(self.num_dp_states, dtype=int)
        self.transitions = {}  #(dp_idx, action) -> list of (prob, reward, next_dp_idx, is_terminal)

        self._build_transition_model()
