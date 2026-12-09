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
    def encode_state(self, r, c, speed, track_mode):
        return (((r * self.cols + c) * self.num_speeds + speed) * self.num_modes + track_mode)

    def decode_state(self, idx):
        track_mode = idx % self.num_modes
        idx //= self.num_modes
        speed = idx % self.num_speeds
        idx //= self.num_speeds
        c = idx % self.cols
        r = idx // self.cols
        return r, c, speed, track_mode

    def _tile_to_mode(self, tile):
        if tile == 2:
            return 1
        if tile == 3:
            return 2
        return 0


