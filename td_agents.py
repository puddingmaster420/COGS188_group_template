import time
import numpy as np
from rail_env import RailGridEnv


class TemporalDifferenceAgent:
    """
    Tabular Temporal Difference Control supporting:
      - SARSA (on policy):     Q(s,a) <- Q(s,a) + alpha * [r + gamma * Q(s', a') - Q(s,a)]
      - Q Learning (off policy): Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s,a)]
    """
    def __init__(
        self,
        env,
        mode="q_learning",
        alpha=0.15,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.02,
        epsilon_decay=0.9993,
        seed=42,
    ):
        assert mode in ("sarsa", "q_learning"), "mode must be 'sarsa' or 'q_learning'"
        self.env = env
        self.mode = mode
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)

        self.num_actions = len(env.ACTIONS)
        self.Q = {}

    def _get_q(self, state):
        if state not in self.Q:
            self.Q[state] = np.zeros(self.num_actions, dtype=np.float64)
        return self.Q[state]
