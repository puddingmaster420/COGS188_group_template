import time
import numpy as np
from rail_env import RailGridEnv


class TemporalDifferenceAgent:
    """
    Tabular Temporal Difference Control supporting:
      - SARSA (on policy): Q(s,a) <- Q(s,a) + alpha * [r + gamma * Q(s', a') - Q(s,a)]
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

    def select_action(self, state, greedy=False):
        q_vals = self._get_q(state)
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.choice(self.env.ACTIONS))
        max_q = np.max(q_vals)
        best_actions = np.flatnonzero(np.isclose(q_vals, max_q))
        return int(self.rng.choice(best_actions))

    def train(self, num_episodes=10000):
        t0 = time.perf_counter()
        episode_returns = []

        for ep in range(num_episodes):
            state = self.env.reset(seed=60000 + ep)
            action = self.select_action(state, greedy=False)
            done = False
            ep_reward = 0.0

            while not done:
                next_state, reward, done, _ = self.env.step(action)
                ep_reward += reward

                q_curr = self._get_q(state)
                if done:
                    target = reward
                    next_action = None
                else:
                    q_next = self._get_q(next_state)
                    next_action = self.select_action(next_state, greedy=False)
                    if self.mode == "sarsa":
                        target = reward + self.gamma * q_next[next_action]
                    else:
                        target = reward + self.gamma * np.max(q_next)

                q_curr[action] += self.alpha * (target - q_curr[action])

                state = next_state
                action = next_action

            episode_returns.append(ep_reward)
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        elapsed = time.perf_counter() - t0
        return {
            "mode": self.mode,
            "train_episodes": num_episodes,
            "train_time_sec": elapsed,
            "visited_states": len(self.Q),
            "final_epsilon": self.epsilon,
            "train_returns": episode_returns,
        }
    def evaluate_td(env, agent, num_episodes=1000, gamma=0.99):
    returns = []
    durations = []
    on_time_hits = 0
    goal_hits = 0

    for ep in range(num_episodes):
        state = env.reset(seed=1000 + ep)
        done = False
        disc_return = 0.0
        discount = 1.0

        while not done:
            action = agent.select_action(state, greedy=True)
            state, reward, done, info = env.step(action)
            disc_return += discount * reward
            discount *= gamma

        returns.append(disc_return)
        durations.append(info["steps"])
        goal_hits += int(info["reached_goal"])
        on_time_hits += int(info["on_time"])

    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_duration": float(np.mean(durations)),
        "goal_rate": goal_hits / num_episodes,
        "punctuality_rate": on_time_hits / num_episodes,
    }
if __name__ == "__main__":
    env = RailGridEnv(seed=42)

    for mode, label in [("sarsa", "SARSA (On-Policy TD)"), ("q_learning", "Q-Learning (Off-Policy TD)")]:
        agent = TemporalDifferenceAgent(
            env,
            mode=mode,
            alpha=0.15,
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_min=0.02,
            epsilon_decay=0.9993,
            seed=42,
        )
        train_info = agent.train(num_episodes=10000)
        metrics = evaluate_td(env, agent, num_episodes=1000, gamma=0.99)

        print(f"{label} Results:")
        print("  Training episodes:       " + f"{train_info['train_episodes']:,}")
        print("  Training time:           " + f"{train_info['train_time_sec']:.2f}s")
        print("  Unique states visited:   " + f"{train_info['visited_states']:,}")
        print("  Mean discounted return:  " + f"{metrics['mean_return']:.2f} (+/- {metrics['std_return']:.2f})")
        print("  Mean transit duration:   " + f"{metrics['mean_duration']:.2f} steps")
        print("  Goal completion rate:    " + f"{metrics['goal_rate']*100:.1f}%")
        print("  Punctuality rate:        " + f"{metrics['punctuality_rate']*100:.1f}%")
        print()
