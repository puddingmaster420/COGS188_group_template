import time
import numpy as np
from rail_env import RailGridEnv

class MonteCarloControlAgent:
    """
    On policy First-Visit MC Control w epsilon-greedy exploration
    Learns state-action values Q(s, a) from complete episode returns G_t
    without knowing environment transition probabilities.
    """

    def __init__(
        self,
        env,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9992,
        seed=42,
    ):
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)

        self.num_actions = len(env.ACTIONS)
        #Q-table and visit counts indexed by state tuple (row, col, speed, track_mode, time_bucket)
        self.Q = {}
        self.returns_count = {}

    def _get_q(self, state):
        if state not in self.Q:
            self.Q[state] = np.zeros(self.num_actions, dtype=np.float64)
            self.returns_count[state] = np.zeros(self.num_actions, dtype=np.int64)
        return self.Q[state]

    def select_action(self, state, greedy=False):
        q_vals = self._get_q(state)
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.choice(self.env.ACTIONS))
        #Break ties randomly so the agent explores unvisited actions cleanly
        max_q = np.max(q_vals)
        best_actions = np.flatnonzero(np.isclose(q_vals, max_q))
        return int(self.rng.choice(best_actions))

    def train(self, num_episodes=8000):
        t0 = time.perf_counter()
        episode_returns = []

        for ep in range(num_episodes):
            state = self.env.reset(seed=50000 + ep)
            trajectory = []
            done = False
            ep_reward = 0.0

            while not done:
                action = self.select_action(state, greedy=False)
                next_state, reward, done, _ = self.env.step(action)
                trajectory.append((state, action, reward))
                ep_reward += reward
                state = next_state

            episode_returns.append(ep_reward)

            #Backward pass to compute discounted returns G_t and update first-visit (s, a) pairs
            G = 0.0
            visited_sa = set()
            #compute first visit indices
            first_visit_idx = {}
            for idx, (s, a, _) in enumerate(trajectory):
                if (s, a) not in first_visit_idx:
                    first_visit_idx[(s, a)] = idx

            for t in range(len(trajectory) - 1, -1, -1):
                s, a, r = trajectory[t]
                G = self.gamma * G + r
                if first_visit_idx[(s, a)] == t:
                    q_vals = self._get_q(s)
                    self.returns_count[s][a] += 1
                    n = self.returns_count[s][a]
                    #Incremental sample avg update: Q(s,a) <- Q(s,a) + (G - Q(s,a)) / N(s,a)
                    q_vals[a] += (G - q_vals[a]) / n

            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        elapsed = time.perf_counter() - t0
        return {
            "train_episodes": num_episodes,
            "train_time_sec": elapsed,
            "visited_states": len(self.Q),
            "final_epsilon": self.epsilon,
            "train_returns": episode_returns,
        }

    def evaluate_mc(env, agent, num_episodes=1000, gamma=0.99):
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
    agent = MonteCarloControlAgent(
        env,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9992,
        seed=42,
    )
    train_info = agent.train(num_episodes=8000)
    metrics = evaluate_mc(env, agent, num_episodes=1000, gamma=0.99)

    print("Monte Carlo Control Results:")
    print(f"  Training episodes:       {train_info['train_episodes']:,}")
    print(f"  Training time:           {train_info['train_time_sec']:.2f}s")
    print(f"  Unique states visited:   {train_info['visited_states']:,}")
    print(f"  Mean discounted return:  {metrics['mean_return']:.2f} (+/- {metrics['std_return']:.2f})")
    print(f"  Mean transit duration:   {metrics['mean_duration']:.2f} steps")
    print(f"  Goal completion rate:    {metrics['goal_rate']*100:.1f}%")
    print(f"  Punctuality rate:        {metrics['punctuality_rate']*100:.1f}%")

