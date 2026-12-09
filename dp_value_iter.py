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
      
    def _step_core(self, pos, speed, last_dir, action, chosen_dir_override=None, force_delay=False):
        """Deterministic physics given sampled slip direction and delay flag."""
        cur_pos = pos
        cur_speed = speed
        cur_dir = last_dir
        safety_override = False
        step_cost_inc = 1  #base 1 step

        if action == 4:  #Hold
            cur_speed = max(0, cur_speed - 1)
            move_dir = None
        elif action == 5:  #Boost
            cur_speed = min(2, cur_speed + 1)
            move_dir = cur_dir
        else:
            cur_dir = action
            if cur_speed == 0:
                cur_speed = 1
            move_dir = action

        if move_dir is not None:
            actual_dir = chosen_dir_override if chosen_dir_override is not None else move_dir
            step_dist = 2 if cur_speed == 2 else 1
            for _ in range(step_dist):
                dr, dc = self.env.DELTAS[actual_dir]
                nr, nc = cur_pos[0] + dr, cur_pos[1] + dc
                if self.env._is_valid_cell(nr, nc):
                    cur_pos = (nr, nc)
                    if cur_pos == self.env.goal:
                        break
                else:
                    safety_override = True
                    cur_speed = 0
                    break

        if force_delay and cur_pos != self.env.goal:
            step_cost_inc += 1

        reward = -1.0
        if force_delay and cur_pos != self.env.goal:
            reward -= 2.0
        if safety_override:
            reward -= 10.0

        done = False
        if cur_pos == self.env.goal:
            #Approx expected arrival bonus using typical step count vs target_steps
            reward += 180.0
            done = True

        next_mode = self._tile_to_mode(int(self.env.grid[cur_pos]))
        next_idx = self.encode_state(cur_pos[0], cur_pos[1], cur_speed, next_mode)
        return next_idx, reward, done, step_cost_inc

    def _build_transition_model(self):
        """Constructs transition probabilities for all valid non-goal, non-blocked DP states."""
        goal_r, goal_c = self.env.goal
        for idx in range(self.num_dp_states):
            r, c, speed, mode = self.decode_state(idx)
            if (r, c) == (goal_r, goal_c) or self.env.grid[r, c] == 1:
                for a in self.actions:
                    self.transitions[(idx, a)] = [(1.0, 0.0, idx, True)]
                continue

            tile_here = int(self.env.grid[r, c])
            for a in self.actions:
                outcomes = []  # map next_idx -> expected prob, expected reward, done
                agg = {}

                if a in (0, 1, 2, 3):
                    eff_slip = (
                        self.env.slip_prob
                        * (0.5 if tile_here == 2 else 1.0)
                        * (1.25 if speed == 2 else 1.0)
                    )
                    eff_slip = min(0.95, eff_slip)
                    perp = {0: [2, 3], 1: [2, 3], 2: [0, 1], 3: [0, 1]}[a]
                    dir_probs = [(1.0 - eff_slip, a), (0.5 * eff_slip, perp[0]), (0.5 * eff_slip, perp[1])]
                elif a == 5:
                    eff_slip = (
                        self.env.slip_prob
                        * (0.5 if tile_here == 2 else 1.0)
                        * 1.25
                    )
                    eff_slip = min(0.95, eff_slip)
                    default_dir = 3
                    perp = {0: [2, 3], 1: [2, 3], 2: [0, 1], 3: [0, 1]}[default_dir]
                    dir_probs = [
                        (1.0 - eff_slip, default_dir),
                        (0.5 * eff_slip, perp[0]),
                        (0.5 * eff_slip, perp[1]),
                    ]
                else:
                    dir_probs = [(1.0, None)]

                for d_prob, d_choice in dir_probs:
                    # Peek landing tile to get delay probability
                    temp_pos = (r, c)
                    temp_speed = speed
                    if a == 4:
                        temp_speed = max(0, speed - 1)
                    elif a == 5:
                        temp_speed = min(2, speed + 1)
                    elif d_choice is not None and speed == 0:
                        temp_speed = 1

                    if d_choice is not None:
                        dist = 2 if temp_speed == 2 else 1
                        for _ in range(dist):
                            dr, dc = self.env.DELTAS[d_choice]
                            nr, nc = temp_pos[0] + dr, temp_pos[1] + dc
                            if self.env._is_valid_cell(nr, nc):
                                temp_pos = (nr, nc)
                                if temp_pos == self.env.goal:
                                    break
                            else:
                                break

                    tile_next = int(self.env.grid[temp_pos])
                    p_delay = min(1.0, self.env.delay_prob * (2.5 if tile_next == 3 else 0.35))

                    for d_flag, flag_prob in [(False, 1.0 - p_delay), (True, p_delay)]:
                        prob = d_prob * flag_prob
                        if prob <= 1e-12:
                            continue
                        nxt_idx, rew, done, _ = self._step_core(
                            (r, c), speed, 3, a, chosen_dir_override=d_choice, force_delay=d_flag
                        )
                        key = (nxt_idx, done)
                        if key not in agg:
                            agg[key] = [0.0, 0.0]
                        agg[key][0] += prob
                        agg[key][1] += prob * rew

                for (nxt_idx, done), (p_sum, r_sum) in agg.items():
                    exp_r = r_sum / p_sum if p_sum > 0 else 0.0
                    outcomes.append((p_sum, exp_r, nxt_idx, done))

                self.transitions[(idx, a)] = outcomes

    def run_value_iteration(self):
        """Run synchronous Value Iteration until max value delta < theta."""
        t0 = time.perf_counter()
        iters = 0
        for it in range(1, self.max_iters + 1):
            iters = it
            delta = 0.0
            new_V = np.copy(self.V)

            for idx in range(self.num_dp_states):
                r, c, _, _ = self.decode_state(idx)
                if (r, c) == self.env.goal or self.env.grid[r, c] == 1:
                    new_V[idx] = 0.0
                    continue

                best_q = -float("inf")
                for a in self.actions:
                    q_val = 0.0
                    for prob, rew, nxt_idx, done in self.transitions[(idx, a)]:
                        future = 0.0 if done else self.V[nxt_idx]
                        q_val += prob * (rew + self.gamma * future)
                    if q_val > best_q:
                        best_q = q_val

                new_V[idx] = best_q
                diff = abs(new_V[idx] - self.V[idx])
                if diff > delta:
                    delta = diff

            self.V = new_V
            if delta < self.theta:
                break

        #Extract greedy policy from converged V
        for idx in range(self.num_dp_states):
            r, c, _, _ = self.decode_state(idx)
            if (r, c) == self.env.goal or self.env.grid[r, c] == 1:
                self.policy[idx] = 4
                continue

            best_a = 4
            best_q = -float("inf")
            for a in self.actions:
                q_val = 0.0
                for prob, rew, nxt_idx, done in self.transitions[(idx, a)]:
                    future = 0.0 if done else self.V[nxt_idx]
                    q_val += prob * (rew + self.gamma * future)
                if q_val > best_q:
                    best_q = q_val
                    best_a = a
            self.policy[idx] = best_a

        elapsed = time.perf_counter() - t0
        return {"iterations": iters, "solve_time_sec": elapsed, "final_delta": delta}

    def act(self, env_state):
        r, c, speed, track_mode, _ = env_state
        idx = self.encode_state(r, c, speed, track_mode)
        return int(self.policy[idx])

def evaluate_value_iteration(env, planner, num_episodes=1000, gamma=0.99):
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
            action = planner.act(state)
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
    planner = ValueIterationPlanner(env, gamma=0.99, theta=1e-4, max_iters=500)
    solve_info = planner.run_value_iteration()
    metrics = evaluate_value_iteration(env, planner, num_episodes=1000, gamma=0.99)

    print("Value Iteration (DP) Results:")
    print(f"  Iterations to converge:  {solve_info[\x27iterations\x27]} (delta={solve_info[\x27final_delta\x27]:.2e})")
    print(f"  Solve time:              {solve_info[\x27solve_time_sec\x27]:.2f}s")
    print(f"  Mean discounted return:  {metrics[\x27mean_return\x27]:.2f} (+/- {metrics[\x27std_return\x27]:.2f})")
    print(f"  Mean transit duration:   {metrics[\x27mean_duration\x27]:.2f} steps")
    print(f"  Goal completion rate:    {metrics[\x27goal_rate\x27]*100:.1f}%")
    print(f"  Punctuality rate:        {metrics[\x27punctuality_rate\x27]*100:.1f}%")
'''

with open("dp_value_iter.py", "w") as f:
    f.write(code)

exec(code)
