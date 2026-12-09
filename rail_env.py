import numpy as np

class RailGridEnv:
    """
    Stochastic rail grid environment
    
    State representation: (row, col, speed, track_mode, time_bucket)
      - row: 0 .. rows-1
      - col: 0 .. cols-1
      - speed: 0 (stopped/hold), 1 (cruise), 2 (fast)
      - track_mode: 0 (main line), 1 (siding/switch), 2 (storm/congestion)
      - time_bucket: 0 .. 9 (discretized elapsed time)
    """

    # Actions: 0=Up, 1=Down, 2=Left, 3=Right, 4=Hold/Brake, 5=Boost/Accelerate
    ACTIONS = [0, 1, 2, 3, 4, 5]
    ACTION_NAMES = {
        0: "Up",
        1: "Down",
        2: "Left",
        3: "Right",
        4: "Hold",
        5: "Boost",
    }

    DELTAS = {
        0: (-1, 0),
        1: (1, 0),
        2: (0, -1),
        3: (0, 1),
        4: (0, 0),
        5: (0, 0),
    }

    def __init__(
        self,
        rows=20,
        cols=20,
        slip_prob=0.15,
        delay_prob=0.20,
        max_steps=120,
        target_steps=55,
        seed=42,
    ):
        self.rows = rows
        self.cols = cols
        self.slip_prob = slip_prob
        self.delay_prob = delay_prob
        self.max_steps = max_steps
        self.target_steps = target_steps
        self.rng = np.random.default_rng(seed)

        self.start = (0, 0)
        self.goal = (rows - 1, cols - 1)

        # Tile types:
        # 0 = main track
        # 1 = blocked or derail hazard (cant pass)
        # 2 = siding or switch track (lower slip, slightly slower)
        # 3 = storm or congestion zone (increase delay risk)
        self.grid = np.zeros((rows, cols), dtype=int)
        self._build_default_layout()
        self.reset()

    def _build_default_layout(self):
        #Blocked/ derail segments (hard safety boundaries)
        blocked = [
            (2, 3), (3, 3), (4, 3),
            (6, 7), (7, 7), (8, 7), (8, 8),
            (11, 4), (12, 4), (13, 4),
            (14, 11), (15, 11), (16, 11),
            (5, 14), (6, 14), (7, 14),
            (11, 16), (12, 16),
        ]
        for r, c in blocked:
            if (r, c) not in (self.start, self.goal):
                self.grid[r, c] = 1

        #Siding/ switch tracks (safe bypasses with minimal slip)
        sidings = [
            (1, 2), (1, 3), (1, 4),
            (9, 6), (9, 7), (9, 8), (9, 9),
            (13, 10), (13, 11), (13, 12),
            (17, 14), (17, 15), (17, 16),
        ]
        for r, c in sidings:
            if (r, c) not in (self.start, self.goal) and self.grid[r, c] == 0:
                self.grid[r, c] = 2

        #Storm/ congestion zones
        storms = [
            (3, 5), (3, 6), (4, 5), (4, 6),
            (7, 10), (7, 11), (8, 10), (8, 11),
            (10, 2), (10, 3), (11, 2), (11, 3),
            (14, 7), (14, 8), (15, 7), (15, 8),
            (16, 15), (16, 16), (17, 17),
        ]
        for r, c in storms:
            if (r, c) not in (self.start, self.goal) and self.grid[r, c] == 0:
                self.grid[r, c] = 3

    @property
    def num_states(self):
        #rows * cols * 3 speeds * 3 track modes * 10 time buckets = 36,000 states
        return self.rows * self.cols * 3 * 3 * 10

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.pos = self.start
        self.speed = 1  #start at cruise speed
        self.last_dir = 3  #facing East/Right initially
        self.steps = 0
        return self._get_state()

    def _get_track_mode(self, pos):
        tile = int(self.grid[pos])
        if tile == 2:
            return 1  #siding
        if tile == 3:
            return 2  #storm/congestion
        return 0  #main line

    def _get_state(self):
        time_bucket = min(9, (self.steps * 10) // max(1, self.max_steps))
        track_mode = self._get_track_mode(self.pos)
        return (self.pos[0], self.pos[1], self.speed, track_mode, time_bucket)

    def _is_valid_cell(self, r, c):
        return 0 <= r < self.rows and 0 <= c < self.cols and self.grid[r, c] != 1

    def _move_once(self, pos, direction):
        dr, dc = self.DELTAS[direction]
        nr, nc = pos[0] + dr, pos[1] + dc
        if self._is_valid_cell(nr, nc):
            return (nr, nc), False
        return pos, True  #hit boundary or blocked rail (safety override engaged)

    def step(self, action):
        self.steps += 1
        safety_override = False
        extra_delay = False

        #Handle speed/hold/directional actions
        if action == 4:  #Hold/ Brake
            self.speed = max(0, self.speed - 1)
            move_dir = None
        elif action == 5:  #Boost/ Accelerate
            self.speed = min(2, self.speed + 1)
            move_dir = self.last_dir
        else:  #Directional move (0..3)
            self.last_dir = action
            if self.speed == 0:
                self.speed = 1
            move_dir = action

        #Execute movement if moving
        if move_dir is not None:
            tile_here = int(self.grid[self.pos])
            #Sidings cut lateral slip risk in half; high speed increases slip risk
            eff_slip = self.slip_prob * (0.5 if tile_here == 2 else 1.0) * (1.25 if self.speed == 2 else 1.0)
            chosen_dir = move_dir
            if self.rng.random() < eff_slip:
                perpendicular = {0: [2, 3], 1: [2, 3], 2: [0, 1], 3: [0, 1]}[move_dir]
                chosen_dir = int(self.rng.choice(perpendicular))

            step_distance = 2 if self.speed == 2 else 1
            for _ in range(step_distance):
                next_pos, blocked_hit = self._move_once(self.pos, chosen_dir)
                if blocked_hit:
                    safety_override = True
                    self.speed = 0  #emergency brake on safety override
                    break
                self.pos = next_pos
                if self.pos == self.goal:
                    break

        #Stochastic weather/congestion delay check
        tile_now = int(self.grid[self.pos])
        eff_delay_prob = self.delay_prob * (2.5 if tile_now == 3 else 0.35)
        if self.pos != self.goal and self.rng.random() < eff_delay_prob:
            extra_delay = True
            self.steps += 1

        #Reward calc
        reward = -1.0
        if extra_delay:
            reward -= 2.0
        if safety_override:
            reward -= 10.0

        done = False
        if self.pos == self.goal:
            on_time = self.steps <= self.target_steps
            reward += 200.0 if on_time else 100.0
            done = True
        elif self.steps >= self.max_steps:
            reward -= 50.0
            done = True

        info = {
            "steps": self.steps,
            "reached_goal": self.pos == self.goal,
            "on_time": (self.pos == self.goal) and (self.steps <= self.target_steps),
            "extra_delay": extra_delay,
            "safety_override": safety_override,
        }
        return self._get_state(), reward, done, info

    def get_deterministic_neighbors(self, pos):
        """Helper for A* baseline: returns valid (next_pos, action, step_cost) transitions."""
        neighbors = []
        for action in (0, 1, 2, 3):
            next_pos, blocked_hit = self._move_once(pos, action)
            if not blocked_hit and next_pos != pos:
                tile = int(self.grid[next_pos])
                # Expected deterministic step cost (storm cells cost more due to expected delay)
                cost = 1.0 + (2.0 * min(1.0, self.delay_prob * 2.5) if tile == 3 else 0.0)
                neighbors.append((next_pos, action, cost))
        return neighbors


if __name__ == "__main__":
    #Smoke test: 100 random episodes
    env = RailGridEnv(seed=42)
    print(f"Total discrete state space size: {env.num_states:,} states")

    returns = []
    lengths = []
    successes = 0
    on_time_count = 0

    for ep in range(100):
        state = env.reset(seed=100 + ep)
        done = False
        total_r = 0.0
        while not done:
            action = int(env.rng.choice(env.ACTIONS))
            state, r, done, info = env.step(action)
            total_r += r
        returns.append(total_r)
        lengths.append(info["steps"])
        successes += int(info["reached_goal"])
        on_time_count += int(info["on_time"])

    print(f"Random policy smoke test (100 episodes):")
    print(f"  Mean return:   {np.mean(returns):.2f}")
    print(f"  Mean steps:    {np.mean(lengths):.1f}")
    print(f"  Goal rate:     {successes}%")
    print(f"  Punctuality:   {on_time_count}%")
