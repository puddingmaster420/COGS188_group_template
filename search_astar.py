import heapq
import numpy as np
from rail_env import RailGridEnv


def manhattan_heuristic(pos, goal):
    """Admissible heuristic on a 4-connected grid with unit base step cost."""
    return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])


def astar_plan(env):
    """
    Finds a deterministic path from env.start to env.goal using A*.
    Returns:
      path: list of (row, col) positions from start to goal (empty if unreachable)
      actions: list of directional actions (0..3) along the path
      nodes_expanded: number of states popped from the priority queue
    """
    start = env.start
    goal = env.goal

    open_heap = []
    counter = 0
    heapq.heappush(open_heap, (manhattan_heuristic(start, goal), 0.0, counter, start))

    came_from = {}
    g_score = {start: 0.0}
    closed = set()
    nodes_expanded = 0

    while open_heap:
        _, g_curr, _, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        closed.add(curr)
        nodes_expanded += 1

        if curr == goal:
            path = []
            actions = []
            node = curr
            while node in came_from:
                prev_node, act = came_from[node]
                path.append(node)
                actions.append(act)
                node = prev_node
            path.append(start)
            path.reverse()
            actions.reverse()
            return path, actions, nodes_expanded

        for next_pos, action, step_cost in env.get_deterministic_neighbors(curr):
            if next_pos in closed:
                continue
            tentative_g = g_curr + step_cost
            if tentative_g < g_score.get(next_pos, float("inf")):
                came_from[next_pos] = (curr, action)
                g_score[next_pos] = tentative_g
                f_score = tentative_g + manhattan_heuristic(next_pos, goal)
                counter += 1
                heapq.heappush(open_heap, (f_score, tentative_g, counter, next_pos))

    return [], [], nodes_expanded


def follow_astar_policy(env, planned_actions):
    """
    Executes A*'s planned direction when at the expected cell, or re-plans
    from current position if lateral slip pushes the train off-path.
    """
    pos = env.pos
    if pos == env.goal:
        return 4

    #Check if current position matches a step on the planned trajectory
    if env.steps < len(planned_actions):
        return planned_actions[env.steps]

    # recompute A* from current position
    _, replanned, _ = astar_plan_from(env, pos)
    return replanned[0] if replanned else 4


def astar_plan_from(env, start_pos):
    """A* starting from an arbitrary cell (used if slip knocks train off planned route)."""
    goal = env.goal
    open_heap = []
    counter = 0
    heapq.heappush(open_heap, (manhattan_heuristic(start_pos, goal), 0.0, counter, start_pos))

    came_from = {}
    g_score = {start_pos: 0.0}
    closed = set()
    nodes_expanded = 0

    while open_heap:
        _, g_curr, _, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        closed.add(curr)
        nodes_expanded += 1

        if curr == goal:
            path = []
            actions = []
            node = curr
            while node in came_from:
                prev_node, act = came_from[node]
                path.append(node)
                actions.append(act)
                node = prev_node
            path.append(start_pos)
            path.reverse()
            actions.reverse()
            return path, actions, nodes_expanded

        for next_pos, action, step_cost in env.get_deterministic_neighbors(curr):
            if next_pos in closed:
                continue
            tentative_g = g_curr + step_cost
            if tentative_g < g_score.get(next_pos, float("inf")):
                came_from[next_pos] = (curr, action)
                g_score[next_pos] = tentative_g
                f_score = tentative_g + manhattan_heuristic(next_pos, goal)
                counter += 1
                heapq.heappush(open_heap, (f_score, tentative_g, counter, next_pos))

    return [], [], nodes_expanded

def evaluate_astar(env, num_episodes=1000, gamma=0.99):
    """Evaluates A* both deterministically (planning cost) and across stochastic episodes."""
    path, planned_actions, expanded = astar_plan(env)
    planned_cost = sum(
        cost
        for i in range(len(path) - 1)
        for nxt, _, cost in env.get_deterministic_neighbors(path[i])
        if nxt == path[i + 1]
    )

    returns = []
    durations = []
    on_time_hits = 0
    goal_hits = 0

    for ep in range(num_episodes):
        env.reset(seed=1000 + ep)
        done = False
        disc_return = 0.0
        discount = 1.0

        while not done:
            #Choose action to next planned cell if still aligned, else re calibrate plan
            _, sub_actions, _ = astar_plan_from(env, env.pos)
            action = sub_actions[0] if sub_actions else 4
            _, reward, done, info = env.step(action)
            disc_return += discount * reward
            discount *= gamma

        returns.append(disc_return)
        durations.append(info["steps"])
        goal_hits += int(info["reached_goal"])
        on_time_hits += int(info["on_time"])

    return {
        "planned_path_len": len(path) - 1,
        "planned_expected_cost": planned_cost,
        "nodes_expanded": expanded,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_duration": float(np.mean(durations)),
        "goal_rate": goal_hits / num_episodes,
        "punctuality_rate": on_time_hits / num_episodes,
    }

if __name__ == "__main__":
    env = RailGridEnv(seed=42)
    metrics = evaluate_astar(env, num_episodes=1000, gamma=0.99)
    print("A* Baseline Results:")
    print(f"  Planned path length:     {metrics['planned_path_len']} moves")
    print(f"  Planned expected cost:   {metrics['planned_expected_cost']:.2f}")
    print(f"  Nodes expanded:          {metrics['nodes_expanded']}")
    print(f"  Mean discounted return:  {metrics['mean_return']:.2f} (+/- {metrics['std_return']:.2f})")
    print(f"  Mean transit duration:   {metrics['mean_duration']:.2f} steps")
    print(f"  Goal completion rate:    {metrics['goal_rate']*100:.1f}%")
    print(f"  Punctuality rate:        {metrics['punctuality_rate']*100:.1f}%")
