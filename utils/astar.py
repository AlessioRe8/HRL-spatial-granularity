# utils/astar.py
import heapq

def is_walkable(env, x, y):
    """Checks if a specific tile in MiniGrid can be walked on."""
    if x < 0 or x >= env.unwrapped.width or y < 0 or y >= env.unwrapped.height:
        return False
    
    cell = env.unwrapped.grid.get(x, y)
    if cell is None:
        return True
    
    if cell.type in ['wall', 'lava']:
        return False
    
    if cell.type == 'door' and getattr(cell, 'is_locked', False):
        return False
        
    return True

def get_astar_path(env, start_pos, goal_pos):
    """
    Returns a list of (x,y) coordinates representing the shortest path.
    """
    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    frontier = []
    heapq.heappush(frontier, (0, start_pos))
    came_from = {start_pos: None}
    cost_so_far = {start_pos: 0}

    directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]

    while frontier:
        _, current = heapq.heappop(frontier)

        if current == goal_pos:
            break

        for dx, dy in directions:
            next_node = (current[0] + dx, current[1] + dy)
            
            if is_walkable(env, next_node[0], next_node[1]):
                new_cost = cost_so_far[current] + 1
                
                if next_node not in cost_so_far or new_cost < cost_so_far[next_node]:
                    cost_so_far[next_node] = new_cost
                    priority = new_cost + heuristic(goal_pos, next_node)
                    heapq.heappush(frontier, (priority, next_node))
                    came_from[next_node] = current

    if goal_pos not in came_from:
        return []

    current = goal_pos
    path = []
    while current != start_pos:
        path.append(current)
        current = came_from[current]
    
    path.reverse()
    return path