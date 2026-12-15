"""Pure minute allocation functions used by squad diagnosis."""

from __future__ import annotations

from collections import defaultdict, deque


def age_at_cutoff(dob, cutoff) -> int | None:
    if dob is None:
        return None
    return cutoff.year - dob.year - ((cutoff.month, cutoff.day) < (dob.month, dob.day))


def _add_edge(graph: dict[str, dict[str, float]], left: str, right: str,
              capacity: float) -> None:
    graph[left][right] = graph[left].get(right, 0.0) + capacity
    graph[right].setdefault(left, 0.0)


def allocate_minutes(players: list[dict], slots: list[dict], demand: float,
             factor: float = 1.0) -> tuple[float, list[dict], dict[str, float]]:
    """Max flow; each player has one shared minute budget across eligible slots."""
    graph: dict[str, dict[str, float]] = defaultdict(dict)
    original: dict[tuple[str, str], float] = {}
    for slot in slots:
        _add_edge(graph, f"r:{slot['id']}", "sink", demand)
    for player in players:
        minutes = player.get("prior_minutes")
        if minutes is None or minutes <= 0:
            continue
        capacity = min(demand, float(minutes) * factor)
        pnode = f"p:{player['player_id']}"
        _add_edge(graph, "source", pnode, capacity)
        for slot in slots:
            if player.get("position") in slot["accepted_positions"]:
                rnode = f"r:{slot['id']}"
                _add_edge(graph, pnode, rnode, capacity)
                original[(pnode, rnode)] = capacity
    total = 0.0
    while True:
        parent: dict[str, str | None] = {"source": None}
        queue = deque(["source"])
        while queue and "sink" not in parent:
            node = queue.popleft()
            for next_node, available in graph[node].items():
                if available > 1e-8 and next_node not in parent:
                    parent[next_node] = node
                    queue.append(next_node)
        if "sink" not in parent:
            break
        amount = float("inf")
        node = "sink"
        while parent[node] is not None:
            previous = parent[node]
            amount = min(amount, graph[previous][node])
            node = previous
        node = "sink"
        while parent[node] is not None:
            previous = parent[node]
            graph[previous][node] -= amount
            graph[node][previous] += amount
            node = previous
        total += amount
    assignments = []
    for (pnode, rnode), capacity in original.items():
        used = capacity - graph[pnode][rnode]
        if used > 1e-8:
            assignments.append({"player_id": pnode[2:], "slot": rnode[2:],
                                "allocated_minutes": round(used, 3)})
    filled = {slot["id"]: round(demand - graph[f"r:{slot['id']}"]["sink"], 3)
              for slot in slots}
    return round(total, 3), assignments, filled


def role_group(slot: str) -> str:
    return "CB" if slot.startswith("CB_") else "CM" if slot.startswith("CM_") else slot


