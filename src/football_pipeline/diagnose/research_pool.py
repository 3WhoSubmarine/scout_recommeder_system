"""Build a provisional candidate set and greedy depth scenarios."""

from __future__ import annotations

from collections import Counter

from .allocation import age_at_cutoff, allocate_minutes, role_group


def build_research_pool(candidate_rows: list[tuple], roster: list[dict],
                        position_set: set[str], min_minutes: int, cutoff) -> tuple[list[dict], Counter]:
    roster_ids = {player["player_id"] for player in roster}
    candidates = []
    exclusions = Counter()
    for player_id, name, position, minutes, birth_date in candidate_rows:
        if player_id in roster_ids:
            exclusions["retrospective_roster_member"] += 1
            continue
        if position not in position_set:
            exclusions["position_not_mapped_to_433_slot"] += 1
            continue
        if minutes is None or minutes < min_minutes:
            exclusions["insufficient_prior_minutes_for_demo"] += 1
            continue
        candidates.append({
            "player_id": player_id,
            "name": name,
            "position": position,
            "prior_minutes": minutes,
            "age_at_cutoff": age_at_cutoff(birth_date, cutoff),
            "eligibility_status": "unverified",
            "availability_status": "unknown",
            "cost_status": "unknown",
            "tactical_fit_status": "unverified",
        })
    return candidates, exclusions


def score_candidate_depth(roster: list[dict], candidates: list[dict], slots: list[dict],
                          demand: float, baseline_minutes: float) -> list[dict]:
    scores = []
    for candidate in candidates:
        total, assignments, _ = allocate_minutes(roster + [candidate], slots, demand)
        candidate_minutes = sum(
            row["allocated_minutes"] for row in assignments
            if row["player_id"] == candidate["player_id"]
        )
        slot = next(slot for slot in slots
                    if candidate["position"] in slot["accepted_positions"])
        scores.append({
            "player_id": candidate["player_id"],
            "name": candidate["name"],
            "position": candidate["position"],
            "role_group": role_group(slot["id"]),
            "prior_minutes": candidate["prior_minutes"],
            "baseline_allocated_minutes": baseline_minutes,
            "with_candidate_allocated_minutes": total,
            "marginal_depth_minutes": round(total - baseline_minutes, 3),
            "candidate_allocated_minutes": round(candidate_minutes, 3),
            "tactical_fit_status": "unverified",
            "availability_status": "unknown",
            "registration_status": "unverified",
            "cost_status": "unknown",
            "recommendation_status": "research_only",
        })
    return scores


def shortlist_by_role(candidate_scores: list[dict], limit: int = 5) -> list[dict]:
    shortlist = []
    groups = sorted({row["role_group"] for row in candidate_scores})
    for group in groups:
        eligible = [row for row in candidate_scores
                    if row["role_group"] == group and row["marginal_depth_minutes"] > 0]
        shortlist.extend(sorted(eligible, key=lambda row: (
            -row["marginal_depth_minutes"], row["player_id"]
        ))[:limit])
    return shortlist


def build_research_plan(roster: list[dict], candidates: list[dict], slots: list[dict],
                        demand: float, baseline_minutes: float,
                        max_additions: int) -> list[dict]:
    plan = []
    selected = []
    selected_ids = set()
    current_total = baseline_minutes
    for step in range(1, max_additions + 1):
        best = None
        for candidate in candidates:
            if candidate["player_id"] in selected_ids:
                continue
            total, _, _ = allocate_minutes(roster + selected + [candidate], slots, demand)
            gain = round(total - current_total, 3)
            if best is None or gain > best[0] or (
                gain == best[0] and candidate["player_id"] < best[1]["player_id"]
            ):
                best = (gain, candidate, total)
        if best is None or best[0] <= 0:
            break
        gain, candidate, total = best
        plan.append({
            "step": step,
            "player_id": candidate["player_id"],
            "name": candidate["name"],
            "position": candidate["position"],
            "marginal_depth_minutes": gain,
            "cumulative_allocated_minutes": total,
            "cost_status": "unknown",
            "registration_status": "unverified",
            "recommendation_status": "research_only",
        })
        selected.append(candidate)
        selected_ids.add(candidate["player_id"])
        current_total = total
    return plan
