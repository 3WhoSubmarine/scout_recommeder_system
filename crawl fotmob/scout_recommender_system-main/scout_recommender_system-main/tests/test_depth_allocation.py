import unittest

from football_pipeline.diagnose.allocation import allocate_minutes as allocate


class AllocationTests(unittest.TestCase):
    def test_versatile_player_has_one_shared_capacity(self):
        slots = [
            {"id": "CB", "accepted_positions": ["Versatile", "Center Back"]},
            {"id": "DM", "accepted_positions": ["Versatile", "Defensive Midfielder"]},
        ]
        players = [{"player_id": "one", "position": "Versatile",
                    "prior_minutes": 90}]
        total, assignments, filled = allocate(players, slots, demand=90)
        self.assertEqual(total, 90)
        self.assertEqual(sum(row["allocated_minutes"] for row in assignments), 90)
        self.assertEqual(sum(filled.values()), 90)

    def test_candidate_fills_only_remaining_demand(self):
        slots = [{"id": "ST", "accepted_positions": ["Striker"]}]
        roster = [{"player_id": "current", "position": "Striker",
                   "prior_minutes": 60}]
        candidate = {"player_id": "candidate", "position": "Striker",
                     "prior_minutes": 90}
        baseline, _, _ = allocate(roster, slots, demand=90)
        expanded, _, _ = allocate(roster + [candidate], slots, demand=90)
        self.assertEqual(baseline, 60)
        self.assertEqual(expanded - baseline, 30)


if __name__ == "__main__":
    unittest.main()
