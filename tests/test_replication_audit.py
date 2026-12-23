import json
import unittest

import numpy as np

from examples.audit_replication import Patches


class PatchTests(unittest.TestCase):
    def test_matches_count_distinct_patches_and_respect_ownership(self):
        x = np.zeros(4000, dtype=np.int16)
        x[2000] = 2000
        patches = Patches()
        patches.add("spr_2022_train", x)
        patches.add("2023", x, 4321001)
        patches.add("2023", x, 4321001)
        patches.add("2024", x, 4321002)
        patches.add("2024", x, 4321003)
        patches.add("2025", x * 2, 4321004)
        patches.add("2025", x * 0, 4321004)
        summary = patches.summary()
        self.assertEqual(summary["shared_between_children_within_release"],
                         {"2023": 0, "2024": 1, "2025": 0})
        self.assertEqual(summary["shared_between_groups"]["spr_2022_train_vs_2023"], 1)
        self.assertEqual(summary["shared_between_groups"]["2023_vs_2024"], 1)
        self.assertEqual(summary["shared_between_groups"]["2023_vs_2025"], 0)
        self.assertEqual(summary["groups"]["2025"],
                         {"recordings": 2, "with_patches": 1, "unique_patches": 1})
        self.assertNotIn("432100", json.dumps(summary))
