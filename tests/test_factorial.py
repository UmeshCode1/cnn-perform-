import unittest

from cnnbench.factorial import SEEDS, matrix


class FactorialTests(unittest.TestCase):
    def test_full_factorial_scope_and_evidence(self):
        rows = list(matrix())
        self.assertEqual(len(rows), 9 * 8 * 6 * 13 * 10)
        self.assertEqual(len({row["experiment_id"] for row in rows}), len(rows))
        self.assertEqual({row["execution_status"] for row in rows}, {"configured"})
        self.assertEqual({row["evidence"] for row in rows}, {"experiment_specification"})
        self.assertEqual(len(SEEDS), len(set(SEEDS)))
        self.assertTrue(all(row["target_pruning_percent"] == 0
                            for row in rows if row["pruning"] == "none"))

    def test_supplement_does_not_change_primary_roster(self):
        rows = list(matrix(supplementary=True))
        self.assertEqual(len(rows), 9 * 8 * 6 * 13)
        self.assertEqual({row["algorithm"] for row in rows}, {"MOSS_MGO"})
