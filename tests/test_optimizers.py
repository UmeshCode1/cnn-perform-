import unittest
from importlib.util import find_spec

import numpy as np

from cnnbench.manifest import ALGORITHMS
from cnnbench.optimizers import search


class OptimizerTests(unittest.TestCase):
    def test_seed_and_budget(self):
        for algorithm in ALGORITHMS:
            if algorithm != "GMO" and find_spec("mealpy") is None:
                continue
            with self.subTest(algorithm=algorithm):
                def objective(point):
                    return np.square(point - 0.25).sum()

                def execute():
                    return search(algorithm, objective, [-2] * 3, [2] * 3,
                                  population=10, blocks=1, seed=731)

                first = execute()
                self.assertEqual(first, execute())
                evaluations = first["evaluations"]
                self.assertEqual(len(evaluations), 50)
                self.assertEqual(first["winner"]["objective"], evaluations[-1]["best_objective"])
