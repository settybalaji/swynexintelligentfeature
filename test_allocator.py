import unittest
import pandas as pd
from allocator import make_dataset, train_and_evaluate, recommend_allocation

class AllocatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = train_and_evaluate(make_dataset(500))

    def test_training_metrics_exist(self):
        self.assertGreaterEqual(self.result["metrics"]["cpu_mae"], 0)
        self.assertGreaterEqual(self.result["metrics"]["memory_mae"], 0)

    def test_valid_recommendation(self):
        out = recommend_allocation(self.result["model"], 50, 55, 400, 12, 0, 10)
        self.assertGreaterEqual(out["vcpu"], 1)
        self.assertGreaterEqual(out["memory_gb"], 1)

    def test_invalid_cpu_is_rejected(self):
        with self.assertRaises(ValueError):
            recommend_allocation(self.result["model"], -1, 55, 400, 12, 0, 10)

    def test_missing_training_column_is_rejected(self):
        with self.assertRaises(ValueError):
            train_and_evaluate(pd.DataFrame({"cpu_now": [1, 2]}))

if __name__ == "__main__":
    unittest.main()
