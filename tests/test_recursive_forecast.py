import unittest
import numpy as np
import pandas as pd
from src.forecast import recursive_model_forecast


class ConstantModel:
    def predict(self, X):
        return np.full(len(X), 3.0)


class RecursiveForecastTests(unittest.TestCase):
    def test_recursive_forecast_fills_28_days_without_future_sales(self):
        rows = []
        for item, offset in [("a", 0), ("b", 2)]:
            for d in range(1, 121):
                rows.append({
                    "item_id": item, "d_num": d, "sales": float((d % 7) + offset),
                    "sell_price": 2.5, "date": pd.Timestamp("2015-01-01") + pd.Timedelta(days=d-1),
                    "dept_id": "D1", "cat_id": "FOODS", "state_id": "CA",
                    "store_id": "CA_1", "wday": (d % 7) + 1, "weekday": "Monday",
                    "month": 1, "year": 2015, "event_type_1": "None", "event_type_2": "None",
                    "event_flag": 0, "is_weekend": 0, "snap_CA": 0,
                })
        frame = pd.DataFrame(rows)
        calendar = pd.DataFrame({
            "d_num": range(121, 149),
            "date": [pd.Timestamp("2015-04-30") + pd.Timedelta(days=i) for i in range(28)],
            "wday": [(i % 7) + 1 for i in range(28)],
            "weekday": ["Monday"] * 28, "month": [5] * 28, "year": [2015] * 28,
            "event_type_1": ["None"] * 28, "event_type_2": ["None"] * 28,
            "event_flag": [0] * 28, "is_weekend": [0] * 28, "snap_CA": [0] * 28,
        }).set_index("d_num", drop=False)
        out = recursive_model_forecast(ConstantModel(), frame, calendar, 121, 148, "constant")
        self.assertEqual(len(out), 56)
        self.assertTrue((out.forecast == 3.0).all())
        self.assertEqual(out.d_num.nunique(), 28)


if __name__ == "__main__":
    unittest.main()
