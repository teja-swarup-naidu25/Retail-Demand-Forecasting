import unittest
import numpy as np
import pandas as pd
from src.features import add_historical_features
from src.forecast import evaluate_forecasts


class FeatureTests(unittest.TestCase):
    def test_lag_features_use_only_past_sales(self):
        n = 100
        frame = pd.DataFrame({
            "item_id":["x"]*n, "d_num":np.arange(1,n+1),
            "sales":np.arange(1,n+1,dtype=float),
            "sell_price":[2.0]*n, "date":pd.date_range("2015-01-01", periods=n),
            "dept_id":["D"]*n, "cat_id":["C"]*n, "state_id":["CA"]*n,
            "weekday":["Monday"]*n, "wday":[2]*n, "month":[1]*n, "year":[2015]*n,
            "event_type_1":["None"]*n, "event_type_2":["None"]*n,
            "snap_CA":[0]*n, "event_flag":[0]*n, "is_weekend":[0]*n,
        })
        out = add_historical_features(frame, 90)
        row = out.loc[out.d_num == 60].iloc[0]
        self.assertEqual(row.lag_1, 59.0)
        self.assertEqual(row.lag_7, 53.0)
        self.assertEqual(row.rolling_mean_7, np.mean(np.arange(53,60)))
        self.assertEqual(row.sales, 60.0)

    def test_forecast_metrics_on_perfect_predictions(self):
        frame = pd.DataFrame({"item_id":["x","x"],"d_num":[10,11],"sales":[2.,3.]})
        forecast = pd.DataFrame({"item_id":["x","x"],"d_num":[10,11],"forecast":[2.,3.]})
        metrics, scored = evaluate_forecasts(frame, forecast, 10, 11)
        self.assertEqual(metrics["mae"], 0.0)
        self.assertEqual(metrics["wape"], 0.0)
        self.assertEqual(len(scored), 2)


if __name__ == "__main__":
    unittest.main()
