import unittest
import pandas as pd
from src.inventory import recommend_order, service_z, build_inventory_table


class InventoryTests(unittest.TestCase):
    def test_order_quantity_respects_on_hand_and_on_order(self):
        self.assertEqual(recommend_order(50, 20, 5), 25)
        self.assertEqual(recommend_order(50, 50, 0), 0)

    def test_service_level_z_score_increases(self):
        self.assertLess(service_z(0.90), service_z(0.95))
        self.assertLess(service_z(0.95), service_z(0.99))

    def test_inventory_recommendation_builds(self):
        f = pd.DataFrame({"item_id":["a"]*3,"d_num":[1,2,3],"forecast":[5.,6.,7.]})
        v = pd.DataFrame({"item_id":["a"]*3,"sales":[4.,8.,7.],"forecast":[5.,6.,7.]})
        out = build_inventory_table(f, v, lead_time_days=2, service_level=.95)
        self.assertEqual(out.iloc[0].item_id, "a")
        self.assertGreater(out.iloc[0].reorder_point_units, out.iloc[0].lead_time_demand_units)


if __name__ == "__main__":
    unittest.main()
