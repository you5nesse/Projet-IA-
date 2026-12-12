import unittest

import pandas as pd

from core.aggregation import aggregate_consumption_by_period


class AggregateConsumptionByPeriodTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "datetime": [
                    "2026-01-05T10:00:00Z",
                    "2026-01-05T15:00:00Z",
                    "2026-01-06T09:00:00Z",
                    "2026-01-12T09:00:00Z",
                    "invalid",
                ],
                "totalLitres": [2, 3, 4, 7, 100],
            }
        )

    def test_daily_totals_sum_measurements_and_skip_invalid_dates(self):
        result = aggregate_consumption_by_period(self.data, "day")

        self.assertEqual(result["totalLitres"].tolist(), [5, 4, 7])
        self.assertEqual(
            result["Période"].dt.strftime("%Y-%m-%d").tolist(),
            ["2026-01-05", "2026-01-06", "2026-01-12"],
        )

    def test_weekly_totals_group_monday_to_sunday(self):
        result = aggregate_consumption_by_period(self.data, "week")

        self.assertEqual(result["totalLitres"].tolist(), [9, 7])
        self.assertEqual(
            result["Période"].dt.strftime("%Y-%m-%d").tolist(),
            ["2026-01-05", "2026-01-12"],
        )

    def test_rejects_unknown_period(self):
        with self.assertRaises(ValueError):
            aggregate_consumption_by_period(self.data, "month")


if __name__ == "__main__":
    unittest.main()
