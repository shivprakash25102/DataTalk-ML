"""Forecast tests include an explicit future-data leakage check."""

import base64
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from app import SAMPLE, dispatch, export_report, payload, prepare
from forecasting import backtest, weekly_forecast, weekly_totals


class WeeklyTests(unittest.TestCase):
    def setUp(self):
        self.daily = pd.DataFrame(
            {"Day": pd.date_range("2025-01-01", periods=24 * 7), "Value": 3.0}
        )

    def test_constant_series(self):
        forecast = weekly_forecast(self.daily, "Day", "Value")
        self.assertEqual(len(forecast["validation"]), 8)
        self.assertEqual(forecast["history"][-1][0], "2025-06-17")
        self.assertEqual(forecast["future"][0][0], "2025-06-24")
        for date, value, baseline in forecast["future"]:
            self.assertAlmostEqual(value, 21)
            self.assertAlmostEqual(baseline, 21)
        np.testing.assert_allclose(forecast["mae"], [0, 0], atol=1e-9)
        json.dumps(forecast, allow_nan=False)

    def test_missing_and_partial_weeks(self):
        f = self.daily.drop(index=2)
        totals, _, missing = weekly_totals(
            f.sample(frac=1, random_state=3), "Day", "Value"
        )
        self.assertEqual(missing, 1)
        self.assertEqual(totals[0], 18)
        with self.assertRaisesRegex(ValueError, "whole week"):
            weekly_totals(f.drop(index=range(14, 21)), "Day", "Value")
        with self.assertRaisesRegex(ValueError, "24 weeks"):
            weekly_totals(f.iloc[1:], "Day", "Value")
        with self.assertRaisesRegex(ValueError, "date column"):
            weekly_totals(f, None, "Value")
        f.loc[22, "Value"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing or invalid"):
            weekly_totals(f, "Day", "Value")

    def test_no_future_labels_in_training(self):
        y = np.arange(48, dtype=float)
        a, _ = backtest(y)
        y[-4:] += 11000
        b, _ = backtest(y)
        np.testing.assert_allclose(a[:, 1:], b[:, 1:])
        self.assertFalse(np.array_equal(a[-4:, 0], b[-4:, 0]))
        # The baseline is fixed at the mean of the four weeks before each fold.
        self.assertEqual(a[0, 2], np.mean(y[28:32]))
        self.assertEqual(a[-1, 2], np.mean(y[40:44]))

    def test_regression_sample_scores(self):
        s = prepare("retail_sales.csv", SAMPLE, True)
        forecast = weekly_forecast(s["raw"], "Date", "Revenue")
        self.assertEqual(forecast["weeks"], 52)
        self.assertEqual(forecast["missingDays"], 21)
        self.assertEqual(len(forecast["validation"]), 16)
        self.assertEqual(forecast["future"][0][0], "2026-01-07")
        self.assertEqual(forecast["future"][-1][0], "2026-01-28")
        self.assertAlmostEqual(
            sum(r[1] for r in forecast["future"]), 277701.47, places=2
        )
        independently_calculated = np.array(
            [
                abs(pred - actual)
                for date, actual, pred, baseline in forecast["validation"]
            ]
        ).mean()
        self.assertAlmostEqual(independently_calculated, forecast["mae"][0])
        self.assertAlmostEqual(independently_calculated, 15463.97, places=2)
        self.assertAlmostEqual(forecast["mae"][1], 15594.78125)
        units = weekly_forecast(s["raw"], "Date", "Units")
        self.assertGreater(units["mae"][0], units["mae"][1])

    @patch("engine.requests.post")
    def test_selected_rows_and_exports(self, post):
        s = prepare("retail_sales.csv", SAMPLE, True, True)

        def send(**request):
            return dispatch(s, request, "mock", "gemini-test")

        self.assertIsNone(s["projection"])
        send(action="forecast", measure="Profit")
        self.assertEqual(payload(s, True)["forecastUnit"], "₹")
        for kind, length in [("forecast", 5), ("validation", 17)]:
            file = send(action="download", type=kind)
            lines = base64.b64decode(file["b64"]).decode("utf-8-sig").splitlines()
            self.assertEqual(len(lines), length)
        self.assertIn(b"Four-week forecast", export_report(s))
        send(
            action="filters",
            filters={**s["limits"], "dates": ["2025-04-01", "2025-11-30"]},
        )
        # The sample has no rows on November 30. Anchor at the last recorded day.
        self.assertEqual(s["projection"]["history"][-1][0], "2025-11-29")
        self.assertEqual(s["projection"]["measure"], "Profit")
        send(
            action="filters",
            filters={**s["limits"], "dates": ["2025-11-01", "2025-11-30"]},
        )
        self.assertIn("error", s["projection"])
        self.assertNotIn(b"Four-week forecast", export_report(s))
        with self.assertRaises(ValueError):
            send(action="download", type="forecast")
        with self.assertRaises(ValueError):
            send(action="forecast", measure="City")
        post.assert_not_called()
