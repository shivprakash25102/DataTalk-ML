"""Check the Streamlit entry point and the Python side of the dashboard events."""

import base64
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app import SAMPLE, dispatch, payload, prepare
from engine import local_plan


class TestUI(unittest.TestCase):
    def setUp(self):
        self.s = prepare("retail_sales.csv", SAMPLE, True)

    def send(self, action, **options):
        return dispatch(
            self.s, dict(action=action, **options), "fake-test-token", "gemini-demo"
        )

    def test_startup(self):
        at = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20
        ).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["workspace"]["raw"]), 1322)
        self.assertFalse(at.session_state["workspace"]["gemini"])

    def test_workflow(self):
        view = payload(self.s, False)
        self.assertEqual(
            [c["value"] for c in view["cards"]],
            ["₹26,66,983", "₹6,21,379", "1,322", "₹2,017.39"],
        )
        self.assertEqual(len(view["trend"]), 12)
        self.assertEqual(view["cards"][0]["delta"], 27.6)
        self.assertEqual(view["groupTotal"], sum(row[1] for row in view["groups"]))
        self.send("ask", question="Which city had the highest revenue?")
        result = payload(self.s, False)["history"][0]
        self.assertEqual(result["rows"], [["Jaipur", 602958]])
        self.assertEqual(result["source"], "Local engine")
        self.assertEqual(result["currency"], "₹")
        self.send(
            "filters", filters={**self.s["limits"], "col": "City", "values": ["Jaipur"]}
        )
        updated = payload(self.s, False)
        self.assertEqual(updated["n"], 301)
        self.assertFalse(updated["history"])
        self.assertEqual(updated["cards"][0]["value"], "₹6,02,958")
        with self.assertRaises(ValueError):
            self.send("ask", question="Predict next year")

    def test_active_selection(self):
        self.send(
            "filters",
            filters={**self.s["limits"], "dates": ["2025-12-01", "2025-12-31"]},
        )
        self.send("chart", key="group", value="City")
        self.send("chart", key="grain", value="Day")
        view = payload(self.s, False)
        self.assertEqual(view["cards"][0]["value"], "₹3,09,002")
        self.assertIsNone(view["cards"][0]["delta"])
        self.assertTrue(all(k.startswith("2025-12-") for k, v in view["trend"]))
        self.assertEqual(view["group"], "City")
        with self.assertRaises(ValueError):
            self.send(
                "filters",
                filters={**self.s["limits"], "dates": ["2025-12-31", "2025-01-01"]},
            )
        self.assertEqual(self.s["filters"], view["filters"])

    @patch("engine.requests.post")
    def test_hinglish_gemini(self, post):
        question = "Sabse zyada revenue kis shehar se aaya?"
        self.send("settings", currency="₹", gemini=True)
        for plan, label in [
            ({}, "Local fallback"),
            (local_plan(self.s["raw"], question), "Gemini"),
        ]:
            with self.subTest(source=label):
                post.return_value.json.return_value = {
                    "candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]
                }
                self.send("ask", question=question)
                view = payload(self.s, True)
                result = view["history"][0]
                self.assertEqual(result["rows"], [["Jaipur", 602958]])
                self.assertEqual(result["source"], label)
                self.assertNotIn("fake-test-token", json.dumps(view))
        self.assertEqual(post.call_count, 2)
        self.send("clear")
        self.assertFalse(self.s["history"])

    def test_exports_and_upload(self):
        content = b"Area,Revenue\nAlpha,50\nBeta,100\nAlpha,50\n"
        self.send("upload", name="<i>.csv", data=base64.b64encode(content).decode())
        self.assertFalse(self.s["sample"])
        self.assertEqual(payload(self.s, False)["dupes"], 1)
        self.send("filters", filters={**self.s["limits"], "drop": True})
        self.send("ask", question="Revenue by area")
        result = self.send("download", type="result", index=0)
        self.assertIn(b"Beta,100", base64.b64decode(result["b64"]))
        report = base64.b64decode(self.send("download", type="report")["b64"])
        self.assertIn(b"&lt;i&gt;.csv", report)
        self.assertNotIn(b"<i>.csv", report)
        self.assertIn(b"Revenue by area", report)
        self.assertEqual(
            len(
                base64.b64decode(self.send("download", type="data")["b64"]).splitlines()
            ),
            3,
        )
        self.send("sample")
        self.assertTrue(self.s["sample"])
        self.assertFalse(self.s["history"])

    def test_no_numbers_or_dates(self):
        raw = base64.b64encode(b"Team,City\nA,Jaipur\nB,Delhi\n").decode()
        self.send("upload", name="text.csv", data=raw)
        view = payload(self.s, False)
        self.assertFalse(view["trend"])
        self.assertEqual(view["cards"][0]["label"], "Columns")
        self.assertEqual(view["groupTotal"], 2)
        with self.assertRaises(ValueError):
            self.send("upload", name="empty.csv", data="")
        self.assertEqual(self.s["name"], "text.csv")
