import json
import unittest
from unittest.mock import patch
from io import BytesIO
from pathlib import Path

import pandas as pd

from engine import answer, read_file, local_plan, compile_query, execute
from reports import report, safe_csv, quality, fmt, trend_table

ROOT = Path(__file__).resolve().parents[1]


class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = read_file("sales.csv", (ROOT / "sample/retail_sales.csv").read_bytes())

    def test_retail_questions(self):
        cases = {
            "Total revenue": 2666983,
            "Total profit": 621379,
            "Which city had the highest revenue?": 602958,
            "How many orders in Jaipur?": 301,
            "What was the total profit in Jaipur?": 137552,
            "Total revenue for Online": 1411348,
            "Total sales in December 2025": 309002,
            "How many cities?": 6,
            "How many rows?": 1322,
            "Average revenue": 2666983 / 1322,
            "Top 5 products by profit": 75116,
            "Duplicate rows": 0,
        }
        for q, expected in cases.items():
            with self.subTest(question=q):
                self.assertAlmostEqual(
                    answer(self.df, q)[0].iloc[0, -1], expected, places=4
                )

    def test_grouped_answers(self):
        for col in ["City", "Product", "Category", "Channel"]:
            for m in ["Revenue", "Profit", "Units"]:
                result = answer(self.df, m + " by " + col)[0]
                self.assertEqual(
                    dict(result.values), self.df.groupby(col)[m].sum().to_dict()
                )
        trend = answer(self.df, "Monthly revenue trend")[0]
        self.assertEqual(len(trend), 12)
        self.assertEqual(trend.iloc[:, 1].sum(), 2666983)
        self.assertEqual(
            trend_table(self.df, "Revenue", "Date", "Month").Value.tolist(),
            trend.iloc[:, 1].tolist(),
        )
        self.assertEqual(
            answer(self.df, "Bottom 2 cities by revenue")[0].iloc[:, 0].tolist(),
            ["Raipur", "Bengaluru"],
        )

    def test_excel_and_missing_cells(self):
        raw = BytesIO()
        frame = pd.DataFrame(
            {
                "Date": pd.to_datetime(["2025-01-02"] * 3),
                "Units": [1, 1, None],
                "City": ["A", "A", "B"],
            }
        )
        frame.to_excel(raw, index=False)
        d = read_file("demo.xlsx", raw.getvalue())
        self.assertEqual(d.duplicated().sum(), 1)
        self.assertEqual(quality(d).Missing.sum(), 1)
        self.assertEqual(answer(d, "Total units")[0].iloc[0, 0], 2)
        self.assertEqual(answer(d, "Average units")[0].iloc[0, 0], 1)
        self.assertEqual(answer(d, "Monthly units trend")[0].iloc[0, 0], "2025-01-01")

    def test_csv_and_formats(self):
        d = read_file("expenses.csv", "Code;Cost\n001;₹1,400\n002;₹100\n".encode())
        self.assertEqual(d.Code.iloc[0], "001")
        self.assertEqual(d.Cost.sum(), 1500)
        self.assertEqual(fmt(2666983, "₹"), "₹26,66,983")
        for raw in (b"", b"x,y\n", b"x,X\n1,2", b"x,y\n1,2,3"):
            with self.assertRaises(ValueError):
                read_file("sample.csv", raw)

    def test_rejections(self):
        for q in [
            "Forecast next year",
            "Revenue by planet",
            "Revenue for Pluto",
            "Sales above 1000",
            "Revenue growth",
            "Why did profit change?",
            "Revenue and profit by city",
        ]:
            with self.subTest(q=q), self.assertRaises(ValueError):
                answer(self.df, q)

    def test_plan_validation(self):
        plan = local_plan(self.df, "Total profit")
        for bad in (
            {"agg": "whatever"},
            {"limit": 1000},
            {"order": "unsafe"},
            {"metric": "unknown"},
            {"sql": "SELECT 3"},
            {"group": "nonexistent"},
            {"period": "century"},
            {"filters": [["Unknown", 1]]},
        ):
            with self.assertRaises(ValueError):
                compile_query(self.df, plan | bad)
        p = plan | {"filters": [["City", "O'Brien"]]}
        sql, params = compile_query(self.df, p)
        self.assertNotIn("O'Brien", sql)
        self.assertEqual(params, ["O'Brien"])
        odd = self.df.rename(columns={"Profit": 'Total "profit"'})
        self.assertEqual(
            execute(odd, plan | {"metric": 'Total "profit"'})[0].iloc[0, 0], 621379
        )

    @patch("engine.requests.post")
    def test_gemini_contract_with_mock(self, post):
        plan = local_plan(self.df, "Revenue by city")
        post.return_value.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]
        }
        res = answer(self.df, "Revenue by city", "test-key")[0]
        self.assertEqual(res.iloc[0, 0], "Jaipur")
        self.assertNotIn("Jaipur", json.dumps(post.call_args.kwargs["json"]))
        post.return_value.json.return_value = {"candidates": []}
        with self.assertRaises(ValueError):
            answer(self.df, "Revenue by city", "test-key")

    def test_exports(self):
        d = pd.DataFrame({"name": ["<script>", "=A1+1"]})
        body = report("<b>", "All", [("Rows", "2")], ["value"], [("data", d)])
        self.assertIn(b"&lt;script&gt;", body)
        self.assertNotIn(b"<script>", body)
        self.assertIn(b"'=A1+1", safe_csv(d))


class SummaryTests(unittest.TestCase):
    @patch("engine.requests.post")
    def test_opt_in_summary(self, post):
        from engine import summarize

        post.return_value.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "Example summary"}]}}]
        }
        self.assertEqual(
            summarize(["Two orders."], "test", "gemini-example"), "Example summary"
        )
        self.assertIn("Two orders.", json.dumps(post.call_args.kwargs["json"]))
        post.return_value.json.return_value = {}
        with self.assertRaises(ValueError):
            summarize(["Two orders."], "test", "gemini-example")


class LanguageTests(unittest.TestCase):
    q = "Sabse zyada revenue kis shehar se aaya?"

    @classmethod
    def setUpClass(cls):
        cls.df = read_file("sales.csv", (ROOT / "sample/retail_sales.csv").read_bytes())

    def test_language(self):
        for q in (
            self.q,
            "किस शहर से सबसे ज्यादा राजस्व आया?",
            "Kis shahar se sabse jyada revenue aaya?",
        ):
            self.assertEqual(answer(self.df, q)[0].iloc[0].tolist(), ["Jaipur", 602958])
        self.assertEqual(
            answer(self.df, "दिल्ली में कुल कितने ऑर्डर आए थे?")[0].iloc[0, 0], 268
        )
        self.assertEqual(
            answer(self.df, "Tell me which three products generated the most profit.")[
                0
            ]
            .iloc[:, 0]
            .tolist(),
            ["Headphones", "Smartwatch", "Jacket"],
        )
        self.assertEqual(
            answer(
                self.df, "How much profit did we make in Jaipur during December 2025?"
            )[0].iloc[0, 0],
            17091,
        )

    def test_different_data(self):
        d = pd.DataFrame({"City": ["A", "A", "B"], "Revenue": [60, 55, 101]})
        self.assertEqual(answer(d, self.q)[0].iloc[0].tolist(), ["A", 115])
        self.assertEqual(
            answer(d, "Sabse kam revenue kis shehar se aaya?")[0].iloc[0].tolist(),
            ["B", 101],
        )
        with self.assertRaises(ValueError):
            answer(d[["Revenue"]], self.q)
        with self.assertRaises(ValueError):
            answer(d, "Sabse zyada revenue kis shehar se aaya excluding B?")

    @patch("engine.requests.post")
    def test_recovery(self, post):
        for plan in (
            {},
            {
                "agg": "max",
                "metric": "Revenue",
                "group": "City",
                "order": "desc",
                "limit": 1,
            },
            {"sql": "invalid"},
        ):
            post.return_value.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": json.dumps(plan)}]}}]
            }
            result, sql, _ = answer(self.df, self.q, "demo")
            self.assertIn("Local fallback", sql)
            self.assertIn("local fallback", result.columns[-1])
            self.assertEqual(result.iloc[0].tolist(), ["Jaipur", 602958])
        good = {
            "agg": "SUM",
            "metric": "revenue",
            "group": "city",
            "order": "DESC",
            "limit": 1,
        }
        post.return_value.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": json.dumps(good)}]}}]
        }
        result, sql, _ = answer(self.df, self.q, "demo")
        self.assertIn("Gemini plan validated", sql)
        self.assertEqual(result.iloc[0].tolist(), ["Jaipur", 602958])


class QuestionRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = read_file(
            "sample.csv", (ROOT / "sample/retail_sales.csv").read_bytes()
        )

    @patch("engine.requests.post")
    def test_variant_rankings_with_or_without_gemini(self, post):
        post.return_value.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "{}"}]}}]
        }
        for question in [
            "Sabse zyada revenue kis sheher se aaya?",
            "Kis seher ka revenue sabse jyada tha?",
            "Sabse jada revenue kaunse shahar se aya hai?",
            "Sabse zyada revenue kis city ne generate kiya?",
            "किस शहर का राजस्व सबसे ज़्यादा था?",
            "Which city had the highest revenue?",
        ]:
            for key in [None, "mock"]:
                with self.subTest(question=question, gemini=bool(key)):
                    result, sql, _ = answer(self.df, question, key)
                    self.assertEqual(result.values.tolist(), [["Jaipur", 602958]])
                    self.assertEqual("Local fallback" in sql, bool(key))

    def test_active_rows_and_no_guessed_qualifiers(self):
        q = "Sabse zyada revenue kis sheher se aaya?"
        other = self.df.loc[self.df.City.ne("Jaipur")]
        self.assertEqual(answer(other, q)[0].values.tolist(), [["Delhi", 550469]])
        for query in (
            "Sabse zyada revenue kis sheher se aaya excluding Delhi?",
            "Sabse zyada revenue kis sheher se aaya in March?",
            "Sabse zyada revenue kis shehar se aaya %?",
        ):
            with self.subTest(query=query), self.assertRaises(ValueError):
                answer(self.df, query)
        with self.assertRaisesRegex(ValueError, "one measure"):
            answer(self.df, "Revenue and profit by city")
        with self.assertRaisesRegex(ValueError, "single grouping"):
            answer(self.df, "Revenue by city and product")
        with self.assertRaisesRegex(ValueError, "Filters"):
            answer(self.df, "Total revenue in Atlantis")
