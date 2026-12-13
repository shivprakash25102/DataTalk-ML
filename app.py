"""DataTalk dashboard with in-memory spreadsheet analysis and weekly forecasts."""

import base64
import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from engine import answer, defaults, fields, read_file, summarize
from forecasting import forecast_frame, weekly_forecast
from reports import breakdown, findings, fmt, quality, report, safe_csv, trend_table

SAMPLE = (Path(__file__).parent / "sample" / "retail_sales.csv").read_bytes()
CURRENCIES = ("", "₹", "$", "€", "£")
GRAINS = ("Day", "Month", "Year")


def secret(k, default=""):
    try:
        return os.environ.get(k) or st.secrets.get(k, default)
    except FileNotFoundError:
        return default


def money(c, currency):
    if (
        c
        and re.search(
            "sales|revenue|price|income|profit|amount|cost|salary|spend|expense|balance|payment|turnover",
            c,
            re.IGNORECASE,
        )
        and not re.search("margin|rate|%|percent", c, re.IGNORECASE)
    ):
        return currency
    return ""


def rows(frame):
    return json.loads(
        frame.to_json(
            orient="values",
            date_format="iso",
            force_ascii=False,
            date_unit="s",
            double_precision=14,
        )
    )


def table(frame):
    return {"headers": list(frame.columns), "rows": rows(frame)}


def default_filters(raw):
    _m, _g, dt = defaults(raw)
    bounds = (
        [raw[dt].min().strftime("%Y-%m-%d"), raw[dt].max().strftime("%Y-%m-%d")]
        if dt
        else []
    )
    return {"dates": bounds, "col": "", "values": [], "drop": False}


def prepare(name, raw, example=False, gemini=False):
    df = read_file(name, raw)
    m, g, dt = defaults(df)
    nums, _dates, cats = fields(df)
    opts = {
        c: sorted(str(v) for v in df[c].dropna().unique())
        for c in cats
        if 0 < df[c].nunique() <= 1000
    }
    # Numeric and date fields remain in their original types on the server.
    return {
        "name": name,
        "sample": example,
        "raw": df,
        "nums": nums,
        "cats": cats,
        "dt": dt,
        "opts": opts,
        "gemini": gemini,
        "currency": "₹" if example else "",
        "measure": m,
        "group": g,
        "grain": "Month",
        "limits": default_filters(df),
        "filters": default_filters(df),
        "history": [],
        "projection": None,
        "summary": None,
    }


def filtered(s, filters=None):
    f = filters if filters is not None else s["filters"]
    df = s["raw"]
    notes = []
    if s["dt"]:
        a, b = f["dates"]
        if not s["limits"]["dates"][0] <= a <= b <= s["limits"]["dates"][1]:
            raise ValueError(
                "Choose dates within the dataset, with the start date first."
            )
        if f["dates"] != s["limits"]["dates"]:
            df = df.loc[df[s["dt"]].between(pd.Timestamp(a), pd.Timestamp(b))]
        notes.append(f"{a} to {b}")
    col, values = f["col"], f["values"]
    if values:
        if col not in s["opts"] or not set(values).issubset(s["opts"][col]):
            raise ValueError("Select a column and matching values.")
        df = df.loc[df[col].isin(values)]
        notes.append(col + " = " + ", ".join(values))
    if f["drop"]:
        df = df.drop_duplicates()
        notes.append("Duplicates removed")
    if df.empty:
        raise ValueError("No rows match these filters. Try a wider range.")
    return df, " · ".join(notes) or "All rows"


def cards(df, s):
    m, _, dt = defaults(s["raw"])
    second = next(
        (c for c in s["nums"] if c != m and c.lower() == "profit"),
        next((c for c in s["nums"] if c != m), None),
    )

    def total(c):
        return lambda data: data[c].sum(min_count=1)

    fields_to_show = [
        ("Total " + m.lower(), m, total(m), True)
        if m
        else ("Columns", None, lambda x: len(x.columns), False),
        ("Total " + second.lower(), second, total(second), True)
        if second
        else ("Missing cells", None, lambda x: x.isna().sum().sum(), False),
        ("Total orders" if s["sample"] else "Total rows", None, len, True),
        (
            "Avg. order value" if s["sample"] else "Avg. " + m.lower(),
            m,
            lambda x: x[m].mean(),
            True,
        )
        if m
        else ("Duplicates", None, lambda x: x.duplicated().sum(), False),
    ]
    monthly = []
    if dt:
        grouped = df.groupby(df[dt].dt.to_period("M"), observed=True)
        for k in list(grouped.groups)[-12:]:
            monthly.append((k, grouped.get_group(k)))
    result = []
    for label, c, calc, show in fields_to_show:
        data = [calc(d) for k, d in monthly] if show else []
        values = [float(v) if pd.notna(v) else None for v in data]
        delta = None
        comparison = "Filtered data" if s["filters"] != s["limits"] else "Full dataset"
        if len(values) > 1 and values[-2] and values[-1] is not None:
            prev, latest = values[-2:]
            delta = round(100 * (latest - prev) / abs(prev), 1)
            first, second_m = monthly[-2][0], monthly[-1][0]
            pat = "%b" if first.year == second_m.year else "%b %y"
            comparison = second_m.strftime(pat) + " vs " + first.strftime(pat)
        result.append(
            {
                "label": label,
                "value": fmt(calc(df), money(c, s["currency"])),
                "series": values,
                "delta": delta,
                "comparison": comparison,
            }
        )
    return result


def analysis(s):
    df, selection = filtered(s)
    m, g, dt = s["measure"], s["group"], s["dt"]
    unit = money(m, s["currency"])
    trend = trend_table(df, m, dt, s["grain"])
    groups = breakdown(df, m, g)
    notes = findings(df, m, g, trend, groups, unit)
    return df, selection, trend, groups, notes


def insight_source(sql):
    if sql.startswith("-- Local fallback"):
        return "Local fallback"
    if sql.startswith("-- Gemini plan"):
        return "Gemini"
    if sql.startswith("Pandas"):
        return "Data quality"
    return "Local engine"


def result_data(entry, currency):
    q, frame, sql, params = entry
    return dict(
        question=q,
        **table(frame),
        sql=sql,
        params=params,
        source=insight_source(sql),
        currency=money(frame.columns[-1], currency),
    )


def payload(s, has_key):
    df, selection, trend, groups, notes = analysis(s)
    m, g, dt = s["measure"], s["group"], s["dt"]
    m0, g0, _ = defaults(s["raw"])
    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())
    stats = quality(df)
    stats["Type"] = stats["Type"].map(
        lambda x: (
            "Date"
            if "datetime" in x
            else "Number"
            if "float" in x or "int" in x
            else "Text"
        )
    )
    numeric = stats.select_dtypes(include="number").columns
    stats[numeric] = stats[numeric].round(2)
    if s["sample"]:
        ideas = ["Top 5 products by profit", "Revenue by city", "Monthly sales trend"]
    else:
        ideas = [
            f"{m0} by {g0}" if m0 and g0 else "How many rows?",
            f"Monthly {m0} trend" if m0 and dt else "Missing values",
            f"Average {m0}" if m0 else "Duplicate rows",
        ]
    cols = {}
    # Formatted dates for display only. Calculations use the original DataFrame.
    for c in df.select_dtypes(include="datetime"):
        cols[c] = df[c].dt.strftime("%Y-%m-%d")
    view = df.copy(deep=False) if cols else df
    for name, values in cols.items():
        view[name] = values
    fields_public = (
        "name",
        "sample",
        "nums",
        "cats",
        "dt",
        "opts",
        "gemini",
        "currency",
        "measure",
        "group",
        "grain",
        "limits",
        "filters",
        "summary",
    )
    # Percentages represent all non-null grouping values, even for a top-10 slice.
    base = df[df[g].notna()] if g else df
    total = base[m].sum(min_count=1) if m else len(base)
    if pd.isna(total):
        total = 0
    nonnegative = not (m and g and (base.groupby(g, observed=True)[m].sum() < 0).any())
    return dict(
        **{k: s[k] for k in fields_public},
        history=[result_data(entry, s["currency"]) for entry in s["history"]],
        projection=s["projection"],
        forecastUnit=money((s["projection"] or {}).get("measure"), s["currency"]),
        hasKey=bool(has_key),
        n=len(df),
        allRows=len(s["raw"]),
        columns=len(df.columns),
        selection=selection,
        notes=notes,
        cards=cards(df, s),
        missing=missing,
        dupes=duplicates,
        quality=table(stats),
        sheet=table(view),
        ideas=ideas,
        unit=money(m, s["currency"]),
        trend=rows(trend) if trend is not None else [],
        groups=rows(groups) if groups is not None else [],
        groupTotal=float(total),
        ring=bool(total > 0 and nonnegative),
        distribution=[float(x) for x in df[m].dropna()]
        if m and not g and not dt
        else [],
    )


def file_result(name, body, mime):
    return {"name": name, "b64": base64.b64encode(body).decode("ascii"), "type": mime}


def project(s, df, measure):
    if measure is not None and measure not in s["nums"]:
        raise ValueError("Choose a numeric measure.")
    try:
        return {"measure": measure, **weekly_forecast(df, s["dt"], measure)}
    except ValueError as exc:
        return {"measure": measure, "error": str(exc)}


def dispatch(s, request, key, model):
    action = request["action"]
    df, _ = filtered(s)
    if action == "ask":
        q = request["question"].strip()
        if re.search(r"\b(forecast|predict|projection|predictions?)\b", q, re.I):
            raise ValueError(
                "Open Forecast to estimate the next four weeks. Select the measure there and use Filters to narrow the data."
            )
        result, sql, params = answer(df, q, key if s["gemini"] else None, model)
        s["history"] = [(q, result, sql, params)] + s["history"][:14]
    elif action == "forecast":
        metric = request.get("measure") or s["measure"] or next(iter(s["nums"]), None)
        s["projection"] = project(s, df, metric)
    elif action == "clear":
        s["history"] = []
    elif action == "settings":
        if request["currency"] not in CURRENCIES:
            raise ValueError("Invalid currency.")
        ai = bool(request["gemini"] and key)
        if (s["gemini"], s["currency"]) != (ai, request["currency"]):
            s.update(gemini=ai, currency=request["currency"], history=[], summary=None)
    elif action == "filters":
        f = request["filters"]
        if not f["values"]:
            f["col"] = ""
        selected, _ = filtered(s, f)
        if f != s["filters"]:
            if s["projection"] is not None:
                s["projection"] = project(s, selected, s["projection"]["measure"])
            s.update(filters=f, history=[], summary=None)
    elif action == "chart":
        k = request["key"]
        options = {"measure": [None, *s["nums"]], "grain": GRAINS, "group": s["cats"]}
        if k not in options or request["value"] not in options[k]:
            raise ValueError("Invalid chart option.")
        s[k] = request["value"]
        s["summary"] = None
    elif action == "summarize":
        if not s["gemini"] or not key:
            raise ValueError("Enable Gemini in settings first.")
        s["summary"] = summarize(analysis(s)[4], key, model)
    elif action in ("upload", "sample"):
        if action == "sample":
            next_data = prepare("retail_sales.csv", SAMPLE, True, s["gemini"])
        else:
            if len(request["data"]) > 11_200_000:
                raise ValueError("Choose a file under 8 MB.")
            raw = base64.b64decode(request["data"], validate=True)
            name = Path(request["name"]).name[:300]
            next_data = prepare(name, raw, False, s["gemini"])
        s.clear()
        s.update(next_data)
    elif action == "download":
        kind = request["type"]
        if kind == "report":
            return file_result("DataTalk-report.html", export_report(s), "text/html")
        if kind == "sample":
            return file_result("retail_sales.csv", SAMPLE, "text/csv")
        if kind in ("forecast", "validation"):
            p = s["projection"]
            if not p or "error" in p:
                raise ValueError("Choose a valid forecast first.")
            if kind == "forecast":
                data = forecast_frame(p, p["measure"])
            else:
                data = pd.DataFrame(
                    p["validation"],
                    columns=["Week ending", "Actual", "Ridge estimate", "4-week mean"],
                )
                data.insert(1, "Measure", p["measure"])
                data = data.round(2)
            return file_result("DataTalk-" + kind + ".csv", safe_csv(data), "text/csv")
        if kind == "result":
            df = s["history"][int(request["index"])][1]
        elif kind != "data":
            raise ValueError("Invalid download.")
        return file_result("DataTalk-" + kind + ".csv", safe_csv(df), "text/csv")
    else:
        raise ValueError("Unknown action.")
    return None


def export_report(s):
    df, select, trend, groups, lines = analysis(s)
    m, g = s["measure"] or "Row count", s["group"]
    if s["summary"]:
        lines = lines + ["Gemini summary (verify before sharing) · " + s["summary"]]
    tables = [
        (m + " over time", trend),
        (m + " by " + str(g), groups),
        ("Column quality", quality(df)),
    ]
    if s["history"]:
        tables.insert(0, (s["history"][0][0], s["history"][0][1]))
    p = s["projection"]
    if p and "future" in p:
        metric = p["measure"]
        unit = money(metric, s["currency"])
        lines += [
            f"The {metric} forecast uses {p['weeks']} weeks through {p['history'][-1][0]}. "
            f"On {len(p['validation'])} held-out weeks, mean absolute error was {fmt(p['mae'][0], unit)} "
            f"for ridge regression and {fmt(p['mae'][1], unit)} for the four-week mean. "
            f"{p['missingDays']} dates had no rows and contributed zero. Future values are estimates."
        ]
        tables.insert(0, ("Four-week forecast", forecast_frame(p, metric)))
    body = report(
        s["name"],
        select,
        [(d["label"], d["value"]) for d in cards(df, s)],
        lines,
        tables,
    ).decode()
    style = """<style>body{font-family:system-ui,sans-serif;color:#14283b}body>b{color:#007a6b}
    section div{background:#edf8f6;border:1px solid #ceeae4}
    th{background:#ecf3f6}td,th{word-break:break-word}table{table-layout:fixed}
    @media print{body{font-size:13px}table{font-size:11px}}</style>"""
    return body.replace("</style>", "</style>" + style, 1).encode()


CSS = r"""
:host {
  display: block;
  width: 100%;
}
* {
  box-sizing: border-box;
}
#dt {
  --bg: #090e17;
  --bar: #0c111c;
  --card: #101823;
  --sub: #151f2e;
  --line: #243040;
  --hair: #1c2837;
  --ink: #f3f6fd;
  --soft: #a5b3c8;
  --muted: #8c9ab2;
  --focus: #58efcf;
  --primary: #61efd2;
  --main: #5aebce;
  --shade: #102d2b;
  --positive: #5de6b3;
  --negative: #ff8a96;
  --lav: #ab96fd;
  --azure: #70acff;
  --peach: #ffb480;
  --rose: #f47faa;
  --steel: #65758e;
  color-scheme: dark;
  min-height: 100dvh;
  color: var(--ink);
  background: var(--bg);
  font:
    15px/1.45 DTInter,
    Inter,
    -apple-system,
    BlinkMacSystemFont,
    Arial,
    sans-serif;
  letter-spacing: -0.015em;
}
#dt.light {
  color-scheme: light;
  --bg: #f3f6fa;
  --bar: #fff;
  --card: white;
  --sub: #f3f6fa;
  --ink: #112031;
  --line: #dce3ec;
  --hair: #e7ebf2;
  --soft: #4f6176;
  --muted: #586b81;
  --focus: #007568;
  --main: #0aa78c;
  --shade: #daf7ee;
  --positive: #0c7960;
  --negative: #b83651;
  --lav: #8460ea;
  --azure: #4c8af1;
  --peach: #f69c54;
  --rose: #dc658e;
  --steel: #93a3be;
}
h1,
h2,
h3,
p,
figure,
form,
ul {
  margin: 0;
}
h1 {
  font-size: clamp(30px, 2.6vw, 38px);
  letter-spacing: -0.055em;
  line-height: 1.2;
  font-weight: 640;
}
h2 {
  font-size: 18px;
  line-height: 1.3;
  letter-spacing: -0.035em;
  font-weight: 610;
}
h3 {
  font-size: 15px;
  font-weight: 560;
}
.row,
.split,
.brand,
nav,
button,
.button,
.file,
.suggest,
.tag,
.delta,
.navline,
.extras,
.mini-title,
.pill {
  display: flex;
  align-items: center;
}
.row {
  gap: 10px;
}
.split {
  justify-content: space-between;
  gap: 12px;
}
.wrap {
  flex-wrap: wrap;
}
.grow {
  flex: 1;
  min-width: 0;
}
.cut {
  min-width: 0;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.stack {
  display: grid;
  gap: 16px;
  min-width: 0;
}
.inner {
  width: min(91%, 1376px);
  margin-inline: auto;
}
small,
.small {
  font-size: 13px;
  color: var(--muted);
  line-height: 1.55;
}
svg {
  display: block;
  flex-shrink: 0;
}
.icon {
  width: 18px;
  height: 18px;
  stroke-width: 1.75;
  stroke: currentColor;
  fill: none;
  stroke-linejoin: round;
  stroke-linecap: round;
}
button,
.button,
select,
input {
  border: 0;
  color: inherit;
  background: transparent;
  font: inherit;
  letter-spacing: inherit;
}
button,
.button,
select {
  font-size: 14px;
  font-weight: 510;
  cursor: pointer;
  border-radius: 10px;
  transition:
    background 0.15s,
    color 0.15s,
    border-color 0.15s,
    transform 0.15s;
  height: 41px;
  border: 1px solid var(--line);
  background: var(--card);
}
button,
.button {
  padding: 0 16px;
  justify-content: center;
  gap: 9px;
  white-space: nowrap;
  flex: none;
}
button:hover,
.button:hover,
select:hover {
  color: var(--ink);
  background: var(--sub);
  border-color: var(--steel);
}
button:active {
  transform: scale(0.98);
}
button:disabled {
  cursor: default;
  opacity: 0.52;
}
button:focus-visible,
input:focus-visible,
select:focus-visible,
.button:focus-visible,
summary:focus-visible {
  outline: 2px solid var(--focus);
  outline-offset: 3px;
}
button.primary,
.primary {
  color: #05241e;
  background: var(--primary);
  font-weight: 625;
  border-color: transparent;
}
.primary:hover,
button.primary:hover {
  background: #93ffe3;
  color: #01241c;
  box-shadow: 0 3px 18px #3ff9c519;
}
button.bare,
nav button {
  background: none;
  border-color: transparent;
  color: var(--soft);
  padding-inline: 0;
}
button.bare:hover,
nav button:hover {
  color: var(--focus);
}
button.square {
  width: 36px;
  height: 36px;
  padding: 0;
  border: 0;
  color: var(--soft);
  background: none;
}
button.square:hover {
  color: var(--ink);
  background: var(--sub);
}
button.square svg {
  width: 20px;
  height: 20px;
}
input,
select {
  border: 1px solid var(--line);
  background: var(--sub);
  padding: 0 12px;
  height: 43px;
  min-width: 0;
  border-radius: 9px;
  font-size: 15px;
}
select {
  appearance: none;
  background-image: url("data:image/svg+xml,%3Csvg width='15' height='15' viewBox='0 0 24 24' xmlns='http://www.w3.org/2000/svg'%3E%3Cpath d='m6 9 6 6 6-6' stroke='%238998ae' stroke-width='2' stroke-linecap='round' fill='none'/%3E%3C/svg%3E");
  background-repeat: no-repeat;
  background-position: right 9px center;
  padding: 0 30px 0 12px;
  max-width: 100%;
}
input::placeholder {
  color: var(--muted);
}
header {
  border-bottom: 1px solid var(--hair);
  background: var(--bar);
}
.navline {
  height: 74px;
  gap: clamp(34px, 5vw, 84px);
}
.brand {
  gap: 10px;
  font-size: 24px;
  letter-spacing: -0.055em;
  font-weight: 710;
  cursor: pointer;
  padding: 0;
  border: 0;
  background: none;
}
.brand:hover {
  background: none;
}
.brand svg {
  width: 36px;
  height: 36px;
}
nav {
  height: 100%;
  gap: 29px;
}
nav button {
  height: 100%;
  position: relative;
  font-weight: 515;
  gap: 8px;
}
nav button:hover { background: none; border-color: transparent; color: var(--focus); }
nav button.active {
  color: var(--focus);
  font-weight: 575;
}
nav button.active::after {
  content: "";
  position: absolute;
  height: 2.5px;
  bottom: -1px;
  left: 0;
  right: 0;
  background: var(--focus);
  border-radius: 3px;
  box-shadow: 0 -4px 18px #4df2d458;
}
.extras {
  margin-left: auto;
  gap: 11px;
}
.extras .square + .square {
  margin-left: -10px;
}
.rule {
  height: 22px;
  border-right: 1px solid var(--line);
  margin: 0 6px 0 1px;
}
main {
  padding: 32px 0 16px;
  display: grid;
  gap: 20px;
}
main > * {
  min-width: 0;
}
.file {
  margin-top: 9px;
  gap: 8px;
  color: var(--muted);
  font-size: 14px;
  flex-wrap: wrap;
}
.file .icon {
  color: var(--positive);
  width: 16px;
  height: 16px;
}
.file .cut {
  color: var(--soft);
  max-width: 34vw;
}
.pill {
  font-size: 12px;
  font-weight: 540;
  background: var(--sub);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 2px 8px;
  letter-spacing: 0.005em;
  gap: 5px;
  color: var(--soft);
}
.file .pill {
  margin-left: 3px;
  color: var(--lav);
  background: color-mix(in srgb, var(--lav) 9%, transparent);
  border-color: color-mix(in srgb, var(--lav) 18%, transparent);
}
.file i {
  height: 3px;
  width: 3px;
  background: var(--steel);
  border-radius: 50%;
  margin: 0 2px;
}
.pagehead {
  flex-wrap: wrap;
  margin-bottom: 3px;
}
.pagehead button {
  height: 39px;
  font-size: 14px;
  background: var(--card);
  font-weight: 470;
  padding: 0 13px;
}
.pagehead button svg {
  color: var(--soft);
}
.pagehead button:hover {
  border-color: var(--muted);
}
.pagehead .chosen {
  background: var(--shade);
  color: var(--focus);
}
.hero {
  border-radius: 20px;
  position: relative;
  isolation: isolate;
  padding: 22px 26px;
  overflow: hidden;
  border: 1px solid #29464f;
  background:
    radial-gradient(ellipse at 83% 110%, #132855 0, transparent 46%),
    linear-gradient(114deg, #102329, #0f192a 51%, #0b1724 90%);
  color: #f4f7ff;
  color-scheme: dark;
}
.hero::before {
  position: absolute;
  content: "";
  inset: 0;
  z-index: -1;
  background:
    radial-gradient(ellipse at 80% 40%, #00c7ae19, transparent 45%),
    linear-gradient(100deg, #0a192388 10%, transparent 66%);
}
.hero canvas {
  position: absolute;
  top: 0;
  bottom: 0;
  right: 0;
  width: 63%;
  height: 100%;
  mask-image: linear-gradient(90deg, transparent, #000 31%);
  z-index: -1;
  pointer-events: none;
}
.hero .askbox {
  width: min(64%, 815px);
  display: grid;
  gap: 13px;
}
.hero h2 {
  font-size: 21px;
  font-weight: 580;
  letter-spacing: -0.038em;
}
.hero .twinkle {
  color: #75f6d8;
  width: 24px;
  height: 24px;
  filter: drop-shadow(0 0 8px #39e0df55);
}
.mode {
  border: 1px solid #314555;
  height: 25px;
  padding: 0 9px 0 10px;
  border-radius: 16px;
  font-size: 12px;
  font-weight: 475;
  gap: 6px;
  background: #152737;
  color: #bed0df;
  margin-left: 3px;
}
.mode svg {
  width: 13px;
  height: 13px;
}
.mode:hover,
.suggest button:hover {
  color: white;
  background: #24384b;
  border-color: #56718d;
}
.mode.on {
  color: #80f4d3;
  background: #0c3c38;
  border-color: #275c54;
}
.ask {
  padding: 6px 6px 6px 18px;
  border-radius: 13px;
  background: #09131fdd;
  box-shadow:
    0 2px 3px #0002,
    inset 0 0 14px #020b191a;
  border: 1px solid #355564;
  gap: 12px;
  transition: 0.2s;
}
.ask:focus-within {
  box-shadow: 0 0 0 3px #49e0c71f;
  border-color: #6ceace;
}
.ask input {
  flex: 1;
  border: 0;
  outline: none;
  background: none;
  padding: 0;
  color: white;
  min-width: 0;
  font-size: 16px;
  height: 40px;
}
.ask input::placeholder {
  color: #92a5ba;
}
.ask button {
  height: 40px;
  gap: 11px;
  padding: 0 16px;
  border-radius: 9px;
}
.ask button svg {
  width: 16px;
  height: 16px;
  stroke-width: 2.2;
}
.suggest {
  gap: 9px;
  flex-wrap: wrap;
}
.suggest button {
  font-size: 13px;
  color: #c3d4e3;
  background: #152636d9;
  border: 1px solid #2c4051;
  gap: 7px;
  height: 31px;
  border-radius: 20px;
  font-weight: 440;
  padding: 0 12px;
  max-width: 100%;
}
.suggest svg {
  width: 15px;
  height: 15px;
  color: #8ea9bf;
}
.panel,
.card {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 17px;
  min-width: 0;
}
.light :is(.panel, .card) {
  box-shadow: 0 3px 9px #25385c04;
}
.card {
  position: relative;
  overflow: hidden;
  transition:
    border-color 0.2s,
    transform 0.25s;
  padding: 18px 20px;
  container-type: inline-size;
}
.card:hover {
  border-color: color-mix(in srgb, var(--tint), var(--line) 64%);
  transform: translateY(-2px);
}
.kpis {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 16px;
}
.mini-title {
  gap: 10px;
  color: var(--soft);
  font-size: 14px;
  font-weight: 500;
}
.tile {
  background: color-mix(in srgb, var(--tint) 12%, transparent);
  color: var(--tint);
  display: grid;
  place-items: center;
  width: 32px;
  height: 32px;
  border-radius: 10px;
  flex: none;
}
.tile .icon {
  width: 18px;
  height: 18px;
  stroke-width: 1.9;
}
.num {
  line-height: 1.3;
  font-weight: 615;
  letter-spacing: -0.045em;
  font-size: clamp(22px, 10.8cqw, 31px);
  margin: 13px 0 7px;
  position: relative;
  z-index: 1;
  max-width: 100%;
}
.statline {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 12px;
  color: var(--muted);
}
.delta {
  font-weight: 565;
  font-size: 12px;
  line-height: 1.5;
  gap: 2px;
  color: var(--positive);
  background: color-mix(in srgb, currentColor 10%, transparent);
  border-radius: 6px;
  padding: 1px 6px 1px 4px;
}
.delta svg {
  width: 14px;
  height: 14px;
  stroke-width: 2;
}
.negative {
  color: var(--negative);
}
.spark {
  position: absolute;
  bottom: 24px;
  right: 15px;
  width: 32%;
  height: 54px;
  max-width: 127px;
  overflow: visible;
}
.duo {
  display: grid;
  grid-template-columns: minmax(0, 1.46fr) minmax(0, 1fr);
  gap: 18px;
}
.panel {
  padding: 21px 22px;
}
.panel .heading {
  min-height: 33px;
  margin-bottom: 14px;
  flex-wrap: wrap;
}
.panel .heading select {
  font-size: 13px;
  font-weight: 460;
  height: 33px;
  background-color: var(--sub);
  padding-left: 11px;
  border-radius: 8px;
  max-width: 154px;
  color: var(--soft);
}
.heading .row {
  gap: 8px;
  flex-wrap: wrap;
}
.axis {
  width: 100%;
  height: 248px;
  position: relative;
}
.axis svg {
  overflow: visible;
  outline: none;
  max-width: 100%;
}
.axis svg:focus-visible {
  outline: 1px solid var(--focus);
}
.legend {
  display: grid;
  gap: 13px;
  flex: 1;
  min-width: 0;
}
.legend button {
  background: none;
  height: auto;
  display: grid;
  grid-template-columns: auto 1fr auto;
  gap: 10px;
  font-size: 14px;
  color: var(--soft);
  font-weight: 440;
  min-width: 0;
  padding: 0;
  border: 0;
  text-align: left;
  transition: opacity 0.15s;
}
.legend button:hover {
  color: var(--ink);
}
.legend b {
  color: var(--ink);
  font-weight: 555;
  font-variant-numeric: tabular-nums;
}
.dot {
  height: 9px;
  width: 9px;
  border-radius: 50%;
  background: var(--tint);
  flex: none;
}
.ringrow {
  display: flex;
  align-items: center;
  gap: clamp(16px, 2.1vw, 34px);
  min-height: 248px;
}
.ring {
  width: 45%;
  max-width: 226px;
  min-width: 0;
  position: relative;
  flex-shrink: 0;
}
.ring svg {
  width: 100%;
  height: auto;
  overflow: visible;
  transform: rotate(-90deg);
}
.ring circle {
  transition:
    stroke-width 0.2s,
    opacity 0.2s;
  cursor: pointer;
}
.ring .center {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  pointer-events: none;
  text-align: center;
}
.center span {
  font-weight: 610;
  letter-spacing: -0.04em;
  font-size: clamp(18px, 1.55vw, 26px);
  max-width: 69%;
}
.center small {
  font-size: 13px;
  max-width: 63%;
}
.tip {
  position: absolute;
  pointer-events: none;
  z-index: 3;
  background: #142435f7;
  border: 1px solid #375065;
  color: white;
  border-radius: 10px;
  box-shadow: 0 8px 20px #0002;
  padding: 9px 12px;
  line-height: 1.55;
  font-size: 13px;
}
.tip b {
  display: block;
  font-size: 15px;
  font-weight: 600;
}
.tip:empty {
  display: none;
}
.fact {
  display: flex;
  align-items: flex-start;
  gap: 11px;
  font-size: 14px;
  line-height: 1.6;
  color: var(--soft);
  overflow-wrap: anywhere;
}
.fact .icon {
  color: var(--focus);
  margin-top: 2px;
}
.inside {
  border-top: 1px solid var(--line);
  padding-top: 14px;
}
.health {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 12px;
}
.health > div {
  padding: 13px 16px;
  border-radius: 11px;
  background: var(--sub);
}
.health strong {
  display: block;
  font-size: 23px;
  letter-spacing: -0.03em;
}
footer {
  padding: 2px 0 16px;
  flex-wrap: wrap;
}
footer button {
  height: 26px;
  font-size: 13px;
}
.dialog {
  position: fixed;
  inset: 0;
  z-index: 9999;
  display: grid;
  place-items: center;
  background: #01050dc2;
  backdrop-filter: blur(6px);
  padding: 16px;
  overflow: auto;
  overscroll-behavior: contain;
}
.dialog section {
  width: min(100%, 540px);
  max-height: 88dvh;
  position: relative;
  overflow: auto;
  box-shadow: 0 20px 90px #0005;
  border: 1px solid var(--line);
  border-radius: 20px;
  background: var(--card);
  padding: 22px 24px 25px;
  animation: enter 0.22s ease-out;
  display: grid;
  gap: 18px;
}
.dialog .widebox {
  width: min(100%, 790px);
}
.dialog h2 {
  font-size: 22px;
}
.dialog p,
.secondary {
  color: var(--soft);
  font-size: 14px;
  line-height: 1.65;
  overflow-wrap: anywhere;
}
.dialog .row > * {
  min-width: 0;
}
.dialog label,
.formlabel {
  display: grid;
  min-width: 0;
  font-size: 14px;
  gap: 7px;
  font-weight: 520;
}
.dialog label.inline {
  display: flex;
  align-items: center;
  gap: 10px;
}
.dialog label input,
.dialog label select {
  width: 100%;
  font-weight: 420;
}
.dialog input[type="checkbox"] {
  width: 17px;
  height: 17px;
  accent-color: var(--main);
  margin: 0;
}
.drop {
  display: grid !important;
  cursor: pointer;
  text-align: center;
  place-items: center;
  padding: 28px 12px;
  border-radius: 14px;
  background: var(--shade);
  border: 1px dashed var(--main);
  color: var(--focus);
}
.drop:hover,
.drop.over {
  border-color: var(--focus);
  filter: brightness(1.12);
}
.drop .icon {
  width: 32px;
  height: 32px;
  margin-bottom: 6px;
}
input[type="file"] {
  display: none;
}
.choices {
  max-height: 175px;
  overflow: auto;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
  padding: 13px;
  border-radius: 10px;
  border: 1px solid var(--line);
}
.choices label {
  cursor: pointer;
  overflow-wrap: anywhere;
}
.choices input {
  flex-shrink: 0;
}
.answer {
  font-size: clamp(24px, 2.2vw, 33px);
  color: var(--focus);
  font-weight: 610;
  letter-spacing: -0.04em;
  overflow-wrap: anywhere;
}
.query-text {
  font-size: 17px;
  font-weight: 550;
  overflow-wrap: anywhere;
}
details {
  border: 1px solid var(--line);
  border-radius: 11px;
  padding: 12px 15px;
  min-width: 0;
  color: var(--soft);
  font-size: 14px;
}
summary {
  cursor: pointer;
}
pre {
  font:
    13px/1.65 ui-monospace,
    monospace;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  margin-block: 10px 0;
  color: var(--ink);
}
.logrow {
  white-space: normal;
  min-height: 60px;
  height: auto;
  padding: 15px;
  justify-content: flex-start;
  gap: 13px;
  text-align: left;
}
.logrow b {
  display: block;
  font-size: 15px;
  font-weight: 560;
  margin-bottom: 4px;
  overflow-wrap: anywhere;
}
.tablebox {
  overflow: auto;
  border-radius: 11px;
  max-height: 480px;
  border: 1px solid var(--hair);
}
table {
  border-collapse: collapse;
  width: 100%;
  text-align: left;
  font-size: 14px;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
th,
td {
  padding: 12px 15px;
  border-bottom: 1px solid var(--hair);
  max-width: 340px;
  overflow: hidden;
  text-overflow: ellipsis;
}
th {
  position: sticky;
  top: 0;
  background: var(--sub);
  color: var(--ink);
  font-weight: 540;
}
td {
  color: var(--soft);
}
tbody tr:hover {
  background: var(--sub);
}
.dialog .tablebox {
  max-height: 230px;
}
.error {
  color: var(--negative);
  font-size: 14px;
}
.error:empty {
  display: none;
}
.empty {
  text-align: center;
  padding: 44px 16px;
  display: grid;
  justify-items: center;
  gap: 16px;
}
.blank {
  display: grid;
  place-items: center;
  color: var(--muted);
}
.busy::before {
  content: "";
  display: inline-block;
  width: 15px;
  height: 15px;
  border: 2px solid currentColor;
  border-top-color: transparent;
  border-radius: 50%;
  animation: load 0.7s linear infinite;
}
.notice {
  position: fixed;
  left: 50%;
  transform: translateX(-50%);
  bottom: 22px;
  background: var(--sub);
  color: var(--ink);
  padding: 11px 20px;
  border: 1px solid var(--line);
  z-index: 99999;
  box-shadow: 0 8px 36px #0003;
  font-size: 14px;
  border-radius: 12px;
  max-width: 90%;
}
@keyframes load {
  to {
    transform: rotate(360deg);
  }
}
@keyframes enter {
  from {
    opacity: 0.2;
    transform: translateY(5px);
  }
}
@media (min-width: 1700px) {
  .duo {
    grid-template-columns: minmax(0, 1.52fr) minmax(0, 1fr);
  }
}
@media (max-width: 1250px) {
  .inner {
    width: 94%;
  }
  .navline {
    gap: 36px;
  }
  nav {
    gap: 19px;
  }
  .extras {
    gap: 8px;
  }
  .card {
    padding-inline: 16px;
  }
  .panel {
    padding: 18px;
  }
  .duo {
    grid-template-columns: minmax(0, 1.24fr) minmax(0, 1fr);
    gap: 14px;
  }
  .hero .askbox {
    width: 70%;
  }
  .legend button {
    font-size: 13px;
    gap: 7px;
  }
  .ringrow {
    gap: 16px;
  }
  .spark {
    width: 28%;
    right: 13px;
  }
  .kpis {
    gap: 12px;
  }
  .statline {
    font-size: 11px;
  }
}
@media (max-width: 1050px) {
  .navline {
    gap: 22px;
  }
  .brand {
    font-size: 21px;
  }
  .brand svg {
    width: 32px;
  }
  nav {
    gap: 14px;
  }
  .extras .wide {
    display: none;
  }
  .extras button {
    padding-inline: 10px;
  }
  .extras button.square {
    padding: 0;
  }
  .rule {
    margin: 0;
  }
  .duo {
    grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
  }
  .hero .askbox {
    width: 80%;
  }
  .ring {
    width: 42%;
  }
  .num {
    font-size: 22px;
  }
  .spark {
    width: 30%;
    height: 35px;
    right: 10px;
    bottom: 32px;
  }
  .card {
    padding: 13px;
  }
  .mini-title {
    font-size: 13px;
    gap: 6px;
  }
  .tile {
    width: 28px;
    height: 28px;
  }
  .heading h2 {
    font-size: 16px;
  }
  .statline {
    gap: 5px;
  }
  .panel .heading {
    min-height: 0;
  }
  .panel .heading select {
    font-size: 12px;
    max-width: 124px;
  }
  .pagehead {
    margin: 0;
  }
  .kpis {
    gap: 10px;
  }
}
@media (max-width: 910px) {
  .navline {
    height: auto;
    flex-wrap: wrap;
    row-gap: 10px;
    padding-top: 13px;
  }
  nav {
    width: 100%;
    order: 3;
    height: 43px;
    gap: 27px;
  }
  .brand {
    font-size: 23px;
  }
  .hero .askbox {
    width: 100%;
  }
  .hero canvas {
    opacity: 0.64;
  }
  .kpis {
    grid-template-columns: repeat(2, 1fr);
    gap: 13px;
  }
  .card {
    padding: 17px;
  }
  .num {
    font-size: 26px;
  }
  .spark {
    width: 36%;
    height: 46px;
    right: 15px;
    bottom: 21px;
  }
  .duo {
    grid-template-columns: minmax(0, 1fr);
  }
  .ring {
    max-width: 215px;
  }
  .ringrow {
    justify-content: space-around;
    gap: 36px;
  }
  .legend {
    max-width: 330px;
  }
  .legend button {
    font-size: 15px;
  }
  .heading h2 {
    font-size: 18px;
  }
  .pagehead .row {
    gap: 7px;
  }
  .inner {
    width: 92%;
  }
  .panel {
    padding: 20px;
  }
  .statline {
    font-size: 12px;
  }
  .center span {
    font-size: 23px;
  }
  main {
    padding-top: 24px;
    gap: 16px;
  }
}
@media (max-width: 620px) {
  .inner {
    width: 92%;
  }
  .brand {
    font-size: 19px;
    gap: 6px;
  }
  .brand svg {
    width: 29px;
  }
  .extras,
  .navline {
    column-gap: 5px;
  }
  .extras button {
    height: 35px;
    font-size: 13px;
    padding: 0 10px;
    gap: 6px;
  }
  .extras .square {
    width: 32px;
  }
  .extras .square + .square {
    margin-left: -5px;
  }
  .extras .square svg {
    width: 18px;
    height: 18px;
  }
  .extras button.out {
    font-size: 0;
    gap: 0;
    padding: 0 8px;
    background: none;
    border: 0;
  }
  .rule {
    display: none;
  }
  nav {
    gap: 0;
    justify-content: space-between;
  }
  nav button {
    font-size: 14px;
    gap: 7px;
  }
  h1 {
    font-size: 27px;
  }
  .file {
    gap: 6px;
    font-size: 12px;
  }
  .file .cut {
    max-width: 38vw;
  }
  .file .pill {
    font-size: 11px;
    margin: 0;
    padding: 1px 5px;
  }
  .file i {
    margin: 0;
  }
  .pagehead button {
    font-size: 12px;
    height: 34px;
    padding: 0 10px;
    gap: 7px;
  }
  .pagehead button svg {
    width: 15px;
  }
  .hero {
    padding: 16px 13px 14px;
    border-radius: 16px;
  }
  .hero h2 {
    font-size: 18px;
  }
  .hero .askbox {
    gap: 11px;
  }
  .hero canvas {
    width: 88%;
    height: 115%;
    opacity: 0.73;
  }
  .hero .twinkle {
    width: 20px;
    height: 20px;
  }
  .ask {
    padding: 5px 6px 5px 11px;
    gap: 4px;
    background: #09131ff2;
  }
  .ask input {
    font-size: 14px;
    height: 36px;
  }
  .ask button {
    height: 35px;
    padding: 0 11px;
    gap: 6px;
  }
  .suggest {
    flex-wrap: nowrap;
    overflow-x: auto;
    scrollbar-width: none;
    gap: 6px;
    padding: 1px;
  }
  .suggest button {
    font-size: 12px;
    height: 29px;
    padding: 0 9px;
    gap: 5px;
  }
  .kpis {
    gap: 10px;
  }
  .card {
    border-radius: 13px;
    padding: 13px;
  }
  .mini-title {
    font-size: 12px;
    gap: 7px;
  }
  .tile {
    width: 25px;
    height: 25px;
    border-radius: 7px;
  }
  .tile svg.icon {
    width: 15px;
    height: 15px;
  }
  .num {
    font-size: 22px;
    margin: 10px 0 6px;
  }
  .statline {
    font-size: 11px;
  }
  .delta {
    font-size: 11px;
  }
  .spark {
    width: 28%;
    height: 30px;
    right: 10px;
    bottom: 34px;
  }
  .panel {
    padding: 15px;
    border-radius: 14px;
  }
  .heading h2 {
    font-size: 16px;
  }
  .heading .row {
    gap: 5px;
  }
  .panel .heading select {
    padding-left: 7px;
    padding-right: 23px;
    background-position: right 5px center;
    font-size: 12px;
    max-width: 104px;
    height: 30px;
  }
  .axis {
    height: 208px;
  }
  .ringrow {
    gap: 16px;
    min-height: 198px;
  }
  .legend {
    gap: 12px;
  }
  .legend button {
    font-size: 12px;
    gap: 6px;
  }
  .ring {
    width: 42%;
  }
  .center span {
    font-size: 16px;
  }
  .center small {
    font-size: 11px;
  }
  .dialog section {
    padding: 16px;
    gap: 14px;
  }
  .dialog {
    padding: 10px;
  }
  .dialog h2 {
    font-size: 19px;
  }
  .dialog .row.flexcol {
    align-items: stretch;
    flex-direction: column;
  }
  .file .icon {
    width: 14px;
  }
  .pagehead .row {
    flex-wrap: wrap;
  }
  main {
    gap: 14px;
    padding-top: 20px;
  }
  button,
  .button {
    padding-inline: 12px;
  }
  .choices {
    grid-template-columns: 1fr;
  }
  .suggest button:focus-visible {
    outline-offset: -2px;
  }
}
@media (max-width: 500px) {
  .spark {
    display: none;
  }
  .card {
    padding: 12px;
  }
  .num {
    font-size: clamp(18px, 5.25vw, 23px);
  }
  .mode {
    font-size: 11px;
    height: 23px;
  }
  .ask button span {
    display: none;
  }
  .hero .askbox > .row {
    gap: 7px;
  }
  .statline {
    gap: 4px;
  }
  .pagehead .pill {
    display: none;
  }
  .statline .delta {
    padding: 1px 4px;
  }
  .legend button {
    font-size: 12px;
  }
  .heading {
    gap: 8px;
  }
  .heading h2 {
    max-width: 100%;
  }
  .dialog input[type="date"] {
    font-size: 13px;
  }
}
@media (max-width: 365px) {
  .navline .brand {
    font-size: 17px;
  }
  .extras button {
    padding-inline: 6px;
  }
  .extras button.square {
    width: 27px;
  }
  .extras .out {
    padding-inline: 3px !important;
  }
  .mini-title {
    font-size: 11px;
  }
  .card {
    padding: 10px;
  }
  .statline {
    font-size: 10px;
  }
  .statline .delta {
    font-size: 10px;
  }
  .ringrow {
    flex-direction: column;
  }
  .ring {
    width: 65%;
  }
  .legend {
    width: 100%;
  }
}
@media (prefers-reduced-motion: reduce) {
  *,
  *::before,
  *::after {
    transition: none !important;
    animation: none !important;
  }
}
@media (prefers-reduced-motion: no-preference) {
  .hero canvas {
    animation: drift 13s ease-in-out infinite alternate;
    transform-origin: 100% 50%;
  }
  @keyframes drift {
    from {
      transform: scale(1, 1);
    }
    to {
      transform: scale(1.075, 1.08) translateY(2px);
    }
  }
}
@media (max-width: 620px) {
  .suggest {
    mask-image: linear-gradient(90deg, black 89%, transparent);
    padding-right: 16px;
  }
  .suggest button {
    background: #122333fa;
  }
  .hero canvas {
    width: 68%;
    height: 100%;
    opacity: 0.55;
  }
  .ask input {
    font-size: 16px;
  }
  .ask input::placeholder {
    font-size: 14px;
  }
}
@media (max-width: 480px) {
  .hero canvas {
    width: 56%;
    height: 95%;
  }
  .hero .askbox {
    gap: 13px;
  }
  .suggest button {
    background: #122336;
  }
}
#dt.light .file .pill {
  color: #6d4dcc;
}
#dt.light .hero .mode {
  color: #d1e4ef;
}
#dt.light .hero .ask input {
  color: #f9faff;
}
#dt.light button.primary {
  background: #52e3c7;
}
#dt.light .hero .suggest button:hover {
  color: #fff;
}
.dialog .stack:empty {
  display: none;
}
input[type="checkbox"] {
  flex: none;
}
@media (max-width: 450px) {
  .dialog .answer {
    font-size: 22px;
  }
  .dialog section {
    max-height: 85dvh;
  }
  .dialog .row button {
    font-size: 13px;
  }
}

.forecast-layout {
  display: grid;
  grid-template-columns: minmax(0, 1.95fr) minmax(310px, 1fr);
  gap: 18px;
}
.wideforecast,
.forecast-side,
.forecast-table {
  min-width: 0;
}
.wideforecast .heading h2 .icon {
  color: var(--focus);
}
.forecast-mode.row {
  display: inline-flex;
  background: var(--sub);
  padding: 3px;
  gap: 0;
  border-radius: 10px;
  border: 1px solid var(--line);
}
.forecast-mode.row button {
  height: 27px;
  background: none;
  border: none;
  border-radius: 7px;
  padding: 0 12px;
  font-size: 13px;
  color: var(--soft);
}
.forecast-mode.row button[aria-pressed="true"] {
  background: var(--shade);
  color: var(--focus);
}
.forecast-legend {
  display: flex;
  gap: 16px;
  flex-wrap: wrap;
  color: var(--soft);
  font-size: 13px;
  margin: 6px 0 8px;
}
.forecast-legend span {
  display: flex;
  align-items: center;
  gap: 6px;
}
.forecast-legend i {
  display: inline-block;
  height: 9px;
  width: 9px;
  border-radius: 50%;
}
.forecast-side {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 22px;
  background:
    radial-gradient(ellipse at 100% 0%, #9575ed19, transparent 64%), var(--card);
}
.forecast-side .pill {
  margin: 0;
}
.forecast-side .f-total {
  font-size: clamp(28px, 2.6vw, 36px);
  font-weight: 640;
  color: var(--ink);
  letter-spacing: -0.055em;
  margin: 12px 0 4px;
  overflow-wrap: anywhere;
}
.f-score {
  display: grid;
  gap: 14px;
  border-top: 1px solid var(--line);
  padding-top: 19px;
}
.score .split {
  color: var(--soft);
  font-size: 13px;
  margin-bottom: 8px;
}
.score b {
  color: var(--ink);
  font-weight: 610;
}
.score > div:last-child,
.score i {
  display: block;
  height: 6px;
  border-radius: 5px;
  background: var(--line);
}
#forecastchart {
  height: 246px;
  margin: 12px 0 10px;
}
#forecastchart .tip b {
  font-size: 12px;
}
.f-detail {
  padding: 14px;
  color: var(--soft);
  font-size: 14px;
}
.forecast-table h2 {
  overflow-wrap: anywhere;
}
@media (max-width: 1150px) {
  .wide {
    display: none;
  }
  .extras .out {
    padding-inline: 11px;
  }
}
@media (max-width: 910px) {
  .forecast-layout {
    grid-template-columns: minmax(0, 1fr);
  }
  .forecast-side {
    display: grid;
    grid-template-columns: 1fr 1fr;
  }
  .f-score {
    border: 0;
    padding: 0;
  }
}
@media (max-width: 640px) {
  .forecast-side {
    display: flex;
  }
  .f-score {
    border-top: 1px solid var(--line);
    padding-top: 16px;
  }
  #forecastchart {
    height: 210px;
  }
}
@media (max-width: 500px) {
  nav button .icon {
    display: none;
  }
  nav button {
    font-size: 13px;
  }
  .forecast-legend {
    font-size: 12px;
    gap: 11px;
  }
  .forecast-mode.row button {
    padding: 0 8px;
  }
  .wideforecast .heading select {
    max-width: 110px;
  }
}

"""

JS = r"""
// All data is passed as values. No uploaded text or model content is executed.
const glyphs = {
  overview: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  dataset:
    "M3 6c0-4 18-4 18 0s-18 4-18 0v12c0 4 18 4 18 0V6M3 12c0 4 18 4 18 0",
  history: "M3 11A9 9 0 1 1 5 18M3 5v6h6M12 7v5l3 2",
  sun: "M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5",
  moon: "M21 14A9 9 0 0 1 10 3a9 9 0 1 0 11 11Z",
  settings:
    "M10 2h4l.7 2.7 2 .9 2.5-1.2 2.2 3.4L19.5 10v4l1.9 2.2-2.2 3.4-2.5-1.2-2 .9L14 22h-4l-.7-2.7-2-.9-2.5 1.2-2.2-3.4L4.5 14v-4L2.6 7.8l2.2-3.4 2.5 1.2 2-.9ZM15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0",
  upload: "M12 16V3M7 8l5-5 5 5M3 15v4q0 2 2 2h14q2 0 2-2v-4",
  export: "M12 3v13m-5-5 5 5 5-5M3 15v4q0 2 2 2h14q2 0 2-2v-4",
  sheet:
    "M5 3q0-1 1-1h8l5 5v14q0 1-1 1H6q-1 0-1-1ZM14 2v6h5M8.5 12h7m-7 4h7M12 12v4",
  calendar:
    "M5 5h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V7q0-2 2-2M3 10h18M8 3v4m8-4v4",
  filter:
    "M3 7h4m5 0h9M3 17h10m5 0h3M12 7a2.5 2.5 0 1 0-5 0 2.5 2.5 0 1 0 5 0M18 17a2.5 2.5 0 1 0-5 0 2.5 2.5 0 1 0 5 0",
  down: "M6 9l6 6 6-6",
  send: "M4 4l17 8-17 8 3-8-3-8Zm3 8h13",
  bars: "M4 19v-7m7 7V4m7 15V8",
  trend: "M3 17l6-6 4 4 8-9m-6 0h6v6",
  pin: "M20 10c0 5-8 12-8 12s-8-7-8-12a8 8 0 1 1 16 0ZM15 10a3 3 0 1 1-6 0 3 3 0 1 1 6 0Z",
  rupee: "M6 4h12M6 9h12M6 4h4c8 0 8 10 0 10H7l8 7",
  wallet:
    "M20 8H5a2 2 0 1 1 0-4h13v4M3 6v12q0 2 2 2h14q2 0 2-2V9q0-1-1-1M21 12h-4a2 2 0 0 0 0 4h4",
  bag: "M5 7h14l2 13q0 1-1 1H4q-1 0-1-1ZM9 10V6a3 3 0 0 1 6 0v4",
  receipt: "M5 3l3 2 4-2 4 2 3-2v18l-3-2-4 2-4-2-3 2ZM9 10h6M9 14h4",
  up: "M5 17 18 4M6 4h12v12",
  fall: "M5 5l13 13M6 18h12V6",
  close: "M6 6l12 12M6 18 18 6",
  next: "m9 6 6 6-6 6",
  prev: "m15 6-6 6 6 6",
  quality: "M4 5l8-3 8 3v7c0 6-8 10-8 10s-8-4-8-10ZM8 12l3 3 5-6",
  check: "m4 12 5 5L20 6",
  clock: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 7v5l3 2",
  bolt: "M13 2 4 14h7l-1 8 10-12h-8Z",
  trash: "M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7",
  copy: "M9 9h12v12H9ZM5 16H3V3h13v2",
  help: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM9 9a3 3 0 1 1 5 2c-1 1-2 1-2 3m0 3h.01",
  eye: "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12Zm13 0a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
  pie: "M10 3a9 9 0 1 0 11 11H10ZM14 2v8h8a9 9 0 0 0-8-8Z",
};
const icon = (k) =>
  k === "star"
    ? '<svg class="twinkle" width="20" height="20" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M10 1Q11.4 11 20 13Q11.4 14.4 10 24Q8.5 14.4 0 13Q8.5 11 10 1M19 0Q19.5 4 24 5Q19.5 5.6 19 10Q18.3 5.6 14 5Q18.3 4.5 19 0"/></svg>'
    : '<svg aria-hidden="true" class="icon" viewBox="0 0 24 24"><path d="' +
      glyphs[k] +
      '"/></svg>';
const logo =
  '<svg aria-hidden="true" viewBox="0 0 40 40"><defs><linearGradient id="brand" x1="0" y1="0" x2="1" y2=".75"><stop stop-color="#a0ffe3"/><stop offset="1" stop-color="#24d8bd"/></linearGradient></defs><path fill="url(#brand)" d="M1 16Q1 2 15 2H25Q39 2 39 16V22Q39 35 25 35H16L6 40V32Q1 29 1 22Z"/><path d="M10 21v-5m6.6 11V10m6.7 14V13M30 21v-5" stroke="#082628" stroke-linecap="round" stroke-width="3.6"/></svg>';
const h = (v) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const n = (v) =>
  v == null
    ? "—"
    : Number(v).toLocaleString("en-IN", { maximumFractionDigits: 2 });
const money = (x, u = "") =>
  x == null ? "—" : (x < 0 ? "−" : "") + h(u) + n(Math.abs(x));
function compact(x, u = "", dec = 1) {
  const v = Math.abs(x),
    scale = (
      u === "₹"
        ? [
            [1e7, "Cr"],
            [1e5, "L"],
            [1000, "k"],
          ]
        : [
            [1e9, "B"],
            [1e6, "M"],
            [1e3, "k"],
          ]
    ).find(([a]) => v >= a);
  return scale
    ? money(+(x / scale[0]).toFixed(dec), u) + scale[1]
    : money(x, u);
}
const btn = (action, label, glyph, cl = "") =>
  `<button type="button" class="${cl}" data-act="${action}">${glyph ? icon(glyph) : ""}${h(label)}</button>`;
const square = (action, label, glyph) =>
  `<button type="button" class="square" aria-label="${h(label)}" title="${h(label)}" data-act="${action}">${icon(glyph)}</button>`;
const select = (id, label, choices, val) =>
  `<select id="${id}" aria-label="${h(label)}">${choices.map(([v, t]) => `<option value="${h(v)}" ${String(v ?? "") === String(val ?? "") ? "selected" : ""}>${h(t)}</option>`).join("")}</select>`;
const opts = (values) => values.map((v) => [v, v]);
const fullDate = (v) =>
  new Date(v + "T12:00:00").toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
const groupColors = [
  "var(--main)",
  "var(--lav)",
  "var(--azure)",
  "var(--peach)",
  "var(--rose)",
  "#65ccdd",
  "var(--steel)",
];
const palette = ["var(--main)", "var(--lav)", "var(--azure)", "var(--peach)"];
// Each fine strand is projected separately. A second family of points floats above it.
function aurora(canvas) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d"),
    box = canvas.getBoundingClientRect();
  const w = box.width,
    H = box.height,
    r = Math.min(devicePixelRatio || 1, 2);
  canvas.width = w * r;
  canvas.height = H * r;
  ctx.scale(r, r);
  const gradient = ctx.createLinearGradient(0, 0, w, H * 0.15);
  [
    [0, "#6198fd"],
    [0.28, "#16b7ff"],
    [0.48, "#56fbe0"],
    [0.65, "#19e9bb"],
    [0.81, "#299ef3"],
    [0.96, "#a47dff"],
    [1, "#977bff"],
  ].forEach(([f, c]) => gradient.addColorStop(f, c));
  const sin = Math.sin,
    cos = Math.cos,
    pi = Math.PI;
  let seed = 931;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  };
  const curve = (x, t) => {
    const u = x * 2 * pi;
    return (
      H *
      (0.55 +
        0.205 * sin(u * 1.65 - 2.4 + t * 0.78) +
        0.12 * sin(u * 2.75 + 1.4 + t * 1.2) +
        0.196 * t * cos(u * 1.53 + 0.4) +
        0.08 * t +
        0.045 * sin(3 * u + 1.4 * t))
    );
  };
  ctx.globalCompositeOperation = "lighter";
  for (let i = 0; i < 490; i++) {
    const x = rand(),
      y = rand(),
      a = rand();
    ctx.fillStyle = gradient;
    ctx.globalAlpha = a * a * 0.54;
    ctx.fillRect(x * w, y * H, 0.6 + a, 0.6 + a);
  }
  function strand(t) {
    ctx.beginPath();
    for (let j = 0; j <= 235; j++) {
      const x = j / 235;
      ctx.lineTo(x * w, curve(x, t));
    }
  }
  ctx.strokeStyle = gradient;
  for (let j = -30; j <= 30; j += 3) {
    ctx.lineWidth = 15;
    ctx.globalAlpha = 0.019;
    strand(j / 30);
    ctx.stroke();
  }
  for (let j = -43; j <= 43; j++) {
    let t = j / 43;
    ctx.lineWidth = j % 6 === 0 ? 0.85 : 0.52;
    ctx.globalAlpha = 0.11 + 0.26 * Math.pow(Math.cos(t * 3.1), 4);
    strand(t);
    ctx.stroke();
  }
  for (let i = 0; i < 15200; i++) {
    const t = rand() * 2 - 1,
      x = rand(),
      a = rand(),
      z = (rand() - 0.5) * Math.pow(rand(), 4) * 56;
    ctx.globalAlpha =
      (0.05 + 0.77 * a * a) * (1 - Math.min(0.7, Math.abs(z) / 30));
    ctx.fillStyle = gradient;
    ctx.fillRect(x * w, curve(x, t) + z, 0.65 + a * 0.97, 0.55 + a * 0.82);
  }
  for (let i = 0; i < 48; i++) {
    const x = rand(),
      y = curve(x, rand() * 2 - 1),
      sz = rand() * 1.25 + 0.55;
    ctx.globalAlpha = 0.9;
    ctx.fillStyle = gradient;
    ctx.beginPath();
    ctx.arc(x * w, y, sz, 0, 2 * pi);
    ctx.fill();
  }
}
function path(pts) {
  if (!pts.length) return "";
  let d = "M" + pts[0];
  for (let i = 1; i < pts.length; i++) {
    const [x, y] = pts[i - 1],
      [u, v] = pts[i],
      r = (u - x) * 0.36;
    const slope1 =
      i === 1
        ? 0
        : (y - pts[i - 2][1]) * (v - y) > 0
          ? (v - pts[i - 2][1]) * 0.13
          : 0;
    const slope2 =
      i === pts.length - 1
        ? 0
        : (pts[i + 1][1] - v) * (v - y) > 0
          ? (pts[i + 1][1] - y) * 0.13
          : 0;
    d += " C" + [x + r, y + slope1] + " " + [u - r, v - slope2] + " " + [u, v];
  }
  return d;
}
function spark(values, i) {
  if (values.length < 2 || values.includes(null)) return "";
  const lo = Math.min(...values),
    high = Math.max(...values);
  let d = path(
    values.map((v, j) => [
      3 + (j * 99) / (values.length - 1),
      42 - ((v - lo) / (high - lo || 1)) * 34,
    ]),
  );
  return `<svg aria-hidden="true" viewBox="0 0 104 56" class="spark" preserveAspectRatio="none"><defs><linearGradient id="sm${i}" x2="0" y2="1"><stop stop-color="var(--tint)" stop-opacity=".29"/><stop offset="1" stop-color="var(--tint)" stop-opacity="0"/></linearGradient></defs><path fill="url(#sm${i})" d="${d}V55H3Z"/><path d="${d}" fill="none" stroke="var(--tint)" stroke-linecap="round" stroke-width="2" vector-effect="non-scaling-stroke"/></svg>`;
}
function kpis(D) {
  return (
    '<div class="kpis">' +
    D.cards
      .map(({ label, value, series, delta, comparison }, i) => {
        const ico = [
          D.currency === "₹" ? "rupee" : "wallet",
          "trend",
          "bag",
          "receipt",
        ][i];
        const b =
          delta == null
            ? ""
            : `<span class="delta ${delta < 0 ? "negative" : ""}">${delta === 0 ? "" : icon(delta < 0 ? "fall" : "up")}${Math.abs(delta).toFixed(1)}%</span>`;
        return `<section class="card" style="--tint:${palette[i]}" title="${h(label)} · ${h(value)}${delta !== null ? " · Change across the last two available months, which may be partial." : ""}"><div class="mini-title"><span class="tile">${icon(ico)}</span><span class="cut">${h(label)}</span></div><div class="num cut">${h(value)}</div><div class="statline">${b}${h(comparison)}</div>${value.length < 12 ? spark(series, i) : ""}</section>`;
      })
      .join("") +
    "</div>"
  );
}
function lineChart(el, series, unit, line = true) {
  if (!el) return;
  let data = series.filter((r) => r[1] != null);
  if (!data.length) {
    el.innerHTML = '<div class="blank">No values to chart</div>';
    return;
  }
  const w = el.clientWidth,
    H = el.clientHeight;
  if (w < 20 || H < 20) return;
  const vals = data.map((r) => r[1]),
    L = w < 460 ? 48 : 60,
    R = 16,
    T = 18,
    B = H - 32;
  const min = Math.min(...vals, 0),
    max = Math.max(...vals, 0),
    span = max - min || 1;
  const unitStep = 10 ** Math.floor(Math.log10(span / 4));
  const step = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]
    .map((v) => v * unitStep)
    .find((v) => v >= span / 4);
  const bottom = Math.floor(min / step) * step,
    top = Math.ceil(max / step) * step || (!bottom ? 1 : 0);
  const y = (v) => B - ((B - T) * (v - bottom)) / (top - bottom);
  const width = w - L - R,
    dx = width / Math.max(1, data.length - (line ? 1 : 0));
  const pts = data.map(([k, v], i) => [
    data.length === 1 ? L + width / 2 : L + (line ? i : i + 0.5) * dx,
    y(v),
  ]);
  let grid = "";
  for (let j = 0; j <= Math.round((top - bottom) / step) && j < 12; j++) {
    const v = bottom + j * step;
    grid += `<line x1="${L}" x2="${w - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)" stroke-dasharray="${v ? "4 5" : "0"}"/><text x="${L - 10}" y="${y(v) + 4}" text-anchor="end">${compact(v, unit)}</text>`;
  }
  const labels = data.map(([a]) => {
    const k = String(a);
    if (/^\d{4}-\d\d(-\d\d)?$/.test(k))
      return new Date(
        (k.length === 7 ? k + "-01" : k) + "T12:00:00",
      ).toLocaleDateString("en-GB", {
        month: "short",
        day: k.length > 7 ? "numeric" : undefined,
        year:
          String(data[0][0]).slice(0, 4) !== String(data.at(-1)[0]).slice(0, 4)
            ? "2-digit"
            : undefined,
      });
    return k.length > 11 ? k.slice(0, 9) + "…" : k;
  });
  const gap = labels.some((t) => t.length > 6)
    ? 76
    : labels.some((t) => t.length > 4)
      ? 59
      : 36;
  const stride = Math.ceil(data.length / Math.max(2, Math.floor(width / gap)));
  labels.forEach((label, i) => {
    if (
      i % stride === 0 ||
      (i === labels.length - 1 && dx * (i % stride) > gap)
    ) {
      grid += `<text x="${pts[i][0]}" y="${H - 5}" text-anchor="${i === labels.length - 1 && label.length > 4 ? "end" : "middle"}">${h(label)}</text>`;
    }
  });
  const last = pts.at(-1),
    id = el.id + "fill",
    d = path(pts);
  const lineSvg = `<defs><linearGradient id="${id}" x2="0" y2="1"><stop stop-color="var(--main)" stop-opacity=".3"/><stop offset="1" stop-color="var(--main)" stop-opacity=".005"/></linearGradient></defs>
 <path d="${d} L${last[0]},${y(0)} L${pts[0][0]},${y(0)}Z" fill="url(#${id})"/>
 <path d="${d}" fill="none" stroke="var(--main)" stroke-width="3" stroke-linecap="round"/>
 <circle cx="${last[0]}" cy="${last[1]}" r="9" fill="var(--main)" opacity=".16"/>
 ${pts.map(([x, v], i) => (i === pts.length - 1 || pts.length < 23 ? `<circle cx="${x}" cy="${v}" r="${i === pts.length - 1 ? 4 : 3}" fill="${i === pts.length - 1 ? "var(--main)" : "var(--card)"}" stroke="var(--main)" stroke-width="2"/>` : "")).join("")}`;
  const bars = () =>
    pts
      .map(
        ([x, v]) =>
          `<rect x="${x - dx * 0.32}" y="${Math.min(v, y(0))}" width="${dx * 0.64}" height="${Math.abs(v - y(0))}" fill="${v > y(0) ? "var(--negative)" : "var(--main)"}" rx="4"/>`,
      )
      .join("");
  el.innerHTML = `<svg role="img" tabindex="0" aria-label="Use left and right arrows to inspect values" width="${w}" height="${H}" style="font:12px DTInter,sans-serif;fill:var(--muted)">${grid}${line ? lineSvg : bars()}<g visibility="hidden" class="pointer"><line y1="${T}" y2="${B}" stroke="var(--soft)" stroke-dasharray="3 3"/><circle r="5" fill="var(--main)" stroke="var(--ink)" stroke-width="2"/></g></svg><div role="status" class="tip"></div>`;
  const pointer = el.querySelector(".pointer"),
    tip = el.querySelector(".tip"),
    svg = el.querySelector("svg");
  let idx = 0;
  const show = (i) => {
    idx = Math.min(data.length - 1, Math.max(0, i));
    const [a, b] = pts[idx];
    pointer.setAttribute("visibility", "visible");
    pointer.setAttribute("transform", "translate(" + a + ",0)");
    pointer.querySelector("circle").setAttribute("cy", b);
    tip.innerHTML =
      h(data[idx][0]) + "<b>" + money(data[idx][1], unit) + "</b>";
    tip.style.left =
      Math.max(
        0,
        Math.min(
          w - tip.offsetWidth,
          a + 16 + tip.offsetWidth > w ? a - 14 - tip.offsetWidth : a + 14,
        ),
      ) + "px";
    tip.style.top = Math.max(0, b - 64) + "px";
  };
  svg.onpointermove = (ev) =>
    show(
      Math.round(
        (ev.clientX - svg.getBoundingClientRect().left - L) / dx -
          (line ? 0 : 0.5),
      ),
    );
  svg.onpointerdown = svg.onpointermove;
  svg.onpointerleave = svg.onblur = () => {
    pointer.setAttribute("visibility", "hidden");
    tip.textContent = "";
  };
  svg.onfocus = () => show(idx);
  svg.onkeydown = (e) => {
    if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
      e.preventDefault();
      show(idx + (e.key === "ArrowLeft" ? -1 : 1));
    }
  };
}
function ring(D) {
  const { groups, unit, groupTotal: total } = D;
  if (!groups.length) return '<div class="blank">No groups to display</div>';
  if (!D.ring) return '<div id="groupbars" class="axis"></div>';
  const list = groups.slice(0, 6);
  const rest = total - list.reduce((a, b) => a + b[1], 0);
  if (rest > 1e-7) list.push(["Other groups", rest]);
  let offset = 0;
  const arcs = list
    .map(([name, v], i) => {
      const part = (100 * v) / total,
        current = offset;
      offset += part;
      const space = part > 99.999 ? 0 : Math.min(0.77, part * 0.15);
      return v
        ? `<circle data-arc="${i}" r="80" cx="100" cy="100" stroke="${groupColors[i]}" stroke-width="28" pathLength="100" stroke-dasharray="${part - space} ${100 - part + space}" stroke-dashoffset="${-current - space / 2}" fill="none"/>`
        : "";
    })
    .join("");
  return `<div class="ringrow"><div class="ring"><svg viewBox="0 0 200 200" aria-label="Share by group">${arcs}</svg><div class="center"><small class="cut">Total</small><span class="cut" title="${money(total, unit)}">${compact(total, unit, 2)}</span></div></div><div class="legend">${list.map(([key, v], i) => `<button type="button" data-arc="${i}" data-name="${h(key)}" data-amount="${compact(v, unit, 2)}" title="${h(key)} · ${money(v, unit)}"><i class="dot" style="--tint:${groupColors[i]}"></i><span class="cut">${h(key)}</span><b>${((v / total) * 100).toFixed(1)}%</b></button>`).join("")}</div></div>`;
}
function table(t, limit = 100) {
  return (
    '<div class="tablebox"><table><thead><tr>' +
    t.headers.map((a) => "<th>" + h(a) + "</th>").join("") +
    "</tr></thead><tbody>" +
    t.rows
      .slice(0, limit)
      .map(
        (r) =>
          "<tr>" +
          r
            .map(
              (v) =>
                '<td title="' +
                h(v) +
                '">' +
                (typeof v === "number" ? n(v) : h(v ?? "—")) +
                "</td>",
            )
            .join("") +
          "</tr>",
      )
      .join("") +
    "</tbody></table></div>"
  );
}
function charts(D) {
  const m = D.measure || "Row count",
    g = D.group;
  const metric = select(
    "measure",
    "Chart measure",
    [...opts(D.nums), ["", "Row count"]],
    D.measure,
  );
  const grain = D.dt
    ? select(
        "grain",
        "Time interval",
        [
          ["Day", "Daily"],
          ["Month", "Monthly"],
          ["Year", "Yearly"],
        ],
        D.grain,
      )
    : "";
  const left = `<section class="panel"><div class="split heading"><h2>${h(m)} ${D.dt ? "over time" : g ? "by " + h(g.toLowerCase()) : "distribution"}</h2><div class="row">${metric}${grain}</div></div><div class="axis" id="trend"></div></section>`;
  const right = g
    ? `<section class="panel"><div class="split heading"><h2>${h(m)} by ${h(g.toLowerCase())}</h2>${select("group", "Group by", opts(D.cats), g)}</div>${ring(D)}</section>`
    : qualityWidget(D);
  return '<div class="duo">' + left + right + "</div>";
}
function qualityWidget(D) {
  const pct = 100 * (1 - D.missing / (D.columns * D.n));
  return `<section class="panel"><div class="split heading"><h2>Data quality</h2>${btn("tab1", "View data", "dataset", "bare")}</div><div class="health"><div><small>Missing cells</small><strong>${n(D.missing)}</strong></div><div><small>Duplicate rows</small><strong>${n(D.dupes)}</strong></div></div><div class="fact" style="margin-top:16px">${icon("quality")}${+pct.toFixed(2)}% of cells are filled across ${D.columns} columns.</div></section>`;
}
function home(D) {
  return `<section class="hero"><canvas id="wave" aria-hidden="true"></canvas><div class="askbox"><div class="row">${icon("star")}<h2>Ask DataTalk</h2><button type="button" data-act="settings" class="mode ${D.gemini ? "on" : ""}" title="Select question engine">${D.gemini ? "Gemini" : "Local engine"}${icon("down")}</button></div>
 <form class="ask row"><input aria-label="Ask about your data" id="question" maxlength="400" placeholder="Ask a question about your data…" autocomplete="off" required><button class="primary" aria-label="Ask"><span>Ask</span>${icon("send")}</button></form>
 <div class="suggest">${D.ideas.map((s, i) => btn("idea" + i, s, ["bars", "pin", "trend"][i])).join("")}</div></div></section>
 ${kpis(D)}${charts(D)}
 <div class="${D.group ? "duo" : ""}"><section class="panel"><div class="split heading"><h2 class="row"><span style="color:var(--focus)">${icon("star")}</span>Key insights</h2>${D.gemini ? btn("summary", "AI summary", "bolt", "bare") : ""}</div>
 <div class="stack">${D.notes.map((s, i) => '<div class="fact">' + icon(["bars", "calendar", "trend", "pie", "quality"][i] || "check") + "<span>" + h(s) + "</span></div>").join("")}
 ${D.summary ? '<div class="inside"><small>Gemini summary · Check figures against the data</small><p class="secondary">' + h(D.summary) + "</p></div>" : ""}</div></section>${D.group ? qualityWidget(D) : ""}</div>`;
}
function outlook(D, ui) {
  const f = D.projection;
  if (!f)
    return '<section class="panel empty"><h2>Preparing the forecast…</h2></section>';
  const field = D.nums.length
    ? select("forecastMetric", "Forecast measure", opts(D.nums), f.measure)
    : "";
  if (f.error)
    return `<section class="panel stack"><div class="split heading"><h2>Check the selected data</h2>${field}</div><p class="secondary">${h(f.error)}</p><div class="row wrap">${btn("filters", "Change filters", "filter", "primary")}${btn("tab1", "View dataset", "dataset")}</div></section>`;
  const unit = D.forecastUnit;
  const sum = f.future.reduce((total, row) => total + row[1], 0);
  const [ridge, base] = f.mae;
  const diff = base > 0 ? (100 * (base - ridge)) / base : 0;
  const sentence =
    Math.abs(ridge - base) < 1e-8
      ? "Both methods had the same average error."
      : base === 0
        ? "The four-week mean matched every test week."
        : `Ridge had ${Math.abs(diff).toFixed(1)}% ${diff > 0 ? "lower" : "higher"} error than the four-week mean.`;
  const toggle = (id, label, focus) =>
    `<button data-act="${id}" aria-pressed="${focus}" class="${focus ? "chosen" : ""}">${label}</button>`;
  const back = ui.backtest;
  const rows = back ? f.validation : f.future;
  const series = rows.map((row) => [
    fullDate(row[0]),
    ...row.slice(1).map((x) => money(x, unit)),
  ]);
  const end = f.history.at(-1)[0];
  const dateLabel = fullDate(end);
  const explanation = back
    ? "Each test predicts four unseen weeks using earlier data only."
    : "The dashed lines show two estimates for the four weeks after " +
      dateLabel +
      ".";
  const point = (label, color) =>
    `<span><i style="background:var(--${color})"></i>${label}</span>`;
  const score = (label, value, other, color) =>
    `<div class="score"><div class="split"><span>${label}</span><b>${money(value, unit)}</b></div><div><i style="width:${(100 * value) / (Math.max(value, other) || 1)}%;background:var(--${color})"></i></div></div>`;
  return `<div class="forecast-layout">
 <section class="panel wideforecast"><div class="split heading"><h2 class="row">${icon("trend")} Weekly totals</h2>
 <div class="row">${field}<div class="row forecast-mode">${toggle("forward", "Outlook", !back)}${toggle("backtest", "Backtest", !!back)}</div></div></div>
 <div class="forecast-legend">${point("Actual", "main")}${point("Ridge", "lav")}${point("4-week mean", "peach")}</div>
 <div id="forecastchart" class="axis"></div>
 <small>${explanation}</small></section>
 <section class="panel forecast-side">
 <div><div class="row"><span class="pill">${back ? "Backtest" : "Ridge estimate"}</span><small>${back ? f.validation.length + " weeks" : "Next 4 weeks"}</small></div>
 <div class="f-total">${money(back ? ridge : sum, unit)}</div>
 <p class="secondary">${back ? "Mean absolute error per week" : "Previous 4 weeks · " + money(f.previous, unit)}</p></div>
 <div class="f-score"><h3>Weekly prediction error</h3>
 ${score("Ridge", ridge, base, "lav")}${score("4-week mean", base, ridge, "peach")}
 <small>${sentence} Based on ${f.validation.length} test weeks. Lower is better.</small></div></section></div>
 <section class="panel stack forecast-table"><div class="split wrap"><h2>${back ? "Historical predictions" : "Four-week forecast"} · ${h(f.measure)}</h2>${btn(back ? "validationCSV" : "forecastCSV", "Download CSV", "export")}</div>
 ${table({ headers: back ? ["Week ending", "Actual", "Ridge estimate", "4-week mean"] : ["Week ending", "Ridge estimate", "4-week mean"], rows: series })}
 <small>${D.sample ? "Synthetic sample. " : ""}Estimates use ${f.weeks} seven-day periods ending on ${h(dateLabel)}. ${f.missingDays ? n(f.missingDays) + " days had no rows and contributed zero. Check those dates for gaps." : ""} Use additive measures only.</small>
 <details><summary>How the forecast works</summary><div class="stack f-detail">
 <p>Ridge regression learns from a time index, the last weekly total and the previous four weeks’ average. It predicts each of the next four weeks separately. The baseline repeats the latest four-week average.</p>
 <p>The backtest fits both methods on earlier weeks and scores the next four weeks. It repeats this process ${f.validation.length / 4} times with more history each time. The bars show the average absolute difference between predictions and actuals.</p>
 <p>Forecasts run locally on the Streamlit server. We use the last 24 to 104 full weeks of the selected rows. An empty week stops the forecast. Promotions, holidays and changes outside the data are unobserved. Treat the results as estimates.</p></div></details></section>`;
}

function drawProjection(el, f, unit, back) {
  if (!el || !f || f.error) return;
  const w = el.clientWidth,
    height = el.clientHeight;
  if (w < 100 || height < 50) return;
  const hist = f.history.slice(-12);
  const pts = back
    ? f.validation
    : [
        ...hist.map(([date, y], i) =>
          i === hist.length - 1 ? [date, y, y, y] : [date, y, null, null],
        ),
        ...f.future.map(([date, y, mean]) => [date, null, y, mean]),
      ];
  const L = w < 450 ? 48 : 62,
    R = w - 15,
    T = 17,
    B = height - 32;
  const x = (i) => L + ((R - L) * i) / (pts.length - 1);
  const vals = pts.flatMap((p) => p.slice(1)).filter((v) => v != null);
  const lo = Math.min(0, ...vals),
    hi = Math.max(0, ...vals);
  const step = (hi - lo || 1) / 4,
    order = 10 ** Math.floor(Math.log10(step));
  const spacing = Math.ceil(step / order) * order;
  const max = Math.ceil(hi / spacing) * spacing || (!lo ? spacing : 0);
  const min = Math.floor(lo / spacing) * spacing;
  const y = (v) => B - ((B - T) * (v - min)) / (max - min);
  const cut = x(hist.length - 1);
  let inner = back
    ? ""
    : `<rect x="${cut}" y="${T}" width="${R - cut}" height="${B - T}" fill="var(--lav)" opacity=".07"/><path d="M${cut} ${T}V${B}" stroke="var(--lav)" opacity=".65" stroke-dasharray="4 5"/>`;
  for (let j = 0; j <= Math.round((max - min) / spacing); j++) {
    const v = min + j * spacing;
    inner += `<path d="M${L} ${y(v)}H${R}" stroke="var(--line)" stroke-dasharray="4 5"/><text text-anchor="end" x="${L - 9}" y="${y(v) + 4}">${compact(v, unit)}</text>`;
  }
  const tickCount = Math.max(2, Math.min(7, Math.floor((R - L) / 72) + 1));
  for (let t = 0; t < tickCount; t++) {
    const i = Math.round((t * (pts.length - 1)) / (tickCount - 1));
    inner += `<text x="${x(i)}" text-anchor="${i === pts.length - 1 ? "end" : "middle"}" y="${height - 7}">${h(fullDate(pts[i][0]).slice(0, -5))}</text>`;
  }
  for (const [j, colour, dash] of [
    [3, "peach", "3 4"],
    [2, "lav", "6 4"],
    [1, "main", ""],
  ]) {
    const groups = [];
    pts.forEach((row, i) => {
      if (row[j] == null) return;
      if (!groups.length || (back && j === 3 && i % 4 === 0)) groups.push([]);
      groups.at(-1).push([x(i), y(row[j])]);
    });
    for (const group of groups) {
      const d = group.map(([a, b]) => a + "," + b).join(" ");
      if (j === 1 && !back)
        inner += `<defs><linearGradient id="futureShade" x2="0" y2="1"><stop stop-color="var(--main)" stop-opacity=".23"/><stop offset="1" stop-color="var(--main)" stop-opacity=".01"/></linearGradient></defs><polygon points="${d} ${group.at(-1)[0]},${y(0)} ${L},${y(0)}" fill="url(#futureShade)"/>`;
      inner += `<polyline points="${d}" stroke="var(--${colour})" fill="none" stroke-width="2.5" stroke-linejoin="round" stroke-dasharray="${dash}"/>`;
      for (const [a, b] of group)
        inner += `<circle cx="${a}" cy="${b}" r="3" fill="var(--card)" stroke="var(--${colour})" stroke-width="2"/>`;
    }
  }
  el.innerHTML = `<svg width="${w}" height="${height}" tabindex="0" role="img" aria-label="Weekly totals. Use left and right arrows to inspect each week." style="font:12px DTInter,sans-serif;fill:var(--muted)">${inner}<path class="inspect" d="M0 ${T} V${B}" stroke="var(--soft)" visibility="hidden"/></svg><div class="tip"></div>`;
  const svg = el.querySelector("svg"),
    line = el.querySelector(".inspect"),
    tip = el.querySelector(".tip");
  let current = back ? 0 : hist.length;
  function show(id) {
    current = Math.max(0, Math.min(pts.length - 1, id));
    line.setAttribute("transform", "translate(" + x(current) + ",0)");
    line.setAttribute("visibility", "visible");
    const row = pts[current];
    tip.innerHTML =
      h(fullDate(row[0])) +
      row
        .slice(1)
        .map((v, i) =>
          v == null || (!back && current === hist.length - 1 && i > 0)
            ? ""
            : "<b>" +
              ["Actual", "Ridge", "4-week mean"][i] +
              " · " +
              money(v, unit) +
              "</b>",
        )
        .join("");
    tip.style.top = "10px";
    tip.style.left =
      Math.max(
        0,
        x(current) +
          (x(current) + tip.offsetWidth + 12 > w ? -tip.offsetWidth - 10 : 10),
      ) + "px";
  }
  svg.onpointerdown = svg.onpointermove = (e) =>
    show(
      Math.round(
        ((e.clientX - svg.getBoundingClientRect().left - L) / (R - L)) *
          (pts.length - 1),
      ),
    );
  svg.onblur = svg.onpointerleave = () => {
    line.setAttribute("visibility", "hidden");
    tip.textContent = "";
  };
  svg.onfocus = () => show(current);
  svg.onkeydown = (e) => {
    if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
      e.preventDefault();
      show(current + (e.key === "ArrowLeft" ? -1 : 1));
    }
  };
}

function pageHeading(D, index) {
  const dates = D.filters.dates;
  return `<section class="split pagehead"><div><h1>${[D.sample ? "Sales overview" : "Data overview", "Dataset", "Question history","Weekly forecast"][index]}</h1>
 <div class="file">${icon("sheet")}<span class="cut" title="${h(D.name)}">${h(D.name)}</span><i></i>${n(D.n)} rows<i></i>${D.columns} columns${D.sample ? '<span class="pill" title="Synthetic sample data">Sample</span>' : ""}</div></div>
 <div class="row">${dates.length ? btn("filters", fullDate(dates[0]) + " – " + fullDate(dates[1]), "calendar") : ""}
 ${btn("filters", "Filters" + (D.filters.values.length || D.filters.drop || dates.join() !== D.limits.dates.join() ? " •" : ""), "filter", D.n !== D.allRows ? "chosen" : "")}</div></section>`;
}
function dataset(D) {
  return `<section class="panel stack"><div class="split wrap"><h2>Data explorer</h2>${btn("csv", "Download CSV", "export")}</div><input type="search" id="search" aria-label="Search all columns" placeholder="Search selected rows…"><div class="stack" id="preview"></div></section>
 <section class="panel stack"><h2>Column statistics</h2><p class="secondary">${n(D.missing)} missing cells · ${n(D.dupes)} duplicates. Numeric calculations exclude blank cells.</p>${table(D.quality)}</section>`;
}
function log(D) {
  return D.history.length
    ? `<section class="panel stack"><div class="split wrap"><h2>Recent questions</h2>${btn("clear", "Clear history", "trash")}</div><p class="secondary">Up to 15 results for the current selection. Changing the dataset, engine, currency or filters clears history.</p>
 ${D.history.map((a, i) => `<button class="logrow" data-act="item${i}">${icon("history")}<div class="grow"><b>${h(a.question)}</b><small>${h(a.source)} · ${a.rows.length} result${a.rows.length === 1 ? "" : "s"}</small></div>${icon("next")}</button>`).join("")}</section>`
    : '<section class="panel empty">' +
        icon("history") +
        '<h2>No questions yet</h2><p class="secondary">Ask about this dataset to start your session history.</p>' +
        btn("tab0", "Ask DataTalk", "star", "primary") +
        "</section>";
}
function navbar(index, light) {
  return `<header><div class="inner navline"><button class="brand" data-act="tab0" aria-label="DataTalk home">${logo}DataTalk</button>
 <nav>${[[0,"Overview","overview"],[3,"Forecast","trend"],[1,"Dataset","dataset"],[2,"History","history"]].map(([i,v,glyph]) => btn("tab" + i, v, glyph, index === i ? "active" : "")).join("")}</nav>
 <div class="extras">${square("theme", light ? "Dark mode" : "Light mode", light ? "moon" : "sun")}${square("settings", "Settings", "settings")}<span class="rule"></span>
 <button class="out" data-act="export" title="Export report" aria-label="Export report">${icon("export")}<span class="wide">Export report</span></button>
 <button class="primary" data-act="upload">${icon("upload")}Upload<span class="wide" style="margin-left:-5px"> file</span></button></div></div></header>`;
}
export default function (component) {
  const { parentElement, data, setTriggerValue } = component,
    D = data.view,
    reply = data.reply;
  const root = parentElement.querySelector("#dt"),
    $ = (s) => root.querySelector(s),
    all = (s) => [...root.querySelectorAll(s)];
  let theme = false;
  try {
    theme = localStorage.getItem("datatalkTheme") === "light";
  } catch {}
  const ui = (root.state ??= {
    tab: 0,
    light: theme,
    page: 0,
    query: "",
    search: "",
    pending: null,
    restore: null,
  });
  let focus;
  const clearDialog = () => {
    $(".dialog")?.remove();
    focus?.focus?.({ preventScroll: true });
  };
  const modal = (title, content, wide = false) => {
    if (!$(".dialog")) focus = parentElement.activeElement;
    $(".dialog")?.remove();
    root.insertAdjacentHTML(
      "beforeend",
      `<div class="dialog"><section role="dialog" aria-modal="true" aria-labelledby="modtitle" class="${wide ? "widebox" : ""}"><div class="split"><h2 id="modtitle">${h(title)}</h2>${square("close", "Close", "close")}</div>${content}<div class="error" role="alert"></div></section></div>`,
    );
    $(".dialog button").focus({ preventScroll: true });
  };
  function notify(text) {
    $(".notice")?.remove();
    const notice = document.createElement("div");
    notice.setAttribute("role", "status");
    notice.className = "notice";
    notice.textContent = text;
    root.append(notice);
    setTimeout(() => notice.remove(), 3500);
  }
  function send(action, payload = {}) {
    if (ui.pending) return;
    const id = Date.now() + "-" + Math.random();
    ui.pending = { action, id };
    root.setAttribute("aria-busy", "true");
    if (action === "ask") {
      $("#question").value = payload.question;
      ui.query = payload.question;
      $(".ask button").innerHTML = "";
      $(".ask button").classList.add("busy");
      $(".ask button").disabled = true;
    } else if(action === "forecast"){
      notify("Checking past predictions…");
    } else if ($(".dialog .primary")) {
      $(".dialog .primary").classList.add("busy");
    } else notify("Working…");
    setTriggerValue("event", { action, id, ...payload });
  }
  function browse() {
    if (!$("#preview")) return;
    const values = ui.search
      ? D.sheet.rows.filter((row) =>
          row.join(" ").toLowerCase().includes(ui.search.toLowerCase()),
        )
      : D.sheet.rows;
    const pages = Math.max(1, Math.ceil(values.length / 20));
    ui.page = Math.max(0, Math.min(ui.page, pages - 1));
    $("#preview").innerHTML =
      table({
        headers: D.sheet.headers,
        rows: values.slice(ui.page * 20, ui.page * 20 + 20),
      }) +
      '<div class="split wrap"><small>' +
      n(values.length) +
      " matching rows · Page " +
      (ui.page + 1) +
      " of " +
      pages +
      '</small><div class="row">' +
      btn("prev", "Previous", "prev") +
      btn("next", "Next", "next") +
      "</div></div>";
    $("[data-act=prev]").disabled = !ui.page;
    $("[data-act=next]").disabled = ui.page >= pages - 1;
  }
  function bindRing() {
    if (!$(".ring")) return;
    const highlight = (index) => {
      const selected = $('.legend [data-arc="' + index + '"]');
      all("[data-arc]").forEach((el) => {
        const active = el.dataset.arc === index;
        el.style.opacity = !selected || active ? "1" : ".45";
        if (el.tagName === "circle")
          el.setAttribute("stroke-width", active ? "34" : "28");
      });
      $(".center small").textContent = selected
        ? selected.dataset.name
        : "Total";
      $(".center span").textContent = selected
        ? selected.dataset.amount
        : compact(D.groupTotal, D.unit, 2);
    };
    all("[data-arc]").forEach((el) => {
      el.onpointerenter = el.onfocus = () => highlight(el.dataset.arc);
      el.onpointerleave = el.onblur = () => highlight(null);
      el.onclick = () => {
        highlight(el.dataset.arc);
        const selected = $('.legend [data-arc="' + el.dataset.arc + '"]');
        notify(selected.title);
      };
    });
  }
  function draw() {
    if ($("#forecastchart")) drawProjection($("#forecastchart"), D.projection, D.forecastUnit, ui.backtest);
    if ($("#trend")) {
      aurora($("#wave"));
      if (D.dt) lineChart($("#trend"), D.trend, D.unit);
      else if (D.group) lineChart($("#trend"), D.groups, D.unit, false);
      else if (D.distribution.length) {
        const v = D.distribution,
          low = Math.min(...v),
          high = Math.max(...v),
          step = (high - low) / 8 || 1;
        const counts = Array(high === low ? 1 : 8).fill(0);
        v.forEach(
          (x) =>
            counts[Math.min(Math.floor((x - low) / step), counts.length - 1)]++,
        );
        lineChart(
          $("#trend"),
          counts.map((a, i) => [compact(low + i * step, D.unit) + "+", a]),
          "",
          false,
        );
      } else $("#trend").textContent = "No chartable values.";
      if ($("#groupbars")) lineChart($("#groupbars"), D.groups, D.unit, false);
    }
    if ($("#resultplot")) {
      const a = D.history[ui.answer];
      lineChart(
        $("#resultplot"),
        a.rows,
        a.currency,
        /^(day|week|month|year|quarter)$/i.test(a.headers[0]),
      );
    }
  }
  function render() {
    root.classList.toggle("light", ui.light);
    root.innerHTML =
      navbar(ui.tab, ui.light) +
      '<main class="inner">' +
      pageHeading(D, ui.tab) +
      [home, dataset, log, outlook][ui.tab](D, ui) +
      '<footer class="split"><small>DataTalk · ' +
      (D.sample ? "Synthetic retail sample" : "Current spreadsheet") +
      " · " +
      (D.gemini ? "Gemini enabled" : "Local engine") +
      "</small>" +
      btn("help", "Help & shortcuts", "help", "bare") +
      "</footer></main>";
    if ($("#question")) $("#question").value = ui.query;
    if ($("#search")) {
      $("#search").value = ui.search;
      browse();
    }
    draw();
    bindRing();
  }
  function showAnswer(i) {
    const item = D.history[i];
    if (!item) return;
    ui.answer = i;
    const { headers, rows, sql, source, params, question, currency } = item;
    const single = rows.length === 1;
    const big = single
      ? (rows[0].length > 1 ? h(rows[0][0]) + " · " : "") +
        money(rows[0].at(-1), currency)
      : "";
    modal(
      "Answer",
      `<div class="split wrap"><div class="query-text">${h(question)}</div><span class="pill">${icon(source === "Gemini" ? "star" : "bolt")}${h(source)}</span></div>
    ${single ? "<div><small>" + h(headers.at(-1)) + '</small><div class="answer">' + big + "</div></div>" : (rows.length <= 40 && headers.length === 2 ? '<div id="resultplot" class="axis"></div>' : "") + table(item)}
    <details><summary>Calculation details</summary><pre>${h(sql)}${params.length ? "\nParameters " + h(JSON.stringify(params)) : ""}</pre><small>Computed on the selected data. Up to 100 groups.</small></details>
    <div class="row wrap">${btn("result", "Download result", "export")}${btn("again", "Ask another", "star", "primary")}</div>`,
      true,
    );
    draw();
  }
  function settings() {
    modal(
      "Settings",
      `<label class="inline"><input type="checkbox" id="gemini" ${D.hasKey ? "" : "disabled"} ${D.gemini ? "checked" : ""}>Use Gemini</label>
  <p>${D.hasKey ? "Gemini receives each question, including values you type, and column names and types. Turn it off for local interpretation." : "Local mode is active. Set GEMINI_API_KEY in .streamlit/secrets.toml and restart DataTalk to enable Gemini."}</p>
  <label>Currency label${select(
    "currency",
    "Currency label",
    [
      ["", "None"],
      ["₹", "INR · ₹"],
      ["$", "USD · $"],
      ["€", "EUR · €"],
      ["£", "GBP · £"],
    ],
    D.currency,
  )}</label>
  <p>Currency changes the display only. Changing the engine or currency resets question history.</p>${btn("settings-save", "Save settings", "check", "primary")}`,
    );
  }
  function filters(reset = false) {
    const f = reset ? D.limits : D.filters,
      [lo, hi] = D.limits.dates;
    const dates = lo
      ? `<div class="row flexcol"><label class="grow">Start date<input type="date" min="${lo}" max="${hi}" id="from" value="${f.dates[0]}"></label><label class="grow">End date<input type="date" min="${lo}" max="${hi}" id="to" value="${f.dates[1]}"></label></div>`
      : "";
    modal(
      "Filters",
      `${dates}
  <label>Filter column${select("field", "Filter column", [["", "All values"], ...opts(Object.keys(D.opts))], f.col)}</label>
  <div id="options"></div>
  <label class="inline"><input type="checkbox" id="drop" ${f.drop ? "checked" : ""}>Remove duplicate rows</label>
  <p>Applies to the dashboard, questions and exports. Changing filters clears session history.</p>
  <div class="split">${btn("reset", "Reset", "history", "bare")}${btn("apply", "Apply filters", "check", "primary")}</div>`,
    );
    const refresh = () => {
      const c = $("#field").value;
      $("#options").innerHTML = c
        ? '<div class="stack"><small>Include values · Leave empty for all</small><div class="choices">' +
          D.opts[c]
            .map(
              (v, i) =>
                `<label class="inline"><input type="checkbox" value="${i}" ${c === f.col && f.values.includes(v) ? "checked" : ""}>${h(v)}</label>`,
            )
            .join("") +
          "</div></div>"
        : "";
    };
    $("#field").onchange = refresh;
    refresh();
  }
  function upload() {
    modal(
      "Upload data",
      `<label tabindex="0" class="drop">${icon("upload")}Drop a file or click to browse<small>CSV or XLSX · 8 MB maximum</small><input type="file" accept=".csv,.xlsx"></label>
  <p>Use a trusted spreadsheet with unique headers and ISO dates. Excel imports the first sheet. Up to 50,000 rows, 80 columns and 750,000 cells.</p>
  <p>Streamlit processes the file on the machine running this app. Changing datasets clears question history.</p>
  <div class="row wrap">${btn("sample", "Open sample", "dataset")}${btn("sample-csv", "Get sample CSV", "export")}</div>`,
    );
    const area = $(".drop");
    function load(file) {
      if (!file) return;
      if (
        !/\.(csv|xlsx)$/i.test(file.name) ||
        file.size > 8 * 1024 ** 2 ||
        file.size === 0
      ) {
        $(".error").textContent = "Choose a nonempty CSV or XLSX under 8 MB.";
        return;
      }
      const reader = new FileReader();
      reader.onload = () =>
        send("upload", { name: file.name, data: reader.result.split(",")[1] });
      reader.onerror = () => notify("Could not read this file.");
      reader.readAsDataURL(file);
      area.classList.add("over");
      $(".error").textContent = "Reading spreadsheet…";
    }
    area.onkeydown = (e) => {
      if (e.key === "Enter") $(".drop input").click();
    };
    area.ondragover = (e) => {
      e.preventDefault();
      area.classList.add("over");
    };
    area.ondragleave = () => area.classList.remove("over");
    area.ondrop = (e) => {
      e.preventDefault();
      area.classList.remove("over");
      load(e.dataTransfer.files[0]);
    };
    $(".drop input").onchange = (e) => load(e.target.files[0]);
  }
  function toTab(i) {
    if(i===3 && !D.projection) return send("forecast");
    ui.tab = i;
    render();
    root.scrollIntoView({ block: "start" });
  }
  function handle(a) {
    if (a.startsWith("tab")) return toTab(+a.slice(3));
    if (a.startsWith("idea"))
      return send("ask", { question: D.ideas[+a.slice(4)] });
    if (a.startsWith("item")) return showAnswer(+a.slice(4));
    const acts = {
      filters,
      reset: () => filters(true),
      apply: () => {
        const col = $("#field").value,
          values = all(".choices input:checked").map(
            (v) => D.opts[col][+v.value],
          );
        send("filters", {
          filters: {
            dates: $("#from") ? [$("#from").value, $("#to").value] : [],
            col,
            values,
            drop: $("#drop").checked,
          },
        });
      },
      upload,
      sample: () => send("sample"),
      forward: () => { ui.backtest = false; render(); },
      backtest: () => { ui.backtest = true; render(); },
      forecastCSV: () => send("download", {type:"forecast"}),
      validationCSV: () => send("download", {type:"validation"}),
      settings,
      "settings-save": () =>
        send("settings", {
          gemini: $("#gemini").checked,
          currency: $("#currency").value,
        }),
      theme: () => {
        ui.light = !ui.light;
        try {
          localStorage.setItem("datatalkTheme", ui.light ? "light" : "dark");
        } catch {}
        render();
      },
      close: clearDialog,
      clear: () =>
        modal(
          "Clear history?",
          "<p>Remove all saved questions from this session?</p>" +
            btn("confirm", "Clear questions", "trash", "primary"),
        ),
      confirm: () => send("clear"),
      again: () => {
        clearDialog();
        ui.query = "";
        toTab(0);
        $("#question").focus();
      },
      export: () =>
        modal(
          "Export report",
          "<p>Save the selection, key figures, findings, latest answer and any completed forecast as a standalone report. Open it in your browser to print to PDF.</p>" +
            btn("report", "Download HTML report", "export", "primary") +
            btn("csv", "Download selected rows", "sheet"),
        ),
      report: () => send("download", { type: "report" }),
      csv: () => send("download", { type: "data" }),
      result: () => send("download", { type: "result", index: ui.answer }),
      "sample-csv": () => send("download", { type: "sample" }),
      prev: () => {
        ui.page--;
        browse();
      },
      next: () => {
        ui.page++;
        browse();
      },
      help: () =>
        modal(
          "Using DataTalk",
          `<p>Start with a question like “Revenue by city” or “Top 5 products by profit”. For the sample, try “Sabse zyada revenue kis shehar se aaya?”</p><p>Choose one numeric column and one group. Use Filters to narrow results. Select a chart field to update the charts and insights. Open Forecast or ask “Forecast revenue” for the next four weeks. Use the Backtest tab to compare predictions to recorded totals. Summary cards always show the default metrics.</p><p>Card changes compare the two latest available months, which may be incomplete. Sparklines show up to 12 monthly points. The composition chart excludes empty group labels.</p><p>Open Calculation details to check the query and whether a local fallback was used. Press / to jump to the question bar. Escape closes a dialog.</p>${btn("settings", "Engine settings", "settings")}`,
        ),
      summary: () =>
        modal(
          "Summarize insights",
          "<p>Send the displayed findings to Gemini, including amounts and group names. Check the generated summary against your figures.</p>" +
            btn("generate", "Send findings to Gemini", "star", "primary"),
        ),
      generate: () => send("summarize"),
    };
    acts[a]?.();
  }
  root.onclick = (ev) => {
    if (ev.target.classList.contains("dialog")) {
      clearDialog();
      return;
    }
    const b = ev.target.closest("[data-act]");
    if (!b) return;
    if (ui.pending && b.dataset.act !== "close") return;
    ev.preventDefault();
    handle(b.dataset.act);
  };
  root.oninput = (ev) => {
    if (ev.target.id === "question") ui.query = ev.target.value;
    if (ev.target.id === "search") {
      ui.search = ev.target.value;
      ui.page = 0;
      browse();
    }
  };
  root.onchange = (ev) => {
    const { id, value } = ev.target;
    if (id === "forecastMetric") return send("forecast", {measure: value});
    if (["measure", "group", "grain"].includes(id))
      send("chart", { key: id, value: value || null });
  };
  root.onsubmit = (ev) => {
    ev.preventDefault();
    if (ev.target.matches(".ask")) {
      const phrase = $("#question").value.trim().toLowerCase();
      const match = phrase.match(/^(?:forecast|predict) (revenue|sales|profit|units)(?: (?:for )?(?:the )?next (?:4|four) weeks)?[?.!]?$/);
      if (match) {
        const measure = D.nums.find(k=>k.toLowerCase()===match[1]) ||
          (["revenue","sales"].includes(match[1]) && D.nums.find(k=>["revenue","sales"].includes(k.toLowerCase())));
        if (measure) { ui.backtest = false; return send("forecast",{measure}); }
      }
    }
    if (ev.target.matches(".ask") && $("#question").value.trim())
      send("ask", { question: $("#question").value });
  };
  const keydown = (ev) => {
    if ($(".dialog")) {
      if (ev.key === "Escape") clearDialog();
      if (ev.key === "Tab") {
        const nodes = all(
          '.dialog :is(button:not(:disabled),input:not([type=file]):not(:disabled),select,summary,[tabindex="0"])',
        );
        if (
          nodes.length &&
          ev.shiftKey &&
          parentElement.activeElement === nodes[0]
        ) {
          ev.preventDefault();
          nodes.at(-1).focus();
        } else if (
          !ev.shiftKey &&
          parentElement.activeElement === nodes.at(-1)
        ) {
          ev.preventDefault();
          nodes[0].focus();
        }
      }
    } else if (
      ev.key === "/" &&
      !["INPUT", "SELECT"].includes(parentElement.activeElement?.tagName)
    ) {
      ev.preventDefault();
      if (ui.tab) toTab(0);
      $("#question").focus();
    }
  };
  document.addEventListener("keydown", keydown);
  ui.pending = null;
  root.removeAttribute("aria-busy");
  if (
    reply &&
    !reply.error &&
    ["sample", "upload", "filters", "settings"].includes(reply.action)
  ) {
    ui.page = 0;
    ui.search = "";
    ui.query = "";
    if (["sample", "upload"].includes(reply.action)) {ui.tab = 0; ui.backtest = false;}
  }
  if(reply && reply.action==="forecast" && !reply.error) {ui.tab=3; ui.query="";}
  render();
  const resize = new ResizeObserver(() => {
    cancelAnimationFrame(ui.frame);
    ui.frame = requestAnimationFrame(draw);
  });
  resize.observe(root);
  if (reply && ui.reply !== reply.id) {
    ui.reply = reply.id;
    if (reply.error) {
      modal(
        reply.action === "ask" ? "Check your question" : "Please try again",
        "<p>" +
          h(reply.error) +
          "</p>" +
          btn("close", "Got it", "check", "primary"),
      );
    } else if (reply.download) {
      const { name, b64, type } = reply.download;
      const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
      const url = URL.createObjectURL(new Blob([bytes], { type }));
      const a = document.createElement("a");
      a.href = url;
      a.download = name;
      root.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
    } else if (reply.action === "ask") showAnswer(0);
    else if (reply.action === "summarize")
      modal(
        "Gemini summary",
        "<p>" +
          h(D.summary) +
          "</p><small>Check reported figures against your data.</small>",
      );
    else if (!["chart","forecast"].includes(reply.action))
      notify(
        {
          settings: "Settings saved",
          filters: "Filters updated",
          upload: "Spreadsheet loaded",
          sample: "Sample loaded",
          clear: "History cleared",
        }[reply.action] || "Updated",
      );
  }
  return () => {
    resize.disconnect();
    cancelAnimationFrame(ui.frame);
    document.removeEventListener("keydown", keydown);
  };
}

"""

SHELL = r"""
@font-face{font-family:DTInter;src:url(data:font/woff2;base64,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) format("woff2");font-weight:100 900;font-display:swap}
[data-testid=stAppViewContainer], [data-testid=stApp], [data-testid=stMain]{background:#090e17}
[data-testid=stHeader],[data-testid=stToolbar],footer,[data-testid=stDecoration]{display:none!important}
[data-testid=stMainBlockContainer]{max-width:100%;padding:0!important}
[data-testid=stVerticalBlock]{gap:0}
[data-testid=stElementContainer]{opacity:1!important}
.st-key-datatalk_ui {width:100%}

"""


def main():
    st.set_page_config(
        page_title="DataTalk · Analytics",
        page_icon=":material/graphic_eq:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.html("<style>" + SHELL + "</style>")
    ss = st.session_state
    api = secret("GEMINI_API_KEY")
    model = secret("GEMINI_MODEL", "gemini-3.1-flash-lite")
    if "workspace" not in ss:
        ss.workspace = prepare("retail_sales.csv", SAMPLE, True)

    def on_request():
        request = ss["datatalk_ui"]["event"]
        reply = {"id": request["id"], "action": request["action"]}
        try:
            reply["download"] = dispatch(ss.workspace, request, api, model)
        except ValueError as exc:
            reply["error"] = str(exc).replace(
                "Use the sidebar for filters.", "Open Filters to narrow the data."
            )[:350]
        except Exception:  # noqa: BLE001 — keep internal service details out of the UI
            reply["error"] = (
                "Couldn't process that request. Check your file, filters and column names."
            )
        ss.reply = reply

    interface = st.components.v2.component(
        "datatalk_workspace", html='<div id="dt"></div>', css=CSS, js=JS
    )
    interface(
        key="datatalk_ui",
        data={"view": payload(ss.workspace, bool(api)), "reply": ss.pop("reply", None)},
        on_event_change=on_request,
    )


if __name__ == "__main__":
    main()

# Embedded Inter font license
# Copyright 2016 The Inter Project Authors (https://github.com/rsms/inter) Inter-Italic[opsz,wght].ttf: Copyright 2016 The Inter Project Authors (https://github.com/rsms/inter)
#
# This Font Software is licensed under the SIL Open Font License, Version 1.1.
# This license is copied below, and is also available with a FAQ at:
# http://scripts.sil.org/OFL
#
#
# -----------------------------------------------------------
# SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
# -----------------------------------------------------------
#
# PREAMBLE
# The goals of the Open Font License (OFL) are to stimulate worldwide
# development of collaborative font projects, to support the font creation
# efforts of academic and linguistic communities, and to provide a free and
# open framework in which fonts may be shared and improved in partnership
# with others.
#
# The OFL allows the licensed fonts to be used, studied, modified and
# redistributed freely as long as they are not sold by themselves. The
# fonts, including any derivative works, can be bundled, embedded,
# redistributed and/or sold with any software provided that any reserved
# names are not used by derivative works. The fonts and derivatives,
# however, cannot be released under any other type of license. The
# requirement for fonts to remain under this license does not apply
# to any document created using the fonts or their derivatives.
#
# DEFINITIONS
# "Font Software" refers to the set of files released by the Copyright
# Holder(s) under this license and clearly marked as such. This may
# include source files, build scripts and documentation.
#
# "Reserved Font Name" refers to any names specified as such after the
# copyright statement(s).
#
# "Original Version" refers to the collection of Font Software components as
# distributed by the Copyright Holder(s).
#
# "Modified Version" refers to any derivative made by adding to, deleting,
# or substituting -- in part or in whole -- any of the components of the
# Original Version, by changing formats or by porting the Font Software to a
# new environment.
#
# "Author" refers to any designer, engineer, programmer, technical
# writer or other person who contributed to the Font Software.
#
# PERMISSION & CONDITIONS
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of the Font Software, to use, study, copy, merge, embed, modify,
# redistribute, and sell modified and unmodified copies of the Font
# Software, subject to the following conditions:
#
# 1) Neither the Font Software nor any of its individual components,
# in Original or Modified Versions, may be sold by itself.
#
# 2) Original or Modified Versions of the Font Software may be bundled,
# redistributed and/or sold with any software, provided that each copy
# contains the above copyright notice and this license. These can be
# included either as stand-alone text files, human-readable headers or
# in the appropriate machine-readable metadata fields within text or
# binary files as long as those fields can be easily viewed by the user.
#
# 3) No Modified Version of the Font Software may use the Reserved Font
# Name(s) unless explicit written permission is granted by the corresponding
# Copyright Holder. This restriction only applies to the primary font name as
# presented to the users.
#
# 4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
# Software shall not be used to promote, endorse or advertise any
# Modified Version, except to acknowledge the contribution(s) of the
# Copyright Holder(s) and the Author(s) or with their explicit written
# permission.
#
# 5) The Font Software, modified or unmodified, in part or in whole,
# must be distributed entirely under this license, and must not be
# distributed under any other license. The requirement for fonts to
# remain under this license does not apply to any document created
# using the Font Software.
#
# TERMINATION
# This license becomes null and void if any of the above conditions are
# not met.
#
# DISCLAIMER
# THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
# OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
# INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
# DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
# OTHER DEALINGS IN THE FONT SOFTWARE.
