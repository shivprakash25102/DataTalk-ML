"""Exports are generated in memory. No user data is written to disk."""

from html import escape
import re
import pandas as pd


def safe_csv(df):
    def text(v):
        if isinstance(v, str) and re.match(r"^\s*[=+@\-\t\r\n]", v):
            return "'" + v
        return v

    out = df.map(text)
    out.columns = [text(c) for c in out.columns]
    return out.to_csv(index=False).encode("utf-8-sig")


def fmt(n, unit=""):
    if pd.isna(n):
        return "—"
    s = f"{abs(n):.2f}".rstrip("0").rstrip(".")
    main, _, dec = s.partition(".")
    prefix = main[:-3]
    chunks = []
    while prefix:
        chunks.insert(0, prefix[-2:])
        prefix = prefix[:-2]
    return (
        ("−" if n < 0 else "")
        + unit
        + ",".join(chunks + [main[-3:]])
        + ("." + dec if dec else "")
    )


def quality(df):
    stats = pd.DataFrame(
        {
            "Type": df.dtypes.astype(str),
            "Missing": df.isna().sum(),
            "Unique": df.nunique(),
        }
    )
    for c in df.select_dtypes(include="number"):
        for key, fn in [
            ("Mean", "mean"),
            ("Min", "min"),
            ("Median", "median"),
            ("Max", "max"),
        ]:
            stats.loc[c, key] = getattr(df[c], fn)()
    return stats.rename_axis("Column").reset_index()


def trend_table(df, m, date, grain):
    if not date:
        return None
    periods = df[date].dt.to_period({"Day": "D", "Month": "M", "Year": "Y"}[grain])
    groups = df.groupby(periods, observed=True)
    series = groups[m].sum(min_count=1) if m else groups.size()
    series.index = series.index.astype(str)
    return series.rename("Value").rename_axis("Period").reset_index()


def breakdown(df, m, dim):
    if not dim:
        return None
    grouped = df.groupby(dim, observed=True)
    vals = grouped[m].sum(min_count=1) if m else grouped.size()
    return vals.dropna().nlargest(10).rename("Value").rename_axis("Group").reset_index()


def findings(df, m, dim, trend, groups, unit):
    label = m or "row count"
    lines = []
    if groups is not None and not groups.empty:
        row = groups.iloc[0]
        lines.append(f"{row['Group']} leads by {label} with {fmt(row.Value, unit)}.")
    if trend is not None and trend.Value.notna().any():
        best = trend.loc[trend.Value.idxmax()]
        lines.append(
            f"The highest {label} was {fmt(best.Value, unit)} in {best.Period}."
        )
        if len(trend) > 1:
            prev, curr = trend.Value.tail(2)
            if pd.notna(curr) and pd.notna(prev) and prev:
                change = 100 * (curr - prev) / abs(prev)
                a, b = trend.Period.tail(2)
                lines.append(
                    f"{label.capitalize()} changed by {change:+.1f}% from {a} to {b}. These periods may be incomplete."
                )
    if m:
        lines.append(f"Median {m} per recorded value is {fmt(df[m].median(), unit)}.")
    lines.append(
        f"The selection has {int(df.isna().sum().sum())} missing cells and {int(df.duplicated().sum())} duplicate rows."
    )
    return lines


def report(name, selection, metrics, lines, tables):
    def esc(s):
        return escape(str(s))

    cards = "".join(
        f"<div><small>{esc(k)}</small><h2>{esc(v)}</h2></div>" for k, v in metrics
    )
    paragraphs = "".join(f"<li>{esc(s)}</li>" for s in lines)
    sections = ""
    for heading, frame in tables:
        if frame is not None and not frame.empty:
            sections += (
                "<h2>"
                + esc(heading)
                + "</h2>"
                + frame.head(100).to_html(
                    index=False,
                    escape=True,
                    na_rep="—",
                    border=0,
                    float_format=lambda n: f"{n:,.2f}",
                )
            )
    return f"""<!doctype html><meta charset="utf-8"><title>DataTalk report</title>
<style>
body{{font:16px/1.55 system-ui;color:#172342;margin:40px auto;max-width:940px;padding:0 24px;overflow-wrap:anywhere}}
b{{color:#3859ef}} h1{{margin:18px 0 6px}} h2{{font-size:20px;break-after:avoid}}
section{{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}}
section div{{background:#eff4ff;border-radius:12px;padding:16px}}section h2{{margin:5px 0 0}}
th,td{{padding:9px;text-align:left;border-bottom:1px solid #e1e6f1}}th{{background:#eff4ff}}
table{{border-collapse:collapse;width:100%;font-size:14px}}small{{color:#53617d}}tr{{break-inside:avoid}}
@media print{{body{{margin:0}} small.hint{{display:none}}}}
</style><b>DataTalk / Analysis report</b><h1>{esc(name)}</h1><p>{esc(selection)}</p>
<section>{cards}</section><h2>Findings</h2><ul>{paragraphs}</ul>{sections}
<p>Results reflect the current filters. Each table shows up to 100 rows. Missing values are excluded from numeric calculations.</p>
<small class="hint">Use Print and choose Save as PDF to keep a PDF copy.</small>""".encode()
