# DataTalk ML

DataTalk combines spreadsheet questions with four-week forecasts. Ask which city led sales, inspect the SQL behind the answer, then compare a regression model with a simple baseline on earlier transactions. The included retail sample is synthetic. Local questions and all forecasts work without an API key.

**Python · Streamlit · pandas · DuckDB · scikit-learn · interactive SVG**

## Existing DataTalk users

Extract the whole folder alongside your previous project. This edition adds a forecasting module and new dependencies. Keep the earlier copy in place. If you want Gemini, configure the optional key locally in this copy as described below. No credentials are bundled.

## Run on a Mac

1. Extract the ZIP. Open the folder containing `app.py` in VS Code.
2. Choose **Terminal → New Terminal** and run the command below. Use [Python 3.12 for macOS](https://www.python.org/downloads/macos/) if the launcher asks for Python. The first run downloads the packages into a local virtual environment.

```bash
bash start.sh
```

The launcher opens the app on macOS. If it does not open, visit the address printed in the terminal, normally [127.0.0.1:8531](http://127.0.0.1:8531). Stop it with Control+C. Use the same command to restart it.

For manual installation on macOS or Linux, use Python 3.12 and run the following from this folder.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, use `py -3.12 -m venv .venv` followed by `.venv\Scripts\python -m pip install -r requirements.txt` and `.venv\Scripts\python -m streamlit run app.py`.

## A 90-second demo

The sample has 1,322 orders across six Indian cities during 2025. Each row represents one completed order. No personal or real business records are included.

| Try this in local mode | Expected result |
|---|---|
| What is the total revenue? | ₹26,66,983 |
| Which city had the highest revenue? | Jaipur with ₹6,02,958 |
| Top 5 products by profit | Headphones ranks first with ₹75,116 |
| Monthly revenue trend | 12 groups. December leads at ₹3,09,002 |
| Total profit in Jaipur | ₹1,37,552 |
| How many orders in Jaipur? | 301 |

1. In **Overview**, press `/` to focus the question field. Try the city question above. Open **Calculation details** to inspect the SQL and bound values. Press Escape to close the answer.
2. Open **Filters**, choose **City** and **Jaipur**, then click **Apply filters**. Check total revenue and order count against the answers above. Reset the filters before testing a different city.
3. Choose **Profit** and **Product** from the chart menus. Hover over a point or focus the chart and use the arrow keys. The four cards show the default measures for the selected rows. Their percentages compare the latest two months with data. The small trend charts cover up to 12 available months.
4. Select **Export report** to save the HTML report. Open it in a browser and choose Print → Save as PDF. Use **Dataset** to search the filtered rows, check column statistics or download the selection as CSV. The search field only changes the table preview.
5. **History** keeps the last 15 answers for the current selection in this session. Changing the filters, file, currency or question engine resets the list. Use the sun or moon icon to change themes.

## Forecast demo

With the unfiltered sample, enter **Forecast revenue** in Overview or select **Forecast → Revenue**. The four estimates cover 1–28 January 2026, the four weeks immediately after the last recorded date. The model estimates **₹2,77,701.47** in total, compared with ₹2,53,629 for the preceding four weeks. The sample contains no actual January 2026 sales to verify those estimates.

Select **Backtest** to compare earlier predictions against known weekly totals. Download either table as a CSV. Export report includes the most recent completed forecast. Change the measure to **Units** for an example where the baseline does better.

| Mean absolute error per week on the last 16 sample weeks | Ridge regression | Four-week mean |
|---|---:|---:|
| Revenue | ₹15,463.97 | ₹15,594.78 |
| Profit | ₹3,464.33 | ₹3,557.84 |
| Units | 11.19 | 11.00 |

The revenue improvement is about 0.84% on this short, synthetic backtest. Treat the table as an evaluation example. It does not establish an advantage on real stores.

### How the model works

1. **Aggregate** the selected rows into seven-day totals ending on the last date with a record. Use the most recent 24 to 104 whole weeks and discard any partial leading week. In the sample, 52 weeks fit. The first day of 2025 falls outside the forecasting window.
2. **Build features** for each forecast origin from the week index, the latest weekly total and the preceding four weeks’ mean. Each training row targets the following four totals. Only include training targets that were already observed at the cutoff.
3. **Fit** a StandardScaler and multi-output Ridge regression with alpha 1 on the training slice. Compare against repeating the most recent four-week mean for all four dates.
4. **Evaluate** on two to four consecutive, non-overlapping four-week blocks. Each block uses a fresh fit on all preceding weeks. Average the absolute weekly errors. The final forecast uses the whole available weekly series.
5. **Inspect coverage** before interpreting the result. Dates with no rows within a populated week contribute zero. A wholly empty week or missing measure value stops forecasting. Check that data is complete through the cutoff, especially after applying filters.

Only use additive quantities. The model has no knowledge of future holidays, promotions, closures or stockouts. Predictions can be negative, even for a measure where negative values are implausible. There are no prediction intervals.

## Hindi and Hinglish checks

Try “Sabse zyada revenue kis shehar se aaya?” or “दिल्ली में कुल कितने ऑर्डर आए थे?” on the unfiltered sample. The expected answers are Jaipur with ₹6,02,958 and 268 orders respectively. A small set of ranking and count phrases works offline. When Gemini is enabled, DataTalk cross-checks those recognized requests. A result marked **local fallback** means Gemini did not supply a matching valid plan and the app used its own rules. Inspect **Calculation details** to see the source and SQL. This covers common patterns only.

## Bring your own data

- Use a UTF-8 CSV or a small trusted XLSX workbook. The first sheet is read with cached formula results. Recalculate and save formula sheets in Excel before importing.
- Give each column a unique header. Use ISO dates like `2025-05-20`. Blank rows are skipped. Missing cells are excluded from numeric calculations. Review data types in Dataset before relying on totals.
- Limits are 8 MB per file, 32 MB of expanded Excel contents, 50,000 data rows, 80 columns and 750,000 cells. The app can misclassify mixed types, dates and numeric identifiers. Avoid high-precision financial and scientific calculations.
- The first recognized date drives time grouping. A chart shows the top 10 categories. Partial periods may be misleading. Currency selection changes labels only. The dashboard assumes numeric measures are additive. Use an average question for non-additive values such as prices.
- Start with one operation on one metric, optionally grouped by a column or time interval. Open **Filters** for exact values and dates. Only text fields with 1 to 1,000 distinct nonempty values appear in the value filter. Local English rules support common patterns and can misunderstand unfamiliar wording. The local rules cannot explain causes or reliably interpret arbitrary requests. For predictions, use the Forecast tab or ask “Forecast revenue”, “Forecast profit” or “Forecast units”. Review the SQL and test the answer against the sheet.
- Gemini is optional. Model outputs can be wrong. Each question is independent. This version has no accounts, persistent history or authentication layer.

## Optional Gemini

Obtain an API key via [Google AI Studio](https://aistudio.google.com/). Set the environment variable `GEMINI_API_KEY` or create `.streamlit/secrets.toml` locally with the following keys. The file is excluded from Git. Never commit, paste into chat or embed a real API key in frontend source.

```toml
GEMINI_API_KEY = "replace-locally"
GEMINI_MODEL = "gemini-3.1-flash-lite"
```

Restart the app. Beside **Ask DataTalk**, click **Local engine**, check **Use Gemini** and select **Save settings**. You can also open the gear icon. To request a summary, scroll to **Key insights** and choose **AI summary**. If needed, choose a model available to your account that supports JSON output through generateContent. The question interpreter sends the question, column names and types. Anything you type in the question is included. The optional summary button separately sends the displayed aggregate findings, which can include group names and amounts. Review provider terms and usage charges before enabling either feature. The test suite uses simulated API responses.

## Design and verification

- `app.py` manages Streamlit session state, filters and downloads. The Streamlit component embeds CSS, JavaScript, SVG charts, a canvas wave and the Inter font in the same file. No separate JavaScript build is required. The font license appears at the end of the file.
- `engine.py` reads spreadsheets, recognizes basic types and maps questions to a small query plan. The local rules or Gemini choose the plan. Code validates operation, field, grouping, order, date and row limit against the schema. It builds a single SELECT from known operations and binds filter values as parameters. DuckDB runs in memory with external access disabled. The model never supplies executable SQL.
- `forecasting.py` aggregates the weekly series, fits the model and computes validation errors. It never calls Gemini.
- `reports.py` computes dataset statistics, creates findings and exports an offline HTML report and CSVs. The report includes up to 100 rows per table. Keep exports private when they contain sensitive data.
- `tests/` checks the dashboard workflow, CSV and XLSX import, local answers, invalid plans, export escaping and the mocked Gemini interfaces, missing dates, backtest leakage and the forecast export. The included GitHub Actions workflow runs the suite on pushes and pull requests.

After running the launcher, use the same environment for tests.

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The question-answering component draws on [SemEval 2025 Task 8](https://semeval.github.io/SemEval2025/tasks.html) and [DataBench](https://huggingface.co/datasets/cardiffnlp/databench). The included checks use synthetic data. No official benchmark score is claimed. A useful next experiment is to freeze a DataBench evaluation subset and measure exact match, unsupported-question rate and median latency on the same questions with each engine.

## Share a demo

This folder is ready to use as the root of a GitHub repository. Keep the sample, `.gitignore`, `.streamlit/config.toml`, requirements, source and tests. Check the staged files for private data or credentials before committing. Exclude virtual environments, secrets and real datasets.

1. Push the project to a repository you own. In [Streamlit Community Cloud](https://share.streamlit.io/), choose the repository, branch and `app.py` as the entry point. Use Python 3.12.
2. Start with no secrets. For a controlled demo, configure server-side secrets in [deployment settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management) only if needed. Any visitor who can use the hosted model may consume your quota.
3. Select the intended access level. Test the URL while signed out before including it on your resume. Use synthetic data for public demos. Streamlit sends uploads to the server. Add authentication, quotas and file isolation before accepting untrusted uploads or real customer information.

## Interview discussion

A useful demonstration is to inspect the plan behind a city ranking, then reproduce it with the City filter. Explain why parameter binding, schema checks and a fixed set of operations reduce the risk of running model-generated instructions. Discuss how failing to recognize a filter can still cause a wrong answer even when SQL is valid.

For a forecasting interview, explain why random splitting would allow future information into training. Show how a changing filter changes the cutoff and why you included a baseline. The Units example makes the case for checking a simple alternative.

After you have run the project and can explain it, a concise résumé bullet is “Built a Python dashboard that answers spreadsheet questions through validated DuckDB queries and evaluates four-week sales forecasts against a rolling baseline using time-ordered backtesting.”
