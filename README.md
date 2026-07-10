# E-Commerce Customer Behavior Analysis & A/B Testing

An end-to-end analysis of one year of online retail transactions, covering customer
segmentation, churn prediction, and a designed A/B test. The goal was to work through
a full data science workflow the way it happens in practice — starting from messy raw
transactions and ending with findings a business could actually act on.

## What's in here

The project has three parts, each in the notebook:

**1. Segmentation & revenue concentration (RFM)**
Cleaned ~525K transactions and scored 4,338 identifiable customers on Recency,
Frequency, and Monetary value using quantile-based scoring, then grouped them into six
behavioral segments. The headline finding: the top 10% of customers drive **61.5% of
revenue**, and just 26% of customers account for 80% — revenue is heavily concentrated
in a small group of high-value buyers.

**2. Churn prediction**
Defined churn using a time-based split — the first 9 months of behavior to predict
whether a customer returned in the final 3 months, which avoids the leakage you'd get
from a naive recency cutoff. Trained a logistic regression (ROC-AUC **0.74**) and
benchmarked it against a random forest (0.71); the simpler, interpretable model won, so
that's the one kept. Reading the coefficients, **purchase frequency is by far the
strongest retention driver**, and a specific risk pattern showed up: high-value one-time
buyers who spend big once and don't come back.

**3. A/B test (designed experiment)**
A checkout-flow experiment testing a streamlined checkout against the current one. Ran
an a-priori power analysis to size the test properly (80% power, α = 0.05), then
evaluated results with three tests: chi-square for conversion, and both a Welch t-test
and Mann-Whitney U for revenue per session. Treatment lifted conversion from 4.9% to
6.6% — a **+1.65 percentage point lift (95% CI [1.1, 2.2], p < 0.001)**.

## A note on the A/B data

The transaction dataset contains only completed purchases — there are no browsing
sessions or non-buyers — so a real conversion rate can't be computed from it, and no
public retail dataset ships with a real experiment attached. The A/B section therefore
uses a **designed experiment**: conversion is simulated around a realistic 5% baseline
with a built-in effect, while the revenue figures are anchored to the *actual* average
order value from the real transaction data. The point of the section is to demonstrate
the experimental design and testing methodology (power analysis, correct test choice,
confidence intervals, effect sizes) — not to claim a real-world result.

## Key findings

- Top 10% of customers → **61.5%** of revenue; 26% of customers → 80% of revenue
- Six segments; "Champions" (26% of customers) generate **66%** of revenue
- A distinct "At Risk" group: 663 high-value customers averaging 154 days since last purchase
- Churn model: logistic regression, ROC-AUC **0.74**, 69% recall on churners
- Purchase frequency is the dominant churn driver (odds ratio 0.29)
- A/B: **+1.65pp conversion lift** (+33% relative), significant across all three tests

## Tech stack

Python, pandas, NumPy, SciPy, scikit-learn, statsmodels, DuckDB (SQL on the transaction
data), Plotly and Seaborn for visualization.

## Data

The retail data is the UCI Online Retail dataset (~541K transactions, Dec 2010–Dec 2011).
It's ~43MB, so it isn't committed to the repo. To fetch it:

```bash
mkdir -p data
curl -sL "https://raw.githubusercontent.com/databricks/Spark-The-Definitive-Guide/master/data/retail-data/all/online-retail-dataset.csv" -o data/online_retail.csv
```

## Running it

```bash
conda create -n ecom-ab python=3.11 -y
conda activate ecom-ab
pip install pandas numpy scipy scikit-learn statsmodels matplotlib seaborn plotly jupyter ipykernel duckdb
```

Then open `notebooks/01_analysis.ipynb` and run top to bottom.

## Repo structure

```
ecommerce-ab-testing/
├── data/          # retail CSV (gitignored — fetch with the command above)
├── notebooks/     # the analysis
├── src/           # reusable code (cleaning helpers)
├── reports/       # exported figures
└── README.md
```