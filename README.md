# ExperimentQ — Marketing A/B Testing & Experimentation Platform

## Project Overview

This project analyzes whether personalized advertisements significantly improve customer conversion compared with generic Public Service Announcements (PSAs).

The analysis covers data preparation, exploratory analysis, conversion-rate comparison, hypothesis testing, confidence intervals, and an interactive Streamlit dashboard for communicating business insights.

## Dataset

The project uses the **Marketing A/B Testing dataset** from Kaggle.

**Dataset:** `marketing_AB.csv`

Key features include:

- `user id` — Unique user identifier
- `test group` — Treatment (`ad`) or control (`psa`)
- `converted` — Whether the user converted
- `total ads` — Number of advertisements seen
- `most ads day` — Day with the highest ad exposure
- `most ads hour` — Hour with the highest ad exposure

## Statistical Analysis

### Conversion Rate & Uplift

Conversion rates are calculated for both treatment and control groups to measure the effectiveness of personalized advertising.

### Hypothesis Testing

**Null Hypothesis (H0):** Advertising has no positive effect on conversion.

**Alternative Hypothesis (H1):** Advertising increases conversion.

The analysis uses:

- Two-sample t-test
- Z-test for proportions
- 95% confidence interval

## Results & Business Insights

The analysis evaluates whether the treatment group demonstrates a statistically significant improvement in conversion compared with the control group.

The dashboard presents:

- Treatment vs. control conversion rates
- Conversion uplift
- Statistical significance
- Confidence intervals
- Ad exposure patterns
- Business recommendations

The results can be used to support data-driven decisions regarding campaign scaling, targeting, and customer acquisition optimization.

## Dashboard

The project includes an interactive **Streamlit dashboard** with sections covering:

- Data Overview
- Conversion Analysis
- Hypothesis Testing
- Statistical Results
- Business Insights

## Run Locally

### Requirements

Python 3.8+

Install dependencies:

```bash
pip install -r requirements.txt