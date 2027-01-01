# Real-World Retail Data Analysis

## Dataset
This project analyzes the UCI **Online Retail II** dataset, containing more than one million transactions from a UK-based online retailer across 41 countries.

## Cleaning
- Combined both yearly sheets
- Removed records with missing customer IDs
- Removed cancelled invoices
- Retained positive quantities and prices
- Calculated line revenue as quantity x price

## Key Results
- **Clean transactions:** 805,549
- **Unique customers:** 5,878
- **Unique products:** 4,631
- **Total revenue:** 17,743,429.18
- **Peak month:** 2010-11
- **Top country:** United Kingdom

## Predictive Analysis
A logistic regression model predicts whether an existing customer makes a repeat purchase in the 90 days after a cutoff date of 2011-09-10.

- **Customers modeled:** 5,281
- **Repeat-purchase rate:** 43.4%
- **ROC AUC:** 0.779
- **Accuracy:** 0.709
- **Precision:** 0.671
- **Recall:** 0.628
- **F1:** 0.649

## Business Conclusions
1. Use monthly revenue trends to plan inventory, staffing, and campaigns around peak periods.
2. Prioritize the leading countries and products identified in the generated charts.
3. Use recency, purchase frequency, and monetary value to target likely repeat customers.
4. Monitor model precision and recall before using it for campaigns; the model is a decision-support tool, not a guarantee.

## Get the data
The dataset is not stored in this repository. Download it from https://archive.ics.uci.edu/dataset/502/online+retail+ii, unzip it, and save `online_retail_II.xlsx` in a `data/` folder.

## Reproduce
Run:
`& ".venv\Scripts\python.exe" analysis.py`
