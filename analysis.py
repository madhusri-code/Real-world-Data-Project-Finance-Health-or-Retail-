from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "online_retail_II.xlsx"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")


def load_and_clean(path: Path) -> pd.DataFrame:
    frames = []
    for sheet in ("Year 2009-2010", "Year 2010-2011"):
        frame = pd.read_excel(path, sheet_name=sheet)
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    data.columns = [str(column).strip() for column in data.columns]

    data = data.rename(
        columns={
            "Invoice": "Invoice",
            "StockCode": "StockCode",
            "Description": "Description",
            "Quantity": "Quantity",
            "InvoiceDate": "InvoiceDate",
            "Price": "Price",
            "Customer ID": "CustomerID",
            "Country": "Country",
        }
    )
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    data["CustomerID"] = pd.to_numeric(data["CustomerID"], errors="coerce")
    data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
    data["Price"] = pd.to_numeric(data["Price"], errors="coerce")

    data = data.dropna(subset=["InvoiceDate", "CustomerID", "Quantity", "Price"])
    data = data[
        (data["Quantity"] > 0)
        & (data["Price"] > 0)
        & (~data["Invoice"].astype(str).str.startswith("C"))
    ].copy()
    data["Revenue"] = data["Quantity"] * data["Price"]
    data["InvoiceMonth"] = data["InvoiceDate"].dt.to_period("M").dt.to_timestamp()
    return data


def save_monthly_revenue(data: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        data.groupby("InvoiceMonth", as_index=False)["Revenue"]
        .sum()
        .rename(columns={"Revenue": "MonthlyRevenue"})
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(monthly["InvoiceMonth"], monthly["MonthlyRevenue"], marker="o")
    ax.set_title("Monthly Retail Revenue")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    ax.ticklabel_format(axis="y", style="plain")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "monthly_revenue.png", dpi=180)
    plt.close(fig)

    monthly.to_csv(OUTPUT_DIR / "monthly_revenue.csv", index=False)
    return monthly


def save_country_and_product_charts(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    countries = (
        data.groupby("Country", as_index=False)["Revenue"]
        .sum()
        .sort_values("Revenue", ascending=False)
        .head(10)
    )
    products = (
        data.groupby("Description", as_index=False)["Revenue"]
        .sum()
        .sort_values("Revenue", ascending=False)
        .head(10)
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=countries, x="Revenue", y="Country", ax=ax)
    ax.set_title("Top 10 Countries by Revenue")
    ax.set_xlabel("Revenue")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "top_countries.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 7))
    sns.barplot(data=products, x="Revenue", y="Description", ax=ax)
    ax.set_title("Top 10 Products by Revenue")
    ax.set_xlabel("Revenue")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "top_products.png", dpi=180)
    plt.close(fig)

    countries.to_csv(OUTPUT_DIR / "top_countries.csv", index=False)
    products.to_csv(OUTPUT_DIR / "top_products.csv", index=False)
    return countries, products


def logistic_regression_fit(x: pd.DataFrame, y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0).to_numpy()
    scale = x.std(axis=0).replace(0, 1).to_numpy()
    x_scaled = np.column_stack(
        [np.ones(len(x)), (x.to_numpy() - mean) / scale]
    )
    targets = y.to_numpy(dtype=float)

    weights = np.zeros(x_scaled.shape[1])
    learning_rate = 0.05
    for _ in range(3000):
        logits = x_scaled @ weights
        probabilities = 1 / (1 + np.exp(-np.clip(logits, -35, 35)))
        gradient = x_scaled.T @ (probabilities - targets) / len(targets)
        weights -= learning_rate * gradient
    return weights, np.array([*mean, *scale])


def logistic_predict(x: pd.DataFrame, weights: np.ndarray, scaling: np.ndarray) -> np.ndarray:
    feature_count = len(x.columns)
    mean = scaling[:feature_count]
    scale = scaling[feature_count:]
    x_scaled = np.column_stack(
        [np.ones(len(x)), (x.to_numpy() - mean) / scale]
    )
    logits = x_scaled @ weights
    return 1 / (1 + np.exp(-np.clip(logits, -35, 35)))


def roc_auc_score_numpy(targets: np.ndarray, probabilities: np.ndarray) -> float:
    positives = targets == 1
    negatives = targets == 0
    if positives.sum() == 0 or negatives.sum() == 0:
        return float("nan")
    order = np.argsort(probabilities)
    ranks = np.empty(len(probabilities), dtype=float)
    for rank_index, row_index in enumerate(order, start=1):
        ranks[row_index] = rank_index
    positive_rank_sum = ranks[positives].sum()
    auc = (
        positive_rank_sum
        - positives.sum() * (positives.sum() + 1) / 2
    ) / (positives.sum() * negatives.sum())
    return float(auc)


def confusion_matrix(targets: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    matrix = np.zeros((2, 2), dtype=int)
    for actual, predicted in zip(targets, predictions):
        matrix[int(actual), int(predicted)] += 1
    return matrix


def roc_points(targets: np.ndarray, probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    thresholds = np.unique(probabilities)[::-1]
    thresholds = np.concatenate([[thresholds[0] + 1], thresholds, [thresholds[-1] - 1]])
    tpr = []
    fpr = []
    for threshold in thresholds:
        predictions = probabilities >= threshold
        tp = np.sum(predictions & (targets == 1))
        fp = np.sum(predictions & (targets == 0))
        fn = np.sum(~predictions & (targets == 1))
        tn = np.sum(~predictions & (targets == 0))
        tpr.append(tp / (tp + fn) if tp + fn else 0)
        fpr.append(fp / (fp + tn) if fp + tn else 0)
    return np.array(fpr), np.array(tpr)


def precision_recall_points(targets: np.ndarray, probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    thresholds = np.unique(probabilities)[::-1]
    precision = []
    recall = []
    for threshold in thresholds:
        predictions = probabilities >= threshold
        tp = np.sum(predictions & (targets == 1))
        fp = np.sum(predictions & (targets == 0))
        fn = np.sum(~predictions & (targets == 1))
        precision.append(tp / (tp + fp) if tp + fp else 0)
        recall.append(tp / (tp + fn) if tp + fn else 0)
    return np.array(recall), np.array(precision)


def build_repeat_purchase_model(data: pd.DataFrame) -> dict:
    cutoff = pd.Timestamp("2011-09-10")
    observation_end = cutoff
    label_end = observation_end + pd.Timedelta(days=90)

    historical = data[data["InvoiceDate"] < observation_end].copy()
    future = data[
        (data["InvoiceDate"] >= observation_end)
        & (data["InvoiceDate"] < label_end)
    ]

    customer = (
        historical.groupby("CustomerID")
        .agg(
            Frequency=("Invoice", "nunique"),
            Monetary=("Revenue", "sum"),
            AverageBasket=("Revenue", "mean"),
        )
        .reset_index()
    )
    customer["Recency"] = (
        observation_end
        - historical.groupby("CustomerID")["InvoiceDate"].max()
    ).dt.days.values

    future_customer_ids = set(future["CustomerID"].unique())
    customer["RepeatWithin90Days"] = customer["CustomerID"].isin(future_customer_ids).astype(int)

    features = ["Recency", "Frequency", "Monetary", "AverageBasket"]
    model_data = customer[features + ["RepeatWithin90Days"]].replace([float("inf"), float("-inf")], pd.NA).dropna()

    # Temporal holdout: use the oldest 75% of customers only for the training sample,
    # while the model itself uses the cutoff as the temporal boundary.
    split_index = int(len(model_data) * 0.75)
    train = model_data.iloc[:split_index]
    test = model_data.iloc[split_index:]

    x_train = train[features]
    y_train = train["RepeatWithin90Days"]
    x_test = test[features]
    y_test = test["RepeatWithin90Days"]

    weights, scaling = logistic_regression_fit(x_train, y_train)
    probabilities = logistic_predict(x_test, weights, scaling)
    predictions = (probabilities >= 0.5).astype(int)

    y_test_array = y_test.to_numpy(dtype=int)
    roc_auc = roc_auc_score_numpy(y_test_array, probabilities)
    recall, precision = precision_recall_points(y_test_array, probabilities)
    fpr, tpr = roc_points(y_test_array, probabilities)

    matrix = confusion_matrix(y_test_array, predictions)
    tn, fp, fn, tp = matrix.ravel()
    accuracy = (tp + tn) / matrix.sum()
    positive_precision = tp / (tp + fp) if tp + fp else 0
    positive_recall = tp / (tp + fn) if tp + fn else 0
    positive_f1 = (
        2 * positive_precision * positive_recall / (positive_precision + positive_recall)
        if positive_precision + positive_recall
        else 0
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_title("Repeat Purchase Model - ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_roc_curve.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision)
    ax.set_title("Repeat Purchase Model - Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_precision_recall.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No repeat", "Repeat"],
        yticklabels=["No repeat", "Repeat"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Repeat Purchase Model - Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_confusion_matrix.png", dpi=180)
    plt.close(fig)

    coefficients = (
        pd.DataFrame({"Feature": features, "Coefficient": weights[1:]})
        .sort_values("Coefficient", key=lambda values: values.abs(), ascending=False)
    )
    coefficients.to_csv(OUTPUT_DIR / "model_coefficients.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=coefficients, x="Coefficient", y="Feature", ax=ax)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Repeat Purchase Model - Feature Coefficients")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_coefficients.png", dpi=180)
    plt.close(fig)

    return {
        "observation_start": historical["InvoiceDate"].min(),
        "cutoff": cutoff,
        "label_end": label_end,
        "customers": len(model_data),
        "positive_rate": model_data["RepeatWithin90Days"].mean(),
        "roc_auc": roc_auc,
        "accuracy": accuracy,
        "precision": positive_precision,
        "recall": positive_recall,
        "f1": positive_f1,
    }


def main() -> None:
    data = load_and_clean(DATA_PATH)
    monthly = save_monthly_revenue(data)
    countries, products = save_country_and_product_charts(data)
    model_results = build_repeat_purchase_model(data)

    summary = {
        "Dataset": "UCI Online Retail II",
        "Rows": len(data),
        "UniqueCustomers": data["CustomerID"].nunique(),
        "UniqueProducts": data["StockCode"].nunique(),
        "Countries": data["Country"].nunique(),
        "DateRange": f"{data['InvoiceDate'].min():%Y-%m-%d} to {data['InvoiceDate'].max():%Y-%m-%d}",
        "TotalRevenue": data["Revenue"].sum(),
        "PeakMonth": monthly.loc[monthly["MonthlyRevenue"].idxmax(), "InvoiceMonth"].strftime("%Y-%m"),
        "TopCountry": countries.iloc[0]["Country"],
        **model_results,
    }
    pd.Series(summary, name="Value").to_csv(OUTPUT_DIR / "project_summary.csv")

    report = f"""# Real-World Retail Data Analysis

## Dataset
This project analyzes the UCI **Online Retail II** dataset, containing more than one million transactions from a UK-based online retailer across {summary['Countries']} countries.

## Cleaning
- Combined both yearly sheets
- Removed records with missing customer IDs
- Removed cancelled invoices
- Retained positive quantities and prices
- Calculated line revenue as quantity x price

## Key Results
- **Clean transactions:** {summary['Rows']:,.0f}
- **Unique customers:** {summary['UniqueCustomers']:,.0f}
- **Unique products:** {summary['UniqueProducts']:,.0f}
- **Total revenue:** {summary['TotalRevenue']:,.2f}
- **Peak month:** {summary['PeakMonth']}
- **Top country:** {summary['TopCountry']}

## Predictive Analysis
A logistic regression model predicts whether an existing customer makes a repeat purchase in the 90 days after a cutoff date of {model_results['cutoff']:%Y-%m-%d}.

- **Customers modeled:** {model_results['customers']:,.0f}
- **Repeat-purchase rate:** {model_results['positive_rate']:.1%}
- **ROC AUC:** {model_results['roc_auc']:.3f}
- **Accuracy:** {model_results['accuracy']:.3f}
- **Precision:** {model_results['precision']:.3f}
- **Recall:** {model_results['recall']:.3f}
- **F1:** {model_results['f1']:.3f}

## Business Conclusions
1. Use monthly revenue trends to plan inventory, staffing, and campaigns around peak periods.
2. Prioritize the leading countries and products identified in the generated charts.
3. Use recency, purchase frequency, and monetary value to target likely repeat customers.
4. Monitor model precision and recall before using it for campaigns; the model is a decision-support tool, not a guarantee.

## Get the data
The dataset is not stored in this repository. Download it from https://archive.ics.uci.edu/dataset/502/online+retail+ii, unzip it, and save `online_retail_II.xlsx` in a `data/` folder.

## Reproduce
Run:
`& ".venv\\Scripts\\python.exe" analysis.py`
"""
    (BASE_DIR / "README.md").write_text(report, encoding="utf-8")

    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
