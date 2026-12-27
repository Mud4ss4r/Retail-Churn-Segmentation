"""Retail customer analytics: segmentation and churn prediction on synthetic data."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

START, END = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-31")


def make_data(n=4000, seed=42):
    """Synthetic orders. Some customers quietly stop buying; sales rise on weekends and in Oct-Nov."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(START, END)
    season = np.where(days.month.isin([10, 11]), 1.6, 1.0) * np.where(days.dayofweek >= 5, 1.3, 1.0)
    rows = []
    for cid in range(n):
        rate, spend = rng.gamma(2.0, 0.015), rng.lognormal(6.5, 0.5)
        joined = rng.integers(0, 365)
        left = joined + rng.exponential(500)
        p = rate * season
        p[:joined] = 0
        p[int(min(left, len(days))):] = 0
        for d in days[rng.random(len(days)) < p]:
            rows.append((cid, d, spend * rng.lognormal(0, 0.3)))
    return pd.DataFrame(rows, columns=["customer", "date", "amount"])


def rfm(orders, cutoff):
    """Features use only orders before the cutoff, so the future cannot leak in."""
    past = orders[orders.date < cutoff]
    f = past.groupby("customer").agg(last=("date", "max"), first=("date", "min"),
                                     frequency=("date", "size"), monetary=("amount", "sum"))
    f["recency"] = (cutoff - f["last"]).dt.days
    f["tenure"] = (cutoff - f["first"]).dt.days
    recent = past[past.date >= cutoff - pd.Timedelta(days=90)].groupby("customer").size()
    f["orders_90d"] = recent.reindex(f.index, fill_value=0)
    return f.drop(columns=["last", "first"])


def churn_set(orders, cutoff):
    """Churned = no order in the 90 days after the cutoff, among customers active in the 180 days before."""
    f = rfm(orders, cutoff)
    f = f[f.recency <= 180]
    future = orders[(orders.date >= cutoff) & (orders.date < cutoff + pd.Timedelta(days=90))]
    return f, (~f.index.isin(future.customer)).astype(int)


def segment(orders):
    f = rfm(orders, END)
    x = StandardScaler().fit_transform(np.log1p(f[["recency", "frequency", "monetary"]]))
    scores = {k: silhouette_score(x, KMeans(k, n_init=10, random_state=0).fit_predict(x)) for k in range(2, 7)}
    k = max(scores, key=scores.get)
    f["segment"] = KMeans(k, n_init=10, random_state=0).fit_predict(x)
    return k, scores[k], f.groupby("segment")[["recency", "frequency", "monetary"]].median()


def churn(orders):
    x_train, y_train = churn_set(orders, pd.Timestamp("2025-04-01"))
    x_test, y_test = churn_set(orders, pd.Timestamp("2025-09-01"))  # later period, never used in training
    models = {"logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
              "random_forest": RandomForestClassifier(300, min_samples_leaf=20, random_state=0)}
    auc = {name: roc_auc_score(y_test, m.fit(x_train, y_train).predict_proba(x_test)[:, 1]) for name, m in models.items()}
    auc["recency_only_baseline"] = roc_auc_score(y_test, x_test.recency)
    return auc, y_test.mean()


if __name__ == "__main__":
    orders = make_data()
    print("orders", len(orders))
    k, sil, table = segment(orders)
    print("segments", k, "silhouette", round(sil, 3))
    print(table.round(0))
    auc, rate = churn(orders)
    print("churn_rate", round(rate, 3), "auc", {n: round(v, 3) for n, v in auc.items()})
