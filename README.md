# Retail Customer Segmentation and Churn Prediction

Synthetic data only (4,000 simulated customers). Results do not describe any real business.

- Segments customers on recency, frequency and spend with K-Means; k is chosen by silhouette score.
- Predicts 90-day churn with logistic regression and random forest.
- Trains on an April 2025 cutoff and tests on a September 2025 cutoff, using only past orders as features.
- Compares both models with a recency-only baseline.

Run: `pip install -r requirements.txt && python analysis.py`
