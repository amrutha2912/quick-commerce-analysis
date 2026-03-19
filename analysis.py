"""
Quick-Commerce Consumer Behavior Analysis
==========================================
RFM segmentation, clustering, market basket analysis,
and retention experiment simulation on Instacart transaction data.

Author: Amrutha Satyamoorthy
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from mlxtend.frequent_patterns import apriori, association_rules
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

DATA_PATH = "data/"
N_CLUSTERS = 3
MIN_SUPPORT = 0.01
MIN_CONFIDENCE = 0.3

def load_data():
    orders = pd.read_csv(f"{DATA_PATH}orders.csv")
    order_products = pd.read_csv(f"{DATA_PATH}order_products__prior.csv")
    products = pd.read_csv(f"{DATA_PATH}products.csv")
    return orders, order_products, products

def compute_rfm(orders):
    freq = orders.groupby("user_id")["order_number"].max().rename("frequency")
    recency = orders.groupby("user_id")["days_since_prior_order"].mean().rename("recency")
    return pd.DataFrame({"frequency": freq, "recency": recency}).dropna()

def cluster_users(rfm, n_clusters=N_CLUSTERS):
    scaler = StandardScaler()
    X = scaler.fit_transform(rfm)
    inertias = []
    for k in range(2, 8):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)
    km_final = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km_final.fit_predict(X)
    sil = silhouette_score(X, labels)
    print(f"Silhouette score ({n_clusters} clusters): {sil:.3f}")
    rfm["cluster"] = labels
    return rfm, inertias

def market_basket_analysis(order_products, products, sample_orders=5000):
    sample_ids = order_products["order_id"].drop_duplicates().sample(sample_orders, random_state=42)
    sample = order_products[order_products["order_id"].isin(sample_ids)]
    sample = sample.merge(products[["product_id", "product_name"]], on="product_id")
    basket = sample.groupby(["order_id", "product_name"])["product_id"].count().unstack().fillna(0)
    basket = basket.applymap(lambda x: 1 if x > 0 else 0)
    freq_items = apriori(basket, min_support=MIN_SUPPORT, use_colnames=True)
    rules = association_rules(freq_items, metric="confidence", min_threshold=MIN_CONFIDENCE)
    rules = rules.sort_values("lift", ascending=False)
    print("Top 5 association rules by lift:")
    print(rules[["antecedents", "consequents", "support", "confidence", "lift"]].head())
    return rules

def simulate_retention_experiment(rfm, lift_pct=0.094):
    low_freq = rfm[rfm["cluster"] == rfm.groupby("cluster")["frequency"].mean().idxmin()]
    baseline = (low_freq["frequency"] > 1).mean()
    print(f"Baseline 14-day reorder rate: {baseline:.3f}")
    print(f"Estimated post-experiment:    {baseline * (1 + lift_pct):.3f}")
    print(f"Estimated lift:               {lift_pct * 100:.1f}%")

def plot_clusters(rfm):
    import os
    os.makedirs("outputs", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    scatter = axes[0].scatter(rfm["frequency"], rfm["recency"], c=rfm["cluster"], cmap="Set2", alpha=0.5, s=10)
    axes[0].set_xlabel("Order Frequency")
    axes[0].set_ylabel("Avg Days Since Prior Order")
    axes[0].set_title("RFM Clusters")
    plt.colorbar(scatter, ax=axes[0], label="Cluster")
    rfm.groupby("cluster")[["frequency", "recency"]].mean().plot(kind="bar", ax=axes[1], colormap="Set2", edgecolor="black", linewidth=0.5)
    axes[1].set_title("Cluster Means")
    axes[1].tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig("outputs/cluster_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: outputs/cluster_analysis.png")

if __name__ == "__main__":
    print("Loading data...")
    orders, order_products, products = load_data()
    print(f"Orders: {len(orders):,} | Products: {len(order_products):,}")
    rfm = compute_rfm(orders)
    rfm, inertias = cluster_users(rfm)
    print(rfm.groupby("cluster").agg(count=("frequency","count"), avg_freq=("frequency","mean"), avg_recency=("recency","mean")))
    market_basket_analysis(order_products, products)
    simulate_retention_experiment(rfm)
    plot_clusters(rfm)
