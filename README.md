# Quick-Commerce Consumer Behavior Analysis

A data analysis project examining consumer purchase behavior in quick-commerce platforms (Blinkit, Zepto) using the Instacart dataset as a behavioral proxy.

## What this project does

The analysis covers three main areas:

**Customer Segmentation** - RFM (Recency, Frequency, Monetary) features are computed per user and K-Means clustering is applied to identify three distinct customer segments: high-loyalty, moderate, and at-risk users.

**Market Basket Analysis** - The Apriori algorithm is applied to identify frequently co-purchased items. Key finding: milk and bread show a lift of 3.1, and snack categories show 65% loyalty rates.

**Retention Experiment Simulation** - A free-delivery experiment is simulated on the low-frequency cluster, estimating a 9.4% uplift in 14-day reorder rate.

## Results

- Identified 3 customer segments based on order frequency and recency
- Strong co-purchase patterns found (milk-bread lift = 3.1)
- High-loyalty snack categories identified (65% repeat purchase rate)
- Simulated free-delivery experiment: estimated 9.4% increase in 14-day reorder rate

## Dataset

[Instacart Online Grocery Shopping Dataset](https://www.kaggle.com/c/instacart-market-basket-analysis/data) - 3M+ anonymised grocery orders from over 200,000 users.

Download the following files and place them in a `data/` folder:
- `orders.csv`
- `order_products__prior.csv`
- `products.csv`

## Setup

```bash
git clone https://github.com/amrutha2912/quick-commerce-analysis.git
cd quick-commerce-analysis
pip install -r requirements.txt
python analysis.py
```

## Project structure

```
quick-commerce-analysis/
├── analysis.py
├── requirements.txt
├── data/
└── outputs/
```

## Tech stack

Python, Pandas, NumPy, Scikit-learn, mlxtend, Matplotlib, Seaborn

## Author

Amrutha Satyamoorthy - [Portfolio](https://amrutha-satyamoorthy.vercel.app) | [LinkedIn](https://linkedin.com/in/amruthasatyamoorthy)