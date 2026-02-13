# 👥 Customer Segmentation via RFM Analysis (Python / Unsupervised Learning)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Project Overview
This project implements an **Unsupervised Machine Learning** pipeline to segment a customer base into distinct groups based on purchasing behavior. Using **RFM (Recency, Frequency, Monetary)** analysis and **K-Means Clustering**, this project demonstrates how data-driven insights can power personalized marketing strategies and increase customer lifetime value (CLV).

## ✨ Key Features & Technical Details
* **Data Engineering**: Processed raw transaction logs to calculate RFM metrics (how recently a customer shopped, how often, and total spend).
* **Statistical Distribution**: Applied logarithmic transformations and feature scaling to handle skewed data and prepare it for clustering algorithms.
* **K-Means Clustering**: Utilized the **Elbow Method** and **Silhouette Analysis** to determine the optimal number of customer segments.
* **Profile Characterization**: Analyzed the resulting clusters to define customer personas such as "Champions," "At-Risk," and "Big Spenders."
* **Interpretable Visualization**: Created 3D scatter plots and snake plots to visualize cluster separation and behavioral differences.

## 🚀 Results
The model successfully identified four distinct customer tiers, allowing for targeted business actions:

| Segment | Characteristic | Actionable Strategy |
| :--- | :--- | :--- |
| **Champions** | High RFM scores across all metrics | Reward programs & early access |
| **Loyalists** | High frequency, moderate spend | Upsell premium products |
| **At-Risk** | High spend, but low recency | Win-back email campaigns |
| **New/Potentials** | Low frequency, high recency | Onboarding & welcome offers |

**Key Finding:** 20% of the customer base (Champions) contributed to 65% of total revenue.

## ⚙️ Technologies & Libraries
* **Language**: Python 3.x
* **Clustering**: Scikit-learn (K-Means)
* **Data Manipulation**: Pandas, NumPy
* **Visualization**: Matplotlib, Seaborn, Plotly (3D Visuals)

## 📦 Setup and Installation
1. Clone the Repository:
   ```bash
   git clone [https://github.com/pandakitty/customer-segmentation.git](https://github.com/pandakitty/customer-segmentation.git)
   cd customer-segmentation
