import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import datetime

# --- 1. Data Generation (Synthetic Transactions) ---

# Define the reference date for Recency calculation (Today's date)
NOW = datetime.datetime(2025, 11, 5) 

# Generate synthetic transaction data for 1000 customers over the last 180 days
num_customers = 1000
# Generate random transaction dates (1 to 180 days ago)
dates = pd.to_datetime(NOW - pd.to_timedelta(np.random.randint(1, 180, num_customers * 5), unit='D'))
# Assign customer IDs (each customer has multiple transactions)
customer_ids = np.repeat(np.arange(1, num_customers + 1), 5)
np.random.shuffle(customer_ids)
# Generate sales prices
prices = np.round(np.random.normal(50, 20, len(customer_ids)), 2)
prices = np.maximum(5, prices) # Ensure minimum price of 5

transactions = pd.DataFrame({
    'CustomerID': customer_ids[:5000],
    'TransactionDate': dates[:5000],
    'Sales': prices[:5000]
})

print("--- Synthetic Transaction Head ---")
print(transactions.head())

# --- 2. Feature Engineering: Calculate RFM Metrics ---

# R (Recency): Days since last purchase
recency_df = transactions.groupby('CustomerID')['TransactionDate'].max().reset_index()
# Convert time difference into positive integer days
recency_df['Recency'] = (NOW - recency_df['TransactionDate']).dt.days 
recency_df = recency_df[['CustomerID', 'Recency']]

# F (Frequency): Total number of purchases
frequency_df = transactions.groupby('CustomerID').size().reset_index(name='Frequency')

# M (Monetary): Total spend
monetary_df = transactions.groupby('CustomerID')['Sales'].sum().reset_index(name='Monetary')

# Merge all three dataframes to create the RFM features table
rfm_df = recency_df.merge(frequency_df, on='CustomerID').merge(monetary_df, on='CustomerID')

print("\n--- RFM Metrics Head ---")
print(rfm_df.head())

# --- 3. Preprocessing and K-Means Clustering ---

# Select RFM columns for clustering
X = rfm_df[['Recency', 'Frequency', 'Monetary']]

# 3a. Scale the data (essential for K-Means to prevent Monetary value from dominating)
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(X)

# 3b. Apply K-Means clustering (using K=4 segments)
# In a real project, the Elbow Method or Silhouette Score would determine the optimal K
K = 4 
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
rfm_df['Cluster'] = kmeans.fit_predict(rfm_scaled)

# --- 4. Dimensionality Reduction (PCA) for Visualization ---

# PCA reduces the 3 RFM dimensions to 2, allowing us to plot the clusters on a 2D scatter plot
pca = PCA(n_components=2)
rfm_pca = pca.fit_transform(rfm_scaled)
rfm_df['PCA1'] = rfm_pca[:, 0]
rfm_df['PCA2'] = rfm_pca[:, 1]

# --- 5. Visualization and Results ---

plt.figure(figsize=(10, 7))
scatter = plt.scatter(rfm_df['PCA1'], rfm_df['PCA2'], 
                      c=rfm_df['Cluster'], 
                      cmap='viridis', 
                      alpha=0.6, 
                      s=50)

# Create a clear legend for the segments
legend1 = plt.legend(*scatter.legend_elements(), 
                     title="Customer Segments", 
                     loc="upper left")
plt.gca().add_artist(legend1)

plt.title(f'Customer Segments based on RFM (K={K})', fontsize=16)
plt.xlabel('Principal Component 1 (PCA1)')
plt.ylabel('Principal Component 2 (PCA2)')
plt.grid(True, linestyle='--', alpha=0.5)

# Save the plot for your GitHub README
plt.savefig('rfm_segmentation_plot.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nSuccessfully performed K-Means segmentation and saved plot to rfm_segmentation_plot.png")

# --- 6. Interpretation of Segments (Crucial for Business Value) ---
print("\n--- Segment Interpretation (Mean RFM Values) ---")
# Calculate the mean RFM values for each cluster (on the original, unscaled data)
segment_analysis = rfm_df.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean().round(1)
print(segment_analysis)
print("\n*Recency: Lower is better (fewer days since last purchase)*")
print("*Frequency/Monetary: Higher is better*")

# Based on these averages, you would name your segments (e.g., 'Champions', 'At-Risk', 'New Customers').
