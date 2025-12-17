# Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# STEP 1: LOAD THE DATASET

print("Loading dataset...")
data = pd.read_csv("Mall_Customers.csv")

print("\n----- Dataset Preview -----")
print(data.head())

print("\n----- Dataset Info -----")
print(data.info())

# STEP 2: DATA CLEANING & EXPLORATION

print("\nChecking for missing values:")
print(data.isnull().sum())

print("\n----- Summary Statistics -----")
print(data.describe())

print("\nUnique Genders:", data['Gender'].unique())

# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)

print("\nGenerating visualizations...")

# Age Distribution

plt.figure(figsize=(6,4))
sns.histplot(data['Age'], bins=20, kde=True, color='skyblue')
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Count')
plt.show()

# Annual Income Distribution

plt.figure(figsize=(6,4))
sns.histplot(data['Annual Income (k$)'], bins=15, kde=True, color='orange')
plt.title('Annual Income Distribution')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Count')
plt.show()

# Spending Score Distribution

plt.figure(figsize=(6,4))
sns.histplot(data['Spending Score (1-100)'], bins=15, kde=True, color='green')
plt.title('Spending Score Distribution')
plt.xlabel('Spending Score (1–100)')
plt.ylabel('Count')
plt.show()

# Relationship between Income and Spending

plt.figure(figsize=(6,5))
sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', 
                hue='Gender', palette='Set1', data=data)
plt.title('Annual Income vs Spending Score (by Gender)')
plt.show()

# STEP 4: FEATURE SELECTION FOR CLUSTERING

X = data[['Annual Income (k$)', 'Spending Score (1-100)']].values

# STEP 5: FIND OPTIMAL NUMBER OF CLUSTERS (ELBOW METHOD)
print("\nFinding optimal number of clusters using Elbow Method...")

wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(6,4))
plt.plot(range(1, 11), wcss, marker='o', color='purple')
plt.title('Elbow Method for Optimal K')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()

# STEP 6: APPLY K-MEANS CLUSTERING

optimal_clusters = 5  # Based on elbow curve
kmeans = KMeans(n_clusters=optimal_clusters, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X)

# Add cluster labels to dataset
data['Cluster'] = y_kmeans

print("\n----- Clustered Data Preview -----")
print(data.head())

# STEP 7: VISUALIZE CLUSTERS

plt.figure(figsize=(8,6))

colors = ['red', 'blue', 'green', 'cyan', 'magenta']
for i in range(optimal_clusters):
    plt.scatter(X[y_kmeans == i, 0], X[y_kmeans == i, 1],
                s=100, c=colors[i], label=f'Cluster {i+1}')

# Plot cluster centers
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            s=300, c='black', marker='*', label='Centroids')

plt.title('Customer Segments based on Income and Spending Score')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1–100)')
plt.legend()
plt.show()

# STEP 8: ANALYZE CLUSTER CHARACTERISTICS

cluster_summary = data.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean()
print("\n----- Cluster Summary (Average Values) -----")
print(cluster_summary)

print("\nINTERPRETATION:")
print("Cluster 1 → High Income, High Spending : Premium Loyal Customers")
print("Cluster 2 → Low Income, High Spending : Impulsive Buyers")
print("Cluster 3 → High Income, Low Spending : Cautious Spenders")
print("Cluster 4 → Medium Income, Medium Spending : Average Shoppers")
print("Cluster 5 → Low Income, Low Spending : Budget Buyers")

# STEP 9: PROJECT COMPLETE

print("\n✅ Customer Segmentation Analysis Completed Successfully!")
print("Visualizations displayed and clusters analyzed.")
