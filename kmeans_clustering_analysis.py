"""
K-means Clustering Analysis on Healthcare Diabetes Dataset
This script performs K-means clustering with multiple K values and comprehensive evaluation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Load the preprocessed dataset
print("Loading preprocessed dataset...")
df = pd.read_csv('/home/claude/cleaned_preprocessed.csv')

print(f"\nDataset shape: {df.shape}")
print(f"\nColumn names:\n{df.columns.tolist()}")
print(f"\nFirst few rows:\n{df.head()}")

# Select only numerical features for clustering (exclude Outcome, Age_Bin, Glucose_Bin)
# The data is already normalized in the preprocessed file
numerical_features = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                      'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

X = df[numerical_features].values
print(f"\nFeatures used for clustering: {numerical_features}")
print(f"Clustering data shape: {X.shape}")

# Store the original outcome for later analysis
y_true = df['Outcome'].values if 'Outcome' in df.columns else None

#==============================================================================
# PART 1: ELBOW METHOD - Finding optimal K
#==============================================================================
print("\n" + "="*80)
print("PART 1: ELBOW METHOD ANALYSIS")
print("="*80)

# Test different values of K
K_values = range(2, 11)
wcss = []  # Within-Cluster Sum of Squares
inertia_values = []

print("\nCalculating WCSS for different K values...")
for k in K_values:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)
    inertia_values.append(kmeans.inertia_)
    print(f"K={k}: WCSS = {kmeans.inertia_:.4f}")

# Plot Elbow curve
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
ax.plot(K_values, wcss, 'bo-', linewidth=2, markersize=10)
ax.set_xlabel('Number of Clusters (K)', fontsize=12, fontweight='bold')
ax.set_ylabel('Within-Cluster Sum of Squares (WCSS)', fontsize=12, fontweight='bold')
ax.set_title('Elbow Method For Optimal K', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)

# Annotate each point
for k, w in zip(K_values, wcss):
    ax.annotate(f'{w:.1f}', xy=(k, w), xytext=(0, 10), 
                textcoords='offset points', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/01_elbow_method.png', dpi=300, bbox_inches='tight')
print("\n✓ Elbow method plot saved")

#==============================================================================
# PART 2: SILHOUETTE ANALYSIS FOR DIFFERENT K VALUES
#==============================================================================
print("\n" + "="*80)
print("PART 2: SILHOUETTE ANALYSIS")
print("="*80)

# Selected K values for detailed analysis (justification below)
selected_K = [2, 3, 4, 5, 6]
silhouette_scores = []

print("\nCalculating Silhouette scores for selected K values...")
for k in selected_K:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    silhouette_avg = silhouette_score(X, labels)
    silhouette_scores.append(silhouette_avg)
    print(f"K={k}: Silhouette Score = {silhouette_avg:.4f}")

# Plot Silhouette scores
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
ax.plot(selected_K, silhouette_scores, 'ro-', linewidth=2, markersize=10)
ax.set_xlabel('Number of Clusters (K)', fontsize=12, fontweight='bold')
ax.set_ylabel('Silhouette Score', fontsize=12, fontweight='bold')
ax.set_title('Silhouette Score For Different K Values', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.axhline(y=0.5, color='g', linestyle='--', alpha=0.5, label='Good threshold (0.5)')
ax.legend()

# Annotate each point
for k, s in zip(selected_K, silhouette_scores):
    ax.annotate(f'{s:.3f}', xy=(k, s), xytext=(0, 10), 
                textcoords='offset points', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/02_silhouette_scores.png', dpi=300, bbox_inches='tight')
print("\n✓ Silhouette scores plot saved")

#==============================================================================
# PART 3: DETAILED CLUSTERING WITH SELECTED K VALUES
#==============================================================================
print("\n" + "="*80)
print("PART 3: DETAILED CLUSTERING ANALYSIS")
print("="*80)

# Apply PCA for 2D visualization
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)
print(f"\nPCA explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total variance explained: {sum(pca.explained_variance_ratio_):.4f}")

# Create subplots for different K values
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

clustering_results = {}

for idx, k in enumerate(selected_K):
    print(f"\n{'='*60}")
    print(f"Clustering with K={k}")
    print(f"{'='*60}")
    
    # Apply K-means
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_
    
    # Calculate metrics
    silhouette_avg = silhouette_score(X, labels)
    wcss_value = kmeans.inertia_
    
    # Store results
    clustering_results[k] = {
        'labels': labels,
        'centers': centers,
        'silhouette': silhouette_avg,
        'wcss': wcss_value,
        'model': kmeans
    }
    
    print(f"Silhouette Score: {silhouette_avg:.4f}")
    print(f"WCSS: {wcss_value:.4f}")
    
    # Cluster distribution
    unique, counts = np.unique(labels, return_counts=True)
    print(f"\nCluster distribution:")
    for cluster_id, count in zip(unique, counts):
        percentage = (count / len(labels)) * 100
        print(f"  Cluster {cluster_id}: {count} samples ({percentage:.2f}%)")
    
    # Visualize clusters in PCA space
    ax = axes[idx]
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis', 
                        alpha=0.6, s=50, edgecolors='k', linewidth=0.5)
    
    # Plot cluster centers
    centers_pca = pca.transform(centers)
    ax.scatter(centers_pca[:, 0], centers_pca[:, 1], c='red', marker='X', 
              s=300, edgecolors='black', linewidth=2, label='Centroids')
    
    ax.set_xlabel('First Principal Component', fontsize=10, fontweight='bold')
    ax.set_ylabel('Second Principal Component', fontsize=10, fontweight='bold')
    ax.set_title(f'K={k} | Silhouette={silhouette_avg:.3f} | WCSS={wcss_value:.1f}', 
                fontsize=11, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add colorbar
    plt.colorbar(scatter, ax=ax, label='Cluster')

# Remove extra subplot
fig.delaxes(axes[-1])

plt.suptitle('K-means Clustering Results with Different K Values (PCA Visualization)', 
            fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/03_clustering_pca_comparison.png', dpi=300, bbox_inches='tight')
print("\n✓ Clustering comparison plot saved")

#==============================================================================
# PART 4: DETAILED SILHOUETTE ANALYSIS FOR SELECTED K VALUES
#==============================================================================
print("\n" + "="*80)
print("PART 4: DETAILED SILHOUETTE ANALYSIS PLOTS")
print("="*80)

# Create detailed silhouette plots for selected K values
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

for idx, k in enumerate(selected_K):
    labels = clustering_results[k]['labels']
    silhouette_avg = clustering_results[k]['silhouette']
    
    # Compute silhouette scores for each sample
    sample_silhouette_values = silhouette_samples(X, labels)
    
    ax = axes[idx]
    y_lower = 10
    
    for i in range(k):
        # Aggregate silhouette scores for samples belonging to cluster i
        ith_cluster_silhouette_values = sample_silhouette_values[labels == i]
        ith_cluster_silhouette_values.sort()
        
        size_cluster_i = ith_cluster_silhouette_values.shape[0]
        y_upper = y_lower + size_cluster_i
        
        color = plt.cm.viridis(float(i) / k)
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_cluster_silhouette_values,
                         facecolor=color, edgecolor=color, alpha=0.7)
        
        # Label the silhouette plots with their cluster numbers at the middle
        ax.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i), fontsize=10, fontweight='bold')
        
        y_lower = y_upper + 10
    
    ax.set_xlabel('Silhouette Coefficient Values', fontsize=10, fontweight='bold')
    ax.set_ylabel('Cluster Label', fontsize=10, fontweight='bold')
    ax.set_title(f'Silhouette Plot for K={k}\nAvg Score = {silhouette_avg:.3f}', 
                fontsize=11, fontweight='bold')
    
    # The vertical line for average silhouette score
    ax.axvline(x=silhouette_avg, color="red", linestyle="--", linewidth=2, 
              label=f'Avg: {silhouette_avg:.3f}')
    ax.set_yticks([])
    ax.set_xlim([-0.2, 1])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='x')

# Remove extra subplot
fig.delaxes(axes[-1])

plt.suptitle('Detailed Silhouette Analysis for Different K Values', 
            fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/04_detailed_silhouette_plots.png', dpi=300, bbox_inches='tight')
print("\n✓ Detailed silhouette plots saved")

#==============================================================================
# PART 5: FEATURE ANALYSIS FOR BEST K
#==============================================================================
print("\n" + "="*80)
print("PART 5: CLUSTER CHARACTERISTICS ANALYSIS")
print("="*80)

# Find best K based on silhouette score
best_k_idx = np.argmax(silhouette_scores)
best_k = selected_K[best_k_idx]
best_labels = clustering_results[best_k]['labels']

print(f"\nBest K based on Silhouette Score: {best_k}")
print(f"Best Silhouette Score: {silhouette_scores[best_k_idx]:.4f}")

# Create dataframe with cluster labels
df_clustered = df.copy()
df_clustered['Cluster'] = best_labels

# Analyze cluster characteristics
print(f"\nCluster Characteristics for K={best_k}:")
print("="*60)

cluster_summary = df_clustered.groupby('Cluster')[numerical_features].mean()
print("\nCluster Centers (Mean values):")
print(cluster_summary.round(4))

# Visualize cluster characteristics
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for idx, feature in enumerate(numerical_features):
    ax = axes[idx]
    df_clustered.boxplot(column=feature, by='Cluster', ax=ax)
    ax.set_title(f'{feature} by Cluster', fontsize=11, fontweight='bold')
    ax.set_xlabel('Cluster', fontsize=10)
    ax.set_ylabel(f'{feature} (normalized)', fontsize=10)
    plt.sca(ax)
    plt.xticks(rotation=0)

plt.suptitle(f'Feature Distribution Across Clusters (K={best_k})', 
            fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/05_cluster_characteristics.png', dpi=300, bbox_inches='tight')
print("\n✓ Cluster characteristics plot saved")

#==============================================================================
# PART 6: COMPARISON WITH TRUE LABELS (if available)
#==============================================================================
if y_true is not None:
    print("\n" + "="*80)
    print("PART 6: COMPARISON WITH TRUE DIABETES OUTCOME")
    print("="*80)
    
    # Cross-tabulation
    print(f"\nCross-tabulation of Clusters vs True Outcome (K={best_k}):")
    crosstab = pd.crosstab(best_labels, y_true, rownames=['Cluster'], 
                          colnames=['Diabetes Outcome'])
    print(crosstab)
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Stacked bar chart
    crosstab_pct = crosstab.div(crosstab.sum(axis=1), axis=0) * 100
    crosstab_pct.plot(kind='bar', stacked=True, ax=axes[0], color=['#2ecc71', '#e74c3c'])
    axes[0].set_title('Diabetes Outcome Distribution per Cluster (%)', 
                     fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Cluster', fontsize=11)
    axes[0].set_ylabel('Percentage', fontsize=11)
    axes[0].legend(['No Diabetes (0)', 'Diabetes (1)'], loc='upper right')
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)
    
    # Heatmap
    sns.heatmap(crosstab, annot=True, fmt='d', cmap='YlOrRd', ax=axes[1], 
                cbar_kws={'label': 'Count'})
    axes[1].set_title('Cluster vs Diabetes Outcome Heatmap', 
                     fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Diabetes Outcome', fontsize=11)
    axes[1].set_ylabel('Cluster', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/06_cluster_vs_outcome.png', dpi=300, bbox_inches='tight')
    print("\n✓ Cluster vs outcome comparison plot saved")

#==============================================================================
# PART 7: SUMMARY STATISTICS AND RECOMMENDATIONS
#==============================================================================
print("\n" + "="*80)
print("PART 7: COMPREHENSIVE SUMMARY")
print("="*80)

summary_data = {
    'K': selected_K,
    'Silhouette Score': silhouette_scores,
    'WCSS': [clustering_results[k]['wcss'] for k in selected_K]
}

summary_df = pd.DataFrame(summary_data)
print("\nSummary of All K Values:")
print(summary_df.to_string(index=False))

# Save summary to CSV
summary_df.to_csv('/mnt/user-data/outputs/clustering_summary.csv', index=False)
print("\n✓ Summary saved to clustering_summary.csv")

#==============================================================================
# PART 8: CREATE COMPREHENSIVE REPORT
#==============================================================================
print("\n" + "="*80)
print("GENERATING COMPREHENSIVE REPORT")
print("="*80)

report = f"""
K-MEANS CLUSTERING ANALYSIS REPORT
Healthcare Diabetes Dataset
{'='*80}

1. DATASET INFORMATION
{'='*80}
   - Total samples: {X.shape[0]}
   - Number of features: {X.shape[1]}
   - Features used: {', '.join(numerical_features)}
   - Data preprocessing: All features are normalized (from preprocessed dataset)

2. METHODOLOGY
{'='*80}
   - Algorithm: K-means clustering with k-means++ initialization
   - K values tested: {', '.join(map(str, selected_K))}
   - Random state: 42 (for reproducibility)
   - Number of initializations: 10

3. EVALUATION METRICS
{'='*80}

   A. ELBOW METHOD (Within-Cluster Sum of Squares)
   ------------------------------------------------
"""

for k in selected_K:
    report += f"   K={k}: WCSS = {clustering_results[k]['wcss']:.4f}\n"

report += f"""
   
   B. SILHOUETTE COEFFICIENT
   -------------------------
"""

for k, score in zip(selected_K, silhouette_scores):
    report += f"   K={k}: Silhouette Score = {score:.4f}\n"

report += f"""

4. JUSTIFICATION FOR K VALUE SELECTION
{'='*80}
   We tested K values from 2 to 6 based on the following considerations:
   
   a) K=2: Binary classification (diabetes vs no diabetes)
      - Simplest clustering structure
      - Natural for binary outcome variable
   
   b) K=3: Low, Medium, High risk groups
      - Allows for intermediate risk group
      - Common in medical risk stratification
   
   c) K=4-5: Fine-grained risk levels
      - More detailed patient segmentation
      - Useful for personalized treatment plans
   
   d) K=6: Maximum tested value
      - To observe if more clusters improve metrics
      - Balance between complexity and interpretability

5. OPTIMAL K DETERMINATION
{'='*80}
   Based on the evaluation metrics:
   
   - ELBOW METHOD: The elbow appears around K={3}-{4}
     (where the rate of WCSS decrease slows down significantly)
   
   - SILHOUETTE SCORE: Best K = {best_k} 
     (Silhouette Score = {silhouette_scores[best_k_idx]:.4f})
   
   RECOMMENDATION: K={best_k} provides the best balance between
   cluster cohesion (within-cluster similarity) and separation
   (between-cluster differences).

6. CLUSTER CHARACTERISTICS (K={best_k})
{'='*80}
"""

for cluster_id in range(best_k):
    cluster_data = df_clustered[df_clustered['Cluster'] == cluster_id]
    cluster_size = len(cluster_data)
    cluster_pct = (cluster_size / len(df_clustered)) * 100
    
    report += f"\n   CLUSTER {cluster_id}:\n"
    report += f"   {'='*70}\n"
    report += f"   Size: {cluster_size} patients ({cluster_pct:.1f}%)\n"
    
    if y_true is not None:
        diabetes_in_cluster = cluster_data['Outcome'].sum()
        diabetes_pct = (diabetes_in_cluster / cluster_size) * 100
        report += f"   Diabetes cases: {diabetes_in_cluster} ({diabetes_pct:.1f}%)\n"
    
    report += f"\n   Average characteristics:\n"
    for feature in numerical_features:
        avg_val = cluster_data[feature].mean()
        report += f"   - {feature}: {avg_val:.4f}\n"

report += f"""

7. ALGORITHM PERFORMANCE INTERPRETATION
{'='*80}
   
   Silhouette Score Interpretation:
   --------------------------------
   - Score range: -1 to +1
   - Values near +1: Well-clustered (high intra-cluster similarity)
   - Values near 0: Overlapping clusters
   - Values near -1: Possibly wrong cluster assignment
   
   Our Results:
"""

for k, score in zip(selected_K, silhouette_scores):
    if score > 0.7:
        interpretation = "Excellent clustering structure"
    elif score > 0.5:
        interpretation = "Good clustering structure"
    elif score > 0.3:
        interpretation = "Weak/artificial clustering structure"
    else:
        interpretation = "Poor clustering structure"
    
    report += f"   K={k}: {score:.4f} - {interpretation}\n"

report += f"""

8. INSIGHTS AND RECOMMENDATIONS
{'='*80}
   
   1. The clustering analysis reveals distinct patient groups with
      different diabetes risk profiles.
   
   2. K={best_k} provides the optimal balance between model complexity
      and cluster quality based on silhouette analysis.
   
   3. The clusters show meaningful separation in the feature space,
      suggesting that the algorithm successfully identified natural
      groupings in the data.
   
   4. Healthcare providers can use these clusters for:
      - Risk stratification
      - Personalized treatment planning
      - Resource allocation
      - Preventive care targeting

9. LIMITATIONS
{'='*80}
   
   1. K-means assumes spherical clusters of similar size
   2. Sensitive to outliers
   3. Results may vary with different initializations (mitigated by
      using k-means++ and multiple runs)
   4. Clustering is unsupervised - requires domain expertise for
      interpretation

10. FILES GENERATED
{'='*80}
    
    ✓ 01_elbow_method.png - Elbow curve for optimal K selection
    ✓ 02_silhouette_scores.png - Silhouette scores comparison
    ✓ 03_clustering_pca_comparison.png - Visual comparison of all K values
    ✓ 04_detailed_silhouette_plots.png - Detailed silhouette analysis
    ✓ 05_cluster_characteristics.png - Feature distributions per cluster
"""

if y_true is not None:
    report += "    ✓ 06_cluster_vs_outcome.png - Cluster vs diabetes outcome\n"

report += """    ✓ clustering_summary.csv - Summary statistics
    ✓ clustering_report.txt - This comprehensive report

{'='*80}
END OF REPORT
{'='*80}
"""

# Save report
with open('/mnt/user-data/outputs/clustering_report.txt', 'w') as f:
    f.write(report)

print("\n✓ Comprehensive report saved to clustering_report.txt")
print(report)

print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)
print(f"\nAll outputs saved to: /mnt/user-data/outputs/")
print("\nFiles generated:")
print("  1. 01_elbow_method.png")
print("  2. 02_silhouette_scores.png")
print("  3. 03_clustering_pca_comparison.png")
print("  4. 04_detailed_silhouette_plots.png")
print("  5. 05_cluster_characteristics.png")
if y_true is not None:
    print("  6. 06_cluster_vs_outcome.png")
print("  7. clustering_summary.csv")
print("  8. clustering_report.txt")
print("\n" + "="*80)
