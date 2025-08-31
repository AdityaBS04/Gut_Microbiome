import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

# Load results
print("Creating simple p-value graph...")
results_df = pd.read_csv('quick_r2_results.csv')

# Get significant features
significant = results_df[results_df['p_value'] < 0.05].sort_values('p_value').head(35)

# Create simple bar chart
plt.figure(figsize=(12, 10))
y_pos = np.arange(len(significant))
colors = ['darkred' if p < 0.001 else 'red' if p < 0.01 else 'orange' for p in significant['p_value']]

plt.barh(y_pos, -np.log10(significant['p_value']), color=colors, alpha=0.7)
plt.yticks(y_pos, [f"taxon_{t.replace('taxon_', '')}" for t in significant['taxon_id']], fontsize=8)
plt.xlabel('-log10(P-value)')
plt.title('All 35 Significant Taxonomic Features (p < 0.05)')
plt.gca().invert_yaxis()

# Add significance lines
plt.axvline(x=-np.log10(0.05), color='orange', linestyle='--', alpha=0.7, label='p = 0.05')
plt.axvline(x=-np.log10(0.01), color='red', linestyle='--', alpha=0.7, label='p = 0.01')
plt.axvline(x=-np.log10(0.001), color='darkred', linestyle='--', alpha=0.7, label='p = 0.001')

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('significant_taxa_pvalues.png', dpi=200, bbox_inches='tight')
print("Graph saved as 'significant_taxa_pvalues.png'")

# Create scatter plot of all p-values
plt.figure(figsize=(12, 6))
plt.scatter(range(len(results_df)), -np.log10(results_df['p_value']), 
           alpha=0.6, s=8, color=['red' if p < 0.05 else 'blue' for p in results_df['p_value']])
plt.axhline(y=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p = 0.05')
plt.xlabel('Feature Index')
plt.ylabel('-log10(P-value)')
plt.title('P-values for All 1325 Taxonomic Features')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('all_pvalues_scatter.png', dpi=200, bbox_inches='tight')
print("Scatter plot saved as 'all_pvalues_scatter.png'")

print("Graphs created successfully!")