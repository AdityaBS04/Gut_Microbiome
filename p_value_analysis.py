import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def create_p_value_analysis():
    """
    Create p-value analysis and identify significant features
    """
    print("Loading R² results for p-value analysis...")
    
    # Load results
    results_df = pd.read_csv('quick_r2_results.csv')
    print(f"Loaded {len(results_df)} features")
    
    # Filter significant features (p < 0.05)
    significant_features = results_df[results_df['p_value'] < 0.05].copy()
    significant_features = significant_features.sort_values('p_value')
    
    print(f"Found {len(significant_features)} features with p < 0.05")
    
    # Create p-value visualization
    plt.figure(figsize=(15, 8))
    
    # Plot all p-values
    plt.scatter(range(len(results_df)), results_df['p_value'], 
               alpha=0.6, s=10, color='lightblue', label='All features')
    
    # Highlight significant ones
    significant_indices = results_df[results_df['p_value'] < 0.05].index
    plt.scatter(significant_indices, results_df.loc[significant_indices, 'p_value'], 
               color='red', s=15, alpha=0.8, label='p < 0.05')
    
    # Add significance line
    plt.axhline(y=0.05, color='red', linestyle='--', alpha=0.7, label='p = 0.05')
    
    plt.xlabel('Feature Index')
    plt.ylabel('P-value')
    plt.title('P-values for All Taxonomic Features')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('p_values_scatter.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("P-value scatter plot saved as 'p_values_scatter.png'")
    
    # Create bar chart for top 50 significant features
    if len(significant_features) >= 50:
        top_50 = significant_features.head(50)
    else:
        top_50 = significant_features
    
    plt.figure(figsize=(15, 12))
    y_pos = np.arange(len(top_50))
    
    # Create horizontal bar chart
    bars = plt.barh(y_pos, -np.log10(top_50['p_value']), 
                    color=['darkred' if p < 0.001 else 'red' if p < 0.01 else 'orange' 
                           for p in top_50['p_value']], alpha=0.7)
    
    plt.yticks(y_pos, [f"taxon_{taxon.replace('taxon_', '')}" for taxon in top_50['taxon_id']], 
               fontsize=8)
    plt.xlabel('-log10(P-value)')
    plt.title(f'Top {len(top_50)} Most Significant Features (p < 0.05)')
    plt.gca().invert_yaxis()
    
    # Add significance threshold lines
    plt.axvline(x=-np.log10(0.05), color='orange', linestyle='--', alpha=0.7, label='p = 0.05')
    plt.axvline(x=-np.log10(0.01), color='red', linestyle='--', alpha=0.7, label='p = 0.01')
    plt.axvline(x=-np.log10(0.001), color='darkred', linestyle='--', alpha=0.7, label='p = 0.001')
    
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('top_significant_features.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Top {len(top_50)} significant features chart saved as 'top_significant_features.png'")
    
    return significant_features

def print_top_significant_features(significant_features):
    """
    Print detailed list of top significant features
    """
    print("\n" + "="*100)
    print("TOP 50 MOST SIGNIFICANT TAXONOMIC FEATURES (p < 0.05)")
    print("="*100)
    
    # Get top 50 or all if less than 50
    top_features = significant_features.head(50)
    
    print(f"{'Rank':<4} {'Taxon ID':<15} {'P-value':<12} {'R² Score':<10} {'Correlation':<12} {'Disease Mean':<12} {'Healthy Mean':<12} {'Significance':<12}")
    print("-" * 100)
    
    for i, (_, row) in enumerate(top_features.iterrows()):
        # Determine significance level
        if row['p_value'] < 0.001:
            sig_level = "***"
        elif row['p_value'] < 0.01:
            sig_level = "**"
        elif row['p_value'] < 0.05:
            sig_level = "*"
        else:
            sig_level = ""
        
        print(f"{i+1:<4} {row['taxon_id'].replace('taxon_', ''):<15} {row['p_value']:<12.6f} {row['r2_score']:<10.6f} "
              f"{row['correlation']:<12.6f} {row['disease_mean']:<12.6f} {row['healthy_mean']:<12.6f} {sig_level:<12}")
    
    # Summary statistics
    print("\n" + "="*60)
    print("SIGNIFICANCE SUMMARY")
    print("="*60)
    print(f"Total significant features (p < 0.05): {len(significant_features)}")
    print(f"Highly significant (p < 0.01): {sum(significant_features['p_value'] < 0.01)}")
    print(f"Very highly significant (p < 0.001): {sum(significant_features['p_value'] < 0.001)}")
    
    print(f"\nMost significant feature:")
    best = significant_features.iloc[0]
    print(f"  Taxon ID: {best['taxon_id']}")
    print(f"  P-value: {best['p_value']:.8f}")
    print(f"  R² Score: {best['r2_score']:.6f}")
    print(f"  Correlation: {best['correlation']:.6f}")
    
    # Save to CSV
    top_features.to_csv('top_50_significant_features.csv', index=False)
    print(f"\nTop {len(top_features)} significant features saved to 'top_50_significant_features.csv'")

def create_manhattan_plot(results_df):
    """
    Create a Manhattan-style plot for p-values
    """
    print("Creating Manhattan-style plot...")
    
    plt.figure(figsize=(16, 8))
    
    # Calculate -log10(p-value)
    neg_log_p = -np.log10(results_df['p_value'])
    
    # Create scatter plot
    colors = ['red' if p < 0.05 else 'blue' for p in results_df['p_value']]
    plt.scatter(range(len(results_df)), neg_log_p, c=colors, alpha=0.6, s=8)
    
    # Add significance threshold lines
    plt.axhline(y=-np.log10(0.05), color='red', linestyle='--', alpha=0.7, label='p = 0.05')
    plt.axhline(y=-np.log10(0.01), color='orange', linestyle='--', alpha=0.7, label='p = 0.01')
    plt.axhline(y=-np.log10(0.001), color='purple', linestyle='--', alpha=0.7, label='p = 0.001')
    
    plt.xlabel('Taxonomic Feature Index')
    plt.ylabel('-log10(P-value)')
    plt.title('Manhattan Plot: Statistical Significance of Taxonomic Features')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Annotate top features
    top_5 = results_df.head(5)
    for i, (idx, row) in enumerate(top_5.iterrows()):
        plt.annotate(f"taxon_{row['taxon_id'].replace('taxon_', '')}", 
                    (idx, -np.log10(row['p_value'])),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, alpha=0.8)
    
    plt.tight_layout()
    plt.savefig('manhattan_plot.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Manhattan plot saved as 'manhattan_plot.png'")

if __name__ == "__main__":
    print("Starting P-value Analysis")
    print("="*50)
    
    # Load results and create analysis
    results_df = pd.read_csv('quick_r2_results.csv')
    
    # Create visualizations
    significant_features = create_p_value_analysis()
    create_manhattan_plot(results_df)
    
    # Print detailed results
    print_top_significant_features(significant_features)
    
    print("\n" + "="*50)
    print("P-VALUE ANALYSIS COMPLETE!")
    print("="*50)
    print("Files generated:")
    print("1. p_values_scatter.png - Scatter plot of all p-values")
    print("2. top_significant_features.png - Bar chart of top significant features")
    print("3. manhattan_plot.png - Manhattan-style significance plot")
    print("4. top_50_significant_features.csv - Detailed results CSV")