import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def create_r2_visualizations():
    """
    Create comprehensive visualizations for R² analysis results
    """
    print("Loading R² analysis results...")
    
    # Load results
    results_df = pd.read_csv('quick_r2_results.csv')
    print(f"Loaded {len(results_df)} features with R² results")
    
    # Set plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create comprehensive visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Distribution of R² scores
    axes[0, 0].hist(results_df['r2_score'], bins=30, alpha=0.7, edgecolor='black', color='skyblue')
    axes[0, 0].set_xlabel('R² Score')
    axes[0, 0].set_ylabel('Number of Features')
    axes[0, 0].set_title('Distribution of R² Scores')
    axes[0, 0].axvline(x=0.01, color='red', linestyle='--', label='R² = 0.01')
    axes[0, 0].axvline(x=0.05, color='orange', linestyle='--', label='R² = 0.05')
    axes[0, 0].legend()
    
    # 2. Top 15 features by R² score
    top_15 = results_df.head(15)
    y_pos = np.arange(len(top_15))
    colors = ['red' if r > 0.01 else 'blue' for r in top_15['r2_score']]
    
    axes[0, 1].barh(y_pos, top_15['r2_score'], color=colors, alpha=0.7)
    axes[0, 1].set_yticks(y_pos)
    axes[0, 1].set_yticklabels([f"taxon_{taxon.replace('taxon_', '')}" for taxon in top_15['taxon_id']], fontsize=8)
    axes[0, 1].set_xlabel('R² Score')
    axes[0, 1].set_title('Top 15 Features by R² Score')
    axes[0, 1].invert_yaxis()
    
    # 3. R² vs P-value scatter plot
    colors = ['red' if p < 0.05 else 'blue' for p in results_df['p_value']]
    axes[0, 2].scatter(results_df['p_value'], results_df['r2_score'], c=colors, alpha=0.6, s=20)
    axes[0, 2].set_xlabel('P-value (log scale)')
    axes[0, 2].set_ylabel('R² Score')
    axes[0, 2].set_title('R² Score vs P-value')
    axes[0, 2].axvline(x=0.05, color='red', linestyle='--', alpha=0.7, label='p = 0.05')
    axes[0, 2].set_xscale('log')
    axes[0, 2].legend()
    
    # 4. Correlation vs R² score
    axes[1, 0].scatter(results_df['correlation'], results_df['r2_score'], alpha=0.6, s=20, color='green')
    axes[1, 0].set_xlabel('Correlation Coefficient')
    axes[1, 0].set_ylabel('R² Score')
    axes[1, 0].set_title('Correlation vs R² Score')
    axes[1, 0].axvline(x=0, color='black', linestyle='-', alpha=0.3)
    
    # 5. Mean abundance difference (Disease - Healthy) for top features
    significant_features = results_df[results_df['is_significant']].head(15)
    if len(significant_features) > 0:
        colors = ['green' if diff > 0 else 'red' for diff in significant_features['mean_difference']]
        axes[1, 1].barh(range(len(significant_features)), significant_features['mean_difference'], color=colors, alpha=0.7)
        axes[1, 1].set_yticks(range(len(significant_features)))
        axes[1, 1].set_yticklabels([f"taxon_{taxon.replace('taxon_', '')}" for taxon in significant_features['taxon_id']], fontsize=8)
        axes[1, 1].set_xlabel('Mean Abundance Difference (Disease - Healthy)')
        axes[1, 1].set_title('Top Significant Features: Abundance Difference')
        axes[1, 1].invert_yaxis()
        axes[1, 1].axvline(x=0, color='black', linestyle='-', alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, 'No significant features\nto display', 
                        horizontalalignment='center', verticalalignment='center',
                        transform=axes[1, 1].transAxes, fontsize=12)
        axes[1, 1].set_title('Abundance Difference (No Significant Features)')
    
    # 6. Feature prevalence vs R² score
    axes[1, 2].scatter(results_df['non_zero_percentage'], results_df['r2_score'], alpha=0.6, s=20, color='purple')
    axes[1, 2].set_xlabel('Feature Prevalence (%)')
    axes[1, 2].set_ylabel('R² Score')
    axes[1, 2].set_title('Feature Prevalence vs R² Score')
    
    plt.tight_layout()
    plt.savefig('r2_analysis_visualizations.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Comprehensive visualization saved as 'r2_analysis_visualizations.png'")
    
    # Create detailed plots for top features
    create_detailed_feature_plots(results_df)

def create_detailed_feature_plots(results_df):
    """
    Create detailed plots for the top performing features
    """
    print("Creating detailed plots for top features...")
    
    # Load original data for detailed analysis
    data = pd.read_csv('reorganized_microbiome_data.csv')
    
    # Get top 6 features
    top_features = results_df.head(6)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, (_, feature) in enumerate(top_features.iterrows()):
        taxon_id = feature['taxon_id']
        r2_score = feature['r2_score']
        p_value = feature['p_value']
        
        # Get feature data
        feature_data = data[taxon_id].values
        disease_status = data['has_disease'].values
        
        # Create box plot
        disease_data = feature_data[disease_status == 1]
        healthy_data = feature_data[disease_status == 0]
        
        box_data = [healthy_data, disease_data]
        labels = ['Healthy', 'Disease']
        colors = ['lightgreen', 'lightcoral']
        
        bp = axes[i].boxplot(box_data, labels=labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        axes[i].set_ylabel('Relative Abundance')
        axes[i].set_title(f'{taxon_id.replace("taxon_", "Taxon ")}\nR² = {r2_score:.4f}, p = {p_value:.4f}')
        axes[i].grid(True, alpha=0.3)
        
        # Add statistical annotation
        healthy_mean = np.mean(healthy_data)
        disease_mean = np.mean(disease_data)
        axes[i].text(0.02, 0.98, f'Healthy: μ={healthy_mean:.4f}\nDisease: μ={disease_mean:.4f}', 
                     transform=axes[i].transAxes, verticalalignment='top', fontsize=8,
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('top_features_detailed.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Detailed feature plots saved as 'top_features_detailed.png'")

def print_detailed_summary(results_df):
    """
    Print detailed summary of the analysis
    """
    print("\n" + "="*80)
    print("DETAILED R² ANALYSIS SUMMARY")
    print("="*80)
    
    print(f"Total features analyzed: {len(results_df)}")
    print(f"Features with R² > 0.001: {sum(results_df['r2_score'] > 0.001)}")
    print(f"Features with R² > 0.01: {sum(results_df['r2_score'] > 0.01)}")
    print(f"Features with R² > 0.05: {sum(results_df['r2_score'] > 0.05)}")
    print(f"Features with R² > 0.10: {sum(results_df['r2_score'] > 0.10)}")
    print(f"Statistically significant features (p < 0.05): {sum(results_df['is_significant'])}")
    
    print(f"\nBest performing feature:")
    best = results_df.iloc[0]
    print(f"  Taxon ID: {best['taxon_id']}")
    print(f"  R² Score: {best['r2_score']:.6f}")
    print(f"  P-value: {best['p_value']:.6f}")
    print(f"  Correlation: {best['correlation']:.6f}")
    print(f"  Disease Mean: {best['disease_mean']:.6f}")
    print(f"  Healthy Mean: {best['healthy_mean']:.6f}")
    
    print(f"\nCorrelation analysis:")
    pos_corr = sum(results_df['correlation'] > 0)
    neg_corr = sum(results_df['correlation'] < 0)
    print(f"  Features with positive correlation: {pos_corr}")
    print(f"  Features with negative correlation: {neg_corr}")
    
    # Top features that are higher in disease vs healthy
    disease_enriched = results_df[results_df['mean_difference'] > 0].head(5)
    print(f"\nTop 5 features enriched in disease samples:")
    for _, feature in disease_enriched.iterrows():
        print(f"  {feature['taxon_id']}: R²={feature['r2_score']:.4f}, diff={feature['mean_difference']:.4f}")
    
    # Top features that are lower in disease vs healthy  
    healthy_enriched = results_df[results_df['mean_difference'] < 0].head(5)
    print(f"\nTop 5 features enriched in healthy samples:")
    for _, feature in healthy_enriched.iterrows():
        print(f"  {feature['taxon_id']}: R²={feature['r2_score']:.4f}, diff={feature['mean_difference']:.4f}")

if __name__ == "__main__":
    print("Creating R² Analysis Visualizations")
    print("="*50)
    
    # Load and process data
    results_df = pd.read_csv('quick_r2_results.csv')
    
    # Create visualizations
    create_r2_visualizations()
    
    # Print detailed summary
    print_detailed_summary(results_df)
    
    print("\n" + "="*50)
    print("VISUALIZATION COMPLETE!")
    print("="*50)
    print("Files generated:")
    print("1. r2_analysis_visualizations.png - Comprehensive R² analysis plots")
    print("2. top_features_detailed.png - Detailed plots of top 6 features")