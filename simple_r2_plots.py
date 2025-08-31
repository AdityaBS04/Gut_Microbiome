import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def create_simple_plots():
    """
    Create simple, fast visualizations for R² analysis
    """
    print("Loading R² results and creating plots...")
    
    # Load results
    results_df = pd.read_csv('quick_r2_results.csv')
    print(f"Loaded {len(results_df)} features")
    
    # Set style
    plt.style.use('default')
    
    # Create 4 essential plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Top 15 features bar chart
    top_15 = results_df.head(15)
    colors = ['red' if r > 0.01 else 'blue' for r in top_15['r2_score']]
    
    axes[0, 0].barh(range(len(top_15)), top_15['r2_score'], color=colors, alpha=0.7)
    axes[0, 0].set_yticks(range(len(top_15)))
    axes[0, 0].set_yticklabels([f"{taxon.replace('taxon_', '')}" for taxon in top_15['taxon_id']], fontsize=9)
    axes[0, 0].set_xlabel('R² Score')
    axes[0, 0].set_title('Top 15 Features by R² Score')
    axes[0, 0].invert_yaxis()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. R² distribution histogram
    axes[0, 1].hist(results_df['r2_score'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 1].axvline(x=0.01, color='red', linestyle='--', label='R² = 0.01')
    axes[0, 1].set_xlabel('R² Score')
    axes[0, 1].set_ylabel('Number of Features')
    axes[0, 1].set_title('Distribution of R² Scores')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Correlation vs R² scatter
    axes[1, 0].scatter(results_df['correlation'], results_df['r2_score'], alpha=0.6, s=15, color='green')
    axes[1, 0].set_xlabel('Correlation Coefficient')
    axes[1, 0].set_ylabel('R² Score')
    axes[1, 0].set_title('Correlation vs R² Score')
    axes[1, 0].axvline(x=0, color='black', linestyle='-', alpha=0.3)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. P-value vs R² (significant features highlighted)
    colors = ['red' if p < 0.05 else 'gray' for p in results_df['p_value']]
    axes[1, 1].scatter(results_df['p_value'], results_df['r2_score'], c=colors, alpha=0.6, s=15)
    axes[1, 1].axvline(x=0.05, color='red', linestyle='--', label='p = 0.05')
    axes[1, 1].set_xlabel('P-value')
    axes[1, 1].set_ylabel('R² Score')
    axes[1, 1].set_title('R² vs P-value (Red = Significant)')
    axes[1, 1].set_xscale('log')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('r2_analysis_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Main plots saved as 'r2_analysis_plots.png'")
    
    # Create detailed plot for top 6 features
    create_top_features_plot(results_df)

def create_top_features_plot(results_df):
    """
    Create box plots for top 6 features
    """
    print("Creating detailed plots for top 6 features...")
    
    # Load original data
    data = pd.read_csv('reorganized_microbiome_data.csv')
    
    # Get top 6 features
    top_6 = results_df.head(6)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, (_, feature) in enumerate(top_6.iterrows()):
        taxon_id = feature['taxon_id']
        r2_score = feature['r2_score']
        p_value = feature['p_value']
        
        # Get data
        abundance = data[taxon_id].values
        disease_status = data['has_disease'].values
        
        # Separate healthy and disease
        healthy_data = abundance[disease_status == 0]
        disease_data = abundance[disease_status == 1]
        
        # Create box plot
        box_data = [healthy_data, disease_data]
        bp = axes[i].boxplot(box_data, labels=['Healthy', 'Disease'], patch_artist=True)
        
        # Color boxes
        bp['boxes'][0].set_facecolor('lightgreen')
        bp['boxes'][1].set_facecolor('lightcoral')
        
        # Set titles and labels
        axes[i].set_ylabel('Relative Abundance')
        axes[i].set_title(f'Taxon {taxon_id.replace("taxon_", "")}\nR²={r2_score:.4f}, p={p_value:.4f}')
        axes[i].grid(True, alpha=0.3)
        
        # Add means as text
        h_mean = np.mean(healthy_data)
        d_mean = np.mean(disease_data)
        axes[i].text(0.05, 0.95, f'H: {h_mean:.4f}\nD: {d_mean:.4f}', 
                     transform=axes[i].transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('top_6_features_boxplots.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Top 6 features boxplots saved as 'top_6_features_boxplots.png'")

def print_summary():
    """
    Print key findings summary
    """
    results_df = pd.read_csv('quick_r2_results.csv')
    
    print("\n" + "="*60)
    print("R² ANALYSIS SUMMARY")
    print("="*60)
    
    print(f"Total features analyzed: {len(results_df)}")
    print(f"Features with R² > 0.01: {sum(results_df['r2_score'] > 0.01)}")
    print(f"Significant features (p < 0.05): {sum(results_df['is_significant'])}")
    print(f"Max R² score: {results_df['r2_score'].max():.6f}")
    
    print(f"\nTop 5 features:")
    for i, (_, row) in enumerate(results_df.head(5).iterrows()):
        print(f"{i+1}. {row['taxon_id']}: R²={row['r2_score']:.4f}, p={row['p_value']:.4f}")

if __name__ == "__main__":
    print("Creating R² Analysis Graphs...")
    print("="*50)
    
    create_simple_plots()
    print_summary()
    
    print("\n" + "="*50)
    print("GRAPHS CREATED!")
    print("="*50)
    print("Files generated:")
    print("1. r2_analysis_plots.png - Main analysis plots")
    print("2. top_6_features_boxplots.png - Detailed feature comparisons")