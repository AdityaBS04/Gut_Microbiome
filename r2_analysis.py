import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

def calculate_r2_for_feature(X, y):
    """
    Calculate R² score for a single feature predicting the target variable
    
    Parameters:
    X: Feature values (independent variable)
    y: Target values (dependent variable - has_disease)
    
    Returns:
    r2_score, p_value, correlation_coefficient
    """
    try:
        # Remove any infinite or NaN values
        mask = np.isfinite(X) & np.isfinite(y)
        X_clean = X[mask]
        y_clean = y[mask]
        
        if len(X_clean) < 2:
            return 0.0, 1.0, 0.0
        
        # Reshape for sklearn
        X_reshaped = X_clean.reshape(-1, 1)
        
        # Fit linear regression
        model = LinearRegression()
        model.fit(X_reshaped, y_clean)
        
        # Predict and calculate R²
        y_pred = model.predict(X_reshaped)
        r2 = r2_score(y_clean, y_pred)
        
        # Calculate correlation and p-value
        correlation, p_value = stats.pearsonr(X_clean, y_clean)
        
        return max(r2, 0.0), p_value, correlation
        
    except Exception as e:
        return 0.0, 1.0, 0.0

def analyze_microbiome_r2():
    """
    Perform R² analysis on all taxonomic features vs has_disease
    """
    print("Loading reorganized microbiome data...")
    
    # Load the data
    data = pd.read_csv('reorganized_microbiome_data.csv')
    print(f"Data loaded: {data.shape}")
    
    # Get target variable
    y = data['has_disease'].values
    
    # Get all taxonomic columns (those starting with 'taxon_')
    taxon_columns = [col for col in data.columns if col.startswith('taxon_')]
    print(f"Found {len(taxon_columns)} taxonomic features")
    
    # Initialize results storage
    results = []
    
    print("Calculating R² scores for each taxonomic feature...")
    
    # Calculate R² for each taxonomic feature
    for col in tqdm(taxon_columns, desc="Processing features"):
        X = data[col].values
        
        # Calculate R² and statistics
        r2, p_value, correlation = calculate_r2_for_feature(X, y)
        
        # Calculate additional statistics
        feature_mean = np.mean(X)
        feature_std = np.std(X)
        feature_max = np.max(X)
        feature_min = np.min(X)
        non_zero_count = np.sum(X > 0)
        non_zero_percentage = (non_zero_count / len(X)) * 100
        
        # Mean values for disease vs healthy
        disease_mask = y == 1
        healthy_mask = y == 0
        
        disease_mean = np.mean(X[disease_mask]) if np.sum(disease_mask) > 0 else 0
        healthy_mean = np.mean(X[healthy_mask]) if np.sum(healthy_mask) > 0 else 0
        
        results.append({
            'taxon_id': col,
            'r2_score': r2,
            'p_value': p_value,
            'correlation': correlation,
            'feature_mean': feature_mean,
            'feature_std': feature_std,
            'feature_max': feature_max,
            'feature_min': feature_min,
            'non_zero_count': non_zero_count,
            'non_zero_percentage': non_zero_percentage,
            'disease_mean': disease_mean,
            'healthy_mean': healthy_mean,
            'mean_difference': disease_mean - healthy_mean,
            'is_significant': p_value < 0.05
        })
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    
    # Sort by R² score (descending)
    results_df = results_df.sort_values('r2_score', ascending=False)
    
    print(f"\nR² Analysis Complete!")
    print(f"Total features analyzed: {len(results_df)}")
    print(f"Features with R² > 0.01: {sum(results_df['r2_score'] > 0.01)}")
    print(f"Features with R² > 0.05: {sum(results_df['r2_score'] > 0.05)}")
    print(f"Features with R² > 0.10: {sum(results_df['r2_score'] > 0.10)}")
    print(f"Statistically significant features (p < 0.05): {sum(results_df['is_significant'])}")
    
    return results_df

def create_visualizations(results_df):
    """
    Create visualizations of the R² analysis results
    """
    print("\nCreating visualizations...")
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create a comprehensive visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Distribution of R² scores
    axes[0, 0].hist(results_df['r2_score'], bins=50, alpha=0.7, edgecolor='black')
    axes[0, 0].set_xlabel('R² Score')
    axes[0, 0].set_ylabel('Number of Features')
    axes[0, 0].set_title('Distribution of R² Scores')
    axes[0, 0].axvline(x=0.05, color='red', linestyle='--', label='R² = 0.05')
    axes[0, 0].legend()
    
    # 2. Top 20 features by R² score
    top_20 = results_df.head(20)
    y_pos = np.arange(len(top_20))
    axes[0, 1].barh(y_pos, top_20['r2_score'])
    axes[0, 1].set_yticks(y_pos)
    axes[0, 1].set_yticklabels([f"{taxon.replace('taxon_', '')}..." for taxon in top_20['taxon_id']], fontsize=8)
    axes[0, 1].set_xlabel('R² Score')
    axes[0, 1].set_title('Top 20 Features by R² Score')
    axes[0, 1].invert_yaxis()
    
    # 3. R² vs P-value scatter plot
    colors = ['red' if p < 0.05 else 'blue' for p in results_df['p_value']]
    axes[0, 2].scatter(results_df['p_value'], results_df['r2_score'], c=colors, alpha=0.6, s=10)
    axes[0, 2].set_xlabel('P-value')
    axes[0, 2].set_ylabel('R² Score')
    axes[0, 2].set_title('R² Score vs P-value')
    axes[0, 2].axvline(x=0.05, color='red', linestyle='--', alpha=0.7)
    axes[0, 2].set_xscale('log')
    
    # 4. Correlation vs R² score
    axes[1, 0].scatter(results_df['correlation'], results_df['r2_score'], alpha=0.6, s=10)
    axes[1, 0].set_xlabel('Correlation Coefficient')
    axes[1, 0].set_ylabel('R² Score')
    axes[1, 0].set_title('Correlation vs R² Score')
    
    # 5. Mean abundance difference (Disease - Healthy)
    significant_features = results_df[results_df['is_significant']].head(20)
    axes[1, 1].barh(range(len(significant_features)), significant_features['mean_difference'])
    axes[1, 1].set_yticks(range(len(significant_features)))
    axes[1, 1].set_yticklabels([f"{taxon.replace('taxon_', '')}..." for taxon in significant_features['taxon_id']], fontsize=8)
    axes[1, 1].set_xlabel('Mean Abundance Difference (Disease - Healthy)')
    axes[1, 1].set_title('Top 20 Significant Features: Abundance Difference')
    axes[1, 1].invert_yaxis()
    
    # 6. Feature prevalence (non-zero percentage) vs R² score
    axes[1, 2].scatter(results_df['non_zero_percentage'], results_df['r2_score'], alpha=0.6, s=10)
    axes[1, 2].set_xlabel('Feature Prevalence (%)')
    axes[1, 2].set_ylabel('R² Score')
    axes[1, 2].set_title('Feature Prevalence vs R² Score')
    
    plt.tight_layout()
    plt.savefig('r2_analysis_comprehensive.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Comprehensive visualization saved as 'r2_analysis_comprehensive.png'")

def save_detailed_results(results_df):
    """
    Save detailed results with different filtering criteria
    """
    print("\nSaving detailed results...")
    
    # Save complete results
    results_df.to_csv('r2_analysis_complete_results.csv', index=False)
    print("Complete results saved to 'r2_analysis_complete_results.csv'")
    
    # Save top performing features (R² > 0.01)
    top_features = results_df[results_df['r2_score'] > 0.01]
    top_features.to_csv('r2_analysis_top_features.csv', index=False)
    print(f"Top features (R² > 0.01) saved to 'r2_analysis_top_features.csv' - {len(top_features)} features")
    
    # Save statistically significant features
    significant_features = results_df[results_df['is_significant']]
    significant_features.to_csv('r2_analysis_significant_features.csv', index=False)
    print(f"Significant features (p < 0.05) saved to 'r2_analysis_significant_features.csv' - {len(significant_features)} features")
    
    # Create summary report
    summary_stats = {
        'total_features': len(results_df),
        'max_r2_score': results_df['r2_score'].max(),
        'mean_r2_score': results_df['r2_score'].mean(),
        'median_r2_score': results_df['r2_score'].median(),
        'features_r2_gt_0.01': sum(results_df['r2_score'] > 0.01),
        'features_r2_gt_0.05': sum(results_df['r2_score'] > 0.05),
        'features_r2_gt_0.10': sum(results_df['r2_score'] > 0.10),
        'significant_features': sum(results_df['is_significant']),
        'features_with_positive_correlation': sum(results_df['correlation'] > 0),
        'features_with_negative_correlation': sum(results_df['correlation'] < 0)
    }
    
    # Save summary
    summary_df = pd.DataFrame([summary_stats])
    summary_df.to_csv('r2_analysis_summary.csv', index=False)
    print("Summary statistics saved to 'r2_analysis_summary.csv'")
    
    # Print top 10 features
    print("\n" + "="*60)
    print("TOP 10 FEATURES BY R² SCORE")
    print("="*60)
    
    top_10 = results_df.head(10)
    for idx, row in top_10.iterrows():
        print(f"Rank {idx+1}: {row['taxon_id']}")
        print(f"  R² Score: {row['r2_score']:.6f}")
        print(f"  P-value: {row['p_value']:.6f}")
        print(f"  Correlation: {row['correlation']:.6f}")
        print(f"  Disease Mean: {row['disease_mean']:.4f}")
        print(f"  Healthy Mean: {row['healthy_mean']:.4f}")
        print(f"  Prevalence: {row['non_zero_percentage']:.2f}%")
        print("-" * 40)

if __name__ == "__main__":
    print("Starting R² Analysis of Microbiome Data")
    print("="*50)
    
    # Run the analysis
    results_df = analyze_microbiome_r2()
    
    # Create visualizations
    create_visualizations(results_df)
    
    # Save results
    save_detailed_results(results_df)
    
    print("\n" + "="*50)
    print("R² ANALYSIS COMPLETE!")
    print("="*50)
    print("Files generated:")
    print("1. r2_analysis_complete_results.csv - All features with R² scores")
    print("2. r2_analysis_top_features.csv - Features with R² > 0.01")
    print("3. r2_analysis_significant_features.csv - Features with p < 0.05")
    print("4. r2_analysis_summary.csv - Summary statistics")
    print("5. r2_analysis_comprehensive.png - Visualization plots")