import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def quick_r2_analysis():
    """
    Efficient R² analysis for microbiome data
    """
    print("Loading reorganized microbiome data...")
    
    # Load the data
    data = pd.read_csv('reorganized_microbiome_data.csv')
    print(f"Data loaded: {data.shape}")
    
    # Get target variable
    y = data['has_disease'].values
    
    # Get all taxonomic columns
    taxon_columns = [col for col in data.columns if col.startswith('taxon_')]
    print(f"Found {len(taxon_columns)} taxonomic features")
    
    # Initialize results
    results = []
    
    print("Processing features in batches for efficiency...")
    
    # Process in batches for efficiency
    batch_size = 100
    for i in range(0, len(taxon_columns), batch_size):
        batch_cols = taxon_columns[i:i+batch_size]
        batch_num = (i // batch_size) + 1
        total_batches = (len(taxon_columns) + batch_size - 1) // batch_size
        
        print(f"Processing batch {batch_num}/{total_batches} ({len(batch_cols)} features)")
        
        for col in batch_cols:
            X = data[col].values
            
            # Quick filtering - skip features with too many zeros
            non_zero_count = np.sum(X > 0)
            if non_zero_count < 5:  # Skip features with less than 5 non-zero values
                continue
            
            try:
                # Remove infinite values
                mask = np.isfinite(X) & np.isfinite(y)
                X_clean = X[mask]
                y_clean = y[mask]
                
                if len(X_clean) < 10:  # Skip if too few samples
                    continue
                
                # Calculate correlation (faster than full regression)
                correlation, p_value = stats.pearsonr(X_clean, y_clean)
                r2_approx = correlation ** 2
                
                # Only do full regression for promising features
                if abs(correlation) > 0.05:  # Only if correlation is meaningful
                    X_reshaped = X_clean.reshape(-1, 1)
                    model = LinearRegression()
                    model.fit(X_reshaped, y_clean)
                    y_pred = model.predict(X_reshaped)
                    r2_exact = max(r2_score(y_clean, y_pred), 0.0)
                else:
                    r2_exact = r2_approx
                
                # Calculate additional stats
                disease_mask = y_clean == 1
                healthy_mask = y_clean == 0
                
                disease_mean = np.mean(X_clean[disease_mask]) if np.sum(disease_mask) > 0 else 0
                healthy_mean = np.mean(X_clean[healthy_mask]) if np.sum(healthy_mask) > 0 else 0
                
                results.append({
                    'taxon_id': col,
                    'r2_score': r2_exact,
                    'p_value': p_value,
                    'correlation': correlation,
                    'disease_mean': disease_mean,
                    'healthy_mean': healthy_mean,
                    'mean_difference': disease_mean - healthy_mean,
                    'non_zero_count': non_zero_count,
                    'non_zero_percentage': (non_zero_count / len(X)) * 100,
                    'is_significant': p_value < 0.05
                })
                
            except Exception as e:
                continue
    
    # Convert to DataFrame and sort
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('r2_score', ascending=False)
    
    print(f"\nQuick R² Analysis Complete!")
    print(f"Features processed: {len(results_df)} out of {len(taxon_columns)}")
    print(f"Features with R² > 0.01: {sum(results_df['r2_score'] > 0.01)}")
    print(f"Features with R² > 0.05: {sum(results_df['r2_score'] > 0.05)}")
    print(f"Features with R² > 0.10: {sum(results_df['r2_score'] > 0.10)}")
    print(f"Significant features (p < 0.05): {sum(results_df['is_significant'])}")
    
    # Save results
    results_df.to_csv('quick_r2_results.csv', index=False)
    print(f"Results saved to 'quick_r2_results.csv'")
    
    # Show top 20 features
    print("\n" + "="*80)
    print("TOP 20 FEATURES BY R² SCORE")
    print("="*80)
    
    top_20 = results_df.head(20)
    print(f"{'Rank':<5} {'Taxon ID':<15} {'R²':<10} {'P-value':<12} {'Correlation':<12} {'Disease Mean':<12} {'Healthy Mean':<12}")
    print("-" * 80)
    
    for idx, (_, row) in enumerate(top_20.iterrows()):
        print(f"{idx+1:<5} {row['taxon_id'].replace('taxon_', ''):<15} {row['r2_score']:<10.6f} {row['p_value']:<12.6f} {row['correlation']:<12.6f} {row['disease_mean']:<12.4f} {row['healthy_mean']:<12.4f}")
    
    # Create summary statistics
    summary_stats = {
        'total_features_analyzed': len(results_df),
        'total_features_in_dataset': len(taxon_columns),
        'max_r2_score': results_df['r2_score'].max(),
        'mean_r2_score': results_df['r2_score'].mean(),
        'features_r2_gt_0.01': sum(results_df['r2_score'] > 0.01),
        'features_r2_gt_0.05': sum(results_df['r2_score'] > 0.05),
        'features_r2_gt_0.10': sum(results_df['r2_score'] > 0.10),
        'significant_features_count': sum(results_df['is_significant']),
        'features_positive_correlation': sum(results_df['correlation'] > 0),
        'features_negative_correlation': sum(results_df['correlation'] < 0)
    }
    
    summary_df = pd.DataFrame([summary_stats])
    summary_df.to_csv('quick_r2_summary.csv', index=False)
    print(f"\nSummary saved to 'quick_r2_summary.csv'")
    
    return results_df

if __name__ == "__main__":
    print("Starting Quick R² Analysis")
    print("="*50)
    
    results = quick_r2_analysis()
    
    print("\n" + "="*50)
    print("ANALYSIS COMPLETE!")
    print("="*50)