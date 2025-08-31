import pandas as pd

def extract_significant_features():
    """
    Extract and display top 50 significant features
    """
    print("Loading R² results...")
    
    # Load results
    results_df = pd.read_csv('quick_r2_results.csv')
    print(f"Loaded {len(results_df)} features")
    
    # Filter significant features (p < 0.05)
    significant_features = results_df[results_df['p_value'] < 0.05].copy()
    significant_features = significant_features.sort_values('p_value')
    
    print(f"Found {len(significant_features)} features with p < 0.05")
    
    # Get top 50 or all if less than 50
    if len(significant_features) >= 50:
        top_50 = significant_features.head(50)
        print("Showing TOP 50 MOST SIGNIFICANT FEATURES:")
    else:
        top_50 = significant_features
        print(f"Showing ALL {len(top_50)} SIGNIFICANT FEATURES:")
    
    print("\n" + "="*120)
    print("TOP SIGNIFICANT TAXONOMIC FEATURES (p < 0.05)")
    print("="*120)
    
    print(f"{'Rank':<4} {'Taxon ID':<12} {'P-value':<12} {'R² Score':<10} {'Correlation':<10} {'Disease Mean':<12} {'Healthy Mean':<12} {'Difference':<12} {'Significance'}")
    print("-" * 120)
    
    for i, (_, row) in enumerate(top_50.iterrows()):
        # Determine significance level
        if row['p_value'] < 0.001:
            sig_level = "***"
        elif row['p_value'] < 0.01:
            sig_level = "**"
        else:
            sig_level = "*"
        
        taxon_clean = row['taxon_id'].replace('taxon_', '')
        
        print(f"{i+1:<4} {taxon_clean:<12} {row['p_value']:<12.6f} {row['r2_score']:<10.6f} {row['correlation']:<10.4f} "
              f"{row['disease_mean']:<12.6f} {row['healthy_mean']:<12.6f} {row['mean_difference']:<12.6f} {sig_level}")
    
    # Save results
    top_50.to_csv('top_50_significant_taxa.csv', index=False)
    
    # Summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(f"Total features analyzed: {len(results_df)}")
    print(f"Significant features (p < 0.05): {len(significant_features)}")
    print(f"Highly significant (p < 0.01): {sum(significant_features['p_value'] < 0.01)}")
    print(f"Very highly significant (p < 0.001): {sum(significant_features['p_value'] < 0.001)}")
    
    print(f"\nMost significant feature:")
    if len(significant_features) > 0:
        best = significant_features.iloc[0]
        print(f"  Taxon ID: {best['taxon_id'].replace('taxon_', '')}")
        print(f"  P-value: {best['p_value']:.8f}")
        print(f"  R² Score: {best['r2_score']:.6f}")
        print(f"  Effect: {'Higher in healthy' if best['mean_difference'] < 0 else 'Higher in disease'}")
    
    # Pattern analysis
    print(f"\nPattern Analysis:")
    depleted_in_disease = sum(significant_features['mean_difference'] < 0)
    enriched_in_disease = sum(significant_features['mean_difference'] > 0)
    
    print(f"  Taxa depleted in disease (protective): {depleted_in_disease}")
    print(f"  Taxa enriched in disease (pathogenic): {enriched_in_disease}")
    
    if depleted_in_disease > enriched_in_disease:
        print("  → Primary pattern: MICROBIOME DEPLETION in disease")
    else:
        print("  → Primary pattern: PATHOGENIC ENRICHMENT in disease")
    
    print(f"\nResults saved to 'top_50_significant_taxa.csv'")
    
    return top_50

if __name__ == "__main__":
    print("Extracting Significant Features")
    print("="*50)
    
    top_features = extract_significant_features()
    
    print("\n" + "="*50)
    print("EXTRACTION COMPLETE!")
    print("="*50)