#!/usr/bin/env python3
"""
R² Analysis Summary for Disease Classification Text Model
Comprehensive analysis of prediction accuracy results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def analyze_r2_results():
    """Analyze and summarize R² testing results"""
    
    # Load results
    try:
        df = pd.read_csv('quick_r2_results.csv')
    except:
        print("Error: quick_r2_results.csv not found. Run quick_r2_test.py first.")
        return
    
    print("R² TESTING ANALYSIS FOR DISEASE CLASSIFICATION TEXT MODEL")
    print("=" * 70)
    
    # Clean data (remove NaN values for analysis)
    df_clean_rf = df.dropna(subset=['RandomForest_R2'])
    df_clean_ridge = df.dropna(subset=['Ridge_R2'])
    
    # Filter out extreme outliers for Ridge (likely overfitting/numerical issues)
    df_clean_ridge = df_clean_ridge[df_clean_ridge['Ridge_R2'] > -1000]
    
    print(f"Total diseases tested: {len(df)}")
    print(f"Valid Random Forest results: {len(df_clean_rf)}")
    print(f"Valid Ridge results (filtered): {len(df_clean_ridge)}")
    
    # Random Forest Analysis
    print(f"\nRANDOM FOREST PERFORMANCE:")
    print("-" * 40)
    
    rf_scores = df_clean_rf['RandomForest_R2']
    print(f"Mean R²: {rf_scores.mean():.3f}")
    print(f"Median R²: {rf_scores.median():.3f}")
    print(f"Best R²: {rf_scores.max():.3f}")
    print(f"Worst R²: {rf_scores.min():.3f}")
    print(f"Standard deviation: {rf_scores.std():.3f}")
    
    # Performance categories
    excellent = (rf_scores >= 0.8).sum()
    good = ((rf_scores >= 0.6) & (rf_scores < 0.8)).sum()
    fair = ((rf_scores >= 0.3) & (rf_scores < 0.6)).sum()
    poor = (rf_scores < 0.3).sum()
    
    print(f"\nPerformance Categories:")
    print(f"  Excellent (R² >= 0.8): {excellent} diseases")
    print(f"  Good (0.6 <= R² < 0.8): {good} diseases")
    print(f"  Fair (0.3 <= R² < 0.6): {fair} diseases")
    print(f"  Poor (R² < 0.3): {poor} diseases")
    
    # Top performers
    print(f"\nTOP 5 PERFORMING DISEASES:")
    print("-" * 40)
    top_5 = df_clean_rf.nlargest(5, 'RandomForest_R2')
    for i, row in top_5.iterrows():
        print(f"{row['Disease']:35s}: R² = {row['RandomForest_R2']:.3f} ({row['N_Samples']} samples)")
    
    # Bottom performers (for improvement opportunities)
    print(f"\nLOWEST 5 PERFORMING DISEASES:")
    print("-" * 40)
    bottom_5 = df_clean_rf.nsmallest(5, 'RandomForest_R2')
    for i, row in bottom_5.iterrows():
        print(f"{row['Disease']:35s}: R² = {row['RandomForest_R2']:.3f} ({row['N_Samples']} samples)")
    
    # Ridge Regression Analysis (where applicable)
    print(f"\nRIDGE REGRESSION PERFORMANCE (filtered outliers):")
    print("-" * 40)
    
    ridge_scores = df_clean_ridge['Ridge_R2']
    if len(ridge_scores) > 0:
        print(f"Mean R²: {ridge_scores.mean():.3f}")
        print(f"Median R²: {ridge_scores.median():.3f}")
        print(f"Best R²: {ridge_scores.max():.3f}")
        print(f"Worst R²: {ridge_scores.min():.3f}")
        
        # Ridge top performers
        print(f"\nTop 3 Ridge Performers:")
        top_3_ridge = df_clean_ridge.nlargest(3, 'Ridge_R2')
        for i, row in top_3_ridge.iterrows():
            print(f"  {row['Disease']:30s}: R² = {row['Ridge_R2']:.3f}")
    
    # Sample size analysis
    print(f"\nSAMPLE SIZE IMPACT ANALYSIS:")
    print("-" * 40)
    
    # Correlation between sample size and R² performance
    correlation = df_clean_rf['N_Samples'].corr(df_clean_rf['RandomForest_R2'])
    print(f"Correlation (Sample Size vs R²): {correlation:.3f}")
    
    # Group by sample size
    small_samples = df_clean_rf[df_clean_rf['N_Samples'] < 30]
    large_samples = df_clean_rf[df_clean_rf['N_Samples'] >= 30]
    
    print(f"\nSmall datasets (<30 samples): {len(small_samples)} diseases")
    if len(small_samples) > 0:
        print(f"  Average R²: {small_samples['RandomForest_R2'].mean():.3f}")
    
    print(f"Large datasets (>=30 samples): {len(large_samples)} diseases")
    if len(large_samples) > 0:
        print(f"  Average R²: {large_samples['RandomForest_R2'].mean():.3f}")
    
    # Species diversity analysis
    print(f"\nSPECIES DIVERSITY IMPACT:")
    print("-" * 40)
    
    diversity_corr = df_clean_rf['N_Species'].corr(df_clean_rf['RandomForest_R2'])
    print(f"Correlation (Species Count vs R²): {diversity_corr:.3f}")
    
    high_diversity = df_clean_rf[df_clean_rf['N_Species'] >= 500]
    low_diversity = df_clean_rf[df_clean_rf['N_Species'] < 500]
    
    print(f"\nHigh diversity (>=500 species): {len(high_diversity)} diseases")
    if len(high_diversity) > 0:
        print(f"  Average R²: {high_diversity['RandomForest_R2'].mean():.3f}")
    
    print(f"Low diversity (<500 species): {len(low_diversity)} diseases")
    if len(low_diversity) > 0:
        print(f"  Average R²: {low_diversity['RandomForest_R2'].mean():.3f}")
    
    # Target species analysis
    print(f"\nTARGET SPECIES ANALYSIS:")
    print("-" * 40)
    
    target_species_counts = df['Target_Species'].value_counts()
    print("Most common target species:")
    for species, count in target_species_counts.head().items():
        avg_r2 = df[df['Target_Species'] == species]['RandomForest_R2'].mean()
        print(f"  {species:20s}: {count} diseases, avg R² = {avg_r2:.3f}")
    
    # Recommendations
    print(f"\nRECOMMENDATIONS FOR IMPROVEMENT:")
    print("=" * 70)
    
    print("1. EXCELLENT PERFORMERS (R² >= 0.8):")
    excellent_diseases = df_clean_rf[df_clean_rf['RandomForest_R2'] >= 0.8]['Disease'].tolist()
    print(f"   - {len(excellent_diseases)} diseases show excellent predictability")
    print(f"   - These models can be used confidently for classification")
    print(f"   - Diseases: {', '.join(excellent_diseases)}")
    
    print(f"\n2. IMPROVEMENT OPPORTUNITIES (R² < 0.3):")
    poor_diseases = df_clean_rf[df_clean_rf['RandomForest_R2'] < 0.3]['Disease'].tolist()
    if poor_diseases:
        print(f"   - {len(poor_diseases)} diseases need model improvement")
        print(f"   - Consider: more features, different algorithms, data preprocessing")
        print(f"   - Diseases: {', '.join(poor_diseases)}")
    else:
        print("   - No diseases with poor performance (<0.3 R²)")
    
    print(f"\n3. GENERAL RECOMMENDATIONS:")
    print("   - Random Forest generally outperforms Ridge Regression")
    print("   - Diseases with more samples tend to have better predictions")
    print("   - Consider ensemble methods for improved accuracy")
    print("   - Feature engineering could boost performance for struggling diseases")
    
    # Model deployment readiness
    deployable = df_clean_rf[df_clean_rf['RandomForest_R2'] >= 0.6]
    print(f"\n4. DEPLOYMENT READINESS:")
    print(f"   - {len(deployable)}/{len(df_clean_rf)} diseases ready for deployment (R² >= 0.6)")
    print(f"   - Overall success rate: {len(deployable)/len(df_clean_rf)*100:.1f}%")
    
    return df_clean_rf

def create_r2_visualizations(df):
    """Create visualization plots for R² analysis"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: R² distribution
    rf_scores = df['RandomForest_R2'].dropna()
    axes[0,0].hist(rf_scores, bins=15, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0,0].axvline(rf_scores.mean(), color='red', linestyle='--', label=f'Mean: {rf_scores.mean():.3f}')
    axes[0,0].set_xlabel('R² Score')
    axes[0,0].set_ylabel('Number of Diseases')
    axes[0,0].set_title('Distribution of R² Scores (Random Forest)')
    axes[0,0].legend()
    axes[0,0].grid(alpha=0.3)
    
    # Plot 2: R² vs Sample Size
    axes[0,1].scatter(df['N_Samples'], df['RandomForest_R2'], alpha=0.7, color='green')
    axes[0,1].set_xlabel('Number of Samples')
    axes[0,1].set_ylabel('R² Score')
    axes[0,1].set_title('R² Score vs Sample Size')
    axes[0,1].grid(alpha=0.3)
    
    # Add correlation text
    corr = df['N_Samples'].corr(df['RandomForest_R2'])
    axes[0,1].text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=axes[0,1].transAxes, 
                   bbox=dict(boxstyle="round", facecolor='white', alpha=0.8))
    
    # Plot 3: R² vs Species Diversity
    axes[1,0].scatter(df['N_Species'], df['RandomForest_R2'], alpha=0.7, color='purple')
    axes[1,0].set_xlabel('Number of Species')
    axes[1,0].set_ylabel('R² Score')
    axes[1,0].set_title('R² Score vs Species Diversity')
    axes[1,0].grid(alpha=0.3)
    
    corr_species = df['N_Species'].corr(df['RandomForest_R2'])
    axes[1,0].text(0.05, 0.95, f'Correlation: {corr_species:.3f}', transform=axes[1,0].transAxes,
                   bbox=dict(boxstyle="round", facecolor='white', alpha=0.8))
    
    # Plot 4: Top performers bar chart
    top_10 = df.nlargest(10, 'RandomForest_R2')
    disease_names = [name.replace('_', ' ')[:20] for name in top_10['Disease']]
    axes[1,1].barh(range(len(top_10)), top_10['RandomForest_R2'], color='orange', alpha=0.7)
    axes[1,1].set_yticks(range(len(top_10)))
    axes[1,1].set_yticklabels(disease_names, fontsize=8)
    axes[1,1].set_xlabel('R² Score')
    axes[1,1].set_title('Top 10 Diseases by R² Score')
    axes[1,1].grid(alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('r2_analysis_visualizations.png', dpi=300, bbox_inches='tight')
    print(f"\n+ Visualizations saved to: r2_analysis_visualizations.png")
    plt.show()

if __name__ == "__main__":
    df_results = analyze_r2_results()
    if df_results is not None:
        create_r2_visualizations(df_results)
        print(f"\n" + "=" * 70)
        print("R² ANALYSIS COMPLETE")
        print("Files generated:")
        print("  - quick_r2_results.csv (raw results)")  
        print("  - r2_analysis_visualizations.png (charts)")
        print("=" * 70)