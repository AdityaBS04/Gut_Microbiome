#!/usr/bin/env python3
"""
Simple Column Importance Tests - Just One Dataset
=================================================
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def analyze_single_dataset(file_path):
    """Quick analysis of column importance for one dataset."""
    print(f"Analyzing: {file_path}")
    
    # Load data
    df = pd.read_csv(file_path)
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    target = 'relative_abundance'
    results = {}
    
    print(f"\nCOLUMN ANALYSIS:")
    print("-" * 60)
    print(f"{'Column':<25} {'Type':<10} {'Unique':<8} {'Missing%':<10} {'Correlation':<12}")
    print("-" * 60)
    
    for col in df.columns:
        if col == target:
            continue
            
        # Basic properties
        dtype = str(df[col].dtype)
        unique = df[col].nunique()
        missing_pct = (df[col].isnull().sum() / len(df)) * 100
        
        # Calculate correlation
        try:
            if df[col].dtype in ['int64', 'float64'] and df[col].notna().sum() > 10:
                valid_mask = df[col].notna() & df[target].notna()
                if valid_mask.sum() > 10:
                    corr, p_val = stats.pearsonr(df[col][valid_mask], df[target][valid_mask])
                else:
                    corr = np.nan
            else:
                if df[col].notna().sum() > 10:
                    unique_vals = sorted(df[col].dropna().unique())
                    mapping = {val: i for i, val in enumerate(unique_vals)}
                    encoded = df[col].map(mapping)
                    
                    valid_mask = encoded.notna() & df[target].notna()
                    if valid_mask.sum() > 10:
                        corr, p_val = stats.spearmanr(encoded[valid_mask], df[target][valid_mask])
                    else:
                        corr = np.nan
                else:
                    corr = np.nan
                    
        except:
            corr = np.nan
        
        # Calculate importance score
        score = 0
        
        # Uniqueness score (0-3 points)
        unique_ratio = unique / len(df)
        if 0.01 < unique_ratio < 0.8:
            score += 3
        elif 0.001 < unique_ratio <= 0.01:
            score += 1
        
        # Missing data score (0-2 points)
        if missing_pct < 10:
            score += 2
        elif missing_pct < 50:
            score += 1
        
        # Correlation score (0-3 points)
        if not np.isnan(corr):
            abs_corr = abs(corr)
            if abs_corr > 0.1:
                score += 3
            elif abs_corr > 0.05:
                score += 2
            elif abs_corr > 0.01:
                score += 1
        
        # Constant penalty
        if unique <= 1:
            score -= 5
        
        results[col] = {
            'dtype': dtype,
            'unique': unique,
            'missing_pct': missing_pct,
            'correlation': corr,
            'score': score
        }
        
        # Display row
        corr_str = f"{corr:.4f}" if not np.isnan(corr) else "N/A"
        print(f"{col:<25} {dtype:<10} {unique:<8} {missing_pct:<10.1f} {corr_str:<12}")
    
    # Sort by importance score
    sorted_results = sorted(results.items(), key=lambda x: x[1]['score'], reverse=True)
    
    print(f"\nIMPORTANCE RANKING:")
    print("-" * 50)
    print(f"{'Rank':<5} {'Column':<25} {'Score':<7} {'Recommendation':<15}")
    print("-" * 50)
    
    for rank, (col, info) in enumerate(sorted_results, 1):
        score = info['score']
        
        if score >= 4:
            recommendation = "HIGH - Use"
        elif score >= 1:
            recommendation = "MEDIUM - Maybe"
        else:
            recommendation = "LOW - Skip"
        
        print(f"{rank:<5} {col:<25} {score:<7} {recommendation:<15}")
    
    # Summary recommendations
    high_value = [col for col, info in results.items() if info['score'] >= 4]
    medium_value = [col for col, info in results.items() if 1 <= info['score'] < 4]
    low_value = [col for col, info in results.items() if info['score'] < 1]
    
    print(f"\nSUMMARY RECOMMENDATIONS:")
    print("-" * 30)
    print(f"HIGH VALUE ({len(high_value)}): {high_value}")
    print(f"MEDIUM VALUE ({len(medium_value)}): {medium_value}")
    print(f"LOW VALUE ({len(low_value)}): {low_value}")
    
    return results

if __name__ == "__main__":
    # Analyze the first dataset
    import glob
    csv_files = glob.glob("*.csv")
    disease_files = [f for f in csv_files if not f.startswith(('disease_', 'r2_', 'quick_', 'sample_'))]
    
    if disease_files:
        print("SIMPLE COLUMN IMPORTANCE TEST")
        print("=" * 50)
        results = analyze_single_dataset(disease_files[0])
        
        print(f"\nKEY INSIGHTS:")
        print("=" * 20)
        print("- Columns with score >= 4: Most important for modeling")
        print("- Columns with score 1-3: May provide additional context")
        print("- Columns with score < 1: Likely not useful")
        print("- Focus on high correlation + good uniqueness + low missing data")
    else:
        print("No disease files found!")