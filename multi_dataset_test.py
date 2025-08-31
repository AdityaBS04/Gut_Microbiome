#!/usr/bin/env python3
"""
Quick Multi-Dataset Column Importance Test
==========================================
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def quick_column_score(df, col, target='relative_abundance'):
    """Calculate a quick importance score for a column."""
    if col == target:
        return 0, "Target column"
    
    # Basic properties
    unique = df[col].nunique()
    missing_pct = (df[col].isnull().sum() / len(df)) * 100
    
    score = 0
    reasons = []
    
    # Uniqueness score
    unique_ratio = unique / len(df)
    if 0.01 < unique_ratio < 0.8:
        score += 3
        reasons.append("Good uniqueness")
    elif unique_ratio <= 0.01:
        score -= 2
        reasons.append("Too few unique values")
    
    # Missing data score
    if missing_pct < 10:
        score += 2
        reasons.append("Low missing data")
    elif missing_pct >= 50:
        score -= 2
        reasons.append("High missing data")
    
    # Correlation score
    try:
        if df[col].dtype in ['int64', 'float64'] and df[col].notna().sum() > 10:
            valid_mask = df[col].notna() & df[target].notna()
            if valid_mask.sum() > 10:
                corr, p_val = stats.pearsonr(df[col][valid_mask], df[target][valid_mask])
            else:
                corr = 0
        else:
            if df[col].notna().sum() > 10:
                unique_vals = sorted(df[col].dropna().unique())
                if len(unique_vals) > 1:
                    mapping = {val: i for i, val in enumerate(unique_vals)}
                    encoded = df[col].map(mapping)
                    
                    valid_mask = encoded.notna() & df[target].notna()
                    if valid_mask.sum() > 10:
                        corr, p_val = stats.spearmanr(encoded[valid_mask], df[target][valid_mask])
                    else:
                        corr = 0
                else:
                    corr = 0
            else:
                corr = 0
                
        abs_corr = abs(corr)
        if abs_corr > 0.05:
            score += 2
            reasons.append(f"Correlation: {abs_corr:.3f}")
        
    except:
        corr = 0
    
    # Constant penalty
    if unique <= 1:
        score -= 5
        reasons.append("Constant values")
    
    return score, "; ".join(reasons)

def analyze_multiple_datasets(file_list, max_files=5):
    """Analyze column importance across multiple datasets."""
    print(f"MULTI-DATASET COLUMN IMPORTANCE ANALYSIS")
    print("=" * 60)
    
    all_scores = {}
    dataset_info = {}
    
    for i, file_path in enumerate(file_list[:max_files]):
        print(f"\nDataset {i+1}: {file_path}")
        
        try:
            df = pd.read_csv(file_path)
            dataset_info[file_path] = {
                'shape': df.shape,
                'columns': list(df.columns)
            }
            
            print(f"  Shape: {df.shape}")
            
            for col in df.columns:
                if col == 'relative_abundance':
                    continue
                
                score, reasons = quick_column_score(df, col)
                
                if col not in all_scores:
                    all_scores[col] = []
                
                all_scores[col].append({
                    'dataset': file_path,
                    'score': score,
                    'reasons': reasons
                })
                
        except Exception as e:
            print(f"  Error: {e}")
            continue
    
    # Calculate summary statistics
    print(f"\n\nCOLUMN IMPORTANCE SUMMARY ACROSS {len(dataset_info)} DATASETS:")
    print("=" * 70)
    print(f"{'Column':<25} {'Avg Score':<10} {'Frequency':<10} {'Best Reasons':<25}")
    print("-" * 70)
    
    column_summary = {}
    
    for col, scores_list in all_scores.items():
        if not scores_list:
            continue
            
        scores = [item['score'] for item in scores_list]
        avg_score = np.mean(scores)
        frequency = len(scores) / len(dataset_info)
        
        # Get the best reasons (from highest scoring dataset)
        best_item = max(scores_list, key=lambda x: x['score'])
        best_reasons = best_item['reasons']
        
        column_summary[col] = {
            'avg_score': avg_score,
            'frequency': frequency,
            'scores': scores,
            'best_reasons': best_reasons
        }
    
    # Sort by average score
    sorted_columns = sorted(column_summary.items(), key=lambda x: x[1]['avg_score'], reverse=True)
    
    for col, info in sorted_columns:
        freq_str = f"{int(info['frequency']*len(dataset_info))}/{len(dataset_info)}"
        reasons = info['best_reasons'][:25] + "..." if len(info['best_reasons']) > 25 else info['best_reasons']
        print(f"{col:<25} {info['avg_score']:<10.1f} {freq_str:<10} {reasons:<25}")
    
    # Final recommendations
    print(f"\nFINAL RECOMMENDATIONS:")
    print("-" * 30)
    
    consistently_high = [col for col, info in column_summary.items() 
                        if info['avg_score'] >= 3 and info['frequency'] >= 0.8]
    
    moderately_useful = [col for col, info in column_summary.items() 
                        if info['avg_score'] >= 1 and col not in consistently_high]
    
    likely_useless = [col for col, info in column_summary.items() 
                     if info['avg_score'] < 1]
    
    print(f"\nCONSISTENTLY HIGH VALUE ({len(consistently_high)}):")
    for col in consistently_high:
        print(f"  + {col}")
    
    print(f"\nMODERATELY USEFUL ({len(moderately_useful)}):")
    for col in moderately_useful:
        print(f"  o {col}")
    
    print(f"\nLIKELY USELESS ({len(likely_useless)}):")
    for col in likely_useless:
        print(f"  - {col}")
    
    return column_summary

if __name__ == "__main__":
    import glob
    
    # Get disease files
    csv_files = glob.glob("*.csv")
    disease_files = [f for f in csv_files if not f.startswith(('disease_', 'r2_', 'quick_', 'sample_'))]
    
    if len(disease_files) >= 3:
        results = analyze_multiple_datasets(disease_files, max_files=3)
        
        print(f"\n\nQUICK TESTING GUIDE:")
        print("=" * 30)
        print("1. Start with CONSISTENTLY HIGH VALUE columns")
        print("2. Add MODERATELY USEFUL columns if you have time")
        print("3. Skip LIKELY USELESS columns completely")
        print("4. Always validate with your domain knowledge!")
        
    else:
        print("Need at least 3 datasets for comparison.")