#!/usr/bin/env python3
"""
Quick & Simple Column Importance Tests for Microbiome Data
==========================================================

Fast tests to identify which columns are most important for prediction.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

def analyze_dataset(file_path):
    """
    Simple and fast analysis of a single dataset.
    Returns key insights about column importance.
    """
    print(f"\n{'='*60}")
    print(f"ANALYZING: {file_path}")
    print(f"{'='*60}")
    
    # Load data
    df = pd.read_csv(file_path)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    results = {
        'file': file_path,
        'shape': df.shape,
        'columns': {}
    }
    
    target = 'relative_abundance'
    
    print(f"\n1. BASIC COLUMN PROPERTIES:")
    print("-" * 40)
    
    for col in df.columns:
        if col == target:
            continue
            
        col_info = {
            'dtype': str(df[col].dtype),
            'unique': df[col].nunique(),
            'missing_pct': (df[col].isnull().sum() / len(df)) * 100,
            'is_constant': df[col].nunique() <= 1
        }
        
        print(f"{col:20s}: {col_info['dtype']:10s} | Unique: {col_info['unique']:4d} | Missing: {col_info['missing_pct']:5.1f}% | Constant: {col_info['is_constant']}")
        
        results['columns'][col] = col_info
    
    print(f"\n2. CORRELATION WITH TARGET ({target}):")
    print("-" * 50)
    
    correlations = []
    
    for col in df.columns:
        if col == target:
            continue
            
        try:
            if df[col].dtype in ['int64', 'float64'] and df[col].notna().sum() > 10:
                # Numeric correlation
                valid_mask = df[col].notna() & df[target].notna()
                if valid_mask.sum() > 10:
                    corr, p_val = stats.pearsonr(df[col][valid_mask], df[target][valid_mask])
                    method = 'Pearson'
                else:
                    corr, p_val = np.nan, np.nan
                    method = 'No data'
            else:
                # For categorical, encode and use Spearman
                if df[col].notna().sum() > 10:
                    # Simple encoding: sort unique values and assign numbers
                    unique_vals = sorted(df[col].dropna().unique())
                    mapping = {val: i for i, val in enumerate(unique_vals)}
                    encoded = df[col].map(mapping)
                    
                    valid_mask = encoded.notna() & df[target].notna()
                    if valid_mask.sum() > 10:
                        corr, p_val = stats.spearmanr(encoded[valid_mask], df[target][valid_mask])
                        method = 'Spearman'
                    else:
                        corr, p_val = np.nan, np.nan
                        method = 'No data'
                else:
                    corr, p_val = np.nan, np.nan
                    method = 'Insufficient data'
            
            is_significant = p_val < 0.05 if not np.isnan(p_val) else False
            abs_corr = abs(corr) if not np.isnan(corr) else 0
            
            correlations.append({
                'column': col,
                'correlation': corr,
                'p_value': p_val,
                'abs_correlation': abs_corr,
                'significant': is_significant,
                'method': method
            })
            
            results['columns'][col]['correlation'] = corr
            results['columns'][col]['corr_p_value'] = p_val
            results['columns'][col]['corr_significant'] = is_significant
            
        except Exception as e:
            correlations.append({
                'column': col,
                'correlation': np.nan,
                'p_value': np.nan,
                'abs_correlation': 0,
                'significant': False,
                'method': f'Error: {str(e)[:20]}...'
            })
    
    # Sort by absolute correlation
    correlations.sort(key=lambda x: x['abs_correlation'], reverse=True)
    
    print(f"{'Column':<25} {'Correlation':<12} {'P-value':<10} {'Significant':<11} {'Method':<15}")
    print("-" * 80)
    
    for corr_info in correlations:
        col = corr_info['column']
        corr = corr_info['correlation']
        p_val = corr_info['p_value']
        sig = 'Yes' if corr_info['significant'] else 'No'
        method = corr_info['method']
        
        corr_str = f"{corr:.4f}" if not np.isnan(corr) else "N/A"
        p_str = f"{p_val:.4f}" if not np.isnan(p_val) else "N/A"
        
        print(f"{col:<25} {corr_str:<12} {p_str:<10} {sig:<11} {method:<15}")
    
    print(f"\n3. INFORMATION CONTENT ANALYSIS:")
    print("-" * 40)
    
    info_scores = []
    
    for col in df.columns:
        if col == target:
            continue
            
        score = 0
        reasons = []
        
        col_info = results['columns'][col]
        
        # Score based on uniqueness (but not too unique)
        unique_ratio = col_info['unique'] / len(df)
        if 0.01 < unique_ratio < 0.8:  # Good balance
            score += 2
            reasons.append("Good uniqueness")
        elif unique_ratio <= 0.01:
            score -= 2
            reasons.append("Too few unique values")
        elif unique_ratio >= 0.8:
            score -= 1
            reasons.append("Too many unique values")
        
        # Score based on missing data
        if col_info['missing_pct'] < 10:
            score += 2
            reasons.append("Low missing data")
        elif col_info['missing_pct'] < 50:
            score += 1
            reasons.append("Moderate missing data")
        else:
            score -= 2
            reasons.append("High missing data")
        
        # Score based on correlation
        if col_info.get('corr_significant', False):
            abs_corr = abs(col_info.get('correlation', 0))
            if abs_corr > 0.1:
                score += 3
                reasons.append("Strong correlation")
            elif abs_corr > 0.05:
                score += 2
                reasons.append("Moderate correlation")
            else:
                score += 1
                reasons.append("Weak correlation")
        
        # Penalize constant columns
        if col_info['is_constant']:
            score -= 5
            reasons.append("Constant values")
        
        info_scores.append({
            'column': col,
            'score': score,
            'reasons': reasons
        })
        
        results['columns'][col]['info_score'] = score
        results['columns'][col]['reasons'] = reasons
    
    # Sort by information score
    info_scores.sort(key=lambda x: x['score'], reverse=True)
    
    print(f"{'Column':<25} {'Score':<6} {'Reasons':<50}")
    print("-" * 85)
    
    for info in info_scores:
        reasons_str = "; ".join(info['reasons'][:3])  # Limit to first 3 reasons
        print(f"{info['column']:<25} {info['score']:<6} {reasons_str:<50}")
    
    print(f"\n4. FINAL RECOMMENDATIONS:")
    print("-" * 30)
    
    # Categorize columns
    high_value = [info for info in info_scores if info['score'] >= 3]
    medium_value = [info for info in info_scores if 0 <= info['score'] < 3]
    low_value = [info for info in info_scores if info['score'] < 0]
    
    print(f"\nHIGH VALUE COLUMNS ({len(high_value)}) - Use these for modeling:")
    for info in high_value:
        print(f"   + {info['column']:<20} (score: {info['score']})")
    
    print(f"\nMEDIUM VALUE COLUMNS ({len(medium_value)}) - Consider including:")
    for info in medium_value:
        print(f"   o {info['column']:<20} (score: {info['score']})")
    
    print(f"\nLOW VALUE COLUMNS ({len(low_value)}) - Probably exclude:")
    for info in low_value:
        print(f"   - {info['column']:<20} (score: {info['score']})")
    
    results['recommendations'] = {
        'high_value': [info['column'] for info in high_value],
        'medium_value': [info['column'] for info in medium_value],
        'low_value': [info['column'] for info in low_value]
    }
    
    return results

def compare_datasets(file_list, max_files=5):
    """
    Quick comparison across multiple datasets to find consistently important columns.
    """
    print(f"\n{'='*80}")
    print(f"CROSS-DATASET COMPARISON ({min(len(file_list), max_files)} files)")
    print(f"{'='*80}")
    
    all_results = []
    
    for i, file_path in enumerate(file_list[:max_files]):
        try:
            result = analyze_dataset(file_path)
            all_results.append(result)
        except Exception as e:
            print(f"Error analyzing {file_path}: {e}")
            continue
    
    if len(all_results) < 2:
        print("Need at least 2 datasets for comparison.")
        return
    
    # Find common high-value columns
    common_high = None
    common_medium = None
    
    for result in all_results:
        high_cols = set(result['recommendations']['high_value'])
        medium_cols = set(result['recommendations']['medium_value'])
        
        if common_high is None:
            common_high = high_cols
            common_medium = medium_cols
        else:
            common_high = common_high.intersection(high_cols)
            common_medium = common_medium.intersection(medium_cols)
    
    print(f"\nCONSISTENTLY HIGH VALUE COLUMNS:")
    if common_high:
        for col in common_high:
            print(f"   + {col}")
    else:
        print("   (No columns are consistently high value across all datasets)")
    
    print(f"\nCONSISTENTLY MEDIUM VALUE COLUMNS:")
    if common_medium:
        for col in common_medium:
            print(f"   + {col}")
    else:
        print("   (No columns are consistently medium value across all datasets)")
    
    # Show column frequency analysis
    all_columns = {}
    
    for result in all_results:
        for col, info in result['columns'].items():
            if col not in all_columns:
                all_columns[col] = {
                    'appearances': 0,
                    'avg_score': 0,
                    'scores': []
                }
            
            all_columns[col]['appearances'] += 1
            if 'info_score' in info:
                all_columns[col]['scores'].append(info['info_score'])
    
    # Calculate averages
    for col, info in all_columns.items():
        if info['scores']:
            info['avg_score'] = np.mean(info['scores'])
            info['std_score'] = np.std(info['scores'])
    
    # Sort by average score
    sorted_columns = sorted(all_columns.items(), key=lambda x: x[1]['avg_score'], reverse=True)
    
    print(f"\nCOLUMN IMPORTANCE ACROSS ALL DATASETS:")
    print("-" * 70)
    print(f"{'Column':<25} {'Avg Score':<10} {'Std':<6} {'Frequency':<10}")
    print("-" * 70)
    
    for col, info in sorted_columns[:15]:  # Top 15
        freq_str = f"{info['appearances']}/{len(all_results)}"
        std_str = f"{info.get('std_score', 0):.1f}"
        print(f"{col:<25} {info['avg_score']:<10.2f} {std_str:<6} {freq_str:<10}")
    
    return all_results

def create_summary_visualization(results_list):
    """
    Create a simple visualization of the results.
    """
    print(f"\nCREATING SUMMARY VISUALIZATION...")
    
    # Collect data for plotting
    all_scores = {}
    
    for result in results_list:
        for col, info in result['columns'].items():
            if 'info_score' in info:
                if col not in all_scores:
                    all_scores[col] = []
                all_scores[col].append(info['info_score'])
    
    # Calculate averages
    avg_scores = {col: np.mean(scores) for col, scores in all_scores.items() if scores}
    
    # Sort and take top 10
    top_columns = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)[:10]
    
    # Create bar plot
    plt.figure(figsize=(12, 6))
    columns, scores = zip(*top_columns)
    
    bars = plt.bar(range(len(columns)), scores)
    
    # Color bars by score
    for i, bar in enumerate(bars):
        if scores[i] >= 3:
            bar.set_color('green')
        elif scores[i] >= 0:
            bar.set_color('orange')
        else:
            bar.set_color('red')
    
    plt.xlabel('Columns')
    plt.ylabel('Average Importance Score')
    plt.title('Top 10 Most Important Columns Across Datasets')
    plt.xticks(range(len(columns)), columns, rotation=45, ha='right')
    
    # Add score labels on bars
    for i, score in enumerate(scores):
        plt.text(i, score + 0.1, f'{score:.1f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('column_importance_summary.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Visualization saved as 'column_importance_summary.png'")

if __name__ == "__main__":
    # Get available CSV files
    import glob
    csv_files = glob.glob("*.csv")
    
    # Filter disease files (exclude summary files)
    disease_files = [f for f in csv_files if not f.startswith(('disease_', 'r2_', 'quick_', 'sample_'))]
    
    if not disease_files:
        print("No disease CSV files found!")
        exit()
    
    print(f"Found {len(disease_files)} disease datasets")
    
    # Show available files
    print("\nAvailable files:")
    for i, f in enumerate(disease_files[:10], 1):
        print(f"  {i:2d}. {f}")
    if len(disease_files) > 10:
        print(f"  ... and {len(disease_files) - 10} more files")
    
    # Analyze first file in detail
    print(f"\n{'='*80}")
    print("DETAILED ANALYSIS OF FIRST DATASET")
    print(f"{'='*80}")
    
    first_result = analyze_dataset(disease_files[0])
    
    # Compare across multiple datasets if available
    if len(disease_files) > 1:
        all_results = compare_datasets(disease_files, max_files=3)
        
        if all_results and len(all_results) > 1:
            create_summary_visualization(all_results)
    
    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE!")
    print(f"{'='*80}")
    print("\nQuick Summary:")
    print("• Focus on HIGH VALUE columns for your machine learning models")
    print("• MEDIUM VALUE columns can be included for additional context")
    print("• LOW VALUE columns should generally be excluded")
    print("• Always validate these findings with domain knowledge!")