#!/usr/bin/env python3
"""
Simple and Fast Column Importance Tests for Microbiome Data
===========================================================

This script performs quick statistical tests to identify important columns
in microbiome datasets for disease prediction.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.feature_selection import SelectKBest, f_classif, chi2, mutual_info_classif
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class ColumnImportanceAnalyzer:
    def __init__(self, data_file):
        """Initialize with a single dataset file."""
        self.data_file = data_file
        self.data = None
        self.results = {}
        
    def load_data(self):
        """Load and prepare the dataset."""
        print(f"Loading: {self.data_file}")
        self.data = pd.read_csv(self.data_file)
        print(f"Shape: {self.data.shape}")
        print(f"Columns: {list(self.data.columns)}")
        return self.data
    
    def basic_statistics(self):
        """Test 1: Basic statistical properties of each column."""
        print("\n" + "="*50)
        print("TEST 1: BASIC COLUMN STATISTICS")
        print("="*50)
        
        stats_results = {}
        
        for col in self.data.columns:
            if col == 'relative_abundance':  # Skip target for now
                continue
                
            stats_results[col] = {
                'dtype': str(self.data[col].dtype),
                'unique_values': self.data[col].nunique(),
                'missing_pct': (self.data[col].isnull().sum() / len(self.data)) * 100,
                'is_constant': self.data[col].nunique() <= 1
            }
            
            # For numeric columns
            if self.data[col].dtype in ['int64', 'float64']:
                stats_results[col].update({
                    'mean': self.data[col].mean(),
                    'std': self.data[col].std(),
                    'range': self.data[col].max() - self.data[col].min()
                })
        
        # Display results
        df_stats = pd.DataFrame(stats_results).T
        print("\nColumn Statistics Summary:")
        print(df_stats.to_string())
        
        self.results['basic_stats'] = df_stats
        return df_stats
    
    def correlation_analysis(self):
        """Test 2: Correlation with abundance (target variable)."""
        print("\n" + "="*50)
        print("TEST 2: CORRELATION WITH ABUNDANCE")
        print("="*50)
        
        correlations = {}
        target = 'relative_abundance'
        
        for col in self.data.columns:
            if col == target:
                continue
                
            try:
                if self.data[col].dtype in ['int64', 'float64']:
                    # Pearson correlation for numeric
                    corr, p_value = stats.pearsonr(
                        self.data[col].dropna(), 
                        self.data.loc[self.data[col].notna(), target]
                    )
                    method = 'Pearson'
                else:
                    # Spearman for categorical (encoded as numeric)
                    le = LabelEncoder()
                    encoded_col = le.fit_transform(self.data[col].astype(str))
                    corr, p_value = stats.spearmanr(encoded_col, self.data[target])
                    method = 'Spearman'
                
                correlations[col] = {
                    'correlation': corr,
                    'p_value': p_value,
                    'method': method,
                    'significant': p_value < 0.05,
                    'abs_correlation': abs(corr)
                }
                
            except Exception as e:
                correlations[col] = {
                    'correlation': np.nan,
                    'p_value': np.nan,
                    'method': 'Failed',
                    'significant': False,
                    'abs_correlation': 0
                }
        
        # Sort by absolute correlation
        corr_df = pd.DataFrame(correlations).T
        corr_df = corr_df.sort_values('abs_correlation', ascending=False)
        
        print("\nCorrelation Results (sorted by strength):")
        print(corr_df.to_string())
        
        self.results['correlations'] = corr_df
        return corr_df
    
    def variance_analysis(self):
        """Test 3: Variance and information content."""
        print("\n" + "="*50)
        print("TEST 3: VARIANCE ANALYSIS")
        print("="*50)
        
        variance_results = {}
        
        for col in self.data.columns:
            if col == 'relative_abundance':
                continue
            
            if self.data[col].dtype in ['int64', 'float64']:
                variance_results[col] = {
                    'variance': self.data[col].var(),
                    'cv': self.data[col].std() / self.data[col].mean() if self.data[col].mean() != 0 else np.inf,
                    'type': 'numeric'
                }
            else:
                # For categorical, use entropy as measure of variance
                value_counts = self.data[col].value_counts(normalize=True)
                entropy = -sum(p * np.log2(p) for p in value_counts if p > 0)
                variance_results[col] = {
                    'entropy': entropy,
                    'unique_ratio': self.data[col].nunique() / len(self.data),
                    'type': 'categorical'
                }
        
        var_df = pd.DataFrame(variance_results).T
        print("\nVariance Analysis:")
        print(var_df.to_string())
        
        self.results['variance'] = var_df
        return var_df
    
    def univariate_selection(self):
        """Test 4: Univariate feature selection."""
        print("\n" + "="*50)
        print("TEST 4: UNIVARIATE FEATURE SELECTION")
        print("="*50)
        
        # Prepare data for sklearn
        X = self.data.drop('relative_abundance', axis=1)
        y = self.data['relative_abundance']
        
        # Encode categorical variables
        X_encoded = X.copy()
        categorical_cols = X.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X[col].astype(str))
        
        # Handle missing values
        X_encoded = X_encoded.fillna(X_encoded.mean())
        
        # Apply univariate selection
        selector = SelectKBest(score_func=f_classif, k='all')
        X_selected = selector.fit_transform(X_encoded, y)
        
        # Get scores
        feature_scores = pd.DataFrame({
            'feature': X_encoded.columns,
            'f_score': selector.scores_,
            'p_value': selector.pvalues_,
            'significant': selector.pvalues_ < 0.05
        })
        
        feature_scores = feature_scores.sort_values('f_score', ascending=False)
        
        print("\nUnivariate Selection Results (F-score):")
        print(feature_scores.to_string())
        
        self.results['univariate'] = feature_scores
        return feature_scores
    
    def mutual_information_test(self):
        """Test 5: Mutual Information analysis."""
        print("\n" + "="*50)
        print("TEST 5: MUTUAL INFORMATION")
        print("="*50)
        
        # Prepare data
        X = self.data.drop('relative_abundance', axis=1)
        y = self.data['relative_abundance']
        
        # Encode categorical variables
        X_encoded = X.copy()
        categorical_cols = X.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X[col].astype(str))
        
        # Handle missing values
        X_encoded = X_encoded.fillna(X_encoded.mean())
        
        # Calculate mutual information
        mi_scores = mutual_info_classif(X_encoded, y > y.median())  # Binary classification
        
        mi_results = pd.DataFrame({
            'feature': X_encoded.columns,
            'mi_score': mi_scores,
            'normalized_mi': mi_scores / np.max(mi_scores) if np.max(mi_scores) > 0 else mi_scores
        })
        
        mi_results = mi_results.sort_values('mi_score', ascending=False)
        
        print("\nMutual Information Results:")
        print(mi_results.to_string())
        
        self.results['mutual_info'] = mi_results
        return mi_results
    
    def create_summary_report(self):
        """Generate a comprehensive summary of all tests."""
        print("\n" + "="*60)
        print("COMPREHENSIVE COLUMN IMPORTANCE SUMMARY")
        print("="*60)
        
        # Combine all results into importance ranking
        importance_summary = {}
        
        for col in self.data.columns:
            if col == 'relative_abundance':
                continue
                
            importance_summary[col] = {
                'data_type': str(self.data[col].dtype),
                'missing_pct': (self.data[col].isnull().sum() / len(self.data)) * 100,
                'unique_values': self.data[col].nunique()
            }
            
            # Add correlation info if available
            if 'correlations' in self.results and col in self.results['correlations'].index:
                importance_summary[col]['abs_correlation'] = self.results['correlations'].loc[col, 'abs_correlation']
                importance_summary[col]['corr_significant'] = self.results['correlations'].loc[col, 'significant']
            
            # Add F-score info if available
            if 'univariate' in self.results:
                f_data = self.results['univariate'][self.results['univariate']['feature'] == col]
                if not f_data.empty:
                    importance_summary[col]['f_score'] = f_data['f_score'].iloc[0]
                    importance_summary[col]['f_significant'] = f_data['significant'].iloc[0]
            
            # Add MI info if available
            if 'mutual_info' in self.results:
                mi_data = self.results['mutual_info'][self.results['mutual_info']['feature'] == col]
                if not mi_data.empty:
                    importance_summary[col]['mi_score'] = mi_data['mi_score'].iloc[0]
        
        summary_df = pd.DataFrame(importance_summary).T
        
        # Calculate overall importance score (simple weighted average)
        weights = {
            'abs_correlation': 0.3,
            'f_score': 0.3,
            'mi_score': 0.4
        }
        
        importance_scores = []
        for idx, row in summary_df.iterrows():
            score = 0
            total_weight = 0
            
            for metric, weight in weights.items():
                if metric in row and not pd.isna(row[metric]):
                    # Normalize the metric (0-1 scale)
                    if metric == 'abs_correlation':
                        norm_score = min(row[metric], 1.0)  # Already 0-1
                    elif metric == 'f_score':
                        max_f = summary_df['f_score'].max() if 'f_score' in summary_df.columns else 1
                        norm_score = row[metric] / max_f if max_f > 0 else 0
                    elif metric == 'mi_score':
                        max_mi = summary_df['mi_score'].max() if 'mi_score' in summary_df.columns else 1
                        norm_score = row[metric] / max_mi if max_mi > 0 else 0
                    
                    score += norm_score * weight
                    total_weight += weight
            
            importance_scores.append(score / total_weight if total_weight > 0 else 0)
        
        summary_df['importance_score'] = importance_scores
        summary_df = summary_df.sort_values('importance_score', ascending=False)
        
        print("\nFINAL COLUMN IMPORTANCE RANKING:")
        print("="*40)
        for idx, (col, row) in enumerate(summary_df.head(10).iterrows(), 1):
            score = row['importance_score']
            dtype = row['data_type']
            missing = row['missing_pct']
            unique = row['unique_values']
            
            print(f"{idx:2d}. {col:25s} (Score: {score:.3f})")
            print(f"    Type: {dtype}, Missing: {missing:.1f}%, Unique: {unique}")
            
            if 'abs_correlation' in row and not pd.isna(row['abs_correlation']):
                print(f"    Correlation: {row['abs_correlation']:.3f}")
            if 'f_score' in row and not pd.isna(row['f_score']):
                print(f"    F-score: {row['f_score']:.2f}")
            if 'mi_score' in row and not pd.isna(row['mi_score']):
                print(f"    MI-score: {row['mi_score']:.3f}")
            print()
        
        self.results['final_summary'] = summary_df
        
        # Recommendations
        print("RECOMMENDATIONS:")
        print("="*20)
        
        high_importance = summary_df[summary_df['importance_score'] > 0.5]
        medium_importance = summary_df[(summary_df['importance_score'] > 0.2) & (summary_df['importance_score'] <= 0.5)]
        low_importance = summary_df[summary_df['importance_score'] <= 0.2]
        
        print(f"✓ HIGH importance columns ({len(high_importance)}): Focus on these for modeling")
        print(f"  {list(high_importance.index)}")
        print(f"✓ MEDIUM importance columns ({len(medium_importance)}): Consider including")
        print(f"  {list(medium_importance.index)}")
        print(f"✓ LOW importance columns ({len(low_importance)}): May exclude or investigate further")
        print(f"  {list(low_importance.index)}")
        
        return summary_df
    
    def visualize_results(self, save_plots=True):
        """Create visualizations of the importance analysis."""
        print("\n" + "="*50)
        print("CREATING VISUALIZATIONS")
        print("="*50)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Correlation heatmap (top features)
        if 'correlations' in self.results:
            top_corr = self.results['correlations'].head(10)
            axes[0, 0].barh(range(len(top_corr)), top_corr['abs_correlation'])
            axes[0, 0].set_yticks(range(len(top_corr)))
            axes[0, 0].set_yticklabels(top_corr.index, fontsize=8)
            axes[0, 0].set_xlabel('Absolute Correlation')
            axes[0, 0].set_title('Top 10 Features by Correlation')
            axes[0, 0].invert_yaxis()
        
        # Plot 2: F-scores
        if 'univariate' in self.results:
            top_f = self.results['univariate'].head(10)
            axes[0, 1].barh(range(len(top_f)), top_f['f_score'])
            axes[0, 1].set_yticks(range(len(top_f)))
            axes[0, 1].set_yticklabels(top_f['feature'], fontsize=8)
            axes[0, 1].set_xlabel('F-score')
            axes[0, 1].set_title('Top 10 Features by F-score')
            axes[0, 1].invert_yaxis()
        
        # Plot 3: Mutual Information
        if 'mutual_info' in self.results:
            top_mi = self.results['mutual_info'].head(10)
            axes[1, 0].barh(range(len(top_mi)), top_mi['mi_score'])
            axes[1, 0].set_yticks(range(len(top_mi)))
            axes[1, 0].set_yticklabels(top_mi['feature'], fontsize=8)
            axes[1, 0].set_xlabel('MI Score')
            axes[1, 0].set_title('Top 10 Features by Mutual Information')
            axes[1, 0].invert_yaxis()
        
        # Plot 4: Final importance scores
        if 'final_summary' in self.results:
            top_final = self.results['final_summary'].head(10)
            bars = axes[1, 1].barh(range(len(top_final)), top_final['importance_score'])
            axes[1, 1].set_yticks(range(len(top_final)))
            axes[1, 1].set_yticklabels(top_final.index, fontsize=8)
            axes[1, 1].set_xlabel('Importance Score')
            axes[1, 1].set_title('Final Importance Ranking')
            axes[1, 1].invert_yaxis()
            
            # Color bars by importance level
            for i, bar in enumerate(bars):
                score = top_final.iloc[i]['importance_score']
                if score > 0.5:
                    bar.set_color('green')
                elif score > 0.2:
                    bar.set_color('orange')
                else:
                    bar.set_color('red')
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig('column_importance_analysis.png', dpi=300, bbox_inches='tight')
            print("✓ Plots saved to 'column_importance_analysis.png'")
        
        plt.show()
    
    def run_all_tests(self, visualize=True):
        """Run all importance tests in sequence."""
        print("STARTING COMPREHENSIVE COLUMN IMPORTANCE ANALYSIS")
        print("=" * 60)
        
        # Load data
        self.load_data()
        
        # Run all tests
        self.basic_statistics()
        self.correlation_analysis()
        self.variance_analysis()
        self.univariate_selection()
        self.mutual_information_test()
        
        # Create summary
        summary = self.create_summary_report()
        
        # Visualize if requested
        if visualize:
            self.visualize_results()
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE!")
        print("="*60)
        
        return summary, self.results


def quick_multi_dataset_analysis(dataset_files, max_datasets=5):
    """
    Quick analysis across multiple datasets to identify consistently important columns.
    """
    print("\n" + "="*60)
    print("MULTI-DATASET COLUMN IMPORTANCE ANALYSIS")
    print("="*60)
    
    all_results = {}
    
    for i, dataset_file in enumerate(dataset_files[:max_datasets]):
        print(f"\nAnalyzing dataset {i+1}/{min(len(dataset_files), max_datasets)}: {dataset_file}")
        
        try:
            analyzer = ColumnImportanceAnalyzer(dataset_file)
            summary, results = analyzer.run_all_tests(visualize=False)
            all_results[dataset_file] = summary
        except Exception as e:
            print(f"Error analyzing {dataset_file}: {e}")
            continue
    
    # Combine results across datasets
    if all_results:
        print("\n" + "="*60)
        print("CROSS-DATASET CONSISTENCY ANALYSIS")
        print("="*60)
        
        # Find common columns across datasets
        all_columns = set()
        for summary in all_results.values():
            all_columns.update(summary.index)
        
        # Calculate average importance scores
        avg_importance = {}
        for col in all_columns:
            scores = []
            for summary in all_results.values():
                if col in summary.index:
                    scores.append(summary.loc[col, 'importance_score'])
            
            if scores:
                avg_importance[col] = {
                    'avg_score': np.mean(scores),
                    'std_score': np.std(scores),
                    'consistency': len(scores) / len(all_results)  # How often this column appears
                }
        
        # Sort by average importance
        consistency_df = pd.DataFrame(avg_importance).T
        consistency_df = consistency_df.sort_values('avg_score', ascending=False)
        
        print("\nMOST CONSISTENTLY IMPORTANT COLUMNS:")
        print("="*45)
        for idx, (col, row) in enumerate(consistency_df.head(10).iterrows(), 1):
            print(f"{idx:2d}. {col:25s}")
            print(f"    Avg Score: {row['avg_score']:.3f} ± {row['std_score']:.3f}")
            print(f"    Consistency: {row['consistency']:.1%} (appears in {int(row['consistency']*len(all_results))}/{len(all_results)} datasets)")
            print()
        
        return consistency_df
    
    return None


if __name__ == "__main__":
    # Example usage
    import glob
    
    # Find all CSV files
    csv_files = glob.glob("*.csv")
    disease_files = [f for f in csv_files if not f.startswith(('disease_', 'r2_', 'quick_', 'sample_'))]
    
    if disease_files:
        print("Available datasets:")
        for i, f in enumerate(disease_files[:10]):  # Show first 10
            print(f"  {i+1}. {f}")
        
        # Analyze single dataset (first one found)
        print(f"\n{'='*60}")
        print("SINGLE DATASET ANALYSIS")
        print(f"{'='*60}")
        
        analyzer = ColumnImportanceAnalyzer(disease_files[0])
        summary, results = analyzer.run_all_tests()
        
        # Multi-dataset analysis (first 3 datasets)
        if len(disease_files) > 1:
            multi_results = quick_multi_dataset_analysis(disease_files, max_datasets=3)
    else:
        print("No suitable CSV files found in current directory.")