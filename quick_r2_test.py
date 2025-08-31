#!/usr/bin/env python3
"""
Quick R² Test for Disease Classification Text Model
Fast evaluation of microbiome abundance prediction accuracy
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

def quick_r2_test(disease_name, max_samples=100):
    """Quick R² test for a single disease"""
    csv_file = f"{disease_name}.csv"
    
    if not os.path.exists(csv_file):
        return {'error': f'File {csv_file} not found'}
    
    try:
        # Load data
        df = pd.read_csv(csv_file)
        print(f"Testing {disease_name}: {len(df)} records, {df['run_id'].nunique()} samples")
        
        # Limit samples for speed
        if df['run_id'].nunique() > max_samples:
            sample_ids = df['run_id'].unique()[:max_samples]
            df = df[df['run_id'].isin(sample_ids)]
        
        # Create abundance matrix
        abundance_matrix = df.pivot_table(
            index='run_id',
            columns='scientific_name', 
            values='relative_abundance',
            aggfunc='mean',
            fill_value=0
        )
        
        if len(abundance_matrix) < 5 or len(abundance_matrix.columns) < 2:
            return {'error': f'Insufficient data: {len(abundance_matrix)} samples, {len(abundance_matrix.columns)} species'}
        
        # Select target species (most abundant)
        target_species = abundance_matrix.mean().idxmax()
        
        # Prepare features and target
        y = abundance_matrix[target_species].values
        X = abundance_matrix.drop(columns=[target_species]).values
        
        # Filter features with some variance
        feature_vars = np.var(X, axis=0)
        keep_features = feature_vars > 0.001
        X = X[:, keep_features]
        
        if X.shape[1] < 1:
            return {'error': 'No features with sufficient variance'}
        
        # Split data
        test_size = min(0.3, max(0.1, 1.0/len(y)))
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Test models
        results = {}
        
        # Random Forest
        try:
            rf = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
            rf.fit(X_train_scaled, y_train)
            y_pred_rf = rf.predict(X_test_scaled)
            results['RandomForest'] = r2_score(y_test, y_pred_rf)
        except:
            results['RandomForest'] = None
            
        # Ridge Regression
        try:
            ridge = Ridge(alpha=1.0)
            ridge.fit(X_train_scaled, y_train)
            y_pred_ridge = ridge.predict(X_test_scaled)
            results['Ridge'] = r2_score(y_test, y_pred_ridge)
        except:
            results['Ridge'] = None
        
        return {
            'disease': disease_name,
            'target_species': target_species,
            'n_samples': len(abundance_matrix),
            'n_species': len(abundance_matrix.columns),
            'n_features_used': X.shape[1],
            'n_train': len(X_train),
            'n_test': len(X_test),
            'abundance_mean': y.mean(),
            'abundance_std': y.std(),
            'results': results
        }
        
    except Exception as e:
        return {'error': f'Error processing {disease_name}: {str(e)}'}

def test_all_diseases_quick():
    """Quick test of all diseases"""
    diseases = [
        'Adenoma', 'Alzheimer_Disease', 'Anemia_Sickle_Cell', 'Anorexia',
        'Arthritis_Juvenile', 'Arthritis_Reactive', 'Arthritis_Rheumatoid',
        'Asthma', 'Atherosclerosis', 'Attention_Deficit_Disorder_with_Hyperactivity',
        'Autism_Spectrum_Disorder', 'Autistic_Disorder', 'Autoimmune_Diseases',
        'Behcet_Syndrome', 'Bipolar_Disorder', 'COVID_19', 'Diabetes_Mellitus'
    ]
    
    print("Quick R² Testing for Disease Classification Text Model")
    print("=" * 65)
    
    all_results = []
    
    for disease in diseases:
        result = quick_r2_test(disease)
        all_results.append(result)
        
        if 'error' in result:
            print(f"- {disease}: {result['error']}")
        else:
            rf_r2 = result['results']['RandomForest']
            ridge_r2 = result['results']['Ridge']
            rf_str = f"{rf_r2:.3f}" if rf_r2 is not None else "N/A"
            ridge_str = f"{ridge_r2:.3f}" if ridge_r2 is not None else "N/A"
            print(f"+ {disease}: RF R²={rf_str}, Ridge R²={ridge_str} ({result['n_samples']} samples)")
    
    # Summary
    valid_results = [r for r in all_results if 'error' not in r]
    
    if valid_results:
        print(f"\n" + "=" * 65)
        print("SUMMARY")
        print("=" * 65)
        
        rf_scores = [r['results']['RandomForest'] for r in valid_results if r['results']['RandomForest'] is not None]
        ridge_scores = [r['results']['Ridge'] for r in valid_results if r['results']['Ridge'] is not None]
        
        print(f"Successfully tested: {len(valid_results)}/{len(diseases)} diseases")
        
        if rf_scores:
            print(f"Random Forest R² - Mean: {np.mean(rf_scores):.3f}, Max: {np.max(rf_scores):.3f}, Min: {np.min(rf_scores):.3f}")
        
        if ridge_scores:
            print(f"Ridge Regression R² - Mean: {np.mean(ridge_scores):.3f}, Max: {np.max(ridge_scores):.3f}, Min: {np.min(ridge_scores):.3f}")
        
        # Best performing diseases
        print(f"\nTop 5 Best R² Scores (Random Forest):")
        rf_results = [(r['disease'], r['results']['RandomForest']) for r in valid_results if r['results']['RandomForest'] is not None]
        rf_results.sort(key=lambda x: x[1], reverse=True)
        
        for i, (disease, r2) in enumerate(rf_results[:5]):
            print(f"  {i+1}. {disease.replace('_', ' ')}: {r2:.3f}")
        
        # Save detailed results
        report_data = []
        for result in valid_results:
            rf_r2 = result['results']['RandomForest']
            ridge_r2 = result['results']['Ridge']
            report_data.append({
                'Disease': result['disease'].replace('_', ' '),
                'Target_Species': result['target_species'],
                'N_Samples': result['n_samples'],
                'N_Species': result['n_species'],
                'N_Features_Used': result['n_features_used'],
                'RandomForest_R2': rf_r2,
                'Ridge_R2': ridge_r2,
                'Abundance_Mean': round(result['abundance_mean'], 4),
                'Abundance_Std': round(result['abundance_std'], 4)
            })
        
        results_df = pd.DataFrame(report_data)
        results_df.to_csv('quick_r2_results.csv', index=False)
        print(f"\n+ Detailed results saved to: quick_r2_results.csv")
        
        return results_df
    
    else:
        print("No successful tests completed")
        return None

if __name__ == "__main__":
    results_df = test_all_diseases_quick()