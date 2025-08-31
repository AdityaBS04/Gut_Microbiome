#!/usr/bin/env python3

import pandas as pd
import numpy as np
import os

def create_r2_testing_report():
    """Create comprehensive report for R² testing on disease datasets"""
    
    # Target diseases
    diseases = [
        'Adenoma', 'Alzheimer_Disease', 'Anemia_Sickle_Cell', 'Anorexia',
        'Arthritis_Juvenile', 'Arthritis_Reactive', 'Arthritis_Rheumatoid',
        'Asthma', 'Atherosclerosis', 'Attention_Deficit_Disorder_with_Hyperactivity',
        'Autism_Spectrum_Disorder', 'Autistic_Disorder', 'Autoimmune_Diseases',
        'Behcet_Syndrome', 'Bipolar_Disorder', 'COVID_19', 'Diabetes_Mellitus'
    ]
    
    print("="*90)
    print("COMPREHENSIVE R² TESTING REPORT FOR DISEASE CLASSIFICATION")
    print("="*90)
    
    dataset_summary = []
    feature_analysis = {}
    
    for disease in diseases:
        csv_file = f"{disease}.csv"
        
        if os.path.exists(csv_file):
            try:
                df = pd.read_csv(csv_file)
                
                # Basic statistics
                stats = {
                    'Disease': disease.replace('_', ' '),
                    'Total_Records': len(df),
                    'Unique_Samples': df['run_id'].nunique() if 'run_id' in df.columns else 0,
                    'Unique_Species': df['scientific_name'].nunique() if 'scientific_name' in df.columns else 0,
                    'File_Size_MB': round(os.path.getsize(csv_file) / (1024*1024), 2)
                }
                
                # Target variable analysis (relative_abundance)
                if 'relative_abundance' in df.columns:
                    abundance = df['relative_abundance']
                    stats.update({
                        'Abundance_Mean': round(abundance.mean(), 4),
                        'Abundance_Std': round(abundance.std(), 4),
                        'Abundance_Min': round(abundance.min(), 4),
                        'Abundance_Max': round(abundance.max(), 4),
                        'Zero_Abundance_Count': (abundance == 0).sum(),
                        'Zero_Abundance_Percent': round((abundance == 0).sum() / len(abundance) * 100, 2)
                    })
                
                # Missing data analysis for R² testing
                missing_data = {}
                for col in df.columns:
                    missing_count = df[col].isnull().sum()
                    if missing_count > 0:
                        missing_data[col] = {
                            'count': missing_count,
                            'percentage': round(missing_count / len(df) * 100, 2)
                        }
                
                stats['Missing_Data'] = missing_data
                
                # Categorical features analysis
                categorical_features = {}
                if 'sex' in df.columns:
                    categorical_features['sex'] = df['sex'].value_counts().to_dict()
                if 'country' in df.columns:
                    categorical_features['country'] = df['country'].value_counts().head(5).to_dict()
                if 'phenotype' in df.columns:
                    categorical_features['phenotype'] = df['phenotype'].value_counts().to_dict()
                
                stats['Categorical_Features'] = categorical_features
                
                # Age distribution
                if 'host_age' in df.columns and not df['host_age'].isnull().all():
                    age_data = df['host_age'].dropna()
                    if len(age_data) > 0:
                        stats.update({
                            'Age_Mean': round(age_data.mean(), 1),
                            'Age_Std': round(age_data.std(), 1),
                            'Age_Range': f"{age_data.min():.0f}-{age_data.max():.0f}",
                            'Age_Available_Samples': len(age_data)
                        })
                
                dataset_summary.append(stats)
                
            except Exception as e:
                print(f"Error processing {disease}: {e}")
    
    # Print detailed analysis
    print(f"\nDATASET OVERVIEW:")
    print("-" * 50)
    
    total_records = sum([d['Total_Records'] for d in dataset_summary])
    total_samples = sum([d['Unique_Samples'] for d in dataset_summary])
    total_species = len(set().union(*[{f"{d['Disease']}_species"} for d in dataset_summary]))
    
    print(f"Total diseases analyzed: {len(dataset_summary)}")
    print(f"Total data records: {total_records:,}")
    print(f"Total unique samples: {total_samples:,}")
    print(f"Average records per disease: {total_records/len(dataset_summary):.0f}")
    print(f"Average samples per disease: {total_samples/len(dataset_summary):.0f}")
    
    print(f"\nDETAILED DISEASE ANALYSIS:")
    print("-" * 90)
    
    # Sort by sample count for better visualization
    dataset_summary.sort(key=lambda x: x['Unique_Samples'], reverse=True)
    
    for stats in dataset_summary:
        print(f"\n{stats['Disease'].upper()}:")
        print(f"  Records: {stats['Total_Records']:,} | Samples: {stats['Unique_Samples']} | Species: {stats['Unique_Species']}")
        print(f"  File size: {stats['File_Size_MB']} MB")
        
        if 'Abundance_Mean' in stats:
            print(f"  Abundance: mean={stats['Abundance_Mean']}, std={stats['Abundance_Std']}, range=[{stats['Abundance_Min']}, {stats['Abundance_Max']}]")
            print(f"  Zero abundance: {stats['Zero_Abundance_Count']:,} records ({stats['Zero_Abundance_Percent']}%)")
        
        if 'Age_Mean' in stats:
            print(f"  Age: mean={stats['Age_Mean']}+/-{stats['Age_Std']}, range={stats['Age_Range']}, n={stats['Age_Available_Samples']}")
        
        if stats['Missing_Data']:
            missing_str = ', '.join([f"{k}({v['percentage']}%)" for k, v in stats['Missing_Data'].items()])
            print(f"  Missing data: {missing_str}")
        
        # Show categorical distributions
        cat_features = stats['Categorical_Features']
        if 'sex' in cat_features and cat_features['sex']:
            sex_str = ', '.join([f"{k}:{v}" for k, v in cat_features['sex'].items()])
            print(f"  Sex distribution: {sex_str}")
        
        if 'phenotype' in cat_features and cat_features['phenotype']:
            phenotype_str = ', '.join([f"{k}:{v}" for k, v in list(cat_features['phenotype'].items())[:3]])
            print(f"  Phenotypes: {phenotype_str}...")
    
    # R² Testing Recommendations
    print(f"\n{'='*90}")
    print("R² TESTING RECOMMENDATIONS")
    print("="*90)
    
    print("\n1. TARGET VARIABLE (for regression R² testing):")
    print("   - Primary: relative_abundance (continuous, 0-200 range)")
    print("   - Alternative: log-transformed abundance for better distribution")
    
    print("\n2. PREDICTOR FEATURES:")
    print("   - Microbiome features: scientific_name (categorical with 1000+ species)")
    print("   - Demographics: host_age (continuous, with missing data)")
    print("   - Geographic: country (categorical)")
    print("   - Clinical: phenotype (disease subtype, categorical)")
    print("   - Technical: run_id (sample identifier)")
    
    print("\n3. DATA QUALITY CONSIDERATIONS:")
    high_missing = [d for d in dataset_summary if any(v['percentage'] > 50 for v in d['Missing_Data'].values())]
    if high_missing:
        print("   - High missing data diseases (>50% missing):")
        for d in high_missing:
            missing_cols = [k for k, v in d['Missing_Data'].items() if v['percentage'] > 50]
            print(f"     * {d['Disease']}: {', '.join(missing_cols)}")
    
    print("\n4. RECOMMENDED R² TEST SCENARIOS:")
    print("   a) Species-level abundance prediction (by disease)")
    print("   b) Cross-disease abundance pattern analysis") 
    print("   c) Age-based microbiome prediction (where age data available)")
    print("   d) Geographic variation modeling")
    print("   e) Phenotype-specific abundance patterns")
    
    print("\n5. STATISTICAL MODELING STRATEGIES:")
    print("   - Random Forest Regression for species abundance prediction")
    print("   - Ridge/Lasso regression for high-dimensional species data")
    print("   - Mixed-effects models accounting for sample clustering")
    print("   - Cross-validation with proper train/validation/test splits")
    
    # Sample size recommendations
    adequate_samples = [d for d in dataset_summary if d['Unique_Samples'] >= 30]
    limited_samples = [d for d in dataset_summary if d['Unique_Samples'] < 20]
    
    print(f"\n6. SAMPLE SIZE ASSESSMENT:")
    print(f"   - Adequate samples (>=30): {len(adequate_samples)} diseases")
    print(f"   - Limited samples (<20): {len(limited_samples)} diseases")
    if limited_samples:
        print("   - Limited sample diseases:", ", ".join([d['Disease'] for d in limited_samples]))
    
    print(f"\n7. NEXT STEPS FOR R² TESTING:")
    print("   1. Create abundance matrix (samples × species)")
    print("   2. Handle missing values and zeros")
    print("   3. Apply appropriate transformations (log, CLR, etc.)")
    print("   4. Feature selection for high-dimensional data")
    print("   5. Implement cross-validation framework")
    print("   6. Calculate R² scores with confidence intervals")
    
    # Save summary to CSV
    summary_df = pd.DataFrame([{k: v for k, v in d.items() if not isinstance(v, dict)} for d in dataset_summary])
    summary_df.to_csv('disease_datasets_r2_summary.csv', index=False)
    print(f"\n✓ Summary saved to: disease_datasets_r2_summary.csv")
    
    return dataset_summary

if __name__ == "__main__":
    create_r2_testing_report()