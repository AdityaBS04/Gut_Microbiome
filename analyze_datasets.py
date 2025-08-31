#!/usr/bin/env python3

import pandas as pd
import os

# List of target diseases
diseases = [
    'Adenoma', 'Alzheimer_Disease', 'Anemia_Sickle_Cell', 'Anorexia',
    'Arthritis_Juvenile', 'Arthritis_Reactive', 'Arthritis_Rheumatoid',
    'Asthma', 'Atherosclerosis', 'Attention_Deficit_Disorder_with_Hyperactivity',
    'Autism_Spectrum_Disorder', 'Autistic_Disorder', 'Autoimmune_Diseases',
    'Behcet_Syndrome', 'Bipolar_Disorder', 'COVID_19', 'Diabetes_Mellitus'
]

results = []

print("Disease Analysis Report")
print("=" * 80)

for disease in diseases:
    csv_file = f"{disease}.csv"
    
    if os.path.exists(csv_file):
        try:
            # Read the dataset
            df = pd.read_csv(csv_file)
            
            # Calculate statistics
            total_rows = len(df)
            unique_samples = df['run_id'].nunique() if 'run_id' in df.columns else 'N/A'
            unique_species = df['scientific_name'].nunique() if 'scientific_name' in df.columns else 'N/A'
            
            # Get column info
            columns = list(df.columns)
            
            # Check for missing values in key columns
            missing_abundance = df['relative_abundance'].isnull().sum() if 'relative_abundance' in df.columns else 'N/A'
            missing_age = df['host_age'].isnull().sum() if 'host_age' in df.columns else 'N/A'
            
            # Get abundance statistics
            if 'relative_abundance' in df.columns:
                abundance_stats = {
                    'mean': df['relative_abundance'].mean(),
                    'std': df['relative_abundance'].std(),
                    'min': df['relative_abundance'].min(),
                    'max': df['relative_abundance'].max()
                }
            else:
                abundance_stats = 'N/A'
            
            result = {
                'Disease': disease.replace('_', ' '),
                'File': csv_file,
                'Total_Rows': total_rows,
                'Unique_Samples': unique_samples,
                'Unique_Species': unique_species,
                'Columns': len(columns),
                'Missing_Abundance': missing_abundance,
                'Missing_Age': missing_age,
                'Abundance_Stats': abundance_stats
            }
            
            results.append(result)
            
            print(f"\n{disease.replace('_', ' ')}:")
            print(f"  File: {csv_file}")
            print(f"  Total rows: {total_rows:,}")
            print(f"  Unique samples: {unique_samples}")
            print(f"  Unique species: {unique_species}")
            print(f"  Columns: {len(columns)}")
            if abundance_stats != 'N/A':
                print(f"  Abundance range: [{abundance_stats['min']:.4f}, {abundance_stats['max']:.4f}]")
                print(f"  Abundance mean±std: {abundance_stats['mean']:.4f}±{abundance_stats['std']:.4f}")
            print(f"  Missing abundance values: {missing_abundance}")
            print(f"  Missing age values: {missing_age}")
            
        except Exception as e:
            print(f"\nError processing {disease}: {str(e)}")
            results.append({
                'Disease': disease.replace('_', ' '),
                'File': csv_file,
                'Error': str(e)
            })
    else:
        print(f"\n{disease}: FILE NOT FOUND")
        results.append({
            'Disease': disease.replace('_', ' '),
            'File': csv_file,
            'Error': 'File not found'
        })

print("\n" + "=" * 80)
print("SUMMARY FOR R² TESTING")
print("=" * 80)

# Create summary dataframe
valid_results = [r for r in results if 'Error' not in r]
if valid_results:
    summary_df = pd.DataFrame(valid_results)
    summary_df.to_csv('disease_analysis_summary.csv', index=False)
    print("Summary saved to: disease_analysis_summary.csv")
    
    total_samples = sum([r['Unique_Samples'] for r in valid_results if isinstance(r['Unique_Samples'], int)])
    total_rows = sum([r['Total_Rows'] for r in valid_results])
    
    print(f"\nOverall Statistics:")
    print(f"  Total diseases analyzed: {len(valid_results)}")
    print(f"  Total data rows: {total_rows:,}")
    print(f"  Total unique samples: {total_samples:,}")
    print(f"  Average samples per disease: {total_samples/len(valid_results):.0f}")

print("\nFeatures available for R² testing:")
print("  - relative_abundance (target variable)")
print("  - scientific_name (species identification)")
print("  - host_age (demographic feature)")
print("  - sex (demographic feature)")
print("  - country (geographic feature)")
print("  - phenotype (disease subtype)")
print("  - run_id (sample identifier)")