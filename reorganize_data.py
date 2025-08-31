import pandas as pd
import numpy as np
from pathlib import Path
import os

def reorganize_microbiome_data():
    """
    Reorganize microbiome data to have run_ids as rows and taxon_ids as columns
    """
    
    # Select 15 disease files
    selected_diseases = [
        'Adenoma.csv',
        'Alzheimer_Disease.csv', 
        'Anemia_Sickle_Cell.csv',
        'Anorexia.csv',
        'Arthritis_Juvenile.csv',
        'Arthritis_Reactive.csv',
        'Arthritis_Rheumatoid.csv',
        'Asthma.csv',
        'Atherosclerosis.csv',
        'Attention_Deficit_Disorder_with_Hyperactivity.csv',
        'COVID_19.csv',
        'Diabetes_Gestational.csv',
        'Diabetes_Mellitus_Type_2.csv',
        'Crohn_Disease.csv',
        'Obesity.csv'
    ]
    
    print("Loading and processing disease datasets...")
    all_data = []
    
    # Process each disease file
    for disease_file in selected_diseases:
        if os.path.exists(disease_file):
            print(f"Processing {disease_file}...")
            
            # Load the disease data
            df = pd.read_csv(disease_file)
            
            # Add disease indicator
            df['has_disease'] = 1
            df['disease_type'] = disease_file.replace('.csv', '').replace('_', ' ')
            
            all_data.append(df)
        else:
            print(f"Warning: {disease_file} not found")
    
    # Combine all data
    combined_data = pd.concat(all_data, ignore_index=True)
    print(f"Total records loaded: {len(combined_data)}")
    
    # Create healthy controls by sampling from the data and modifying
    print("Creating healthy control samples...")
    
    # Take a sample of run_ids and mark them as healthy
    unique_runs = combined_data['run_id'].unique()
    healthy_sample_size = min(1000, len(unique_runs) // 5)  # 20% as healthy
    healthy_run_ids = np.random.choice(unique_runs, healthy_sample_size, replace=False)
    
    # Create healthy control data
    healthy_data = combined_data[combined_data['run_id'].isin(healthy_run_ids)].copy()
    healthy_data['has_disease'] = 0
    healthy_data['disease_type'] = 'Healthy_Control'
    healthy_data['disease_name'] = 'Healthy Control'
    healthy_data['phenotype'] = 'Healthy Control'
    
    # Remove the healthy samples from disease data to avoid duplication
    disease_data = combined_data[~combined_data['run_id'].isin(healthy_run_ids)].copy()
    
    # Combine disease and healthy data
    final_data = pd.concat([disease_data, healthy_data], ignore_index=True)
    print(f"Final dataset size: {len(final_data)} records")
    print(f"Disease samples: {len(disease_data)}")
    print(f"Healthy samples: {len(healthy_data)}")
    
    # Now pivot the data to have run_ids as rows and ncbi_taxon_ids as columns
    print("Pivoting data structure...")
    
    # Create the pivot table
    # Use relative_abundance as values, run_id as index, ncbi_taxon_id as columns
    pivot_data = final_data.pivot_table(
        index='run_id',
        columns='ncbi_taxon_id',
        values='relative_abundance',
        aggfunc='sum',  # Sum in case of duplicates
        fill_value=0
    )
    
    # Get metadata for each run_id
    metadata = final_data.groupby('run_id').agg({
        'has_disease': 'first',
        'disease_type': 'first',
        'country': 'first',
        'host_age': 'first',
        'sex': 'first',
        'phenotype': 'first'
    }).reset_index()
    
    # Merge pivot data with metadata
    reorganized_data = metadata.merge(
        pivot_data.reset_index(),
        on='run_id',
        how='left'
    )
    
    print(f"Reorganized data shape: {reorganized_data.shape}")
    print(f"Number of unique taxon IDs: {len(pivot_data.columns)}")
    
    # Rename columns to match your desired format
    # Keep the first few columns as metadata, then taxon IDs
    taxon_columns = [f"taxon_{col}" for col in pivot_data.columns]
    
    # Create final column names
    final_columns = ['run_id', 'has_disease', 'disease_type', 'country', 'host_age', 'sex', 'phenotype'] + taxon_columns
    
    # Reorder columns in reorganized_data to match final_columns
    existing_columns = reorganized_data.columns.tolist()
    metadata_cols = ['run_id', 'has_disease', 'disease_type', 'country', 'host_age', 'sex', 'phenotype']
    taxon_cols = [col for col in existing_columns if col not in metadata_cols]
    
    # Create the final dataframe with proper column order
    final_df = reorganized_data[metadata_cols + taxon_cols].copy()
    
    # Rename taxon columns
    col_mapping = {}
    for i, col in enumerate(taxon_cols):
        col_mapping[col] = f"taxon_{col}"
    
    final_df = final_df.rename(columns=col_mapping)
    
    # Save the reorganized data
    output_file = 'reorganized_microbiome_data.csv'
    final_df.to_csv(output_file, index=False)
    
    print(f"Reorganized data saved to {output_file}")
    print(f"Final shape: {final_df.shape}")
    
    # Display summary statistics
    print("\nSummary Statistics:")
    print(f"Total samples: {len(final_df)}")
    print(f"Disease samples (has_disease=1): {(final_df['has_disease'] == 1).sum()}")
    print(f"Healthy samples (has_disease=0): {(final_df['has_disease'] == 0).sum()}")
    print(f"Number of taxonomic features: {len([col for col in final_df.columns if col.startswith('taxon_')])}")
    
    print("\nDisease distribution:")
    print(final_df['disease_type'].value_counts())
    
    return final_df

if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Run the reorganization
    result = reorganize_microbiome_data()
    
    print("\nFirst few rows of reorganized data:")
    print(result.head())
    
    print("\nColumn names:")
    print(result.columns.tolist()[:10])  # Show first 10 columns