#!/usr/bin/env python3
"""
R² Testing Framework for Disease Classification Text Model
Tests microbiome abundance prediction accuracy across diseases
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import cross_val_score, train_test_split, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class R2TestingFramework:
    def __init__(self, disease_list=None):
        """Initialize R² testing framework"""
        self.disease_list = disease_list or [
            'Adenoma', 'Alzheimer_Disease', 'Anemia_Sickle_Cell', 'Anorexia',
            'Arthritis_Juvenile', 'Arthritis_Reactive', 'Arthritis_Rheumatoid',
            'Asthma', 'Atherosclerosis', 'Attention_Deficit_Disorder_with_Hyperactivity',
            'Autism_Spectrum_Disorder', 'Autistic_Disorder', 'Autoimmune_Diseases',
            'Behcet_Syndrome', 'Bipolar_Disorder', 'COVID_19', 'Diabetes_Mellitus'
        ]
        
        self.datasets = {}
        self.abundance_matrices = {}
        self.results = {}
        self.scaler = StandardScaler()
        
        print("R² Testing Framework Initialized")
        print(f"Target diseases: {len(self.disease_list)}")
    
    def load_datasets(self):
        """Load all disease datasets"""
        print("\nLoading datasets...")
        
        for disease in self.disease_list:
            csv_file = f"{disease}.csv"
            
            if os.path.exists(csv_file):
                try:
                    df = pd.read_csv(csv_file)
                    self.datasets[disease] = df
                    print(f"+ {disease}: {len(df)} records, {df['run_id'].nunique()} samples")
                except Exception as e:
                    print(f"- Error loading {disease}: {e}")
            else:
                print(f"- File not found: {csv_file}")
        
        print(f"\nLoaded {len(self.datasets)} datasets successfully")
        return self.datasets
    
    def create_abundance_matrix(self, disease_name, min_prevalence=0.05):
        """Create sample-species abundance matrix for a disease"""
        if disease_name not in self.datasets:
            print(f"Dataset {disease_name} not found")
            return None
        
        df = self.datasets[disease_name]
        
        # Create abundance matrix (samples x species)
        abundance_matrix = df.pivot_table(
            index='run_id',
            columns='scientific_name',
            values='relative_abundance',
            aggfunc='mean',
            fill_value=0
        )
        
        # Filter low-prevalence species
        prevalence = (abundance_matrix > 0).mean()
        keep_species = prevalence[prevalence >= min_prevalence].index
        abundance_matrix = abundance_matrix[keep_species]
        
        # Get sample metadata
        metadata = df.groupby('run_id').agg({
            'disease_name': 'first',
            'host_age': 'mean',
            'sex': 'first',
            'country': 'first',
            'phenotype': 'first'
        }).loc[abundance_matrix.index]
        
        self.abundance_matrices[disease_name] = {
            'abundance': abundance_matrix,
            'metadata': metadata,
            'n_samples': len(abundance_matrix),
            'n_species': len(abundance_matrix.columns)
        }
        
        return abundance_matrix, metadata
    
    def test_species_prediction(self, disease_name, target_species=None, test_size=0.2):
        """Test R² for predicting specific species abundance"""
        if disease_name not in self.abundance_matrices:
            self.create_abundance_matrix(disease_name)
        
        data = self.abundance_matrices[disease_name]
        abundance_df = data['abundance']
        metadata_df = data['metadata']
        
        # Select target species (most abundant if not specified)
        if target_species is None:
            target_species = abundance_df.mean().idxmax()
        
        if target_species not in abundance_df.columns:
            print(f"Species {target_species} not found in {disease_name}")
            return None
        
        # Prepare features and target
        y = abundance_df[target_species].values
        X_species = abundance_df.drop(columns=[target_species]).values
        
        # Add metadata features if available
        features = []
        feature_names = list(abundance_df.drop(columns=[target_species]).columns)
        
        # Age feature
        if not metadata_df['host_age'].isnull().all():
            age_values = metadata_df['host_age'].fillna(metadata_df['host_age'].median()).values
            features.append(age_values.reshape(-1, 1))
            feature_names.append('host_age')
        
        # Sex feature (encoded)
        if not metadata_df['sex'].isnull().all():
            le = LabelEncoder()
            sex_encoded = le.fit_transform(metadata_df['sex'].fillna('Unknown').values)
            features.append(sex_encoded.reshape(-1, 1))
            feature_names.append('sex')
        
        # Combine features
        if features:
            X_combined = np.hstack([X_species] + features)
        else:
            X_combined = X_species
        
        # Split data
        if len(X_combined) < 10:
            print(f"Insufficient samples for {disease_name}: {len(X_combined)}")
            return None
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_combined, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Test multiple models
        models = {
            'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Ridge': Ridge(alpha=1.0),
            'Lasso': Lasso(alpha=0.1)
        }
        
        results = {}
        for model_name, model in models.items():
            try:
                # Train model
                model.fit(X_train_scaled, y_train)
                
                # Predictions
                y_pred = model.predict(X_test_scaled)
                
                # Metrics
                r2 = r2_score(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                mae = mean_absolute_error(y_test, y_pred)
                
                # Cross-validation R²
                cv_scores = cross_val_score(
                    model, X_train_scaled, y_train, 
                    cv=min(5, len(X_train)//2), 
                    scoring='r2'
                )
                
                results[model_name] = {
                    'r2_test': r2,
                    'rmse': rmse,
                    'mae': mae,
                    'cv_r2_mean': cv_scores.mean(),
                    'cv_r2_std': cv_scores.std(),
                    'n_features': X_combined.shape[1],
                    'n_train': len(X_train),
                    'n_test': len(X_test)
                }
                
            except Exception as e:
                print(f"Error with {model_name} for {disease_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        test_result = {
            'disease': disease_name,
            'target_species': target_species,
            'abundance_mean': y.mean(),
            'abundance_std': y.std(),
            'models': results
        }
        
        return test_result
    
    def test_all_diseases(self, max_species_per_disease=3):
        """Test R² across all diseases"""
        print(f"\nTesting R² across {len(self.datasets)} diseases...")
        
        all_results = []
        
        for disease_name in self.datasets.keys():
            print(f"\nProcessing {disease_name}...")
            
            try:
                # Create abundance matrix
                abundance_matrix, metadata = self.create_abundance_matrix(disease_name)
                
                if abundance_matrix is None or len(abundance_matrix) < 5:
                    print(f"Skipping {disease_name}: insufficient samples")
                    continue
                
                # Test top species by abundance
                top_species = abundance_matrix.mean().nlargest(max_species_per_disease).index
                
                for species in top_species:
                    result = self.test_species_prediction(disease_name, species)
                    if result:
                        all_results.append(result)
                        print(f"  + {species[:30]}... tested")
                
            except Exception as e:
                print(f"  - Error processing {disease_name}: {e}")
        
        self.results['all_tests'] = all_results
        print(f"\nCompleted {len(all_results)} R² tests")
        
        return all_results
    
    def generate_r2_report(self, save_path="r2_test_results.csv"):
        """Generate comprehensive R² testing report"""
        if 'all_tests' not in self.results:
            print("No test results available. Run test_all_diseases() first.")
            return None
        
        print("\nGenerating R² Testing Report...")
        
        # Flatten results for analysis
        report_data = []
        
        for test in self.results['all_tests']:
            disease = test['disease']
            species = test['target_species']
            abundance_mean = test['abundance_mean']
            abundance_std = test['abundance_std']
            
            for model_name, metrics in test['models'].items():
                if 'error' not in metrics:
                    report_data.append({
                        'Disease': disease.replace('_', ' '),
                        'Target_Species': species,
                        'Model': model_name,
                        'R2_Test': round(metrics['r2_test'], 4),
                        'R2_CV_Mean': round(metrics['cv_r2_mean'], 4),
                        'R2_CV_Std': round(metrics['cv_r2_std'], 4),
                        'RMSE': round(metrics['rmse'], 4),
                        'MAE': round(metrics['mae'], 4),
                        'N_Features': metrics['n_features'],
                        'N_Train': metrics['n_train'],
                        'N_Test': metrics['n_test'],
                        'Abundance_Mean': round(abundance_mean, 4),
                        'Abundance_Std': round(abundance_std, 4)
                    })
        
        if not report_data:
            print("No valid results to report")
            return None
        
        # Create DataFrame
        results_df = pd.DataFrame(report_data)
        
        # Save results
        results_df.to_csv(save_path, index=False)
        print(f"+ Results saved to: {save_path}")
        
        # Summary statistics
        print(f"\nR² TESTING SUMMARY:")
        print("=" * 60)
        
        print(f"Total tests: {len(results_df)}")
        print(f"Diseases tested: {results_df['Disease'].nunique()}")
        print(f"Species tested: {results_df['Target_Species'].nunique()}")
        print(f"Models tested: {results_df['Model'].nunique()}")
        
        # Best R² scores by model
        print(f"\nBest R² Scores by Model:")
        for model in results_df['Model'].unique():
            model_data = results_df[results_df['Model'] == model]
            best_r2 = model_data['R2_Test'].max()
            avg_r2 = model_data['R2_Test'].mean()
            print(f"  {model:15s}: Best={best_r2:.3f}, Average={avg_r2:.3f}")
        
        # Top performing diseases
        print(f"\nTop 5 Diseases by Average R²:")
        disease_avg = results_df.groupby('Disease')['R2_Test'].mean().sort_values(ascending=False)
        for disease, avg_r2 in disease_avg.head().items():
            print(f"  {disease:35s}: {avg_r2:.3f}")
        
        # Model comparison
        print(f"\nModel Performance Comparison:")
        model_stats = results_df.groupby('Model').agg({
            'R2_Test': ['mean', 'std', 'max', 'min'],
            'R2_CV_Mean': 'mean'
        }).round(3)
        print(model_stats)
        
        self.results['summary_df'] = results_df
        return results_df
    
    def plot_r2_results(self, save_plots=True):
        """Create visualization plots for R² results"""
        if 'summary_df' not in self.results:
            print("No summary available. Run generate_r2_report() first.")
            return
        
        df = self.results['summary_df']
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: R² by Model
        df.boxplot(column='R2_Test', by='Model', ax=axes[0,0])
        axes[0,0].set_title('R² Distribution by Model')
        axes[0,0].set_ylabel('R² Score')
        
        # Plot 2: R² by Disease (top 10)
        disease_avg = df.groupby('Disease')['R2_Test'].mean().sort_values(ascending=True).tail(10)
        disease_avg.plot(kind='barh', ax=axes[0,1])
        axes[0,1].set_title('Top 10 Diseases by Average R²')
        axes[0,1].set_xlabel('Average R² Score')
        
        # Plot 3: Cross-validation vs Test R²
        axes[1,0].scatter(df['R2_CV_Mean'], df['R2_Test'], alpha=0.6)
        axes[1,0].plot([0, 1], [0, 1], 'r--')
        axes[1,0].set_xlabel('CV R² Mean')
        axes[1,0].set_ylabel('Test R²')
        axes[1,0].set_title('CV vs Test R² Correlation')
        
        # Plot 4: R² vs Number of Features
        for model in df['Model'].unique():
            model_data = df[df['Model'] == model]
            axes[1,1].scatter(model_data['N_Features'], model_data['R2_Test'], 
                             label=model, alpha=0.6)
        axes[1,1].set_xlabel('Number of Features')
        axes[1,1].set_ylabel('R² Score')
        axes[1,1].set_title('R² vs Feature Count')
        axes[1,1].legend()
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig('r2_analysis_plots.png', dpi=300, bbox_inches='tight')
            print("+ Plots saved to: r2_analysis_plots.png")
        
        plt.show()

def main():
    """Main execution function"""
    print("Starting R² Testing Framework for Disease Classification")
    print("=" * 70)
    
    # Initialize framework
    framework = R2TestingFramework()
    
    # Load datasets
    framework.load_datasets()
    
    # Run tests
    results = framework.test_all_diseases(max_species_per_disease=2)
    
    # Generate report
    summary_df = framework.generate_r2_report()
    
    # Create visualizations
    framework.plot_r2_results()
    
    print("\n" + "=" * 70)
    print("R² TESTING COMPLETE")
    print("=" * 70)
    print("Files generated:")
    print("  - r2_test_results.csv (detailed results)")
    print("  - r2_analysis_plots.png (visualizations)")
    
    return framework, summary_df

if __name__ == "__main__":
    framework, results = main()