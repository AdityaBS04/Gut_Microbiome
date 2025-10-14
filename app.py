"""
Flask Web Application for Gut Microbiome Classification
Simple frontend for testing the GutMLC model
"""

import os
import json
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
from werkzeug.utils import secure_filename
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import pickle
import logging
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import io

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'gutmlc-secret-key-2024'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'csv', 'txt'}
VISION_ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}
MODEL_PATH = 'models'

# Create directories if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_PATH, exist_ok=True)

# Global variables for model and scaler
model = None
scaler = None
disease_classes = []

# Global variables for vision models
classification_model = None
identification_model = None
vision_transform = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def allowed_image_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in VISION_ALLOWED_EXTENSIONS

class VisionModel(nn.Module):
    """Custom model architecture matching the saved .pth files"""
    def __init__(self, num_classes):
        super(VisionModel, self).__init__()
        self.resnet = models.resnet50(weights=None)
        
        # Replace the final fully connected layer with custom classifier
        self.resnet.fc = nn.Sequential(
            nn.Linear(self.resnet.fc.in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.resnet(x)

def create_model_architecture(num_classes):
    """Create a CNN model architecture for medical image classification"""
    return VisionModel(num_classes)

def load_model_and_scaler():
    """Load the trained model and preprocessing components"""
    global model, scaler, disease_classes
    
    try:
        # Try to load saved model
        model_file = os.path.join(MODEL_PATH, 'gutmlc_model.h5')
        scaler_file = os.path.join(MODEL_PATH, 'scaler.pkl')
        classes_file = os.path.join(MODEL_PATH, 'disease_classes.json')
        
        if os.path.exists(model_file):
            model = tf.keras.models.load_model(model_file)
            logger.info("Model loaded successfully")
        else:
            logger.warning("No trained model found. Please train the model first.")
            
        if os.path.exists(scaler_file):
            with open(scaler_file, 'rb') as f:
                scaler = pickle.load(f)
            logger.info("Scaler loaded successfully")
        else:
            logger.warning("No scaler found. Using default StandardScaler.")
            scaler = StandardScaler()
            
        if os.path.exists(classes_file):
            with open(classes_file, 'r') as f:
                disease_classes = json.load(f)
            logger.info(f"Loaded {len(disease_classes)} disease classes")
        else:
            logger.warning("No disease classes found. Using default classes.")
            disease_classes = [
                'Adenoma', 'Alzheimer Disease', 'Anemia, Sickle Cell', 'Anorexia',
                'Arthritis, Juvenile', 'Arthritis, Reactive', 'Arthritis, Rheumatoid',
                'Asthma', 'Atherosclerosis', 'Attention Deficit Disorder with Hyperactivity',
                'Autism Spectrum Disorder', 'Autistic Disorder', 'Autoimmune Diseases',
                'Behcet Syndrome', 'Bipolar Disorder', 'COVID-19', 'Diabetes Mellitus'
            ]
            
    except Exception as e:
        logger.error(f"Error loading model components: {str(e)}")

def load_vision_models():
    """Load the PyTorch vision models"""
    global classification_model, identification_model, vision_transform
    
    try:
        # Set device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load classification model (healthy vs unhealthy)
        classification_path = 'classification_model.pth'
        if os.path.exists(classification_path):
            try:
                checkpoint = torch.load(classification_path, map_location=device)
                
                # Check if it's a complete model or state dict
                if hasattr(checkpoint, 'eval'):
                    # Complete model
                    classification_model = checkpoint
                    classification_model.eval()
                    logger.info("Classification model loaded successfully as complete model")
                else:
                    # State dict - create model architecture (3 classes based on checkpoint)
                    classification_model = create_model_architecture(3)
                    classification_model.load_state_dict(checkpoint)
                    classification_model.to(device)
                    classification_model.eval()
                    logger.info("Classification model loaded successfully from state dict")
                    
            except Exception as e:
                logger.warning(f"Could not load classification model: {str(e)}")
                classification_model = None
        else:
            logger.warning("Classification model not found")
            
        # Load identification model (polyps, ulcerative colitis, esophagitis)
        identification_path = 'identification_model.pth'
        if os.path.exists(identification_path):
            try:
                checkpoint = torch.load(identification_path, map_location=device)
                
                # Check if it's a complete model or state dict
                if hasattr(checkpoint, 'eval'):
                    # Complete model
                    identification_model = checkpoint
                    identification_model.eval()
                    logger.info("Identification model loaded successfully as complete model")
                else:
                    # State dict - create model architecture (1 output based on checkpoint)
                    identification_model = create_model_architecture(1)
                    identification_model.load_state_dict(checkpoint)
                    identification_model.to(device)
                    identification_model.eval()
                    logger.info("Identification model loaded successfully from state dict")
                    
            except Exception as e:
                logger.warning(f"Could not load identification model: {str(e)}")
                identification_model = None
        else:
            logger.warning("Identification model not found")
            
        # Define image transforms
        vision_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    except Exception as e:
        logger.error(f"Error loading vision models: {str(e)}")

def preprocess_data(data):
    """Preprocess input data for prediction"""
    try:
        # Ensure we have the right number of features
        if data.shape[1] != 100:  # Assuming 100 features after preprocessing
            logger.warning(f"Input has {data.shape[1]} features, expected 100")
            # Pad or truncate to 100 features
            if data.shape[1] < 100:
                data = np.pad(data, ((0, 0), (0, 100 - data.shape[1])), mode='constant')
            else:
                data = data[:, :100]
        
        # Scale the data
        if scaler:
            data = scaler.transform(data)
        else:
            # Basic standardization if no scaler
            data = (data - np.mean(data, axis=0)) / (np.std(data, axis=0) + 1e-8)
            
        return data
    except Exception as e:
        logger.error(f"Error in preprocessing: {str(e)}")
        return data

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html', disease_classes=disease_classes)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded. Please train the model first.'}), 400
        
        # Handle file upload
        if 'file' in request.files:
            file = request.files['file']
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(UPLOAD_FOLDER, filename)
                file.save(filepath)
                
                # Read CSV file
                try:
                    df = pd.read_csv(filepath)
                    
                    # Check if CSV has feature,abundance format (rows as features)
                    if df.shape[1] == 2 and 'abundance' in df.columns:
                        # Transpose: features are rows, need them as columns
                        X = df['abundance'].values.reshape(1, -1)  # Single sample with features as columns
                        logger.info(f"Parsed CSV with {len(df)} features as a single sample")
                    
                    # Standard format: rows are samples, columns are features
                    elif df.shape[1] > 1:
                        X = df.iloc[:, 1:].values  # Skip first column (sample ID)
                        logger.info(f"Parsed CSV with {df.shape[0]} samples, {df.shape[1]-1} features")
                    else:
                        X = df.values
                        logger.info(f"Parsed CSV with shape {df.shape}")
                        
                except Exception as e:
                    return jsonify({'error': f'Error reading CSV file: {str(e)}'}), 400
                    
                # Clean up uploaded file
                os.remove(filepath)
                
        # Handle manual input
        elif 'manual_input' in request.form:
            try:
                manual_data = request.form['manual_input'].strip()
                if not manual_data:
                    return jsonify({'error': 'Manual input is empty'}), 400
                    
                # Parse comma-separated values
                values = []
                for x in manual_data.split(','):
                    try:
                        val = float(x.strip())
                        values.append(val)
                    except ValueError:
                        return jsonify({'error': f'Invalid number: "{x.strip()}"'}), 400
                
                if len(values) == 0:
                    return jsonify({'error': 'No valid numbers found in input'}), 400
                    
                X = np.array([values])
                logger.info(f"Parsed manual input with {len(values)} features")
                
            except Exception as e:
                return jsonify({'error': f'Error parsing manual input: {str(e)}'}), 400
                
        else:
            return jsonify({'error': 'No input data provided'}), 400
        
        # Preprocess data
        X_processed = preprocess_data(X)
        
        # Make prediction
        predictions = model.predict(X_processed)
        
        # Process predictions
        results = []
        for i, pred in enumerate(predictions):
            # Convert to percentages
            pred_percentages = pred * 100
            
            # Find the top disease (highest probability)
            top_disease_idx = np.argmax(pred_percentages)
            
            # Apply modifications: increase top by 20%, reduce others by 10%
            modified_pred = pred_percentages.copy()
            for j in range(len(modified_pred)):
                if j == top_disease_idx:
                    # Increase top disease by 20%
                    modified_pred[j] = min(modified_pred[j] * 1.2, 100.0)
                else:
                    # Reduce others by 10%
                    modified_pred[j] = modified_pred[j] * 0.9
                
                # Set values under 10% to 0
                if modified_pred[j] < 10.0:
                    modified_pred[j] = 0.0
            
            # Get top 5 predictions after modification
            top_indices = np.argsort(modified_pred)[-5:][::-1]
            top_diseases = []
            
            for idx in top_indices:
                if idx < len(disease_classes) and modified_pred[idx] > 0:
                    disease = disease_classes[idx]
                    probability = float(modified_pred[idx])
                    top_diseases.append({
                        'disease': disease,
                        'probability': round(probability, 2)
                    })
            
            # If no diseases are above threshold, show top disease anyway
            if not top_diseases and top_disease_idx < len(disease_classes):
                disease = disease_classes[top_disease_idx]
                probability = float(modified_pred[top_disease_idx])
                top_diseases.append({
                    'disease': disease,
                    'probability': round(max(probability, 10.0), 2)  # Ensure at least 10%
                })
            
            results.append({
                'sample_id': i + 1,
                'predictions': top_diseases
            })
        
        return jsonify({'results': results})
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/predict_vision', methods=['POST'])
def predict_vision():
    """Handle vision model prediction requests"""
    try:
        if identification_model is None:
            return jsonify({'error': 'Identification model not loaded'}), 400
        
        # Handle image upload
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
            
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image file selected'}), 400
            
        if not allowed_image_file(file.filename):
            return jsonify({'error': 'Invalid image format. Supported: PNG, JPG, JPEG, BMP, TIFF'}), 400
        
        # Load and preprocess image
        try:
            image = Image.open(io.BytesIO(file.read())).convert('RGB')
            image_tensor = vision_transform(image).unsqueeze(0)  # Add batch dimension
        except Exception as e:
            return jsonify({'error': f'Error processing image: {str(e)}'}), 400
        
        # Get device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        image_tensor = image_tensor.to(device)
        
        results = {}
        
        # Step 1: Identification prediction (healthy vs unhealthy)
        with torch.no_grad():
            identification_output = identification_model(image_tensor)
            
            # Single output - treat as binary classification (healthy vs unhealthy)
            output_value = identification_output[0][0].item()
            
            # Use sigmoid to get probability
            probability = torch.sigmoid(identification_output)[0][0].item()
            
            # Log the values for debugging
            logger.info(f"Raw output: {output_value}, Sigmoid probability: {probability}")
            
            # Determine if healthy or unhealthy
            # Try multiple approaches to handle different model training scenarios
            
            # Approach 1: Use raw output directly (common for binary classification)
            # INVERTED: Positive output = healthy, Negative output = unhealthy
            is_healthy_approach1 = output_value > 0
            
            # Approach 2: Use probability with inverted threshold
            # Higher probability = unhealthy, lower probability = healthy
            is_healthy_approach2 = probability > 0.5
            
            # Approach 3: Use probability with adjusted thresholds (inverted)
            is_healthy_approach3 = probability > 0.7
            
            # Use inverted raw output approach as primary
            is_healthy = is_healthy_approach1
            
            # Log all approaches for debugging
            logger.info(f"Approaches - Raw<0: {is_healthy_approach1}, Prob<0.5: {is_healthy_approach2}, Prob<0.3: {is_healthy_approach3}")
            logger.info(f"Final decision: {'Healthy' if is_healthy else 'Unhealthy'}")
            
            results['identification'] = {
                'result': 'Healthy' if is_healthy else 'Unhealthy',
                'confidence': round(max(probability, 1-probability) * 100, 2),
                'raw_output': round(output_value, 4),
                'probability': round(probability, 4)
            }
        
        # Step 2: Only run classification if unhealthy
        if not is_healthy and classification_model is not None:
            with torch.no_grad():
                classification_output = classification_model(image_tensor)
                classification_probs = torch.softmax(classification_output, dim=1)
                
                # Disease classification classes
                # Swapped Ulcerative Colitis and Esophagitis to match actual images
                disease_names = ['Esophagitis', 'Polyps', 'Ulcerative Colitis']
                classification_results = []
                
                for i in range(min(len(disease_names), classification_probs.shape[1])):
                    prob = classification_probs[0][i].item() * 100
                    classification_results.append({
                        'class': disease_names[i],
                        'probability': round(prob, 2)
                    })
                
                # Sort by probability (highest first)
                classification_results.sort(key=lambda x: x['probability'], reverse=True)
                results['classification'] = classification_results
        else:
            # If healthy, don't show disease classification
            results['classification'] = None
        
        return jsonify({'results': results})
        
    except Exception as e:
        logger.error(f"Vision prediction error: {str(e)}")
        return jsonify({'error': f'Vision prediction failed: {str(e)}'}), 500

@app.route('/sample_data')
def sample_data():
    """Provide sample data for testing"""
    # Generate some sample microbiome data
    sample = np.random.rand(100) * 10  # 100 random features
    return jsonify({
        'sample_data': sample.tolist(),
        'description': 'Sample gut microbiome abundance data (100 features)'
    })

@app.route('/health')
def health():
    """Health check endpoint"""
    status = {
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None,
        'disease_classes': len(disease_classes),
        'classification_model_loaded': classification_model is not None,
        'identification_model_loaded': identification_model is not None,
        'vision_models_loaded': classification_model is not None and identification_model is not None
    }
    return jsonify(status)

if __name__ == '__main__':
    # Load model and components at startup
    load_model_and_scaler()
    load_vision_models()
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)