#!/usr/bin/env python3
"""
Test script to debug vision model predictions
"""

import requests
import os
import sys

def test_vision_model(image_path, server_url="http://localhost:5000"):
    """Test vision model with a specific image"""
    print(f"Testing image: {image_path}")
    
    if not os.path.exists(image_path):
        print(f"Error: Image file {image_path} not found")
        return
    
    try:
        # Test if server is running
        health_response = requests.get(f"{server_url}/health", timeout=5)
        health_data = health_response.json()
        print(f"Server status: {health_data}")
        
        if not health_data.get('identification_model_loaded', False):
            print("Error: Identification model not loaded")
            return
        
        # Test image prediction
        with open(image_path, 'rb') as f:
            files = {'image': f}
            response = requests.post(f"{server_url}/predict_vision", files=files, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            print(f"Response: {result}")
        else:
            print(f"Error: HTTP {response.status_code}")
            print(f"Response: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("Error: Cannot connect to server. Make sure Flask app is running on port 5000")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    # Test with both images
    images = [
        "Screenshot 2025-08-31 003832.png",
        "Screenshot 2025-09-10 004121.png"
    ]
    
    for image in images:
        if os.path.exists(image):
            print(f"\n{'='*50}")
            test_vision_model(image)
            print(f"{'='*50}")
        else:
            print(f"Image {image} not found")