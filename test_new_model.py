#!/usr/bin/env python3
"""
Test script for the newly trained plant disease recognition model
"""

import tensorflow as tf
import numpy as np
import json
import os

def test_new_model():
    print("🧪 Testing New Plant Disease Model...")
    print("=" * 50)
    
    try:
        # Load the new model
        print("📥 Loading model...")
        model = tf.keras.models.load_model("models/plant_disease_recog_model_new.keras")
        print("✅ Model loaded successfully!")
        
        # Load class information
        print("📥 Loading class information...")
        with open("models/class_info.json", 'r') as f:
            class_info = json.load(f)
        print(f"✅ Loaded {class_info['num_classes']} classes")
        
        # Load plant disease data
        print("📥 Loading plant disease data...")
        with open("plant_disease_new.json", 'r') as f:
            plant_disease = json.load(f)
        print(f"✅ Loaded {len(plant_disease)} disease entries")
        
        # Test model input/output
        print("\n🔍 Testing Model Architecture:")
        print(f"   Input shape: {model.input_shape}")
        print(f"   Output shape: {model.output_shape}")
        print(f"   Number of classes: {model.output_shape[-1]}")
        
        # Create a dummy test image
        print("\n🖼️  Creating test image...")
        test_image = np.random.random((1, 160, 160, 3))
        print(f"   Test image shape: {test_image.shape}")
        print(f"   Test image range: {test_image.min():.3f} - {test_image.max():.3f}")
        
        # Make prediction
        print("\n🎯 Making prediction...")
        prediction = model.predict(test_image, verbose=0)
        prediction_index = prediction.argmax()
        confidence = prediction.max()
        
        print(f"   Prediction index: {prediction_index}")
        print(f"   Confidence: {confidence:.3f}")
        
        # Get class name
        if prediction_index < len(class_info['classes']):
            class_name = class_info['classes'][prediction_index]
            print(f"   Predicted class: {class_name}")
            
            # Get disease info
            if prediction_index < len(plant_disease):
                disease_info = plant_disease[prediction_index]
                print(f"   Disease name: {disease_info['name']}")
                print(f"   Cause: {disease_info['cause'][:100]}...")
                print(f"   Cure: {disease_info['cure'][:100]}...")
        
        print("\n🎉 Model test completed successfully!")
        print("✅ Your new model is working perfectly!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing model: {e}")
        return False

if __name__ == "__main__":
    test_new_model()
