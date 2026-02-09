#!/usr/bin/env python3
"""
Test script to verify CNN predictions are working correctly
"""

import numpy as np
import tensorflow as tf
import os
import json

def test_cnn_predictions():
    """Test CNN predictions on different images"""
    
    # Load the CNN model
    print("📥 Loading CNN model...")
    try:
        cnn_model = tf.keras.models.load_model("models/plant_disease_recog_model_new.keras")
        print("✅ CNN model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading CNN model: {e}")
        return
    
    # Load class names
    print("📥 Loading class names...")
    try:
        with open("models/class_info.json", 'r') as f:
            class_info = json.load(f)
        class_names = [disease['name'] for disease in class_info]
        print(f"✅ Loaded {len(class_names)} classes")
    except Exception as e:
        print(f"❌ Error loading class names: {e}")
        return
    
    # Test images from different classes
    test_images = [
        "uploadimages/00d8f10f-5038-4e0f-bb58-0b885ddc0cc5___RS_Early.B_8722.JPG",  # Potato Early Blight
        "uploadimages/00fc2ee5-729f-4757-8aeb-65c3355874f2___RS_HL_1864.JPG",        # Potato Healthy
        "uploadimages/000ec6ea-9063-4c33-8abe-d58ca8a88878___PSU_CG_2169.JPG",       # Tomato Mosaic Virus
        "uploadimages/00f2e69a-1e56-412d-8a79-fdce794a17e4___JR_B.Spot_3132.JPG"     # Pepper Bacterial Spot
    ]
    
    print("\n🧪 Testing CNN predictions on different images...")
    
    for i, image_path in enumerate(test_images):
        if not os.path.exists(image_path):
            print(f"⚠️  Image {i+1} not found: {image_path}")
            continue
            
        try:
            # Load and preprocess image
            img = tf.keras.preprocessing.image.load_img(image_path, target_size=(160, 160))
            img_array = tf.keras.preprocessing.image.img_to_array(img)
            img_array = img_array / 255.0  # Normalize
            img_array = np.expand_dims(img_array, axis=0)
            
            # Get CNN prediction
            prediction = cnn_model.predict(img_array, verbose=0)
            class_index = prediction.argmax()
            confidence = prediction.max()
            predicted_class = class_names[class_index]
            
            print(f"🖼️  Image {i+1}: {os.path.basename(image_path)}")
            print(f"   Predicted: {predicted_class}")
            print(f"   Confidence: {confidence:.3f}")
            print(f"   Class Index: {class_index}")
            
            # Show top 3 predictions
            top_indices = prediction[0].argsort()[-3:][::-1]
            print("   Top 3 predictions:")
            for idx in top_indices:
                print(f"     {class_names[idx]}: {prediction[0][idx]:.3f}")
            print()
            
        except Exception as e:
            print(f"❌ Error processing image {i+1}: {e}")
            continue

if __name__ == "__main__":
    test_cnn_predictions()
