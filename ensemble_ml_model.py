#!/usr/bin/env python3
"""
Ensemble ML Model using CNN Features + Traditional ML Algorithms
This script extracts features from the trained CNN model and trains
KNN, Random Forest, and SVM for better prediction accuracy.
"""

import tensorflow as tf
import numpy as np
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import joblib
import pickle

class EnsembleMLModel:
    def __init__(self, cnn_model_path="models/plant_disease_recog_model_new.keras", 
                 dataset_path="PlantVillage", img_size=(160, 160)):
        self.cnn_model_path = cnn_model_path
        self.dataset_path = dataset_path
        self.img_size = img_size
        self.cnn_model = None
        self.feature_extractor = None
        self.ml_models = {}
        self.scaler = StandardScaler()
        
    def load_cnn_model(self):
        """Load the trained CNN model"""
        print("📥 Loading CNN model...")
        try:
            self.cnn_model = tf.keras.models.load_model(self.cnn_model_path)
            print("✅ CNN model loaded successfully!")
            print(f"📊 Model summary:")
            self.cnn_model.summary()
            
            # Use the model directly for feature extraction
            # We'll extract features by running inference and getting intermediate outputs
            print("✅ Using direct model for feature extraction")
            
        except Exception as e:
            print(f"❌ Error loading CNN model: {e}")
            return False
        return True
    
    def extract_features_from_dataset(self):
        """Extract features from the entire dataset using CNN"""
        print("\n🔄 Extracting features from dataset...")
        
        features = []
        labels = []
        class_names = []
        
        # Get class directories
        class_dirs = [d for d in os.listdir(self.dataset_path) 
                     if os.path.isdir(os.path.join(self.dataset_path, d))]
        class_dirs.sort()
        
        print(f"📁 Found {len(class_dirs)} classes")
        
        for class_idx, class_name in enumerate(class_dirs):
            class_path = os.path.join(self.dataset_path, class_name)
            image_files = [f for f in os.listdir(class_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            print(f"   Processing {class_name}: {len(image_files)} images")
            
            for img_file in image_files:
                try:
                    # Load and preprocess image
                    img_path = os.path.join(class_path, img_file)
                    img = tf.keras.preprocessing.image.load_img(
                        img_path, target_size=self.img_size
                    )
                    img_array = tf.keras.preprocessing.image.img_to_array(img)
                    img_array = img_array / 255.0  # Normalize
                    img_array = np.expand_dims(img_array, axis=0)
                    
                    # Get prediction probabilities (these are our features)
                    prediction = self.cnn_model.predict(img_array, verbose=0)
                    features.append(prediction.flatten())
                    labels.append(class_idx)
                    class_names.append(class_name)
                    
                except Exception as e:
                    print(f"      Error processing {img_file}: {e}")
                    continue
        
        features = np.array(features)
        labels = np.array(labels)
        
        print(f"✅ Extracted features: {features.shape}")
        print(f"✅ Labels: {labels.shape}")
        
        return features, labels, class_names
    
    def train_traditional_ml_models(self, features, labels):
        """Train KNN, Random Forest, and SVM models"""
        print("\n🤖 Training traditional ML models...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"📊 Training set: {X_train.shape}")
        print(f"📊 Test set: {X_test.shape}")
        
        # Train KNN
        print("\n🔍 Training KNN...")
        knn = KNeighborsClassifier(n_neighbors=5, weights='distance')
        knn.fit(X_train_scaled, y_train)
        knn_pred = knn.predict(X_test_scaled)
        knn_accuracy = accuracy_score(y_test, knn_pred)
        print(f"✅ KNN Accuracy: {knn_accuracy:.4f}")
        
        # Train Random Forest
        print("\n🌲 Training Random Forest...")
        rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        rf.fit(X_train_scaled, y_train)
        rf_pred = rf.predict(X_test_scaled)
        rf_accuracy = accuracy_score(y_test, rf_pred)
        print(f"✅ Random Forest Accuracy: {rf_accuracy:.4f}")
        
        # Train SVM
        print("\n📐 Training SVM...")
        svm = SVC(kernel='rbf', C=1.0, random_state=42, probability=True)
        svm.fit(X_train_scaled, y_train)
        svm_pred = svm.predict(X_test_scaled)
        svm_accuracy = accuracy_score(y_test, svm_pred)
        print(f"✅ SVM Accuracy: {svm_accuracy:.4f}")
        
        # Store models
        self.ml_models = {
            'knn': knn,
            'random_forest': rf,
            'svm': svm
        }
        
        # Print detailed results
        print("\n📊 Detailed Results:")
        print("=" * 50)
        print(f"KNN Accuracy:           {knn_accuracy:.4f}")
        print(f"Random Forest Accuracy: {rf_accuracy:.4f}")
        print(f"SVM Accuracy:           {svm_accuracy:.4f}")
        print(f"Average Accuracy:       {(knn_accuracy + rf_accuracy + svm_accuracy) / 3:.4f}")
        
        return X_test_scaled, y_test
    
    def save_ensemble_models(self):
        """Save all trained models and scaler"""
        print("\n💾 Saving ensemble models...")
        
        # Create models directory if it doesn't exist
        os.makedirs("models", exist_ok=True)
        
        # Save ML models
        for name, model in self.ml_models.items():
            model_path = f"models/{name}_model.pkl"
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            print(f"✅ Saved {name} model: {model_path}")
        
        # Save scaler
        scaler_path = "models/feature_scaler.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        print(f"✅ Saved feature scaler: {scaler_path}")
        
        # Save ensemble info
        ensemble_info = {
            "model_type": "Ensemble ML (CNN Features + Traditional ML)",
            "algorithms": ["KNN", "Random Forest", "SVM"],
            "feature_extractor": "CNN Feature Extraction",
            "input_shape": self.img_size,
            "num_classes": len(self.ml_models['knn'].classes_)
        }
        
        info_path = "models/ensemble_info.json"
        with open(info_path, 'w') as f:
            json.dump(ensemble_info, f, indent=2)
        print(f"✅ Saved ensemble info: {info_path}")
    
    def predict_ensemble(self, image_path):
        """Make prediction using ensemble of models"""
        try:
            # Load and preprocess image
            img = tf.keras.preprocessing.image.load_img(
                image_path, target_size=self.img_size
            )
            img_array = tf.keras.preprocessing.image.img_to_array(img)
            img_array = img_array / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            
            # Extract features
            features = self.cnn_model.predict(img_array, verbose=0)
            features_flat = features.flatten().reshape(1, -1)
            
            # Scale features
            features_scaled = self.scaler.transform(features_flat)
            
            # Get predictions from all models
            predictions = {}
            for name, model in self.ml_models.items():
                pred = model.predict(features_scaled)[0]
                prob = model.predict_proba(features_scaled)[0]
                confidence = prob.max()
                predictions[name] = {
                    'prediction': pred,
                    'confidence': confidence,
                    'probabilities': prob
                }
            
            return predictions
            
        except Exception as e:
            print(f"❌ Error in ensemble prediction: {e}")
            return None

def main():
    print("🚀 Ensemble ML Model Training")
    print("=" * 50)
    
    # Initialize ensemble model
    ensemble = EnsembleMLModel()
    
    # Load CNN model
    if not ensemble.load_cnn_model():
        print("❌ Failed to load CNN model. Exiting.")
        return
    
    # Extract features
    features, labels, class_names = ensemble.extract_features_from_dataset()
    
    # Train traditional ML models
    X_test, y_test = ensemble.train_traditional_ml_models(features, labels)
    
    # Save models
    ensemble.save_ensemble_models()
    
    print("\n🎉 Ensemble ML training completed!")
    print("📁 Models saved in 'models/' directory")
    print("\n🔮 Next steps:")
    print("   1. Update app.py to use ensemble predictions")
    print("   2. Test with real images")
    print("   3. Compare accuracy with original CNN")

if __name__ == "__main__":
    main()
