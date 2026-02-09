#!/usr/bin/env python3
"""
Plant Disease Recognition Model Training Script
Trained on PlantVillage dataset for compatibility with the Flask app
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class PlantDiseaseTrainer:
    def __init__(self, dataset_path="PlantVillage", img_size=(160, 160), batch_size=32):
        self.dataset_path = dataset_path
        self.img_size = img_size
        self.batch_size = batch_size
        self.classes = []
        self.num_classes = 0
        self.model = None
        
    def load_dataset_info(self):
        """Load dataset information and class names"""
        print("🔍 Loading dataset information...")
        
        # Get all class directories
        self.classes = sorted([d for d in os.listdir(self.dataset_path) 
                              if os.path.isdir(os.path.join(self.dataset_path, d))])
        self.num_classes = len(self.classes)
        
        print(f"✅ Found {self.num_classes} classes:")
        for i, class_name in enumerate(self.classes):
            class_path = os.path.join(self.dataset_path, class_name)
            num_images = len([f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            print(f"   {i+1:2d}. {class_name}: {num_images} images")
        
        return self.classes
    
    def create_data_generators(self):
        """Create data generators with augmentation for training"""
        print("\n🔄 Creating data generators...")
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2
        )
        
        # Only rescaling for validation
        val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )
        
        # Training generator
        self.train_generator = train_datagen.flow_from_directory(
            self.dataset_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        # Validation generator
        self.val_generator = val_datagen.flow_from_directory(
            self.dataset_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        print(f"✅ Training samples: {self.train_generator.samples}")
        print(f"✅ Validation samples: {self.val_generator.samples}")
        
        return self.train_generator, self.val_generator
    
    def build_model(self):
        """Build the model architecture"""
        print("\n🏗️ Building model architecture...")
        
        # Create a custom CNN architecture that's robust and compatible
        self.model = keras.Sequential([
            # Input layer - expecting RGB images (160x160x3)
            layers.Input(shape=(*self.img_size, 3)),
            
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth Convolutional Block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Global pooling and dense layers
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile the model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("✅ Model architecture:")
        self.model.summary()
        
        return self.model
    
    def train_model(self, epochs=50):
        """Train the model"""
        print(f"\n🚀 Starting training for {epochs} epochs...")
        
        # Callbacks
        callbacks = [
            ModelCheckpoint(
                'models/plant_disease_model_best.keras',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train the model
        history = self.model.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.val_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def fine_tune_model(self, epochs=20):
        """Fine-tune the model by reducing learning rate"""
        print("\n🔧 Fine-tuning model with lower learning rate...")
        
        # Recompile with lower learning rate for fine-tuning
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("✅ Fine-tuning with reduced learning rate: 0.0001")
        
        # Fine-tune
        history = self.model.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.val_generator,
            callbacks=[
                ModelCheckpoint(
                    'models/plant_disease_model_final.keras',
                    monitor='val_accuracy',
                    save_best_only=True,
                    mode='max',
                    verbose=1
                ),
                EarlyStopping(
                    monitor='val_loss',
                    patience=8,
                    restore_best_weights=True,
                    verbose=1
                )
            ],
            verbose=1
        )
        
        return history
    
    def evaluate_model(self):
        """Evaluate the model performance"""
        print("\n📊 Evaluating model performance...")
        
        # Get predictions
        val_predictions = self.model.predict(self.val_generator, verbose=0)
        val_true = self.val_generator.classes
        
        # Convert predictions to class indices
        val_pred_classes = np.argmax(val_predictions, axis=1)
        
        # Calculate accuracy
        accuracy = np.mean(val_pred_classes == val_true)
        print(f"✅ Validation Accuracy: {accuracy:.4f}")
        
        # Classification report
        print("\n📋 Classification Report:")
        print(classification_report(val_true, val_pred_classes, 
                                  target_names=self.classes))
        
        return accuracy, val_predictions, val_true
    
    def save_model(self, filename="plant_disease_recog_model_new.keras"):
        """Save the trained model"""
        print(f"\n💾 Saving model as {filename}...")
        
        # Ensure models directory exists
        os.makedirs('models', exist_ok=True)
        
        # Save the model
        model_path = os.path.join('models', filename)
        self.model.save(model_path)
        
        print(f"✅ Model saved to: {model_path}")
        
        # Save class names for the app
        class_info = {
            "classes": self.classes,
            "num_classes": self.num_classes,
            "img_size": self.img_size,
            "model_type": "Custom CNN Architecture"
        }
        
        with open('models/class_info.json', 'w') as f:
            json.dump(class_info, f, indent=2)
        
        print("✅ Class information saved to: models/class_info.json")
        
        return model_path
    
    def plot_training_history(self, history):
        """Plot training history"""
        print("\n📈 Plotting training history...")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        ax1.plot(history.history['accuracy'], label='Training Accuracy')
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot loss
        ax2.plot(history.history['loss'], label='Training Loss')
        ax2.plot(history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('models/training_history.png', dpi=300, bbox_inches='tight')
        print("✅ Training history plot saved to: models/training_history.png")
        
        return fig

def main():
    """Main training function"""
    print("🌱 Plant Disease Recognition Model Training")
    print("=" * 50)
    
    # Initialize trainer
    trainer = PlantDiseaseTrainer()
    
    try:
        # Load dataset info
        classes = trainer.load_dataset_info()
        
        # Create data generators
        train_gen, val_gen = trainer.create_data_generators()
        
        # Build model
        model = trainer.build_model()
        
        # Train model
        print("\n" + "="*50)
        print("🚀 PHASE 1: Initial Training")
        print("="*50)
        history1 = trainer.train_model(epochs=30)
        
        # Fine-tune model
        print("\n" + "="*50)
        print("🔧 PHASE 2: Fine-tuning")
        print("="*50)
        history2 = trainer.fine_tune_model(epochs=15)
        
        # Evaluate model
        accuracy, predictions, true_labels = trainer.evaluate_model()
        
        # Save model
        model_path = trainer.save_model()
        
        # Plot training history
        # Combine histories for plotting
        combined_history = {
            'accuracy': history1.history['accuracy'] + history2.history['accuracy'],
            'val_accuracy': history1.history['val_accuracy'] + history2.history['val_accuracy'],
            'loss': history1.history['loss'] + history2.history['loss'],
            'val_loss': history1.history['val_loss'] + history2.history['val_loss']
        }
        
        # Create a mock history object for plotting
        class MockHistory:
            def __init__(self, history_dict):
                self.history = history_dict
        
        mock_history = MockHistory(combined_history)
        trainer.plot_training_history(mock_history)
        
        print("\n🎉 Training completed successfully!")
        print(f"📊 Final Validation Accuracy: {accuracy:.4f}")
        print(f"💾 Model saved to: {model_path}")
        print(f"🔧 Ready to use with your Flask app!")
        
    except Exception as e:
        print(f"❌ Error during training: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
