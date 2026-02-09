import os
import numpy as np
from flask import Flask, request, render_template, jsonify, redirect, url_for, flash, session
from werkzeug.utils import secure_filename
from PIL import Image
import json
import pickle
import tensorflow as tf
from database import init_database, register_user, authenticate_user, validate_registration_data, save_prediction, get_user_predictions

# Load environment variables (optional - app works without it using fallback defaults)
# python-dotenv is optional - if not installed, app uses default configuration
try:
    from dotenv import load_dotenv  # noqa: F401
    load_dotenv()
    print("✅ Environment variables loaded from .env file")
except ImportError:
    # python-dotenv not installed - this is OK, app will use default values
    pass
except Exception as e:
    print(f"⚠️ Could not load .env file: {e}. Using default configuration.")

app = Flask(__name__)
# Use environment variable for secret key, fallback to a default (change in production!)
app.secret_key = os.getenv('SECRET_KEY', 'your-secret-key-here-change-in-production-CHANGE-THIS-IN-PRODUCTION')

# Configuration
UPLOAD_FOLDER = 'uploadimages'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Global variables for models
cnn_model = None
ensemble_models = {}
feature_scaler = None
plant_disease = []
class_names = []

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_ensemble_models():
    """Load all ensemble ML models"""
    global ensemble_models, feature_scaler
    
    try:
        # Load KNN model
        with open("models/knn_model.pkl", 'rb') as f:
            ensemble_models['knn'] = pickle.load(f)
        print("✅ KNN model loaded successfully!")
        
        # Load Random Forest model
        with open("models/random_forest_model.pkl", 'rb') as f:
            ensemble_models['random_forest'] = pickle.load(f)
        print("✅ Random Forest model loaded successfully!")
        
        # Load SVM model
        with open("models/svm_model.pkl", 'rb') as f:
            ensemble_models['svm'] = pickle.load(f)
        print("✅ SVM model loaded successfully!")
        
        # Load feature scaler
        with open("models/feature_scaler.pkl", 'rb') as f:
            feature_scaler = pickle.load(f)
        print("✅ Feature scaler loaded successfully!")
        
        return True
        
    except Exception as e:
        print(f"❌ Error loading ensemble models: {e}")
        return False

def load_model_with_fix():
    """Load the new trained model"""
    global cnn_model
    try:
        # Load the new trained model
        cnn_model = tf.keras.models.load_model("models/plant_disease_recog_model_new.keras")
        print("✅ New trained model loaded successfully!")
        return True
    except Exception as e:
        print(f"❌ Error loading new model: {e}")
        return False

def extract_features(image_path):
    """Extract features from image using CNN model"""
    try:
        # Load and preprocess image
        img = tf.keras.preprocessing.image.load_img(image_path, target_size=(160, 160))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        
        img_array = img_array / 255.0  # Normalize
        img_array = np.expand_dims(img_array, axis=0)
        
        # Get CNN prediction probabilities (these are our features for ensemble models)
        cnn_prediction = cnn_model.predict(img_array, verbose=0)
        
        return cnn_prediction.flatten()
        
    except Exception as e:
        print(f"❌ Error extracting features: {e}")
        return None

def get_cnn_prediction(image_path):
    """Get fresh CNN prediction for the image"""
    try:
        # Load and preprocess image
        img = tf.keras.preprocessing.image.load_img(image_path, target_size=(160, 160))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        
        img_array = img_array / 255.0  # Normalize
        img_array = np.expand_dims(img_array, axis=0)
        
        # Get CNN prediction probabilities
        cnn_prediction = cnn_model.predict(img_array, verbose=0)
        
        return cnn_prediction.flatten()
        
    except Exception as e:
        print(f"❌ Error getting CNN prediction: {e}")
        return None

def ensemble_predict(features):
    """Make prediction using ensemble of ML models"""
    try:
        # Scale features
        features_scaled = feature_scaler.transform(features.reshape(1, -1))
        
        # Get predictions from all models
        predictions = {}
        for name, model in ensemble_models.items():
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

def is_plant_image(image_path):
    """Validate if image is a plant leaf - rejects cars, people, and other non-plant images"""
    try:
        # Load image
        img = tf.keras.preprocessing.image.load_img(image_path, target_size=(160, 160))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        
        # Convert to grayscale for analysis
        gray = tf.image.rgb_to_grayscale(img_array)
        
        # Calculate basic image statistics
        mean_brightness = tf.reduce_mean(gray)
        std_brightness = tf.math.reduce_std(gray)
        
        # Extract color channels
        red_channel = img_array[:, :, 0]    # Red channel
        green_channel = img_array[:, :, 1]  # Green channel
        blue_channel = img_array[:, :, 2]   # Blue channel
        
        # Check if green is dominant (typical for plants)
        green_dominance = tf.reduce_mean(green_channel) > tf.reduce_mean(red_channel) and tf.reduce_mean(green_channel) > tf.reduce_mean(blue_channel)
        
        # Check brightness range (plants shouldn't be extremely bright or dark)
        brightness_ok = 30 < mean_brightness < 200
        
        # Check texture (plants should have some variation)
        texture_ok = std_brightness > 25
        
        # Additional check: green should be significantly dominant (not just slightly higher)
        # Made much more lenient - reduced from +15 to +5 points
        green_dominance = (tf.reduce_mean(green_channel) > tf.reduce_mean(red_channel) + 5 and 
                          tf.reduce_mean(green_channel) > tf.reduce_mean(blue_channel) + 5)
        
        # CRITICAL CHECK: Calculate percentage of green pixels
        # A plant leaf should have at least 35% green pixels - STRICTER
        green_threshold = 0.35  # 35% - increased from 30%
        green_pixels = tf.reduce_sum(tf.cast(green_channel > (red_channel + blue_channel) / 2, tf.float32))
        total_pixels = tf.cast(tf.shape(green_channel)[0] * tf.shape(green_channel)[1], tf.float32)
        green_percentage = green_pixels / total_pixels
        
        # Also check that green channel average is significantly higher than red and blue
        mean_green = tf.reduce_mean(green_channel)
        mean_red = tf.reduce_mean(red_channel)
        mean_blue = tf.reduce_mean(blue_channel)
        green_dominance_strong = (mean_green > mean_red + 10) and (mean_green > mean_blue + 10)
        
        green_percentage_ok = green_percentage > green_threshold and green_dominance_strong
        
        # Check for edge density (plants typically have more natural edges, cars have sharp geometric edges)
        # Convert to grayscale for edge detection
        gray_np = tf.cast(gray, tf.float32)
        
        # SIMPLIFIED edge detection to avoid shape mismatch errors
        # Calculate horizontal and vertical gradients separately
        # Horizontal gradient (left to right)
        grad_h = gray_np[:, 1:] - gray_np[:, :-1]  # Shape: [160, 159]
        grad_h_mean = tf.reduce_mean(tf.abs(grad_h))
        
        # Vertical gradient (top to bottom)  
        grad_v = gray_np[1:, :] - gray_np[:-1, :]  # Shape: [159, 160]
        grad_v_mean = tf.reduce_mean(tf.abs(grad_v))
        
        # Combined edge measure (average of horizontal and vertical gradients)
        edge_density = (grad_h_mean + grad_v_mean) / 2.0
        
        # Plants typically have moderate edge density (not too low, not too high)
        # Widened range to accommodate more plant textures
        edge_ok = 3 < edge_density < 80
        
        # Check for large uniform areas (cars often have large uniform colored surfaces)
        # Calculate local variance in small patches
        # NOTE: Convert Tensor variances to Python floats to avoid TensorFlow
        # tensors being used in Python boolean context (which raises errors).
        patch_size = 20
        local_variance = []
        for i in range(0, 160 - patch_size, patch_size):
            for j in range(0, 160 - patch_size, patch_size):
                patch = gray_np[i:i+patch_size, j:j+patch_size]
                # tf.math.reduce_variance returns a Tensor; convert to float
                patch_variance = tf.math.reduce_variance(patch)
                try:
                    patch_variance_value = float(patch_variance.numpy())
                except AttributeError:
                    # Fallback in case .numpy() is not available (e.g. non-eager mode)
                    patch_variance_value = float(patch_variance)
                local_variance.append(patch_variance_value)
        
        # If many patches have very low variance, it might be a car
        # Made more lenient for plant images
        low_variance_patches = sum(1 for v in local_variance if v < 100)
        uniform_area_ok = low_variance_patches < len(local_variance) * 0.8  # Max 80% can be uniform (was 70%)
        
        # Additional check: Look for large rectangular areas (typical of car bodies)
        # Calculate horizontal and vertical line density
        horizontal_lines = tf.reduce_sum(tf.abs(gray_np[:, 1:] - gray_np[:, :-1]), axis=1)
        vertical_lines = tf.reduce_sum(tf.abs(gray_np[1:, :] - gray_np[:-1, :]), axis=0)
        
        # If there are many strong horizontal/vertical lines, it might be a car
        strong_horizontal = tf.reduce_sum(tf.cast(horizontal_lines > 1000, tf.int32))
        strong_vertical = tf.reduce_sum(tf.cast(vertical_lines > 1000, tf.int32))
        
        # Plants shouldn't have too many strong geometric lines
        # Made more lenient for plant images - plants naturally have many edges
        geometric_lines_ok = (strong_horizontal < 200 and strong_vertical < 200)  # Was 120, increased significantly
        
        # CRITICAL CHECK: Detect large white areas (typical of car bodies)
        # White pixels have high values in all channels
        white_threshold = 200  # Brightness threshold for white
        white_pixels = tf.reduce_sum(tf.cast(
            (red_channel > white_threshold) & 
            (green_channel > white_threshold) & 
            (blue_channel > white_threshold), tf.float32))
        white_percentage = white_pixels / total_pixels
        
        # If more than 25% of pixels are white, it's likely a car (increased from 15%)
        white_area_ok = white_percentage < 0.25
        
        # NEW CHECK: Detect large blue areas (typical of car bodies, sky, water)
        blue_threshold = 150
        blue_dominant_pixels = tf.reduce_sum(tf.cast(
            (blue_channel > blue_threshold) & 
            (blue_channel > red_channel + 30) & 
            (blue_channel > green_channel + 30), tf.float32))
        blue_percentage = blue_dominant_pixels / total_pixels
        
        # If more than 30% of pixels are blue-dominant, it's likely not a plant (increased from 25%)
        blue_area_ok = blue_percentage < 0.30
        
        # NEW CHECK: Detect large red areas (typical of car bodies, buildings)
        red_threshold = 150
        red_dominant_pixels = tf.reduce_sum(tf.cast(
            (red_channel > red_threshold) & 
            (red_channel > green_channel + 30) & 
            (red_channel > blue_channel + 30), tf.float32))
        red_percentage = red_dominant_pixels / total_pixels
        
        # If more than 25% of pixels are red-dominant, it's likely not a plant (increased from 20%)
        red_area_ok = red_percentage < 0.25
        
        # NEW CHECK: Detect large gray areas (typical of shadows, veins in leaves)
        gray_threshold = 50  # Threshold for gray detection
        gray_pixels = tf.reduce_sum(tf.cast(
            (tf.abs(red_channel - green_channel) < gray_threshold) & 
            (tf.abs(red_channel - blue_channel) < gray_threshold) & 
            (tf.abs(green_channel - blue_channel) < gray_threshold) &
            (red_channel > 80) & (red_channel < 180), tf.float32))
        gray_percentage = gray_pixels / total_pixels
        
        # If more than 75% of pixels are gray, it's likely not a plant (increased from 50% to accommodate leaf shadows/veins)
        gray_area_ok = gray_percentage < 0.75
        
        print(f"🔍 Plant detection - Brightness: {mean_brightness:.3f}, Texture: {std_brightness:.3f}, Green dominant: {green_dominance}")
        print(f"🔍 Color analysis - R: {tf.reduce_mean(red_channel):.1f}, G: {tf.reduce_mean(green_channel):.1f}, B: {tf.reduce_mean(blue_channel):.1f}")
        print(f"🔍 Green percentage: {green_percentage:.3f} ({green_percentage*100:.1f}%), OK: {green_percentage_ok}")
        print(f"🔍 White areas: {white_percentage:.3f} ({white_percentage*100:.1f}%), OK: {white_area_ok}")
        print(f"🔍 Blue areas: {blue_percentage:.3f} ({blue_percentage*100:.1f}%), OK: {blue_area_ok}")
        print(f"🔍 Red areas: {red_percentage:.3f} ({red_percentage*100:.1f}%), OK: {red_area_ok}")
        print(f"🔍 Edge density: {edge_density:.3f}, Edge OK: {edge_ok}")
        print(f"🔍 Uniform areas: {low_variance_patches}/{len(local_variance)} low variance patches, OK: {uniform_area_ok}")
        print(f"🔍 Geometric lines - H: {strong_horizontal}, V: {strong_vertical}, OK: {geometric_lines_ok}")
        print(f"🔍 Gray areas: {gray_percentage:.3f} ({gray_percentage*100:.1f}%), OK: {gray_area_ok}")
        
        # Check for brown/orange tones (animal fur detection) - add to strict check
        brown_pixels_strict = tf.reduce_sum(tf.cast(
            (red_channel > 100) & (red_channel < 200) &
            (green_channel > 60) & (green_channel < 150) &
            (blue_channel > 20) & (blue_channel < 100) &
            (red_channel > green_channel + 10) & (green_channel > blue_channel + 10), tf.float32))
        brown_percentage_strict = brown_pixels_strict / total_pixels
        not_animal_like_strict = brown_percentage_strict < 0.15  # Less than 15% brown/orange
        print(f"🔍 Brown/orange (strict): {brown_percentage_strict:.3f} ({brown_percentage_strict*100:.1f}%), OK: {not_animal_like_strict}")
        
        # Return True if image passes ALL plant checks (including animal detection)
        strict_check = bool(green_dominance and brightness_ok and texture_ok and edge_ok and 
                           uniform_area_ok and geometric_lines_ok and green_percentage_ok and 
                           white_area_ok and blue_area_ok and red_area_ok and gray_area_ok and
                           not_animal_like_strict)
        
        # Debug output for strict check
        print(f"🔍 Strict check breakdown:")
        print(f"   Green dominance: {green_dominance}")
        print(f"   Brightness OK: {brightness_ok}")
        print(f"   Texture OK: {texture_ok}")
        print(f"   Edge OK: {edge_ok}")
        print(f"   Uniform area OK: {uniform_area_ok}")
        print(f"   Geometric lines OK: {geometric_lines_ok}")
        print(f"   Green percentage OK: {green_percentage_ok}")
        print(f"   White area OK: {white_area_ok}")
        print(f"   Blue area OK: {blue_area_ok}")
        print(f"   Red area OK: {red_area_ok}")
        print(f"   Gray area OK: {gray_area_ok}")
        print(f"   Not animal-like OK: {not_animal_like_strict}")
        print(f"   STRICT CHECK RESULT: {strict_check}")
        
        # If strict check fails, do a more lenient check for plant images
        if not strict_check:
            # Lenient check: if it has significant green and reasonable texture, it might be a plant
            # Made more permissive so genuine plant leaves (like PlantVillage images)
            # are very unlikely to be rejected.
            # MUCH STRICTER lenient check - require higher green percentage
            lenient_green = green_percentage > 0.25   # Increased from 15% to 25% - STRICTER
            lenient_texture = std_brightness > 10     # Increased from 8 to 10 - STRICTER
            lenient_brightness = 15 < mean_brightness < 230  # Narrower range - STRICTER
            
            # Check if it's NOT *obviously* a non-plant (cars, people, animals, etc.)
            # MUCH STRICTER thresholds to reject non-plant images
            not_car_like = (
                white_percentage < 0.40 and      # Reduced from 50% to 40% - STRICTER
                blue_percentage < 0.40 and        # Reduced from 50% to 40% - STRICTER
                red_percentage < 0.35 and         # Reduced from 45% to 35% - STRICTER
                gray_percentage < 0.70 and       # Reduced from 80% to 70% - STRICTER
                low_variance_patches < len(local_variance) * 0.85  # Reduced from 90% to 85% - STRICTER
            )
            
            # Additional check: Detect human skin tones (typical RGB ranges for skin)
            # Skin tones typically have: R > G > B, with R between 95-180, G between 40-135, B between 20-105
            skin_pixels = tf.reduce_sum(tf.cast(
                (red_channel > 95) & (red_channel < 180) &
                (green_channel > 40) & (green_channel < 135) &
                (blue_channel > 20) & (blue_channel < 105) &
                (red_channel > green_channel) & (green_channel > blue_channel) &
                (red_channel - green_channel < 50), tf.float32))
            skin_percentage = skin_pixels / total_pixels
            
            # If more than 15% of pixels match skin tone, it's likely a person/animal - STRICTER
            not_person_like = skin_percentage < 0.15  # Reduced from 20%
            print(f"🔍 Skin tone detection: {skin_percentage:.3f} ({skin_percentage*100:.1f}%), OK: {not_person_like}")
            
            # Check for brown/orange tones (typical of animal fur, especially monkeys)
            # Brown/orange: R > G > B, with R between 100-200, G between 60-150, B between 20-100
            brown_pixels = tf.reduce_sum(tf.cast(
                (red_channel > 100) & (red_channel < 200) &
                (green_channel > 60) & (green_channel < 150) &
                (blue_channel > 20) & (blue_channel < 100) &
                (red_channel > green_channel + 10) & (green_channel > blue_channel + 10), tf.float32))
            brown_percentage = brown_pixels / total_pixels
            
            # If more than 20% brown/orange, likely an animal (monkey, dog, etc.)
            not_animal_like = brown_percentage < 0.20
            print(f"🔍 Brown/orange tone detection: {brown_percentage:.3f} ({brown_percentage*100:.1f}%), OK: {not_animal_like}")
            
            # Check for very uniform colors (typical of solid objects like cars)
            color_uniformity = tf.math.reduce_std(img_array)
            uniform_color_ok = color_uniformity > 20  # Plants have color variation - increased threshold
            
            # MUCH STRICTER: Require at least 25% green pixels for lenient check
            lenient_green_strict = green_percentage > 0.25  # Increased from 15% to 25%
            
            lenient_check = (lenient_green_strict and lenient_texture and lenient_brightness and 
                           not_car_like and not_person_like and not_animal_like and uniform_color_ok)
            
            if lenient_check:
                print(f"🔍 Strict check failed, but lenient check passed - likely a plant image")
                return True
            else:
                # Reject the image - it doesn't meet plant criteria
                print(f"❌ Image rejected - Both strict and lenient checks failed")
                print(f"   Green: {green_percentage:.1%} (need >15%), Texture: {std_brightness:.1f} (need >8)")
                print(f"   White: {white_percentage:.1%}, Blue: {blue_percentage:.1%}, Red: {red_percentage:.1%}")
                print(f"   Skin: {skin_percentage:.1%}, Uniformity: {color_uniformity:.1f}")
                return False
        
        return strict_check
        
    except Exception as e:
        print(f"❌ Error in plant detection: {e}")
        return False  # If detection fails, reject the image (fail-safe)

@app.route('/')
def home():
    user = None
    if 'user_id' in session:
        user = {
            'id': session['user_id'],
            'username': session['username'],
            'name': session['name'],
            'email': session['email']
        }
    return render_template('home.html', user=user)

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out successfully.', 'success')
    return redirect(url_for('home'))

@app.route('/uploadimages/<filename>')
def uploaded_file(filename):
    """Serve uploaded images"""
    from flask import send_from_directory
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email_or_username = request.form.get('emailOrUsername', '').strip()
        password = request.form.get('password', '').strip()
        
        print(f"🔍 Login attempt for: {email_or_username}")
        
        if not email_or_username or not password:
            flash('Please fill in all fields', 'error')
            return render_template('login.html')
        
        success, result = authenticate_user(email_or_username, password)
        if success:
            # Store user info in session
            session['user_id'] = result['id']
            session['username'] = result['username']
            session['name'] = result['name']
            session['email'] = result['email']
            print(f"✅ Login successful for user: {result['username']} (ID: {result['id']})")
            flash(f'Welcome back, {result["name"]}!', 'success')
            return redirect(url_for('home'))
        else:
            print(f"❌ Login failed for: {email_or_username}, Error: {result}")
            flash(result, 'error')
            return render_template('login.html')
    
    return render_template('login.html')

@app.route('/history')
def history():
    if 'user_id' not in session:
        flash('Please login to view your prediction history.', 'error')
        return redirect(url_for('login'))
    
    user_id = session['user_id']
    predictions = get_user_predictions(user_id)
    return render_template('history.html', predictions=predictions, user=session)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        data = {
            'name': request.form.get('name', '').strip(),
            'username': request.form.get('username', '').strip(),
            'email': request.form.get('email', '').strip(),
            'password': request.form.get('password', '').strip(),
            'confirmPassword': request.form.get('confirmPassword', '').strip()
        }
        
        # Validate all fields
        is_valid, errors = validate_registration_data(data)
        
        if not is_valid:
            for error in errors:
                flash(error, 'error')
            return render_template('register.html', form_data=data)
        
        # Register user
        success, message = register_user(data['name'], data['username'], data['email'], data['password'])
        
        if success:
            flash(message, 'success')
            return redirect(url_for('login'))
        else:
            flash(message, 'error')
            return render_template('register.html', form_data=data)
    
    return render_template('register.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    if file and allowed_file(file.filename):
        try:
            # Save uploaded file
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Check if image is likely a plant leaf
            is_plant = is_plant_image(filepath)
            if not is_plant:
                return jsonify({
                    'error': '❌ Invalid Image Type\n\nThe uploaded image does not appear to be a plant leaf. This system is designed to detect diseases in plant leaves only.\n\nPlease upload an image of:\n• Tomato leaves\n• Potato leaves\n• Pepper/Bell pepper leaves\n\nMake sure the image shows a clear view of the leaf against a plain background.'
                })
            
            # Extract features using CNN for ensemble models
            features = extract_features(filepath)
            if features is None:
                return jsonify({'error': 'Failed to extract features from image'})
            
            # Get fresh CNN prediction
            cnn_prediction = get_cnn_prediction(filepath)
            if cnn_prediction is None:
                return jsonify({'error': 'Failed to get CNN prediction'})
            cnn_class_index = cnn_prediction.argmax()
            cnn_confidence = cnn_prediction.max()
            
            # Get ensemble predictions
            ensemble_predictions = ensemble_predict(features)
            
            # Prepare base results structure
            result = {
                'filename': filename,
                'cnn_prediction': {
                    'class': class_names[cnn_class_index],
                    'confidence': float(cnn_confidence),
                    'class_index': int(cnn_class_index)
                },
                'ensemble_predictions': {},
                'all_predictions': []
            }
            
            # Collect all model predictions for consensus
            # Start with CNN
            all_model_votes = [{
                'model': 'CNN',
                'class_index': int(cnn_class_index),
                'confidence': float(cnn_confidence),
                'class': class_names[cnn_class_index]
            }]
            
            # Add ensemble predictions (if available)
            if ensemble_predictions:
                for model_name, pred_info in ensemble_predictions.items():
                    class_idx = int(pred_info['prediction'])
                    confidence = float(pred_info['confidence'])
                    class_name = class_names[class_idx]
                    
                    # Store per-model prediction
                    result['ensemble_predictions'][model_name] = {
                        'class': class_name,
                        'confidence': confidence,
                        'class_index': class_idx
                    }
                    
                    all_model_votes.append({
                        'model': model_name.title(),
                        'class_index': class_idx,
                        'confidence': confidence,
                        'class': class_name
                    })
            
            # Build all_predictions list for UI
            result['all_predictions'] = [
                {
                    'model': vote['model'],
                    'class': vote['class'],
                    'confidence': vote['confidence']
                }
                for vote in all_model_votes
            ]
            
            # Consensus: majority vote on class_index, break ties by highest confidence
            vote_counts = {}
            best_conf_per_class = {}
            for vote in all_model_votes:
                idx = vote['class_index']
                vote_counts[idx] = vote_counts.get(idx, 0) + 1
                best_conf_per_class[idx] = max(best_conf_per_class.get(idx, 0.0), vote['confidence'])
            
            # Choose class with most votes; on tie, higher confidence wins
            consensus_class_index = max(
                vote_counts.keys(),
                key=lambda k: (vote_counts[k], best_conf_per_class[k])
            )
            consensus_class_name = class_names[consensus_class_index]
            consensus_confidence = best_conf_per_class[consensus_class_index]
            
            # Sort all_predictions for display by confidence
            result['all_predictions'].sort(key=lambda x: x['confidence'], reverse=True)
            
            # Get disease information based on consensus TOP class
            top_class_name = consensus_class_name
            top_confidence = float(consensus_confidence)
            
            # Find the disease info for the top prediction
            disease_found = False
            disease_info = None
            print(f"🔍 Looking for disease info for: {top_class_name}")
            
            # Normalize names for comparison (remove extra underscores, spaces, etc.)
            def normalize_name(name):
                return name.lower().replace('_', '').replace(' ', '').replace('-', '')
            
            normalized_class_name = normalize_name(top_class_name)
            
            # Helper function to get Nepali name from English name
            def get_nepali_name_from_english(english_name):
                """Convert English disease name to Nepali"""
                name_lower = english_name.lower()
                if 'tomato' in name_lower:
                    if 'early_blight' in name_lower:
                        return 'टमाटर प्रारम्भिक ब्लाइट'
                    elif 'late_blight' in name_lower:
                        return 'टमाटर ढिलो ब्लाइट'
                    elif 'bacterial_spot' in name_lower:
                        return 'टमाटर जीवाणु ठाउँ'
                    elif 'leaf_mold' in name_lower or 'leafmold' in name_lower:
                        return 'टमाटर पात फाइलजस'
                    elif 'septoria' in name_lower:
                        return 'टमाटर सेप्टोरिया पात ठाउँ'
                    elif 'spider_mites' in name_lower or 'spidermites' in name_lower:
                        return 'टमाटर माकुरा कीट'
                    elif 'target_spot' in name_lower or 'targetspot' in name_lower:
                        return 'टमाटर लक्ष्य ठाउँ'
                    elif 'yellowleaf' in name_lower or 'curl_virus' in name_lower or 'curlvirus' in name_lower:
                        return 'टमाटर पहेँलो पात कर्ल भाइरस'
                    elif 'mosaic_virus' in name_lower or 'mosaicvirus' in name_lower:
                        return 'टमाटर मोजेक भाइरस'
                    elif 'healthy' in name_lower:
                        return 'टमाटर स्वस्थ'
                elif 'potato' in name_lower:
                    if 'early_blight' in name_lower:
                        return 'आलु प्रारम्भिक ब्लाइट'
                    elif 'late_blight' in name_lower:
                        return 'आलु ढिलो ब्लाइट'
                    elif 'healthy' in name_lower:
                        return 'आलु स्वस्थ'
                elif 'pepper' in name_lower:
                    if 'bacterial_spot' in name_lower or 'bacterialspot' in name_lower:
                        return 'खुर्सानी जीवाणु ठाउँ'
                    elif 'healthy' in name_lower:
                        return 'खुर्सानी स्वस्थ'
                return None
            
            # Helper function to check if text contains Nepali/Devanagari characters
            def has_nepali_text(text):
                """Check if text contains Nepali/Devanagari characters"""
                if not text:
                    return False
                return any('\u0900' <= char <= '\u097F' for char in str(text))
            
            # First try exact match
            for disease in plant_disease:
                if disease['name'] == top_class_name:
                    # Get Nepali name, prefer from JSON, fallback to translation function
                    name_np = disease.get('name_np')
                    if not name_np or name_np == disease['name'] or not any('\u0900' <= char <= '\u097F' for char in str(name_np)):
                        # If name_np is missing, equals English name, or doesn't contain Devanagari characters, translate it
                        name_np = get_nepali_name_from_english(disease['name'])
                        if not name_np:
                            # Create generic Nepali name as last resort
                            plant_type_np = "बिरुवा"
                            if "tomato" in disease['name'].lower():
                                plant_type_np = "टमाटर"
                            elif "potato" in disease['name'].lower():
                                plant_type_np = "आलु"
                            elif "pepper" in disease['name'].lower():
                                plant_type_np = "खुर्सानी"
                            name_np = f'{plant_type_np} रोग'
                    
                    # Ensure Nepali cause and cure exist, don't fallback to English
                    cause_np = disease.get('cause_np', '')
                    cure_np = disease.get('cure_np', '')
                    
                    # If Nepali translations are missing, empty, or don't contain Nepali characters, create them
                    if not cause_np or not has_nepali_text(cause_np):
                        plant_type_np = "बिरुवा"
                        if "tomato" in top_class_name.lower():
                            plant_type_np = "टमाटर"
                        elif "potato" in top_class_name.lower():
                            plant_type_np = "आलु"
                        elif "pepper" in top_class_name.lower():
                            plant_type_np = "खुर्सानी"
                        cause_np = f'{name_np} को लागि रोग जानकारी अपडेट गरिँदै छ। यो {plant_type_np} को रोग जस्तो देखिन्छ। सामान्य कारणहरूमा फाइलजस रोगजनक, जीवाणु संक्रमण, भाइरल रोग, वा कीटको आक्रमण समावेश छ। उच्च नमी, तापक्रम चरम, खराब हावा प्रवाह, वा प्रदूषित माटो जस्ता वातावरणीय कारकहरूले रोग विकासमा योगदान पुर्याउन सक्छ। विशिष्ट निदान र उपचार सिफारिसहरूको लागि कृपया स्थानीय कृषि विस्तार सेवाहरू वा बिरुवा रोगविज्ञानीहरूसँग परामर्श गर्नुहोस्।'
                    
                    if not cure_np or not has_nepali_text(cure_np):
                        cure_np = f'{name_np} को लागि उपचार जानकारी अपडेट गरिँदै छ। सामान्य उपचार दृष्टिकोणहरूमा समावेश छ: १) तुरुन्त संक्रमित बिरुवा भागहरू हटाउनुहोस् र नष्ट गर्नुहोस्, २) सिफारिस गरिए अनुसार उपयुक्त फाइलजनाशक, जीवाणुनाशक, वा कीटनाशक लगाउनुहोस्, ३) उचित दूरी, सिंचाई व्यवस्थापन, र फसल रोटेशन सहित सांस्कृतिक अभ्यासहरू सुधार गर्नुहोस्, ४) उपलब्ध भएमा प्रतिरोधी किसिमहरू प्रयोग गर्नुहोस्, ५) औजारहरू सफा गरेर र बिरुवा मलबा हटाएर राम्रो सफाई अभ्यास गर्नुहोस्। विशिष्ट उपचार सिफारिसहरूको लागि कृपया कृषि विशेषज्ञहरू वा तपाईंको स्थानीय विस्तार सेवासँग परामर्श गर्नुहोस्।'
                    
                    disease_info = {
                        'name': disease['name'],
                        'name_np': name_np,
                        'cause': disease['cause'],
                        'cure': disease['cure'],
                        'cause_np': cause_np,
                        'cure_np': cure_np
                    }
                    result['disease_info'] = disease_info
                    disease_found = True
                    print(f"✅ Found exact match: {disease['name']}")
                    break
            
            # If no exact match, try normalized comparison
            if not disease_found:
                print(f"⚠️ No exact match found, trying normalized match...")
                for disease in plant_disease:
                    normalized_disease_name = normalize_name(disease['name'])
                    if normalized_class_name == normalized_disease_name:
                        # Get Nepali name, prefer from JSON, fallback to translation function
                        name_np = disease.get('name_np')
                        if not name_np or name_np == disease['name'] or not has_nepali_text(name_np):
                            # If name_np is missing, equals English name, or doesn't contain Devanagari characters, translate it
                            name_np = get_nepali_name_from_english(disease['name'])
                            if not name_np:
                                # Create generic Nepali name as last resort
                                plant_type_np = "बिरुवा"
                                if "tomato" in disease['name'].lower():
                                    plant_type_np = "टमाटर"
                                elif "potato" in disease['name'].lower():
                                    plant_type_np = "आलु"
                                elif "pepper" in disease['name'].lower():
                                    plant_type_np = "खुर्सानी"
                                name_np = f'{plant_type_np} रोग'
                        
                        # Ensure Nepali cause and cure exist
                        cause_np = disease.get('cause_np', '')
                        cure_np = disease.get('cure_np', '')
                        
                        # If Nepali translations are missing, empty, or don't contain Nepali characters, create them
                        if not cause_np or not has_nepali_text(cause_np):
                            plant_type_np = "बिरुवा"
                            if "tomato" in top_class_name.lower():
                                plant_type_np = "टमाटर"
                            elif "potato" in top_class_name.lower():
                                plant_type_np = "आलु"
                            elif "pepper" in top_class_name.lower():
                                plant_type_np = "खुर्सानी"
                            cause_np = f'{name_np} को लागि रोग जानकारी अपडेट गरिँदै छ। यो {plant_type_np} को रोग जस्तो देखिन्छ। सामान्य कारणहरूमा फाइलजस रोगजनक, जीवाणु संक्रमण, भाइरल रोग, वा कीटको आक्रमण समावेश छ। उच्च नमी, तापक्रम चरम, खराब हावा प्रवाह, वा प्रदूषित माटो जस्ता वातावरणीय कारकहरूले रोग विकासमा योगदान पुर्याउन सक्छ। विशिष्ट निदान र उपचार सिफारिसहरूको लागि कृपया स्थानीय कृषि विस्तार सेवाहरू वा बिरुवा रोगविज्ञानीहरूसँग परामर्श गर्नुहोस्।'
                        
                        if not cure_np or not has_nepali_text(cure_np):
                            cure_np = f'{name_np} को लागि उपचार जानकारी अपडेट गरिँदै छ। सामान्य उपचार दृष्टिकोणहरूमा समावेश छ: १) तुरुन्त संक्रमित बिरुवा भागहरू हटाउनुहोस् र नष्ट गर्नुहोस्, २) सिफारिस गरिए अनुसार उपयुक्त फाइलजनाशक, जीवाणुनाशक, वा कीटनाशक लगाउनुहोस्, ३) उचित दूरी, सिंचाई व्यवस्थापन, र फसल रोटेशन सहित सांस्कृतिक अभ्यासहरू सुधार गर्नुहोस्, ४) उपलब्ध भएमा प्रतिरोधी किसिमहरू प्रयोग गर्नुहोस्, ५) औजारहरू सफा गरेर र बिरुवा मलबा हटाएर राम्रो सफाई अभ्यास गर्नुहोस्। विशिष्ट उपचार सिफारिसहरूको लागि कृपया कृषि विशेषज्ञहरू वा तपाईंको स्थानीय विस्तार सेवासँग परामर्श गर्नुहोस्।'
                        
                        disease_info = {
                            'name': disease['name'],
                            'name_np': name_np,
                            'cause': disease['cause'],
                            'cure': disease['cure'],
                            'cause_np': cause_np,
                            'cure_np': cure_np
                        }
                        result['disease_info'] = disease_info
                        disease_found = True
                        print(f"✅ Found normalized match: {disease['name']}")
                        break
            
            # If still not found, try partial match
            if not disease_found:
                print(f"⚠️ No normalized match found, trying partial match...")
                for disease in plant_disease:
                    normalized_disease_name = normalize_name(disease['name'])
                    # Check if class name contains disease name or vice versa
                    if (normalized_class_name in normalized_disease_name or 
                        normalized_disease_name in normalized_class_name):
                        # Get Nepali name, prefer from JSON, fallback to translation function
                        name_np = disease.get('name_np')
                        if not name_np or name_np == disease['name'] or not has_nepali_text(name_np):
                            # If name_np is missing, equals English name, or doesn't contain Devanagari characters, translate it
                            name_np = get_nepali_name_from_english(disease['name'])
                            if not name_np:
                                # Create generic Nepali name as last resort
                                plant_type_np = "बिरुवा"
                                if "tomato" in disease['name'].lower():
                                    plant_type_np = "टमाटर"
                                elif "potato" in disease['name'].lower():
                                    plant_type_np = "आलु"
                                elif "pepper" in disease['name'].lower():
                                    plant_type_np = "खुर्सानी"
                                name_np = f'{plant_type_np} रोग'
                        
                        # Ensure Nepali cause and cure exist
                        cause_np = disease.get('cause_np', '')
                        cure_np = disease.get('cure_np', '')
                        
                        # If Nepali translations are missing, empty, or don't contain Nepali characters, create them
                        if not cause_np or not has_nepali_text(cause_np):
                            plant_type_np = "बिरुवा"
                            if "tomato" in top_class_name.lower():
                                plant_type_np = "टमाटर"
                            elif "potato" in top_class_name.lower():
                                plant_type_np = "आलु"
                            elif "pepper" in top_class_name.lower():
                                plant_type_np = "खुर्सानी"
                            cause_np = f'{name_np} को लागि रोग जानकारी अपडेट गरिँदै छ। यो {plant_type_np} को रोग जस्तो देखिन्छ। सामान्य कारणहरूमा फाइलजस रोगजनक, जीवाणु संक्रमण, भाइरल रोग, वा कीटको आक्रमण समावेश छ। उच्च नमी, तापक्रम चरम, खराब हावा प्रवाह, वा प्रदूषित माटो जस्ता वातावरणीय कारकहरूले रोग विकासमा योगदान पुर्याउन सक्छ। विशिष्ट निदान र उपचार सिफारिसहरूको लागि कृपया स्थानीय कृषि विस्तार सेवाहरू वा बिरुवा रोगविज्ञानीहरूसँग परामर्श गर्नुहोस्।'
                        
                        if not cure_np or not has_nepali_text(cure_np):
                            cure_np = f'{name_np} को लागि उपचार जानकारी अपडेट गरिँदै छ। सामान्य उपचार दृष्टिकोणहरूमा समावेश छ: १) तुरुन्त संक्रमित बिरुवा भागहरू हटाउनुहोस् र नष्ट गर्नुहोस्, २) सिफारिस गरिए अनुसार उपयुक्त फाइलजनाशक, जीवाणुनाशक, वा कीटनाशक लगाउनुहोस्, ३) उचित दूरी, सिंचाई व्यवस्थापन, र फसल रोटेशन सहित सांस्कृतिक अभ्यासहरू सुधार गर्नुहोस्, ४) उपलब्ध भएमा प्रतिरोधी किसिमहरू प्रयोग गर्नुहोस्, ५) औजारहरू सफा गरेर र बिरुवा मलबा हटाएर राम्रो सफाई अभ्यास गर्नुहोस्। विशिष्ट उपचार सिफारिसहरूको लागि कृपया कृषि विशेषज्ञहरू वा तपाईंको स्थानीय विस्तार सेवासँग परामर्श गर्नुहोस्।'
                        
                        disease_info = {
                            'name': disease['name'],
                            'name_np': name_np,
                            'cause': disease['cause'],
                            'cure': disease['cure'],
                            'cause_np': cause_np,
                            'cure_np': cure_np
                        }
                        result['disease_info'] = disease_info
                        disease_found = True
                        print(f"✅ Found partial match: {disease['name']}")
                        break
            
            # If still not found, create a default entry with more helpful message
            if not disease_info:
                print(f"⚠️ No disease info found for {top_class_name}")
                # Try to extract plant type and disease type from class name
                plant_type_np = "बिरुवा"
                plant_type_en = "plant"
                if "tomato" in top_class_name.lower():
                    plant_type_np = "टमाटर"
                    plant_type_en = "tomato"
                elif "potato" in top_class_name.lower():
                    plant_type_np = "आलु"
                    plant_type_en = "potato"
                elif "pepper" in top_class_name.lower():
                    plant_type_np = "खुर्सानी"
                    plant_type_en = "pepper"
                
                # Get Nepali name using helper function
                nepali_name = get_nepali_name_from_english(top_class_name)
                if not nepali_name:
                    # Fallback: create a generic Nepali name
                    nepali_name = f'{plant_type_np} रोग'
                
                result['disease_info'] = {
                    'name': top_class_name,
                    'name_np': nepali_name,
                    'cause': f'Disease information for {top_class_name} is being updated. This appears to be a {plant_type_en} disease. Common causes include fungal pathogens, bacterial infections, viral diseases, or pest infestations. Environmental factors such as high humidity, temperature extremes, poor air circulation, or contaminated soil can contribute to disease development. Please consult with local agricultural extension services or plant pathologists for specific diagnosis and treatment recommendations.',
                    'cure': f'Treatment information for {top_class_name} is being updated. General treatment approaches include: 1) Remove and destroy infected plant parts immediately, 2) Apply appropriate fungicides, bactericides, or pesticides as recommended, 3) Improve cultural practices including proper spacing, irrigation management, and crop rotation, 4) Use resistant varieties when available, 5) Practice good sanitation by cleaning tools and removing plant debris. For specific treatment recommendations, please consult with agricultural experts or your local extension service.',
                    'cause_np': f'{nepali_name} को लागि रोग जानकारी अपडेट गरिँदै छ। यो {plant_type_np} को रोग जस्तो देखिन्छ। सामान्य कारणहरूमा फाइलजस रोगजनक, जीवाणु संक्रमण, भाइरल रोग, वा कीटको आक्रमण समावेश छ। उच्च नमी, तापक्रम चरम, खराब हावा प्रवाह, वा प्रदूषित माटो जस्ता वातावरणीय कारकहरूले रोग विकासमा योगदान पुर्याउन सक्छ। विशिष्ट निदान र उपचार सिफारिसहरूको लागि कृपया स्थानीय कृषि विस्तार सेवाहरू वा बिरुवा रोगविज्ञानीहरूसँग परामर्श गर्नुहोस्।',
                    'cure_np': f'{nepali_name} को लागि उपचार जानकारी अपडेट गरिँदै छ। सामान्य उपचार दृष्टिकोणहरूमा समावेश छ: १) तुरुन्त संक्रमित बिरुवा भागहरू हटाउनुहोस् र नष्ट गर्नुहोस्, २) सिफारिस गरिए अनुसार उपयुक्त फाइलजनाशक, जीवाणुनाशक, वा कीटनाशक लगाउनुहोस्, ३) उचित दूरी, सिंचाई व्यवस्थापन, र फसल रोटेशन सहित सांस्कृतिक अभ्यासहरू सुधार गर्नुहोस्, ४) उपलब्ध भएमा प्रतिरोधी किसिमहरू प्रयोग गर्नुहोस्, ५) औजारहरू सफा गरेर र बिरुवा मलबा हटाएर राम्रो सफाई अभ्यास गर्नुहोस्। विशिष्ट उपचार सिफारिसहरूको लागि कृपया कृषि विशेषज्ञहरू वा तपाईंको स्थानीय विस्तार सेवासँग परामर्श गर्नुहोस्।'
                }
            
            # Save prediction to database if user is logged in
            if 'user_id' in session:
                user_id = session['user_id']
                disease_name = disease_info['name'] if disease_info else None
                disease_cause = disease_info['cause'] if disease_info else None
                disease_cure = disease_info['cure'] if disease_info else None
                image_path = f"uploadimages/{filename}"
                
                save_prediction(
                    user_id=user_id,
                    filename=filename,
                    predicted_class=top_class_name,
                    confidence=float(top_confidence),
                    disease_name=disease_name,
                    disease_cause=disease_cause,
                    disease_cure=disease_cure,
                    image_path=image_path
                )
                print(f"💾 Prediction saved to database for user {user_id}")
            
            print(f"🎯 Prediction completed for {filename}")
            print(f"   CNN: {class_names[cnn_class_index]} ({cnn_confidence:.3f})")
            if ensemble_predictions:
                for name, pred in ensemble_predictions.items():
                    print(f"   {name.upper()}: {class_names[pred['prediction']]} ({pred['confidence']:.3f})")
            
            return jsonify(result)
            
        except Exception as e:
            print(f"❌ Error during prediction: {e}")
            return jsonify({'error': f'Prediction failed: {str(e)}'})
    
    return jsonify({'error': 'Invalid file type'})

if __name__ == '__main__':
    print("🚀 Starting Plant Disease Recognition App...")
    
    # Initialize database
    print("📊 Initializing database...")
    if not init_database():
        print("⚠️ Warning: Database initialization failed. Some features may not work.")
    else:
        print("✅ Database initialized successfully!")
    
    # Load plant disease data
    try:
        with open("plant_disease_new.json", 'r') as file:
            plant_disease = json.load(file)
        print(f"✅ Plant disease data loaded! Total diseases: {len(plant_disease)}")
        print(f"📋 First few diseases: {[d['name'] for d in plant_disease[:3]]}")
    except Exception as e:
        print(f"❌ Error loading plant disease data: {e}")
        plant_disease = []
    
    # Load class names
    try:
        with open("models/class_info.json", 'r') as file:
            class_info = json.load(file)
            class_names = class_info['classes']
        print(f"✅ Class names loaded! Total classes: {len(class_names)}")
        print(f"📋 Class names: {class_names}")
    except Exception as e:
        print(f"❌ Error loading class info: {e}")
        class_names = []
    
    # Load CNN model
    if not load_model_with_fix():
        print("❌ Failed to load CNN model. Exiting.")
        exit(1)
    
    # Load ensemble models
    if not load_ensemble_models():
        print("❌ Failed to load ensemble models. Exiting.")
        exit(1)
    
    print("🎉 All models loaded successfully!")
    print("🌐 Starting Flask server...")
    
    app.run(debug=True, host='0.0.0.0', port=5000)