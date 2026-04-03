"""
Flask Web Application for Deepfake Detection
Features:
- User authentication (login/signup)
- Image upload
- Real-time prediction
- Prediction history
"""

from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import os
import cv2
import numpy as np
from skimage.feature import hog
import joblib
from datetime import datetime
from functools import wraps
from config import get_config

# Initialize Flask app
app = Flask(__name__)
app.config.from_object(get_config())

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# Initialize database
db = SQLAlchemy(app)

# Load the trained model
try:
    MODEL = joblib.load('deepfake_model_optimized.pkl')
    print("✓ Model loaded successfully!")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    MODEL = None


# ============ DATABASE MODELS ============

class User(db.Model):
    """User model for authentication"""
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    predictions = db.relationship('Prediction', backref='user', lazy=True, cascade='all, delete-orphan')
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class Prediction(db.Model):
    """Store prediction history"""
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    filename = db.Column(db.String(200), nullable=False)
    prediction = db.Column(db.String(10), nullable=False)  # 'Real' or 'Fake'
    confidence = db.Column(db.Float, nullable=False)
    real_prob = db.Column(db.Float, nullable=False)
    fake_prob = db.Column(db.Float, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


# ============ HELPER FUNCTIONS ============

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def login_required(f):
    """Decorator to require login"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function


def extract_hog_features(image_path, image_size=(128, 128)):
    """Extract HOG features from image"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_resized = cv2.resize(img_gray, image_size)
        
        features = hog(
            img_resized,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm='L2-Hys',
            channel_axis=None
        )
        
        return features
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None


def predict_image(image_path):
    """Make prediction on image"""
    try:
        if MODEL is None:
            return None, None, None
        
        features = extract_hog_features(image_path)
        if features is None:
            return None, None, None
        
        features = features.reshape(1, -1)
        
        pred_class = MODEL.predict(features)[0]
        pred_proba = MODEL.predict_proba(features)[0]
        
        label = 'Real' if pred_class == 0 else 'Fake'
        confidence = max(pred_proba) * 100
        real_prob = pred_proba[0] * 100
        fake_prob = pred_proba[1] * 100
        
        return label, confidence, {'real_prob': real_prob, 'fake_prob': fake_prob}
    except Exception as e:
        print(f"Prediction error: {e}")
        return None, None, None


# ============ ROUTES ============

@app.route('/')
def home():
    """Home page - redirect to dashboard if logged in"""
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """User signup"""
    if request.method == 'POST':
        data = request.get_json()
        username = data.get('username')
        email = data.get('email')
        password = data.get('password')
        
        # Validation
        if not username or not email or not password:
            return jsonify({'error': 'All fields required'}), 400
        
        if len(password) < 6:
            return jsonify({'error': 'Password must be at least 6 characters'}), 400
        
        # Check if user exists
        if User.query.filter_by(username=username).first():
            return jsonify({'error': 'Username already exists'}), 400
        
        if User.query.filter_by(email=email).first():
            return jsonify({'error': 'Email already exists'}), 400
        
        # Create new user
        user = User(username=username, email=email)
        user.set_password(password)
        
        try:
            db.session.add(user)
            db.session.commit()
            return jsonify({'message': 'Account created successfully! Please login.'}), 201
        except Exception as e:
            db.session.rollback()
            return jsonify({'error': 'Registration failed'}), 500
    
    return render_template('signup.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login"""
    if request.method == 'POST':
        data = request.get_json()
        username = data.get('username')
        password = data.get('password')
        
        if not username or not password:
            return jsonify({'error': 'Username and password required'}), 400
        
        user = User.query.filter_by(username=username).first()
        
        if not user or not user.check_password(password):
            return jsonify({'error': 'Invalid username or password'}), 401
        
        session['user_id'] = user.id
        session['username'] = user.username
        return jsonify({'message': 'Login successful'}), 200
    
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    
    return render_template('login.html')


@app.route('/dashboard')
@login_required
def dashboard():
    """User dashboard"""
    user = User.query.get(session['user_id'])
    predictions = Prediction.query.filter_by(user_id=session['user_id']).order_by(Prediction.created_at.desc()).all()
    
    return render_template('dashboard.html', username=session['username'], predictions=predictions)


@app.route('/api/upload', methods=['POST'])
@login_required
def upload_image():
    """Handle image upload and prediction"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed: png, jpg, jpeg, gif, bmp'}), 400
        
        # Save file
        filename = secure_filename(f"{session['user_id']}_{datetime.utcnow().timestamp()}_{file.filename}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Make prediction
        label, confidence, probs = predict_image(filepath)
        
        if label is None:
            return jsonify({'error': 'Failed to process image'}), 500
        
        # Save to database
        prediction = Prediction(
            user_id=session['user_id'],
            filename=file.filename,
            prediction=label,
            confidence=confidence,
            real_prob=probs['real_prob'],
            fake_prob=probs['fake_prob']
        )
        
        db.session.add(prediction)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'prediction': label,
            'confidence': round(confidence, 2),
            'real_prob': round(probs['real_prob'], 2),
            'fake_prob': round(probs['fake_prob'], 2),
            'filename': file.filename
        }), 200
        
    except Exception as e:
        print(f"Upload error: {e}")
        return jsonify({'error': 'Upload failed'}), 500


@app.route('/logout')
def logout():
    """Log out user"""
    session.clear()
    return redirect(url_for('login'))


# ============ ERROR HANDLERS ============

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Page not found'}), 404


@app.errorhandler(500)
def server_error(error):
    return jsonify({'error': 'Server error'}), 500


if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    
    print("🚀 Starting Deepfake Detection Web App...")
    print("📍 Visit: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
