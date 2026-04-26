from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import os
import json
import base64
import cv2
import numpy as np

from database import init_database, create_user, get_user_by_email, get_user_by_username, save_prediction, get_user_predictions, delete_prediction
from preprocessing import preprocess_image, postprocess_prediction, calculate_area_statistics, create_colored_mask, create_overlay
from model_loader import model_loader

app = Flask(__name__)
app.secret_key = os.urandom(24)

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

init_database()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page', 'error')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        
        if not username or not email or not password:
            flash('All fields are required', 'error')
            return redirect(url_for('signup'))
        
        if get_user_by_email(email):
            flash('Email already registered', 'error')
            return redirect(url_for('signup'))
        
        if get_user_by_username(username):
            flash('Username already taken', 'error')
            return redirect(url_for('signup'))
        
        password_hash = generate_password_hash(password)
        user_id = create_user(username, email, password_hash)
        
        if user_id:
            flash('Account created successfully! Please login', 'success')
            return redirect(url_for('login'))
        else:
            flash('Registration failed. Please try again', 'error')
            return redirect(url_for('signup'))
    
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        if not email or not password:
            flash('All fields are required', 'error')
            return redirect(url_for('login'))
        
        user = get_user_by_email(email)
        
        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            flash('Login successful!', 'success')
            return redirect(url_for('upload'))
        else:
            flash('Invalid email or password', 'error')
            return redirect(url_for('login'))
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully', 'success')
    return redirect(url_for('index'))

@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file uploaded', 'error')
            return redirect(url_for('upload'))
        
        file = request.files['file']
        
        if file.filename == '':
            flash('No file selected', 'error')
            return redirect(url_for('upload'))
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            
            image_bytes = file.read()
            
            try:
                preprocessed_image, image_resized, original_size = preprocess_image(image_bytes)
                
                prediction = model_loader.predict(preprocessed_image)
                
                pred_class_mask = postprocess_prediction(prediction)
                
                area_statistics = calculate_area_statistics(pred_class_mask)
                
                colored_mask = create_colored_mask(pred_class_mask)
                overlay = create_overlay(image_resized, colored_mask)
                
                _, img_original_encoded = cv2.imencode('.png', cv2.cvtColor(image_resized, cv2.COLOR_RGB2BGR))
                img_original_base64 = base64.b64encode(img_original_encoded).decode('utf-8')
                
                _, img_mask_encoded = cv2.imencode('.png', cv2.cvtColor(colored_mask, cv2.COLOR_RGB2BGR))
                img_mask_base64 = base64.b64encode(img_mask_encoded).decode('utf-8')
                
                _, img_overlay_encoded = cv2.imencode('.png', cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                img_overlay_base64 = base64.b64encode(img_overlay_encoded).decode('utf-8')
                
                prediction_data = {
                    'original_image': img_original_base64,
                    'mask_image': img_mask_base64,
                    'overlay_image': img_overlay_base64
                }
                
                prediction_id = save_prediction(
                    session['user_id'],
                    filename,
                    json.dumps(prediction_data),
                    json.dumps(area_statistics)
                )
                
                session['prediction_id'] = prediction_id
                session['filename'] = filename
                
                return redirect(url_for('results'))
                
            except Exception as e:
                flash(f'Prediction failed: {str(e)}', 'error')
                return redirect(url_for('upload'))
        else:
            flash('Invalid file type. Please upload PNG, JPG, or JPEG', 'error')
            return redirect(url_for('upload'))
    
    return render_template('upload.html', username=session.get('username'))

@app.route('/results')
@app.route('/results/<int:prediction_id>')
@login_required
def results(prediction_id=None):
    if not prediction_id:
        prediction_id = session.get('prediction_id')
    
    if not prediction_id:
        flash('No prediction data found', 'error')
        return redirect(url_for('upload'))
    
    from database import get_db_connection
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM predictions WHERE id = ? AND user_id = ?', (prediction_id, session['user_id']))
    prediction = cursor.fetchone()
    conn.close()
    
    if not prediction:
        flash('Prediction not found', 'error')
        return redirect(url_for('upload'))
    
    prediction_data = json.loads(prediction['prediction_data'])
    area_statistics = json.loads(prediction['area_statistics'])
    filename = prediction['image_name']
    
    return render_template('results.html', 
                         prediction_data=prediction_data,
                         area_statistics=area_statistics,
                         filename=filename,
                         username=session.get('username'))

@app.route('/history')
@login_required
def history():
    from database import get_user_predictions
    raw_predictions = get_user_predictions(session['user_id'], limit=50)
    
    predictions = []
    for p in raw_predictions:
        p_dict = dict(p)
        try:
            p_dict['prediction_data'] = json.loads(p['prediction_data'])
            p_dict['area_statistics'] = json.loads(p['area_statistics'])
        except Exception:
            p_dict['prediction_data'] = {}
            p_dict['area_statistics'] = {}
        predictions.append(p_dict)
        
    return render_template('history.html', 
                         predictions=predictions, 
                         username=session.get('username'))

@app.route('/delete_history/<int:prediction_id>', methods=['POST'])
@login_required
def delete_history(prediction_id):
    if delete_prediction(prediction_id, session['user_id']):
        flash('Analysis deleted successfully', 'success')
    else:
        flash('Failed to delete analysis', 'error')
    return redirect(url_for('history'))

@app.route('/compare')
@login_required
def compare():
    ids = request.args.getlist('ids')
    if not ids or len(ids) < 2:
        flash('Select at least 2 analyses to compare', 'error')
        return redirect(url_for('history'))
    if len(ids) > 3:
        flash('Maximum 3 images can be selected', 'error')
        return redirect(url_for('history'))

    from database import get_db_connection
    conn = get_db_connection()
    cursor = conn.cursor()
    
    placeholders = ','.join(['?'] * len(ids))
    query = f'SELECT * FROM predictions WHERE id IN ({placeholders}) AND user_id = ?'
    cursor.execute(query, (*ids, session['user_id']))
    predictions_rows = cursor.fetchall()
    conn.close()

    if not predictions_rows:
        flash('No valid predictions found for comparison', 'error')
        return redirect(url_for('history'))

    predictions_data = []
    for row in predictions_rows:
        predictions_data.append({
            'id': row['id'],
            'image_name': row['image_name'],
            'timestamp': row['timestamp'],
            'prediction_data': json.loads(row['prediction_data']),
            'area_statistics': json.loads(row['area_statistics'])
        })

    return render_template('compare.html', 
                         predictions=predictions_data,
                         username=session.get('username'))

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)