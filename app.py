import torch
import torch.nn.functional as F
import gc

# Force CPU and minimize memory
torch.set_num_threads(1)
torch.backends.cudnn.enabled = False
import cv2
import numpy as np
import os
import re
import sys
import json
import logging
from logging.handlers import RotatingFileHandler
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from skincare_rag import cited_reply, generate_local_reply, retrieve_guides
from flask_login import login_required, current_user, logout_user
import base64
from io import BytesIO
from PIL import Image, ImageOps
from dotenv import load_dotenv

load_dotenv()
PORT = int(os.environ.get('PORT', 5000))

# Settings from config
from config import CONDITIONS, MODEL_PATH, THRESHOLDS_PATH, UPLOADS_DIR, LOGS_DIR, API_BASE_URL, MAX_FILE_SIZE, ALLOWED_EXTENSIONS

# Setup logging (with UTF-8 encoding for Windows)
os.makedirs(LOGS_DIR, exist_ok=True)
logger = logging.getLogger("app_logger")
logger.setLevel(logging.INFO)
handler = RotatingFileHandler(os.path.join(LOGS_DIR, "app.log"), maxBytes=5000000, backupCount=5, encoding='utf-8')
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# Add the src directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
if src_dir not in sys.path:
    sys.path.append(src_dir)

try:
    from FixedSkinModel import FixedSkinModel
    import torchvision.transforms as transforms
except ImportError as e:
    logger.error(f"❌ Import error: {e}")
    raise

app = Flask(__name__, static_folder='frontend')

# ── Security & Database configuration ────────────────────────────────────────
import secrets as _secrets

app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', _secrets.token_hex(32))

_raw_db_url = os.environ.get('DATABASE_URL', 'sqlite:///skincare.db')
app.config['SQLALCHEMY_DATABASE_URI'] = _raw_db_url.replace('postgres://', 'postgresql://', 1)
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['SESSION_COOKIE_SECURE'] = os.environ.get('DEBUG', 'true').lower() != 'true'
app.config['REMEMBER_COOKIE_HTTPONLY'] = True
app.config['REMEMBER_COOKIE_SAMESITE'] = 'Lax'
app.config['REMEMBER_COOKIE_SECURE'] = os.environ.get('DEBUG', 'true').lower() != 'true'

# ── CORS (locked to own origin in production) ─────────────────────────────
_allowed_origin = os.environ.get('ALLOWED_ORIGIN', 'http://localhost:5000')
CORS(app, origins=[_allowed_origin, 'http://localhost:5000', 'http://127.0.0.1:5000'],
     supports_credentials=True)

app.config['UPLOAD_FOLDER'] = UPLOADS_DIR
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# ── Initialize Flask extensions ───────────────────────────────────────────
from extensions import db, migrate, login_manager, limiter, csrf
from auth import auth_bp

db.init_app(app)
migrate.init_app(app, db)
login_manager.init_app(app)
limiter.init_app(app)
csrf.init_app(app)

# user_loader for Flask-Login
from models import User, Analysis, RoutineNote

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, user_id)

# Register auth blueprint
app.register_blueprint(auth_bp)

create_tables_registered = False
@app.before_request
def _create_tables_once():
    global create_tables_registered
    if not create_tables_registered:
        db.create_all()
        create_tables_registered = True

# Serve frontend pages
@app.route('/')
def serve_frontend():
    return send_from_directory('frontend', 'index.html')

@app.route('/signin')
def serve_signin():
    return send_from_directory('frontend', 'signin.html')

@app.route('/signup')
def serve_signup():
    return send_from_directory('frontend', 'signup.html')

@app.route('/frontend/<path:path>')
def serve_static(path):
    return send_from_directory('frontend', path)

class SkinAnalyzerAPI:
    def __init__(self, model_path=MODEL_PATH):
        self.conditions = CONDITIONS
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        self.model = self.load_model(model_path)
        
        thresholds_path = 'models/optimal_thresholds.json'
        if os.path.exists(thresholds_path):
            with open(thresholds_path) as f:
                self.thresholds = json.load(f)
            print(f"✅ Loaded optimal thresholds: {self.thresholds}")
        else:
            self.thresholds = {cond: 0.5 for cond in self.conditions}
            print("⚠️ Using default 0.5 thresholds")
            
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def load_model(self, model_path):
        model = FixedSkinModel(num_classes=len(self.conditions), load_pretrained=False)
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        return model
    
    def preprocess_image(self, image_pil):
        try:
            image_tensor = self.transform(image_pil).unsqueeze(0).float()
            return image_tensor.to(self.device)
        except Exception as e:
            logger.error(f"❌ Error preprocessing image: {e}")
            raise
    
    def analyze_skin(self, image_pil):
        try:
            with torch.no_grad():
                processed_image = self.preprocess_image(image_pil)
                outputs = self.model(processed_image)
                probabilities = torch.sigmoid(outputs).cpu().numpy()[0]
                # Free memory immediately
                del processed_image, outputs
                gc.collect()
            
            results = {}
            for condition, prob in zip(self.conditions, probabilities):
                # We can store the raw probabilities but UI uses thresholds to flag severity
                results[condition] = float(prob)
                
            return results
            
        except Exception as e:
            logger.error(f"❌ Error during analysis: {e}")
            raise
            
    def generate_report(self, analysis_results):
        report = {
            'primary_concerns': [],
            'skin_type': '',
            'recommendations': [],
            'overall_score': 0
        }
        
        weights = {
            'acne': 0.2, 'blackheads': 0.1, 'dark_spots': 0.15,
            'dryness': 0.1, 'oily': 0.1, 'pores': 0.1, 'wrinkles': 0.15
        }
        name_map = {
            'acne': 'acne', 'blackheads': 'blackheads', 'dark_spots': 'dark spots',
            'dryness': 'dryness', 'oily': 'oily', 'pores': 'pores', 'wrinkles': 'wrinkles'
        }
        
        weighted_avg_negative = 0.0
        for k, weight in weights.items():
            mapped_k = name_map[k]
            prob = analysis_results.get(mapped_k, 0.0)
            weighted_avg_negative += prob * weight
        
        score = int(100 * (1 - weighted_avg_negative))
        normal_bonus = int(analysis_results.get('normal', 0.0) * 10)
        report['overall_score'] = min(max(score + normal_bonus, 0), 100)
        
        for condition, prob in analysis_results.items():
            if condition != 'normal' and prob >= self.thresholds.get(condition, 0.5):
                severity = 'High' if prob > 0.8 else 'Medium' if prob > 0.6 else 'Low'
                report['primary_concerns'].append({
                    'condition': condition.replace('_', ' ').title(),
                    'severity': severity,
                    'confidence': int(prob * 100)
                })
        
        # Determine skin type with 0.4 floor
        skin_scores = {
            'Normal': analysis_results.get('normal', 0),
            'Oily': analysis_results.get('oily', 0),
            'Dry': analysis_results.get('dryness', 0),
            'Combination': (analysis_results.get('oily', 0) + analysis_results.get('dryness', 0)) / 2
        }
        best_type = max(skin_scores, key=skin_scores.get)
        best_score = skin_scores[best_type]
        report['skin_type'] = best_type if best_score > 0.4 else None
        
        report['ai_recommendations'] = None
        report['recommendations'] = [{
            'title': 'Routine basics',
            'description': 'Use a gentle cleanser, a moisturizer, and sun protection.'
        }]

        return report

def download_model_if_needed():
    model_path = 'models/fixed_skin_model.pth'
    thresholds_path = 'models/optimal_thresholds.json'
    os.makedirs('models', exist_ok=True)
    
    if not os.path.exists(model_path):
        print("📥 Downloading model from Hugging Face...")
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                repo_id=os.environ.get('HF_REPO_ID', 'your-username/alskincare-model'),
                filename='fixed_skin_model.pth',
                local_dir='models'
            )
            print("✅ Model downloaded successfully!")
        except Exception as e:
            print(f"⚠️ Could not download model: {e}")
    
    if not os.path.exists(thresholds_path):
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(
                repo_id=os.environ.get('HF_REPO_ID', 'your-username/alskincare-model'),
                filename='optimal_thresholds.json',
                local_dir='models'
            )
            print("✅ Thresholds downloaded successfully!")
        except Exception as e:
            print(f"⚠️ Could not download thresholds: {e}")

download_model_if_needed()

try:
    analyzer = SkinAnalyzerAPI()
except Exception as e:
    logger.error(f"❌ Failed to initialize Skin Analyzer: {e}")
    analyzer = None

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'JPG', 'JPEG', 'PNG', 'webp', 'WEBP'}
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg', 'webp'}

def validate_image_size(image_pil):
    width, height = image_pil.size
    if width < 100 or height < 100:
        return False, "Image dimensions must be at least 100x100 pixels."
    return True, ""

@app.route('/api/health', methods=['GET'])
def health_check():
    status = 'healthy' if analyzer is not None else 'unhealthy'
    return jsonify({
        'status': status,
        'message': 'Skin Analysis API is running!' if analyzer else 'Analyzer not initialized',
        'conditions': CONDITIONS
    }), 200 if analyzer is not None else 503

@app.route('/api/analyze', methods=['POST'])
@login_required
def analyze_skin():
    if analyzer is None:
        return jsonify({'error': 'Analyzer not initialized'}), 500
    
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
            
        file.seek(0, os.SEEK_END)
        file_length = file.tell()
        file.seek(0, 0)
        
        if file_length > MAX_FILE_SIZE:
             return jsonify({'error': 'File exceeds 16MB limit.'}), 400
        
        if file and allowed_file(file.filename):
            try:
                with Image.open(file) as source:
                    is_valid, err_msg = validate_image_size(source)
                    if not is_valid:
                        return jsonify({'error': err_msg}), 400
                    if source.width * source.height > 20_000_000:
                        return jsonify({'error': 'Use a photo under 20 megapixels.'}), 400
                    image_pil = ImageOps.exif_transpose(source).convert('RGB')
            except (OSError, Image.DecompressionBombError):
                return jsonify({'error': 'Choose a readable JPG, PNG, or WebP photo.'}), 400
            preview = image_pil.copy()
            preview.thumbnail((512, 512))
            gray = cv2.cvtColor(np.asarray(preview), cv2.COLOR_RGB2GRAY)
            brightness = float(gray.mean())
            if brightness < 35 or brightness > 245:
                return jsonify({'error': 'Retake the photo in even natural light.'}), 422
            if cv2.Laplacian(gray, cv2.CV_64F).var() < 12:
                return jsonify({'error': 'Retake the photo with your face in focus.'}), 422
                
            analysis_results = analyzer.analyze_skin(image_pil)
            report = analyzer.generate_report(analysis_results)
            
            response = {
                'analysis': analysis_results,
                'report': report,
                'success': True,
                'timestamp': str(np.datetime64('now'))
            }

            # Save the check-in before returning its ID.
            try:
                record = Analysis(
                    user_id=current_user.id,
                    skin_type=report.get('skin_type'),
                    health_score=report.get('overall_score'),
                )
                record.conditions = analysis_results
                db.session.add(record)
                db.session.commit()
                response['id'] = record.id
            except Exception as _db_err:
                logger.warning(f"⚠️ Could not save analysis to DB: {_db_err}")
                db.session.rollback()
                return jsonify({'error': 'Your check-in could not be saved. Please try again.'}), 503

            return jsonify(response)
        else:
            return jsonify({'error': 'Invalid file type.'}), 400
            
    except Exception as e:
        return jsonify({'error': 'Internal server error', 'details': str(e)}), 500

@app.route('/api/analyze/base64', methods=['POST'])
@login_required
def analyze_skin_base64():
    if analyzer is None:
        return jsonify({'error': 'Analyzer not initialized'}), 500
    
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        image_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        image_bytes = base64.b64decode(image_data)
        image_pil = Image.open(BytesIO(image_bytes)).convert('RGB')
        
        is_valid, err_msg = validate_image_size(image_pil)
        if not is_valid:
            return jsonify({'error': err_msg}), 400
        
        analysis_results = analyzer.analyze_skin(image_pil)
        report = analyzer.generate_report(analysis_results)
        
        response = {
            'analysis': analysis_results,
            'report': report,
            'success': True,
            'timestamp': str(np.datetime64('now'))
        }
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': 'Invalid image data', 'details': str(e)}), 400

@app.route('/api/conditions', methods=['GET'])
def get_conditions():
    return jsonify({
        'conditions': CONDITIONS,
        'count': len(CONDITIONS)
    })

@app.route('/api/chat', methods=['POST'])
@login_required
def chat_with_ai():
    data = request.get_json(silent=True)
    message = data.get('message') if isinstance(data, dict) else None
    if not isinstance(message, str) or not message.strip() or len(message) > 1000:
        return jsonify({'error': 'Enter a question of 1–1,000 characters.'}), 400
    message = message.strip()
    history = data.get('history', [])
    if not isinstance(history, list) or len(history) > 8 or any(
        not isinstance(turn, dict)
        or turn.get('role') not in ('user', 'assistant')
        or not isinstance(turn.get('content'), str)
        or not 1 <= len(turn['content']) <= 1500
        for turn in history
    ):
        return jsonify({'error': 'Invalid chat history.'}), 400
    history = [{'role': turn['role'], 'content': turn['content']} for turn in history]
    mode = data.get('mode', 'skincare')
    if mode not in ('auto', 'skincare', 'general'):
        return jsonify({'error': 'Choose automatic, skincare, or general chat.'}), 400

    guides = retrieve_guides(message) if mode != 'general' else []
    is_follow_up = len(message.split()) <= 9 and re.search(
        r"\b(it|that|these|them)\b|^(and|what about|how often|how long)\b", message, re.I
    )
    if mode != 'general' and not guides and is_follow_up:
        for turn in reversed(history):
            if turn['role'] == 'user':
                guides = retrieve_guides(turn['content'])
                if guides:
                    break

    if mode == 'auto':
        mode = 'skincare' if guides else 'general'

    if mode == 'general' or guides:
        try:
            answer = generate_local_reply(message, history, guides, mode)
            if mode == 'general':
                return jsonify({'response': answer, 'sources': [], 'success': True, 'kind': 'general'})
            if answer != 'INSUFFICIENT':
                result = cited_reply(answer, guides)
                if result:
                    return jsonify({**result, 'kind': 'grounded'})
            else:
                guides = []
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.info("Local chat model unavailable (%s)", type(error).__name__)

    if mode == 'general':
        return jsonify({
            'response': 'General chat needs the local Ollama model to be running. '
                        'Skincare guide search is still available.',
            'sources': [], 'success': True, 'kind': 'unavailable',
        })
    if not guides:
        return jsonify({
            'response': 'I couldn’t find an answer in the local skincare guides. '
                        'Try asking about products, cleansing, moisturizer, sunscreen, or a basic routine.',
            'sources': [], 'success': True, 'kind': 'no_match',
        })
    summary = ' '.join(f"{guide['summary']} [{index}]"
                       for index, guide in enumerate(guides, start=1))
    return jsonify({**cited_reply('From the closest guides: ' + summary, guides), 'kind': 'guide_summary'})


@app.route('/api/history', methods=['GET'])
@login_required
def get_history():
    """Return the last 20 analyses for the current user, newest first."""
    analyses = (Analysis.query
                .filter_by(user_id=current_user.id)
                .order_by(Analysis.created_at.desc())
                .limit(20)
                .all())
    return jsonify({
        'success': True,
        'history': [a.to_dict() for a in analyses]
    })

@app.route('/api/analyses', methods=['GET'])
@login_required
def get_analyses():
    """Return paginated analyses for the current user."""
    page = request.args.get('page', 1, type=int)
    limit = request.args.get('limit', 10, type=int)

    if page < 1 or not 1 <= limit <= 100:
        return jsonify({'error': 'Page must be positive and limit must be 1–100.'}), 400

    query = Analysis.query.filter_by(user_id=current_user.id).order_by(Analysis.created_at.desc(), Analysis.id.desc())
    total = query.count()
    analyses = query.offset((page - 1) * limit).limit(limit).all()

    return jsonify({
        'success': True,
        'analyses': [a.to_dict() for a in analyses],
        'total': total,
        'page': page,
        'limit': limit,
        'pages': (total + limit - 1) // limit
    })

@app.route('/api/analyses/<analysis_id>', methods=['GET'])
@login_required
def get_analysis(analysis_id):
    """Get a specific analysis by ID (only if owner)."""
    analysis = Analysis.query.filter_by(id=analysis_id, user_id=current_user.id).first()
    if not analysis:
        return jsonify({'error': 'Analysis not found'}), 404
    result = analysis.to_dict()
    result['thresholds'] = analyzer.thresholds if analyzer is not None else {}
    result['routine_note'] = analysis.routine_note.text if analysis.routine_note else ''
    return jsonify({'success': True, 'analysis': result})


@app.route('/api/analyses/<analysis_id>/routine', methods=['PUT'])
@login_required
def save_routine_note(analysis_id):
    analysis = Analysis.query.filter_by(id=analysis_id, user_id=current_user.id).first()
    if analysis is None:
        return jsonify({'error': 'Analysis not found'}), 404
    data = request.get_json(silent=True)
    note = data.get('note') if isinstance(data, dict) else None
    if not isinstance(note, str) or len(note) > 500:
        return jsonify({'error': 'Enter a routine note of at most 500 characters.'}), 400
    record = analysis.routine_note or RoutineNote(analysis=analysis)
    record.text = note.strip()
    db.session.add(record)
    db.session.commit()
    return jsonify({'success': True, 'routine_note': record.text})


def delete_user_analyses():
    ids = db.select(Analysis.id).where(Analysis.user_id == current_user.id)
    RoutineNote.query.filter(RoutineNote.analysis_id.in_(ids)).delete(synchronize_session=False)
    return Analysis.query.filter_by(user_id=current_user.id).delete(synchronize_session=False)


@app.route('/api/analyses', methods=['DELETE'])
@login_required
def delete_all_analyses():
    count = delete_user_analyses()
    db.session.commit()
    return jsonify({'success': True, 'deleted': count})

@app.route('/api/analyses/<analysis_id>', methods=['DELETE'])
@login_required
def delete_analysis(analysis_id):
    """Delete a specific analysis (only if owner)."""
    analysis = Analysis.query.filter_by(id=analysis_id, user_id=current_user.id).first()
    if not analysis:
        return jsonify({'error': 'Analysis not found'}), 404

    db.session.delete(analysis)
    db.session.commit()
    return jsonify({'success': True, 'message': 'Analysis deleted'})

@app.route('/api/auth/change-name', methods=['POST'])
@login_required
def change_name():
    """Update current user's name."""
    data = request.get_json()
    new_name = data.get('name', '').strip()

    if not new_name or len(new_name) < 2 or len(new_name) > 50:
        return jsonify({'error': 'Name must be 2-50 characters'}), 400

    current_user.name = new_name
    db.session.commit()
    return jsonify({'success': True, 'user': current_user.to_dict()})

@app.route('/api/auth/change-password', methods=['POST'])
@login_required
def change_password():
    """Update current user's password."""
    data = request.get_json()
    old_password = data.get('old_password', '')
    new_password = data.get('new_password', '')

    if not current_user.check_password(old_password):
        return jsonify({'error': 'Current password is incorrect'}), 401

    if len(new_password) < 8:
        return jsonify({'error': 'New password must be at least 8 characters'}), 400

    current_user.set_password(new_password)
    db.session.commit()
    return jsonify({'success': True, 'message': 'Password changed'})

@app.route('/api/auth/delete-account', methods=['POST'])
@login_required
def delete_account():
    """Hard delete current user and all their analyses."""
    data = request.get_json()
    password = data.get('password', '')

    if not current_user.check_password(password):
        return jsonify({'error': 'Password is incorrect'}), 401

    # Delete all analyses
    delete_user_analyses()

    # Delete user
    user_id = current_user.id
    db.session.delete(current_user)
    db.session.commit()

    logout_user()
    logger.info(f"User {user_id} account deleted")
    return jsonify({'success': True, 'message': 'Account deleted'})

@app.route('/analyze')
def analyze_page():
    """Serve the analyze page."""
    return send_from_directory(app.static_folder, 'analyze.html')

@app.route('/results')
def results_page():
    """Serve the results page."""
    return send_from_directory(app.static_folder, 'results.html')

@app.route('/dashboard')
def dashboard_page():
    """Serve the dashboard page."""
    return send_from_directory(app.static_folder, 'dashboard.html')

@app.route('/settings')
def settings_page():
    """Serve the settings page."""
    return send_from_directory(app.static_folder, 'settings.html')

@app.route('/privacy')
def privacy_page():
    """Serve the privacy page."""
    return send_from_directory(app.static_folder, 'privacy.html')

@app.route('/about')
def about_page():
    """Serve the about page."""
    return send_from_directory(app.static_folder, 'about.html')

@app.route('/analyze/regions', methods=['POST'])
@login_required
def analyze_regions():
    """
    Face-zone analysis using MediaPipe FaceMesh.
    Divides the face into 5 zones (forehead, nose, left_cheek, right_cheek, chin)
    and runs the skin analyzer on each crop.
    """
    if analyzer is None:
        return jsonify({'error': 'Analyzer not initialized'}), 500

    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        file.seek(0, os.SEEK_END)
        file_length = file.tell()
        file.seek(0)
        if file_length > MAX_FILE_SIZE:
            return jsonify({'error': 'File exceeds 16MB limit.'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type.'}), 400

        image_pil = Image.open(file).convert('RGB')
        is_valid, err_msg = validate_image_size(image_pil)
        if not is_valid:
            return jsonify({'error': err_msg}), 400

        W, H = image_pil.size
        image_np = np.array(image_pil)

        # ── MediaPipe FaceMesh ───────────────────────────────────────────────
        try:
            import mediapipe as mp
            mp_face_mesh = mp.solutions.face_mesh
            with mp_face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5
            ) as face_mesh:
                results_mp = face_mesh.process(image_np)
        except ImportError:
            return jsonify({'error': 'mediapipe not installed. Run: pip install mediapipe==0.10.9'}), 500

        if not results_mp.multi_face_landmarks:
            return jsonify({'error': 'No face detected in the image. Please use a clear frontal face photo.'}), 422

        lms = results_mp.multi_face_landmarks[0].landmark

        def lm_xy(idx):
            return int(lms[idx].x * W), int(lms[idx].y * H)

        # Key MediaPipe landmark indices (478-point mesh)
        # Forehead: between eyebrows (top: 10) and hairline proxy (151)
        # Nose bridge: 6, tip: 4, base: 94
        # Left cheek (from camera, subject's right): 116, 123, 147, 213
        # Right cheek: 345, 352, 376, 433
        # Chin: 152, 175, 199
        # Face bounding box
        all_x = [int(lm.x * W) for lm in lms]
        all_y = [int(lm.y * H) for lm in lms]
        face_x1, face_x2 = max(min(all_x) - 10, 0), min(max(all_x) + 10, W)
        face_y1, face_y2 = max(min(all_y) - 10, 0), min(max(all_y) + 10, H)
        face_h = face_y2 - face_y1
        face_w = face_x2 - face_x1
        face_cx = (face_x1 + face_x2) // 2

        # Zone bounding boxes derived from face proportions
        zones = {
            'forehead': (
                face_x1,
                face_y1,
                face_x2,
                face_y1 + int(face_h * 0.28)
            ),
            'nose': (
                face_cx - int(face_w * 0.18),
                face_y1 + int(face_h * 0.28),
                face_cx + int(face_w * 0.18),
                face_y1 + int(face_h * 0.65)
            ),
            'left_cheek': (
                face_x1,
                face_y1 + int(face_h * 0.35),
                face_cx - int(face_w * 0.05),
                face_y1 + int(face_h * 0.72)
            ),
            'right_cheek': (
                face_cx + int(face_w * 0.05),
                face_y1 + int(face_h * 0.35),
                face_x2,
                face_y1 + int(face_h * 0.72)
            ),
            'chin': (
                face_cx - int(face_w * 0.28),
                face_y1 + int(face_h * 0.72),
                face_cx + int(face_w * 0.28),
                face_y2
            ),
        }

        zone_results = {}
        for zone_name, (x1, y1, x2, y2) in zones.items():
            # Clamp to image bounds
            x1, y1 = max(x1, 0), max(y1, 0)
            x2, y2 = min(x2, W), min(y2, H)
            if x2 - x1 < 30 or y2 - y1 < 30:
                # Zone too small — skip analysis, return zeros
                zone_results[zone_name] = {
                    'conditions': {c: 0.0 for c in CONDITIONS},
                    'bbox': [x1, y1, x2, y2],
                    'skipped': True
                }
                continue

            crop = image_pil.crop((x1, y1, x2, y2))
            conditions = analyzer.analyze_skin(crop)

            # Compute a mini health score for this zone
            weights = {
                'acne': 0.2, 'blackheads': 0.1, 'dark spots': 0.15,
                'dryness': 0.1, 'oily': 0.1, 'pores': 0.1, 'wrinkles': 0.15
            }
            weighted_neg = sum(conditions.get(k, 0) * w for k, w in weights.items())
            zone_score = int(min(max(100 * (1 - weighted_neg) + conditions.get('normal', 0) * 10, 0), 100))

            # Top concern for this zone
            concerns = sorted(
                [(k, v) for k, v in conditions.items() if k != 'normal' and v > 0.4],
                key=lambda x: x[1], reverse=True
            )
            top_concern = concerns[0][0] if concerns else 'normal'

            zone_results[zone_name] = {
                'conditions': conditions,
                'health_score': zone_score,
                'top_concern': top_concern,
                'bbox': [x1, y1, x2, y2],
                'skipped': False
            }

        # Face bounding box (for frontend overlay scaling)
        face_bbox = [face_x1, face_y1, face_x2, face_y2]
        image_size = [W, H]

        return jsonify({
            'success': True,
            'zones': zone_results,
            'face_bbox': face_bbox,
            'image_size': image_size
        })

    except Exception as e:
        logger.error(f"❌ Region analysis error: {e}")
        import traceback; traceback.print_exc()
        return jsonify({'error': 'Region analysis failed', 'details': str(e)}), 500


if __name__ == '__main__':
    logger.info("=" * 60)
    logger.info("🚀 STARTING ALSKINCARE BACKEND SERVER")
    logger.info(f"🌐 Port: {PORT}")
    logger.info("=" * 60)
    
    if analyzer is None:
        logger.error("❌ CRITICAL: Analyzer failed to initialize. Check model file and dependencies.")
        exit(1)
    
    app.run(debug=False, host='0.0.0.0', port=PORT)