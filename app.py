import torch
import torch.nn.functional as F
import gc

# Force CPU and minimize memory
torch.set_num_threads(1)
torch.backends.cudnn.enabled = False
import cv2
import numpy as np
import os
import sys
import json
import logging
import requests
from logging.handlers import RotatingFileHandler
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from flask_login import login_required, current_user
import base64
from io import BytesIO
from PIL import Image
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
from models import User, Analysis

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, user_id)

# Exempt auth blueprint from CSRF (it uses credentials, not state-mutation tokens)
csrf.exempt(auth_bp)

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
        
        # Exact snippet requested:
        import json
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
        model = FixedSkinModel(num_classes=len(self.conditions))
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
            
    def generate_ai_recommendations(self, analysis_results, report):
        from groq import Groq
        client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
        
        # Use exact thresholds variable instead of hardcoded 0.3
        detected = {k: round(v*100, 1) for k, v in analysis_results.items() if v > self.thresholds.get(k, 0.5)}
        skin_type = report.get("skin_type", "Unknown")
        score = report.get("overall_score", 0)
        concerns = [c["condition"] for c in report.get("primary_concerns", [])]
        
        prompt = f"""You are a professional dermatologist and certified skincare expert.
A patient has completed an AI skin analysis. Based on the results below, provide highly personalized skincare recommendations.

SKIN ANALYSIS RESULTS:
- Overall Skin Health Score: {score}/100
- Detected Skin Type: {skin_type}
- Primary Concerns: {', '.join(concerns) if concerns else 'None'}
- Condition Confidence Scores: {detected}

Provide recommendations in the following strict JSON format only, no extra text, no markdown fences:
{{
  "morning_routine": [
    {{"step": 1, "product_type": "Gentle Cleanser", "reason": "...", "ingredient_to_look_for": "...", "ingredient_to_avoid": "..."}}
  ],
  "evening_routine": [
    {{"step": 1, "product_type": "...", "reason": "...", "ingredient_to_look_for": "...", "ingredient_to_avoid": "..."}}
  ],
  "weekly_treatments": [
    {{"treatment": "...", "frequency": "...", "benefit": "..."}}
  ],
  "lifestyle_tips": [
    {{"tip": "...", "impact": "..."}}
  ],
  "ingredients_to_prioritize": ["..."],
  "ingredients_to_avoid": ["..."],
  "urgency_note": "...",
  "follow_up_recommendation": "..."
}}

Rules:
- Morning routine must have 4-5 steps
- Evening routine must have 4-6 steps
- Weekly treatments must have 2-3 items
- Lifestyle tips must have 3-4 items
- Be specific to the detected conditions and confidence scores
- Mention specific active ingredients by name (e.g. niacinamide, retinol, salicylic acid)
- If score < 50 set urgency_note to strongly recommend seeing a dermatologist
- Keep all text concise and actionable
- Return pure JSON only, absolutely no extra text or markdown"""

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "You are a professional dermatologist. You always respond with pure valid JSON only. No markdown, no explanation, no extra text whatsoever."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.4,
            max_tokens=1500,
        )
        
        raw = response.choices[0].message.content.strip()
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.split("```")[0]
        
        return json.loads(raw.strip())
    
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
            if prob > 0.5 and condition != 'normal':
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
        report['skin_type'] = best_type if best_score > 0.4 else 'Normal'
        
        try:
            report['ai_recommendations'] = self.generate_ai_recommendations(analysis_results, report)
            logger.info("✅ Groq AI recommendations generated successfully")
        except Exception as e:
            logger.warning(f"⚠️ Groq API failed, using fallback recommendations: {e}")
            report['ai_recommendations'] = None
            
        if report['ai_recommendations'] is None:
            recs = []
            if analysis_results.get('acne', 0) > self.thresholds.get('acne', 0.5):
                recs.append({'title': 'Acne Treatment', 'description': 'Use salicylic acid or benzoyl peroxide.'})
            if not recs:
                recs.append({'title': 'General Maintenance', 'description': 'Always use sunscreen and hydrate.'})
            report['recommendations'] = recs
        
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
    })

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
            image_pil = Image.open(file).convert('RGB')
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

            # Save analysis row for the logged-in user (non-blocking best-effort)
            try:
                record = Analysis(
                    user_id=current_user.id,
                    skin_type=report.get('skin_type'),
                    health_score=report.get('overall_score'),
                )
                record.conditions = analysis_results
                db.session.add(record)
                db.session.commit()
            except Exception as _db_err:
                logger.warning(f"⚠️ Could not save analysis to DB: {_db_err}")
                db.session.rollback()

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

@app.route('/api/analyze/url', methods=['POST'])
@login_required
def analyze_skin_url():
    if analyzer is None:
        return jsonify({'error': 'Analyzer not initialized'}), 500
        
    try:
        data = request.get_json()
        if not data or 'image_url' not in data:
            return jsonify({'error': 'No image_url provided'}), 400
            
        url = data['image_url']
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        
        image_bytes = resp.content
        if len(image_bytes) > MAX_FILE_SIZE:
             return jsonify({'error': 'File from URL exceeds 16MB limit.'}), 400
             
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
        return jsonify({'error': 'Failed to process URL', 'details': str(e)}), 400

@app.route('/api/conditions', methods=['GET'])
def get_conditions():
    return jsonify({
        'conditions': CONDITIONS,
        'count': len(CONDITIONS)
    })

@app.route('/api/chat', methods=['POST'])
@login_required
def chat_with_ai():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'response': 'Invalid request data', 'success': False}), 400
            
        user_message = data.get('message', '').strip()
        skin_context = data.get('skin_context', {})
        
        if not user_message:
            return jsonify({'response': 'Please enter a message', 'success': False}), 400
        
        groq_api_key = os.environ.get("GROQ_API_KEY")
        if not groq_api_key:
            return jsonify({'response': 'AI service not configured', 'success': False}), 500
        
        from groq import Groq
        client = Groq(api_key=groq_api_key)
        
        skin_type = skin_context.get('skin_type', 'Unknown')
        overall_score = skin_context.get('overall_score', 'Unknown')
        detected_conditions = skin_context.get('detected_conditions', [])
        analysis = skin_context.get('analysis', {})
        
        system_prompt = f"""You are ALSKINCARE AI Assistant, a friendly dermatology expert chatbot.
User skin analysis results:
- Skin Type: {skin_type}
- Health Score: {overall_score}/100
- Detected Conditions: {detected_conditions}
- Condition Probabilities: {analysis}

Rules:
- Answer only skincare and dermatology questions
- Keep responses to 2-4 sentences unless more detail is needed
- Be friendly and use emojis occasionally
- For unrelated topics say: I am specialized in skincare! Ask me anything about your skin 😊
- Always suggest consulting a dermatologist for medical concerns"""

        chat_response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ],
            temperature=0.7,
            max_tokens=300
        )
        
        reply = chat_response.choices[0].message.content
        print(f"✅ Chat response generated: {reply[:50]}...")
        return jsonify({'response': reply, 'success': True})
        
    except Exception as e:
        print(f"❌ Chat error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'response': f'Connection error: {str(e)}',
            'success': False
        }), 500

@app.route('/dashboard')
def serve_dashboard():
    return send_from_directory('frontend', 'dashboard.html')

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

@app.route('/api/analyze/regions', methods=['POST'])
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