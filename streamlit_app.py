"""
ALSKINCARE AI - Streamlit Web App
Skin condition detection and AI-powered skincare recommendations
"""

import streamlit as st
import torch
import cv2
import numpy as np
import json
import os
from PIL import Image
from io import BytesIO
import torchvision.transforms as transforms
from dotenv import load_dotenv
import requests
import sys

# Load environment variables
load_dotenv()

# ──── Configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ALSKINCARE AI",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add src to path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, 'src')
if src_dir not in sys.path:
    sys.path.append(src_dir)

# Force CPU for Streamlit
torch.set_num_threads(1)
torch.backends.cudnn.enabled = False

# ──── Load Model ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    """Load the skin analysis model"""
    try:
        from FixedSkinModel import FixedSkinModel

        device = torch.device('cpu')
        model_path = 'models/fixed_skin_model.pth'

        if not os.path.exists(model_path):
            st.error(f"❌ Model not found at {model_path}")
            return None, None

        # Load config
        with open('config.py', 'r') as f:
            config_content = f.read()
            exec(config_content, globals())

        num_classes = 8  # 8 skin conditions
        model = FixedSkinModel(num_classes=num_classes)
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()

        # Load thresholds
        with open('models/optimal_thresholds.json', 'r') as f:
            thresholds = json.load(f)

        return model, thresholds
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None, None

# ──── Preprocessing ────────────────────────────────────────────────────────
def preprocess_image(image):
    """Preprocess image for model inference"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    return transform(image).unsqueeze(0)

# ──── Skin Conditions ────────────────────────────────────────────────────────
SKIN_CONDITIONS = {
    'Acne': '💔 Inflammatory bumps, pimples, and pustules',
    'Blackheads': '⚫ Small dark-colored bumps from clogged pores',
    'Dark Spots': '🟤 Hyperpigmented patches darker than skin',
    'Dryness': '🏜️ Rough, flaky skin lacking moisture',
    'Normal': '✨ Well-balanced skin with even tone',
    'Oily': '💧 Shiny, greasy skin with enlarged pores',
    'Pores': '⭕ Visibly enlarged pores on nose/cheeks',
    'Wrinkles': '📍 Fine lines and creases in skin'
}

CONDITIONS_ORDER = ['Acne', 'Blackheads', 'Dark Spots', 'Dryness', 'Normal', 'Oily', 'Pores', 'Wrinkles']

# ──── Groq AI Chat ──────────────────────────────────────────────────────────
@st.cache_resource
def get_groq_client():
    """Initialize Groq client"""
    try:
        from groq import Groq
        api_key = os.getenv('GROQ_API_KEY')
        if not api_key:
            return None
        return Groq(api_key=api_key)
    except Exception as e:
        st.warning(f"⚠️ Could not initialize Groq: {str(e)}")
        return None

def get_skincare_recommendations(skin_type, detected_conditions, scores):
    """Get AI-powered skincare recommendations from Groq"""
    client = get_groq_client()
    if not client:
        return None

    conditions_text = ", ".join([c for c, s in detected_conditions if s > 0.5])

    prompt = f"""You are a skincare expert. Based on the following skin analysis, provide personalized skincare recommendations.

Skin Type: {skin_type}
Detected Conditions: {conditions_text if conditions_text else 'None (Normal skin)'}
Condition Scores: {json.dumps(dict(detected_conditions), indent=2)}

Please provide:
1. Morning routine (3-4 steps)
2. Evening routine (3-4 steps)
3. Weekly treatments (if needed)
4. General tips and lifestyle advice

Keep recommendations practical and evidence-based. Use simple language."""

    try:
        message = client.messages.create(
            model="llama-3.1-70b-versatile",
            max_tokens=1024,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        return message.content[0].text
    except Exception as e:
        st.error(f"❌ Error getting recommendations: {str(e)}")
        return None

# ──── UI Styling ────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main {
        padding: 0rem 1rem;
    }
    .stTabs [data-baseweb="tab-list"] button {
        font-size: 16px;
    }
    .condition-card {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ──── Main App ──────────────────────────────────────────────────────────────
def main():
    # Header
    st.markdown("# ✨ ALSKINCARE AI")
    st.markdown("**AI-Powered Skin Analysis & Personalized Skincare Recommendations**")
    st.divider()

    # Load model
    model, thresholds = load_model()
    if model is None:
        st.error("❌ Failed to load model. Please check your setup.")
        return

    # Tabs
    tab1, tab2, tab3 = st.tabs(["📸 Analyze Skin", "💬 Ask AI", "📚 About"])

    # ────────── TAB 1: Analyze Skin ──────────────────────────────────────
    with tab1:
        st.markdown("### Upload a skin photo for analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Choose upload method:**")
            upload_method = st.radio("", ["📤 Upload Image", "📷 Use Webcam"], label_visibility="collapsed")

        image = None

        if upload_method == "📤 Upload Image":
            uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
            if uploaded_file:
                image = Image.open(uploaded_file)
        else:
            picture = st.camera_input("Take a picture")
            if picture:
                image = Image.open(picture)

        if image:
            # Display image
            st.markdown("**Your Image:**")
            st.image(image, use_column_width=True)

            # Analyze button
            if st.button("🔬 Analyze Skin", use_container_width=True):
                with st.spinner("Analyzing your skin..."):
                    try:
                        # Preprocess
                        input_tensor = preprocess_image(image)

                        # Inference
                        with torch.no_grad():
                            outputs = model(input_tensor)
                            probabilities = torch.sigmoid(outputs).cpu().numpy()[0]

                        # Apply thresholds
                        predictions = {}
                        detected = []

                        for i, condition in enumerate(CONDITIONS_ORDER):
                            score = float(probabilities[i])
                            threshold = float(thresholds.get(condition, 0.5))
                            detected_flag = score > threshold

                            predictions[condition] = {
                                'score': score,
                                'threshold': threshold,
                                'detected': detected_flag
                            }

                            if detected_flag:
                                detected.append((condition, score))

                        # Display results
                        st.markdown("### 📊 Analysis Results")

                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Overall Score", f"{np.mean(probabilities)*100:.1f}%")
                        with col2:
                            st.metric("Detected Conditions", len(detected))
                        with col3:
                            if len(detected) == 0:
                                skin_type = "Normal"
                            elif detected[0][1] > 0.7:
                                skin_type = detected[0][0]
                            else:
                                skin_type = "Mixed"
                            st.metric("Skin Type", skin_type)

                        st.divider()

                        # Condition breakdown
                        st.markdown("### 🔍 Condition Breakdown")

                        cols = st.columns(2)
                        for idx, condition in enumerate(CONDITIONS_ORDER):
                            with cols[idx % 2]:
                                score = predictions[condition]['score']
                                detected_flag = predictions[condition]['detected']

                                emoji = "✅" if detected_flag else "❌"
                                bar_color = "#ff6b6b" if detected_flag else "#90ee90"

                                st.markdown(f"""
                                **{emoji} {condition}**
                                - Score: {score*100:.1f}%
                                - Status: {'Detected' if detected_flag else 'Not Detected'}
                                """)
                                st.progress(score, text=f"{score*100:.0f}%")

                        # Store for chat
                        st.session_state.last_analysis = {
                            'predictions': predictions,
                            'detected': detected,
                            'skin_type': skin_type,
                            'scores': probabilities
                        }

                        st.success("✅ Analysis complete!")

                    except Exception as e:
                        st.error(f"❌ Error during analysis: {str(e)}")

    # ────────── TAB 2: Ask AI ────────────────────────────────────────────
    with tab2:
        st.markdown("### 🤖 AI Skincare Assistant")

        if 'last_analysis' not in st.session_state:
            st.info("ℹ️ Analyze a skin image first in the 'Analyze Skin' tab to get personalized recommendations.")
        else:
            analysis = st.session_state.last_analysis
            st.markdown("**Based on your skin analysis:**")

            st.info(f"""
            **Skin Type:** {analysis['skin_type']}

            **Detected Conditions:** {', '.join([c[0] for c in analysis['detected']]) if analysis['detected'] else 'None (Normal)'}
            """)

            if st.button("💡 Get Personalized Recommendations", use_container_width=True):
                with st.spinner("Generating recommendations..."):
                    recommendations = get_skincare_recommendations(
                        analysis['skin_type'],
                        analysis['detected'],
                        analysis['scores']
                    )

                    if recommendations:
                        st.markdown(recommendations)
                    else:
                        st.warning("⚠️ Could not generate recommendations. Please try again.")

            # Q&A Section
            st.divider()
            st.markdown("### 💬 Ask Questions")

            user_question = st.text_area("Ask anything about skincare:", placeholder="E.g., What causes acne? How do I reduce oily skin?")

            if st.button("Ask AI", use_container_width=True):
                if not user_question.strip():
                    st.warning("⚠️ Please enter a question.")
                else:
                    client = get_groq_client()
                    if not client:
                        st.error("❌ AI service not available. Check GROQ_API_KEY.")
                    else:
                        with st.spinner("Thinking..."):
                            try:
                                message = client.messages.create(
                                    model="llama-3.1-70b-versatile",
                                    max_tokens=512,
                                    messages=[
                                        {"role": "user", "content": f"You are a skincare expert. {user_question}"}
                                    ]
                                )
                                st.markdown(message.content[0].text)
                            except Exception as e:
                                st.error(f"❌ Error: {str(e)}")

    # ────────── TAB 3: About ────────────────────────────────────────────
    with tab3:
        st.markdown("""
        ### 📋 About ALSKINCARE AI

        **ALSKINCARE AI** is an AI-powered skin analysis system that helps you understand your skin and get personalized skincare recommendations.

        #### 🔬 How It Works

        1. **Upload** a clear photo of your skin
        2. **AI Analyzes** for 8 different skin conditions using deep learning
        3. **Get Results** with detailed scores for each condition
        4. **Receive Recommendations** tailored to your skin from our AI expert

        #### 🧠 Technology Stack

        - **Model**: EfficientNet-B3 with Squeeze-and-Excitation blocks
        - **AI**: LLaMA 3.1 70B via Groq API
        - **Frontend**: Streamlit

        #### 🎯 8 Detectable Conditions
        """)

        cols = st.columns(2)
        for idx, (condition, description) in enumerate(SKIN_CONDITIONS.items()):
            with cols[idx % 2]:
                st.markdown(f"**{condition}**  \n{description}")

        st.divider()
        st.markdown("""
        #### 📊 Model Performance

        - **Accuracy**: 82.5%
        - **F1 Score**: 0.765
        - **Calibration**: 50% better than previous model

        #### 🔒 Privacy

        Your images are **analyzed locally** and **never stored** on our servers.

        #### 📧 Questions?

        Check out the [GitHub Repository](https://github.com/anshvishwakarmaaa/Skincare-Recommendation-System)
        """)

if __name__ == "__main__":
    main()
