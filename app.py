import os
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
from datetime import datetime

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Retina AI | Smart Screening",
    page_icon="👁️",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "retina_blindness_final.keras"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

model = load_model()
print("FILES IN APP FOLDER:", os.listdir(os.path.dirname(os.path.abspath(__file__))))

# ---------------- DISEASE INFORMATION ----------------
disease_info = {
    0: {
        "name": "No Diabetic Retinopathy",
        "level": "Normal",
        "description": "No visible signs of diabetic retinopathy were identified by the model.",
        "advice": "Continue regular eye check-ups and maintain healthy blood sugar levels."
    },
    1: {
        "name": "Mild",
        "level": "Early Stage",
        "description": "Small changes in retinal blood vessels may be present.",
        "advice": "Schedule regular eye examinations and manage blood sugar levels."
    },
    2: {
        "name": "Moderate",
        "level": "Intermediate Stage",
        "description": "More noticeable retinal blood vessel changes may be present.",
        "advice": "Consult an eye specialist for a proper examination and follow-up."
    },
    3: {
        "name": "Severe",
        "level": "Advanced Stage",
        "description": "Significant retinal blood vessel damage may be present.",
        "advice": "Seek prompt evaluation by an ophthalmologist."
    },
    4: {
        "name": "Proliferative Diabetic Retinopathy",
        "level": "Advanced Stage",
        "description": "Abnormal new blood vessel growth may occur in the retina.",
        "advice": "Seek prompt specialist eye care. Do not delay evaluation."
    }
}

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background: #f1f5f9;
    color: #142b4a;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
.main-title {
    background: #142b4a;
    color: white;
    padding: 28px;
    border-radius: 15px;
    margin-bottom: 22px;
}
.main-title h1 {
    color: white;
    margin-bottom: 5px;
}
.main-title p {
    color: #e2e8f0;
    margin-bottom: 0;
}
.info-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #cbd5e1;
    margin-bottom: 12px;
}
.info-card h3 {
    color: #142b4a;
}
.info-card p {
    color: #334155;
}
.result-card {
    background: white;
    padding: 24px;
    border-radius: 14px;
    border: 2px solid #2563eb;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("👁️ Retina AI")
st.sidebar.caption("Diabetic Retinopathy Screening")

st.sidebar.markdown("---")
st.sidebar.subheader("Model Details")
st.sidebar.write("**Model:** EfficientNetB0")
st.sidebar.write("**Dataset:** APTOS 2019")
st.sidebar.write("**Input Size:** 224 × 224")
st.sidebar.write("**Classes:** 5")

st.sidebar.markdown("---")
st.sidebar.info("Educational AI prototype. Not a medical diagnosis.")

# ---------------- HEADER ----------------
st.markdown("""
<div class="main-title">
    <h1>👁️ Retina AI | Smart Screening</h1>
    <p>AI-powered Diabetic Retinopathy Classification</p>
</div>
""", unsafe_allow_html=True)

# ---------------- DASHBOARD CARDS ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>🤖 AI Model</h3>
        <p>EfficientNetB0</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>📊 Dataset</h3>
        <p>APTOS 2019</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>🔬 Classes</h3>
        <p>5 Disease Categories</p>
    </div>
    """, unsafe_allow_html=True)

# ---------------- SESSION STATE ----------------
if "history" not in st.session_state:
    st.session_state.history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None

# ---------------- IMAGE UPLOAD ----------------
st.markdown("## 📤 Upload Retina Image")

uploaded_file = st.file_uploader(
    "Choose a retinal fundus image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns(2)

    with left:
        st.markdown("### Uploaded Image")
        st.image(image, use_container_width=True)

    with right:
        st.markdown("### AI Analysis")

        if st.button("🔍 Analyze Image", use_container_width=True):
            with st.spinner("Analyzing retinal image..."):
                resized_image = image.resize((224, 224))
                image_array = np.array(resized_image).astype("float32")
                image_array = np.expand_dims(image_array, axis=0)

                prediction = model.predict(image_array, verbose=0)
                predicted_class = int(np.argmax(prediction[0]))
                confidence = float(np.max(prediction[0])) * 100

                result = {
                    "disease": disease_info[predicted_class]["name"],
                    "level": disease_info[predicted_class]["level"],
                    "confidence": confidence,
                    "class": predicted_class,
                    "time": datetime.now().strftime("%d-%m-%Y %H:%M:%S")
                }

                st.session_state.latest_result = result
                st.session_state.history.insert(0, result)

        if st.session_state.latest_result is not None:
            result = st.session_state.latest_result

            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.success("Prediction Result")
            st.subheader(result["disease"])
            st.write("**Severity:**", result["level"])
            st.metric("Model Confidence", f'{result["confidence"]:.2f}%')
            st.markdown('</div>', unsafe_allow_html=True)

            st.caption("Confidence is the model's prediction score, not a measure of diagnostic certainty.")

# ---------------- PREDICTION EXPLANATION ----------------
if st.session_state.latest_result is not None:
    result = st.session_state.latest_result
    info = disease_info[result["class"]]

    st.markdown("---")
    st.markdown("## 📋 Prediction Explanation")
    st.markdown(f"### {info['name']}")
    st.write(f"**Stage:** {info['level']}")
    st.write(info["description"])
    st.info(f"**Recommended next step:** {info['advice']}")

# ---------------- DISEASE SEVERITY CHART ----------------
st.markdown("---")
st.markdown("## 📊 Disease Severity Chart")
st.write("The five classification stages used by the AI model.")

severity_data = pd.DataFrame({
    "Disease Stage": [
        "No DR", "Mild", "Moderate", "Severe", "Proliferative DR"
    ],
    "Stage Level": [1, 2, 3, 4, 5]
})

st.bar_chart(
    severity_data,
    x="Disease Stage",
    y="Stage Level",
    color="#2563eb"
)

st.caption("Stage levels show classification order only, not actual disease percentages or patient risk.")

# ---------------- DISEASE INFORMATION ----------------
st.markdown("---")
st.markdown("## 🩺 Disease Information")
st.write("Learn about the five diabetic retinopathy classification stages.")

for class_id, info in disease_info.items():
    with st.expander(f"Class {class_id} — {info['name']}"):
        st.markdown(f"**Stage:** {info['level']}")
        st.write(info["description"])
        st.write(f"**Recommended next step:** {info['advice']}")

# ---------------- ABOUT THE PROJECT ----------------
st.markdown("---")
st.markdown("## 💡 About the Project")

st.write("""
Retina AI is an educational machine learning project designed to
classify diabetic retinopathy using retinal fundus images.

The system uses the EfficientNetB0 deep learning architecture
to identify five different classification categories.

Users can upload a retinal image and view the model's predicted
category along with educational information about the stages.
""")

about1, about2 = st.columns(2)

with about1:
    st.markdown("""
    <div class="info-card">
        <h3>🎯 Project Objective</h3>
        <p>To demonstrate how deep learning can classify retinal images
        and support educational understanding of diabetic retinopathy.</p>
    </div>
    """, unsafe_allow_html=True)

with about2:
    st.markdown("""
    <div class="info-card">
        <h3>⚙️ Technologies Used</h3>
        <p>Python, TensorFlow, EfficientNetB0, Streamlit,
        NumPy, Pandas and Pillow.</p>
    </div>
    """, unsafe_allow_html=True)

# ---------------- MODEL PERFORMANCE ----------------
st.markdown("---")
st.markdown("## 📈 Model Performance")

p1, p2, p3 = st.columns(3)

with p1:
    st.metric("Validation Accuracy", "70.94%")

with p2:
    st.metric("Validation Images", "733")

with p3:
    st.metric("Image Input Size", "224 × 224")

st.write("**Dataset:** APTOS 2019 Blindness Detection")
st.write("**Model Architecture:** EfficientNetB0")
st.write("**Evaluation:** Validation dataset")

st.caption(
    "The reported accuracy is from the project's validation evaluation. "
    "It does not guarantee performance on new images or clinical accuracy."
)

# ---------------- PREDICTION HISTORY ----------------
st.markdown("---")
st.markdown("## 📜 Prediction History")

if st.session_state.history:
    for item in st.session_state.history:
        with st.container():
            st.markdown(f"""
            <div class="info-card">
                <h3>{item['disease']}</h3>
                <p><b>Severity:</b> {item['level']}</p>
                <p><b>Confidence:</b> {item['confidence']:.2f}%</p>
                <p><b>Date:</b> {item['time']}</p>
            </div>
            """, unsafe_allow_html=True)

    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.session_state.latest_result = None
        st.rerun()
else:
    st.info("No predictions yet. Upload an image to get started.")

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption(
    "Retina AI | Educational Machine Learning Project | "
    "This prototype does not replace professional medical diagnosis."
)
