import streamlit as st

# -------------------------
# Page config (MUST BE FIRST)
# -------------------------
st.set_page_config(
    page_title="Waste Classification",
    page_icon="♻️",
    layout="centered"
)

import tensorflow as tf
import numpy as np
from PIL import Image

# -------------------------
# Configuration
# -------------------------
IMG_SIZE = (96, 96)
MODEL_PATH = "waste_classifier_final.keras"
LOGO_PATH = "recycle_logo.png"

# Short class codes from model
class_names = ['N', 'O', 'R']

# Human-readable labels
class_labels = {
    'N': 'Non-Recyclable / Hazardous',
    'O': 'Organic Waste',
    'R': 'Recyclable Waste'
}

# -------------------------
# Load model once
# -------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# -------------------------
# Styling
# -------------------------
st.markdown("""
<style>
h1 { color: #2e7d32; text-align: center; }

.result-box {
    padding: 22px;
    border-radius: 14px;
    font-size: 20px;
    text-align: center;
    margin-top: 20px;
    font-weight: bold;
}

.N { background-color: #f8bbd0; color: #880e4f; }
.O { background-color: #fff9c4; color: #f57f17; }
.R { background-color: #c8e6c9; color: #1b5e20; }
</style>
""", unsafe_allow_html=True)

# -------------------------
# Header
# -------------------------
st.markdown("## ♻️ Waste Classification App")
st.caption("AI-powered waste sorting for a cleaner environment 🌱")

try:
    st.image(Image.open(LOGO_PATH), width=120)
except:
    pass

st.divider()

# -------------------------
# Sidebar
# -------------------------
st.sidebar.header("Input Method")
input_method = st.sidebar.radio(
    "Choose input type:",
    ["Upload Image", "Use Camera"]
)

st.sidebar.markdown("### Instructions")
st.sidebar.write("Upload or capture an image of waste and click **Predict**.")

# -------------------------
# Image input
# -------------------------
image = None

if input_method == "Upload Image":
    uploaded_file = st.file_uploader(
        "📂 Upload a waste image",
        type=["jpg", "jpeg", "png"]
    )
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)

elif input_method == "Use Camera":
    camera_file = st.camera_input("📸 Capture image")
    if camera_file is not None:
        image = Image.open(camera_file)
        st.image(image, caption="Captured Image", use_column_width=True)

# -------------------------
# Preprocessing
# -------------------------
def preprocess_image(image):
    image = image.resize(IMG_SIZE)
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# -------------------------
# Prediction
# -------------------------
if image is not None and st.button("🔍 Predict"):
    input_tensor = preprocess_image(image)
    predictions = model.predict(input_tensor)[0]

    class_idx = np.argmax(predictions)
    confidence = predictions[class_idx]

    short_class = class_names[class_idx]
    full_label = class_labels[short_class]

    st.markdown(
        f"""
        <div class="result-box {short_class}">
            🗑️ <br>
            {full_label} <br><br>
            Confidence: {confidence*100:.2f}%
        </div>
        """,
        unsafe_allow_html=True
    )

    st.balloons()
