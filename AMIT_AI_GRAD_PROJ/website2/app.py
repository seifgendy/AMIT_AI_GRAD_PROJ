import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

st.set_page_config(page_title="YOLOv8 Detector", layout="centered")

# Title
st.title("🔍 YOLOv8 Object Detection App")

# Load model
@st.cache_resource
def load_model():
    model_path = "D:/AMIT_AI/Grad_Proj/website2/my_model.pt"  # ✅ update this if you change path
    return YOLO(model_path)

model = load_model()

# Upload image
uploaded_file = st.file_uploader("📤 Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Detect button
    if st.button("🧠 Run Detection"):
        with st.spinner("Detecting..."):
            results = model.predict(source=np.array(image), save=False, conf=0.25)
            result_img = results[0].plot()  # Render boxes on image
            st.image(result_img, caption="🔍 Detection Result", use_column_width=True)
