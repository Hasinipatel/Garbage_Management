import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Constants
IMG_SIZE = 128
CLASS_NAMES = ['battery', 'biological', 'cardboard', 'clothes', 'glass', 'metal', 'paper', 'plastic']

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("garbage_classifier_model.h5")

model = load_model()

# Session state for analytics
if "predictions" not in st.session_state:
    st.session_state.predictions = []
    st.session_state.confidences = []

# App title
st.title("Garbage Classifier with Analytics ♻️📊")
st.subheader("Upload a waste image to predict its category and track stats")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    
    # ⚠️ Update based on Streamlit warning
    # The use_column_width parameter has been deprecated and will be removed in a future release.
    # Please utilize the use_container_width parameter instead.
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    # Preprocess
    img_array = np.array(image.resize((IMG_SIZE, IMG_SIZE))) / 255.0
    img_array = img_array.reshape((1, IMG_SIZE, IMG_SIZE, 3))

    # Predict
    prediction = model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(prediction)]
    confidence = np.max(prediction)

    # Store analytics
    st.session_state.predictions.append(predicted_class)
    st.session_state.confidences.append(confidence)
    st.success(f"Prediction: **{predicted_class.capitalize()}** 🧠")
    st.write(f"Confidence: {confidence:.2f}")

# --- Analytics Section ---
st.divider()
st.header("📊 Prediction Analytics")
if st.session_state.predictions:
    # Count per class
    class_counts = {cls: st.session_state.predictions.count(cls) for cls in CLASS_NAMES}
    st.bar_chart(class_counts)

    # Confidence stats
    avg_conf = np.mean(st.session_state.confidences)
    max_conf = np.max(st.session_state.confidences)
    min_conf = np.min(st.session_state.confidences)
    st.metric("Total Predictions", len(st.session_state.predictions))
    st.metric("Average Confidence", f"{avg_conf:.2f}")
    st.metric("Highest Confidence", f"{max_conf:.2f}")
    st.metric("Lowest Confidence", f"{min_conf:.2f}")
    st.markdown("> 🧠 *These insights refresh each time you upload an image.*")
else:
    st.info("Upload some images to see analytics!")

