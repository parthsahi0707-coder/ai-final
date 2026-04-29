import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.title("Ants vs Bees Detector")
st.write("Upload an image of an ant or a bee to identify it.")

# Model load kar rahe hain[cite: 1]
model = tf.keras.models.load_model('insect_model.keras')

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='Uploaded Image', use_column_width=True)
    
    # Preprocessing[cite: 1]
    img = img.resize((160, 160))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Prediction[cite: 1]
    prediction = model.predict(img_array)
    class_names = ['ants', 'bees']
    result = class_names[np.argmax(prediction)]
    
    st.success(f"Result: {result.upper()}")
