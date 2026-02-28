import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from PIL import Image


def load_model():
    model = MobileNetV2(weights='imagenet')
    return model

# Using an image from main, this function converts it to a NumPy array, resizes it to 224x224 pixels (which MobileNetV2 wants), preprocesses it using the function from MobileNetV2, 
# and adds an extra dimension to make it compatible the model. The preprocessed image is then returned for classification.
def preprocess_image(image):
    img = np.array(image)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img

# This function uses the model and pre-processed image to make a prediction. Once it does, decoded_predictions converts the raw output into readable labels displayed in the app.
def classify_image(model, image):
    try:
        preprocessed_image = preprocess_image(image)
        predictions = model.predict(preprocessed_image)
        decoded_predictions = decode_predictions(predictions, top=4)[0] # Converts the predictions from MobileNetV2 into readable labels. Top 4 predictions are returned.
        return decoded_predictions
    except Exception as e:
        st.error(f"Error during image classification: {str(e)}")
        return None
    
# Sets up the Streamlit app, and defines the file uploader and a button to start the classification process. When clicked, it processes the uploaded image and shows the top 4 predictions in a user-friendly format.
def main():
    st.set_page_config(page_title="Evan's AI Image Classifier", page_icon="📸", layout="centered")
    st.title("Evan's AI Image Classifier")
    st.write("Upload an image to for the AI to classify!")

    @st.cache_resource
    def load_cached_model():
        return load_model()
    
    model = load_cached_model()

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = st.image(uploaded_file, caption='Uploaded Image', use_container_width=True)
        btn = st.button("Classify Image")
        if btn:
            with st.spinner('Inspecting image...'):
                image = Image.open(uploaded_file)
                predictions = classify_image(model, image)

                if predictions:
                    st.subheader("Predictions:")
                    for _, label, score, in predictions:
                        st.write(f"**{label}**: {score:.2%}")

if __name__ == "__main__":    
    main()