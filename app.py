
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="AI Plant Disease Detector",
    page_icon="🌿",
    layout="centered"
)

# ----------------------------------
# LOAD AI MODEL
# ----------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
    "plant_disease_detector.keras"
)

model = load_model()

# Load category names
with open("class_names.json", "r") as f:
    class_names = json.load(f)

# ----------------------------------
# WEBSITE DESIGN
# ----------------------------------

st.title("🌿 AI Plant Disease Detector")

st.write(
    "Upload a plant leaf image and let our "
    "AI model predict its category."
)

st.divider()

st.subheader("Upload Your Plant Leaf Image")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

# ----------------------------------
# IMAGE PREDICTION
# ----------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Plant Leaf",
        use_container_width=True
    )

    if st.button("🔍 Detect Disease", type="primary"):

        with st.spinner("AI model is analysing the image..."):

            # Preprocess image
            resized_image = image.resize((160, 160))

            image_array = np.array(
                resized_image,
                dtype=np.float32
            )

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            # Model prediction
            predictions = model.predict(
                image_array,
                verbose=0
            )[0]

            # Get highest prediction
            predicted_index = np.argmax(predictions)

            predicted_class = class_names[predicted_index]

            confidence = predictions[predicted_index] * 100

        # ----------------------------------
        # DISPLAY RESULTS
        # ----------------------------------

        st.divider()

        st.subheader("Detection Results")

        st.write("**Predicted Category:**")
        st.success(predicted_class)

        st.write("**Confidence Score:**")
        st.progress(float(confidence / 100))

        st.write(f"{confidence:.2f}%")

        if "healthy" in predicted_class.lower():

            st.success("Plant Status: HEALTHY 🌱")

        else:

            st.warning("Plant Status: DISEASED")

        # Show top three predictions
        st.subheader("Top 3 Predictions")

        top_indices = np.argsort(predictions)[-3:][::-1]

        for index in top_indices:

            st.write(
                f"{class_names[index]} — "
                f"{predictions[index] * 100:.2f}%"
            )

        st.caption(
            "Note: This is an AI prediction, "
            "not a confirmed plant diagnosis."
        )

else:

    st.info("Please upload a plant leaf image to begin.")

# ----------------------------------
# FOOTER
# ----------------------------------

st.divider()

st.caption(
    "AI Plant Disease Detector | "
    "Developed using Python and TensorFlow"
)
