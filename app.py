import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

from PIL import Image
from datetime import datetime


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide"
)


# ============================================================
# 2. CONSTANTS
# ============================================================

MODEL_DIR = "models"

FOUR_CLASS_MODEL_PATH = os.path.join(
    MODEL_DIR, "mobilenetv2_four_class.keras"
)

EYE_MODEL_PATH = os.path.join(
    MODEL_DIR, "eye_state_classifier.keras"
)

MOUTH_MODEL_PATH = os.path.join(
    MODEL_DIR, "mouth_state_classifier.keras"
)

FOUR_CLASS_NAMES = [
    "Closed",
    "Open",
    "no_yawn",
    "yawn"
]

EYE_CLASS_NAMES = [
    "Closed",
    "Open"
]

MOUTH_CLASS_NAMES = [
    "no_yawn",
    "yawn"
]

FATIGUE_LABELS = {
    0: "Alert",
    1: "Mild Fatigue",
    2: "Severe Fatigue"
}

FATIGUE_COLORS = {
    "Alert": "#16A34A",
    "Mild Fatigue": "#EAB308",
    "Severe Fatigue": "#DC2626"
}


# ============================================================
# 3. SESSION STATE INITIALIZATION
# ============================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# ============================================================
# 4. LOAD TRAINED MODELS
# ============================================================

@st.cache_resource
def load_models():

    required_files = [
        FOUR_CLASS_MODEL_PATH,
        EYE_MODEL_PATH,
        MOUTH_MODEL_PATH
    ]

    for path in required_files:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model file not found: {path}"
            )

    four_class_model = tf.keras.models.load_model(
        FOUR_CLASS_MODEL_PATH
    )

    eye_model = tf.keras.models.load_model(
        EYE_MODEL_PATH
    )

    mouth_model = tf.keras.models.load_model(
        MOUTH_MODEL_PATH
    )

    return (
        four_class_model,
        eye_model,
        mouth_model
    )


try:

    (
        four_class_model,
        eye_model,
        mouth_model
    ) = load_models()

    models_loaded = True

except Exception as e:

    models_loaded = False

    st.error(
        f"Unable to load trained models: {e}"
    )


# ============================================================
# 5. IMAGE PREPROCESSING
# ============================================================

def preprocess_four_class(image):

    image = image.convert("RGB")

    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Four-class model was trained with 0-1 inputs.
    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


def preprocess_binary(image):

    image = image.convert("RGB")

    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Eye and mouth models contain their own
    # Rescaling(1./127.5, offset=-1) layer.
    # Therefore, supply raw 0-255 pixel values.

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ============================================================
# 6. PREDICTION FUNCTION
# ============================================================

def get_prediction(model, image_array, class_names):

    predictions = model.predict(
        image_array,
        verbose=0
    )

    predicted_index = int(
        np.argmax(predictions[0])
    )

    confidence = float(
        predictions[0][predicted_index]
    )

    predicted_label = class_names[predicted_index]

    return predicted_label, confidence


# ============================================================
# 7. FATIGUE DECISION FUSION
# ============================================================

def determine_fatigue(eye_state, mouth_state):

    # Closed eyes indicate severe fatigue.
    if eye_state == "Closed":

        return 2

    # Yawning indicates mild fatigue.
    elif mouth_state == "yawn":

        return 1

    # Open eyes and no yawning indicate alertness.
    else:

        return 0

# ============================================================
# HEADER
# ============================================================

with st.container():

    st.markdown(
        """
        <style>
        .main-header {
            background: linear-gradient(120deg, #172554, #1E40AF);
            padding: 35px 20px;
            border-radius: 15px;
            text-align: center;
            margin-bottom: 30px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.title("Driver Drowsiness Detection System")

    st.subheader(
        "Deep Learning-Based Driver Fatigue Monitoring"
    )

    st.write(
        "Intelligent fatigue assessment using eye closure "
        "and yawning analysis."
    )

    st.divider()

# ============================================================
# 9. DASHBOARD OVERVIEW
# ============================================================

st.header("📊 Dashboard Overview")

st.write(
    """
    Welcome to the Driver Drowsiness Detection System.
    This application uses three trained deep learning models
    to analyze driver images and identify possible signs of fatigue.
    """
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Trained Models", "3")

with col2:
    st.metric("Four-Class Accuracy", "88.05%")

with col3:
    st.metric("Eye Classifier", "99.08%")

with col4:
    st.metric("Mouth Classifier", "95.85%")


st.divider()


# ============================================================
# 10. DATASET INFORMATION
# ============================================================

st.subheader("📁 Dataset Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Images", "2,900")

with col2:
    st.metric("Training Images", "2,030")

with col3:
    st.metric("Testing Images", "435")


st.divider()


# ============================================================
# 11. FATIGUE CLASSIFICATION
# ============================================================

st.subheader("🚦 Understanding Fatigue Levels")

col1, col2, col3 = st.columns(3)

with col1:

    st.success("🟢 ALERT")

    st.subheader("Level 0")

    st.write(
        "Open eyes and no yawning detected."
    )

with col2:

    st.warning("🟡 MILD FATIGUE")

    st.subheader("Level 1")

    st.write(
        "Yawning detected. Possible fatigue signs."
    )

with col3:

    st.error("🔴 SEVERE FATIGUE")

    st.subheader("Level 2")

    st.write(
        "Closed eyes detected. Immediate attention required."
    )


st.divider()


# ============================================================
# 12. MODEL ARCHITECTURE
# ============================================================

st.subheader("🧠 Model Architecture")

col1, col2 = st.columns(2)

with col1:

    st.markdown("### Three MobileNetV2-Based Classifiers")

    st.markdown(
        """
        **1. Four-Class Classifier**
        - Closed
        - Open
        - no_yawn
        - yawn

        **2. Eye State Classifier**
        - Closed
        - Open

        **3. Mouth State Classifier**
        - no_yawn
        - yawn
        """
    )

st.divider()


# ============================================================
# 13. DRIVER ANALYSIS
# ============================================================

st.header("🔍 Driver Analysis")

st.write(
    """
    Upload a driver's facial image to analyze eye state,
    mouth state and possible fatigue indicators.
    """
)

uploaded_file = st.file_uploader(
    "Choose a driver's image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 2])

    with col1:

        st.image(
            image,
            caption="Uploaded Driver Image",
            use_container_width=True
        )

    with col2:

        st.subheader("Image Ready for Analysis")

        st.write(
            "Your image has been uploaded successfully. "
            "Click the button below to run the trained models."
        )

        st.info(
            "The system analyzes a single uploaded image. "
            "It does not currently monitor a live video stream."
        )

    if st.button(
        "🔎 Analyze Driver",
        use_container_width=True,
        type="primary"
    ):

        if not models_loaded:

            st.error(
                "Models are not available. "
                "Please check the models folder."
            )

        else:

            with st.spinner(
                "Analyzing image using deep learning models..."
            ):

                four_class_input = preprocess_four_class(image)

                binary_input = preprocess_binary(image)

                four_class_prediction, four_class_confidence = (
                    get_prediction(
                        four_class_model,
                        four_class_input,
                        FOUR_CLASS_NAMES
                    )
                )

                eye_prediction, eye_confidence = (
                    get_prediction(
                        eye_model,
                        binary_input,
                        EYE_CLASS_NAMES
                    )
                )

                mouth_prediction, mouth_confidence = (
                    get_prediction(
                        mouth_model,
                        binary_input,
                        MOUTH_CLASS_NAMES
                    )
                )

                fatigue_level = determine_fatigue(
                    eye_prediction,
                    mouth_prediction
                )

                fatigue_status = FATIGUE_LABELS[
                    fatigue_level
                ]

                timestamp = datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                )

                st.success(
                    "Image analysis completed successfully!"
                )

            # ---------------------------------------------
            # DISPLAY MODEL PREDICTIONS
            # ---------------------------------------------

            st.subheader("🤖 AI Model Predictions")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.markdown("#### Four-Class Prediction")

                st.title(four_class_prediction)

                st.caption(
                    f"Confidence: {four_class_confidence:.2%}"
                )

            with col2:

                st.markdown("#### Eye State")

                st.title(eye_prediction)

                st.caption(
                    f"Confidence: {eye_confidence:.2%}"
                )

            with col3:

                st.markdown("#### Mouth State")

                st.title(mouth_prediction)

                st.caption(
                    f"Confidence: {mouth_confidence:.2%}"
                )


            st.divider()


            # ---------------------------------------------
            # MODEL CONSISTENCY CHECK
            # ---------------------------------------------

            four_class_eye = (
                "Closed"
                if four_class_prediction == "Closed"
                else "Open"
                if four_class_prediction == "Open"
                else None
            )

            four_class_mouth = (
                "yawn"
                if four_class_prediction == "yawn"
                else "no_yawn"
                if four_class_prediction == "no_yawn"
                else None
            )

            if (
                four_class_eye is not None
                and four_class_eye != eye_prediction
            ):

                st.warning(
                    "The four-class model and eye classifier "
                    "disagree about the eye state. "
                    "Please interpret this result cautiously."
                )

            if (
                four_class_mouth is not None
                and four_class_mouth != mouth_prediction
            ):

                st.warning(
                    "The four-class model and mouth classifier "
                    "disagree about the mouth state. "
                    "Please interpret this result cautiously."
                )


            # ---------------------------------------------
            # FATIGUE ASSESSMENT
            # ---------------------------------------------

            st.subheader("🚦 Driver Fatigue Assessment")

            if fatigue_level == 0:

                st.success(
                    "🟢 ALERT — No immediate fatigue indicators detected."
                )

                st.write(
                    "The eye classifier detected open eyes, "
                    "and the mouth classifier detected no yawning."
                )

            elif fatigue_level == 1:

                st.warning(
                    "🟡 MILD FATIGUE — Yawning detected."
                )

                st.write(
                    "Possible fatigue detected. "
                    "Consider taking a break."
                )

            else:

                st.error(
                    "🔴 SEVERE FATIGUE — Closed eyes detected."
                )

                st.write(
                    "Closed eyes may indicate serious fatigue. "
                    "Stop driving safely and rest."
                )

            st.metric(
                "Fatigue Level",
                fatigue_level
            )


            # ---------------------------------------------
            # SAVE PREDICTION HISTORY
            # ---------------------------------------------

            prediction_record = {

                "Date & Time": timestamp,

                "Four-Class Prediction": four_class_prediction,

                "Eye State": eye_prediction,

                "Mouth State": mouth_prediction,

                "Fatigue Level": fatigue_level,

                "Fatigue Status": fatigue_status,

                "Four-Class Confidence (%)": round(
                    four_class_confidence * 100, 2
                ),

                "Eye Confidence (%)": round(
                    eye_confidence * 100, 2
                ),

                "Mouth Confidence (%)": round(
                    mouth_confidence * 100, 2
                )
            }

            st.session_state.prediction_history.append(
                prediction_record
            )

            st.success(
                "✅ Prediction saved successfully!"
            )


st.divider()


# ============================================================
# 14. MODEL PERFORMANCE
# ============================================================

st.header("📈 Model Performance")

st.write(
    """
    The following results were obtained during evaluation
    using the independent test dataset.
    """
)

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Four-Class MobileNetV2",
        "88.05%"
    )

with col2:

    st.metric(
        "Eye State Classifier",
        "99.08%"
    )

with col3:

    st.metric(
        "Mouth State Classifier",
        "95.85%"
    )


# ============================================================
# 15. HORIZONTAL ACCURACY COMPARISON
# ============================================================

st.subheader("Model Accuracy Comparison")

model_names = [
    "Eye State Classifier",
    "Mouth State Classifier",
    "Four-Class MobileNetV2"
]

accuracies = [
    99.08,
    95.85,
    88.05
]

fig, ax = plt.subplots(figsize=(10, 4))

bars = ax.barh(
    model_names,
    accuracies
)

ax.set_xlim(0, 105)

ax.set_xlabel("Test Accuracy (%)")

ax.set_title(
    "Comparison of Model Test Accuracy"
)

ax.grid(
    axis="x",
    alpha=0.3
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=5
)

plt.tight_layout()

st.pyplot(
    fig,
    use_container_width=True
)

plt.close(fig)

st.caption(
    "Accuracy values represent the recorded independent test-set results."
)


st.divider()


# ============================================================
# 16. STEP 10 - FATIGUE PROGRESSION CURVE
# ============================================================

st.header("🚗 Driver Fatigue Progression Curve")

st.write(
    """
    This graph illustrates how the average fatigue score
    changes across simulated driving-session intervals.
    """
)

# Original Step 10 values from the completed project.

minutes = list(range(1, 16))

average_fatigue = [
    0.833333,
    0.733333,
    0.800000,
    0.900000,
    0.533333,
    0.566667,
    0.600000,
    0.533333,
    0.333333,
    0.700000,
    0.666667,
    0.500000,
    0.866667,
    0.500000,
    0.933333
]

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    minutes,
    average_fatigue,
    marker="o",
    linewidth=2,
    markersize=7,
    label="Average Fatigue Level"
)

ax.axhline(
    y=0.5,
    linestyle="--",
    label="Mild Fatigue Threshold"
)

ax.axhline(
    y=1.5,
    linestyle="--",
    label="Severe Fatigue Threshold"
)

ax.set_xticks(minutes)

ax.set_yticks([
    0,
    0.5,
    1,
    1.5,
    2
])

ax.set_ylim(0, 2)

ax.set_xlabel(
    "Driving Session Time (Minutes)"
)

ax.set_ylabel(
    "Average Fatigue Level"
)

ax.set_title(
    "Driver Fatigue Progression Curve"
)

ax.grid(
    True,
    alpha=0.3
)

ax.legend()

plt.tight_layout()

st.pyplot(
    fig,
    use_container_width=True
)

plt.close(fig)


# ============================================================
# 17. GRAPH EXPLANATION
# ============================================================

st.subheader("Understanding the Graph")

col1, col2 = st.columns(2)

with col1:

    st.info(
        """
        **Fatigue Score**

        - 0 represents Alert.
        - 1 represents Mild Fatigue.
        - 2 represents Severe Fatigue.

        Higher values indicate a higher predicted fatigue level.
        """
    )

with col2:

    st.info(
        """
        **Thresholds**

        - Below 0.5: Alert region.
        - 0.5 to below 1.5: Mild Fatigue region.
        - 1.5 to 2: Severe Fatigue region.

        These are heuristic thresholds used for interpreting
        the average score.
        """
    )


st.warning(
    """
    Research limitation: This progression curve is based on
    a simulated sequence of shuffled test images. The dataset
    does not contain chronological driving video. Therefore,
    the graph demonstrates the fatigue analysis method and
    should not be interpreted as actual time-based driver
    fatigue progression.
    """
)


st.divider()


# ============================================================
# 18. PREDICTION HISTORY
# ============================================================

st.header("📋 Prediction History")

st.write(
    """
    Review previously analyzed images and their corresponding
    fatigue assessments.
    """
)

history = st.session_state.prediction_history

if history:

    history_df = pd.DataFrame(history)

    st.metric(
        "Total Predictions",
        len(history_df)
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    # CSV DOWNLOAD

    csv_data = history_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Prediction History (CSV)",
        data=csv_data,
        file_name="driver_fatigue_prediction_history.csv",
        mime="text/csv"
    )

    # CLEAR HISTORY

    if st.button(
        "🗑️ Clear Prediction History"
    ):

        st.session_state.prediction_history = []

        st.rerun()

else:

    st.info(
        "No predictions available yet. "
        "Analyze an image first."
    )


st.divider()


