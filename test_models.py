import tensorflow as tf
import os

MODEL_PATHS = {
    "Four-Class MobileNetV2": "models/mobilenetv2_four_class.keras",
    "Eye State Classifier": "models/eye_state_classifier.keras",
    "Mouth State Classifier": "models/mouth_state_classifier.keras"
}

print("DRIVER DROWSINESS DETECTION")
print("=" * 45)

for model_name, model_path in MODEL_PATHS.items():

    print(f"\nLoading: {model_name}")

    if os.path.exists(model_path):

        model = tf.keras.models.load_model(model_path)

        print("Status: Successfully Loaded")
        print("Input Shape:", model.input_shape)
        print("Output Shape:", model.output_shape)
        print("Parameters:", model.count_params())

    else:
        print("ERROR: Model file not found!")

print("\nModel verification completed.")