import os
import numpy as np
from defense_wrapper import load_model_safe, secure_predict_single
import tensorflow as tf

MODEL_PATH = "custom_cnn_model.h5"

def build_dummy_model(input_shape=(299,299,3)):
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.GlobalAveragePooling2D()(tf.keras.layers.Conv2D(8, 3, activation="relu")(inputs))
    x = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs=inputs, outputs=x)
    model.compile(optimizer="adam", loss="binary_crossentropy")
    return model

def load_model_or_dummy(path):
    try:
        model = load_model_safe(path)
        print("Model loaded from disk.")
    except FileNotFoundError as e:
        print(e)
        print("Using dummy model for testing.")
        model = build_dummy_model()
    except RuntimeError as e:
        print(e)
        print("Using dummy model for testing.")
        model = build_dummy_model()
    return model

if __name__ == "__main__":
    model = load_model_or_dummy(MODEL_PATH)

    # Small smoke test: create a random image and run secure_predict_single
    test_img = np.random.rand(299,299,3).astype(np.float32)
    mean_pred, suspicious, preds_stack = secure_predict_single(test_img, model, voting_threshold=0.2)
    print("Mean prediction:", mean_pred)
    print("Suspicious flag:", suspicious)
    print("Preds from transforms shape:", preds_stack.shape)
    print("If you have quick_attack.py, replace the prediction calls with secure_predict_single to evaluate defenses.")
