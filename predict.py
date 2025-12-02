import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import sys

# -----------------------
# CONFIG
# -----------------------
model_path = "xception_transfer_model.h5"  # or custom_cnn_model.h5

# Load model
model = load_model(model_path)

# Load image from command line
img_path = sys.argv[1]  # python predict.py path/to/image.jpg

img = image.load_img(img_path, target_size=(299,299))
img_array = image.img_to_array(img)/255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
pred = model.predict(img_array)
if pred[0][0] > 0.5:
    print("Prediction: Defective")
else:
    print("Prediction: OK")
