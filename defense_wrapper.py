import os
import io
import numpy as np
from PIL import Image, ImageFilter
import tensorflow as tf

def load_model_safe(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found at: {path}")
    try:
        model = tf.keras.models.load_model(path)
    except Exception as e:
        raise RuntimeError(f"Error loading model: {e}")
    return model

def jpeg_defense(img_array, quality=75):
    img = Image.fromarray((img_array * 255).astype('uint8'))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality, optimize=True)
    buf.seek(0)
    img2 = Image.open(buf).convert('RGB')
    return np.array(img2).astype('float32') / 255.0

def median_defense(img_array, size=3):
    img = Image.fromarray((img_array * 255).astype('uint8'))
    img = img.filter(ImageFilter.MedianFilter(size=size))
    return np.array(img).astype('float32') / 255.0

def gaussian_defense(img_array, radius=0.8):
    img = Image.fromarray((img_array * 255).astype('uint8'))
    img = img.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.array(img).astype('float32') / 255.0

def bitdepth_defense(img_array, bits=6):
    levels = 2 ** bits
    arr = np.floor(img_array * 255.0 / (256 / levels)) * (256 / levels) / 255.0
    return arr.astype('float32')

def ensemble_defense_predict(img_batch, model):
    d1 = img_batch
    d2 = np.stack([jpeg_defense(x) for x in img_batch])
    d3 = np.stack([median_defense(x) for x in img_batch])
    d4 = np.stack([gaussian_defense(x) for x in img_batch])
    d5 = np.stack([bitdepth_defense(x) for x in img_batch])
    p1 = model.predict(d1, verbose=0)
    p2 = model.predict(d2, verbose=0)
    p3 = model.predict(d3, verbose=0)
    p4 = model.predict(d4, verbose=0)
    p5 = model.predict(d5, verbose=0)
    preds = np.concatenate([p1, p2, p3, p4, p5], axis=1)
    mean = np.mean(preds, axis=1)
    flags = (preds > 0.5).astype(int)
    return mean, flags, preds

def make_dummy_model(input_shape=(299,299,3)):
    inp = tf.keras.layers.Input(shape=input_shape)
    x = tf.keras.layers.GlobalAveragePooling2D()(inp)
    x = tf.keras.layers.Dense(32, activation='relu')(x)
    out = tf.keras.layers.Dense(1, activation='sigmoid')(x)
    m = tf.keras.models.Model(inp, out)
    m.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return m
