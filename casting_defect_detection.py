import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.applications import Xception
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import matplotlib.pyplot as plt
import os

# -------------------------------
# CONFIG
# -------------------------------
dataset_path = "./data/casting_512x512/"
img_height, img_width = 299, 299
batch_size = 32
epochs = 20  # For testing fast, increase later
seed = 42

# -------------------------------
# DATA GENERATOR
# -------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
)

train_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    subset='training',
    seed=seed
)

val_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='binary',
    subset='validation',
    seed=seed
)

# -------------------------------
# CUSTOM CNN
# -------------------------------
custom_cnn = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(img_height,img_width,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

custom_cnn.compile(optimizer=Adam(1e-4),
                   loss='binary_crossentropy',
                   metrics=['accuracy'])

# Callbacks
callbacks = [
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1),
    EarlyStopping(monitor='val_loss', patience=5, verbose=1, restore_best_weights=True)
]

# Train Custom CNN
history_cnn = custom_cnn.fit(
    train_generator,
    validation_data=val_generator,
    epochs=epochs,
    callbacks=callbacks
)

# Save Custom CNN
custom_cnn.save("custom_cnn_model.h5")

# Plot CNN training
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history_cnn.history['accuracy'], label='train_acc')
plt.plot(history_cnn.history['val_accuracy'], label='val_acc')
plt.legend(); plt.title('Custom CNN Accuracy')
plt.subplot(1,2,2)
plt.plot(history_cnn.history['loss'], label='train_loss')
plt.plot(history_cnn.history['val_loss'], label='val_loss')
plt.legend(); plt.title('Custom CNN Loss')
plt.show()

# -------------------------------
# TRANSFER LEARNING: XCEPTION
# -------------------------------
base_model = Xception(weights='imagenet', include_top=False, input_shape=(img_height,img_width,3))
x = base_model.output
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(1, activation='sigmoid')(x)
xception_model = Model(inputs=base_model.input, outputs=predictions)

# Freeze base model layers
for layer in base_model.layers:
    layer.trainable = False

xception_model.compile(optimizer=Adam(1e-4),
                       loss='binary_crossentropy',
                       metrics=['accuracy'])

# Train Transfer Learning model
history_xcep = xception_model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=epochs,
    callbacks=callbacks
)

# Save Xception model
xception_model.save("xception_transfer_model.h5")

# Plot Xception training
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history_xcep.history['accuracy'], label='train_acc')
plt.plot(history_xcep.history['val_accuracy'], label='val_acc')
plt.legend(); plt.title('Xception Accuracy')
plt.subplot(1,2,2)
plt.plot(history_xcep.history['loss'], label='train_loss')
plt.plot(history_xcep.history['val_loss'], label='val_loss')
plt.legend(); plt.title('Xception Loss')
plt.show()
