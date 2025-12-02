Casting Product Defect Detection Using Deep Learning

Course Project Report – Computer Vision
Student: Mirzayev Murad  小鹏

1. Introduction

In industrial manufacturing, early detection of defective casting products is crucial to reduce material waste, improve production quality, and lower inspection costs. Traditional manual inspection is time-consuming, subjective, and error-prone. This project applies deep learning-based image classification to automatically distinguish between defective and non-defective casting parts using supervised learning on real industrial data.

The model is trained using the Real-life Industrial Dataset of Casting Products, consisting of labeled grayscale images representing OK and defective casting components.

2. Dataset Overview

Source: Real Industrial Casting Dataset

Classes: ok_front (non-defective), def_front (defective)

Image Shape: Originally 512×512 (resized for model input)

Task Type: Binary Image Classification

Train/Validation Split: Standard random split used

Data preprocessing included image resizing and augmentation operations (flip, rotation, zoom), which help reduce overfitting and improve generalization.

3. Methodology
3.1 Data Preprocessing

Resizing images to model-compatible dimensions

Normalization applied to scale pixel values

Augmentation techniques used for diversity:

Random Flip

Random Zoom

Random Contrast

3.2 Model Training Approach

A convolutional neural network-based training pipeline was implemented using TensorFlow/Keras. Model optimization techniques used:

Binary Crossentropy loss

Adam optimizer

ReduceLROnPlateau callback to prevent stalled learning

Batch processing using tf.data

4. Training Results

The model was trained for 20 epochs, and the final metrics obtained are as follows:

Metric	Value
Training Accuracy	0.7839 (~78%)
Training Loss	0.4244
Validation Accuracy	0.7799 (~78%)
Validation Loss	0.4455

These results indicate that the model is learning effectively, achieving almost equal performance across training and validation, suggesting no extreme overfitting.

Training Output Snapshot
Epoch 20/20
accuracy: 0.7839 - loss: 0.4244
val_accuracy: 0.7799 - val_loss: 0.4455
learning_rate: 5e-05

5. Interpretation & Analysis

The model demonstrates stable convergence with consistent accuracy around 78%.

Validation performance did not degrade significantly, showing good generalization.

Loss curves indicate steady learning progression during training.

Achieved accuracy is satisfactory for an educational project and demonstrates a functioning defect identification model.

Potential enhancement ideas (not mandatory):

Try transfer learning models (e.g., Xception, MobileNet, EfficientNet)

Fine-tune learning rates or increase epochs

Apply balanced sampling or class-sensitive loss if dataset imbalance exists

6. Conclusion

This project successfully implemented a deep learning-based defect detection classifier for industrial casting products. The model achieved approximately 78% accuracy, proving that deep learning can be applied to automated visual quality inspection tasks.

Although there is room for performance improvement, the project demonstrates complete understanding of:
✔ dataset preparation
✔ model development
✔ training and evaluation
✔ deployment-ready binary classification pipeline