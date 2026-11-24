# Cat and Dog Image Classifier 

##  Project Overview
This project is a Convolutional Neural Network (CNN) built with **TensorFlow 2.0** and **Keras** to classify images of cats and dogs. It was completed as part of the **freeCodeCamp Machine Learning with Python** certification.

The goal was to build and train a model that could correctly classify images of cats and dogs with an accuracy of at least **63%** (with extra credit for achieving **70%+**).

## Dataset
The dataset consists of images organized into three directories:
* **Train:** 2,000 images (1,000 cats, 1,000 dogs) used to train the model.
* **Validation:** 1,000 images (500 cats, 500 dogs) used to tune the model and prevent overfitting during training.
* **Test:** 50 unlabeled images used for the final evaluation.

## Model Architecture
The model is a Sequential CNN designed to extract features and classify images into two categories (binary classification). The architecture consists of:
1. **Three Convolutional Blocks:**
   * `Conv2D` layers (32, 64, and 128 filters) with ReLU activation to extract features (edges, textures, shapes).
   * `MaxPooling2D` layers after each convolution to reduce spatial dimensions and computational load.
2. **Flatten Layer:** Converts the 2D feature maps into a 1D vector.
3. **Fully Connected Layer:** A `Dense` layer with 512 neurons and ReLU activation.
4. **Output Layer:** A `Dense` layer with 1 neuron and a `Sigmoid` activation function to output a probability (0 = Cat, 1 = Dog).

##  Preventing Overfitting (Data Augmentation)
Since the training dataset is relatively small (2,000 images), the model was prone to overfitting. To solve this, an `ImageDataGenerator` was used with the following random transformations:
* Rotation (40 degrees)
* Width and Height Shifts (20%)
* Shear and Zoom (20%)
* Horizontal Flips

This artificially expanded the dataset and forced the model to generalize better, resulting in a much higher validation accuracy.

## Training Details
* **Optimizer:** Adam
* **Loss Function:** Binary Crossentropy
* **Batch Size:** 128
* **Epochs:** 15

##  How to Run the Notebook
1. Open the `.ipynb` notebook in **Google Colab**.
2. Run the cells sequentially from top to bottom.
3. Ensure you have a GPU enabled in Colab (`Runtime` -> `Change runtime type` -> `T4 GPU`) to speed up the training process.
4. The dataset will automatically download via `wget` in Cell 2.


## Google Colab Link

https://colab.research.google.com/drive/1c3npY9ZlD_T5ilzkGSFv5kPtS5qcYeTs
---
*Created as part of the freeCodeCamp Machine Learning Certification.*
