
import os
import numpy as np
import cv2
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping

# Step 1: Load and Preprocess Synthetic Images from the Stage Classification Folder
def load_images(image_folder):
    images = []
    labels = []
    
    label_mapping = {
        'stage_1': 0,
        'stage_2': 1,
        'stage_3': 2
    }

    for label in os.listdir(image_folder):
        if label in label_mapping:
            label_folder = os.path.join(image_folder, label)
            for file_name in os.listdir(label_folder):
                if file_name.endswith('.png'):
                    img_path = os.path.join(label_folder, file_name)
                    img = cv2.imread(img_path)
                    img = cv2.resize(img, (224, 224))
                    images.append(img)
                    labels.append(label_mapping[label])

    return np.array(images), np.array(labels)

# Load and preprocess images from stage classification folder
stage_classification_folder = r'D:\FINAL PROJECT\VISUAL STUDIO\all_stage_synthetic_image'
images, labels = load_images(stage_classification_folder)

# Normalize the images
images = images.astype('float32') / 255.0

# Split the data for training the CNN model
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=42)

# Step 2: Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Fit the generator to the training data
datagen.fit(X_train)

# Step 3: Create and Train the CNN Model
def create_cnn_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(3, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

cnn_model = create_cnn_model()

# Early stopping callback with patience
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train the model with data augmentation
cnn_model.fit(datagen.flow(X_train, y_train, batch_size=32), 
               epochs=50, 
               validation_data=(X_test, y_test), 
               callbacks=[early_stopping])

# Save the trained model in the recommended Keras format
model_save_path = r'D:\FINAL PROJECT\VISUAL STUDIO\pretrained model\cnn_trained_model(3).keras'
cnn_model.save(model_save_path)

print("Model trained and saved successfully.")



TO CLASSIFY STAGES USING PRE TRAINED MODEL


import os
import numpy as np
import cv2
import pydicom
import tensorflow as tf
from tensorflow.keras.models import load_model

# Step 3: DICOM File Preprocessing
def preprocess_dicom(file_path):
    dicom = pydicom.dcmread(file_path)
    img = dicom.pixel_array
    img = img.astype(np.float32) / np.max(img)
    img = cv2.resize(img, (224, 224))
    img = np.stack((img,)*3, axis=-1)  # Convert grayscale to RGB
    return img

# Step 4: Generate Synthetic Images Using Filters
def apply_filters(input_image, filters):
    synthetic_images = []
    
    for filter_matrix in filters:
        filtered_image = cv2.filter2D(input_image, -1, filter_matrix)
        synthetic_images.append(filtered_image)
    
    return np.array(synthetic_images)

# Define the filters
filters = [
    np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]),  # Sharpen
    np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),  # Edge detection
    np.array([[-1, 0, -1], [0, 4, 0], [-1, 0, -1]]), # Edge enhancement
    np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]]),  # Identity
    np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]]),  # Laplacian of Gaussian
    np.array([[-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1], 
              [-1, -1, 25, -1, -1], [-1, -1, -1, -1, -1], 
              [-1, -1, -1, -1, -1]]),  # Unsharp mask
    np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], 
              [0, 0, 1, 0, 0], [0, 0, 0, 0, 0], 
              [0, 0, 0, 0, 0]]),  # Gaussian blur
    np.array([[-1, -1, -1, -1, -1], [-1, 2, 2, 2, -1], 
              [-1, 2, 8, 2, -1], [-1, 2, 2, 2, -1], 
              [-1, -1, -1, -1, -1]])  # Bilateral filter
]

# Load the pre-trained model
model_load_path = r'D:\FINAL PROJECT\VISUAL STUDIO\pretrained model\cnn_trained_model.h5'
cnn_model = load_model(model_load_path)

# Path to the DICOM file of the lung cancer patient
dicom_file_path = r'D:\FINAL PROJECT\New folder\manifest-1603198545583\NSCLC-Radiomics\LUNG1-008\01-01-2014-StudyID-NA-52421\1.000000-NA-44475\1-004.dcm'
input_image = preprocess_dicom(dicom_file_path)

synthetic_images = apply_filters(input_image, filters)

# Step 5: Use CNN to Classify Synthetic Images and Predict Lung Cancer Stage
predictions = cnn_model.predict(synthetic_images)
predicted_stages = np.argmax(predictions, axis=1)

# Calculate and Display the Most Frequent Stage Prediction and Accuracy
stage_counts = np.bincount(predicted_stages)
predicted_stage = np.argmax(stage_counts)
stage_accuracy = stage_counts[predicted_stage] / len(predicted_stages) * 100

print(f"Predicted Lung Cancer Stage: Stage {predicted_stage + 1}")
print(f"Prediction Confidence (Accuracy): {stage_accuracy:.2f}%")