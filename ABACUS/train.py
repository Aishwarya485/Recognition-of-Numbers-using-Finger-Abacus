import csv
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split, KFold
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

# Configuration
RANDOM_SEED = 42
dataset = 'model/keypoint_classifier/keypoint.csv'
model_save_path = 'model/keypoint_classifier/keypoint_classifier.keras'
tflite_save_path = 'model/keypoint_classifier/keypoint_classifier.tflite'
NUM_CLASSES = 10  # Gestures 0-2 for now
NUM_LANDMARKS = 21
DIMENSION = 2  # x, y coordinates

# Load data
X_dataset = np.loadtxt(dataset, delimiter=',', dtype='float32', 
                      usecols=list(range(1, (NUM_LANDMARKS * DIMENSION) + 1)))
y_dataset = np.loadtxt(dataset, delimiter=',', dtype='int32', usecols=(0))

# Check dataset size and warn if too small
if len(X_dataset) < 100:
    print(f"WARNING: Dataset size is {len(X_dataset)}. For reliable training, collect at least 100 samples per class (total {100 * NUM_CLASSES}).")

# Reshape data for CNN (treat landmarks as a 2D grid: 21 landmarks x 2 coordinates)
X_dataset = X_dataset.reshape(-1, NUM_LANDMARKS, DIMENSION, 1)  # Shape: (samples, 21, 2, 1)

# Visualize a few samples to inspect data diversity
def plot_keypoints(X, y, num_samples=3):
    plt.figure(figsize=(15, 5))
    for i in range(min(num_samples, len(X))):
        plt.subplot(1, num_samples, i + 1)
        keypoints = X[i].reshape(NUM_LANDMARKS, DIMENSION)  # Reshape to (21, 2)
        plt.scatter(keypoints[:, 0], keypoints[:, 1], c='b', s=50)
        plt.title(f"Sample {i+1} (Label: {y[i]})")
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.grid(True)
    plt.tight_layout()
    plt.savefig('keypoints_samples.png')
    plt.close()
    print("Keypoint visualization saved as 'keypoints_samples.png'. Check for diversity in the data.")

plot_keypoints(X_dataset, y_dataset)

# Define a small CNN model
def create_model():
    model = tf.keras.models.Sequential([
        tf.keras.layers.Input(shape=(NUM_LANDMARKS, DIMENSION, 1)),
        tf.keras.layers.Conv2D(16, (3, 2), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D((2, 1)),
        tf.keras.layers.Conv2D(32, (3, 2), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D((2, 1)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    return model

# Data augmentation (add noise to landmarks)
def augment_landmarks(X):
    noise = np.random.normal(0, 0.01, X.shape)  # Small noise to simulate variations
    return X + noise

# K-Fold Cross-Validation
kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
fold_accuracies = []
fold_val_accuracies = []
fold_histories = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_dataset)):
    print(f"\nTraining Fold {fold + 1}/5")
    
    # Split data
    X_train, X_val = X_dataset[train_idx], X_dataset[val_idx]
    y_train, y_val = y_dataset[train_idx], y_dataset[val_idx]
    
    # Print shapes to verify split
    print(f"Training set size: {len(X_train)} samples")
    print(f"Validation set size: {len(X_val)} samples")
    
    # Check for overlap (basic check by comparing a few samples)
    print("Checking for data leakage...")
    overlap_found = False
    for i in range(min(3, len(X_val))):  # Compare first 3 validation samples
        val_sample = X_val[i].flatten()
        for j in range(len(X_train)):
            train_sample = X_train[j].flatten()
            if np.array_equal(val_sample, train_sample):
                overlap_found = True
                print(f"WARNING: Overlap detected between validation sample {i} and training sample {j}!")
                break
        if overlap_found:
            break
    if not overlap_found:
        print("No obvious overlap detected between training and validation sets.")

    # Apply augmentation to training data
    X_train_augmented = augment_landmarks(X_train)

    # Create and compile a new model for each fold
    model = create_model()
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    cp_callback = tf.keras.callbacks.ModelCheckpoint(
        model_save_path, verbose=1, save_weights_only=False)
    es_callback = tf.keras.callbacks.EarlyStopping(patience=20, verbose=1)

    # Train model
    history = model.fit(
        X_train_augmented,
        y_train,
        epochs=20,
        batch_size=32,
        validation_data=(X_val, y_val),
        callbacks=[cp_callback, es_callback]
    )

    # Store history for later plotting
    fold_histories.append(history.history)

    # Evaluate on validation set
    val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"Fold {fold + 1} Validation Accuracy: {val_accuracy:.4f}")
    fold_val_accuracies.append(val_accuracy)

# Average performance across folds
print(f"\nCross-Validation Results:")
print(f"Average Validation Accuracy: {np.mean(fold_val_accuracies):.4f} (+/- {np.std(fold_val_accuracies):.4f})")

# Train a final model on the full dataset
X_train_final = X_dataset
y_train_final = y_dataset
X_train_final_augmented = augment_landmarks(X_train_final)

model = create_model()
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train_final_augmented,
    y_train_final,
    epochs=100,
    batch_size=32,
    callbacks=[cp_callback, es_callback]
)

# Load trained model
model = tf.keras.models.load_model(model_save_path)

# Test inference on a single sample
# Split the dataset again for evaluation
X_train, X_test, y_train, y_test = train_test_split(X_dataset, y_dataset, train_size=0.8, test_size=0.2, random_state=RANDOM_SEED)
predict_result = model.predict(np.array([X_test[0]]))
print(f"Predicted probabilities: {np.squeeze(predict_result)}")
print(f"Predicted class: {np.argmax(np.squeeze(predict_result))}")

# Plot training graphs (average across folds)
sns.set_style('whitegrid')
plt.style.use('seaborn-v0_8-dark')

def plot_training_history(histories):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Compute average metrics across folds
    epochs = range(len(histories[0]['accuracy']))
    avg_train_acc = np.mean([h['accuracy'] for h in histories], axis=0)
    avg_val_acc = np.mean([h['val_accuracy'] for h in histories], axis=0)
    avg_train_loss = np.mean([h['loss'] for h in histories], axis=0)
    avg_val_loss = np.mean([h['val_loss'] for h in histories], axis=0)

    # Accuracy plot
    ax1.plot(epochs, avg_train_acc, 'o-', label='Training Accuracy', color='tab:blue', markersize=6)
    ax1.plot(epochs, avg_val_acc, 'o-', label='Validation Accuracy', color='tab:orange', markersize=6)
    ax1.set_title('Model Accuracy (Cross-Validation)', fontsize=16)
    ax1.set_xlabel('Epoch', fontsize=14)
    ax1.set_ylabel('Accuracy', fontsize=14)
    ax1.legend(fontsize=12)
    
    # Loss plot
    ax2.plot(epochs, avg_train_loss, 'o-', label='Training Loss', color='tab:blue', markersize=6)
    ax2.plot(epochs, avg_val_loss, 'o-', label='Validation Loss', color='tab:orange', markersize=6)
    ax2.set_title('Model Loss (Cross-Validation)', fontsize=16)
    ax2.set_xlabel('Epoch', fontsize=14)
    ax2.set_ylabel('Loss', fontsize=14)
    ax2.legend(fontsize=12)
    
    plt.tight_layout()
    plt.savefig('training_history_cv.png', dpi=150)
    plt.close()

plot_training_history(fold_histories)

# Evaluate model with confusion matrix on the test set
sns.set_style('white')

def print_confusion_matrix(y_true, y_pred, report=True):
    labels = list(range(NUM_CLASSES))
    fig_size = (10, 8)
    cmap_choice = 'Blues'
    cbar_kws = {'label': 'Count'}
    title_text = 'Confusion Matrix'
    save_path = 'confusion_matrix.png'
    
    cmx_data = confusion_matrix(y_true, y_pred, labels=labels)
    
    plt.figure(figsize=fig_size)
    sns.heatmap(
        cmx_data,
        annot=True,
        fmt='d',
        cmap=cmap_choice,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws=cbar_kws, linewidths=0.5, linecolor='gray',
    )
    
    plt.title(title_text, fontsize=16, pad=15)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved as '{save_path}'")
    
    if report:
        print('\nClassification Report')
        print(classification_report(y_true, y_pred))

# Generate predictions and plot confusion matrix
Y_pred = model.predict(X_test)
y_pred = np.argmax(Y_pred, axis=1)
print_confusion_matrix(y_true=y_test, y_pred=y_pred)

# Save model without optimizer
model.save(model_save_path, include_optimizer=False)

# Convert to TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_quantized_model = converter.convert()

with open(tflite_save_path, 'wb') as f:
    f.write(tflite_quantized_model)

# Test TFLite model
interpreter = tf.lite.Interpreter(model_path=tflite_save_path)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
interpreter.set_tensor(input_details[0]['index'], np.array([X_test[0]], dtype=np.float32))

interpreter.invoke()
tflite_results = interpreter.get_tensor(output_details[0]['index'])
print(f"TFLite predicted probabilities: {np.squeeze(tflite_results)}")
print(f"TFLite predicted class: {np.argmax(np.squeeze(tflite_results))}")