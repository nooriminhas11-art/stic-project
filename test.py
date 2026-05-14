import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# Optimizer Changed to Nadam
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.optimizers import Nadam

from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os

print("Starting Tomato Disease Classification using MobileNetV2 + Nadam")
print("=" * 80)

# =======================
# Configuration
# =======================

DATASET_PATH = "dataset"

IMG_SIZE = (224, 224)

BATCH_SIZE = 8

RANDOM_STATE = 42

seed = RANDOM_STATE

np.random.seed(seed)
tf.random.set_seed(seed)

# =======================
# Dataset Paths
# =======================

train_dir = os.path.join(DATASET_PATH, 'train')
validation_dir = os.path.join(DATASET_PATH, 'validation')
test_dir = os.path.join(DATASET_PATH, 'test')

# =======================
# Data Generators
# =======================

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    brightness_range=[0.8, 1.2],
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
    shear_range=0.05,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

# =======================
# Create Generators
# =======================

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True,
    seed=seed
)

val_generator = val_datagen.flow_from_directory(
    validation_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

num_classes = len(train_generator.class_indices)

print(f"Classes Found: {num_classes}")
print(train_generator.class_indices)

# =======================
# Build MobileNetV2 Model
# =======================

print("\nBuilding MobileNetV2 Model...")

base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(*IMG_SIZE, 3)
)

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dense(256, activation='relu')(x)

x = tf.keras.layers.Dropout(0.5)(x)

x = Dense(128, activation='relu')(x)

x = tf.keras.layers.Dropout(0.3)(x)

predictions = Dense(num_classes, activation='softmax')(x)

model = Model(
    inputs=base_model.input,
    outputs=predictions
)

# =======================
# Freeze Base Layers
# =======================

for layer in base_model.layers:
    layer.trainable = False

print(f"Total Parameters: {model.count_params():,}")

# =======================
# Learning Rates
# =======================

best_lr = 0.01

fine_tuning_lr = 0.001

print("\nUsing Nadam Optimizer")
print(f"Initial LR: {best_lr}")
print(f"Fine Tuning LR: {fine_tuning_lr}")

# =======================
# Compile Model
# =======================

model.compile(
    optimizer=Nadam(learning_rate=best_lr),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =======================
# Callbacks
# =======================

checkpoint_path = "tomato_mobilenetv2_nadam.keras"

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=5,
    restore_best_weights=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=3,
    min_lr=1e-6
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_path,
    save_best_only=True,
    monitor='val_accuracy'
)

# =======================
# Training Phase 1
# =======================

print("\nStarting Phase 1 Training...")

start_time = time.time()

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=20,
    callbacks=[
        early_stopping,
        reduce_lr,
        checkpoint
    ],
    verbose=1
)

# =======================
# Fine Tuning
# =======================

train_accuracy = history.history['accuracy'][-1]

if train_accuracy >= 0.80:

    print("\nStarting Fine-Tuning Phase...")

    base_model.trainable = True

    for layer in base_model.layers[:100]:
        layer.trainable = False

    for layer in base_model.layers[100:]:
        layer.trainable = True

    model.compile(
        optimizer=Nadam(learning_rate=fine_tuning_lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    history_fine = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=30,
        callbacks=[
            early_stopping,
            reduce_lr,
            checkpoint
        ],
        verbose=1
    )

    acc = history.history['accuracy'] + history_fine.history['accuracy']

    val_acc = history.history['val_accuracy'] + history_fine.history['val_accuracy']

    loss = history.history['loss'] + history_fine.history['loss']

    val_loss = history.history['val_loss'] + history_fine.history['val_loss']

else:

    acc = history.history['accuracy']

    val_acc = history.history['val_accuracy']

    loss = history.history['loss']

    val_loss = history.history['val_loss']

# =======================
# Training Time
# =======================

training_time = (time.time() - start_time) / 60

print(f"\nTraining Completed in {training_time:.2f} Minutes")

# =======================
# Evaluate Model
# =======================

print("\nEvaluating Model on Test Data...")

test_loss, test_accuracy = model.evaluate(
    test_generator,
    verbose=1
)

print(f"\nTest Accuracy: {test_accuracy:.4f}")

# =======================
# Predictions
# =======================

predictions = model.predict(test_generator)

predicted_classes = np.argmax(predictions, axis=1)

true_labels = test_generator.classes

precision = precision_score(
    true_labels,
    predicted_classes,
    average='weighted'
)

recall = recall_score(
    true_labels,
    predicted_classes,
    average='weighted'
)

f1 = f1_score(
    true_labels,
    predicted_classes,
    average='weighted'
)

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

# =======================
# Confusion Matrix
# =======================

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(
    true_labels,
    predicted_classes
)

class_names = list(train_generator.class_indices.keys())

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Confusion Matrix - MobileNetV2 + Nadam")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("confusion_matrix_nadam.png")

plt.show()

# =======================
# Accuracy & Loss Graphs
# =======================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(acc, label='Training Accuracy')

plt.plot(val_acc, label='Validation Accuracy')

plt.title('Accuracy Graph')

plt.xlabel('Epoch')

plt.ylabel('Accuracy')

plt.legend()

plt.subplot(1, 2, 2)

plt.plot(loss, label='Training Loss')

plt.plot(val_loss, label='Validation Loss')

plt.title('Loss Graph')

plt.xlabel('Epoch')

plt.ylabel('Loss')

plt.legend()

plt.tight_layout()

plt.savefig("training_graph_nadam.png")

plt.show()

# =======================
# Save Model
# =======================

model.save("tomato_disease_nadam_model.keras")

print("\nModel Saved Successfully")

# =======================
# Final Report
# =======================

print("\n" + "=" * 80)

print("FINAL REPORT")

print("=" * 80)

print("Base Model: MobileNetV2")

print("Optimizer: Nadam")

print(f"Training Time: {training_time:.2f} Minutes")

print(f"Test Accuracy: {test_accuracy:.4f}")

print(f"Precision: {precision:.4f}")

print(f"Recall: {recall:.4f}")

print(f"F1 Score: {f1:.4f}")

print("\nModel Ready for Deployment")