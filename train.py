
import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "data" / "chest_xray"
CSV_PATH = DATA_DIR / "splits.csv"

MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

STAGE1_EPOCHS = 10
STAGE2_EPOCHS = 10

STAGE1_LR = 1e-3
STAGE2_LR = 1e-4

SEED = 42

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

tf.keras.utils.set_random_seed(SEED)

# Enable GPU memory growth
for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

print("TensorFlow version:", tf.__version__)
print("Available GPUs:", tf.config.list_physical_devices("GPU"))


# ============================================================
# 2. LOAD DATASET MANIFEST
# ============================================================

if not CSV_PATH.exists():
    raise FileNotFoundError(f"Manifest not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)

required_columns = {"filepath", "label", "split"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"CSV must contain these columns: {required_columns}"
    )

label_map = {
    "NORMAL": 0,
    "PNEUMONIA": 1
}

df["label_id"] = df["label"].map(label_map)

if df["label_id"].isna().any():
    raise ValueError("Unknown labels found in splits.csv")

train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "val"].copy()

if train_df.empty or val_df.empty:
    raise ValueError("Training or validation dataset is empty.")

# Verify all image paths
all_paths = [
    ROOT_DIR / path for path in df["filepath"]
]

missing_paths = [
    str(path) for path in all_paths if not path.is_file()
]

if missing_paths:
    raise FileNotFoundError(
        f"{len(missing_paths)} image files are missing."
    )

print("\nDataset distribution:")
print(df.groupby(["split", "label"]).size())

print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))


# ============================================================
# 3. HANDLE CLASS IMBALANCE
# ============================================================

train_labels = train_df["label_id"].values.astype(int)

classes = np.unique(train_labels)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_labels
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(classes, weights)
}

print("\nClass weights:", class_weights)


# ============================================================
# 4. IMAGE LOADING AND PREPROCESSING
# ============================================================

def load_image(filepath, label):

    image = tf.io.read_file(filepath)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(image, tf.float32)

    return image, tf.cast(label, tf.float32)


def create_dataset(dataframe, training=False):

    filepaths = [
        str(ROOT_DIR / path)
        for path in dataframe["filepath"]
    ]

    labels = dataframe["label_id"].values.astype(np.float32)

    dataset = tf.data.Dataset.from_tensor_slices(
        (filepaths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


train_dataset = create_dataset(
    train_df,
    training=True
)

val_dataset = create_dataset(
    val_df,
    training=False
)


# ============================================================
# 5. DATA AUGMENTATION
# ============================================================

data_augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomRotation(0.03),
        tf.keras.layers.RandomZoom(0.10),
        tf.keras.layers.RandomTranslation(0.05, 0.05),
        tf.keras.layers.RandomContrast(0.10)
    ],
    name="data_augmentation"
)


# ============================================================
# 6. BUILD XCEPTION MODEL
# ============================================================

base_model = tf.keras.applications.Xception(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Stage 1: Freeze pretrained layers
base_model.trainable = False

inputs = tf.keras.Input(
    shape=(224, 224, 3),
    name="input_image"
)

x = data_augmentation(inputs)

# Xception preprocessing: [0,255] -> [-1,1]
x = tf.keras.layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

x = base_model(
    x,
    training=False
)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.BatchNormalization()(x)

x = tf.keras.layers.Dropout(0.4)(x)

x = tf.keras.layers.Dense(
    256,
    activation="relu",
    kernel_regularizer=tf.keras.regularizers.l2(0.001)
)(x)

x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    1,
    activation="sigmoid",
    name="pneumonia_output"
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="PneumoDetect_Xception"
)

model.summary()


# ============================================================
# 7. COMPILE MODEL
# ============================================================

def compile_model(learning_rate):

    model.compile(
        optimizer=tf.keras.optimizers.Adamax(
            learning_rate=learning_rate
        ),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]
    )


# ============================================================
# 8. CALLBACKS
# ============================================================

def create_callbacks(checkpoint_path):

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1
        )
    ]


# ============================================================
# 9. STAGE 1: FEATURE EXTRACTION
# ============================================================

print("\n" + "=" * 60)
print("STAGE 1: XCEPTION FEATURE EXTRACTION")
print("=" * 60)

stage1_path = MODELS_DIR / "xception_stage1.keras"

compile_model(STAGE1_LR)

history1 = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=STAGE1_EPOCHS,
    class_weight=class_weights,
    callbacks=create_callbacks(stage1_path)
)

print("\nStage 1 training completed.")


# ============================================================
# 10. STAGE 2: FINE-TUNING
# ============================================================

print("\n" + "=" * 60)
print("STAGE 2: XCEPTION FINE-TUNING")
print("=" * 60)

base_model.trainable = True

# Freeze all layers initially
for layer in base_model.layers:
    layer.trainable = False

# Unfreeze only the last 30 eligible layers
for layer in base_model.layers[-30:]:

    if not isinstance(
        layer,
        tf.keras.layers.BatchNormalization
    ):
        layer.trainable = True

trainable_layers = sum(
    layer.trainable for layer in base_model.layers
)

print("Trainable Xception layers:", trainable_layers)

# Recompile after changing trainable layers
compile_model(STAGE2_LR)

stage2_path = MODELS_DIR / "xception_stage2.keras"

history2 = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=STAGE2_EPOCHS,
    class_weight=class_weights,
    callbacks=create_callbacks(stage2_path)
)

print("\nStage 2 training completed.")


# ============================================================
# 11. SELECT THE BEST CHECKPOINT
# ============================================================

print("\nComparing Stage 1 and Stage 2 checkpoints...")

if not stage1_path.exists() or not stage2_path.exists():
    raise FileNotFoundError(
        "One or both stage checkpoints are missing."
    )

stage1_model = tf.keras.models.load_model(
    stage1_path,
    compile=False
)

stage2_model = tf.keras.models.load_model(
    stage2_path,
    compile=False
)

# Compile both checkpoints before evaluation
stage1_model.compile(
    loss="binary_crossentropy"
)

stage2_model.compile(
    loss="binary_crossentropy"
)

stage1_loss = stage1_model.evaluate(
    val_dataset,
    verbose=0,
    return_dict=True
)["loss"]

stage2_loss = stage2_model.evaluate(
    val_dataset,
    verbose=0,
    return_dict=True
)["loss"]

print(f"Stage 1 validation loss: {stage1_loss:.4f}")
print(f"Stage 2 validation loss: {stage2_loss:.4f}")

if stage1_loss <= stage2_loss:

    best_model = stage1_model
    selected_stage = "stage1"

else:

    best_model = stage2_model
    selected_stage = "stage2"

FINAL_MODEL_PATH = MODELS_DIR / "xception.keras"

best_model.save(FINAL_MODEL_PATH)

print("\nSelected checkpoint:", selected_stage)
print("Final model saved:", FINAL_MODEL_PATH)


# ============================================================
# 12. COMPILE SELECTED MODEL FOR FINAL EVALUATION
# ============================================================

best_model.compile(
    loss="binary_crossentropy",
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc")
    ]
)


# ============================================================
# 13. SAVE TRAINING HISTORY
# ============================================================

history_records = []


def collect_history(history, stage_name):

    for metric_name, values in history.history.items():

        for epoch_number, value in enumerate(values, start=1):

            history_records.append({
                "stage": stage_name,
                "epoch": epoch_number,
                "metric": metric_name,
                "value": float(value)
            })


collect_history(history1, "feature_extraction")
collect_history(history2, "fine_tuning")

history_df = pd.DataFrame(history_records)

history_csv_path = RESULTS_DIR / "xception_history.csv"

history_df.to_csv(
    history_csv_path,
    index=False
)

print("Training history saved:", history_csv_path)


# ============================================================
# 14. PLOT TRAINING CURVES
# ============================================================

def combine_metric(history1, history2, metric):

    values1 = history1.history.get(metric, [])
    values2 = history2.history.get(metric, [])

    return list(values1) + list(values2)


train_accuracy = combine_metric(
    history1, history2, "accuracy"
)

val_accuracy = combine_metric(
    history1, history2, "val_accuracy"
)

train_loss = combine_metric(
    history1, history2, "loss"
)

val_loss = combine_metric(
    history1, history2, "val_loss"
)

epochs = range(1, len(train_loss) + 1)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(
    epochs,
    train_accuracy,
    label="Training Accuracy"
)

plt.plot(
    epochs,
    val_accuracy,
    label="Validation Accuracy"
)

plt.title("Xception Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)

plt.plot(
    epochs,
    train_loss,
    label="Training Loss"
)

plt.plot(
    epochs,
    val_loss,
    label="Validation Loss"
)

plt.title("Xception Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()

curve_path = RESULTS_DIR / "xception_training_curves.png"

plt.savefig(curve_path, dpi=300)
plt.show()

print("Training curves saved:", curve_path)


# ============================================================
# 15. VALIDATION EVALUATION
# ============================================================

print("\nEvaluating selected model on validation data...")

y_true = val_df["label_id"].values.astype(int)

y_prob = best_model.predict(
    val_dataset,
    verbose=1
).ravel()

y_pred = (y_prob >= 0.5).astype(int)

validation_results = best_model.evaluate(
    val_dataset,
    verbose=0,
    return_dict=True
)

metrics = {
    "selected_checkpoint": selected_stage,
    "validation_loss": float(validation_results["loss"]),
    "accuracy": float(
        accuracy_score(y_true, y_pred)
    ),
    "precision": float(
        precision_score(y_true, y_pred, zero_division=0)
    ),
    "recall": float(
        recall_score(y_true, y_pred, zero_division=0)
    ),
    "f1_score": float(
        f1_score(y_true, y_pred, zero_division=0)
    ),
    "auc": float(
        roc_auc_score(y_true, y_prob)
    )
}

print("\nValidation Metrics:")

for metric, value in metrics.items():
    print(f"{metric}: {value}")


# ============================================================
# 16. SAVE METRICS
# ============================================================

metrics_path = RESULTS_DIR / "xception_metrics.json"

with open(metrics_path, "w") as file:
    json.dump(metrics, file, indent=4)

print("Metrics saved:", metrics_path)


# ============================================================
# 17. CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    zero_division=0
)

print("\nClassification Report:")
print(report)

report_path = RESULTS_DIR / "xception_classification_report.txt"

with open(report_path, "w") as file:
    file.write(report)


# ============================================================
# 18. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))

plt.imshow(cm, interpolation="nearest")
plt.title("Xception Validation Confusion Matrix")
plt.colorbar()

plt.xticks([0, 1], CLASS_NAMES)
plt.yticks([0, 1], CLASS_NAMES)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

for i in range(2):
    for j in range(2):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

cm_path = RESULTS_DIR / "xception_confusion_matrix.png"

plt.savefig(cm_path, dpi=300)
plt.show()


# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("XCEPTION TRAINING COMPLETED")
print("=" * 60)

print("\nSelected checkpoint:", selected_stage)

print("\nGenerated files:")

for path in [
    FINAL_MODEL_PATH,
    history_csv_path,
    curve_path,
    metrics_path,
    report_path,
    cm_path
]:
    print(path)
