
import os
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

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

from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adamax


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "data" / "chest_xray"
CSV_PATH = DATA_DIR / "splits.csv"

MODEL_DIR = ROOT_DIR / "models"
RESULT_DIR = ROOT_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

PRETRAINED_EPOCHS = 8
FINE_TUNE_EPOCHS = 5
CUSTOM_EPOCHS = 15

SEED = 42

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow version:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")
print("Available GPUs:", gpus)

for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass


# ============================================================
# 2. LOAD DATASET MANIFEST
# ============================================================

print("\nLoading dataset manifest...")

if not CSV_PATH.exists():
    raise FileNotFoundError(f"Manifest not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)

# Detect the image-path column.
possible_path_columns = ["filepath", "path", "image_path", "file_path"]

path_column = next(
    (column for column in possible_path_columns if column in df.columns),
    None
)

if path_column is None:
    raise ValueError(
        "Could not identify image path column in splits.csv. "
        f"Available columns: {list(df.columns)}"
    )

if "split" not in df.columns:
    raise ValueError("The manifest must contain a 'split' column.")

# Resolve paths relative to the project directory.
df["absolute_path"] = df[path_column].apply(
    lambda p: str((ROOT_DIR / str(p)).resolve())
)

# Derive labels from the parent directory.
df["class_name"] = df["absolute_path"].apply(
    lambda p: Path(p).parent.name.upper()
)

df = df[df["class_name"].isin(CLASS_NAMES)].copy()

df["label"] = df["class_name"].map({
    "NORMAL": 0,
    "PNEUMONIA": 1
})

# Verify all image files exist.
missing = df[~df["absolute_path"].apply(os.path.exists)]

if len(missing) > 0:
    raise FileNotFoundError(
        f"{len(missing)} image files are missing. "
        "Check the paths in splits.csv."
    )

train_df = df[df["split"].str.lower() == "train"].copy()
val_df = df[df["split"].str.lower().isin(["val", "validation"])].copy()

if train_df.empty or val_df.empty:
    raise ValueError("Training or validation split is empty.")

print("\nDataset summary:")
print(df.groupby(["split", "class_name"]).size())

print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))


# ============================================================
# 3. CLASS WEIGHTS
# ============================================================

classes = np.array([0, 1])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_df["label"].values
)

CLASS_WEIGHTS = {
    int(classes[i]): float(weights[i])
    for i in range(len(classes))
}

print("\nClass weights:", CLASS_WEIGHTS)


# ============================================================
# 4. DATA PIPELINE
# ============================================================

def load_image(path, label):
    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32)

    label = tf.cast(label, tf.float32)

    return image, label


def create_dataset(dataframe, training=False):

    paths = dataframe["absolute_path"].values
    labels = dataframe["label"].values.astype("float32")

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=SEED
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


train_ds = create_dataset(train_df, training=True)
val_ds = create_dataset(val_df, training=False)


# ============================================================
# 5. DATA AUGMENTATION
# ============================================================

def get_augmentation():

    return tf.keras.Sequential([
        layers.RandomRotation(0.03),
        layers.RandomZoom(0.10),
        layers.RandomTranslation(0.05, 0.05),
        layers.RandomContrast(0.10)
    ], name="data_augmentation")


# ============================================================
# 6. COMMON CLASSIFICATION HEAD
# ============================================================

def classification_head(x):

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.BatchNormalization()(x)

    x = layers.Dropout(0.4)(x)

    x = layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(0.001)
    )(x)

    x = layers.Dropout(0.3)(x)

    output = layers.Dense(
        1,
        activation="sigmoid",
        name="pneumonia_probability"
    )(x)

    return output


# ============================================================
# 7. TRANSFER LEARNING MODELS
# ============================================================

def build_transfer_model(model_name):

    inputs = layers.Input(
        shape=(224, 224, 3),
        name="input_image"
    )

    x = get_augmentation()(inputs)

    if model_name == "MobileNetV2":

        x = layers.Rescaling(
            scale=1.0 / 127.5,
            offset=-1
        )(x)

        base_model = MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_shape=(224, 224, 3)
        )

    elif model_name == "ResNet50":

        # Serializable RGB-to-BGR conversion and ImageNet mean subtraction.
        preprocess = layers.Conv2D(
            filters=3,
            kernel_size=1,
            use_bias=True,
            trainable=False,
            name="resnet_preprocessing"
        )

        x = preprocess(x)

        # Reverse RGB channels to BGR.
        kernel = np.zeros((1, 1, 3, 3), dtype=np.float32)

        kernel[0, 0, 2, 0] = 1.0
        kernel[0, 0, 1, 1] = 1.0
        kernel[0, 0, 0, 2] = 1.0

        # ImageNet BGR channel means.
        bias = np.array(
            [-103.939, -116.779, -123.68],
            dtype=np.float32
        )

        preprocess.set_weights([kernel, bias])

        base_model = ResNet50(
            weights="imagenet",
            include_top=False,
            input_shape=(224, 224, 3)
        )

    else:
        raise ValueError("Unsupported transfer learning model.")

    base_model.trainable = False

    x = base_model(x, training=False)

    outputs = classification_head(x)

    model = Model(
        inputs,
        outputs,
        name=model_name.replace(" ", "_").lower()
    )

    return model, base_model


# ============================================================
# 8. CUSTOM RESIDUAL CNN
# ============================================================

def residual_block(x, filters, stride=1):

    shortcut = x

    x = layers.Conv2D(
        filters,
        3,
        strides=stride,
        padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)

    if stride != 1 or shortcut.shape[-1] != filters:

        shortcut = layers.Conv2D(
            filters,
            1,
            strides=stride,
            padding="same",
            use_bias=False
        )(shortcut)

        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.Activation("relu")(x)

    return x


def build_custom_residual_cnn():

    inputs = layers.Input(shape=(224, 224, 3))

    x = get_augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255)(x)

    x = layers.Conv2D(
        32, 3, padding="same", use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = residual_block(x, 32)
    x = residual_block(x, 64, stride=2)
    x = residual_block(x, 128, stride=2)
    x = residual_block(x, 256, stride=2)

    outputs = classification_head(x)

    return Model(
        inputs,
        outputs,
        name="custom_residual_cnn"
    )


# ============================================================
# 9. CUSTOM DILATED CNN
# ============================================================

def dilated_block(x, filters, dilation_rate):

    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        dilation_rate=dilation_rate,
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    return x


def build_custom_dilated_cnn():

    inputs = layers.Input(shape=(224, 224, 3))

    x = get_augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255)(x)

    x = layers.Conv2D(
        32, 3, padding="same", activation="relu"
    )(x)

    x = layers.MaxPooling2D()(x)

    x = dilated_block(x, 64, dilation_rate=1)
    x = dilated_block(x, 64, dilation_rate=2)

    x = layers.MaxPooling2D()(x)

    x = dilated_block(x, 128, dilation_rate=2)
    x = dilated_block(x, 128, dilation_rate=4)

    x = layers.MaxPooling2D()(x)

    x = dilated_block(x, 256, dilation_rate=2)
    x = dilated_block(x, 256, dilation_rate=4)

    outputs = classification_head(x)

    return Model(
        inputs,
        outputs,
        name="custom_dilated_cnn"
    )


# ============================================================
# 10. COMPILE MODEL
# ============================================================

def compile_model(model, learning_rate):

    model.compile(
        optimizer=Adamax(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]
    )


# ============================================================
# 11. CALLBACKS
# ============================================================

def get_callbacks(checkpoint_path):

    return [
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),

        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1
        )
    ]


# ============================================================
# 12. TRAIN TRANSFER LEARNING MODELS
# ============================================================

def train_transfer_model(model_name):

    print("\n" + "=" * 65)
    print("TRAINING:", model_name)
    print("=" * 65)

    model, base_model = build_transfer_model(model_name)

    safe_name = model_name.lower().replace(" ", "_")

    stage1_path = MODEL_DIR / f"{safe_name}_stage1.keras"
    stage2_path = MODEL_DIR / f"{safe_name}_stage2.keras"
    final_path = MODEL_DIR / f"{safe_name}.keras"

    # ---------------- Stage 1: Feature extraction ----------------

    print("\nStage 1: Training classification head")

    compile_model(model, learning_rate=1e-3)

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PRETRAINED_EPOCHS,
        class_weight=CLASS_WEIGHTS,
        callbacks=get_callbacks(stage1_path)
    )

    stage1_model = tf.keras.models.load_model(
        stage1_path,
        compile=False
    )

    compile_model(stage1_model, learning_rate=1e-3)

    stage1_loss = stage1_model.evaluate(
        val_ds,
        verbose=0,
        return_dict=True
    )["loss"]

    # ---------------- Stage 2: Fine-tuning ----------------

    print("\nStage 2: Fine-tuning pretrained layers")

    base_model.trainable = True

    # Freeze all layers first.
    for layer in base_model.layers:
        layer.trainable = False

    # Unfreeze the last 30 non-BatchNorm layers.
    for layer in base_model.layers[-30:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True

    print(
        "Trainable base-model layers:",
        sum(layer.trainable for layer in base_model.layers)
    )

    compile_model(model, learning_rate=1e-4)

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        class_weight=CLASS_WEIGHTS,
        callbacks=get_callbacks(stage2_path)
    )

    stage2_model = tf.keras.models.load_model(
        stage2_path,
        compile=False
    )

    compile_model(stage2_model, learning_rate=1e-4)

    stage2_loss = stage2_model.evaluate(
        val_ds,
        verbose=0,
        return_dict=True
    )["loss"]

    # ---------------- Select best checkpoint ----------------

    if stage2_loss < stage1_loss:

        selected_model = stage2_model
        selected_stage = "stage2"

    else:

        selected_model = stage1_model
        selected_stage = "stage1"

    selected_model.save(final_path)

    print("\nSelected checkpoint:", selected_stage)
    print("Stage 1 validation loss:", stage1_loss)
    print("Stage 2 validation loss:", stage2_loss)
    print("Final model saved:", final_path)

    # Save combined training history.
    history_data = {}

    for key, values in history1.history.items():
        history_data[f"stage1_{key}"] = values

    for key, values in history2.history.items():
        history_data[f"stage2_{key}"] = values

    pd.DataFrame(dict(
        [(key, pd.Series(value))
         for key, value in history_data.items()]
    )).to_csv(
        RESULT_DIR / f"{safe_name}_history.csv",
        index=False
    )

    return str(final_path)


# ============================================================
# 13. TRAIN CUSTOM CNN MODELS
# ============================================================

def train_custom_model(model_name, model):

    print("\n" + "=" * 65)
    print("TRAINING:", model_name)
    print("=" * 65)

    safe_name = model_name.lower().replace(" ", "_")

    checkpoint_path = MODEL_DIR / f"{safe_name}_best.keras"
    final_path = MODEL_DIR / f"{safe_name}.keras"

    compile_model(model, learning_rate=1e-3)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=CUSTOM_EPOCHS,
        class_weight=CLASS_WEIGHTS,
        callbacks=get_callbacks(checkpoint_path)
    )

    best_model = tf.keras.models.load_model(
        checkpoint_path,
        compile=False
    )

    best_model.save(final_path)

    pd.DataFrame(history.history).to_csv(
        RESULT_DIR / f"{safe_name}_history.csv",
        index=False
    )

    print("Final model saved:", final_path)

    return str(final_path)


# ============================================================
# 14. EVALUATE MODEL ON VALIDATION SET
# ============================================================

def evaluate_model(model_name, model_path):

    print("\nEvaluating:", model_name)

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    y_true = val_df["label"].values.astype(int)

    y_prob = model.predict(
        val_ds,
        verbose=1
    ).reshape(-1)

    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "model": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "auc": float(roc_auc_score(y_true, y_prob))
    }

    # Save individual metrics.
    safe_name = model_name.lower().replace(" ", "_")

    with open(
        RESULT_DIR / f"{safe_name}_metrics.json",
        "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    # Save classification report.
    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0
    )

    with open(
        RESULT_DIR / f"{safe_name}_classification_report.txt",
        "w"
    ) as file:

        file.write(report)

    # Save confusion matrix.
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))

    image = ax.imshow(cm, cmap="Blues")

    ax.set_title(f"{model_name} - Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    fig.savefig(
        RESULT_DIR / f"{safe_name}_confusion_matrix.png",
        dpi=150
    )

    plt.close(fig)

    print("\nClassification Report:")
    print(report)

    print("Metrics:", metrics)

    return metrics


# ============================================================
# 15. LOAD EXISTING XCEPTION MODEL
# ============================================================

def load_existing_xception():

    xception_path = MODEL_DIR / "xception.keras"

    if not xception_path.exists():
        raise FileNotFoundError(
            "Existing Xception model not found. "
            "Train Xception using train.py first."
        )

    print("\nLoading existing Xception model...")
    print("No Xception retraining will be performed.")

    return str(xception_path)


# ============================================================
# 16. MAIN EXPERIMENT
# ============================================================

def main():

    comparison_results = []

    # 1. Existing Xception model.
    xception_path = load_existing_xception()

    xception_metrics = evaluate_model(
        "Xception",
        xception_path
    )

    comparison_results.append(xception_metrics)

    # 2. MobileNetV2.
    mobilenet_path = MODEL_DIR / "mobilenetv2.keras"

    if not mobilenet_path.exists():
        mobilenet_path = train_transfer_model("MobileNetV2")

    mobilenet_metrics = evaluate_model(
        "MobileNetV2",
        str(mobilenet_path)
    )

    comparison_results.append(mobilenet_metrics)

    # 3. ResNet50.
    resnet_path = train_transfer_model("ResNet50")

    resnet_metrics = evaluate_model(
        "ResNet50",
        resnet_path
    )

    comparison_results.append(resnet_metrics)

    # 4. Custom Residual CNN.
    residual_model = build_custom_residual_cnn()

    residual_path = train_custom_model(
        "Custom Residual CNN",
        residual_model
    )

    residual_metrics = evaluate_model(
        "Custom Residual CNN",
        residual_path
    )

    comparison_results.append(residual_metrics)

    # 5. Custom Dilated CNN.
    dilated_model = build_custom_dilated_cnn()

    dilated_path = train_custom_model(
        "Custom Dilated CNN",
        dilated_model
    )

    dilated_metrics = evaluate_model(
        "Custom Dilated CNN",
        dilated_path
    )

    comparison_results.append(dilated_metrics)

    # ---------------- Comparison table ----------------

    comparison_df = pd.DataFrame(comparison_results)

    comparison_df.to_csv(
        RESULT_DIR / "model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL VALIDATION COMPARISON")
    print("=" * 65)

    print(comparison_df.to_string(index=False))

    # ---------------- Comparison plots ----------------

    plot_metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "auc"
    ]

    comparison_df.set_index("model")[plot_metrics].plot(
        kind="bar",
        figsize=(12, 6),
        ylim=(0, 1.05),
        rot=20
    )

    plt.title("PneumoDetect - Model Performance Comparison")
    plt.ylabel("Validation Score")
    plt.xlabel("Model")
    plt.legend(loc="lower right")
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "model_comparison.png",
        dpi=150
    )

    plt.close()

    # Separate accuracy comparison.
    plt.figure(figsize=(10, 5))

    plt.bar(
        comparison_df["model"],
        comparison_df["accuracy"]
    )

    plt.title("Validation Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "model_comparison_metrics.png",
        dpi=150
    )

    plt.close()

    print("\nExperiment completed successfully.")
    print("Comparison CSV:", RESULT_DIR / "model_comparison.csv")
    print("Comparison plot:", RESULT_DIR / "model_comparison.png")


if __name__ == "__main__":
    main()
