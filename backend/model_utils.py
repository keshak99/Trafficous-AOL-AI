"""
model_utils.py
Handles loading/training the MobileNetV2 CNN classifier and running
the sliding-window tile scan over an uploaded image.
"""

import os
import io
import math
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TILE_SIZE   = 128       # pixels fed to the CNN
STRIDE_FRAC = 0.5       # stride = TILE_SIZE * STRIDE_FRAC
CONF_THRESH = 0.55      # minimum confidence to keep a hit
MERGE_DIST  = 80        # pixels — merge hits closer than this

CLASS_NAMES = ["3-way", "4-way", "no-intersection"]

# ---------------------------------------------------------------------------
# Lazy model load (avoid importing TF at import time if not needed)
# ---------------------------------------------------------------------------
_model = None

def _get_model():
    global _model
    if _model is not None:
        return _model

    model_path = os.path.join(os.path.dirname(__file__), "..", "model", "cnn_model.h5")
    model_path = os.path.abspath(model_path)

    if os.path.exists(model_path):
        from tensorflow import keras
        _model = keras.models.load_model(model_path)
        print(f"[model] loaded from {model_path}")
    else:
        # Build a fresh MobileNetV2 model (untrained — demo mode)
        _model = _build_mobilenet_model()
        print("[model] no saved model found — using untrained MobileNetV2 (demo mode)")

    return _model


def _build_mobilenet_model():
    """Return a compiled MobileNetV2-based classifier (not yet trained)."""
    from tensorflow import keras
    from tensorflow.keras import layers

    base = keras.applications.MobileNetV2(
        input_shape=(TILE_SIZE, TILE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs  = keras.Input(shape=(TILE_SIZE, TILE_SIZE, 3))
    x       = keras.applications.mobilenet_v2.preprocess_input(inputs)
    x       = base(x, training=False)
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.Dropout(0.2)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------------------
# Public: train from a data directory
# ---------------------------------------------------------------------------
def train_model(data_dir: str, epochs: int = 15, save_path: str | None = None):
    """
    Train on data_dir/<class_name>/*.jpg|png.
    Returns (model, history_dict).
    """
    from tensorflow import keras

    datagen = keras.preprocessing.image.ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.15,
    )

    train_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(TILE_SIZE, TILE_SIZE),
        batch_size=32,
        class_mode="categorical",
        subset="training",
        shuffle=True,
    )
    val_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(TILE_SIZE, TILE_SIZE),
        batch_size=32,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
    )

    model = _build_mobilenet_model()
    # Unfreeze the last 20 layers after the first few epochs
    cb_unfreeze = keras.callbacks.LambdaCallback(
        on_epoch_begin=lambda epoch, logs: _unfreeze(model, epoch)
    )
    cb_stop = keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=[cb_unfreeze, cb_stop],
    )

    if save_path:
        model.save(save_path)
        print(f"[model] saved to {save_path}")

    global _model
    _model = model
    return model, history.history


def _unfreeze(model, epoch):
    if epoch == 5:
        model.layers[2].trainable = True   # base is layers[2] in our model
        model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
        print("[model] base unfrozen at epoch 5")


# ---------------------------------------------------------------------------
# Public: sliding-window scan
# ---------------------------------------------------------------------------
def scan_image(pil_image: Image.Image, scale_m_per_px: float = 1.0):
    """
    Slide a TILE_SIZE window over pil_image.
    Returns list of dicts:
        { x, y, label, confidence }
    where x,y are the centre of the tile in image pixels.
    """
    model  = _get_model()
    img    = pil_image.convert("RGB")
    W, H   = img.size
    stride = max(1, int(TILE_SIZE * STRIDE_FRAC))

    hits = []

    xs = list(range(0, W - TILE_SIZE, stride)) + [W - TILE_SIZE]
    ys = list(range(0, H - TILE_SIZE, stride)) + [H - TILE_SIZE]

    # Batch tiles for efficiency
    batch_tiles = []
    batch_coords = []

    for y in ys:
        for x in xs:
            tile = img.crop((x, y, x + TILE_SIZE, y + TILE_SIZE))
            arr  = np.array(tile.resize((TILE_SIZE, TILE_SIZE)), dtype=np.float32)
            batch_tiles.append(arr)
            batch_coords.append((x + TILE_SIZE // 2, y + TILE_SIZE // 2))

    batch_arr = np.array(batch_tiles)
    preds     = model.predict(batch_arr, batch_size=64, verbose=0)

    for (cx, cy), pred in zip(batch_coords, preds):
        label_idx = int(np.argmax(pred))
        conf      = float(pred[label_idx])
        label     = CLASS_NAMES[label_idx]
        if label != "no-intersection" and conf >= CONF_THRESH:
            hits.append({"x": cx, "y": cy, "label": label, "confidence": round(conf, 3)})

    return _merge_hits(hits)


def _merge_hits(hits: list[dict]) -> list[dict]:
    """Cluster nearby hits and report each cluster's centroid."""
    if not hits:
        return []

    hits = sorted(hits, key=lambda h: -h["confidence"])
    clusters: list[list[dict]] = []

    for h in hits:
        for c in clusters:
            if math.hypot(h["x"] - c[0]["x"], h["y"] - c[0]["y"]) < MERGE_DIST:
                c.append(h)
                break
        else:
            clusters.append([h])

    merged = []
    for c in clusters:
        best = c[0]  # highest-confidence member
        merged.append({
            "x": round(sum(h["x"] for h in c) / len(c), 1),
            "y": round(sum(h["y"] for h in c) / len(c), 1),
            "label": best["label"],
            "confidence": best["confidence"],
        })

    return merged
