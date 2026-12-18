from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

DATA_PATH = Path("data/processed/real_radar_spectrograms.npz")
MODEL_OUT = Path("models/real_radar_cnn.keras")
MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)


def build_cnn(input_shape=(128, 128, 1)):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(16, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(2, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def group_split(recording_ids, test_size=0.25, seed=42):
    """Recording-level split in pure NumPy (no sklearn needed)."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(recording_ids)
    rng.shuffle(unique_groups)
    n_test = max(1, int(round(len(unique_groups) * test_size)))
    test_groups = set(unique_groups[:n_test])
    test_mask = np.array([g in test_groups for g in recording_ids])
    return np.where(~test_mask)[0], np.where(test_mask)[0]


def print_metrics(y_true, y_pred):
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    acc = (tp + tn) / max(1, len(y_true))

    print("\n=== Test Metrics (Recording-Level Split) ===")
    print(f"Accuracy: {acc:.4f} ({tp + tn}/{len(y_true)})")
    print("Confusion Matrix (rows=true [Bird, Drone], cols=pred [Bird, Drone]):")
    print(f"  [[{tn:4d}, {fp:4d}],")
    print(f"   [{fn:4d}, {tp:4d}]]")

    for name, c_tp, c_fp, c_fn in [("Bird", tn, fn, fp), ("Drone", tp, fp, fn)]:
        prec = c_tp / max(1, c_tp + c_fp)
        rec = c_tp / max(1, c_tp + c_fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        print(f"  {name:5s} -> precision: {prec:.3f}, recall: {rec:.3f}, f1: {f1:.3f}")


def main():
    data = np.load(DATA_PATH, allow_pickle=True)
    X, y, recording_ids = data["X"], data["y"], data["recording_ids"]

    train_idx, test_idx = group_split(recording_ids, test_size=0.25, seed=42)
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    print("Train recordings:", sorted(set(recording_ids[train_idx])))
    print("Test recordings: ", sorted(set(recording_ids[test_idx])))
    print(f"Train samples: {len(y_train)} (birds={(y_train==0).sum()}, drones={(y_train==1).sum()})")
    print(f"Test samples:  {len(y_test)} (birds={(y_test==0).sum()}, drones={(y_test==1).sum()})")

    # Balanced class weights in pure NumPy
    n_total = len(y_train)
    class_weight = {
        0: float(n_total / (2.0 * max(1, (y_train == 0).sum()))),
        1: float(n_total / (2.0 * max(1, (y_train == 1).sum()))),
    }
    print("Class weights:", class_weight)

    model = build_cnn(input_shape=X.shape[1:])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
    ]

    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=25,
        batch_size=32,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    preds = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print_metrics(y_test, preds)

    model.save(MODEL_OUT)
    print(f"\nSaved model to {MODEL_OUT}")


if __name__ == "__main__":
    main()
