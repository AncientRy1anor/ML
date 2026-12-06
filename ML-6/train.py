import argparse, os, json
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

from common import (load_dataset, split, make_preproc, to_cnn_input, N_FEATURES, N_CLASSES, CLASS_NAMES)

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data")
ap.add_argument("--out-dir", default="model")
ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
keras.utils.set_random_seed(args.seed)

# ---------- данные ----------
X, y, dates = load_dataset(args.data_dir)
i_tr, i_va, i_te = split(X, y, dates, args.seed)
pre = make_preproc().fit(X[i_tr])
x_tr, x_va, x_te = (to_cnn_input(pre, X[i]) for i in (i_tr, i_va, i_te))
y_tr, y_va, y_te = y[i_tr], y[i_va], y[i_te]
print(f"train={len(y_tr)}  val={len(y_va)}  test={len(y_te)}  форма входа={x_tr.shape[1:]}")
print("объектов по классам (train):", np.bincount(y_tr, minlength=N_CLASSES).tolist())

cw = compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=y_tr)
class_weight = {i: float(w) for i, w in enumerate(cw)}

# ---------- модель ----------
def build_model():
    m = keras.Sequential([
        keras.Input(shape=(N_FEATURES, 1)),
        layers.Conv1D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.Conv1D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Dropout(0.25),
        layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.25),
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(N_CLASSES, activation="softmax"),
    ])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

model = build_model()
model.summary()

cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=30, restore_best_weights=True),
       keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-5)]
hist = model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=args.epochs, batch_size=args.batch_size,
                 class_weight=class_weight, callbacks=cbs, verbose=2)

# ---------- оценка ----------
pred = model.predict(x_te, verbose=0).argmax(1)
acc = accuracy_score(y_te, pred)
labels = list(range(N_CLASSES))
rep = classification_report(y_te, pred, labels=labels, target_names=CLASS_NAMES, zero_division=0)
cm = confusion_matrix(y_te, pred, labels=labels)
print(f"\nТочность на тестовой выборке: {acc:.4f}\n{rep}\n{cm}")

# ---------- сохранение ----------
model.save(os.path.join(args.out_dir, "wtp_cnn.keras"))
joblib.dump(pre, os.path.join(args.out_dir, "preproc.joblib"))
np.savez(os.path.join(args.out_dir, "test_set.npz"), X=X[i_te], y=y_te, dates=np.array(dates)[i_te])
with open(os.path.join(args.out_dir, "metrics.txt"), "w", encoding="utf-8") as f:
    f.write(f"test accuracy: {acc:.4f}\nbest val_accuracy: {max(hist.history['val_accuracy']):.4f}\n"
            f"epochs run: {len(hist.history['loss'])}\n\n{rep}\n{cm}\n")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(hist.history["loss"], label="train"); ax[0].plot(hist.history["val_loss"], label="val"); ax[0].set_title("Loss")
ax[1].plot(hist.history["accuracy"], label="train"); ax[1].plot(hist.history["val_accuracy"], label="val"); ax[1].set_title("Accuracy")
for a in ax: a.set_xlabel("эпоха"); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(args.out_dir, "history.png"), dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm): ax.text(j, i, v, ha="center", va="center")
ax.set_xticks(labels); ax.set_yticks(labels); ax.set_xlabel("предсказано"); ax.set_ylabel("истинный класс")
ax.set_title("Матрица ошибок (тест)")
plt.tight_layout(); plt.savefig(os.path.join(args.out_dir, "confusion_matrix.png"), dpi=130); plt.close()
print("Сохранено в", args.out_dir)
