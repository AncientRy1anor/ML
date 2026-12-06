import argparse, os
import numpy as np
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow import keras

from common import load_features, load_labels, to_cnn_input, N_CLASSES, CLASS_NAMES

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", default="model")
ap.add_argument("--data", default=None, help="CSV-файл с данными (по умолчанию — сохранённая тестовая выборка)")
ap.add_argument("--labels", default=os.path.join("data", "labels.csv"))
args = ap.parse_args()

model = keras.models.load_model(os.path.join(args.model_dir, "wtp_cnn.keras"))
pre = joblib.load(os.path.join(args.model_dir, "preproc.joblib"))

if args.data is None:
    t = np.load(os.path.join(args.model_dir, "test_set.npz"), allow_pickle=True)
    X, y_true, dates = t["X"], t["y"], t["dates"]
    print(f"Тестовая выборка из обучения: {len(X)} объектов")
else:
    X, dates = load_features(args.data)
    y_true = load_labels(args.labels, dates)
    if y_true is None:
        print("Истинные классы неизвестны (нет дат или файла меток) — будут показаны только предсказания.")

proba = model.predict(to_cnn_input(pre, X), verbose=0)
pred = proba.argmax(1)

print("\nПервые предсказания:")
for i in range(min(15, len(pred))):
    tag = dates[i] if dates is not None else f"#{i}"
    ok = "" if y_true is None else ("  ✓" if pred[i] == y_true[i] else f"  ✗ (истина: {CLASS_NAMES[y_true[i]]})")
    print(f"{tag:>10}: {CLASS_NAMES[pred[i]]} ({proba[i, pred[i]]:.0%}){ok}")
print("\nРаспределение предсказаний:", {CLASS_NAMES[c]: int((pred == c).sum()) for c in range(N_CLASSES)})

if y_true is not None:
    print(f"\nТочность (accuracy): {accuracy_score(y_true, pred):.4f}")
    labs = list(range(N_CLASSES))
    print(classification_report(y_true, pred, labels=labs, target_names=CLASS_NAMES, zero_division=0))
    print("Матрица ошибок:\n", confusion_matrix(y_true, pred, labels=labs))
