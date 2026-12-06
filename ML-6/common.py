import os
import numpy as np
import pandas as pd

FEATURES = ["Q-E","ZN-E","PH-E","DBO-E","DQO-E","SS-E","SSV-E","SED-E","COND-E","PH-P","DBO-P","SS-P","SSV-P",
            "SED-P","COND-P","PH-D","DBO-D","DQO-D","SS-D","SSV-D","SED-D","COND-D","PH-S","DBO-S","DQO-S",
            "SS-S","SSV-S","SED-S","COND-S","RD-DBO-P","RD-SS-P","RD-SED-P","RD-DBO-S","RD-DQO-S","RD-DBO-G",
            "RD-DQO-G","RD-SS-G","RD-SED-G"]
N_FEATURES = len(FEATURES)  # 38

CLASS_MAP = {1: 0, 5: 1, 9: 2, 11: 3,
             2: 4, 3: 4, 4: 4, 6: 4, 7: 4, 8: 4, 10: 4, 12: 4, 13: 4}
CLASS_NAMES = ["Норма", "Норма, эффективность выше средней", "Норма, малый приток", "Норма (тип 11)", "Аварийные состояния"]
N_CLASSES = len(CLASS_NAMES)
CLIP = 5.0


def load_features(path):
    """Читает файл в формате water-treatment.data. Возвращает (X [n,38] с NaN на месте '?', даты или None).
    Первый столбец (дата вида D-1/3/90) необязателен."""
    df = pd.read_csv(path, header=None, na_values="?", dtype=str)
    has_date = df.shape[1] == N_FEATURES + 1
    if df.shape[1] not in (N_FEATURES, N_FEATURES + 1):
        raise ValueError(f"Ожидалось {N_FEATURES} или {N_FEATURES + 1} столбцов, получено {df.shape[1]}")
    dates = df.iloc[:, 0].astype(str).str.strip().values if has_date else None
    X = df.iloc[:, 1:] if has_date else df
    return X.astype(float).values, dates


def load_labels(labels_csv, dates):
    if dates is None or not os.path.exists(labels_csv):
        return None
    lab = pd.read_csv(labels_csv).set_index("date")["class_id"]
    if not all(d in lab.index for d in dates):
        return None
    return np.array([CLASS_MAP[int(lab[d])] for d in dates])


def load_dataset(data_dir):
    X, dates = load_features(os.path.join(data_dir, "water-treatment.data"))
    y = load_labels(os.path.join(data_dir, "labels.csv"), dates)
    if y is None:
        raise SystemExit("Не найден data/labels.csv — запустите: python make_labels.py")
    return X, y, dates


def to_cnn_input(preproc, X):
    Z = np.clip(preproc.transform(X), -CLIP, CLIP).astype("float32")
    return Z[..., np.newaxis]


def make_preproc():
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())


def split(X, y, dates, seed=42):
    """Стратифицированное разбиение: 70% train / 15% val / 15% test."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    i_tv, i_te = train_test_split(idx, test_size=0.15, stratify=y, random_state=seed)
    i_tr, i_va = train_test_split(i_tv, test_size=0.15 / 0.85, stratify=y[i_tv], random_state=seed)
    return i_tr, i_va, i_te
