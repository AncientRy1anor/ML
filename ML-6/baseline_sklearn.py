import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from common import load_dataset, split, make_preproc, CLIP
X, y, d = load_dataset("data")
i_tr, i_va, i_te = split(X, y, d, 42)
pre = make_preproc().fit(X[i_tr])
f = lambda i: np.clip(pre.transform(X[i]), -CLIP, CLIP)
print("классов в test:", np.bincount(y[i_te], minlength=5).tolist(), "| доля мажоритарного класса:", round(np.bincount(y[i_te]).max() / len(i_te), 3))
for name, m in [("LogReg", LogisticRegression(max_iter=2000, class_weight="balanced")),
                ("MLP", MLPClassifier((64,), max_iter=800, random_state=42)),
                ("RandomForest", RandomForestClassifier(300, class_weight="balanced", random_state=42))]:
    m.fit(f(i_tr), y[i_tr]); p = m.predict(f(i_te))
    print(f"{name:13s} acc={accuracy_score(y[i_te], p):.3f}  balanced_acc={balanced_accuracy_score(y[i_te], p):.3f}")
