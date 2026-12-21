import sys, os, warnings, itertools
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "murphy")  
OUT = os.path.join(HERE, "out")       
if not os.path.isdir(ROOT):
    raise SystemExit(f"Не найдена папка с данными: {ROOT}. Положите папку 'murphy' рядом с ML-4.py")
os.makedirs(OUT, exist_ok=True)
LETTERS = list("ACDEFGHLPR")
ROWS, COLS = 12, 8

def rasterize(segs):
    segs = np.asarray(segs, float)
    xs = np.concatenate([segs[:, 0], segs[:, 2]]); ys = np.concatenate([segs[:, 1], segs[:, 3]])
    x0, y0 = xs.min(), ys.min()
    w, h = max(xs.max() - x0, 1e-9), max(ys.max() - y0, 1e-9)
    img = np.zeros((ROWS, COLS))
    for x1, y1, x2, y2 in segs:
        for t in np.linspace(0, 1, 60):
            x = x1 + t * (x2 - x1); y = y1 + t * (y2 - y1)
            c = int(round((x - x0) / w * (COLS - 1))); r = int(round((y - y0) / h * (ROWS - 1)))
            img[r, c] = 1
    return img.ravel()

def load(listfile):
    X, y = [], []
    for line in open(os.path.join(ROOT, listfile)).read().split():
        d = np.loadtxt(os.path.join(ROOT, line), usecols=(0, 3, 4, 5, 6), ndmin=2)
        y.append(int(d[0, 0]) - 1); X.append(rasterize(d[:, 1:5]))
    return np.array(X), np.array(y)

Xl, yl = load("learn.list"); Xt, yt = load("test.list")
print("learn", Xl.shape, "test", Xt.shape)

Xtr, Xva, ytr, yva = train_test_split(Xl, yl, test_size=0.2, stratify=yl, random_state=42)
sc = StandardScaler().fit(Xtr)
Xtr_s, Xva_s, Xt_s = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xt)
print("train", Xtr.shape, "val", Xva.shape, "test", Xt.shape)

# пример картинок
fig, ax = plt.subplots(2, 5, figsize=(10, 5))
for i, a in enumerate(ax.ravel()):
    idx = np.where(yl == i)[0][0]; a.imshow(Xl[idx].reshape(ROWS, COLS)[::-1], cmap="gray_r"); a.set_title(LETTERS[i]); a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/samples.png", dpi=120); plt.close()

def acc(m, X, y): return accuracy_score(y, m.predict(X))
res = {}
SEEDS = [0, 1, 2]

p0 = Perceptron(random_state=0).fit(Xtr_s, ytr)
m0 = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=0).fit(Xtr_s, ytr)
base = {"Perceptron": p0, "MLPClassifier": m0}
base_rows = [(n, acc(m, Xtr_s, ytr), acc(m, Xva_s, yva), acc(m, Xt_s, yt)) for n, m in base.items()]
print(pd.DataFrame(base_rows, columns=["model", "train", "val", "test"]))

rows = []
for eta0, alpha, pen in itertools.product([0.001, 0.01, 0.1, 1, 10], [0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1], ["l2", "l1", "elasticnet"]):
    ms = [Perceptron(eta0=eta0, alpha=alpha, penalty=pen, max_iter=1000, random_state=sd).fit(Xtr_s, ytr) for sd in SEEDS]
    rows.append(dict(eta0=eta0, alpha=alpha, penalty=pen, train=np.mean([acc(m, Xtr_s, ytr) for m in ms]),
                     val=np.mean([acc(m, Xva_s, yva) for m in ms]), val_std=np.std([acc(m, Xva_s, yva) for m in ms])))
P = pd.DataFrame(rows); P.to_csv(f"{OUT}/perceptron_grid.csv", index=False)
bestP = P.sort_values(["val", "val_std"], ascending=[False, True]).iloc[0]; print("BEST Perceptron\n", bestP)

rows = []
for solver, lr, alpha in itertools.product(["sgd", "adam", "lbfgs"], [0.0001, 0.001, 0.01, 0.1, 0.5], [0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]):
    kw = dict(hidden_layer_sizes=(100,), solver=solver, alpha=alpha, max_iter=500)
    if solver != "lbfgs": kw["learning_rate_init"] = lr
    elif lr != 0.001: continue
    ms = [MLPClassifier(random_state=sd, **kw).fit(Xtr_s, ytr) for sd in SEEDS]
    rows.append(dict(solver=solver, lr=lr if solver != "lbfgs" else np.nan, alpha=alpha, train=np.mean([acc(m, Xtr_s, ytr) for m in ms]),
                     val=np.mean([acc(m, Xva_s, yva) for m in ms]), val_std=np.std([acc(m, Xva_s, yva) for m in ms]), n_iter=np.mean([m.n_iter_ for m in ms])))
M = pd.DataFrame(rows); M.to_csv(f"{OUT}/mlp_grid.csv", index=False)
bestM = M.sort_values(["val", "val_std"], ascending=[False, True]).iloc[0]; print("BEST MLP\n", bestM)

rows = []
for act, hl in itertools.product(["relu", "tanh", "logistic"], [(10,), (50,), (100,), (200,), (100, 50), (100, 100)]):
    ms = [MLPClassifier(hidden_layer_sizes=hl, activation=act, solver=bestM.solver, alpha=bestM.alpha,
                      **({"learning_rate_init": bestM.lr} if bestM.solver != "lbfgs" else {}), max_iter=500, random_state=sd).fit(Xtr_s, ytr) for sd in SEEDS]
    rows.append(dict(activation=act, hidden=str(hl), train=np.mean([acc(m, Xtr_s, ytr) for m in ms]), val=np.mean([acc(m, Xva_s, yva) for m in ms]), val_std=np.std([acc(m, Xva_s, yva) for m in ms])))
A = pd.DataFrame(rows); A.to_csv(f"{OUT}/mlp_arch.csv", index=False); print(A.sort_values("val", ascending=False).head(8)); print(M.sort_values("val", ascending=False).head(10)); print(P.sort_values("val", ascending=False).head(10))
bestA = A.sort_values(["val", "val_std"], ascending=[False, True]).iloc[0]

def seeds_eval(make):
    v = []; t = []
    for s in range(5):
        m = make(s).fit(Xtr_s, ytr); v.append(acc(m, Xva_s, yva)); t.append(acc(m, Xt_s, yt))
    return np.mean(v), np.std(v), np.mean(t), np.std(t)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for eta0, g in P[P.penalty == "l2"].groupby("eta0"): ax[0].semilogx(g.alpha.replace(0, 1e-6), g.val, "o-", label=f"eta0={eta0}")
ax[0].set(xlabel="alpha (регуляризация, 0 показан как 1e-6)", ylabel="accuracy на validation", title="Perceptron: alpha, penalty=l2"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
for pen, g in P.groupby("penalty"): ax[1].semilogx(g.groupby("alpha").val.max().index.to_series().replace(0, 1e-6), g.groupby("alpha").val.max().values, "o-", label=pen)
ax[1].set(xlabel="alpha", ylabel="лучшая accuracy на validation", title="Perceptron: тип регуляризации"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/perceptron.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for i, solver in enumerate(["sgd", "adam"]):
    g = M[M.solver == solver]; piv = g[g.alpha == bestM.alpha] if False else g
    for alpha, gg in g.groupby("alpha"): ax[i].semilogx(gg.lr, gg.val, "o-", label=f"alpha={alpha}")
    ax[i].set(xlabel="learning_rate_init", ylabel="accuracy на validation", title=f"MLP, solver={solver}"); ax[i].legend(fontsize=7); ax[i].grid(alpha=.3)
for solver, g in M.groupby("solver"):
    b = g.groupby("alpha").val.max(); ax[2].semilogx(b.index.to_series().replace(0, 1e-6), b.values, "o-", label=solver)
ax[2].set(xlabel="alpha (L2)", ylabel="лучшая accuracy на validation", title="MLP: функция оптимизации и регуляризация"); ax[2].legend(); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/mlp.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for solver in ["sgd", "adam"]:
    for lr in [0.001, 0.01, 0.1]:
        m = MLPClassifier(hidden_layer_sizes=(100,), solver=solver, learning_rate_init=lr, alpha=1e-4, max_iter=300, random_state=0).fit(Xtr_s, ytr)
        ax[0].plot(m.loss_curve_, label=f"{solver}, lr={lr}")
ax[0].set(xlabel="эпоха", ylabel="loss", title="Кривые обучения MLP"); ax[0].set_yscale("log"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
a = A.pivot(index="hidden", columns="activation", values="val"); a.plot.bar(ax=ax[1]); ax[1].set(title="MLP: активация и архитектура", ylabel="accuracy на validation", ylim=(a.values.min() - .02, 1)); ax[1].tick_params(axis="x", rotation=30); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/mlp_curves.png", dpi=130); plt.close()

pbest = Perceptron(eta0=bestP.eta0, alpha=bestP.alpha, penalty=bestP.penalty, max_iter=1000, random_state=0)
mkw = dict(hidden_layer_sizes=eval(bestA.hidden), activation=bestA.activation, solver=bestM.solver, alpha=bestM.alpha, max_iter=500)
if bestM.solver != "lbfgs": mkw["learning_rate_init"] = bestM.lr
mbest = MLPClassifier(random_state=0, **mkw)
final = {}
for name, m, mk in [("Perceptron (best)", pbest, lambda s: Perceptron(eta0=bestP.eta0, alpha=bestP.alpha, penalty=bestP.penalty, max_iter=1000, random_state=s)),
                    ("MLPClassifier (best)", mbest, lambda s: MLPClassifier(random_state=s, **mkw))]:
    m.fit(Xtr_s, ytr); final[name] = m
    sv = seeds_eval(mk)
    print(f"{name}: train={acc(m,Xtr_s,ytr):.4f} val={acc(m,Xva_s,yva):.4f} test={acc(m,Xt_s,yt):.4f}  5seeds val={sv[0]:.4f}±{sv[1]:.4f} test={sv[2]:.4f}±{sv[3]:.4f}")
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
for a_, (n, m) in zip(ax, final.items()):
    ConfusionMatrixDisplay(confusion_matrix(yt, m.predict(Xt_s)), display_labels=LETTERS).plot(ax=a_, colorbar=False, cmap="Blues"); a_.set_title(f"{n}\ntest acc={acc(m,Xt_s,yt):.3f}")
plt.tight_layout(); plt.savefig(f"{OUT}/confusion.png", dpi=120); plt.close()

for n, mk in [("Perceptron", Perceptron(random_state=0)), ("MLP", MLPClassifier(max_iter=500, random_state=0))]:
    m = mk.fit(Xtr, ytr); print(f"{n} БЕЗ scaling: val={acc(m,Xva,yva):.4f} test={acc(m,Xt,yt):.4f}")
