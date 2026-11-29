import sys, json, os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) == 1:
    import subprocess
    _data = os.path.join(HERE, "water-treatment.data")
    for _out, _mode in (("A_zscore", "none"), ("B_clip", "clip")):
        subprocess.run([sys.executable, os.path.abspath(__file__), _data, os.path.join(HERE, "out", _out), _mode], check=True)
    sys.exit(0)
data_path, out = sys.argv[1], sys.argv[2]
MODE = sys.argv[3] if len(sys.argv) > 3 else "none"  # none | clip
os.makedirs(out, exist_ok=True)
RS = 42
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": .3})

names = ["Q-E","ZN-E","PH-E","DBO-E","DQO-E","SS-E","SSV-E","SED-E","COND-E","PH-P","DBO-P","SS-P","SSV-P",
         "SED-P","COND-P","PH-D","DBO-D","DQO-D","SS-D","SSV-D","SED-D","COND-D","PH-S","DBO-S","DQO-S",
         "SS-S","SSV-S","SED-S","COND-S","RD-DBO-P","RD-SS-P","RD-SED-P","RD-DBO-S","RD-DQO-S","RD-DBO-G",
         "RD-DQO-G","RD-SS-G","RD-SED-G"]
raw = pd.read_csv(data_path, header=None, na_values="?")
dates = raw.iloc[:, 0]
X = raw.iloc[:, 1:]
X.columns = names
info = {"n": int(X.shape[0]), "p": int(X.shape[1]),
        "missing_total": int(X.isna().sum().sum()),
        "missing_share": float(X.isna().sum().sum() / X.size),
        "missing_by_col": {k: int(v) for k, v in X.isna().sum().items() if v > 0}}

# ---------- Предобработка ----------
X_imp = SimpleImputer(strategy="median").fit_transform(X)
scaler = StandardScaler()
Xs = scaler.fit_transform(X_imp)
info["mode"] = MODE
info["n_outlier_rows_|z|>3_any"] = int((np.abs(Xs) > 3).any(1).sum())
info["n_outlier_rows_|z|>5_any"] = int((np.abs(Xs) > 5).any(1).sum())
if MODE == "clip":
    Xs = np.clip(Xs, -3, 3)
info["scaled_mean_max_abs"] = float(np.abs(Xs.mean(0)).max())
info["scaled_std_range"] = [float(Xs.std(0).min()), float(Xs.std(0).max())]

# Эффект масштабирования (для отчёта): диапазоны до/после
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].boxplot(X_imp, showfliers=False); ax[0].set_yscale("symlog"); ax[0].set_title("До масштабирования (symlog)")
ax[1].boxplot(Xs, showfliers=False); ax[1].set_title("После StandardScaler")
for a in ax: a.set_xlabel("признак №")
plt.tight_layout(); plt.savefig(f"{out}/01_scaling.png"); plt.close()

pca = PCA(random_state=RS).fit(Xs)
Z = PCA(n_components=2, random_state=RS).fit_transform(Xs)
cum = np.cumsum(pca.explained_variance_ratio_)
info["pca_var_2"] = float(cum[1]); info["pca_n_90"] = int(np.argmax(cum >= .9) + 1)

def metrics(Xm, lab, mask=None):
    if mask is not None:
        Xm, lab = Xm[mask], lab[mask]
    if len(set(lab)) < 2:
        return dict(sil=np.nan, ch=np.nan, db=np.nan)
    return dict(sil=silhouette_score(Xm, lab), ch=calinski_harabasz_score(Xm, lab), db=davies_bouldin_score(Xm, lab))

ks = range(2, 11)
res = {}

# ---------- 1. KMeans ----------
km = []
for k in ks:
    m = KMeans(n_clusters=k, n_init=20, random_state=RS).fit(Xs)
    km.append(dict(k=k, inertia=m.inertia_, **metrics(Xs, m.labels_)))
km = pd.DataFrame(km); res["kmeans"] = km
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(km.k, km.inertia, "o-"); ax[0].set_title("KMeans: метод локтя (inertia)")
ax[1].plot(km.k, km.sil, "o-g"); ax[1].set_title("KMeans: силуэт")
ax[2].plot(km.k, km.db, "o-r"); ax[2].set_title("KMeans: индекс Дэвиса–Болдина (меньше — лучше)")
for a in ax: a.set_xlabel("k")
plt.tight_layout(); plt.savefig(f"{out}/02_kmeans.png"); plt.close()

# ---------- 2. Agglomerative ----------
ag = []
for link in ["ward", "complete", "average", "single"]:
    for k in ks:
        lab = AgglomerativeClustering(n_clusters=k, linkage=link).fit_predict(Xs)
        ag.append(dict(linkage=link, k=k, min_size=int(np.bincount(lab).min()), **metrics(Xs, lab)))
ag = pd.DataFrame(ag); res["agglo"] = ag
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for link, g in ag.groupby("linkage"):
    ax[0].plot(g.k, g.sil, "o-", label=link); ax[1].plot(g.k, g.db, "o-", label=link)
ax[0].set_title("Agglomerative: силуэт"); ax[1].set_title("Agglomerative: Дэвис–Болдин")
for a in ax: a.set_xlabel("k"); a.legend()
plt.tight_layout(); plt.savefig(f"{out}/03_agglo.png"); plt.close()

# дендрограмма (ward)
from scipy.cluster.hierarchy import linkage as sp_link, dendrogram
fig = plt.figure(figsize=(11, 4))
dendrogram(sp_link(Xs, "ward"), truncate_mode="lastp", p=30, no_labels=True)
plt.title("Дендрограмма (Ward, 30 последних объединений)"); plt.ylabel("расстояние")
plt.tight_layout(); plt.savefig(f"{out}/03b_dendrogram.png"); plt.close()

# ---------- 3. DBSCAN ----------
nn = NearestNeighbors(n_neighbors=5).fit(Xs)
kd = np.sort(nn.kneighbors(Xs)[0][:, -1])
plt.figure(figsize=(6, 4)); plt.plot(kd); plt.title("k-distance (k=5) для выбора eps")
plt.xlabel("объекты (по возрастанию)"); plt.ylabel("расстояние до 5-го соседа")
plt.tight_layout(); plt.savefig(f"{out}/04_kdist.png"); plt.close()

db = []
for eps in np.arange(2.0, 12.01, 0.5):
    for ms in [3, 5, 8, 12, 20]:
        lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(Xs)
        ncl = len(set(lab)) - (1 if -1 in lab else 0)
        noise = float((lab == -1).mean())
        mt = metrics(Xs, lab, mask=lab != -1) if ncl >= 2 else dict(sil=np.nan, ch=np.nan, db=np.nan)
        msz = int(np.bincount(lab[lab != -1]).min()) if ncl >= 1 else 0
        db.append(dict(eps=round(eps, 1), min_samples=ms, n_clusters=ncl, noise=noise, min_size=msz, **mt))
db = pd.DataFrame(db); res["dbscan"] = db
piv = db.pivot(index="min_samples", columns="eps", values="sil")
fig, ax = plt.subplots(figsize=(10, 3.5))
im = ax.imshow(piv.values, aspect="auto", cmap="viridis")
ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns)
ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
ax.set_xlabel("eps"); ax.set_ylabel("min_samples"); ax.set_title("DBSCAN: силуэт (без шума), пусто = <2 кластеров")
ax.grid(False); plt.colorbar(im); plt.tight_layout(); plt.savefig(f"{out}/05_dbscan_grid.png"); plt.close()

# ---------- 4. Gaussian Mixture ----------
gm = []
for cov in ["full", "diag", "tied", "spherical"]:
    for k in ks:
        m = GaussianMixture(n_components=k, covariance_type=cov, n_init=3, random_state=RS).fit(Xs)
        lab = m.predict(Xs)
        gm.append(dict(cov=cov, k=k, bic=m.bic(Xs), min_size=int(np.bincount(lab, minlength=k).min()), **metrics(Xs, lab)))
gm = pd.DataFrame(gm); res["gmm"] = gm
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for cov, g in gm.groupby("cov"):
    ax[0].plot(g.k, g.bic, "o-", label=cov); ax[1].plot(g.k, g.sil, "o-", label=cov)
ax[0].set_title("GMM: BIC"); ax[1].set_title("GMM: силуэт")
for a in ax: a.set_xlabel("k"); a.legend()
plt.tight_layout(); plt.savefig(f"{out}/06_gmm.png"); plt.close()

# ---------- Сводка: лучший вариант каждого алгоритма ----------
def pick(df, cond):
    ok = df[cond]
    if len(ok) == 0:  # нет конфигураций, удовлетворяющих правилу -> берём с максимальным min_size
        ok = df[df.min_size == df.min_size.max()]
        info.setdefault("fallback", []).append(True)
    return ok.loc[ok.sil.idxmax()].to_dict()
MIN = int(np.ceil(0.05 * len(Xs)))  # кластер должен содержать >=5% объектов
info["min_cluster_size_rule"] = MIN
km_sizes = []
for k in ks:
    km_sizes.append(int(np.bincount(KMeans(n_clusters=k, n_init=20, random_state=RS).fit_predict(Xs)).min()))
km["min_size"] = km_sizes
best = {}
best["KMeans"] = pick(km, km.min_size >= MIN)
best_unconstrained = {"KMeans": km.loc[km.sil.idxmax()].to_dict(), "Agglomerative": ag.loc[ag.sil.idxmax()].to_dict()}
best["Agglomerative"] = pick(ag, ag.min_size >= MIN)
d_ok = db[(db.n_clusters >= 2) & (db.noise <= 0.30) & (db.min_size >= MIN)]
if len(d_ok) == 0:  # нет разбиения, удовлетворяющего правилу 5% -> ослабленное условие (только шум <=30%)
    d_ok = db[(db.n_clusters >= 2) & (db.noise <= 0.30)]
    info["dbscan_relaxed"] = True
best["DBSCAN"] = d_ok.loc[d_ok.sil.idxmax()].to_dict() if len(d_ok) else {}
info["dbscan_valid_configs"] = int(len(db[(db.n_clusters >= 2) & (db.noise <= 0.30) & (db.min_size >= MIN)]))
best["GMM"] = pick(gm, gm.min_size >= MIN)

fit = {}
km_b = KMeans(n_clusters=int(best["KMeans"]["k"]), n_init=20, random_state=RS).fit(Xs); fit["KMeans"] = km_b.labels_
fit["Agglomerative"] = AgglomerativeClustering(n_clusters=int(best["Agglomerative"]["k"]),
                                               linkage=best["Agglomerative"]["linkage"]).fit_predict(Xs)
if best["DBSCAN"]:
    fit["DBSCAN"] = DBSCAN(eps=best["DBSCAN"]["eps"], min_samples=int(best["DBSCAN"]["min_samples"])).fit_predict(Xs)
fit["GMM"] = GaussianMixture(n_components=int(best["GMM"]["k"]), covariance_type=best["GMM"]["cov"],
                             n_init=3, random_state=RS).fit(Xs).predict(Xs)

fig, axs = plt.subplots(2, 2, figsize=(12, 9))
for ax, (nm, lab) in zip(axs.ravel(), fit.items()):
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=lab, cmap="tab10", s=14)
    ax.set_title(f"{nm}: {len(set(lab)) - (1 if -1 in lab else 0)} кл." + (f", шум {np.mean(lab==-1):.0%}" if -1 in lab else ""))
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
plt.suptitle("Лучшие разбиения в проекции на 2 главные компоненты"); plt.tight_layout()
plt.savefig(f"{out}/07_best_pca.png"); plt.close()

summary = []
for nm, lab in fit.items():
    ncl = len(set(lab)) - (1 if -1 in lab else 0)
    mt = metrics(Xs, lab, mask=(lab != -1) if -1 in lab else None)
    sizes = np.bincount(lab[lab != -1]).tolist()
    summary.append(dict(algorithm=nm, n_clusters=ncl, noise=float((lab == -1).mean()), sizes=sizes, **mt))
summary = pd.DataFrame(summary)

# Профиль кластеров лучшего алгоритма (по силуэту среди разумных)
summary["valid"] = [min(z) >= MIN if len(z) else False for z in summary["sizes"]]
_v = summary[summary.valid] if summary.valid.any() else summary
top = _v.loc[_v.sil.idxmax(), "algorithm"]
prof_lab = fit[top]
prof = pd.DataFrame(Xs, columns=names).assign(cl=prof_lab).query("cl != -1").groupby("cl").mean()
fig, ax = plt.subplots(figsize=(13, 3 + .5 * len(prof)))
im = ax.imshow(prof.values, aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=7)
ax.set_yticks(range(len(prof))); ax.set_yticklabels([f"кл. {i}" for i in prof.index]); ax.grid(False)
plt.colorbar(im, label="среднее (z-оценка)"); ax.set_title(f"Профиль кластеров ({top}) по стандартизованным признакам")
plt.tight_layout(); plt.savefig(f"{out}/08_profile.png"); plt.close()
# характерные признаки
chars = {int(c): {"high": prof.loc[c].nlargest(4).round(2).to_dict(), "low": prof.loc[c].nsmallest(4).round(2).to_dict()} for c in prof.index}

# Устойчивость: ARI между алгоритмами
from sklearn.metrics import adjusted_rand_score
algs = list(fit)
ari = pd.DataFrame([[adjusted_rand_score(fit[a], fit[b]) for b in algs] for a in algs], index=algs, columns=algs)

# KMeans на одинаковых k=2..4 с/без масштабирования (показать эффект scaling)
raw_sil = {}
for k in (2, 3, 4):
    l_raw = KMeans(n_clusters=k, n_init=20, random_state=RS).fit_predict(X_imp)
    l_sc = KMeans(n_clusters=k, n_init=20, random_state=RS).fit_predict(Xs)
    raw_sil[k] = dict(raw_sil_on_scaled=float(silhouette_score(Xs, l_raw)), scaled_sil=float(silhouette_score(Xs, l_sc)),
                      ari=float(adjusted_rand_score(l_raw, l_sc)))

for nm, d in res.items(): d.to_csv(f"{out}/table_{nm}.csv", index=False)
summary.to_csv(f"{out}/table_summary.csv", index=False)
json.dump(dict(info=info, best={k: {kk: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                                    for kk, v in d.items()} for k, d in best.items()},
               unconstrained={k:{kk:(float(v) if isinstance(v,(int,float,np.floating,np.integer)) else v) for kk,v in d.items()} for k,d in best_unconstrained.items()}, summary=summary.to_dict("records"), ari=ari.round(3).to_dict(), chars=chars, top=top,
               raw_vs_scaled=raw_sil, kdist_quantiles={q: float(np.quantile(kd, q)) for q in (.5, .9, .95)},
               pca_cum=cum[:10].round(3).tolist()),
          open(f"{out}/results.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(info, indent=1, ensure_ascii=False))
print(summary.round(3).to_string())
print(ari.round(2))
print("top:", top); print(json.dumps(raw_sil, indent=1))
print(km.round(3).to_string())
print(ag.sort_values("sil", ascending=False).head(8).round(3).to_string())
print(db.dropna(subset=["sil"]).sort_values("sil", ascending=False).head(8).round(3).to_string())
print(gm.sort_values("bic").head(5).round(1).to_string())