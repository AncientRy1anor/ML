import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error

SEED = 42
FAJL_DANNYE = "ticdata2000.txt"
FAJL_SLOVAR = "dictionary.txt"
DOLYA_TEST = 0.3
CHISLO_PRIZNAKOV = 5
MAX_STEPEN = 6


def zagruzit_dannye():
    imena = []
    for stroka in open(FAJL_SLOVAR, encoding="latin-1"):
        m = re.match(r"^(\d+)\s+([A-Z0-9_]+)\s", stroka)
        if m and int(m.group(1)) == len(imena) + 1:
            imena.append(m.group(2))
    return pd.read_csv(FAJL_DANNYE, sep="\t", header=None, names=imena)


def razdelit_vyborku(X, y, dolya_test, seed):
    rng = np.random.default_rng(seed)
    poryadok = rng.permutation(len(X))
    n_test = int(len(X) * dolya_test)
    test_idx, train_idx = poryadok[:n_test], poryadok[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def otsenka(model, X_tr, X_te, y_tr, y_te):
    p_tr, p_te = model.predict(X_tr), model.predict(X_te)
    return {
        "R2 train": r2_score(y_tr, p_tr), "R2 test": r2_score(y_te, p_te),
        "RMSE train": mean_squared_error(y_tr, p_tr) ** 0.5,
        "RMSE test": mean_squared_error(y_te, p_te) ** 0.5,
    }


def polinom_model(stepen, regressor):
    return make_pipeline(PolynomialFeatures(stepen, include_bias=False),
                         StandardScaler(), regressor)


def risunok_krivye(x, tr, te, zagolovok, podpis_x, imya_fajla, log_x=False, ylim=None):
    plt.figure(figsize=(7, 4.5))
    plt.plot(x, tr, "o-", label="обучающая выборка")
    plt.plot(x, te, "s-", label="тестовая выборка")
    if log_x:
        plt.xscale("log")
    if ylim:
        plt.ylim(*ylim)
    plt.xlabel(podpis_x)
    plt.ylabel("R² (точность модели)")
    plt.title(zagolovok)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(imya_fajla, dpi=150)


def main():
    df = zagruzit_dannye()
    print(f"Данные: {df.shape[0]} строк, {df.shape[1] - 1} признаков, цель: {df.columns[-1]}")
    print("Доля клиентов с полисом CARAVAN:", round(df["CARAVAN"].mean(), 4))

    X = df.drop(columns="CARAVAN").to_numpy(dtype=float)
    y = df["CARAVAN"].to_numpy(dtype=float)
    imena = list(df.columns[:-1])

    X_tr, X_te, y_tr, y_te = razdelit_vyborku(X, y, DOLYA_TEST, SEED)
    print(f"Обучающая: {len(X_tr)}, тестовая: {len(X_te)}")

    lin = LinearRegression().fit(X_tr, y_tr)
    r = otsenka(lin, X_tr, X_te, y_tr, y_te)
    print("\nЛинейная регрессия (все 85 признаков):")
    for k, v in r.items():
        print(f"  {k}: {v:.4f}")

    base = np.full_like(y_te, y_tr.mean())
    print(f"  (константная модель: RMSE test = {mean_squared_error(y_te, base) ** 0.5:.4f})")

    corr = np.abs([np.corrcoef(X_tr[:, j], y_tr)[0, 1] if X_tr[:, j].std() > 0 else 0
                   for j in range(X_tr.shape[1])])
    top = np.argsort(corr)[::-1][:CHISLO_PRIZNAKOV]
    print("\nПризнаки для полиномиальной модели:", [imena[j] for j in top])
    Xp_tr, Xp_te = X_tr[:, top], X_te[:, top]

    stepeni = list(range(1, MAX_STEPEN + 1))
    r2_tr, r2_te = [], []
    for d in stepeni:
        m = polinom_model(d, LinearRegression()).fit(Xp_tr, y_tr)
        o = otsenka(m, Xp_tr, Xp_te, y_tr, y_te)
        r2_tr.append(o["R2 train"])
        r2_te.append(o["R2 test"])
        print(f"  степень {d}: R2 train = {o['R2 train']:.4f}, R2 test = {o['R2 test']:.4f}")
    risunok_krivye(stepeni, r2_tr, r2_te, "Полиномиальная регрессия: точность от степени",
                   "Степень полинома (значения ниже -1 не показаны)", "lab03_polinom.png",
                   ylim=(-1, 0.2))

    d_reg = MAX_STEPEN
    alphas = np.logspace(-4, 6, 21)
    itog = {}
    for imya, klass in (("Ridge", Ridge), ("Lasso", Lasso)):
        tr, te = [], []
        for a in alphas:
            kw = {"max_iter": 20000} if klass is Lasso else {}
            m = polinom_model(d_reg, klass(alpha=a, **kw)).fit(Xp_tr, y_tr)
            o = otsenka(m, Xp_tr, Xp_te, y_tr, y_te)
            tr.append(o["R2 train"])
            te.append(o["R2 test"])
        itog[imya] = (tr, te)
        i = int(np.argmax(te))
        print(f"\n{imya} (полином степени {d_reg}): лучший alpha = {alphas[i]:.4g}, "
              f"R2 train = {tr[i]:.4f}, R2 test = {te[i]:.4f}")
        risunok_krivye(alphas, tr, te,
                       f"{imya}: точность от коэффициента регуляризации (степень {d_reg})",
                       "alpha (коэффициент регуляризации)", f"lab03_{imya.lower()}.png",
                       log_x=True, ylim=(-0.15, max(tr) + 0.02))

    tr, te = [], []
    for a in alphas:
        m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(X_tr, y_tr)
        o = otsenka(m, X_tr, X_te, y_tr, y_te)
        tr.append(o["R2 train"])
        te.append(o["R2 test"])
    i = int(np.argmax(te))
    print(f"\nRidge, линейная модель по всем признакам: лучший alpha = {alphas[i]:.4g}, "
          f"R2 train = {tr[i]:.4f}, R2 test = {te[i]:.4f}")
    risunok_krivye(alphas, tr, te, "Ridge: все 85 признаков (степень 1)",
                   "alpha (коэффициент регуляризации)", "lab03_ridge_all.png", log_x=True)

    plt.show()


if __name__ == "__main__":
    main()
