import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FAJL = "data.csv"
FAJL_FILTR = "data_filtered.csv"


def funkciya(x1, x2):
    return 5 * np.log(x1) * x2 ** 2


def sozdat_csv():
    x1, x2 = np.meshgrid(np.linspace(0.5, 5, 25), np.linspace(0, 3, 25))
    df = pd.DataFrame({"x1": x1.ravel(), "x2": x2.ravel()})
    df["y"] = funkciya(df["x1"], df["x2"])
    df.to_csv(FAJL, index=False)


def postroit_grafiki(df):
    x2_const = df["x2"].unique()[12]
    x1_const = df["x1"].unique()[12]
    sech1 = df[df["x2"] == x2_const]
    sech2 = df[df["x1"] == x1_const]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(sech1["x1"], sech1["y"], "o-")
    ax1.set(title=f"y(x1) при x2 = {x2_const:.2f}", xlabel="x1", ylabel="y")
    ax2.plot(sech2["x2"], sech2["y"], "o-", color="tab:orange")
    ax2.set(title=f"y(x2) при x1 = {x1_const:.2f}", xlabel="x2", ylabel="y")
    ax1.grid(alpha=0.3)
    ax2.grid(alpha=0.3)
    plt.tight_layout()


def statistika(df):
    print(df.agg(["mean", "min", "max"]).T.round(4))


def filtr_i_sohranenie(df):
    maska = (df["x1"] < df["x1"].mean()) | (df["x2"] < df["x2"].mean())
    df[maska].to_csv(FAJL_FILTR, index=False)
    print(f"В {FAJL_FILTR} сохранено строк: {maska.sum()} из {len(df)}")


def postroit_3d(df):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    ax.plot_trisurf(df["x1"], df["x2"], df["y"], cmap="viridis")
    ax.scatter(df["x1"], df["x2"], df["y"], c="k", s=3)
    ax.set(title="y = 5·ln(x1)·x2²", xlabel="x1", ylabel="x2", zlabel="y")


sozdat_csv()
df = pd.read_csv(FAJL)
postroit_grafiki(df)
statistika(df)
filtr_i_sohranenie(df)
postroit_3d(df)
plt.show()