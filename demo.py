"""
Визуализация результатов PSO + Simulated Annealing.

Создаёт:
    img/contour.png
    img/convergence.png
    img/boxplot.png
    img/surface.png

Запуск:
    python demo.py --func schaffer2 --runs 30
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import optimizer as OPT
from functions import get_function
from run import run_once


os.makedirs("img", exist_ok=True)


def grid(tf, n=300):
    """Создание сетки значений функции."""

    x1 = np.linspace(*tf.bounds[0], n)
    x2 = np.linspace(*tf.bounds[1], n)

    X1, X2 = np.meshgrid(x1, x2)

    Z = np.apply_along_axis(
        tf,
        0,
        np.stack([X1, X2])
    )

    return X1, X2, Z


def plot_contour(tf, res, X1, X2, Z):
    """Контурный график и положения частиц."""

    fig, ax = plt.subplots(figsize=(7, 6))

    shifted = Z - Z.min() + 1e-9

    contour = ax.contourf(
        X1,
        X2,
        np.log10(shifted),
        levels=40,
        cmap="viridis"
    )

    fig.colorbar(
        contour,
        ax=ax,
        label="lg(f − min f + 1e−9)"
    )

    snapshots = res.get("snapshots", [])

    colors = plt.cm.autumn(
        np.linspace(0, 1, max(1, len(snapshots)))
    )

    for (nfe, name, points), color in zip(snapshots, colors):
        ax.scatter(
            points[:, 0],
            points[:, 1],
            s=12,
            color=color,
            edgecolor="black",
            linewidth=0.3,
            label=f"{name}, NFE={nfe}"
        )

    for point in tf.x_star:
        ax.plot(
            point[0],
            point[1],
            "w*",
            markersize=14,
            markeredgecolor="black",
            label="глобальный минимум"
        )

    ax.plot(
        res["x"][0],
        res["x"][1],
        "rx",
        markersize=12,
        markeredgewidth=2.5,
        label="найденное решение"
    )

    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(f"{tf.title}: положение частиц")
    ax.legend(fontsize=7, loc="best")

    fig.tight_layout()
    fig.savefig("img/contour.png", dpi=150)
    plt.close(fig)


def plot_convergence(tf, res):
    """График изменения ошибки."""

    history = np.asarray(
        res["history"],
        dtype=float
    )

    error = np.maximum(
        (history - tf.f_star) / max(1.0, abs(tf.f_star)),
        1e-12
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.semilogy(
        np.arange(1, len(error) + 1),
        error,
        linewidth=1.5
    )

    for nfe, name in res.get("switches", []):
        ax.axvline(
            nfe,
            color="gray",
            linestyle="--",
            linewidth=1
        )

        ax.text(
            nfe,
            0.96,
            name,
            rotation=90,
            va="top",
            ha="right",
            fontsize=8,
            transform=ax.get_xaxis_transform()
        )

    ax.axhline(
        tf.eps,
        color="red",
        linestyle=":",
        label="порог успеха ε"
    )

    ax.set_xlabel("Количество вычислений функции")
    ax.set_ylabel("Нормированная ошибка")
    ax.set_title("Сходимость алгоритма")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    fig.tight_layout()
    fig.savefig("img/convergence.png", dpi=150)
    plt.close(fig)


def plot_box(tf, runs, nfe, variants):
    """Сравнение гибрида и отдельных компонентов."""

    data = []
    labels = []

    for label, params in variants:
        errors = []
        successes = []

        for seed in range(1, runs + 1):
            old_defaults = dict(OPT.DEFAULTS)
            OPT.DEFAULTS.update(params)

            try:
                output, _ = run_once(
                    tf,
                    seed,
                    nfe
                )
            finally:
                OPT.DEFAULTS.clear()
                OPT.DEFAULTS.update(old_defaults)

            errors.append(
                np.log10(max(output["e"], 1e-12))
            )

            successes.append(output["success"])

        data.append(errors)
        labels.append(label)

        print(
            f"{label}: "
            f"доля успешных запусков = "
            f"{np.mean(successes):.2f}"
        )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.boxplot(data)

    ax.set_xticks(
        range(1, len(labels) + 1),
        labels
    )

    ax.axhline(
        np.log10(tf.eps),
        color="red",
        linestyle=":",
        label="порог успеха ε"
    )

    ax.set_ylabel("lg нормированной ошибки")
    ax.set_title(
        f"Сравнение методов, {runs} запусков"
    )

    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig("img/boxplot.png", dpi=150)
    plt.close(fig)


def plot_surface(X1, X2, Z, tf):
    """Трёхмерная поверхность тестовой функции."""

    fig = plt.figure(figsize=(7, 5.5))
    ax = fig.add_subplot(projection="3d")

    step = slice(None, None, 3)

    ax.plot_surface(
        X1[step, step],
        X2[step, step],
        Z[step, step],
        cmap="viridis",
        linewidth=0,
        antialiased=True
    )

    ax.set_title(tf.title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("f(x1, x2)")

    fig.tight_layout()
    fig.savefig("img/surface.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--func",
        default="schaffer2"
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=30
    )

    parser.add_argument(
        "--nfe",
        type=int,
        default=10_000
    )

    args = parser.parse_args()

    tf = get_function(args.func)

    output, result = run_once(
        tf,
        seed=1,
        nfe=args.nfe
    )

    print("\nРезультат одного запуска")
    print("------------------------")
    print(
        f"x = ({output['x1']:.6f}, {output['x2']:.6f})"
    )
    print(f"f(x) = {output['f']:.10g}")
    print(f"Ошибка = {output['e']:.10g}")
    print(f"NFE = {output['nfe']}")
    print(f"Время = {output['time_s']:.4f} с")
    print(f"Успех = {output['success']}")

    X1, X2, Z = grid(tf)

    plot_contour(tf, result, X1, X2, Z)
    plot_convergence(tf, result)
    plot_surface(X1, X2, Z, tf)

    variants = [
        ("PSO + SA", {}),
        ("Только PSO", {"use_sa": False}),
        ("Только SA", {"use_pso": False, "use_sa": True}),
    ]

    print("\nСравнение методов")
    print("-----------------")

    plot_box(
        tf,
        args.runs,
        args.nfe,
        variants
    )

    print("\nГрафики сохранены в папке img/")