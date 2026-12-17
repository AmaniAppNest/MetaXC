"""Plot PBE surrogate predictions for different training coverage strategies."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


INPUT_PATH = Path("data/processed/coverage_training_comparison.npz")
OUTPUT_PATH = Path("data/processed/coverage_training_comparison.png")


def main():
    with np.load(INPUT_PATH) as data:
        s = data["s"]
        reference = data["reference"]
        predictions = {
            "Uniform (0-10)": data["uniform"],
            "Low-gradient (0-2)": data["low_gradient"],
            "Restricted (0-5)": data["restricted"],
        }

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

    axes[0].plot(s, reference, label="Analytical PBE", linewidth=2.5)

    for label, prediction in predictions.items():
        axes[0].plot(s, prediction, label=label, linestyle="--")

    axes[0].set_ylabel(r"Exchange enhancement $F_x(s)$")
    axes[0].set_title("Effect of Training Coverage on PBE Surrogate")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    for label, prediction in predictions.items():
        error = np.abs(prediction - reference)
        axes[1].plot(s, error, label=label)

    axes[1].set_xlabel(r"Reduced gradient $s$")
    axes[1].set_ylabel("Absolute error")
    axes[1].set_yscale("log")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Figure saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
