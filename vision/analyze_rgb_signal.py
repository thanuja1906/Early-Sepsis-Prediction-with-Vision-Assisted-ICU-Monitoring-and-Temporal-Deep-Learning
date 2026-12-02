
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. LOAD RGB SIGNAL
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "vision"
    / "data"
    / "rppg_rgb_signal.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "vision" / "data"

df = pd.read_csv(DATA_FILE)

if len(df) < 300:
    raise ValueError("Insufficient RGB samples for analysis.")

print("=" * 55)
print("RGB SIGNAL ANALYSIS")
print("=" * 55)

print("Total valid samples:", len(df))
print("Missing values:", int(df.isnull().sum().sum()))

if df.isnull().any().any():
    raise ValueError("Missing values found in RGB signal data.")

# ==========================================
# 2. SAMPLING ANALYSIS
# ==========================================

timestamps = df["timestamp_seconds"].to_numpy()

intervals = np.diff(timestamps)

if np.any(intervals <= 0):
    raise ValueError("Timestamps must be strictly increasing.")

fs = 1.0 / np.mean(intervals)

duration = timestamps[-1] - timestamps[0]

print("Duration:", round(duration, 2), "seconds")
print("Average sampling frequency:", round(fs, 2), "Hz")
print("Minimum interval:", round(intervals.min(), 4))
print("Maximum interval:", round(intervals.max(), 4))

# ==========================================
# 3. RGB SIGNAL VISUALIZATION
# ==========================================

regions = {
    "Forehead": [
        "forehead_R",
        "forehead_G",
        "forehead_B"
    ],
    "Left Cheek": [
        "left_cheek_R",
        "left_cheek_G",
        "left_cheek_B"
    ],
    "Right Cheek": [
        "right_cheek_R",
        "right_cheek_G",
        "right_cheek_B"
    ]
}

fig, axes = plt.subplots(
    3,
    1,
    figsize=(14, 10),
    sharex=True
)

for ax, (region, channels) in zip(
    axes,
    regions.items()
):

    for channel in channels:

        ax.plot(
            timestamps,
            df[channel],
            label=channel,
            linewidth=0.8
        )

    ax.set_title(region)
    ax.set_ylabel("RGB intensity")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Time (seconds)")

fig.suptitle(
    "Facial RGB Signal Visualization",
    fontsize=15
)

plt.tight_layout()

plot_path = (
    OUTPUT_DIR
    / "rgb_signal_visualization.png"
)

plt.savefig(
    plot_path,
    dpi=150
)

print("\nSignal visualization saved:")
print(plot_path)

plt.show()

print("\nRGB analysis completed.")
