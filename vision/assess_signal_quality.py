
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import welch

# ==========================================
# 1. PATHS AND SETTINGS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "vision"
    / "data"
    / "chrom_processed_signals.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "vision" / "data"

FS = 30.0
LOWER_HZ = 0.7
UPPER_HZ = 3.0

WINDOW_SECONDS = 30
STEP_SECONDS = 5

REGIONS = [
    "Forehead",
    "Left Cheek",
    "Right Cheek"
]

# ==========================================
# 2. LOAD SIGNALS
# ==========================================

df = pd.read_csv(DATA_FILE)

required = ["time_seconds"] + REGIONS

if not all(col in df.columns for col in required):
    raise ValueError("Required signal columns are missing.")

df["time_seconds"] = pd.to_numeric(
    df["time_seconds"], errors="coerce"
)

if not np.all(np.isfinite(df["time_seconds"].to_numpy())):
    raise ValueError("Invalid time values detected.")

for region in REGIONS:
    df[region] = pd.to_numeric(df[region], errors="coerce")
    print(
        f"{region} missing samples:",
        int(df[region].isna().sum())
    )
print("=" * 60)
print("rPPG SIGNAL QUALITY ASSESSMENT")
print("=" * 60)

print("Total samples:", len(df))
print("Sampling frequency:", FS, "Hz")

window_size = int(WINDOW_SECONDS * FS)
step_size = int(STEP_SECONDS * FS)

if len(df) < window_size:
    raise ValueError("Insufficient samples for 30-second windows.")

# ==========================================
# 3. WINDOW-BASED ANALYSIS
# ==========================================

results = []

for region in REGIONS:

    signal = df[region].to_numpy(dtype=float)

    print("\nRegion:", region)

    for start in range(
        0,
        len(signal) - window_size + 1,
        step_size
    ):

        end = start + window_size

        segment = signal[start:end]

        if not np.all(np.isfinite(segment)):
            continue

        frequencies, psd = welch(
            segment,
            fs=FS,
            nperseg=min(len(segment), int(30 * FS)),
            detrend="constant"
        )

        valid = (
            (frequencies >= LOWER_HZ)
            & (frequencies <= UPPER_HZ)
        )

        band_freq = frequencies[valid]
        band_psd = psd[valid]

        if len(band_psd) < 3 or np.sum(band_psd) <= 0:
            continue

        peak_index = np.argmax(band_psd)

        peak_frequency = band_freq[peak_index]

        bpm = peak_frequency * 60.0

        median_power = np.median(band_psd)

        peak_to_median = (
            band_psd[peak_index] / median_power
            if median_power > 0 else np.nan
        )

        total_power = np.sum(band_psd)

        peak_concentration = (
            band_psd[peak_index] / total_power
        )

        results.append({

            "region": region,

            "window_start_seconds": round(
                float(df["time_seconds"].iloc[start]), 2
            ),

            "window_end_seconds": round(
                float(df["time_seconds"].iloc[end - 1]), 2
            ),

            "estimated_bpm": round(float(bpm), 2),

            "peak_frequency_hz": round(
                float(peak_frequency), 4
            ),

            "peak_to_median_power_ratio": round(
                float(peak_to_median), 3
            ),

            "peak_power_concentration": round(
                float(peak_concentration), 4
            )
        })


# ==========================================
# 4. SUMMARIZE EACH REGION
# ==========================================

results_df = pd.DataFrame(results)

if results_df.empty:
    raise ValueError("No valid analysis windows produced.")

summary = []

for region in REGIONS:

    region_df = results_df[
        results_df["region"] == region
    ]

    bpm_values = region_df["estimated_bpm"].to_numpy()

    if len(bpm_values) == 0:
        continue

    summary.append({

        "region": region,

        "valid_windows": len(bpm_values),

        "median_bpm": round(
            float(np.median(bpm_values)), 2
        ),

        "mean_bpm": round(
            float(np.mean(bpm_values)), 2
        ),

        "bpm_standard_deviation": round(
            float(np.std(bpm_values)), 2
        ),

        "bpm_iqr": round(
            float(
                np.percentile(bpm_values, 75)
                - np.percentile(bpm_values, 25)
            ), 2
        ),

        "median_peak_to_median_ratio": round(
            float(
                region_df[
                    "peak_to_median_power_ratio"
                ].median()
            ), 3
        )
    })

summary_df = pd.DataFrame(summary)

# ==========================================
# 5. DISPLAY RESULTS
# ==========================================

print("\nWINDOW-BASED HEART-RATE ESTIMATES")
print("=" * 60)

print(
    results_df[
        [
            "region",
            "window_start_seconds",
            "estimated_bpm",
            "peak_to_median_power_ratio"
        ]
    ].to_string(index=False)
)

print("\nREGION QUALITY SUMMARY")
print("=" * 60)

print(summary_df.to_string(index=False))

# ==========================================
# 6. SAVE RESULTS
# ==========================================

results_df.to_csv(
    OUTPUT_DIR / "rppg_window_quality.csv",
    index=False
)

summary_df.to_csv(
    OUTPUT_DIR / "rppg_quality_summary.csv",
    index=False
)

# ==========================================
# 7. VISUALIZE HEART-RATE STABILITY
# ==========================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 9),
    sharex=True
)

for ax, region in zip(axes, REGIONS):

    region_df = results_df[
        results_df["region"] == region
    ]

    ax.plot(
        region_df["window_start_seconds"],
        region_df["estimated_bpm"],
        marker="o"
    )

    ax.set_title(region)
    ax.set_ylabel("Estimated BPM")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Window start time (seconds)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "rppg_quality_analysis.png",
    dpi=150
)

plt.show()

print("\nFiles saved:")
print(OUTPUT_DIR / "rppg_window_quality.csv")
print(OUTPUT_DIR / "rppg_quality_summary.csv")
print(OUTPUT_DIR / "rppg_quality_analysis.png")

print("\nSIGNAL QUALITY ASSESSMENT COMPLETED")
