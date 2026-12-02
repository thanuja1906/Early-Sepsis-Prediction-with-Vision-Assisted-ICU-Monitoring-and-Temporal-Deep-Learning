
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, welch

# ==========================================
# 1. PATHS AND SETTINGS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "vision" / "data" / "rppg_rgb_signal.csv"
OUTPUT_DIR = PROJECT_ROOT / "vision" / "data"

FS = 30.0
LOWER_HZ = 0.7
UPPER_HZ = 3.0

WINDOW_SECONDS = 1.6
STEP_SECONDS = 0.8

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(DATA_FILE)

regions = {
    "Forehead": ("forehead_R", "forehead_G", "forehead_B"),
    "Left Cheek": ("left_cheek_R", "left_cheek_G", "left_cheek_B"),
    "Right Cheek": ("right_cheek_R", "right_cheek_G", "right_cheek_B")
}

timestamps = df["timestamp_seconds"].to_numpy(dtype=float)

if not np.all(np.isfinite(timestamps)):
    raise ValueError("Invalid timestamps detected.")

if np.any(np.diff(timestamps) <= 0):
    raise ValueError("Timestamps must be strictly increasing.")

for columns in regions.values():
    if df[list(columns)].isnull().any().any():
        raise ValueError("Missing RGB values detected.")

# ==========================================
# 3. REMOVE INITIAL TRANSIENT
# ==========================================

mask = timestamps >= timestamps[0] + 3.0

timestamps = timestamps[mask]
df = df.loc[mask].reset_index(drop=True)

# ==========================================
# 4. RESAMPLE TO UNIFORM 30 HZ
# ==========================================

uniform_time = np.arange(
    timestamps[0],
    timestamps[-1],
    1.0 / FS
)

if len(uniform_time) < int(30 * FS):
    raise ValueError("Insufficient recording duration.")

# ==========================================
# 5. SLIDING-WINDOW CHROM
# ==========================================

def sliding_chrom(r, g, b):

    window_size = int(WINDOW_SECONDS * FS)
    step_size = int(STEP_SECONDS * FS)

    output = np.zeros(len(r))
    weights = np.zeros(len(r))

    taper = np.hanning(window_size)

    for start in range(
        0,
        len(r) - window_size + 1,
        step_size
    ):

        end = start + window_size

        rw = r[start:end]
        gw = g[start:end]
        bw = b[start:end]

        means = np.array([
            np.mean(rw),
            np.mean(gw),
            np.mean(bw)
        ])

        if np.any(means <= 1e-8):
            continue

        rn = rw / means[0] - 1.0
        gn = gw / means[1] - 1.0
        bn = bw / means[2] - 1.0

        x = 3.0 * rn - 2.0 * gn
        y = 1.5 * rn + gn - 1.5 * bn

        std_y = np.std(y)

        if std_y < 1e-8:
            continue

        alpha = np.std(x) / std_y

        pulse = x - alpha * y

        output[start:end] += pulse * taper
        weights[start:end] += taper

    valid = weights > 1e-8

    output[valid] /= weights[valid]

    return output, valid


# ==========================================
# 6. BAND-PASS FILTER
# ==========================================

def filter_signal(signal):

    sos = butter(
        3,
        [LOWER_HZ, UPPER_HZ],
        btype="bandpass",
        fs=FS,
        output="sos"
    )

    return sosfiltfilt(sos, signal)


# ==========================================
# 7. PROCESS EACH REGION
# ==========================================

processed_signals = {}
heart_rates = {}

for region, columns in regions.items():

    r = np.interp(
        uniform_time,
        timestamps,
        df[columns[0]].to_numpy(dtype=float)
    )

    g = np.interp(
        uniform_time,
        timestamps,
        df[columns[1]].to_numpy(dtype=float)
    )

    b = np.interp(
        uniform_time,
        timestamps,
        df[columns[2]].to_numpy(dtype=float)
    )

    chrom_signal, valid = sliding_chrom(r, g, b)

    if valid.sum() < int(10 * FS):
        raise ValueError(
            f"Insufficient valid CHROM samples for {region}"
        )

    # Find the continuous valid signal interval
    valid_indices = np.flatnonzero(valid)

    valid_start = valid_indices[0]
    valid_end = valid_indices[-1] + 1

    if not np.all(valid[valid_start:valid_end]):
        raise ValueError(
            f"Non-contiguous valid CHROM samples for {region}"
        )

    # Filter only the continuous valid signal
    valid_chrom = chrom_signal[valid_start:valid_end]

    valid_signal = filter_signal(valid_chrom)

    # Preserve original timeline
    filtered = np.full(len(chrom_signal), np.nan)

    filtered[valid_start:valid_end] = valid_signal

    # Estimate preliminary global heart rate
    frequencies, psd = welch(
        valid_signal,
        fs=FS,
        nperseg=min(1024, len(valid_signal))
    )

    band = (
        (frequencies >= LOWER_HZ)
        & (frequencies <= UPPER_HZ)
    )

    band_frequencies = frequencies[band]
    band_psd = psd[band]

    if len(band_psd) == 0 or np.sum(band_psd) <= 0:
        raise ValueError(
            f"No valid frequency peak found for {region}"
        )

    peak_index = np.argmax(band_psd)

    peak_frequency = band_frequencies[peak_index]

    bpm = peak_frequency * 60.0

    processed_signals[region] = filtered
    heart_rates[region] = bpm

    print("\nRegion:", region)
    print("Valid CHROM samples:", valid.sum())
    print("Missing boundary samples:", (~valid).sum())
    print(
        "Estimated dominant frequency:",
        round(peak_frequency, 3),
        "Hz"
    )
    print(
        "Preliminary heart rate:",
        round(bpm, 2),
        "BPM"
    )


# ==========================================
# 8. VISUALIZE SIGNALS
# ==========================================

fig, axes = plt.subplots(
    3, 1,
    figsize=(14, 10),
    sharex=True
)

for ax, (region, signal) in zip(
    axes,
    processed_signals.items()
):

    ax.plot(
        uniform_time,
        signal,
        linewidth=0.8
    )

    ax.set_title(
        f"{region} - Sliding CHROM "
        f"({heart_rates[region]:.1f} BPM)"
    )

    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Time (seconds)")

fig.suptitle("Sliding-Window CHROM rPPG Signals")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "chrom_processed_signals.png",
    dpi=150
)

# ==========================================
# 9. SAVE PROCESSED SIGNALS
# ==========================================

result_df = pd.DataFrame({
    "time_seconds": uniform_time,
    **processed_signals
})

result_df.to_csv(
    OUTPUT_DIR / "chrom_processed_signals.csv",
    index=False
)

summary_df = pd.DataFrame([
    {
        "region": region,
        "estimated_heart_rate_bpm": bpm
    }
    for region, bpm in heart_rates.items()
])

summary_df.to_csv(
    OUTPUT_DIR / "chrom_heart_rate_results.csv",
    index=False
)

# ==========================================
# 10. COMPLETION
# ==========================================

print("\n" + "=" * 55)
print("SLIDING-WINDOW CHROM PROCESSING COMPLETED")
print("=" * 55)

print("Saved processed signal:")
print(OUTPUT_DIR / "chrom_processed_signals.csv")

print("Saved heart-rate estimates:")
print(OUTPUT_DIR / "chrom_heart_rate_results.csv")

plt.show()
