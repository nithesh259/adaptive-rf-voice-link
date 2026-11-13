
"""
Experiment 10: Real Audio SNR Comparison

Compare AM voice transmission and recovery at
5 dB, 10 dB, and 20 dB SNR.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "data" / "audio" / "input_voice.wav"

RESULTS_DIR = PROJECT_ROOT / "results" / "experiment_10"
FIGURES_DIR = PROJECT_ROOT / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000
UPSAMPLE_FACTOR = 25
RF_SAMPLE_RATE = SAMPLE_RATE * UPSAMPLE_FACTOR

CARRIER_FREQUENCY = 50000
MODULATION_INDEX = 0.7

SNR_VALUES = [5, 10, 20]

RANDOM_SEED = 42


# --------------------------------------------------
# 2. LOAD REAL AUDIO
# --------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Audio file not found: {INPUT_FILE}")

audio, sample_rate = sf.read(INPUT_FILE)

if audio.ndim == 2:
    audio = np.mean(audio, axis=1)

if sample_rate != SAMPLE_RATE:
    raise ValueError(
        f"Expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
    )

audio = audio.astype(np.float64)

# Remove DC component
audio = audio - np.mean(audio)

# Normalize input
peak = np.max(np.abs(audio))

if peak == 0:
    raise ValueError("Input audio is silent.")

audio = audio / peak

time_audio = np.arange(len(audio)) / SAMPLE_RATE

print("\nEXPERIMENT 10: REAL AUDIO SNR COMPARISON")
print("----------------------------------------")
print(f"Sample rate       : {SAMPLE_RATE} Hz")
print(f"Duration          : {len(audio) / SAMPLE_RATE:.2f} seconds")
print(f"Number of samples : {len(audio)}")
print(f"Carrier frequency : {CARRIER_FREQUENCY} Hz")
print(f"Modulation index  : {MODULATION_INDEX}")


# --------------------------------------------------
# 3. UPSAMPLE AUDIO
# --------------------------------------------------

# Zero-order hold interpolation
message = np.repeat(audio, UPSAMPLE_FACTOR)

time_rf = np.arange(len(message)) / RF_SAMPLE_RATE

# AM modulation
carrier = np.cos(2 * np.pi * CARRIER_FREQUENCY * time_rf)

modulated_signal = (
    1 + MODULATION_INDEX * message
) * carrier


# --------------------------------------------------
# 4. DESIGN RECEIVER FILTER
# --------------------------------------------------

sos = butter(
    6,
    3500,
    btype="lowpass",
    fs=RF_SAMPLE_RATE,
    output="sos"
)


# --------------------------------------------------
# 5. TRANSMISSION AND RECEPTION
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)

results = []
recovered_signals = {}

for target_snr in SNR_VALUES:

    # Calculate signal power
    signal_power = np.mean(modulated_signal ** 2)

    # Calculate noise power
    noise_power = signal_power / (10 ** (target_snr / 10))

    noise = rng.normal(
        0,
        np.sqrt(noise_power),
        len(modulated_signal)
    )

    # Add AWGN
    received_signal = modulated_signal + noise

    # Measure actual SNR
    actual_snr = 10 * np.log10(
        np.mean(modulated_signal ** 2) /
        np.mean(noise ** 2)
    )

    # Envelope detection
    envelope = np.abs(hilbert(received_signal))

    # Remove carrier DC component
    demodulated = (
        envelope - np.mean(envelope)
    ) / MODULATION_INDEX

    # Low-pass filtering
    filtered = sosfiltfilt(sos, demodulated)

    # Downsample
    recovered = filtered[::UPSAMPLE_FACTOR]

    recovered = recovered[:len(audio)]

    # Normalize recovered audio for listening
    recovered_peak = np.max(np.abs(recovered))

    if recovered_peak > 0:
        recovered_normalized = recovered / recovered_peak
    else:
        recovered_normalized = recovered.copy()

    # Performance metrics use peak-normalized recovered audio
    correlation = np.corrcoef(
        audio,
        recovered_normalized
    )[0, 1]

    rmse = np.sqrt(
        np.mean((audio - recovered_normalized) ** 2)
    )

    recovered_signals[target_snr] = recovered_normalized

    results.append({
        "target_snr_db": target_snr,
        "actual_snr_db": actual_snr,
        "correlation": correlation,
        "rmse": rmse
    })

    # Save recovered audio
    output_audio = (
        RESULTS_DIR / f"recovered_voice_{target_snr}dB.wav"
    )

    sf.write(
        output_audio,
        recovered_normalized,
        SAMPLE_RATE
    )

    print(f"\nSNR: {target_snr} dB")
    print(f"Actual SNR : {actual_snr:.4f} dB")
    print(f"Correlation: {correlation:.6f}")
    print(f"RMSE       : {rmse:.6f}")


# --------------------------------------------------
# 6. SAVE METRICS
# --------------------------------------------------

metrics_df = pd.DataFrame(results)

metrics_file = RESULTS_DIR / "experiment_10_metrics.csv"

metrics_df.to_csv(metrics_file, index=False)

print("\nPERFORMANCE SUMMARY")
print("-------------------")
print(metrics_df.to_string(index=False))


# --------------------------------------------------
# 7. PLOT ORIGINAL AND RECOVERED AUDIO
# --------------------------------------------------

fig, axes = plt.subplots(
    len(SNR_VALUES) + 1,
    1,
    figsize=(14, 10),
    sharex=True
)

axes[0].plot(time_audio, audio)
axes[0].set_title("Original Voice")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True)

for index, snr in enumerate(SNR_VALUES, start=1):

    axes[index].plot(
        time_audio,
        recovered_signals[snr]
    )

    axes[index].set_title(
        f"Recovered Voice at {snr} dB SNR"
    )

    axes[index].set_ylabel("Amplitude")
    axes[index].grid(True)

axes[-1].set_xlabel("Time (seconds)")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "experiment_10_audio_snr_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 8. PLOT CORRELATION
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(
    metrics_df["target_snr_db"],
    metrics_df["correlation"],
    marker="o"
)

plt.xlabel("Target SNR (dB)")
plt.ylabel("Correlation")
plt.title("Voice Recovery Correlation vs SNR")
plt.grid(True)

plt.savefig(
    FIGURES_DIR / "experiment_10_correlation.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 9. PLOT RMSE
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.plot(
    metrics_df["target_snr_db"],
    metrics_df["rmse"],
    marker="o"
)

plt.xlabel("Target SNR (dB)")
plt.ylabel("RMSE")
plt.title("Voice Recovery RMSE vs SNR")
plt.grid(True)

plt.savefig(
    FIGURES_DIR / "experiment_10_rmse.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 10. COMPLETION
# --------------------------------------------------

print("\nEXPERIMENT 10 COMPLETED")
print("-----------------------")

print("Generated files:")

print(metrics_file)
print(RESULTS_DIR / "recovered_voice_5dB.wav")
print(RESULTS_DIR / "recovered_voice_10dB.wav")
print(RESULTS_DIR / "recovered_voice_20dB.wav")

print(FIGURES_DIR / "experiment_10_audio_snr_comparison.png")
print(FIGURES_DIR / "experiment_10_correlation.png")
print(FIGURES_DIR / "experiment_10_rmse.png")
