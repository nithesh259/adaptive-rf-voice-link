
import os
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly


# ============================================================
# EXPERIMENT 14: RECEIVER FILTER CUTOFF FREQUENCY COMPARISON
# ============================================================

INPUT_FILE = "data/audio/input_voice.wav"

SAMPLE_RATE = 16000
UPSAMPLE_FACTOR = 25
CHANNEL_RATE = SAMPLE_RATE * UPSAMPLE_FACTOR

CARRIER_FREQUENCY = 50000
MODULATION_INDEX = 0.7

TARGET_SNR_VALUES = [0, 5, 10, 20]
CUTOFF_FREQUENCIES = [1500, 2000, 2500, 3000, 3500, 4000]

FILTER_ORDER = 6

RESULT_DIR = "results/experiment_14"
FIGURE_DIR = "figures"

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# ============================================================
# 1. LOAD AND PREPARE AUDIO
# ============================================================

print("\nEXPERIMENT 14: RECEIVER FILTER CUTOFF COMPARISON")
print("-" * 55)

audio, sample_rate = sf.read(INPUT_FILE)

if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

if sample_rate != SAMPLE_RATE:
    raise ValueError(
        f"Expected {SAMPLE_RATE} Hz audio, received {sample_rate} Hz"
    )

audio = audio.astype(np.float64)
audio = audio - np.mean(audio)

peak = np.max(np.abs(audio))

if peak == 0:
    raise ValueError("Input audio is silent.")

audio = audio / peak

original_audio = audio.copy()

# Upsample audio for the simulated RF channel
message = resample_poly(audio, UPSAMPLE_FACTOR, 1)

number_of_samples = len(message)
time = np.arange(number_of_samples) / CHANNEL_RATE

# Generate carrier
carrier = np.cos(2 * np.pi * CARRIER_FREQUENCY * time)

# Generate AM signal
modulated_signal = (
    1 + MODULATION_INDEX * message
) * carrier

print(f"Input sample rate : {SAMPLE_RATE} Hz")
print(f"Channel sample rate: {CHANNEL_RATE} Hz")
print(f"Audio duration    : {len(audio) / SAMPLE_RATE:.2f} seconds")
print(f"Carrier frequency : {CARRIER_FREQUENCY} Hz")
print(f"Modulation index  : {MODULATION_INDEX}")


# ============================================================
# 2. ADD AWGN NOISE
# ============================================================

def add_awgn(signal, target_snr_db, seed):
    rng = np.random.default_rng(seed)

    signal_power = np.mean(signal ** 2)

    if signal_power == 0:
        raise ValueError("Cannot add noise to a zero-power signal.")

    noise_power = signal_power / (10 ** (target_snr_db / 10))

    noise = rng.normal(
        0,
        np.sqrt(noise_power),
        len(signal)
    )

    received = signal + noise

    actual_noise = received - signal

    actual_snr = 10 * np.log10(
        np.mean(signal ** 2) /
        np.mean(actual_noise ** 2)
    )

    return received, actual_snr


# ============================================================
# 3. AM DEMODULATION WITH VARIABLE FILTER CUTOFF
# ============================================================

def recover_audio(received_signal, cutoff_frequency):

    # Envelope detection
    envelope = np.abs(hilbert(received_signal))

    # Remove DC component and recover message
    recovered = (
        envelope - np.mean(envelope)
    ) / MODULATION_INDEX

    # Design receiver low-pass filter
    sos = butter(
        FILTER_ORDER,
        cutoff_frequency,
        btype="lowpass",
        fs=CHANNEL_RATE,
        output="sos"
    )

    # Apply zero-phase filtering
    filtered = sosfiltfilt(sos, recovered)

    # Downsample to original audio sample rate
    output = filtered[::UPSAMPLE_FACTOR]

    # Match original audio length
    output = output[:len(original_audio)]

    if len(output) != len(original_audio):
        raise ValueError("Recovered audio length mismatch.")

    # Remove DC component
    output = output - np.mean(output)

    # Normalize recovered audio
    output_peak = np.max(np.abs(output))

    if output_peak > 0:
        output = output / output_peak

    return output


# ============================================================
# 4. CALCULATE QUALITY METRICS
# ============================================================

def calculate_metrics(reference, recovered):

    correlation = np.corrcoef(
        reference,
        recovered
    )[0, 1]

    rmse = np.sqrt(
        np.mean((reference - recovered) ** 2)
    )

    return correlation, rmse


# ============================================================
# 5. RUN CUTOFF FREQUENCY COMPARISON
# ============================================================

all_metrics = []
saved_audio = {}

for snr_index, target_snr in enumerate(TARGET_SNR_VALUES):

    print(f"\nTesting SNR: {target_snr} dB")

    # Generate one noisy received signal per SNR.
    # Every cutoff uses this exact same received signal.
    received_signal, actual_snr = add_awgn(
        modulated_signal,
        target_snr,
        seed=1400 + snr_index
    )

    print(f"Actual SNR: {actual_snr:.2f} dB")

    for cutoff in CUTOFF_FREQUENCIES:

        recovered = recover_audio(
            received_signal,
            cutoff
        )

        correlation, rmse = calculate_metrics(
            original_audio,
            recovered
        )

        all_metrics.append({
            "cutoff_hz": cutoff,
            "target_snr_db": target_snr,
            "actual_snr_db": actual_snr,
            "modulation_index": MODULATION_INDEX,
            "correlation": correlation,
            "rmse": rmse
        })

        saved_audio[(target_snr, cutoff)] = recovered

        output_filename = (
            f"cutoff_{cutoff}Hz_{target_snr}dB.wav"
        )

        sf.write(
            os.path.join(RESULT_DIR, output_filename),
            recovered,
            SAMPLE_RATE
        )

        print(
            f"Cutoff: {cutoff:4d} Hz | "
            f"Correlation: {correlation:.4f} | "
            f"RMSE: {rmse:.4f}"
        )


# ============================================================
# 6. SAVE METRICS CSV
# ============================================================

metrics_df = pd.DataFrame(all_metrics)

csv_path = os.path.join(
    RESULT_DIR,
    "experiment_14_metrics.csv"
)

metrics_df.to_csv(csv_path, index=False)

print("\nMetrics saved:", csv_path)


# ============================================================
# 7. CORRELATION VS CUTOFF FREQUENCY
# ============================================================

plt.figure(figsize=(10, 6))

for snr in TARGET_SNR_VALUES:

    subset = metrics_df[
        metrics_df["target_snr_db"] == snr
    ]

    plt.plot(
        subset["cutoff_hz"],
        subset["correlation"],
        marker="o",
        label=f"{snr} dB"
    )

plt.title("Receiver Cutoff Frequency vs Correlation")
plt.xlabel("Low-pass Filter Cutoff Frequency (Hz)")
plt.ylabel("Correlation")
plt.xticks(CUTOFF_FREQUENCIES)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "experiment_14_correlation.png"),
    dpi=300
)

plt.close()


# ============================================================
# 8. RMSE VS CUTOFF FREQUENCY
# ============================================================

plt.figure(figsize=(10, 6))

for snr in TARGET_SNR_VALUES:

    subset = metrics_df[
        metrics_df["target_snr_db"] == snr
    ]

    plt.plot(
        subset["cutoff_hz"],
        subset["rmse"],
        marker="o",
        label=f"{snr} dB"
    )

plt.title("Receiver Cutoff Frequency vs RMSE")
plt.xlabel("Low-pass Filter Cutoff Frequency (Hz)")
plt.ylabel("RMSE")
plt.xticks(CUTOFF_FREQUENCIES)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "experiment_14_rmse.png"),
    dpi=300
)

plt.close()


# ============================================================
# 9. AUDIO COMPARISON AT 10 dB SNR
# ============================================================

comparison_snr = 10

fig, axes = plt.subplots(
    len(CUTOFF_FREQUENCIES),
    1,
    figsize=(12, 15)
)

time_audio = np.arange(len(original_audio)) / SAMPLE_RATE

for ax, cutoff in zip(axes, CUTOFF_FREQUENCIES):

    recovered = saved_audio[(comparison_snr, cutoff)]

    ax.plot(
        time_audio,
        original_audio,
        label="Original",
        alpha=0.7
    )

    ax.plot(
        time_audio,
        recovered,
        label="Recovered",
        alpha=0.7
    )

    ax.set_title(f"Cutoff Frequency: {cutoff} Hz")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(True)
    ax.legend()

plt.suptitle(
    "Original vs Recovered Audio at 10 dB SNR",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "experiment_14_audio_comparison.png"),
    dpi=300
)

plt.close()


# ============================================================
# 10. PRINT BEST RESULTS
# ============================================================

print("\nBEST CUTOFF RESULTS")
print("-" * 55)

for snr in TARGET_SNR_VALUES:

    subset = metrics_df[
        metrics_df["target_snr_db"] == snr
    ]

    best_correlation = subset.loc[
        subset["correlation"].idxmax()
    ]

    best_rmse = subset.loc[
        subset["rmse"].idxmin()
    ]

    print(f"\nSNR: {snr} dB")

    print(
        f"Best correlation cutoff: "
        f"{int(best_correlation['cutoff_hz'])} Hz "
        f"({best_correlation['correlation']:.4f})"
    )

    print(
        f"Lowest RMSE cutoff: "
        f"{int(best_rmse['cutoff_hz'])} Hz "
        f"({best_rmse['rmse']:.4f})"
    )


# ============================================================
# 11. COMPLETION
# ============================================================

print("\nEXPERIMENT 14 COMPLETED")
print("-" * 55)

print("Generated files:")
print("- results/experiment_14/experiment_14_metrics.csv")
print("- results/experiment_14/*.wav")
print("- figures/experiment_14_correlation.png")
print("- figures/experiment_14_rmse.png")
print("- figures/experiment_14_audio_comparison.png")
