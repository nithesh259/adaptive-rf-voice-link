
import os
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly


# ============================================================
# EXPERIMENT 13: AM MODULATION INDEX COMPARISON
# ============================================================

INPUT_FILE = "data/audio/input_voice.wav"

RESULT_DIR = "results/experiment_13"
FIGURE_DIR = "figures"

SAMPLE_RATE = 16000
UPSAMPLE_FACTOR = 25
CHANNEL_RATE = SAMPLE_RATE * UPSAMPLE_FACTOR

CARRIER_FREQUENCY = 50000

MODULATION_INDEX_VALUES = [0.3, 0.5, 0.7, 0.9]
TARGET_SNR_VALUES = [5, 10, 20]

FIXED_CUTOFF = 3500

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# ============================================================
# 1. LOAD AND PREPARE REAL AUDIO
# ============================================================

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(f"Audio file not found: {INPUT_FILE}")

audio, sample_rate = sf.read(INPUT_FILE)

if audio.ndim == 2:
    audio = np.mean(audio, axis=1)

if sample_rate != SAMPLE_RATE:
    raise ValueError(
        f"Expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
    )

audio = audio.astype(np.float64)
audio -= np.mean(audio)

peak = np.max(np.abs(audio))

if peak == 0:
    raise ValueError("Input audio is silent.")

message = audio / peak

message_high = resample_poly(
    message,
    UPSAMPLE_FACTOR,
    1
)

time = np.arange(len(message_high)) / CHANNEL_RATE

carrier = np.cos(
    2 * np.pi * CARRIER_FREQUENCY * time
)


# ============================================================
# 2. AWGN CHANNEL
# ============================================================

def generate_awgn(signal, target_snr_db, seed):

    rng = np.random.default_rng(seed)

    signal_power = np.mean(signal ** 2)

    target_noise_power = (
        signal_power / (10 ** (target_snr_db / 10))
    )

    noise = rng.normal(0, 1, len(signal))

    noise -= np.mean(noise)

    current_noise_power = np.mean(noise ** 2)

    if current_noise_power <= 1e-15:
        raise ValueError("Generated noise power is too small.")

    noise *= np.sqrt(
        target_noise_power / current_noise_power
    )

    received = signal + noise

    actual_snr = 10 * np.log10(
        signal_power / np.mean(noise ** 2)
    )

    return received, actual_snr


# ============================================================
# 3. AM DEMODULATION AND AUDIO RECOVERY
# ============================================================

def recover_audio(received, modulation_index):

    envelope = np.abs(hilbert(received))

    recovered = (
        envelope - np.mean(envelope)
    ) / modulation_index

    sos = butter(
        6,
        FIXED_CUTOFF,
        btype="lowpass",
        fs=CHANNEL_RATE,
        output="sos"
    )

    filtered = sosfiltfilt(sos, recovered)

    output = filtered[::UPSAMPLE_FACTOR]

    output = output[:len(message)]

    output -= np.mean(output)

    output_peak = np.max(np.abs(output))

    if output_peak > 0:
        output /= output_peak

    return output


# ============================================================
# 4. PERFORMANCE METRICS
# ============================================================

def calculate_metrics(original, recovered):

    length = min(len(original), len(recovered))

    original = original[:length]
    recovered = recovered[:length]

    correlation = np.corrcoef(
        original,
        recovered
    )[0, 1]

    rmse = np.sqrt(
        np.mean((original - recovered) ** 2)
    )

    return float(correlation), float(rmse)


# ============================================================
# 5. RUN MODULATION INDEX COMPARISON
# ============================================================

results = []
recovered_signals = {}

print("\nEXPERIMENT 13: AM MODULATION INDEX COMPARISON")
print("-----------------------------------------------")

print(f"Sample rate          : {SAMPLE_RATE} Hz")
print(f"Channel rate         : {CHANNEL_RATE} Hz")
print(f"Duration             : {len(message) / SAMPLE_RATE:.2f} seconds")
print(f"Carrier frequency    : {CARRIER_FREQUENCY} Hz")
print(f"Modulation indices   : {MODULATION_INDEX_VALUES}")
print(f"Target SNR values    : {TARGET_SNR_VALUES}")
print(f"Receiver cutoff      : {FIXED_CUTOFF} Hz")

for index_position, modulation_index in enumerate(
    MODULATION_INDEX_VALUES
):

    print(f"\nMODULATION INDEX: {modulation_index}")
    print("--------------------------------")

    modulated_signal = (
        1 + modulation_index * message_high
    ) * carrier

    for snr_position, target_snr in enumerate(
        TARGET_SNR_VALUES
    ):

        # Same noise realization for a given SNR across
        # modulation indices, with power normalized per signal.
        seed = 500 + snr_position

        received, actual_snr = generate_awgn(
            modulated_signal,
            target_snr,
            seed
        )

        recovered = recover_audio(
            received,
            modulation_index
        )

        correlation, rmse = calculate_metrics(
            message,
            recovered
        )

        results.append({
            "modulation_index": modulation_index,
            "target_snr_db": target_snr,
            "actual_snr_db": actual_snr,
            "cutoff_hz": FIXED_CUTOFF,
            "correlation": correlation,
            "rmse": rmse
        })

        recovered_signals[
            (modulation_index, target_snr)
        ] = recovered

        print(f"\nTarget SNR : {target_snr} dB")
        print(f"Actual SNR : {actual_snr:.4f} dB")
        print(f"Correlation: {correlation:.6f}")
        print(f"RMSE       : {rmse:.6f}")

        # Save recovered audio locally.
        # These WAV files should remain private.
        filename = (
            f"mi_{modulation_index:.1f}_{target_snr}dB.wav"
        )

        sf.write(
            os.path.join(RESULT_DIR, filename),
            recovered,
            SAMPLE_RATE
        )


# ============================================================
# 6. SAVE METRICS
# ============================================================

df = pd.DataFrame(results)

csv_path = os.path.join(
    RESULT_DIR,
    "experiment_13_metrics.csv"
)

df.to_csv(csv_path, index=False)


# ============================================================
# 7. CORRELATION COMPARISON
# ============================================================

plt.figure(figsize=(9, 5))

for target_snr in TARGET_SNR_VALUES:

    subset = df[df["target_snr_db"] == target_snr]

    plt.plot(
        subset["modulation_index"],
        subset["correlation"],
        marker="o",
        label=f"{target_snr} dB"
    )

plt.xlabel("AM Modulation Index")
plt.ylabel("Correlation")
plt.title("Experiment 13: Correlation vs Modulation Index")
plt.xticks(MODULATION_INDEX_VALUES)
plt.grid(True)
plt.legend(title="Target SNR")
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_13_correlation.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 8. RMSE COMPARISON
# ============================================================

plt.figure(figsize=(9, 5))

for target_snr in TARGET_SNR_VALUES:

    subset = df[df["target_snr_db"] == target_snr]

    plt.plot(
        subset["modulation_index"],
        subset["rmse"],
        marker="o",
        label=f"{target_snr} dB"
    )

plt.xlabel("AM Modulation Index")
plt.ylabel("RMSE")
plt.title("Experiment 13: RMSE vs Modulation Index")
plt.xticks(MODULATION_INDEX_VALUES)
plt.grid(True)
plt.legend(title="Target SNR")
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_13_rmse.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 9. AUDIO COMPARISON AT 10 dB
# ============================================================

plt.figure(figsize=(12, 10))

plot_length = min(
    len(message),
    SAMPLE_RATE * 2
)

plot_time = np.arange(plot_length) / SAMPLE_RATE

for position, modulation_index in enumerate(
    MODULATION_INDEX_VALUES,
    1
):

    plt.subplot(4, 1, position)

    recovered = recovered_signals[
        (modulation_index, 10)
    ]

    plt.plot(
        plot_time,
        message[:plot_length],
        label="Original",
        alpha=0.7
    )

    plt.plot(
        plot_time,
        recovered[:plot_length],
        label="Recovered",
        alpha=0.7
    )

    plt.title(
        f"Modulation Index {modulation_index} — 10 dB SNR"
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_13_audio_comparison.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\nPERFORMANCE SUMMARY")
print("-------------------")

print(
    df[
        [
            "modulation_index",
            "target_snr_db",
            "actual_snr_db",
            "correlation",
            "rmse"
        ]
    ].to_string(index=False)
)

print("\nEXPERIMENT 13 COMPLETED")
print("-----------------------")
print(f"Metrics : {csv_path}")
print(f"Audio   : {RESULT_DIR}")
print(f"Figures : {FIGURE_DIR}")
