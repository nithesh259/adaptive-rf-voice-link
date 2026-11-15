
import os
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly


# ============================================================
# EXPERIMENT 12: CHANNEL NOISE MODEL COMPARISON
# ============================================================

INPUT_FILE = "data/audio/input_voice.wav"

RESULT_DIR = "results/experiment_12"
FIGURE_DIR = "figures"

SAMPLE_RATE = 16000
UPSAMPLE_FACTOR = 25
CHANNEL_RATE = SAMPLE_RATE * UPSAMPLE_FACTOR

CARRIER_FREQUENCY = 50000
MODULATION_INDEX = 0.7

TARGET_SNR_VALUES = [5, 10, 20]

FIXED_CUTOFF = 3500
INTERFERENCE_FREQUENCY = 52000
IMPULSE_PROBABILITY = 0.001

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# ============================================================
# 1. LOAD AND PREPARE REAL AUDIO
# ============================================================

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

modulated_signal = (
    1 + MODULATION_INDEX * message_high
) * carrier


# ============================================================
# 2. NOISE GENERATION
# ============================================================

def generate_noise(signal, target_snr_db, noise_type, seed):

    rng = np.random.default_rng(seed)

    signal_power = np.mean(signal ** 2)

    target_noise_power = (
        signal_power / (10 ** (target_snr_db / 10))
    )

    n = len(signal)

    if noise_type == "awgn":

        noise = rng.normal(0, 1, n)

    elif noise_type == "narrowband":

        phase = rng.uniform(0, 2 * np.pi)

        noise_time = np.arange(n) / CHANNEL_RATE

        noise = np.cos(
            2 * np.pi * INTERFERENCE_FREQUENCY
            * noise_time + phase
        )

    elif noise_type == "impulsive":

        mask = (
            rng.random(n) < IMPULSE_PROBABILITY
        )

        noise = rng.normal(0, 1, n) * mask

    else:
        raise ValueError(f"Unknown noise type: {noise_type}")

    # Remove DC component
    noise -= np.mean(noise)

    # Normalize all noise types to the same average power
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

    return received, actual_snr, noise


# ============================================================
# 3. AM DEMODULATION AND AUDIO RECOVERY
# ============================================================

def recover_audio(received):

    envelope = np.abs(hilbert(received))

    recovered = (
        envelope - np.mean(envelope)
    ) / MODULATION_INDEX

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
# 5. RUN NOISE MODEL COMPARISON
# ============================================================

NOISE_TYPES = [
    "awgn",
    "narrowband",
    "impulsive"
]

results = []
recovered_signals = {}

print("\nEXPERIMENT 12: CHANNEL NOISE MODEL COMPARISON")
print("-----------------------------------------------")

print(f"Sample rate          : {SAMPLE_RATE} Hz")
print(f"Channel rate         : {CHANNEL_RATE} Hz")
print(f"Duration             : {len(message) / SAMPLE_RATE:.2f} seconds")
print(f"Carrier frequency    : {CARRIER_FREQUENCY} Hz")
print(f"Modulation index     : {MODULATION_INDEX}")
print(f"Receiver cutoff      : {FIXED_CUTOFF} Hz")

for noise_index, noise_type in enumerate(NOISE_TYPES):

    print(f"\nNOISE MODEL: {noise_type.upper()}")
    print("--------------------------------")

    for snr_index, target_snr in enumerate(TARGET_SNR_VALUES):

        seed = 100 + noise_index * 10 + snr_index

        received, actual_snr, noise = generate_noise(
            modulated_signal,
            target_snr,
            noise_type,
            seed
        )

        recovered = recover_audio(received)

        correlation, rmse = calculate_metrics(
            message,
            recovered
        )

        results.append({
            "noise_type": noise_type,
            "target_snr_db": target_snr,
            "actual_snr_db": actual_snr,
            "cutoff_hz": FIXED_CUTOFF,
            "correlation": correlation,
            "rmse": rmse
        })

        recovered_signals[
            (noise_type, target_snr)
        ] = recovered

        print(f"\nTarget SNR : {target_snr} dB")
        print(f"Actual SNR : {actual_snr:.4f} dB")
        print(f"Correlation: {correlation:.6f}")
        print(f"RMSE       : {rmse:.6f}")

        # Save recovered audio locally
        filename = f"{noise_type}_{target_snr}dB.wav"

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
    "experiment_12_metrics.csv"
)

df.to_csv(csv_path, index=False)


# ============================================================
# 7. CORRELATION COMPARISON
# ============================================================

plt.figure(figsize=(9, 5))

for noise_type in NOISE_TYPES:

    subset = df[df["noise_type"] == noise_type]

    plt.plot(
        subset["target_snr_db"],
        subset["correlation"],
        marker="o",
        label=noise_type
    )

plt.xlabel("Target SNR (dB)")
plt.ylabel("Correlation")
plt.title("Experiment 12: Correlation Across Noise Models")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_12_correlation.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 8. RMSE COMPARISON
# ============================================================

plt.figure(figsize=(9, 5))

for noise_type in NOISE_TYPES:

    subset = df[df["noise_type"] == noise_type]

    plt.plot(
        subset["target_snr_db"],
        subset["rmse"],
        marker="o",
        label=noise_type
    )

plt.xlabel("Target SNR (dB)")
plt.ylabel("RMSE")
plt.title("Experiment 12: RMSE Across Noise Models")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_12_rmse.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 9. AUDIO COMPARISON FIGURE
# ============================================================

plt.figure(figsize=(12, 10))

for position, noise_type in enumerate(NOISE_TYPES, 1):

    plt.subplot(3, 1, position)

    recovered = recovered_signals[
        (noise_type, 10)
    ]

    plot_length = min(
        len(message),
        SAMPLE_RATE * 2
    )

    plot_time = (
        np.arange(plot_length) / SAMPLE_RATE
    )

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

    plt.title(f"{noise_type.upper()} — 10 dB SNR")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_12_audio_comparison.png"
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
            "noise_type",
            "target_snr_db",
            "actual_snr_db",
            "correlation",
            "rmse"
        ]
    ].to_string(index=False)
)

print("\nEXPERIMENT 12 COMPLETED")
print("-----------------------")
print(f"Metrics : {csv_path}")
print(f"Audio   : {RESULT_DIR}")
print(f"Figures : {FIGURE_DIR}")
