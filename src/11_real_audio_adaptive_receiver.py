
import os
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly


# ============================================================
# EXPERIMENT 11: REAL AUDIO ADAPTIVE RECEIVER
# ============================================================

INPUT_FILE = "data/audio/input_voice.wav"

RESULT_DIR = "results/experiment_11"
FIGURE_DIR = "figures"

SAMPLE_RATE = 16000
UPSAMPLE_FACTOR = 25
CHANNEL_RATE = SAMPLE_RATE * UPSAMPLE_FACTOR

CARRIER_FREQUENCY = 50000
MODULATION_INDEX = 0.7

TARGET_SNR_VALUES = [5, 10, 20]

FIXED_CUTOFF = 3500

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# ============================================================
# 1. LOAD REAL AUDIO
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

# Upsample using zero-order hold
message_high = resample_poly(
    message,
    UPSAMPLE_FACTOR,
    1
)

time = np.arange(len(message_high)) / CHANNEL_RATE

# AM modulation
carrier = np.cos(2 * np.pi * CARRIER_FREQUENCY * time)

modulated_signal = (
    1 + MODULATION_INDEX * message_high
) * carrier


# ============================================================
# 2. CHANNEL: ADD AWGN
# ============================================================

def add_awgn(signal, target_snr_db, seed):

    rng = np.random.default_rng(seed)

    signal_power = np.mean(signal ** 2)

    noise_power = signal_power / (10 ** (target_snr_db / 10))

    noise = rng.normal(
        0,
        np.sqrt(noise_power),
        len(signal)
    )

    received = signal + noise

    actual_snr = 10 * np.log10(
        np.mean(signal ** 2) /
        np.mean(noise ** 2)
    )

    return received, actual_snr


# ============================================================
# 3. SNR ESTIMATION
# ============================================================

def estimate_snr(received):

    n = len(received)

    # Frequency-domain representation
    spectrum = np.fft.rfft(received)

    frequencies = np.fft.rfftfreq(
        n,
        d=1 / CHANNEL_RATE
    )

    # AM signal occupies approximately 42–58 kHz
    # Estimate noise outside this frequency band.
    noise_mask = (
        (frequencies < 40000) |
        (frequencies > 60000)
    )

    noise_bins = spectrum[noise_mask]

    # Estimate white-noise variance from out-of-band bins
    noise_power = (
        2 * np.mean(np.abs(noise_bins) ** 2) / n
    )

    total_power = np.mean(received ** 2)

    signal_power = total_power - noise_power

    if noise_power <= 1e-15 or signal_power <= 0:
        return -10.0

    estimated_snr = 10 * np.log10(
        signal_power / noise_power
    )

    return float(estimated_snr)

    residual = envelope - smoothed

    signal_power = np.mean(smoothed ** 2)
    noise_power = np.mean(residual ** 2)

    if noise_power <= 1e-15:
        return 30.0

    estimated_snr = 10 * np.log10(
        signal_power / noise_power
    )

    return float(np.clip(estimated_snr, -10, 30))


# ============================================================
# 4. SELECT FILTER CUTOFF
# ============================================================

def select_cutoff(snr_db):

    if snr_db < 5:
        return 1600

    elif snr_db < 15:
        return 1800

    else:
        return 2000


# ============================================================
# 5. AM DEMODULATION AND AUDIO RECOVERY
# ============================================================

def recover_audio(received, cutoff):

    envelope = np.abs(hilbert(received))

    recovered = (
        envelope - np.mean(envelope)
    ) / MODULATION_INDEX

    sos = butter(
        6,
        cutoff,
        btype="lowpass",
        fs=CHANNEL_RATE,
        output="sos"
    )

    filtered = sosfiltfilt(sos, recovered)

    # Downsample to original audio sample rate
    output = filtered[::UPSAMPLE_FACTOR]

    # Match original length
    output = output[:len(message)]

    # Remove DC and normalize
    output -= np.mean(output)

    output_peak = np.max(np.abs(output))

    if output_peak > 0:
        output = output / output_peak

    return output


# ============================================================
# 6. PERFORMANCE METRICS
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
# 7. RUN EXPERIMENT
# ============================================================

results = []

recovered_signals = {}

print("\nEXPERIMENT 11: REAL AUDIO ADAPTIVE RECEIVER")
print("--------------------------------------------")
print(f"Sample rate       : {SAMPLE_RATE} Hz")
print(f"Channel rate      : {CHANNEL_RATE} Hz")
print(f"Duration          : {len(message) / SAMPLE_RATE:.2f} seconds")
print(f"Carrier frequency : {CARRIER_FREQUENCY} Hz")
print(f"Modulation index  : {MODULATION_INDEX}")

for index, target_snr in enumerate(TARGET_SNR_VALUES):

    received, actual_snr = add_awgn(
        modulated_signal,
        target_snr,
        seed=42 + index
    )

    estimated_snr = estimate_snr(received)

    oracle_cutoff = select_cutoff(actual_snr)
    adaptive_cutoff = select_cutoff(estimated_snr)

    # Fixed receiver
    fixed_audio = recover_audio(
        received,
        FIXED_CUTOFF
    )

    # Oracle adaptive receiver
    oracle_audio = recover_audio(
        received,
        oracle_cutoff
    )

    # Estimated-SNR adaptive receiver
    adaptive_audio = recover_audio(
        received,
        adaptive_cutoff
    )

    receiver_outputs = {
        "fixed": fixed_audio,
        "oracle_adaptive": oracle_audio,
        "estimated_adaptive": adaptive_audio
    }

    for receiver_name, output in receiver_outputs.items():

        correlation, rmse = calculate_metrics(
            message,
            output
        )

        results.append({
            "target_snr_db": target_snr,
            "actual_snr_db": actual_snr,
            "estimated_snr_db": estimated_snr,
            "receiver": receiver_name,
            "cutoff_hz": (
                FIXED_CUTOFF
                if receiver_name == "fixed"
                else oracle_cutoff
                if receiver_name == "oracle_adaptive"
                else adaptive_cutoff
            ),
            "correlation": correlation,
            "rmse": rmse
        })

        recovered_signals[
            (target_snr, receiver_name)
        ] = output

    print(f"\nTarget SNR    : {target_snr} dB")
    print(f"Actual SNR    : {actual_snr:.4f} dB")
    print(f"Estimated SNR : {estimated_snr:.4f} dB")
    print(f"Oracle cutoff : {oracle_cutoff} Hz")
    print(f"Adaptive cutoff: {adaptive_cutoff} Hz")


# ============================================================
# 8. SAVE METRICS
# ============================================================

df = pd.DataFrame(results)

csv_path = os.path.join(
    RESULT_DIR,
    "experiment_11_metrics.csv"
)

df.to_csv(csv_path, index=False)

# Save recovered audio
for (snr, receiver), output in recovered_signals.items():

    filename = f"{receiver}_{snr}dB.wav"

    sf.write(
        os.path.join(RESULT_DIR, filename),
        output,
        SAMPLE_RATE
    )

print("\nPERFORMANCE SUMMARY")
print("-------------------")

print(
    df[
        [
            "target_snr_db",
            "receiver",
            "cutoff_hz",
            "correlation",
            "rmse"
        ]
    ].to_string(index=False)
)


# ============================================================
# 9. CORRELATION COMPARISON
# ============================================================

plt.figure(figsize=(9, 5))

for receiver in df["receiver"].unique():

    subset = df[df["receiver"] == receiver]

    plt.plot(
        subset["target_snr_db"],
        subset["correlation"],
        marker="o",
        label=receiver
    )

plt.xlabel("Target SNR (dB)")
plt.ylabel("Correlation")
plt.title("Experiment 11: Real Audio Receiver Correlation")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_11_correlation.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 10. RMSE COMPARISON
# ============================================================

plt.figure(figsize=(9, 5))

for receiver in df["receiver"].unique():

    subset = df[df["receiver"] == receiver]

    plt.plot(
        subset["target_snr_db"],
        subset["rmse"],
        marker="o",
        label=receiver
    )

plt.xlabel("Target SNR (dB)")
plt.ylabel("RMSE")
plt.title("Experiment 11: Real Audio Receiver RMSE")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_11_rmse.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 11. SAVE AUDIO COMPARISON PLOT
# ============================================================

plt.figure(figsize=(12, 8))

for position, snr in enumerate(TARGET_SNR_VALUES, 1):

    plt.subplot(3, 1, position)

    output = recovered_signals[
        (snr, "estimated_adaptive")
    ]

    plt.plot(
        np.arange(len(message)) / SAMPLE_RATE,
        message,
        label="Original",
        alpha=0.7
    )

    plt.plot(
        np.arange(len(output)) / SAMPLE_RATE,
        output,
        label="Estimated adaptive",
        alpha=0.7
    )

    plt.title(f"Estimated Adaptive Receiver — {snr} dB")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_11_audio_comparison.png"
    ),
    dpi=300
)

plt.close()


print("\nEXPERIMENT 11 COMPLETED")
print("-----------------------")
print(f"Metrics : {csv_path}")
print("Recovered audio files saved in:", RESULT_DIR)
print("Figures saved in:", FIGURE_DIR)
