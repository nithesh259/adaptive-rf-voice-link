
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.signal import butter, sosfiltfilt, hilbert


# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_AUDIO = ROOT / "data" / "audio" / "input_voice.wav"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
AUDIO_OUTPUT_DIR = ROOT / "results" / "audio"

for directory in [RESULTS_DIR, FIGURES_DIR, AUDIO_OUTPUT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000
CARRIER_FREQUENCY = 50000
MODULATION_INDEX = 0.7
TEST_SNR_DB = 10

RANDOM_SEED = 42


# --------------------------------------------------
# 2. LOAD REAL AUDIO
# --------------------------------------------------

if not INPUT_AUDIO.exists():
    raise FileNotFoundError(
        f"Input audio not found: {INPUT_AUDIO}"
    )

message, sample_rate = sf.read(INPUT_AUDIO)

if message.ndim > 1:
    message = np.mean(message, axis=1)

if sample_rate != SAMPLE_RATE:
    raise ValueError(
        f"Expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
    )

message = message.astype(np.float64)

message = message - np.mean(message)

peak = np.max(np.abs(message))

if peak == 0:
    raise ValueError("Input audio is silent.")

message = message / peak

duration = len(message) / SAMPLE_RATE

print("\nREAL AUDIO INFORMATION")
print("----------------------")
print(f"Sample rate       : {SAMPLE_RATE} Hz")
print(f"Duration          : {duration:.2f} seconds")
print(f"Number of samples : {len(message)}")
print(f"Carrier frequency : {CARRIER_FREQUENCY} Hz")
print(f"Modulation index  : {MODULATION_INDEX}")


# --------------------------------------------------
# 3. CREATE AM TRANSMITTED SIGNAL
# --------------------------------------------------

# Upsample by a factor of 25 to obtain 400 kHz.
# This provides sufficient sampling for the 50 kHz carrier.

upsampling_factor = 25

message_rf = np.repeat(message, upsampling_factor)

rf_sample_rate = SAMPLE_RATE * upsampling_factor

time = np.arange(len(message_rf)) / rf_sample_rate

carrier = np.cos(
    2 * np.pi * CARRIER_FREQUENCY * time
)

transmitted_signal = (
    1 + MODULATION_INDEX * message_rf
) * carrier


# --------------------------------------------------
# 4. ADD AWGN CHANNEL NOISE
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)

signal_power = np.mean(transmitted_signal ** 2)

noise_power = signal_power / (10 ** (TEST_SNR_DB / 10))

noise = rng.normal(
    0,
    np.sqrt(noise_power),
    len(transmitted_signal)
)

received_signal = transmitted_signal + noise

actual_snr_db = 10 * np.log10(
    np.mean(transmitted_signal ** 2) /
    np.mean(noise ** 2)
)


# --------------------------------------------------
# 5. AM ENVELOPE DEMODULATION
# --------------------------------------------------

analytic_signal = hilbert(received_signal)

envelope = np.abs(analytic_signal)

demodulated_signal = (
    envelope - np.mean(envelope)
) / MODULATION_INDEX


# --------------------------------------------------
# 6. LOW-PASS FILTER
# --------------------------------------------------

sos = butter(
    6,
    3500,
    btype="lowpass",
    fs=rf_sample_rate,
    output="sos"
)

filtered_signal = sosfiltfilt(
    sos,
    demodulated_signal
)

# Downsample back to the original audio sample rate.
recovered_audio = filtered_signal[::upsampling_factor]

recovered_audio = recovered_audio[:len(message)]

# Normalize recovered audio for listening.
recovered_peak = np.max(np.abs(recovered_audio))

if recovered_peak > 0:
    recovered_audio = recovered_audio / recovered_peak


# --------------------------------------------------
# 7. AUDIO QUALITY METRICS
# --------------------------------------------------

correlation = np.corrcoef(
    message,
    recovered_audio
)[0, 1]

rmse = np.sqrt(
    np.mean((message - recovered_audio) ** 2)
)

print("\nTRANSMISSION RESULTS")
print("--------------------")
print(f"Target SNR       : {TEST_SNR_DB} dB")
print(f"Actual SNR       : {actual_snr_db:.2f} dB")
print(f"Correlation      : {correlation:.6f}")
print(f"RMSE             : {rmse:.6f}")


# --------------------------------------------------
# 8. SAVE AUDIO FILES
# --------------------------------------------------

sf.write(
    AUDIO_OUTPUT_DIR / "original_voice.wav",
    message,
    SAMPLE_RATE
)

sf.write(
    AUDIO_OUTPUT_DIR / "recovered_voice.wav",
    recovered_audio,
    SAMPLE_RATE
)


# --------------------------------------------------
# 9. SAVE METRICS
# --------------------------------------------------

metrics = pd.DataFrame([{
    "sample_rate_hz": SAMPLE_RATE,
    "duration_seconds": duration,
    "carrier_frequency_hz": CARRIER_FREQUENCY,
    "modulation_index": MODULATION_INDEX,
    "target_snr_db": TEST_SNR_DB,
    "actual_snr_db": actual_snr_db,
    "correlation": correlation,
    "rmse": rmse
}])

metrics.to_csv(
    RESULTS_DIR / "experiment_09_metrics.csv",
    index=False
)


# --------------------------------------------------
# 10. SAVE SIGNAL DATA
# --------------------------------------------------

np.savez_compressed(
    RESULTS_DIR / "experiment_09_real_audio_data.npz",
    original_audio=message,
    transmitted_signal=transmitted_signal,
    received_signal=received_signal,
    recovered_audio=recovered_audio,
    sample_rate=SAMPLE_RATE,
    rf_sample_rate=rf_sample_rate,
    carrier_frequency=CARRIER_FREQUENCY,
    target_snr_db=TEST_SNR_DB,
    actual_snr_db=actual_snr_db
)


# --------------------------------------------------
# 11. PLOT ORIGINAL AND RECOVERED AUDIO
# --------------------------------------------------

audio_time = np.arange(len(message)) / SAMPLE_RATE

plt.figure(figsize=(14, 8))

plt.subplot(2, 1, 1)
plt.plot(audio_time, message)
plt.title("Original Recorded Voice")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(audio_time, recovered_audio)
plt.title("Recovered Voice After AM Transmission")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "experiment_09_audio_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 12. PLOT TRANSMITTED AND RECEIVED RF SIGNALS
# --------------------------------------------------

plot_duration = 0.0002

plot_samples = int(plot_duration * rf_sample_rate)

plt.figure(figsize=(14, 6))

plt.plot(
    time[:plot_samples],
    transmitted_signal[:plot_samples],
    label="Transmitted AM Signal"
)

plt.plot(
    time[:plot_samples],
    received_signal[:plot_samples],
    label="Received Signal",
    alpha=0.65
)

plt.title("AM Signal Before and After AWGN Channel")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "experiment_09_am_channel.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 13. COMPLETION
# --------------------------------------------------

print("\nEXPERIMENT 09 COMPLETED")
print("-----------------------")

print("Generated files:")

print("results/audio/original_voice.wav")
print("results/audio/recovered_voice.wav")
print("results/experiment_09_metrics.csv")
print("results/experiment_09_real_audio_data.npz")

print("figures/experiment_09_audio_comparison.png")
print("figures/experiment_09_am_channel.png")
