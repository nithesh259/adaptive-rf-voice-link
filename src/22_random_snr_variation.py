
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.signal import butter, filtfilt, hilbert
from scipy.io.wavfile import write


# ============================================================
# CONFIGURATION
# ============================================================

SAMPLE_RATE = 16000
CARRIER_FREQUENCY = 50000
MODULATION_INDEX = 0.7

SEGMENT_COUNT = 12
SNR_LEVELS = [20, 15, 10, 5, 0]

LOW_CUTOFF = 1500
HIGH_CUTOFF = 4000
SNR_THRESHOLD = 7.5

RANDOM_SEED = 2026

ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT / "data" / "audio" / "input_voice.wav"

RESULTS_DIR = ROOT / "results" / "experiment_22"
FIGURES_DIR = ROOT / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD AUDIO
# ============================================================

from scipy.io.wavfile import read

audio_sample_rate, audio = read(INPUT_FILE)

if audio_sample_rate != SAMPLE_RATE:
    raise ValueError(
        f"Expected {SAMPLE_RATE} Hz audio, "
        f"but received {audio_sample_rate} Hz."
    )

if audio.ndim > 1:
    audio = audio.mean(axis=1)

message = audio.astype(np.float64)

if np.issubdtype(audio.dtype, np.integer):
    message /= max(abs(np.iinfo(audio.dtype).min),
                  np.iinfo(audio.dtype).max)

message -= np.mean(message)

peak = np.max(np.abs(message))

if peak == 0:
    raise ValueError("Input audio is silent.")

message /= peak

message *= 0.8

total_samples = len(message)
segment_length = total_samples // SEGMENT_COUNT

if segment_length < 100:
    raise ValueError("Audio is too short for 12 segments.")


# ============================================================
# SIGNAL GENERATION
# ============================================================

time = np.arange(total_samples) / SAMPLE_RATE

transmitted_signal = (
    1 + MODULATION_INDEX * message
) * np.cos(
    2 * np.pi * CARRIER_FREQUENCY * time
)


# ============================================================
# SNR FUNCTIONS
# ============================================================

def calculate_snr(signal, noise):

    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)

    if noise_power <= 1e-20:
        return 100.0

    return 10 * np.log10(
        signal_power / noise_power
    )


def estimate_snr(reference, received, start_index=0):

    length = min(len(reference), len(received))

    reference = reference[:length]
    received = received[:length]

    global_time = (
        np.arange(length) + start_index
    ) / SAMPLE_RATE

    reconstructed_transmission = (
        1 + MODULATION_INDEX * reference
    ) * np.cos(
        2 * np.pi * CARRIER_FREQUENCY * global_time
    )

    residual = received - reconstructed_transmission

    return calculate_snr(
        reconstructed_transmission,
        residual
    )


# ============================================================
# RANDOM CHANNEL CONDITIONS
# ============================================================

rng = np.random.default_rng(RANDOM_SEED)

random_snr_profile = rng.choice(
    SNR_LEVELS,
    size=SEGMENT_COUNT
)

print("\nRANDOM SNR PROFILE")
print(random_snr_profile)


# ============================================================
# CHANNEL SIMULATION
# ============================================================

received_signal = np.zeros_like(transmitted_signal)

channel_conditions = []

for index, target_snr in enumerate(random_snr_profile):

    start = index * segment_length

    if index == SEGMENT_COUNT - 1:
        end = total_samples
    else:
        end = (index + 1) * segment_length

    clean_segment = transmitted_signal[start:end]

    rng_segment = np.random.default_rng(
        RANDOM_SEED + index + 1
    )

    signal_power = np.mean(clean_segment ** 2)

    noise_power = (
        signal_power / (10 ** (target_snr / 10))
    )

    noise = rng_segment.normal(
        0,
        np.sqrt(noise_power),
        len(clean_segment)
    )

    received_signal[start:end] = clean_segment + noise

    actual_snr = calculate_snr(
        clean_segment,
        noise
    )

    channel_conditions.append({
        "segment": index + 1,
        "target_snr_db": int(target_snr),
        "actual_snr_db": actual_snr
    })


# ============================================================
# RECEIVER FUNCTIONS
# ============================================================

def recover_audio(received, cutoff):

    nyquist = SAMPLE_RATE / 2

    normalized_cutoff = cutoff / nyquist

    b, a = butter(
        5,
        normalized_cutoff,
        btype="low"
    )

    analytic_signal = hilbert(received)

    envelope = np.abs(analytic_signal)

    recovered = (
        envelope - np.mean(envelope)
    ) / MODULATION_INDEX

    recovered = filtfilt(
        b,
        a,
        recovered
    )

    return recovered


def calculate_receiver_metrics(reference, recovered):

    length = min(len(reference), len(recovered))

    reference = reference[:length]
    recovered = recovered[:length]

    correlation = np.corrcoef(
        reference,
        recovered
    )[0, 1]

    rmse = np.sqrt(
        np.mean((reference - recovered) ** 2)
    )

    return correlation, rmse


# ============================================================
# GLOBAL SNR ESTIMATION
# ============================================================

global_actual_snr = calculate_snr(
    transmitted_signal,
    received_signal - transmitted_signal
)

global_estimated_snr = estimate_snr(
    message,
    received_signal,
    0
)

global_cutoff = (
    HIGH_CUTOFF
    if global_estimated_snr >= SNR_THRESHOLD
    else LOW_CUTOFF
)


# ============================================================
# FIXED AND GLOBAL ADAPTIVE RECEIVERS
# ============================================================

fixed_output = recover_audio(
    received_signal,
    LOW_CUTOFF
)

global_adaptive_output = recover_audio(
    received_signal,
    global_cutoff
)


# ============================================================
# SEGMENT ADAPTIVE AND ORACLE RECEIVERS
# ============================================================

adaptive_output = np.zeros_like(message)
oracle_output = np.zeros_like(message)

segment_metrics = []

selection_matches = 0

for index, condition in enumerate(channel_conditions):

    start = index * segment_length

    if index == SEGMENT_COUNT - 1:
        end = total_samples
    else:
        end = (index + 1) * segment_length

    received_segment = received_signal[start:end]
    reference_segment = message[start:end]

    # Preserve the original global carrier phase.
    estimated_snr = estimate_snr(
        reference_segment,
        received_segment,
        start
    )

    actual_snr = condition["actual_snr_db"]

    adaptive_cutoff = (
        HIGH_CUTOFF
        if estimated_snr >= SNR_THRESHOLD
        else LOW_CUTOFF
    )

    oracle_cutoff = (
        HIGH_CUTOFF
        if actual_snr >= SNR_THRESHOLD
        else LOW_CUTOFF
    )

    adaptive_segment = recover_audio(
        received_segment,
        adaptive_cutoff
    )

    oracle_segment = recover_audio(
        received_segment,
        oracle_cutoff
    )

    adaptive_output[start:end] = adaptive_segment
    oracle_output[start:end] = oracle_segment

    matched = adaptive_cutoff == oracle_cutoff

    if matched:
        selection_matches += 1

    segment_metrics.append({
        "segment": index + 1,
        "target_snr_db": condition["target_snr_db"],
        "actual_snr_db": actual_snr,
        "estimated_snr_db": estimated_snr,
        "adaptive_cutoff_hz": adaptive_cutoff,
        "oracle_cutoff_hz": oracle_cutoff,
        "selection_match": matched
    })


# ============================================================
# RECEIVER METRICS
# ============================================================

receivers = {
    "fixed": fixed_output,
    "global_adaptive": global_adaptive_output,
    "segment_adaptive": adaptive_output,
    "segment_oracle": oracle_output
}

receiver_metrics = []

for name, output in receivers.items():

    correlation, rmse = calculate_receiver_metrics(
        message,
        output
    )

    receiver_metrics.append({
        "receiver": name,
        "correlation": correlation,
        "rmse": rmse
    })


# ============================================================
# SAVE CSV RESULTS
# ============================================================

segment_df = pd.DataFrame(segment_metrics)

receiver_df = pd.DataFrame(receiver_metrics)

channel_df = pd.DataFrame(channel_conditions)

segment_df.to_csv(
    RESULTS_DIR / "experiment_22_segment_metrics.csv",
    index=False
)

receiver_df.to_csv(
    RESULTS_DIR / "experiment_22_receiver_metrics.csv",
    index=False
)

channel_df.to_csv(
    RESULTS_DIR / "experiment_22_channel_conditions.csv",
    index=False
)


# ============================================================
# SAVE RECEIVER AUDIO
# ============================================================

def save_audio(filename, audio_data):

    normalized = audio_data / (
        np.max(np.abs(audio_data)) + 1e-12
    )

    pcm = np.int16(
        np.clip(normalized, -1, 1) * 32767
    )

    write(
        str(RESULTS_DIR / filename),
        SAMPLE_RATE,
        pcm
    )


for name, output in receivers.items():

    save_audio(
        f"experiment_22_{name}.wav",
        output
    )


# ============================================================
# FIGURE 1: RANDOM SNR PROFILE
# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(
    range(1, SEGMENT_COUNT + 1),
    random_snr_profile,
    marker="o"
)

plt.xlabel("Segment")
plt.ylabel("Target SNR (dB)")
plt.title("Experiment 22 - Random SNR Profile")
plt.grid(True)

plt.savefig(
    FIGURES_DIR / "experiment_22_snr_profile.png",
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 2: ACTUAL VS ESTIMATED SNR
# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(
    segment_df["segment"],
    segment_df["actual_snr_db"],
    marker="o",
    label="Actual SNR"
)

plt.plot(
    segment_df["segment"],
    segment_df["estimated_snr_db"],
    marker="x",
    label="Estimated SNR"
)

plt.xlabel("Segment")
plt.ylabel("SNR (dB)")
plt.title("Experiment 22 - Actual vs Estimated SNR")
plt.legend()
plt.grid(True)

plt.savefig(
    FIGURES_DIR / "experiment_22_snr_estimation.png",
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 3: CUTOFF SELECTION
# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(
    segment_df["segment"],
    segment_df["adaptive_cutoff_hz"],
    marker="o",
    label="Adaptive"
)

plt.plot(
    segment_df["segment"],
    segment_df["oracle_cutoff_hz"],
    marker="x",
    label="Oracle"
)

plt.xlabel("Segment")
plt.ylabel("Cutoff Frequency (Hz)")
plt.title("Experiment 22 - Adaptive Cutoff Selection")
plt.legend()
plt.grid(True)

plt.savefig(
    FIGURES_DIR / "experiment_22_cutoff_selection.png",
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 4: CORRELATION COMPARISON
# ============================================================

plt.figure(figsize=(10, 5))

plt.bar(
    receiver_df["receiver"],
    receiver_df["correlation"]
)

plt.ylabel("Correlation")
plt.title("Experiment 22 - Receiver Correlation")
plt.xticks(rotation=15)
plt.grid(axis="y")

plt.savefig(
    FIGURES_DIR / "experiment_22_correlation.png",
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 5: RMSE COMPARISON
# ============================================================

plt.figure(figsize=(10, 5))

plt.bar(
    receiver_df["receiver"],
    receiver_df["rmse"]
)

plt.ylabel("RMSE")
plt.title("Experiment 22 - Receiver RMSE")
plt.xticks(rotation=15)
plt.grid(axis="y")

plt.savefig(
    FIGURES_DIR / "experiment_22_rmse.png",
    dpi=300
)

plt.close()


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\nEXPERIMENT 22 COMPLETED")

print(f"Global actual SNR: {global_actual_snr:.4f} dB")
print(f"Global estimated SNR: {global_estimated_snr:.4f} dB")
print(f"Global cutoff: {global_cutoff} Hz")

print(
    f"Segment cutoff matches: "
    f"{selection_matches}/{SEGMENT_COUNT}"
)

print("\nSEGMENT METRICS")

print(
    segment_df[
        [
            "segment",
            "actual_snr_db",
            "estimated_snr_db",
            "adaptive_cutoff_hz",
            "oracle_cutoff_hz",
            "selection_match"
        ]
    ].to_string(index=False)
)

print("\nRECEIVER METRICS")

for row in receiver_metrics:

    print(
        f"{row['receiver']}: "
        f"Correlation={row['correlation']:.6f}, "
        f"RMSE={row['rmse']:.6f}"
    )

print("\nRESULTS DIRECTORY:")
print(RESULTS_DIR)

print("\nFIGURES DIRECTORY:")
print(FIGURES_DIR)
