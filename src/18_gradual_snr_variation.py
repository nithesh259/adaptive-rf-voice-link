import os
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly


# ============================================================
# EXPERIMENT 18: GRADUAL SNR VARIATION
# ============================================================

INPUT_FILE = "data/audio/input_voice.wav"
RESULT_DIR = "results/experiment_18"
FIGURE_DIR = "figures"

SAMPLE_RATE = 16000
UPSAMPLE_FACTOR = 25
CHANNEL_RATE = SAMPLE_RATE * UPSAMPLE_FACTOR

CARRIER_FREQUENCY = 50000
MODULATION_INDEX = 0.7

FIXED_CUTOFF = 3500
LOW_CUTOFF = 1500
HIGH_CUTOFF = 4000

SNR_THRESHOLD = 7.5
FILTER_ORDER = 6

SEGMENT_COUNT = 12

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize(signal):
    peak = np.max(np.abs(signal))

    if peak == 0:
        return signal

    return signal / peak


def add_awgn(signal, target_snr_db, seed):
    rng = np.random.default_rng(seed)

    signal_power = np.mean(signal ** 2)
    noise_power = signal_power / (10 ** (target_snr_db / 10))

    noise = rng.normal(
        0,
        np.sqrt(noise_power),
        len(signal)
    )

    return signal + noise, noise


def calculate_snr(signal, noise):
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)

    return 10 * np.log10(signal_power / noise_power)


def estimate_snr(received):
    n = len(received)

    spectrum = np.fft.rfft(received)

    frequencies = np.fft.rfftfreq(
        n,
        d=1 / CHANNEL_RATE
    )

    power = np.abs(spectrum) ** 2

    signal_band = (
        (frequencies >= 45000) &
        (frequencies <= 55000)
    )

    noise_band = (
        ((frequencies >= 30000) & (frequencies <= 40000)) |
        ((frequencies >= 60000) & (frequencies <= 70000))
    )

    signal_power = np.sum(power[signal_band])

    noise_power = (
        np.mean(power[noise_band]) *
        np.sum(signal_band)
    )

    if noise_power <= 0:
        return 100.0

    measured_snr_db = 10 * np.log10(
        signal_power / noise_power
    )

    measurement_bandwidth = 10000
    nyquist_bandwidth = CHANNEL_RATE / 2

    bandwidth_correction_db = 10 * np.log10(
        nyquist_bandwidth / measurement_bandwidth
    )

    return measured_snr_db - bandwidth_correction_db


def recover_audio(received, cutoff, normalize_output=True):

    analytic = hilbert(received)
    envelope = np.abs(analytic)

    baseband = (
        envelope - np.mean(envelope)
    ) / MODULATION_INDEX

    sos = butter(
        FILTER_ORDER,
        cutoff,
        btype="lowpass",
        fs=CHANNEL_RATE,
        output="sos"
    )

    filtered = sosfiltfilt(sos, baseband)

    recovered = resample_poly(
        filtered,
        1,
        UPSAMPLE_FACTOR
    )

    if normalize_output:
        return normalize(recovered)

    return recovered


def calculate_metrics(reference, recovered):
    length = min(
        len(reference),
        len(recovered)
    )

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
# LOAD REAL AUDIO
# ============================================================

audio, sample_rate = sf.read(INPUT_FILE)

if audio.ndim == 2:
    audio = np.mean(audio, axis=1)

if sample_rate != SAMPLE_RATE:
    raise ValueError(
        f"Expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
    )

audio = normalize(audio)

# Remove DC offset
audio = audio - np.mean(audio)

# Upsample
message = resample_poly(
    audio,
    UPSAMPLE_FACTOR,
    1
)

message = normalize(message)

time = np.arange(len(message)) / CHANNEL_RATE

carrier = np.cos(
    2 * np.pi * CARRIER_FREQUENCY * time
)

# AM modulation
modulated = (
    1 + MODULATION_INDEX * message
) * carrier


# ============================================================
# CREATE GRADUALLY CHANGING SNR PROFILE
# ============================================================

snr_profile = np.array([
    20, 18, 16, 14,
    12, 10, 8, 6,
    4, 6, 8, 10
], dtype=float)

segments = np.array_split(
    np.arange(len(modulated)),
    SEGMENT_COUNT
)

received_segments = []
noise_segments = []
channel_rows = []

for index, segment_indices in enumerate(segments):

    segment_signal = modulated[segment_indices]

    target_snr = snr_profile[index]

    received, noise = add_awgn(
        segment_signal,
        target_snr,
        seed=1800 + index
    )

    actual_snr = calculate_snr(
        segment_signal,
        noise
    )

    received_segments.append(received)
    noise_segments.append(noise)

    channel_rows.append({
        "segment": index + 1,
        "target_snr_db": target_snr,
        "actual_snr_db": actual_snr
    })


received_signal = np.concatenate(received_segments)
noise_signal = np.concatenate(noise_segments)

channel_df = pd.DataFrame(channel_rows)


# ============================================================
# WHOLE-RECORD SNR
# ============================================================

actual_global_snr = calculate_snr(
    modulated,
    noise_signal
)

estimated_global_snr = estimate_snr(
    received_signal
)

global_cutoff = (
    HIGH_CUTOFF
    if estimated_global_snr >= SNR_THRESHOLD
    else LOW_CUTOFF
)


# ============================================================
# RECEIVER 1: FIXED CUTOFF
# ============================================================

fixed_output = recover_audio(
    received_signal,
    FIXED_CUTOFF
)


# ============================================================
# RECEIVER 2: GLOBAL ADAPTIVE
# ============================================================

global_output = recover_audio(
    received_signal,
    global_cutoff
)


# ============================================================
# SAVE AUDIO OUTPUTS
# ============================================================

adaptive_cutoffs = []
oracle_cutoffs = []
segment_rows = []

# Estimate SNR and select a cutoff independently for each segment.
# Filtering is performed on the full waveform later to avoid
# Hilbert-transform and filter edge artifacts at every boundary.

for index, received_segment in enumerate(received_segments):

    actual_snr = channel_df.loc[
        index,
        "actual_snr_db"
    ]

    estimated_snr = estimate_snr(
        received_segment
    )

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

    adaptive_cutoffs.append(adaptive_cutoff)
    oracle_cutoffs.append(oracle_cutoff)

    segment_rows.append({
        "segment": index + 1,
        "target_snr_db": snr_profile[index],
        "actual_snr_db": actual_snr,
        "estimated_snr_db": estimated_snr,
        "adaptive_cutoff_hz": adaptive_cutoff,
        "oracle_cutoff_hz": oracle_cutoff,
        "selection_match": (
            adaptive_cutoff == oracle_cutoff
        )
    })


# ============================================================
# GENERATE FULL-RECORD CANDIDATE RECEIVER OUTPUTS
# ============================================================

# Process the complete received waveform at both cutoff frequencies.
# This avoids restarting the Hilbert transform and filter on every
# short segment.

low_cutoff_full_output = recover_audio(
    received_signal,
    LOW_CUTOFF,
    normalize_output=False
)

high_cutoff_full_output = recover_audio(
    received_signal,
    HIGH_CUTOFF,
    normalize_output=False
)

valid_length = min(
    len(audio),
    len(low_cutoff_full_output),
    len(high_cutoff_full_output)
)

low_cutoff_full_output = low_cutoff_full_output[:valid_length]
high_cutoff_full_output = high_cutoff_full_output[:valid_length]


# ============================================================
# RECONSTRUCT SEGMENT-ADAPTIVE AND ORACLE OUTPUTS
# ============================================================

audio_segments = np.array_split(
    np.arange(valid_length),
    SEGMENT_COUNT
)

adaptive_sources = []
oracle_sources = []

segment_adaptive_raw = np.zeros(valid_length)
segment_oracle_raw = np.zeros(valid_length)

for index, segment_indices in enumerate(audio_segments):

    start_index = segment_indices[0]
    end_index = segment_indices[-1] + 1

    adaptive_source = (
        high_cutoff_full_output
        if adaptive_cutoffs[index] == HIGH_CUTOFF
        else low_cutoff_full_output
    )

    oracle_source = (
        high_cutoff_full_output
        if oracle_cutoffs[index] == HIGH_CUTOFF
        else low_cutoff_full_output
    )

    adaptive_sources.append(adaptive_source)
    oracle_sources.append(oracle_source)

    segment_adaptive_raw[start_index:end_index] = (
        adaptive_source[start_index:end_index]
    )

    segment_oracle_raw[start_index:end_index] = (
        oracle_source[start_index:end_index]
    )


# ============================================================
# CROSSFADE CUTOFF TRANSITIONS
# ============================================================

CROSSFADE_MS = 10

crossfade_samples = max(
    1,
    int(SAMPLE_RATE * CROSSFADE_MS / 1000)
)

half_crossfade = crossfade_samples // 2

for index in range(1, SEGMENT_COUNT):

    boundary = audio_segments[index][0]

    fade_start = max(
        0,
        boundary - half_crossfade
    )

    fade_end = min(
        valid_length,
        boundary + half_crossfade
    )

    if fade_end <= fade_start:
        continue

    fade_length = fade_end - fade_start

    fade_in = np.linspace(
        0.0,
        1.0,
        fade_length,
        endpoint=True
    )

    fade_out = 1.0 - fade_in

    previous_adaptive = adaptive_sources[index - 1]
    next_adaptive = adaptive_sources[index]

    previous_oracle = oracle_sources[index - 1]
    next_oracle = oracle_sources[index]

    segment_adaptive_raw[fade_start:fade_end] = (
        fade_out * previous_adaptive[fade_start:fade_end]
        + fade_in * next_adaptive[fade_start:fade_end]
    )

    segment_oracle_raw[fade_start:fade_end] = (
        fade_out * previous_oracle[fade_start:fade_end]
        + fade_in * next_oracle[fade_start:fade_end]
    )


segment_adaptive_output = normalize(segment_adaptive_raw)
segment_oracle_output = normalize(segment_oracle_raw)

reference_audio = normalize(audio[:valid_length])

# All receiver outputs must have the same sample count.
fixed_output = fixed_output[:valid_length]
global_output = global_output[:valid_length]

receiver_outputs = {
    "fixed": fixed_output,
    "global_adaptive": global_output,
    "segment_adaptive": segment_adaptive_output,
    "segment_oracle": segment_oracle_output
}


# ============================================================
# SAVE AUDIO OUTPUTS
# ============================================================

for name, output in receiver_outputs.items():

    output_path = os.path.join(
        RESULT_DIR,
        f"{name}.wav"
    )

    sf.write(
        output_path,
        output,
        SAMPLE_RATE
    )


# ============================================================
# RECEIVER METRICS
# ============================================================

receiver_rows = []

for name, output in receiver_outputs.items():

    correlation, rmse = calculate_metrics(
        reference_audio,
        output
    )

    receiver_rows.append({
        "receiver": name,
        "actual_total_snr_db": actual_global_snr,
        "estimated_global_snr_db": estimated_global_snr,
        "correlation": correlation,
        "rmse": rmse
    })


# ============================================================
# SAVE CSV FILES
# ============================================================

segment_df = pd.DataFrame(segment_rows)
receiver_df = pd.DataFrame(receiver_rows)

channel_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "experiment_18_channel_conditions.csv"
    ),
    index=False
)

segment_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "experiment_18_segment_metrics.csv"
    ),
    index=False
)

receiver_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "experiment_18_receiver_metrics.csv"
    ),
    index=False
)


# ============================================================
# FIGURE 1: SNR PROFILE
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    channel_df["segment"],
    channel_df["target_snr_db"],
    marker="o",
    label="Target SNR"
)

plt.plot(
    channel_df["segment"],
    channel_df["actual_snr_db"],
    marker="x",
    linestyle="--",
    label="Actual SNR"
)

plt.xlabel("Segment")
plt.ylabel("SNR (dB)")
plt.title("Experiment 18: Gradual SNR Variation")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_18_snr_profile.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 2: SNR ESTIMATION
# ============================================================

plt.figure(figsize=(10, 5))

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
    linestyle="--",
    label="Estimated SNR"
)

plt.axhline(
    SNR_THRESHOLD,
    linestyle=":",
    label="Selection Threshold"
)

plt.xlabel("Segment")
plt.ylabel("SNR (dB)")
plt.title("Experiment 18: Segment SNR Estimation")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_18_snr_estimation.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 3: CUTOFF SELECTION
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    segment_df["segment"],
    segment_df["adaptive_cutoff_hz"],
    marker="o",
    label="Adaptive cutoff"
)

plt.plot(
    segment_df["segment"],
    segment_df["oracle_cutoff_hz"],
    marker="x",
    linestyle="--",
    label="Oracle cutoff"
)

plt.xlabel("Segment")
plt.ylabel("Cutoff Frequency (Hz)")
plt.title("Experiment 18: Adaptive Cutoff Selection")
plt.yticks([LOW_CUTOFF, HIGH_CUTOFF])
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_18_cutoff_selection.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 4: CORRELATION
# ============================================================

plt.figure(figsize=(9, 5))

plt.bar(
    receiver_df["receiver"],
    receiver_df["correlation"]
)

plt.ylabel("Correlation")
plt.title("Experiment 18: Receiver Correlation")
plt.xticks(rotation=15)
plt.grid(axis="y")
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_18_correlation.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 5: RMSE
# ============================================================

plt.figure(figsize=(9, 5))

plt.bar(
    receiver_df["receiver"],
    receiver_df["rmse"]
)

plt.ylabel("RMSE")
plt.title("Experiment 18: Receiver RMSE")
plt.xticks(rotation=15)
plt.grid(axis="y")
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_18_rmse.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# FIGURE 6: AUDIO COMPARISON
# ============================================================

comparison_length = min(
    len(reference_audio),
    len(fixed_output),
    len(global_output),
    len(segment_adaptive_output),
    len(segment_oracle_output)
)

plot_time = np.arange(comparison_length) / SAMPLE_RATE

plt.figure(figsize=(13, 8))

plt.subplot(5, 1, 1)
plt.plot(plot_time, reference_audio[:comparison_length])
plt.title("Reference Audio")

plt.subplot(5, 1, 2)
plt.plot(plot_time, fixed_output[:comparison_length])
plt.title("Fixed Receiver")

plt.subplot(5, 1, 3)
plt.plot(plot_time, global_output[:comparison_length])
plt.title("Global Adaptive Receiver")

plt.subplot(5, 1, 4)
plt.plot(plot_time, segment_adaptive_output[:comparison_length])
plt.title("Segment Adaptive Receiver")

plt.subplot(5, 1, 5)
plt.plot(plot_time, segment_oracle_output[:comparison_length])
plt.title("Segment Oracle Receiver")

plt.xlabel("Time (seconds)")
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_18_audio_comparison.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# FINAL REPORT
# ============================================================

print("\nEXPERIMENT 18: GRADUAL SNR VARIATION")
print("=" * 65)

print(f"Audio duration       : {len(audio) / SAMPLE_RATE:.2f} seconds")
print(f"Number of segments   : {SEGMENT_COUNT}")
print(f"Channel SNR profile  : {snr_profile.tolist()}")

print("\nWHOLE-RECORD SNR")
print("-" * 50)

print(f"Actual SNR           : {actual_global_snr:.4f} dB")
print(f"Estimated SNR        : {estimated_global_snr:.4f} dB")
print(f"Global cutoff        : {global_cutoff} Hz")

print("\nSEGMENT SNR ESTIMATION")
print("-" * 65)

for _, row in segment_df.iterrows():

    print(
        f"Segment {int(row['segment']):2d} | "
        f"Actual: {row['actual_snr_db']:7.3f} dB | "
        f"Estimated: {row['estimated_snr_db']:7.3f} dB | "
        f"Cutoff: {int(row['adaptive_cutoff_hz'])} Hz | "
        f"Match: {row['selection_match']}"
    )

accuracy = segment_df["selection_match"].mean() * 100

print("\nSEGMENT SELECTION ACCURACY")
print("-" * 50)

print(
    f"{segment_df['selection_match'].sum()}/"
    f"{SEGMENT_COUNT} segments ({accuracy:.2f}%)"
)

print("\nRECEIVER PERFORMANCE")
print("-" * 65)

print(receiver_df.to_string(index=False))

print("\nEXPERIMENT 18 COMPLETED")
print("=" * 65)

print(f"Results directory: {RESULT_DIR}")
print(f"Figures directory: {FIGURE_DIR}")