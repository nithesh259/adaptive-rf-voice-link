
import os
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly


# ============================================================
# EXPERIMENT 17: TIME-VARYING SNR VALIDATION
# ============================================================

INPUT_FILE = "data/audio/input_voice.wav"

RESULT_DIR = "results/experiment_17"
FIGURE_DIR = "figures"

SAMPLE_RATE = 16000
UPSAMPLE_FACTOR = 25
CHANNEL_RATE = SAMPLE_RATE * UPSAMPLE_FACTOR

CARRIER_FREQUENCY = 50000
MODULATION_INDEX = 0.7

# Three consecutive channel conditions
SEGMENT_SNR_VALUES = [20, 2, 15]

FIXED_CUTOFF = 3500
LOW_SNR_CUTOFF = 1500
HIGH_SNR_CUTOFF = 4000

SNR_THRESHOLD_DB = 7.5
FILTER_ORDER = 6

SIGNAL_BANDWIDTH = 8000

NOISE_BAND_1 = (30000, 40000)
NOISE_BAND_2 = (60000, 70000)

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# ============================================================
# 1. LOAD AND PREPARE REAL AUDIO
# ============================================================

print("\nEXPERIMENT 17: TIME-VARYING SNR VALIDATION")
print("=" * 65)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Audio file not found: {INPUT_FILE}"
    )

audio, sample_rate = sf.read(INPUT_FILE)

if audio.ndim > 1:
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

original_audio = audio / peak

message = resample_poly(
    original_audio,
    UPSAMPLE_FACTOR,
    1
)

time = np.arange(len(message)) / CHANNEL_RATE

carrier = np.cos(
    2 * np.pi * CARRIER_FREQUENCY * time
)

modulated_signal = (
    1 + MODULATION_INDEX * message
) * carrier

print(f"Audio sample rate : {SAMPLE_RATE} Hz")
print(f"Channel sample rate: {CHANNEL_RATE} Hz")
print(f"Audio duration    : {len(original_audio) / SAMPLE_RATE:.2f} seconds")
print(f"Carrier frequency : {CARRIER_FREQUENCY} Hz")
print(f"Modulation index  : {MODULATION_INDEX}")
print(f"Channel SNR values: {SEGMENT_SNR_VALUES}")


# ============================================================
# 2. GENERATE AWGN FOR EACH CHANNEL SEGMENT
# ============================================================

def add_awgn(signal, target_snr_db, seed):

    rng = np.random.default_rng(seed)

    signal_power = np.mean(signal ** 2)

    if signal_power <= 0:
        raise ValueError("Cannot add noise to zero-power signal.")

    noise_power = signal_power / (
        10 ** (target_snr_db / 10)
    )

    noise = rng.normal(
        0,
        np.sqrt(noise_power),
        len(signal)
    )

    received = signal + noise

    actual_noise = received - signal

    actual_snr = 10 * np.log10(
        signal_power / np.mean(actual_noise ** 2)
    )

    return received, actual_snr


# Boundaries are based on original audio samples.
# Multiplication by UPSAMPLE_FACTOR aligns them to channel samples.

audio_boundaries = np.linspace(
    0,
    len(original_audio),
    len(SEGMENT_SNR_VALUES) + 1,
    dtype=int
)

channel_boundaries = (
    audio_boundaries * UPSAMPLE_FACTOR
)

received_segments = []
segment_information = []

for index, target_snr in enumerate(SEGMENT_SNR_VALUES):

    start = channel_boundaries[index]
    end = channel_boundaries[index + 1]

    transmitted_segment = modulated_signal[start:end]

    received_segment, actual_snr = add_awgn(
        transmitted_segment,
        target_snr,
        seed=1700 + index
    )

    received_segments.append(received_segment)

    segment_information.append({
        "segment": index + 1,
        "target_snr_db": target_snr,
        "actual_snr_db": actual_snr,
        "start_audio_sample": audio_boundaries[index],
        "end_audio_sample": audio_boundaries[index + 1],
        "duration_seconds": (
            audio_boundaries[index + 1]
            - audio_boundaries[index]
        ) / SAMPLE_RATE
    })

    print(
        f"Segment {index + 1}: "
        f"Target={target_snr} dB, "
        f"Actual={actual_snr:.4f} dB"
    )

received_signal = np.concatenate(received_segments)

if len(received_signal) != len(modulated_signal):
    raise ValueError("Received signal length mismatch.")


# ============================================================
# 3. INDEPENDENT SNR ESTIMATION
# ============================================================

def estimate_snr(received_signal, fs, fc):

    number_of_samples = len(received_signal)

    fft_values = np.fft.rfft(received_signal)

    frequencies = np.fft.rfftfreq(
        number_of_samples,
        d=1.0 / fs
    )

    power = (
        np.abs(fft_values) ** 2
        / number_of_samples ** 2
    )

    if number_of_samples % 2 == 0:
        power[1:-1] *= 2
    else:
        power[1:] *= 2

    signal_mask = (
        (frequencies >= fc - SIGNAL_BANDWIDTH)
        &
        (frequencies <= fc + SIGNAL_BANDWIDTH)
    )

    noise_mask_1 = (
        (frequencies >= NOISE_BAND_1[0])
        &
        (frequencies <= NOISE_BAND_1[1])
    )

    noise_mask_2 = (
        (frequencies >= NOISE_BAND_2[0])
        &
        (frequencies <= NOISE_BAND_2[1])
    )

    noise_mask = noise_mask_1 | noise_mask_2

    if not np.any(signal_mask):
        raise ValueError("AM signal band contains no FFT bins.")

    if not np.any(noise_mask):
        raise ValueError("Noise estimation bands contain no FFT bins.")

    estimated_noise_per_bin = np.mean(
        power[noise_mask]
    )

    signal_band_bin_count = np.count_nonzero(
        signal_mask
    )

    estimated_noise_inband = (
        estimated_noise_per_bin
        * signal_band_bin_count
    )

    total_noise_bins = np.count_nonzero(
        (frequencies > 0)
        &
        (frequencies < fs / 2)
    )

    estimated_noise_power = (
        estimated_noise_per_bin
        * total_noise_bins
    )

    total_inband_power = np.sum(
        power[signal_mask]
    )

    estimated_signal_power = max(
        total_inband_power - estimated_noise_inband,
        np.finfo(float).tiny
    )

    estimated_noise_power = max(
        estimated_noise_power,
        np.finfo(float).tiny
    )

    return 10 * np.log10(
        estimated_signal_power / estimated_noise_power
    )


# ============================================================
# 4. ADAPTIVE CUTOFF SELECTION
# ============================================================

def select_adaptive_cutoff(estimated_snr_db):

    if estimated_snr_db < SNR_THRESHOLD_DB:
        return LOW_SNR_CUTOFF

    return HIGH_SNR_CUTOFF


def select_oracle_cutoff(actual_snr_db):

    if actual_snr_db < SNR_THRESHOLD_DB:
        return LOW_SNR_CUTOFF

    return HIGH_SNR_CUTOFF


# ============================================================
# 5. AUDIO RECOVERY
# ============================================================

def recover_segment(received, cutoff):

    envelope = np.abs(
        hilbert(received)
    )

    recovered = (
        envelope - np.mean(envelope)
    ) / MODULATION_INDEX

    sos = butter(
        FILTER_ORDER,
        cutoff,
        btype="lowpass",
        fs=CHANNEL_RATE,
        output="sos"
    )

    filtered = sosfiltfilt(
        sos,
        recovered
    )

    return filtered[::UPSAMPLE_FACTOR]


def normalize_audio(signal):

    signal = signal - np.mean(signal)

    output_peak = np.max(np.abs(signal))

    if output_peak > 0:
        signal = signal / output_peak

    return signal


def recover_full_signal(received, cutoff):

    recovered = recover_segment(
        received,
        cutoff
    )

    recovered = recovered[:len(original_audio)]

    if len(recovered) != len(original_audio):
        raise ValueError("Recovered audio length mismatch.")

    return normalize_audio(recovered)


# ============================================================
# 6. QUALITY METRICS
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
# 7. ESTIMATE SNR FOR EACH SEGMENT
# ============================================================

segment_metrics = []

for index, received_segment in enumerate(received_segments):

    estimated_snr = estimate_snr(
        received_segment,
        CHANNEL_RATE,
        CARRIER_FREQUENCY
    )

    actual_snr = segment_information[index]["actual_snr_db"]

    adaptive_cutoff = select_adaptive_cutoff(
        estimated_snr
    )

    oracle_cutoff = select_oracle_cutoff(
        actual_snr
    )

    segment_metrics.append({
        "segment": index + 1,
        "target_snr_db": SEGMENT_SNR_VALUES[index],
        "actual_snr_db": actual_snr,
        "estimated_snr_db": estimated_snr,
        "adaptive_cutoff_hz": adaptive_cutoff,
        "oracle_cutoff_hz": oracle_cutoff,
        "selection_match": adaptive_cutoff == oracle_cutoff
    })

    print(
        f"\nSegment {index + 1} SNR estimation"
    )
    print(f"Actual SNR    : {actual_snr:.4f} dB")
    print(f"Estimated SNR : {estimated_snr:.4f} dB")
    print(f"Adaptive cutoff: {adaptive_cutoff} Hz")
    print(f"Oracle cutoff  : {oracle_cutoff} Hz")


# ============================================================
# 8. GLOBAL AND SEGMENT-WISE RECEIVERS
# ============================================================

global_estimated_snr = estimate_snr(
    received_signal,
    CHANNEL_RATE,
    CARRIER_FREQUENCY
)

global_adaptive_cutoff = select_adaptive_cutoff(
    global_estimated_snr
)

total_actual_snr = 10 * np.log10(
    np.mean(modulated_signal ** 2)
    /
    np.mean((received_signal - modulated_signal) ** 2)
)

print("\nWHOLE-RECORD SNR")
print("-" * 50)
print(f"Actual SNR       : {total_actual_snr:.4f} dB")
print(f"Estimated SNR    : {global_estimated_snr:.4f} dB")
print(f"Global cutoff    : {global_adaptive_cutoff} Hz")


# Receiver 1: Fixed cutoff over the complete recording

fixed_output = recover_full_signal(
    received_signal,
    FIXED_CUTOFF
)


# Receiver 2: One adaptive cutoff over the complete recording

global_adaptive_output = recover_full_signal(
    received_signal,
    global_adaptive_cutoff
)


# Receiver 3: Independent adaptive cutoff per segment

segment_adaptive_outputs = []

for index, received_segment in enumerate(received_segments):

    cutoff = segment_metrics[index]["adaptive_cutoff_hz"]

    recovered_segment = recover_segment(
        received_segment,
        cutoff
    )

    expected_length = (
        audio_boundaries[index + 1]
        - audio_boundaries[index]
    )

    recovered_segment = recovered_segment[:expected_length]

    if len(recovered_segment) != expected_length:
        raise ValueError(
            f"Segment {index + 1} recovered length mismatch."
        )

    segment_adaptive_outputs.append(recovered_segment)

segment_adaptive_output = normalize_audio(
    np.concatenate(segment_adaptive_outputs)
)


# Receiver 4: Oracle segment-wise reference

oracle_outputs = []

for index, received_segment in enumerate(received_segments):

    cutoff = segment_metrics[index]["oracle_cutoff_hz"]

    recovered_segment = recover_segment(
        received_segment,
        cutoff
    )

    expected_length = (
        audio_boundaries[index + 1]
        - audio_boundaries[index]
    )

    oracle_outputs.append(
        recovered_segment[:expected_length]
    )

oracle_output = normalize_audio(
    np.concatenate(oracle_outputs)
)


# ============================================================
# 9. COMPARE RECEIVER PERFORMANCE
# ============================================================

receiver_outputs = {
    "fixed": fixed_output,
    "global_adaptive": global_adaptive_output,
    "segment_adaptive": segment_adaptive_output,
    "segment_oracle": oracle_output
}

all_metrics = []

print("\nRECEIVER PERFORMANCE")
print("-" * 65)

for receiver_name, recovered in receiver_outputs.items():

    correlation, rmse = calculate_metrics(
        original_audio,
        recovered
    )

    all_metrics.append({
        "receiver": receiver_name,
        "actual_total_snr_db": total_actual_snr,
        "estimated_global_snr_db": global_estimated_snr,
        "correlation": correlation,
        "rmse": rmse
    })

    sf.write(
        os.path.join(
            RESULT_DIR,
            f"{receiver_name}.wav"
        ),
        recovered,
        SAMPLE_RATE
    )

    print(
        f"{receiver_name:18s} | "
        f"Correlation: {correlation:.4f} | "
        f"RMSE: {rmse:.4f}"
    )


# ============================================================
# 10. SAVE METRICS
# ============================================================

receiver_df = pd.DataFrame(all_metrics)

receiver_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "experiment_17_receiver_metrics.csv"
    ),
    index=False
)

segment_df = pd.DataFrame(segment_metrics)

segment_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "experiment_17_segment_metrics.csv"
    ),
    index=False
)

channel_df = pd.DataFrame(segment_information)

channel_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "experiment_17_channel_conditions.csv"
    ),
    index=False
)

print("\nCSV files saved.")


# ============================================================
# 11. ACTUAL VS ESTIMATED SEGMENT SNR
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    segment_df["segment"],
    segment_df["actual_snr_db"],
    marker="o",
    label="Actual SNR"
)

plt.plot(
    segment_df["segment"],
    segment_df["estimated_snr_db"],
    marker="s",
    linestyle="--",
    label="Estimated SNR"
)

plt.axhline(
    SNR_THRESHOLD_DB,
    linestyle=":",
    label=f"Threshold ({SNR_THRESHOLD_DB} dB)"
)

plt.xlabel("Channel Segment")
plt.ylabel("SNR (dB)")
plt.title("Experiment 17: Actual vs Estimated Segment SNR")
plt.xticks([1, 2, 3])
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_17_snr_estimation.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 12. CUTOFF SELECTION COMPARISON
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    segment_df["segment"],
    segment_df["adaptive_cutoff_hz"],
    marker="o",
    label="Segment adaptive"
)

plt.plot(
    segment_df["segment"],
    segment_df["oracle_cutoff_hz"],
    marker="s",
    linestyle="--",
    label="Oracle"
)

plt.axhline(
    FIXED_CUTOFF,
    linestyle=":",
    label="Fixed cutoff"
)

plt.xlabel("Channel Segment")
plt.ylabel("Filter Cutoff (Hz)")
plt.title("Experiment 17: Adaptive Cutoff Selection")
plt.xticks([1, 2, 3])
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_17_cutoff_selection.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 13. RECEIVER CORRELATION COMPARISON
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    receiver_df["receiver"],
    receiver_df["correlation"]
)

plt.xlabel("Receiver")
plt.ylabel("Correlation")
plt.title("Experiment 17: Receiver Correlation Comparison")
plt.grid(axis="y")
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_17_correlation.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 14. RECEIVER RMSE COMPARISON
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    receiver_df["receiver"],
    receiver_df["rmse"]
)

plt.xlabel("Receiver")
plt.ylabel("RMSE")
plt.title("Experiment 17: Receiver RMSE Comparison")
plt.grid(axis="y")
plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_17_rmse.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 15. AUDIO COMPARISON
# ============================================================

plot_duration = min(
    2.0,
    len(original_audio) / SAMPLE_RATE
)

plot_samples = int(plot_duration * SAMPLE_RATE)

plot_time = (
    np.arange(plot_samples) / SAMPLE_RATE
)

plt.figure(figsize=(13, 8))

plt.subplot(3, 1, 1)

plt.plot(
    plot_time,
    original_audio[:plot_samples]
)

plt.title("Original Audio")
plt.ylabel("Amplitude")
plt.grid(True)

plt.subplot(3, 1, 2)

plt.plot(
    plot_time,
    segment_adaptive_output[:plot_samples]
)

plt.title("Segment-Wise Adaptive Receiver")
plt.ylabel("Amplitude")
plt.grid(True)

plt.subplot(3, 1, 3)

plt.plot(
    plot_time,
    fixed_output[:plot_samples]
)

plt.title("Fixed-Cutoff Receiver")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_DIR,
        "experiment_17_audio_comparison.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\nEXPERIMENT 17 COMPLETED")
print("=" * 65)

print("\nSegment selection accuracy:")

selection_accuracy = (
    segment_df["selection_match"].mean() * 100
)

print(
    f"{segment_df['selection_match'].sum()}/"
    f"{len(segment_df)} segments "
    f"({selection_accuracy:.2f}%)"
)

print("\nReceiver metrics:")
print(receiver_df.to_string(index=False))

print("\nResults directory:", RESULT_DIR)
print("Figures directory:", FIGURE_DIR)
