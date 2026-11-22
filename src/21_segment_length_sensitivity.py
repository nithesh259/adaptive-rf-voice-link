
import os
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly


# ============================================================
# EXPERIMENT 21: SEGMENT-LENGTH SENSITIVITY EVALUATION
# ============================================================

INPUT_FILE = "data/audio/input_voice.wav"
RESULT_DIR = "results/experiment_21"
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

# Number of receiver segments being evaluated.
RECEIVER_SEGMENT_COUNTS = [3, 6, 12, 24]

# Keep the underlying channel profile fixed at 12 regions.
CHANNEL_SEGMENT_COUNT = 12

CROSSFADE_MS = 10

# Fixed abrupt channel profile for all configurations.
CHANNEL_SNR_PROFILE = np.array([
    20, 20, 20, 4, 4, 4,
    20, 20, 4, 4, 20, 20
], dtype=float)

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

    noise_power = (
        signal_power /
        (10 ** (target_snr_db / 10))
    )

    noise = rng.normal(
        0,
        np.sqrt(noise_power),
        len(signal)
    )

    return signal + noise, noise


def calculate_snr(signal, noise):

    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)

    if noise_power <= 0:
        return 100.0

    return 10 * np.log10(
        signal_power / noise_power
    )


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

    if not np.any(signal_band) or not np.any(noise_band):
        return 0.0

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

    filtered = sosfiltfilt(
        sos,
        baseband
    )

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


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        os.path.join(FIGURE_DIR, filename),
        dpi=300
    )

    plt.close()


# ============================================================
# LOAD AND PREPARE REAL AUDIO
# ============================================================

audio, sample_rate = sf.read(INPUT_FILE)

if audio.ndim == 2:
    audio = np.mean(audio, axis=1)

if sample_rate != SAMPLE_RATE:

    raise ValueError(
        f"Expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
    )

audio = normalize(audio)
audio = audio - np.mean(audio)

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

modulated = (
    1 + MODULATION_INDEX * message
) * carrier

reference_length = len(audio)


# ============================================================
# GENERATE FIXED CHANNEL CONDITIONS
# ============================================================

channel_segments = np.array_split(
    np.arange(len(modulated)),
    CHANNEL_SEGMENT_COUNT
)

received_segments = []
noise_segments = []
channel_rows = []

for index, segment_indices in enumerate(channel_segments):

    segment_signal = modulated[segment_indices]

    target_snr = CHANNEL_SNR_PROFILE[index]

    received, noise = add_awgn(
        segment_signal,
        target_snr,
        seed=3000 + index
    )

    actual_snr = calculate_snr(
        segment_signal,
        noise
    )

    received_segments.append(received)
    noise_segments.append(noise)

    channel_rows.append({
        "channel_segment": index + 1,
        "target_snr_db": target_snr,
        "actual_snr_db": actual_snr
    })

received_signal = np.concatenate(received_segments)
noise_signal = np.concatenate(noise_segments)

channel_df = pd.DataFrame(channel_rows)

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
# COMMON RECEIVER OUTPUTS
# ============================================================

fixed_output = recover_audio(
    received_signal,
    FIXED_CUTOFF
)

global_output = recover_audio(
    received_signal,
    global_cutoff
)

low_output = recover_audio(
    received_signal,
    LOW_CUTOFF,
    normalize_output=False
)

high_output = recover_audio(
    received_signal,
    HIGH_CUTOFF,
    normalize_output=False
)

valid_length = min(
    reference_length,
    len(fixed_output),
    len(global_output),
    len(low_output),
    len(high_output)
)

reference_audio = normalize(
    audio[:valid_length]
)

fixed_output = fixed_output[:valid_length]
global_output = global_output[:valid_length]
low_output = low_output[:valid_length]
high_output = high_output[:valid_length]


# ============================================================
# SEGMENT-ADAPTIVE RECEIVER
# ============================================================

def run_segment_configuration(segment_count):

    print("\n" + "=" * 70)
    print(f"RECEIVER SEGMENT COUNT: {segment_count}")
    print("=" * 70)

    scenario_dir = os.path.join(
        RESULT_DIR,
        f"segments_{segment_count}"
    )

    os.makedirs(
        scenario_dir,
        exist_ok=True
    )

    channel_indices = np.array_split(
        np.arange(len(received_signal)),
        segment_count
    )

    audio_indices = np.array_split(
        np.arange(valid_length),
        segment_count
    )

    adaptive_cutoffs = []
    oracle_cutoffs = []
    segment_rows = []

    # --------------------------------------------------------
    # ESTIMATE SNR FOR EACH RECEIVER SEGMENT
    # --------------------------------------------------------

    for index in range(segment_count):

        rx_indices = channel_indices[index]

        audio_segment_signal = modulated[rx_indices]
        audio_segment_noise = noise_signal[rx_indices]
        received_segment = received_signal[rx_indices]

        actual_snr = calculate_snr(
            audio_segment_signal,
            audio_segment_noise
        )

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
            "receiver_segment_count": segment_count,
            "segment": index + 1,
            "actual_snr_db": actual_snr,
            "estimated_snr_db": estimated_snr,
            "snr_estimation_error_db": (
                estimated_snr - actual_snr
            ),
            "adaptive_cutoff_hz": adaptive_cutoff,
            "oracle_cutoff_hz": oracle_cutoff,
            "selection_match": (
                adaptive_cutoff == oracle_cutoff
            )
        })

    segment_df = pd.DataFrame(segment_rows)

    # --------------------------------------------------------
    # RECONSTRUCT ADAPTIVE OUTPUT
    # --------------------------------------------------------

    adaptive_raw = np.zeros(valid_length)
    oracle_raw = np.zeros(valid_length)

    adaptive_sources = []
    oracle_sources = []

    for index, indices in enumerate(audio_indices):

        adaptive_source = (
            high_output
            if adaptive_cutoffs[index] == HIGH_CUTOFF
            else low_output
        )

        oracle_source = (
            high_output
            if oracle_cutoffs[index] == HIGH_CUTOFF
            else low_output
        )

        adaptive_sources.append(adaptive_source)
        oracle_sources.append(oracle_source)

        adaptive_raw[indices] = adaptive_source[indices]
        oracle_raw[indices] = oracle_source[indices]

    # --------------------------------------------------------
    # CROSSFADE SEGMENT BOUNDARIES
    # --------------------------------------------------------

    crossfade_samples = max(
        1,
        int(SAMPLE_RATE * CROSSFADE_MS / 1000)
    )

    half_crossfade = crossfade_samples // 2

    for index in range(1, segment_count):

        boundary = audio_indices[index][0]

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
            fade_length
        )

        fade_out = 1.0 - fade_in

        adaptive_raw[fade_start:fade_end] = (
            fade_out *
            adaptive_sources[index - 1][fade_start:fade_end]
            +
            fade_in *
            adaptive_sources[index][fade_start:fade_end]
        )

        oracle_raw[fade_start:fade_end] = (
            fade_out *
            oracle_sources[index - 1][fade_start:fade_end]
            +
            fade_in *
            oracle_sources[index][fade_start:fade_end]
        )

    adaptive_output = normalize(adaptive_raw)
    oracle_output = normalize(oracle_raw)

    # --------------------------------------------------------
    # RECEIVER METRICS
    # --------------------------------------------------------

    receiver_outputs = {
        "fixed": fixed_output,
        "global_adaptive": global_output,
        "segment_adaptive": adaptive_output,
        "segment_oracle": oracle_output
    }

    receiver_rows = []

    for receiver_name, output in receiver_outputs.items():

        correlation, rmse = calculate_metrics(
            reference_audio,
            output
        )

        receiver_rows.append({
            "receiver_segment_count": segment_count,
            "receiver": receiver_name,
            "correlation": correlation,
            "rmse": rmse,
            "actual_global_snr_db": actual_global_snr,
            "estimated_global_snr_db": estimated_global_snr
        })

        sf.write(
            os.path.join(
                scenario_dir,
                f"{receiver_name}.wav"
            ),
            output,
            SAMPLE_RATE
        )

    receiver_df = pd.DataFrame(receiver_rows)

    # --------------------------------------------------------
    # SAVE CSV RESULTS
    # --------------------------------------------------------

    segment_df.to_csv(
        os.path.join(
            scenario_dir,
            f"experiment_21_segments_{segment_count}_metrics.csv"
        ),
        index=False
    )

    receiver_df.to_csv(
        os.path.join(
            scenario_dir,
            f"experiment_21_segments_{segment_count}_receivers.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # SEGMENT SNR AND CUTOFF FIGURE
    # --------------------------------------------------------

    plt.figure(figsize=(11, 5))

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

    plt.xlabel("Receiver Segment")
    plt.ylabel("SNR (dB)")
    plt.title(
        f"Experiment 21: SNR Estimation ({segment_count} Segments)"
    )

    plt.grid(True)
    plt.legend()

    save_figure(
        f"experiment_21_segments_{segment_count}_snr.png"
    )

    # --------------------------------------------------------
    # CUTOFF SELECTION FIGURE
    # --------------------------------------------------------

    plt.figure(figsize=(11, 5))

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

    plt.xlabel("Receiver Segment")
    plt.ylabel("Cutoff Frequency (Hz)")
    plt.title(
        f"Experiment 21: Cutoff Selection ({segment_count} Segments)"
    )

    plt.yticks([LOW_CUTOFF, HIGH_CUTOFF])
    plt.grid(True)
    plt.legend()

    save_figure(
        f"experiment_21_segments_{segment_count}_cutoff.png"
    )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    accuracy = (
        segment_df["selection_match"].mean() * 100
    )

    mean_absolute_snr_error = (
        segment_df["snr_estimation_error_db"].abs().mean()
    )

    print("\nSEGMENT SELECTION ACCURACY")
    print("-" * 55)

    print(
        f"{segment_df['selection_match'].sum()}/"
        f"{segment_count} "
        f"({accuracy:.2f}%)"
    )

    print(
        f"Mean absolute SNR estimation error: "
        f"{mean_absolute_snr_error:.4f} dB"
    )

    print("\nRECEIVER PERFORMANCE")
    print("-" * 65)

    print(
        receiver_df.to_string(index=False)
    )

    return segment_df, receiver_df


# ============================================================
# RUN ALL SEGMENT CONFIGURATIONS
# ============================================================

all_segment_results = []
all_receiver_results = []

for segment_count in RECEIVER_SEGMENT_COUNTS:

    segment_df, receiver_df = run_segment_configuration(
        segment_count
    )

    all_segment_results.append(segment_df)
    all_receiver_results.append(receiver_df)


# ============================================================
# COMBINE RESULTS
# ============================================================

combined_segment_df = pd.concat(
    all_segment_results,
    ignore_index=True
)

combined_receiver_df = pd.concat(
    all_receiver_results,
    ignore_index=True
)

combined_segment_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "experiment_21_all_segment_metrics.csv"
    ),
    index=False
)

combined_receiver_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "experiment_21_all_receiver_metrics.csv"
    ),
    index=False
)

channel_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "experiment_21_channel_conditions.csv"
    ),
    index=False
)


# ============================================================
# FIGURE 1: CORRELATION VS SEGMENT COUNT
# ============================================================

correlation_pivot = combined_receiver_df.pivot(
    index="receiver_segment_count",
    columns="receiver",
    values="correlation"
)

correlation_pivot.plot(
    marker="o",
    figsize=(10, 5)
)

plt.xlabel("Number of Receiver Segments")
plt.ylabel("Correlation")
plt.title("Experiment 21: Correlation vs Segment Count")
plt.xticks(RECEIVER_SEGMENT_COUNTS)
plt.grid(True)
plt.legend(title="Receiver")

save_figure(
    "experiment_21_correlation_comparison.png"
)


# ============================================================
# FIGURE 2: RMSE VS SEGMENT COUNT
# ============================================================

rmse_pivot = combined_receiver_df.pivot(
    index="receiver_segment_count",
    columns="receiver",
    values="rmse"
)

rmse_pivot.plot(
    marker="o",
    figsize=(10, 5)
)

plt.xlabel("Number of Receiver Segments")
plt.ylabel("RMSE")
plt.title("Experiment 21: RMSE vs Segment Count")
plt.xticks(RECEIVER_SEGMENT_COUNTS)
plt.grid(True)
plt.legend(title="Receiver")

save_figure(
    "experiment_21_rmse_comparison.png"
)


# ============================================================
# FIGURE 3: CUTOFF SELECTION ACCURACY
# ============================================================

accuracy_df = (
    combined_segment_df
    .groupby("receiver_segment_count")["selection_match"]
    .mean() * 100
)

plt.figure(figsize=(9, 5))

plt.plot(
    accuracy_df.index,
    accuracy_df.values,
    marker="o"
)

plt.xlabel("Number of Receiver Segments")
plt.ylabel("Selection Accuracy (%)")
plt.title("Experiment 21: Cutoff Selection Accuracy")
plt.xticks(RECEIVER_SEGMENT_COUNTS)
plt.ylim(0, 105)
plt.grid(True)

save_figure(
    "experiment_21_selection_accuracy.png"
)


# ============================================================
# FIGURE 4: SNR ESTIMATION ERROR
# ============================================================

error_df = (
    combined_segment_df
    .assign(
        absolute_error=lambda df:
        df["snr_estimation_error_db"].abs()
    )
    .groupby("receiver_segment_count")["absolute_error"]
    .mean()
)

plt.figure(figsize=(9, 5))

plt.plot(
    error_df.index,
    error_df.values,
    marker="o"
)

plt.xlabel("Number of Receiver Segments")
plt.ylabel("Mean Absolute SNR Error (dB)")
plt.title("Experiment 21: SNR Estimation Error vs Segment Count")
plt.xticks(RECEIVER_SEGMENT_COUNTS)
plt.grid(True)

save_figure(
    "experiment_21_snr_estimation_error.png"
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT 21: SEGMENT-LENGTH SENSITIVITY EVALUATION")
print("=" * 70)

print("\nFIXED CHANNEL SNR PROFILE")
print("-" * 55)
print(CHANNEL_SNR_PROFILE.tolist())

print(f"\nActual global SNR    : {actual_global_snr:.4f} dB")
print(f"Estimated global SNR : {estimated_global_snr:.4f} dB")
print(f"Global cutoff        : {global_cutoff} Hz")

print("\nCOMBINED RECEIVER PERFORMANCE")
print("-" * 70)

print(
    combined_receiver_df.to_string(index=False)
)

print("\nSEGMENT SELECTION ACCURACY")
print("-" * 55)

for segment_count in RECEIVER_SEGMENT_COUNTS:

    subset = combined_segment_df[
        combined_segment_df["receiver_segment_count"]
        == segment_count
    ]

    matches = subset["selection_match"].sum()
    accuracy = subset["selection_match"].mean() * 100

    print(
        f"{segment_count:2d} segments: "
        f"{matches}/{segment_count} "
        f"({accuracy:.2f}%)"
    )

print("\nEXPERIMENT 21 COMPLETED")
print("=" * 70)

print(f"Results directory: {RESULT_DIR}")
print(f"Figures directory: {FIGURE_DIR}")
