
import os
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly


# ============================================================
# EXPERIMENT 20: SNR TRANSITION-SPEED EVALUATION
# ============================================================

INPUT_FILE = "data/audio/input_voice.wav"
RESULT_DIR = "results/experiment_20"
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
CROSSFADE_MS = 10

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

# Three channel conditions with different transition speeds.
SCENARIOS = {
    "slow": np.array([
        20, 18, 16, 14, 12, 10,
        8, 6, 4, 6, 8, 10
    ], dtype=float),

    "medium": np.array([
        20, 20, 20, 14, 14, 14,
        8, 8, 8, 4, 4, 4
    ], dtype=float),

    "fast": np.array([
        20, 20, 20, 4, 4, 4,
        20, 20, 4, 4, 20, 20
    ], dtype=float)
}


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

# Split the modulated waveform into 12 channel segments.
channel_segments = np.array_split(
    np.arange(len(modulated)),
    SEGMENT_COUNT
)

audio_segments = np.array_split(
    np.arange(reference_length),
    SEGMENT_COUNT
)


# ============================================================
# RUN ONE TRANSITION-SPEED SCENARIO
# ============================================================

def run_scenario(scenario_name, snr_profile):

    scenario_dir = os.path.join(
        RESULT_DIR,
        scenario_name
    )

    os.makedirs(scenario_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print(f"SCENARIO: {scenario_name.upper()} SNR TRANSITIONS")
    print("=" * 70)

    received_segments = []
    noise_segments = []
    channel_rows = []

    # --------------------------------------------------------
    # CREATE PIECEWISE SNR CHANNEL
    # --------------------------------------------------------

    for index, segment_indices in enumerate(channel_segments):

        segment_signal = modulated[segment_indices]

        target_snr = snr_profile[index]

        received, noise = add_awgn(
            segment_signal,
            target_snr,
            seed=2000 + index
        )

        actual_snr = calculate_snr(
            segment_signal,
            noise
        )

        received_segments.append(received)
        noise_segments.append(noise)

        channel_rows.append({
            "scenario": scenario_name,
            "segment": index + 1,
            "target_snr_db": target_snr,
            "actual_snr_db": actual_snr
        })

    received_signal = np.concatenate(received_segments)
    noise_signal = np.concatenate(noise_segments)

    channel_df = pd.DataFrame(channel_rows)

    # --------------------------------------------------------
    # WHOLE-RECORD SNR
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # RECEIVER 1: FIXED CUTOFF
    # --------------------------------------------------------

    fixed_output = recover_audio(
        received_signal,
        FIXED_CUTOFF
    )

    # --------------------------------------------------------
    # RECEIVER 2: GLOBAL ADAPTIVE
    # --------------------------------------------------------

    global_output = recover_audio(
        received_signal,
        global_cutoff
    )

    # --------------------------------------------------------
    # SEGMENT SNR ESTIMATION AND CUTOFF SELECTION
    # --------------------------------------------------------

    adaptive_cutoffs = []
    oracle_cutoffs = []
    segment_rows = []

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
            "scenario": scenario_name,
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

    segment_df = pd.DataFrame(segment_rows)

    # --------------------------------------------------------
    # FULL-RECORD CANDIDATE RECEIVER OUTPUTS
    # --------------------------------------------------------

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
        len(low_output),
        len(high_output)
    )

    low_output = low_output[:valid_length]
    high_output = high_output[:valid_length]

    # --------------------------------------------------------
    # SEGMENT-ADAPTIVE AND ORACLE RECONSTRUCTION
    # --------------------------------------------------------

    valid_audio_segments = np.array_split(
        np.arange(valid_length),
        SEGMENT_COUNT
    )

    segment_adaptive_raw = np.zeros(valid_length)
    segment_oracle_raw = np.zeros(valid_length)

    adaptive_sources = []
    oracle_sources = []

    for index, indices in enumerate(valid_audio_segments):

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

        segment_adaptive_raw[indices] = (
            adaptive_source[indices]
        )

        segment_oracle_raw[indices] = (
            oracle_source[indices]
        )

    # --------------------------------------------------------
    # CROSSFADE TRANSITIONS
    # --------------------------------------------------------

    crossfade_samples = max(
        1,
        int(SAMPLE_RATE * CROSSFADE_MS / 1000)
    )

    half_crossfade = crossfade_samples // 2

    for index in range(1, SEGMENT_COUNT):

        boundary = valid_audio_segments[index][0]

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

        segment_adaptive_raw[fade_start:fade_end] = (
            fade_out * adaptive_sources[index - 1][fade_start:fade_end]
            + fade_in * adaptive_sources[index][fade_start:fade_end]
        )

        segment_oracle_raw[fade_start:fade_end] = (
            fade_out * oracle_sources[index - 1][fade_start:fade_end]
            + fade_in * oracle_sources[index][fade_start:fade_end]
        )

    segment_adaptive_output = normalize(segment_adaptive_raw)
    segment_oracle_output = normalize(segment_oracle_raw)

    reference_audio = normalize(audio[:valid_length])

    fixed_output = fixed_output[:valid_length]
    global_output = global_output[:valid_length]

    receiver_outputs = {
        "fixed": fixed_output,
        "global_adaptive": global_output,
        "segment_adaptive": segment_adaptive_output,
        "segment_oracle": segment_oracle_output
    }

    # --------------------------------------------------------
    # SAVE AUDIO OUTPUTS
    # --------------------------------------------------------

    for name, output in receiver_outputs.items():

        sf.write(
            os.path.join(
                scenario_dir,
                f"{name}.wav"
            ),
            output,
            SAMPLE_RATE
        )

    # --------------------------------------------------------
    # RECEIVER METRICS
    # --------------------------------------------------------

    receiver_rows = []

    for name, output in receiver_outputs.items():

        correlation, rmse = calculate_metrics(
            reference_audio,
            output
        )

        receiver_rows.append({
            "scenario": scenario_name,
            "receiver": name,
            "actual_total_snr_db": actual_global_snr,
            "estimated_global_snr_db": estimated_global_snr,
            "global_cutoff_hz": global_cutoff,
            "correlation": correlation,
            "rmse": rmse
        })

    receiver_df = pd.DataFrame(receiver_rows)

    # --------------------------------------------------------
    # SAVE SCENARIO CSV FILES
    # --------------------------------------------------------

    channel_df.to_csv(
        os.path.join(
            scenario_dir,
            f"experiment_20_{scenario_name}_channel.csv"
        ),
        index=False
    )

    segment_df.to_csv(
        os.path.join(
            scenario_dir,
            f"experiment_20_{scenario_name}_segments.csv"
        ),
        index=False
    )

    receiver_df.to_csv(
        os.path.join(
            scenario_dir,
            f"experiment_20_{scenario_name}_receivers.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # SCENARIO FIGURE: SNR PROFILE
    # --------------------------------------------------------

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
    plt.title(
        f"Experiment 20: {scenario_name.title()} SNR Transition"
    )

    plt.xticks(range(1, SEGMENT_COUNT + 1))
    plt.grid(True)
    plt.legend()

    save_figure(
        f"experiment_20_{scenario_name}_snr_profile.png"
    )

    # --------------------------------------------------------
    # SCENARIO FIGURE: CUTOFF SELECTION
    # --------------------------------------------------------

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
    plt.title(
        f"Experiment 20: {scenario_name.title()} Cutoff Selection"
    )

    plt.xticks(range(1, SEGMENT_COUNT + 1))
    plt.yticks([LOW_CUTOFF, HIGH_CUTOFF])
    plt.grid(True)
    plt.legend()

    save_figure(
        f"experiment_20_{scenario_name}_cutoff.png"
    )

    # --------------------------------------------------------
    # SCENARIO FIGURE: AUDIO COMPARISON
    # --------------------------------------------------------

    comparison_length = min(
        len(reference_audio),
        len(fixed_output),
        len(global_output),
        len(segment_adaptive_output),
        len(segment_oracle_output)
    )

    plot_time = (
        np.arange(comparison_length) / SAMPLE_RATE
    )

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

    save_figure(
        f"experiment_20_{scenario_name}_audio.png"
    )

    # --------------------------------------------------------
    # SCENARIO REPORT
    # --------------------------------------------------------

    accuracy = (
        segment_df["selection_match"].mean() * 100
    )

    print("\nCHANNEL SNR PROFILE")
    print("-" * 55)
    print(snr_profile.tolist())

    print("\nWHOLE-RECORD SNR")
    print("-" * 55)

    print(f"Actual global SNR    : {actual_global_snr:.4f} dB")
    print(f"Estimated global SNR : {estimated_global_snr:.4f} dB")
    print(f"Global cutoff        : {global_cutoff} Hz")

    print("\nSEGMENT SELECTION")
    print("-" * 55)

    print(
        f"{segment_df['selection_match'].sum()}/"
        f"{SEGMENT_COUNT} segments ({accuracy:.2f}%)"
    )

    print("\nRECEIVER PERFORMANCE")
    print("-" * 70)
    print(receiver_df.to_string(index=False))

    return channel_df, segment_df, receiver_df


# ============================================================
# RUN ALL THREE SCENARIOS
# ============================================================

all_channel_results = []
all_segment_results = []
all_receiver_results = []

for scenario_name, snr_profile in SCENARIOS.items():

    channel_df, segment_df, receiver_df = run_scenario(
        scenario_name,
        snr_profile
    )

    all_channel_results.append(channel_df)
    all_segment_results.append(segment_df)
    all_receiver_results.append(receiver_df)


# ============================================================
# COMBINE ALL SCENARIO RESULTS
# ============================================================

combined_channel_df = pd.concat(
    all_channel_results,
    ignore_index=True
)

combined_segment_df = pd.concat(
    all_segment_results,
    ignore_index=True
)

combined_receiver_df = pd.concat(
    all_receiver_results,
    ignore_index=True
)

combined_channel_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "experiment_20_all_channel_conditions.csv"
    ),
    index=False
)

combined_segment_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "experiment_20_all_segment_metrics.csv"
    ),
    index=False
)

combined_receiver_df.to_csv(
    os.path.join(
        RESULT_DIR,
        "experiment_20_all_receiver_metrics.csv"
    ),
    index=False
)


# ============================================================
# FIGURE 1: TRANSITION SPEED COMPARISON
# ============================================================

plt.figure(figsize=(11, 5))

for scenario_name in SCENARIOS:

    scenario_data = combined_channel_df[
        combined_channel_df["scenario"] == scenario_name
    ]

    plt.plot(
        scenario_data["segment"],
        scenario_data["target_snr_db"],
        marker="o",
        label=scenario_name.title()
    )

plt.xlabel("Segment")
plt.ylabel("Target SNR (dB)")
plt.title("Experiment 20: SNR Transition-Speed Comparison")
plt.xticks(range(1, SEGMENT_COUNT + 1))
plt.grid(True)
plt.legend()

save_figure("experiment_20_transition_speed_comparison.png")


# ============================================================
# FIGURE 2: RECEIVER CORRELATION COMPARISON
# ============================================================

correlation_pivot = combined_receiver_df.pivot(
    index="receiver",
    columns="scenario",
    values="correlation"
)

correlation_pivot.plot(
    kind="bar",
    figsize=(11, 5)
)

plt.xlabel("Receiver")
plt.ylabel("Correlation")
plt.title("Experiment 20: Correlation Across Transition Speeds")
plt.xticks(rotation=15)
plt.grid(axis="y")
plt.legend(title="Scenario")

save_figure("experiment_20_correlation_comparison.png")


# ============================================================
# FIGURE 3: RECEIVER RMSE COMPARISON
# ============================================================

rmse_pivot = combined_receiver_df.pivot(
    index="receiver",
    columns="scenario",
    values="rmse"
)

rmse_pivot.plot(
    kind="bar",
    figsize=(11, 5)
)

plt.xlabel("Receiver")
plt.ylabel("RMSE")
plt.title("Experiment 20: RMSE Across Transition Speeds")
plt.xticks(rotation=15)
plt.grid(axis="y")
plt.legend(title="Scenario")

save_figure("experiment_20_rmse_comparison.png")


# ============================================================
# FIGURE 4: SEGMENT SELECTION ACCURACY
# ============================================================

accuracy_df = (
    combined_segment_df
    .groupby("scenario")["selection_match"]
    .mean() * 100
)

plt.figure(figsize=(8, 5))

plt.bar(
    accuracy_df.index,
    accuracy_df.values
)

plt.xlabel("Transition Speed")
plt.ylabel("Selection Accuracy (%)")
plt.title("Experiment 20: Cutoff Selection Accuracy")
plt.ylim(0, 105)
plt.grid(axis="y")

save_figure("experiment_20_selection_accuracy.png")


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT 20: SNR TRANSITION-SPEED EVALUATION")
print("=" * 70)

print("\nSCENARIOS")
print("-" * 55)

for scenario_name, profile in SCENARIOS.items():

    print(
        f"{scenario_name.title():10s}: {profile.tolist()}"
    )

print("\nCOMBINED RECEIVER PERFORMANCE")
print("-" * 70)

print(
    combined_receiver_df.to_string(index=False)
)

print("\nSEGMENT SELECTION ACCURACY")
print("-" * 55)

for scenario_name in SCENARIOS:

    scenario_data = combined_segment_df[
        combined_segment_df["scenario"] == scenario_name
    ]

    matches = scenario_data["selection_match"].sum()
    accuracy = scenario_data["selection_match"].mean() * 100

    print(
        f"{scenario_name.title():10s}: "
        f"{matches}/{SEGMENT_COUNT} ({accuracy:.2f}%)"
    )

print("\nEXPERIMENT 20 COMPLETED")
print("=" * 70)

print(f"Results directory: {RESULT_DIR}")
print(f"Figures directory: {FIGURE_DIR}")
