
import os
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly


# ============================================================
# EXPERIMENT 16: INTERMEDIATE SNR VALIDATION
# ============================================================

INPUT_FILE = "data/audio/input_voice.wav"

SAMPLE_RATE = 16000
UPSAMPLE_FACTOR = 25
CHANNEL_RATE = SAMPLE_RATE * UPSAMPLE_FACTOR

CARRIER_FREQUENCY = 50000
MODULATION_INDEX = 0.7

TARGET_SNR_VALUES = [2, 7, 8, 12, 15]

FIXED_CUTOFF = 3500
LOW_SNR_CUTOFF = 1500
HIGH_SNR_CUTOFF = 4000

SNR_THRESHOLD_DB = 7.5
FILTER_ORDER = 6

SIGNAL_BANDWIDTH = 8000

NOISE_BAND_1 = (30000, 40000)
NOISE_BAND_2 = (60000, 70000)

RESULT_DIR = "results/experiment_16"
FIGURE_DIR = "figures"

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)


# ============================================================
# 1. LOAD AND PREPARE AUDIO
# ============================================================

print("\nEXPERIMENT 16: INTERMEDIATE SNR VALIDATION")
print("=" * 70)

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

message = resample_poly(audio, UPSAMPLE_FACTOR, 1)

number_of_samples = len(message)
time = np.arange(number_of_samples) / CHANNEL_RATE

carrier = np.cos(
    2 * np.pi * CARRIER_FREQUENCY * time
)

modulated_signal = (
    1 + MODULATION_INDEX * message
) * carrier

print(f"Audio sample rate  : {SAMPLE_RATE} Hz")
print(f"Channel sample rate: {CHANNEL_RATE} Hz")
print(f"Audio duration     : {len(audio) / SAMPLE_RATE:.2f} seconds")
print(f"Carrier frequency  : {CARRIER_FREQUENCY} Hz")
print(f"Modulation index   : {MODULATION_INDEX}")
print(f"Test SNR values    : {TARGET_SNR_VALUES}")


# ============================================================
# 2. ADD AWGN NOISE
# ============================================================

def add_awgn(signal, target_snr_db, seed):

    rng = np.random.default_rng(seed)

    signal_power = np.mean(signal ** 2)

    if signal_power == 0:
        raise ValueError("Cannot add noise to a zero-power signal.")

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
        np.mean(signal ** 2) /
        np.mean(actual_noise ** 2)
    )

    return received, actual_snr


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

    estimated_snr_db = 10 * np.log10(
        estimated_signal_power / estimated_noise_power
    )

    return estimated_snr_db


# ============================================================
# 4. CUTOFF SELECTION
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
# 5. AM DEMODULATION AND AUDIO RECOVERY
# ============================================================

def recover_audio(received_signal, cutoff_frequency):

    envelope = np.abs(
        hilbert(received_signal)
    )

    recovered = (
        envelope - np.mean(envelope)
    ) / MODULATION_INDEX

    sos = butter(
        FILTER_ORDER,
        cutoff_frequency,
        btype="lowpass",
        fs=CHANNEL_RATE,
        output="sos"
    )

    filtered = sosfiltfilt(
        sos,
        recovered
    )

    output = filtered[::UPSAMPLE_FACTOR]

    output = output[:len(original_audio)]

    if len(output) != len(original_audio):
        raise ValueError("Recovered audio length mismatch.")

    output = output - np.mean(output)

    output_peak = np.max(np.abs(output))

    if output_peak > 0:
        output = output / output_peak

    return output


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
# 7. RUN RECEIVER COMPARISON
# ============================================================

all_metrics = []
saved_audio = {}

print("\nRECEIVER COMPARISON")
print("-" * 70)

for snr_index, target_snr in enumerate(TARGET_SNR_VALUES):

    print(f"\nTarget SNR: {target_snr} dB")

    received_signal, actual_snr = add_awgn(
        modulated_signal,
        target_snr,
        seed=1600 + snr_index
    )

    estimated_snr = estimate_snr(
        received_signal,
        CHANNEL_RATE,
        CARRIER_FREQUENCY
    )

    fixed_cutoff = FIXED_CUTOFF

    adaptive_cutoff = select_adaptive_cutoff(
        estimated_snr
    )

    oracle_cutoff = select_oracle_cutoff(
        actual_snr
    )

    selection_match = (
        adaptive_cutoff == oracle_cutoff
    )

    receiver_configurations = {
        "fixed": fixed_cutoff,
        "adaptive": adaptive_cutoff,
        "oracle": oracle_cutoff
    }

    print(f"Actual SNR       : {actual_snr:.4f} dB")
    print(f"Estimated SNR    : {estimated_snr:.4f} dB")
    print(f"Fixed cutoff     : {fixed_cutoff} Hz")
    print(f"Adaptive cutoff  : {adaptive_cutoff} Hz")
    print(f"Oracle cutoff    : {oracle_cutoff} Hz")
    print(f"Selection matches: {selection_match}")

    for receiver_name, cutoff in receiver_configurations.items():

        recovered = recover_audio(
            received_signal,
            cutoff
        )

        correlation, rmse = calculate_metrics(
            original_audio,
            recovered
        )

        all_metrics.append({
            "target_snr_db": target_snr,
            "actual_snr_db": actual_snr,
            "estimated_snr_db": estimated_snr,
            "receiver": receiver_name,
            "cutoff_hz": cutoff,
            "correlation": correlation,
            "rmse": rmse,
            "selection_match": selection_match
        })

        saved_audio[(target_snr, receiver_name)] = recovered

        output_filename = (
            f"{receiver_name}_{target_snr}dB.wav"
        )

        sf.write(
            os.path.join(RESULT_DIR, output_filename),
            recovered,
            SAMPLE_RATE
        )

        print(
            f"{receiver_name:8s} | "
            f"Correlation: {correlation:.4f} | "
            f"RMSE: {rmse:.4f}"
        )


# ============================================================
# 8. SAVE METRICS CSV
# ============================================================

metrics_df = pd.DataFrame(all_metrics)

csv_path = os.path.join(
    RESULT_DIR,
    "experiment_16_metrics.csv"
)

metrics_df.to_csv(
    csv_path,
    index=False
)

print("\nMetrics saved:", csv_path)


# ============================================================
# 9. CORRELATION COMPARISON
# ============================================================

plt.figure(figsize=(10, 6))

for receiver_name in ["fixed", "adaptive", "oracle"]:

    subset = metrics_df[
        metrics_df["receiver"] == receiver_name
    ]

    plt.plot(
        subset["target_snr_db"],
        subset["correlation"],
        marker="o",
        label=receiver_name.capitalize()
    )

plt.title("Experiment 16: Receiver Correlation Comparison")
plt.xlabel("Target SNR (dB)")
plt.ylabel("Correlation")
plt.xticks(TARGET_SNR_VALUES)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "experiment_16_correlation.png"),
    dpi=300
)

plt.close()


# ============================================================
# 10. RMSE COMPARISON
# ============================================================

plt.figure(figsize=(10, 6))

for receiver_name in ["fixed", "adaptive", "oracle"]:

    subset = metrics_df[
        metrics_df["receiver"] == receiver_name
    ]

    plt.plot(
        subset["target_snr_db"],
        subset["rmse"],
        marker="o",
        label=receiver_name.capitalize()
    )

plt.title("Experiment 16: Receiver RMSE Comparison")
plt.xlabel("Target SNR (dB)")
plt.ylabel("RMSE")
plt.xticks(TARGET_SNR_VALUES)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "experiment_16_rmse.png"),
    dpi=300
)

plt.close()


# ============================================================
# 11. ACTUAL VS ESTIMATED SNR
# ============================================================

snr_summary = (
    metrics_df[metrics_df["receiver"] == "adaptive"]
    .sort_values("target_snr_db")
)

plt.figure(figsize=(10, 6))

plt.plot(
    snr_summary["target_snr_db"],
    snr_summary["estimated_snr_db"],
    marker="o",
    label="Estimated SNR"
)

plt.plot(
    snr_summary["target_snr_db"],
    snr_summary["actual_snr_db"],
    marker="s",
    linestyle="--",
    label="Actual SNR"
)

plt.axhline(
    SNR_THRESHOLD_DB,
    linestyle=":",
    label=f"Selection threshold ({SNR_THRESHOLD_DB} dB)"
)

plt.title("Experiment 16: Actual vs Estimated SNR")
plt.xlabel("Target SNR (dB)")
plt.ylabel("SNR (dB)")
plt.xticks(TARGET_SNR_VALUES)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "experiment_16_snr_estimation.png"),
    dpi=300
)

plt.close()


# ============================================================
# 12. CUTOFF SELECTION COMPARISON
# ============================================================

plt.figure(figsize=(10, 6))

plt.step(
    snr_summary["target_snr_db"],
    snr_summary["estimated_snr_db"].apply(
        select_adaptive_cutoff
    ),
    where="mid",
    marker="o",
    label="Adaptive cutoff"
)

plt.step(
    snr_summary["target_snr_db"],
    snr_summary["actual_snr_db"].apply(
        select_oracle_cutoff
    ),
    where="mid",
    marker="s",
    linestyle="--",
    label="Oracle cutoff"
)

plt.title("Experiment 16: Adaptive vs Oracle Cutoff Selection")
plt.xlabel("Target SNR (dB)")
plt.ylabel("Selected Cutoff (Hz)")
plt.xticks(TARGET_SNR_VALUES)
plt.yticks([LOW_SNR_CUTOFF, HIGH_SNR_CUTOFF])
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "experiment_16_cutoff_selection.png"),
    dpi=300
)

plt.close()


# ============================================================
# 13. AUDIO COMPARISON AT 8 dB
# ============================================================

comparison_snr = 8

time_audio = (
    np.arange(len(original_audio)) / SAMPLE_RATE
)

fig, axes = plt.subplots(
    4,
    1,
    figsize=(12, 12)
)

axes[0].plot(
    time_audio,
    original_audio,
    label="Original"
)

axes[0].set_title("Original Audio")
axes[0].grid(True)
axes[0].legend()

for ax, receiver_name in zip(
    axes[1:],
    ["fixed", "adaptive", "oracle"]
):

    recovered = saved_audio[
        (comparison_snr, receiver_name)
    ]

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

    ax.set_title(
        f"{receiver_name.capitalize()} Receiver at {comparison_snr} dB"
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(True)
    ax.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_DIR, "experiment_16_audio_comparison.png"),
    dpi=300
)

plt.close()


# ============================================================
# 14. FINAL RESULTS SUMMARY
# ============================================================

print("\nFINAL RECEIVER COMPARISON")
print("-" * 70)

for snr in TARGET_SNR_VALUES:

    subset = metrics_df[
        metrics_df["target_snr_db"] == snr
    ]

    print(f"\nTarget SNR: {snr} dB")

    for receiver_name in ["fixed", "adaptive", "oracle"]:

        row = subset[
            subset["receiver"] == receiver_name
        ].iloc[0]

        print(
            f"{receiver_name.capitalize():8s} | "
            f"Cutoff: {int(row['cutoff_hz'])} Hz | "
            f"Correlation: {row['correlation']:.4f} | "
            f"RMSE: {row['rmse']:.4f}"
        )


# ============================================================
# 15. ADAPTIVE SELECTION ACCURACY
# ============================================================

adaptive_rows = metrics_df[
    metrics_df["receiver"] == "adaptive"
]

matching_count = int(
    adaptive_rows["selection_match"].sum()
)

total_count = len(adaptive_rows)

print("\nADAPTIVE CUTOFF SELECTION ACCURACY")
print("-" * 70)
print(f"Matching selections: {matching_count}/{total_count}")
print(
    f"Selection accuracy : "
    f"{100 * matching_count / total_count:.2f}%"
)


# ============================================================
# 16. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT 16 COMPLETED")
print("=" * 70)

print("Generated files:")
print("- results/experiment_16/experiment_16_metrics.csv")
print("- results/experiment_16/*.wav")
print("- figures/experiment_16_correlation.png")
print("- figures/experiment_16_rmse.png")
print("- figures/experiment_16_snr_estimation.png")
print("- figures/experiment_16_cutoff_selection.png")
print("- figures/experiment_16_audio_comparison.png")
