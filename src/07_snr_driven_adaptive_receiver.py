
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

INPUT_FILE = RESULTS_DIR / "experiment_03_awgn_data.npz"
REFERENCE_FILE = RESULTS_DIR / "experiment_02_am_data.npz"

CONVENTIONAL_CUTOFF = 2000
FILTER_ORDER = 5


def estimate_snr(received_signal, fs, fc):
    """
    Estimate SNR from the received signal alone.

    Assumption: approximately white Gaussian noise.
    Noise is estimated from frequency bands outside the AM signal.
    """

    number_of_samples = len(received_signal)

    fft_values = np.fft.rfft(received_signal)
    frequencies = np.fft.rfftfreq(number_of_samples, d=1 / fs)

    power = np.abs(fft_values) ** 2 / number_of_samples**2

    if number_of_samples % 2 == 0:
        power[1:-1] *= 2
    else:
        power[1:] *= 2

    signal_mask = (
        (frequencies >= fc - 2000)
        & (frequencies <= fc + 2000)
    )

    noise_mask = (
        ((frequencies >= 40000) & (frequencies <= 45000))
        | ((frequencies >= 55000) & (frequencies <= 60000))
    )

    estimated_noise_per_bin = np.mean(power[noise_mask])

    total_inband_power = np.sum(power[signal_mask])

    signal_bin_count = np.count_nonzero(signal_mask)
    estimated_noise_inband = estimated_noise_per_bin * signal_bin_count

    total_noise_bins = np.count_nonzero(
        (frequencies > 0) & (frequencies < fs / 2)
    )

    estimated_noise_power = (
        estimated_noise_per_bin * total_noise_bins
    )

    estimated_signal_power = max(
        total_inband_power - estimated_noise_inband,
        np.finfo(float).tiny,
    )

    estimated_noise_power = max(
        estimated_noise_power,
        np.finfo(float).tiny,
    )

    estimated_snr_db = 10 * np.log10(
        estimated_signal_power / estimated_noise_power
    )

    return estimated_snr_db


def select_cutoff(snr_db):
    """
    Select the adaptive filter cutoff using estimated SNR.
    """

    if snr_db < 5:
        return 1600
    elif snr_db < 15:
        return 1800
    else:
        return 2000


def recover_message(received_signal, fs, cutoff_hz):
    """
    AM envelope detection and low-pass filtering.
    """

    analytic_signal = hilbert(received_signal)
    envelope = np.abs(analytic_signal)

    envelope = envelope - np.mean(envelope)

    sos = butter(
        FILTER_ORDER,
        cutoff_hz,
        btype="lowpass",
        fs=fs,
        output="sos",
    )

    recovered = sosfiltfilt(sos, envelope)

    peak = np.max(np.abs(recovered))

    if peak > 0:
        recovered = recovered / peak

    return recovered


def calculate_metrics(reference, recovered):
    correlation = np.corrcoef(reference, recovered)[0, 1]
    rmse = np.sqrt(np.mean((reference - recovered) ** 2))

    return correlation, rmse


def main():

    print("\nEXPERIMENT 07: SNR-DRIVEN ADAPTIVE RECEIVER")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT_FILE}")

    if not REFERENCE_FILE.exists():
        raise FileNotFoundError(f"Missing reference file: {REFERENCE_FILE}")

    channel_data = np.load(INPUT_FILE)
    reference_data = np.load(REFERENCE_FILE)

    fs = int(channel_data["sample_rate"])
    fc = float(channel_data["carrier_frequency"])

    reference = reference_data["message"]

    snr_values = channel_data["snr_values"]

    received_signals = {
        20: channel_data["received_20db"],
        10: channel_data["received_10db"],
        0: channel_data["received_0db"],
    }

    results = []

    recovered_signals = {}

    for target_snr in snr_values:

        target_snr = int(target_snr)
        received = received_signals[target_snr]

        print(f"\nTarget SNR: {target_snr} dB")

        # Step 1: Estimate SNR from received signal only.
        estimated_snr = estimate_snr(received, fs, fc)

        # Step 2: Select cutoff using estimated SNR.
        estimated_cutoff = select_cutoff(estimated_snr)

        # Step 3: Conventional receiver.
        conventional = recover_message(
            received,
            fs,
            CONVENTIONAL_CUTOFF,
        )

        # Step 4: Oracle-assisted receiver.
        # Uses the known simulation SNR only as a benchmark.
        oracle_cutoff = select_cutoff(target_snr)

        oracle = recover_message(
            received,
            fs,
            oracle_cutoff,
        )

        # Step 5: Practical adaptive receiver.
        # Its cutoff is selected using estimated SNR, not target SNR.
        adaptive = recover_message(
            received,
            fs,
            estimated_cutoff,
        )

        conventional_corr, conventional_rmse = calculate_metrics(
            reference, conventional
        )

        oracle_corr, oracle_rmse = calculate_metrics(
            reference, oracle
        )

        adaptive_corr, adaptive_rmse = calculate_metrics(
            reference, adaptive
        )

        recovered_signals[target_snr] = {
            "conventional": conventional,
            "oracle": oracle,
            "adaptive": adaptive,
        }

        results.append({
            "target_snr_db": target_snr,
            "estimated_snr_db": estimated_snr,
            "estimated_cutoff_hz": estimated_cutoff,
            "oracle_cutoff_hz": oracle_cutoff,
            "conventional_correlation": conventional_corr,
            "oracle_correlation": oracle_corr,
            "adaptive_correlation": adaptive_corr,
            "conventional_rmse": conventional_rmse,
            "oracle_rmse": oracle_rmse,
            "adaptive_rmse": adaptive_rmse,
        })

        print(f"Estimated SNR:       {estimated_snr:.4f} dB")
        print(f"Estimated cutoff:    {estimated_cutoff} Hz")
        print(f"Oracle cutoff:       {oracle_cutoff} Hz")

        print(f"Conventional corr:   {conventional_corr:.6f}")
        print(f"Oracle corr:         {oracle_corr:.6f}")
        print(f"Adaptive corr:       {adaptive_corr:.6f}")

        print(f"Conventional RMSE:   {conventional_rmse:.6f}")
        print(f"Oracle RMSE:         {oracle_rmse:.6f}")
        print(f"Adaptive RMSE:       {adaptive_rmse:.6f}")

    # Save numerical results.
    import csv

    csv_file = RESULTS_DIR / "experiment_07_metrics.csv"

    fieldnames = list(results[0].keys())

    with open(csv_file, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Save recovered signals.
    np.savez(
        RESULTS_DIR / "experiment_07_adaptive_data.npz",
        reference=reference,
        conventional_20db=recovered_signals[20]["conventional"],
        conventional_10db=recovered_signals[10]["conventional"],
        conventional_0db=recovered_signals[0]["conventional"],
        oracle_20db=recovered_signals[20]["oracle"],
        oracle_10db=recovered_signals[10]["oracle"],
        oracle_0db=recovered_signals[0]["oracle"],
        adaptive_20db=recovered_signals[20]["adaptive"],
        adaptive_10db=recovered_signals[10]["adaptive"],
        adaptive_0db=recovered_signals[0]["adaptive"],
    )

    # Plot 1: Estimated SNR versus target SNR.
    target_values = [row["target_snr_db"] for row in results]
    estimated_values = [row["estimated_snr_db"] for row in results]

    plt.figure(figsize=(9, 5))
    plt.plot(target_values, target_values, "k--", label="Ideal estimation")
    plt.plot(
        target_values,
        estimated_values,
        "o-",
        label="Estimated SNR",
    )
    plt.xlabel("Target SNR (dB)")
    plt.ylabel("Estimated SNR (dB)")
    plt.title("Experiment 07: SNR Estimation")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "experiment_07_snr_estimation.png",
        dpi=300,
    )
    plt.close()

    # Plot 2: Receiver correlation comparison.
    labels = ["20 dB", "10 dB", "0 dB"]

    conventional_corr = [
        row["conventional_correlation"] for row in results
    ]
    oracle_corr = [
        row["oracle_correlation"] for row in results
    ]
    adaptive_corr = [
        row["adaptive_correlation"] for row in results
    ]

    x = np.arange(len(labels))
    width = 0.25

    plt.figure(figsize=(10, 5))
    plt.bar(x - width, conventional_corr, width, label="Conventional")
    plt.bar(x, oracle_corr, width, label="Oracle-assisted")
    plt.bar(x + width, adaptive_corr, width, label="Estimated-SNR adaptive")

    plt.xticks(x, labels)
    plt.xlabel("Channel SNR")
    plt.ylabel("Correlation")
    plt.title("Experiment 07: Receiver Correlation Comparison")
    plt.ylim(0, 1.05)
    plt.grid(axis="y")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "experiment_07_correlation_comparison.png",
        dpi=300,
    )
    plt.close()

    # Plot 3: Receiver RMSE comparison.
    conventional_rmse = [
        row["conventional_rmse"] for row in results
    ]
    oracle_rmse = [
        row["oracle_rmse"] for row in results
    ]
    adaptive_rmse = [
        row["adaptive_rmse"] for row in results
    ]

    plt.figure(figsize=(10, 5))
    plt.plot(labels, conventional_rmse, "o-", label="Conventional")
    plt.plot(labels, oracle_rmse, "s-", label="Oracle-assisted")
    plt.plot(labels, adaptive_rmse, "^-", label="Estimated-SNR adaptive")

    plt.xlabel("Channel SNR")
    plt.ylabel("RMSE")
    plt.title("Experiment 07: Receiver RMSE Comparison")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "experiment_07_rmse_comparison.png",
        dpi=300,
    )
    plt.close()

    print("\n" + "=" * 65)
    print("EXPERIMENT 07 COMPLETED")
    print("=" * 65)

    print(f"Metrics CSV: {csv_file}")
    print("Saved: results/experiment_07_adaptive_data.npz")
    print("Saved: figures/experiment_07_snr_estimation.png")
    print("Saved: figures/experiment_07_correlation_comparison.png")
    print("Saved: figures/experiment_07_rmse_comparison.png")


if __name__ == "__main__":
    main()
