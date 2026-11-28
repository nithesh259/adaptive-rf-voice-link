# Adaptive RF Voice Link

A simulation-based ECE research project exploring amplitude-modulated (AM) voice communication over noisy channels and the performance of adaptive receiver techniques under different channel conditions.

## 1. Project Overview

This project investigates how noise and changing channel conditions affect the recovery of voice signals in an AM communication system.

It develops a simulated voice communication chain consisting of:

1. Audio signal generation and input.
2. Amplitude modulation.
3. Noisy channel simulation.
4. AM demodulation.
5. SNR estimation.
6. Adaptive receiver filtering.
7. Performance evaluation under static and time-varying channel conditions.

The project compares conventional, global-adaptive, segment-adaptive, and oracle-assisted receiver approaches.

**Project status:** Simulation and algorithm evaluation. Physical RF hardware implementation is outside the current scope.

## 2. Objectives

- Understand the fundamentals of amplitude modulation and demodulation.
- Study the effects of additive noise and other channel disturbances.
- Evaluate voice recovery at different signal-to-noise ratios (SNRs).
- Investigate SNR estimation techniques.
- Develop an SNR-driven adaptive receiver.
- Compare fixed-filter and adaptive-filter receiver performance.
- Evaluate receiver behaviour under gradually changing, abrupt, and random channel conditions.
- Study the effect of segment length on adaptive processing.

## 3. System Architecture

```text
       Input Audio
            |
            v
     Audio Processing
            |
            v
    Amplitude Modulation
            |
            v
       Noisy Channel
            |
            v
      Received Signal
            |
            v
       SNR Estimation
            |
            v
     Adaptive Filter
            |
            v
      AM Demodulation
            |
            v
      Recovered Audio
            |
            v
    Performance Analysis
```

The experiments also compare fixed-filter and reference-assisted receiver configurations.

## 4. Experiment Overview

### Phase 1 — Communication Fundamentals

| Experiment | Description |
|---|---|
| 01 | Synthetic audio signal generation and frequency analysis |
| 02 | Amplitude modulation |
| 03 | AWGN channel simulation |
| 04 | AM receiver and demodulation |
| 05 | Adaptive receiver evaluation |
| 06 | Independent SNR estimation |
| 07 | SNR-driven adaptive receiver |
| 08 | Extended SNR evaluation |

### Phase 2 — Real Audio and Receiver Evaluation

| Experiment | Description |
|---|---|
| 09 | Real audio input and AM voice processing |
| 10 | Real audio SNR comparison |
| 11 | Real-audio adaptive receiver |
| 12 | Channel noise model comparison |
| 13 | AM modulation index comparison |
| 14 | Receiver filter cutoff frequency comparison |
| 15 | Adaptive filter cutoff selection based on SNR |
| 16 | Intermediate SNR validation |

### Phase 3 — Time-Varying Channel Evaluation

| Experiment | Description |
|---|---|
| 17 | Time-varying SNR validation |
| 18 | Gradual SNR variation |
| 19 | Abrupt SNR variation |
| 20 | SNR transition-speed evaluation |
| 21 | Segment-length sensitivity evaluation |
| 22 | Random SNR variation evaluation |

The file `18_gradual_snr_variation_backup.py` is a backup script, not an additional experiment.

## 5. Adaptive Receiver Concept

The adaptive receiver selects a low-pass filter cutoff according to the estimated channel SNR.

The later experiments use these configurations:

| Condition | Filter cutoff |
|---|---:|
| Lower SNR | 1500 Hz |
| Higher SNR | 4000 Hz |

The configured decision threshold in these experiments is 7.5 dB.

Receiver comparisons include:

- **Fixed receiver:** Uses a fixed filter cutoff.
- **Global adaptive receiver:** Selects a filter using an overall channel SNR estimate.
- **Segment adaptive receiver:** Estimates channel conditions and selects filtering on a segment-by-segment basis.
- **Segment oracle receiver:** Uses reference channel information as an ideal comparison baseline.

The oracle-assisted receiver is a benchmark and should not be interpreted as a practical receiver that has access to unknown channel conditions.

## 6. Performance Evaluation

The project uses quantitative metrics to compare recovered audio.

- **SNR:** Measures the signal power relative to noise power.
- **Correlation:** Measures similarity between the reference and recovered audio.
- **RMSE:** Measures the root mean square difference between reference and recovered signals.
- **Cutoff selection accuracy:** Compares adaptive filter selections against the oracle reference in applicable experiments.

Results are stored in CSV files, while audio outputs are saved as WAV files and plots are saved as PNG images.

## 7. Project Structure

```text
adaptive-rf-voice-link/
|
|-- data/
|   |-- audio/
|       |-- input_voice.wav
|
|-- src/
|   |-- 01_signal_analysis.py
|   |-- 02_am_modulation.py
|   |-- 03_awgn_channel.py
|   |-- 04_am_receiver.py
|   |-- 05_adaptive_receiver.py
|   |-- 06_snr_estimation.py
|   |-- 07_snr_driven_adaptive_receiver.py
|   |-- 08_extended_snr_evaluation.py
|   |-- 09_real_audio_input.py
|   |-- 10_audio_snr_comparison.py
|   |-- 11_real_audio_adaptive_receiver.py
|   |-- 12_channel_noise_comparison.py
|   |-- 13_modulation_index_comparison.py
|   |-- 14_receiver_filter_comparison.py
|   |-- 15_adaptive_filter_selection.py
|   |-- 16_intermediate_snr_validation.py
|   |-- 17_time_varying_snr.py
|   |-- 18_gradual_snr_variation.py
|   |-- 19_abrupt_snr_variation.py
|   |-- 20_snr_transition_speed.py
|   |-- 21_segment_length_sensitivity.py
|   |-- 22_random_snr_variation.py
|
|-- results/
|   |-- audio/
|   |-- experiment_10/
|   |-- experiment_11/
|   |-- ...
|   |-- experiment_22/
|
|-- figures/
|
|-- README.md
|-- .gitignore
```

Experiments 01–09 also store some output files directly inside `results/`.

## 8. Technologies Used

- Python
- NumPy
- SciPy
- Matplotlib
- Pandas
- SoundFile
- WAV audio processing
- Digital signal processing

## 9. Installation

Install Python and open a terminal in the project directory.

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
python -m pip install numpy scipy matplotlib pandas soundfile
```

## 10. Running the Experiments

Run the scripts from the project root directory in numerical order because later experiments depend on outputs generated by earlier experiments.

Example:

```powershell
python src/01_signal_analysis.py
python src/02_am_modulation.py
python src/03_awgn_channel.py
python src/04_am_receiver.py
```

Continue with the remaining scripts through Experiment 22.

For the real-audio experiments, ensure that the input file exists at:

```text
data/audio/input_voice.wav
```

## 11. Results

The project generates:

- Recovered voice recordings.
- SNR estimation results.
- Receiver comparison metrics.
- Segment-level channel measurements.
- Filter cutoff selection results.
- Correlation and RMSE comparisons.
- SNR profile visualizations.

The generated outputs are organized in the `results/` and `figures/` directories.

## 12. Limitations

- The current implementation is simulation-based.
- It does not demonstrate transmission through physical RF hardware.
- Channel conditions are generated computationally.
- Results from simulated channels do not establish real-world RF performance.
- Oracle-assisted processing uses reference information unavailable to a practical receiver.
- SNR estimation assumptions and methods differ between experiments and must be considered when interpreting results.
- Real-time processing delay and hardware performance have not yet been established.

## 13. Future Scope

- Implement the communication chain using SDR hardware.
- Evaluate performance over a physical RF channel.
- Investigate practical receiver-side SNR estimation.
- Study real-time adaptive filter switching.
- Evaluate processing delay and computational complexity.
- Investigate more advanced channel estimation and noise reduction techniques.

## 14. Conclusion

This project develops and evaluates a simulation-based adaptive AM voice communication system.

Across 22 experiments, it investigates modulation, channel noise, demodulation, SNR estimation, adaptive filtering, and changing channel conditions.

The work provides a foundation for further investigation of adaptive voice communication systems and future implementation using physical RF or software-defined radio hardware.
