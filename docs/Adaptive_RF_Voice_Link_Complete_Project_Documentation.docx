# ADAPTIVE RF VOICE LINK
## Complete Project Progress and Work Documentation

**Project Domain:** Electronics and Communication Engineering  
**Project Title:** Adaptive RF Voice Link  
**GitHub Repository:** `nithesh259/adaptive-rf-voice-link`  
**Implementation:** Python-based communication system simulation

---

# 1. Project Overview

The Adaptive RF Voice Link project investigates an Amplitude Modulation (AM) voice communication system and the use of adaptive receiver filtering under different simulated channel noise conditions.

The primary objective is to study how changing channel noise affects voice signal recovery and whether adaptive filtering can improve the quality of the received voice compared with conventional fixed filtering.

The project was developed progressively, beginning with basic signal analysis and AM modulation, followed by channel noise simulation, receiver development, SNR estimation, adaptive filtering, real audio processing and time-varying channel experiments.

The project currently consists of 22 completed simulation experiments.

**Important:** The current implementation is software-based. Physical RF transmitter and receiver hardware, antennas and over-the-air communication have not yet been implemented.

# 2. Project Objectives

1. Understand and implement basic AM communication.
2. Generate and analyze message and carrier signals.
3. Simulate noisy communication channels using AWGN.
4. Develop an AM receiver for signal recovery.
5. Investigate SNR estimation.
6. Implement SNR-driven adaptive receiver filtering.
7. Process recorded voice audio through the simulated communication chain.
8. Compare fixed and adaptive receiver configurations.
9. Investigate receiver performance under changing SNR conditions.
10. Evaluate the system using correlation, RMSE and filter-selection agreement.

# 3. Development Environment and Technologies

| Component | Technology |
|---|---|
| Programming language | Python |
| Numerical processing | NumPy |
| Signal processing | SciPy |
| Data analysis | Pandas |
| Visualization | Matplotlib |
| Audio processing | SoundFile |
| Version control | Git |
| Repository hosting | GitHub |
| Development environment | Windows 11, PowerShell |
| Python environment | Virtual environment (`.venv`) |

# 4. System Architecture

The simulated communication system follows this sequence:

1. Voice input or message signal generation.
2. Message signal analysis.
3. AM modulation.
4. Noisy channel simulation.
5. AM demodulation.
6. Low-pass filtering.
7. SNR estimation.
8. Adaptive filter selection.
9. Voice signal recovery.
10. Receiver performance evaluation.

## Main system blocks

**Transmitter:** Generates an AM signal by combining the message signal with a carrier.

**Communication channel:** Introduces simulated noise, including AWGN and changing SNR conditions.

**Receiver:** Demodulates the received AM signal and applies low-pass filtering.

**Adaptive receiver:** Selects filtering configurations according to estimated channel conditions.

**Performance evaluation:** Compares recovered signals using correlation, RMSE and SNR-related measurements.

# 5. Main Simulation Parameters

The documented real-audio experiments used the following settings:

| Parameter | Value |
|---|---:|
| Audio sampling frequency | 16,000 Hz |
| Upsampling factor | 25 |
| Channel sampling frequency | 400,000 Hz |
| Carrier frequency | 50,000 Hz |
| Default modulation index | 0.7 |
| Fixed filter cutoff | 3,500 Hz |
| Low adaptive cutoff | 1,500 Hz |
| High adaptive cutoff | 4,000 Hz |
| SNR selection threshold | 7.5 dB |
| Butterworth filter order | 6 |
| Crossfade duration in transition experiments | 10 ms |

# 6. Complete Experiment Record

## Stage 1: Basic Signal and AM Communication

### Experiment 01 – Signal Analysis
**File:** `01_signal_analysis.py`

- Generated message signals.
- Analyzed signals in the time domain.
- Performed frequency-domain analysis using FFT.
- Examined signal components and frequency characteristics.
- Generated signal analysis plots.

### Experiment 02 – AM Modulation
**File:** `02_am_modulation.py`

- Implemented Amplitude Modulation.
- Combined the message signal with a carrier.
- Investigated modulation index and carrier frequency.
- Analyzed the modulated signal.

### Experiment 03 – AWGN Channel
**File:** `03_awgn_channel.py`

- Implemented Additive White Gaussian Noise simulation.
- Introduced noise into the communication channel.
- Investigated the effect of noise on the AM signal.

### Experiment 04 – AM Receiver
**File:** `04_am_receiver.py`

- Developed AM demodulation.
- Implemented envelope-based signal recovery using Hilbert processing.
- Applied receiver filtering.
- Introduced correlation-based comparison.

### Experiment 05 – Adaptive Receiver
**File:** `05_adaptive_receiver.py`

- Developed configurable receiver filtering.
- Implemented message recovery functions.
- Introduced receiver performance metrics.

## Stage 2: SNR Estimation and Adaptive Filtering

### Experiment 06 – SNR Estimation
**File:** `06_snr_estimation.py`

- Developed an SNR estimation method.
- Compared estimated and actual simulated SNR.
- Investigated channel quality measurement.

### Experiment 07 – SNR-Driven Adaptive Receiver
**File:** `07_snr_driven_adaptive_receiver.py`

- Connected SNR estimation with filter selection.
- Implemented adaptive cutoff selection.
- Evaluated recovered signal quality.

### Experiment 08 – Extended SNR Evaluation
**File:** `08_extended_snr_evaluation.py`

- Extended testing across different SNR conditions.
- Evaluated receiver performance.
- Compared estimated and actual SNR.

One corrected low-SNR result recorded:
- Actual SNR: approximately -10.0048 dB.
- Estimated SNR: approximately -10.0387 dB.
- Adaptive correlation: approximately 0.4334.
- Adaptive RMSE: approximately 0.4567.

### Experiment 09 – Real Audio Input
**File:** `09_real_audio_input.py`

- Introduced recorded voice audio.
- Loaded and processed WAV audio.
- Prepared the communication simulation for real voice input.

## Stage 3: Real Audio and Receiver Performance

### Experiment 10 – Audio SNR Comparison
**File:** `10_audio_snr_comparison.py`

- Evaluated voice audio under different noise conditions.
- Compared received and recovered audio.
- Investigated the effect of SNR on recovery.

### Experiment 11 – Real Audio Adaptive Receiver
**File:** `11_real_audio_adaptive_receiver.py`

- Applied adaptive receiver filtering to recorded voice.
- Compared receiver behaviour under different SNR conditions.
- Evaluated recovered audio.

Recorded estimated SNR values included approximately 0.349 dB, 6.526 dB and 16.948 dB.

### Experiment 12 – Channel Noise Comparison
**File:** `12_channel_noise_comparison.py`

- Compared different channel noise conditions.
- Developed noise-generation functions.
- Evaluated recovered audio quality.

### Experiment 13 – Modulation Index Comparison
**File:** `13_modulation_index_comparison.py`

- Compared modulation indices of 0.3, 0.5, 0.7 and 0.9.
- Investigated their effect on AM communication and receiver performance.

### Experiment 14 – Receiver Filter Comparison
**File:** `14_receiver_filter_comparison.py`

- Compared receiver filter cutoff frequencies.
- Evaluated filtering effects on recovered audio.

### Experiment 15 – Adaptive Filter Selection
**File:** `15_adaptive_filter_selection.py`

- Implemented SNR-based adaptive cutoff selection.
- Compared adaptive and oracle/reference filter decisions.
- Evaluated receiver performance.

### Experiment 16 – Intermediate SNR Validation
**File:** `16_intermediate_snr_validation.py`

- Tested intermediate SNR values.
- Validated adaptive filter selection.
- Recorded matching selections for the tested values of 2, 7, 8, 12 and 15 dB.

## Stage 4: Time-Varying and Random Channel Conditions

### Experiment 17 – Time-Varying SNR
**File:** `17_time_varying_snr.py`

- Introduced changing SNR across signal segments.
- Compared fixed, global-adaptive, segment-adaptive and oracle receivers.
- Evaluated segment-wise recovery.

### Experiment 18 – Gradual SNR Variation
**File:** `18_gradual_snr_variation.py`

- Simulated gradually changing channel conditions.
- Evaluated adaptive filtering across signal segments.

Recorded SNR profile:

`[20, 18, 16, 14, 12, 10, 8, 6, 4, 6, 8, 10]`

Recorded receiver results:

| Receiver | Correlation | RMSE |
|---|---:|---:|
| Fixed | 0.8683 | 0.0874 |
| Global-adaptive | 0.8723 | 0.0861 |
| Segment-adaptive | 0.8842 | 0.0846 |

### Experiment 19 – Abrupt SNR Variation
**File:** `19_abrupt_snr_variation.py`

- Simulated abrupt channel SNR changes.
- Investigated receiver performance during sudden transitions.

Recorded SNR profile:

`[20, 20, 20, 4, 4, 4, 20, 20, 4, 4, 20, 20]`

Recorded receiver results:

| Receiver | Correlation | RMSE |
|---|---:|---:|
| Fixed | 0.8011 | 0.1059 |
| Segment-adaptive | 0.8255 | 0.1054 |

### Experiment 20 – SNR Transition Speed
**File:** `20_snr_transition_speed.py`

- Investigated slow, medium and fast SNR transitions.
- Compared global and segment-adaptive receiver behaviour.
- Used crossfade processing in the transition experiments.

Recorded finding: segment-adaptive processing outperformed global-adaptive processing in correlation and RMSE across the three documented scenarios.

### Experiment 21 – Segment Length Sensitivity
**File:** `21_segment_length_sensitivity.py`

- Investigated the effect of segment length on adaptive filtering.
- Compared configurations with 3, 6, 12 and 24 segments.
- Evaluated recovered signal quality.

### Experiment 22 – Random SNR Variation
**File:** `22_random_snr_variation.py`

- Generated a random SNR profile.
- Estimated SNR for individual segments.
- Selected adaptive filter cutoffs.
- Compared adaptive selections with reference selections.
- Evaluated fixed, global-adaptive, segment-adaptive and oracle receiver configurations.

Recorded random SNR profile:

`[0, 20, 20, 5, 15, 10, 20, 15, 5, 15, 0, 5]`

Final recorded results:

| Metric | Result |
|---|---:|
| Global actual SNR | 5.7868 dB |
| Global estimated SNR | 5.7868 dB |
| Segment filter-selection matches | 12/12 |

| Receiver | Correlation | RMSE |
|---|---:|---:|
| Fixed | 0.3243 | 0.3077 |
| Global-adaptive | 0.3243 | 0.3077 |
| Segment-adaptive | 0.3612 | 0.2841 |
| Segment-oracle | 0.3612 | 0.2841 |

The segment-adaptive receiver showed better correlation and lower RMSE than the fixed receiver in this recorded run.

# 7. Signal Processing Concepts Covered

The project involved the following concepts:

1. Message signal generation.
2. Sampling and sampling frequency.
3. Time-domain signal analysis.
4. Frequency-domain signal analysis.
5. Fast Fourier Transform.
6. Amplitude Modulation.
7. Carrier frequency.
8. Modulation index.
9. Additive White Gaussian Noise.
10. Signal-to-Noise Ratio.
11. AM demodulation.
12. Hilbert transform and envelope processing.
13. Butterworth low-pass filtering.
14. Filter cutoff-frequency selection.
15. SNR estimation.
16. Fixed receiver filtering.
17. Global-adaptive receiver filtering.
18. Segment-adaptive receiver filtering.
19. Oracle receiver comparison.
20. Correlation.
21. Root Mean Square Error.
22. Segment-wise signal processing.
23. Time-varying channel conditions.
24. Gradual and abrupt SNR variation.
25. Random SNR variation.
26. Segment-length sensitivity.

# 8. Performance Evaluation

The system was evaluated using the following metrics.

**Actual and estimated SNR:** Used to investigate the accuracy of channel-condition measurement.

**Correlation:** Used to measure similarity between the reference and recovered signals. Higher values generally indicate greater similarity.

**Root Mean Square Error:** Used to quantify the difference between the reference and recovered signals. Lower values generally indicate smaller error.

**Filter-selection agreement:** Used to measure how often adaptive filter decisions matched the reference/oracle selections.

# 9. Input Audio and Generated Outputs

The project uses the recorded audio input:

`data/audio/input_voice.wav`

Documented properties:
- Sampling frequency: 16 kHz.
- Duration in the later recorded run: approximately 10.67 seconds.
- Converted from WhatsApp AAC audio to WAV format.

The project generated:
- Signal analysis figures.
- AM modulation and channel plots.
- SNR comparison plots.
- Receiver performance comparison plots.
- Adaptive cutoff plots.
- Segment-wise SNR profiles.
- CSV result files.
- Recovered audio files.

Previously recorded repository counts:
- 93 files in `figures`.
- 187 files under `results`.

# 10. Repository Organization

```text
adaptive-rf-voice-link/
│
├── data/
│   └── audio/
│       └── input_voice.wav
│
├── docs/
│   ├── research_questions.md
│   ├── system_architecture.md
│   └── theory.md
│
├── experiments/
│   └── experiment_log.md
│
├── figures/
│
├── hardware/
│   └── README.md
│
├── results/
│
├── simulations/
│   └── README.md
│
├── src/
│   ├── 01_signal_analysis.py
│   ├── 02_am_modulation.py
│   ├── 03_awgn_channel.py
│   ├── 04_am_receiver.py
│   ├── 05_adaptive_receiver.py
│   ├── 06_snr_estimation.py
│   ├── 07_snr_driven_adaptive_receiver.py
│   ├── 08_extended_snr_evaluation.py
│   ├── 09_real_audio_input.py
│   ├── 10_audio_snr_comparison.py
│   ├── 11_real_audio_adaptive_receiver.py
│   ├── 12_channel_noise_comparison.py
│   ├── 13_modulation_index_comparison.py
│   ├── 14_receiver_filter_comparison.py
│   ├── 15_adaptive_filter_selection.py
│   ├── 16_intermediate_snr_validation.py
│   ├── 17_time_varying_snr.py
│   ├── 18_gradual_snr_variation.py
│   ├── 19_abrupt_snr_variation.py
│   ├── 20_snr_transition_speed.py
│   ├── 21_segment_length_sensitivity.py
│   └── 22_random_snr_variation.py
│
├── tests/
│
├── .gitignore
└── README.md
```

An additional backup script, `18_gradual_snr_variation_backup.py`, is present in the source history. It is not counted as another experiment.

# 11. Documentation Completed or Prepared

The following documentation files were populated or prepared:

| File | Purpose |
|---|---|
| `README.md` | Project introduction and overview |
| `docs/research_questions.md` | Research problem, objectives and questions |
| `docs/system_architecture.md` | System architecture |
| `docs/theory.md` | Communication and signal-processing theory |
| `experiments/experiment_log.md` | Record of all 22 experiments |
| `simulations/README.md` | Simulation environment and workflow |
| `hardware/README.md` | Current hardware status and future work |

# 12. Important Technical Limitations

The project must be presented accurately.

1. The implementation is currently Python-based simulation.
2. No physical RF transmitter or receiver has been demonstrated.
3. No antenna-based over-the-air communication test has been completed.
4. SNR estimation uses known transmitted reference information.
5. The oracle receiver uses known simulated channel conditions.
6. The adaptive receiver results are based on the simulated scenarios.
7. Simulation results do not establish real-world hardware performance.

In particular, the SNR estimator should not be described as a blind practical receiver estimator.

# 13. Overall Project Achievements

The project has completed the following major stages:

- Established the Python simulation environment.
- Organized the GitHub repository.
- Implemented signal generation and analysis.
- Implemented AM modulation.
- Simulated noisy communication channels.
- Developed AM demodulation and signal recovery.
- Implemented SNR estimation.
- Developed SNR-driven adaptive filtering.
- Introduced recorded voice input.
- Compared modulation indices.
- Compared receiver filter configurations.
- Evaluated intermediate SNR conditions.
- Investigated time-varying channel conditions.
- Tested gradual and abrupt SNR changes.
- Investigated SNR transition speed.
- Evaluated segment-length sensitivity.
- Tested random SNR variation.
- Generated numerical results, plots and recovered audio.
- Prepared research, theory, architecture and experiment documentation.

**Total completed simulation experiments: 22.**

# 14. Remaining Work

The following items need final verification or completion:

1. Verify that all latest documentation files exist and contain the intended content.
2. Verify the latest Git commit and push to GitHub.
3. Review the complete README.
4. Inspect important result files and figures for the final report.
5. Prepare the final-year project report.
6. Prepare presentation slides.
7. Prepare a reproducible project demonstration.
8. Decide whether physical RF implementation will be part of future work.

Automated tests have not been established or verified. The `tests` directory was found empty during the previous inspection.

# 15. Overall Conclusion

The Adaptive RF Voice Link project developed a simulation-based AM voice communication system and investigated adaptive receiver filtering under different simulated channel conditions.

The work progressed from fundamental signal analysis and AM modulation to real voice audio processing, SNR estimation and adaptive filtering.

A total of 22 experiments were conducted, covering fixed noise conditions, intermediate SNR values, gradual and abrupt channel changes, transition-speed comparisons, segment-length sensitivity and random SNR variation.

The recorded results demonstrated that segment-adaptive filtering improved correlation and RMSE in several tested scenarios compared with fixed or global-adaptive filtering.

The project provides a simulation-based study of adaptive AM voice reception. Further work would be required to implement and validate the system using physical RF hardware and real wireless channel conditions.

---

**Project:** Adaptive RF Voice Link  
**Repository:** `nithesh259/adaptive-rf-voice-link`  
**Experiment count:** 22  
**Implementation status:** Simulation experiments completed; final documentation, report and presentation verification remain.
