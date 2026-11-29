# Experiment Log

## Project: Adaptive RF Voice Link

This document records the 22 experiments conducted for the simulation-based Adaptive AM Voice Communication System.

The experiments progress from basic signal analysis and AM communication to adaptive reception under changing simulated channel conditions.

---

## Experiment 01 - Signal Analysis

**Script:** `01_signal_analysis.py`

**Objective:** Analyze the input message signal and its characteristics in the time and frequency domains.

**Focus:** Signal generation, sampling and visualization.

## Experiment 02 - AM Modulation

**Script:** `02_am_modulation.py`

**Objective:** Implement Amplitude Modulation using a message signal and a carrier signal.

**Focus:** Carrier frequency, modulation index and AM waveform generation.

## Experiment 03 - AWGN Channel

**Script:** `03_awgn_channel.py`

**Objective:** Simulate an Additive White Gaussian Noise channel.

**Focus:** Understanding how different noise levels affect the transmitted AM signal.

## Experiment 04 - AM Receiver

**Script:** `04_am_receiver.py`

**Objective:** Implement the receiver-side processing required to recover the message from the received AM signal.

**Focus:** AM demodulation and signal recovery.

## Experiment 05 - Adaptive Receiver

**Script:** `05_adaptive_receiver.py`

**Objective:** Introduce adaptive receiver filtering and evaluate its effect on recovered signal quality.

**Focus:** Comparing receiver filtering configurations.

## Experiment 06 - SNR Estimation

**Script:** `06_snr_estimation.py`

**Objective:** Estimate the simulated channel SNR and compare estimated values with actual channel conditions.

**Focus:** SNR measurement accuracy.

**Important limitation:** The method uses the known transmitted reference signal. It is reference-assisted rather than a blind practical receiver estimator.

## Experiment 07 - SNR-Driven Adaptive Receiver

**Script:** `07_snr_driven_adaptive_receiver.py`

**Objective:** Use estimated SNR to select the receiver filtering configuration.

**Focus:** Connecting channel estimation with adaptive filter selection.

## Experiment 08 - Extended SNR Evaluation

**Script:** `08_extended_snr_evaluation.py`

**Objective:** Extend receiver evaluation across a wider range of simulated SNR conditions.

**Focus:** Correlation, RMSE, SNR estimation and adaptive receiver performance.

## Experiment 09 - Real Audio Input

**Script:** `09_real_audio_input.py`

**Objective:** Introduce an audio-file input into the communication simulation.

**Focus:** Processing recorded voice rather than relying exclusively on a synthetic message signal.

## Experiment 10 - Audio SNR Comparison

**Script:** `10_audio_snr_comparison.py`

**Objective:** Compare audio signal quality under different simulated noise conditions.

**Focus:** Effect of SNR on received and recovered audio.

## Experiment 11 - Real Audio Adaptive Receiver

**Script:** `11_real_audio_adaptive_receiver.py`

**Objective:** Apply adaptive receiver processing to the real audio input.

**Focus:** Evaluating adaptive filtering with voice audio.

## Experiment 12 - Channel Noise Comparison

**Script:** `12_channel_noise_comparison.py`

**Objective:** Compare receiver performance under different channel noise conditions.

**Focus:** Relationship between noise level and recovered signal quality.

## Experiment 13 - Modulation Index Comparison

**Script:** `13_modulation_index_comparison.py`

**Objective:** Investigate how modulation index affects AM communication and receiver performance.

**Focus:** Comparing modulation configurations.

## Experiment 14 - Receiver Filter Comparison

**Script:** `14_receiver_filter_comparison.py`

**Objective:** Compare different receiver filter cut-off configurations.

**Focus:** Filter selection and its effect on recovered audio quality.

## Experiment 15 - Adaptive Filter Selection

**Script:** `15_adaptive_filter_selection.py`

**Objective:** Evaluate automatic filter selection based on simulated channel conditions.

**Focus:** SNR-driven receiver filtering.

## Experiment 16 - Intermediate SNR Validation

**Script:** `16_intermediate_snr_validation.py`

**Objective:** Validate receiver behaviour at intermediate SNR values.

**Focus:** Adaptive filter decisions beyond only the extreme noise conditions.

## Experiment 17 - Time-Varying SNR

**Script:** `17_time_varying_snr.py`

**Objective:** Investigate receiver performance when channel SNR changes across signal segments.

**Focus:** Comparing fixed, global-adaptive, segment-adaptive and reference-based receiver approaches.

## Experiment 18 - Gradual SNR Variation

**Script:** `18_gradual_snr_variation.py`

**Objective:** Evaluate adaptive reception under gradually changing SNR conditions.

**Focus:** Segment-wise receiver adaptation during gradual channel transitions.

**Recorded result:** The segment-adaptive receiver achieved correlation of approximately 0.8842 and RMSE of approximately 0.0846 in the documented run. It performed better than the fixed and global-adaptive configurations in that run.

## Experiment 19 - Abrupt SNR Variation

**Script:** `19_abrupt_snr_variation.py`

**Objective:** Evaluate receiver behaviour when channel SNR changes abruptly between segments.

**Focus:** Adaptive response to sudden channel-condition changes.

**Recorded result:** The segment-adaptive receiver achieved correlation of approximately 0.8255 and RMSE of approximately 0.1054, compared with approximately 0.8011 correlation and 0.1059 RMSE for the fixed receiver in the documented run.

## Experiment 20 - SNR Transition Speed

**Script:** `20_snr_transition_speed.py`

**Objective:** Compare receiver performance under different SNR transition speeds.

**Focus:** Slow, medium and fast channel transitions.

**Recorded finding:** Segment-adaptive processing outperformed global-adaptive processing in correlation and RMSE across the three documented transition scenarios.

## Experiment 21 - Segment Length Sensitivity

**Script:** `21_segment_length_sensitivity.py`

**Objective:** Investigate how segment length affects adaptive receiver performance.

**Focus:** Comparing different segment configurations, including 3, 6, 12 and 24 segments.

**Evaluation:** Recovered signal quality and receiver behaviour across segment configurations.

## Experiment 22 - Random SNR Variation

**Script:** `22_random_snr_variation.py`

**Objective:** Evaluate adaptive reception under randomly changing simulated channel conditions.

**Focus:** Segment-wise SNR estimation and adaptive filter selection.

**Recorded result:** The documented run achieved 12 out of 12 segment filter-selection matches between the adaptive and reference selections.

The segment-adaptive receiver achieved correlation of approximately 0.3612 and RMSE of approximately 0.2841, compared with approximately 0.3243 correlation and 0.3077 RMSE for the fixed receiver.

---

## Overall Experimental Progress

The 22 experiments cover the following stages:

1. Signal analysis and AM modulation.
2. AWGN channel simulation.
3. AM demodulation and receiver development.
4. SNR estimation and adaptive filtering.
5. Real audio input and audio recovery.
6. Modulation and receiver filter comparisons.
7. Intermediate and time-varying SNR evaluation.
8. Gradual, abrupt and random channel variations.
9. Transition-speed and segment-length sensitivity analysis.

## Overall Conclusion

The experiments establish a simulation-based adaptive AM voice communication chain and evaluate its behaviour under multiple static and time-varying noise conditions.

The segment-adaptive approach showed improvements over fixed or global-adaptive processing in several documented scenarios. However, performance depends on the simulated conditions and receiver configuration.

The SNR estimation uses transmitted reference information, and the oracle receiver uses known simulated channel conditions. These are simulation benchmarks and should not be interpreted as blind practical RF receiver capabilities.

## Implementation Limitations

- The project is currently implemented in Python simulation.
- Physical RF transmitter and receiver hardware have not been demonstrated.
- Antenna and real-world RF channel testing are outside the current implementation.
- Simulation results do not establish real-world hardware performance.
- The backup script `18_gradual_snr_variation_backup.py` is not counted as a separate experiment.

---

**Total completed experiments: 22**
