# Acoustic-Based Industrial Valve Fault Detection Using Machine Learning

A machine-learning and digital signal-processing project investigating whether acoustic recordings can be used to detect abnormal behaviour in industrial valves, including valves that were not present during model training.

**Mean test ROC-AUC: 0.881 across four unseen valves**

---

## 1. Project Overview

Industrial machinery can exhibit abnormal operating conditions that produce changes in its acoustic signals. Detecting these changes can help identify potential faults without relying exclusively on physical inspection.

The objective of this project was to investigate whether a supervised machine-learning model trained on labelled recordings from multiple industrial valves could distinguish normal from abnormal operation on a previously unseen valve.

Unlike conventional evaluations where training and testing data may originate from the same machine, this project uses a machine-level validation strategy to investigate how well the model generalises to different valves.

## 2. Dataset

The project uses the **MIMII (Malfunctioning Industrial Machine Investigation and Inspection) dataset**, specifically its valve recordings at a signal-to-noise ratio (SNR) of 6 dB.

The dataset configuration used includes:

- Four valve IDs: `id_00`, `id_02`, `id_04`, and `id_06`.
- Eight microphone channels.
- Normal and abnormal recording labels.
- Industrial background noise at 6 dB SNR.

Dataset source: [MIMII Dataset – Zenodo](https://doi.org/10.5281/zenodo.3384388)

The recordings are labelled as:
- `0` – Normal
- `1` – Abnormal

## 3. Methodology

The project consists of four main stages.

### 3.1 Acoustic Feature Extraction

Each microphone channel is processed independently. After removing the DC offset, several groups of numerical features are extracted.

| Feature group | Techniques and features | What they capture |
|---|---|---|
| Time domain | RMS, crest factor, kurtosis, skewness, zero-crossing rate and autocorrelation | Amplitude, impacts and repetition |
| Frequency domain | Welch PSD, spectral centroid, flatness, entropy and spectral slope | Frequency distribution of sound energy |
| Time-frequency | Short-Time Fourier Transform (STFT), spectral flux and frame-level statistics | Changes in acoustic characteristics over time |
| Envelope analysis | Hilbert transform, envelope kurtosis and modulation frequency | Amplitude modulation and variations in signal behaviour |

The extraction process is parallelised using multiple CPU processes, and the resulting features are stored in a CSV file.

### 3.2 Microphone Configuration Comparison

Eleven feature representations are investigated:

- Each of the eight microphone channels individually.
- Average features across all microphones.
- Average features combined with their spread.
- All microphone channels combined.

This allows the experiment to investigate whether combining information from multiple microphones improves fault detection.

### 3.3 Machine Learning Models

The extracted features are processed through a machine-learning pipeline.

The pipeline includes:

1. Missing-value imputation.
2. Feature standardisation.
3. Random Forest-based feature selection, retaining up to 27 features.
4. Classifier training and hyperparameter optimisation.

Five classifiers are compared:

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- Gradient Boosting
- K-Nearest Neighbors (KNN)

Grid search is used to investigate different hyperparameter configurations for each classifier.

### 3.4 Validation Strategy

A nested Leave-One-Machine-Out Cross-Validation strategy is implemented.

For each outer validation round:

1. One entire valve is excluded from training and reserved for testing.
2. The remaining three valves are used for model selection.
3. Inner validation rotates through the three training valves, training on two and validating on the third.
4. The best microphone configuration, classifier and hyperparameters are selected.
5. The selected pipeline is retrained on all three training valves.
6. Its performance is evaluated on the previously unseen valve.

The held-out valve is excluded from imputation, standardisation, feature selection and model selection.

This approach helps prevent data leakage and provides a more meaningful evaluation of generalisation to unseen machines.

## 4. Results

The same configuration was selected in all four outer validation rounds:

**Microphone channel 1 + Support Vector Machine (SVM), C = 0.1.**

The resulting test performance was:

| Held-out valve | Validation ROC-AUC | Test ROC-AUC |
|---|---:|---:|
| id_00 | 0.804 | 0.994 |
| id_02 | 0.819 | 0.960 |
| id_04 | 0.823 | 0.910 |
| id_06 | 0.919 | 0.659 |
| **Mean** | **0.841** | **0.881** |

### Understanding the results

The model achieved strong performance on three of the four unseen valves, with test ROC-AUC values above 0.90.

However, performance on `id_06` was considerably lower, with a test ROC-AUC of 0.659.

A possible explanation is that the acoustic feature distribution of this valve differs from the other valves. This has not yet been directly verified and remains a hypothesis for further investigation.

The results also suggest that increasing the number of microphone channels does not necessarily improve performance, as the single-channel configuration was selected in every outer validation round.

**Note:** ROC-AUC measures how effectively a model ranks abnormal recordings above normal recordings. It is not the same as classification accuracy.

## 5. Limitations and Future Work

Although the results demonstrate promising generalisation to several unseen valves, there are important limitations:

- Only four valves were available for evaluation.
- The method requires labelled abnormal recordings from other machines during training.
- One of the four valves showed substantially lower generalisation performance.
- ROC-AUC alone does not establish a practical fault alarm threshold or false-alarm rate.
- The possible distribution differences between valves require further investigation.

Potential future improvements include:

1. Investigating feature-distribution differences across machines.
2. Expanding the evaluation to additional valve IDs.
3. Exploring deep-learning approaches for acoustic anomaly detection.
4. Evaluating classification thresholds and false-positive rates.
5. Investigating methods that account for differences between machine acoustic characteristics.

## 6. Repository Structure

```text
valve-sound-fault-detection/
│
├── README.md
├── project-report.pdf
│
├── feature_extraction.py
├── ml_model.py
│
├── requirements.txt
│
└── data/
    └── README.md
```

## 7. Technologies Used

- **Python** – Main programming language.
- **NumPy** – Numerical computation.
- **Pandas** – Dataset manipulation and feature storage.
- **SciPy** – Signal processing, spectral analysis and Hilbert transforms.
- **Scikit-learn** – Machine learning, feature selection, pipelines and cross-validation.
- **SoundFile** – Audio file loading.
- **Matplotlib** – Data visualisation.

## 8. Running the Project

### Install dependencies

```bash
pip install numpy pandas scipy soundfile scikit-learn matplotlib
```

### Prepare the dataset

Download the MIMII dataset and place the relevant 6 dB valve recordings in the expected directory structure.

```text
data/
└── valve/
    ├── id_00/
    │   ├── normal/
    │   └── abnormal/
    ├── id_02/
    ├── id_04/
    └── id_06/
```

The raw dataset is not included in this repository.

### Step 1: Feature extraction

Configure the dataset and output paths in `feature_extraction.py`, then execute:

```bash
python feature_extraction.py
```

This generates `all_features.csv`.

### Step 2: Model training and evaluation

Execute:

```bash
python ml_model.py
```

The model-training script reads `all_features.csv` and generates:

- `results.csv`
- `chosen_results.csv`

These files contain the model comparison results and the selected configuration for each outer validation round.

## 9. References

1. H. Purohit et al., "MIMII Dataset: Sound dataset for malfunctioning industrial machine investigation and inspection," DCASE 2019 Workshop, 2019.
2. H. Purohit et al., [MIMII Dataset, Zenodo](https://doi.org/10.5281/zenodo.3384388), 2019.
3. P. D. Welch, "The use of fast Fourier transform for the estimation of power spectra," 1967.
4. C. Cortes and V. Vapnik, "Support-vector networks," 1995.
5. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," 2011.
6. K. Dohi et al., "Description and discussion on DCASE2020 challenge task 2: Unsupervised anomalous sound detection for machine condition monitoring," 2020.

## 10. Acknowledgements

AI tools were used as assistance for syntax understanding, clarification of signal-processing concepts and prototyping during the development of this project.
