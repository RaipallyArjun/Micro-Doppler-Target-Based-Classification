# Micro-Doppler Target-Based Classification

A deep learning project that classifies targets (**birds vs. drones**) from real-world **24 GHz FMCW micro-Doppler radar** signatures, using range-FFT + STFT spectrogram analysis and a CNN. It includes a Streamlit app for interactive inference.

> **Data note:** This project uses the real-world [MathWorks Novel Drone and Bird Micro-Doppler Dataset](https://www.mathworks.com/help/radar/ug/novel-drone-and-bird-micro-doppler-dataset-for-pattern-discovery-and-machine-learning.html#DroneBirdDopplerDatasetExample-1) (16 recordings: 6 bird species and 5 drone models across hover/rotate patterns). All evaluation is performed using a **recording-level split** so no overlapping time windows leak between training and testing.

## 🎯 Overview

Micro-Doppler signatures arise from the periodic motion of target components (for example rotating drone blades versus flapping bird wings) superimposed on the target's bulk Doppler shift. This project:

- Loads raw 24 GHz FMCW radar cubes (`cpis`) from HDF5 (`.mat` v7.3) files
- Applies range-FFT and sums target range bins to extract 1D micro-Doppler pulse series
- Converts overlapping pulse segments into normalized **128×128 spectrograms** using STFT
- Trains a Convolutional Neural Network (CNN) with a **recording-level split** and balanced class weights
- Provides a Streamlit app that classifies real radar spectrogram samples and displays the prediction and confidence

## 📁 Project Structure

```text
Micro-Doppler-Target-Based-Classification/
├── data/
│   ├── samples/
│   │   └── real_radar_samples.npz     # Lightweight real samples for Streamlit
│   ├── raw/                           # Ignored raw .mat radar recordings
│   └── processed/                     # Ignored processed spectrograms (.npz)
├── models/
│   └── real_radar_cnn.keras           # Trained CNN model (Git LFS)
├── src/
│   ├── preprocess_real_radar.py       # Range FFT -> bin sum -> STFT (128x128)
│   └── train_real_radar.py            # Recording-level split CNN training
├── inspect_dataset.py                 # Inspects HDF5 (v7.3) .mat keys & shapes
├── streamlit_main.py                  # Streamlit app entry point
├── requirements.txt
└── README.md
```

## ⚙️ Setup

1. **Clone the repository**
   `git clone https://github.com/RaipallyArjun/Micro-Doppler-Target-Based-Classification.git`
   `cd Micro-Doppler-Target-Based-Classification`

2. **Create a virtual environment** (Python 3.9 to 3.12 recommended for TensorFlow compatibility)
   `python -m venv venv`
   `venv\Scripts\activate` (Windows) or `source venv/bin/activate` (macOS/Linux)

3. **Install dependencies**
   `pip install -r requirements.txt`

4. **Download the raw dataset** (optional — only needed to re-run preprocessing/training)
   Because the raw zip is ~795 MB, it is excluded via `.gitignore`:
   `curl -L -O https://ssd.mathworks.com/supportfiles/radar/data/droneBird24GHzDataset.zip`
   `unzip -q droneBird24GHzDataset.zip -d data/raw/`

## 🚀 Usage

Run all commands from the project root.

### 1. Inspect the raw `.mat` files
`python inspect_dataset.py`

### 2. Preprocess into spectrograms
`python src/preprocess_real_radar.py`
Processes all 16 recordings into **1,282 normalized 128×128 spectrograms** (432 bird, 850 drone) saved to `data/processed/real_radar_spectrograms.npz`.

### 3. Train the model
`python src/train_real_radar.py`
Uses a **recording-level split** (12 training recordings, 4 unseen test recordings) and balanced class weights. *(If local DLL policies block TensorFlow on Windows, run the training script on Google Colab using `real_radar_spectrograms.npz`.)*

### 4. Run the Streamlit app
`streamlit run streamlit_main.py`
Loads `data/samples/real_radar_samples.npz` and `models/real_radar_cnn.keras`, picks random real bird and drone spectrograms, and displays each sample's recording name, true label, predicted label, and confidence.

## 🧠 Model

- **Architecture:** three `Conv2D` blocks (16, 32, and 64 filters) with batch normalization and max pooling, then global average pooling, a 64-unit dense layer with dropout (0.3), and a 2-class softmax
- **Input:** 128×128 single-channel spectrograms
- **Output:** Bird or Drone
- **Saved model:** `models/real_radar_cnn.keras`

### Spectrogram pipeline
For each recording, a range FFT is applied along the 512-sample chirp axis and target range bins are summed (using `startRange`/`endRange` metadata for drones and top-energy non-clutter bins for birds). Segments of 1,024 chirps (50% overlap) have their mean removed, are converted with a Hann-window STFT (`nperseg=256`, `noverlap=200`, `nfft=512`), shifted with `fftshift`, scaled to decibels, min-max normalized, and resized to 128×128.

## 📊 Data & Baseline Results

- **Recordings:** 16 total (6 bird species: Bald Eagle, Caracara, Harris Hawk, Kestrel, Red Back, Tawny Owl; 5 drone models × hover/rotate: Autel Evo II, DJI Matrice 210, DJI Mavic 3, DJI Mini 2, Yuneec H520E)
- **Test Split (unseen recordings):** `DJI_Mavic_3_hover`, `Harris_Hawk`, `Kestrel`, `Yuneec_H520E_rotate` (379 spectrograms)
- **Test Accuracy:** **75.20%** (285 / 379)
- **Confusion Matrix** (rows = true `[Bird, Drone]`, cols = pred `[Bird, Drone]`): `[[181, 12], [82, 104]]`
- **Bird Recall:** 93.8% | **Drone Recall:** 55.9%

## ⚠️ Limitations

- The dataset contains only 16 recordings, so the baseline CNN quickly overfits to recording-specific characteristics (`EarlyStopping` stopped at Epoch 7 and restored Epoch 1 weights).
- Drone range bins use provided metadata (`startRange`/`endRange`), whereas bird recordings rely on top-energy bin selection.

## 🛠️ Tech Stack

- Python
- TensorFlow / Keras
- NumPy / SciPy / h5py
- Streamlit
- Matplotlib

## 📌 Future Improvements

- Reduce overfitting with data augmentation (SpecAugment, Doppler shifting), stronger regularization, and a lower learning rate
- Use k-fold cross-validation grouped by recording for more robust evaluation
- Expand to multi-class classification (specific bird species and drone models)
- Try hybrid architectures (CNN-LSTM or Vision Transformers)
