from pathlib import Path
import h5py
import numpy as np
from scipy.signal import stft
from scipy.ndimage import zoom

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/real_radar_spectrograms.npz")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

TARGET_SIZE = 128
SEGMENT_CHIRPS = 1024   # ~0.20s window per spectrogram (at PRI = 200 us)
STEP_CHIRPS = 512       # 50% overlap between segments


def read_scalar(f, key, default=None):
    if key not in f:
        return default
    return float(np.array(f[key]).squeeze())


def extract_micro_doppler(filepath: Path, is_drone: bool) -> np.ndarray:
    """Apply range FFT, sum target range bins, and return 1D complex pulse series."""
    with h5py.File(filepath, "r") as f:
        # HDF5 stores MATLAB (nCPI, 512, 64) reversed as (64, 512, nCPI)
        cpis = np.array(f["cpis"], dtype=np.float32)  # (nChirps, nSamples, nCPI)
        cpis = np.transpose(cpis, (2, 1, 0))          # -> (nCPI, nSamples, nChirps)
        pri = read_scalar(f, "pri", 2e-4)
        range_res = read_scalar(f, "rangeRes", 0.6)
        start_range = read_scalar(f, "startRange", None)
        end_range = read_scalar(f, "endRange", None)

    n_cpi, n_samp, n_chirps = cpis.shape

    # Range FFT along the 512-sample chirp axis (real signal -> positive half)
    range_fft = np.fft.rfft(cpis, axis=1)  # (nCPI, n_samp//2 + 1, nChirps)

    if is_drone and start_range is not None and end_range is not None:
        r0 = max(0, int(np.floor(start_range / range_res)))
        r1 = min(range_fft.shape[1], int(np.ceil(end_range / range_res)) + 1)
        target_bins = range_fft[:, r0:r1, :]
    else:
        # For birds (no startRange/endRange metadata), pick top-energy bins
        # while skipping first 3 DC/near-field clutter bins
        bin_power = np.mean(np.abs(range_fft[:, 3:, :]) ** 2, axis=(0, 2))
        top_bins = np.argsort(bin_power)[-5:] + 3
        target_bins = range_fft[:, top_bins, :]

    # Sum across target range bins -> 1 complex value per chirp
    cpi_sums = np.sum(target_bins, axis=1)  # (nCPI, nChirps)
    return cpi_sums.reshape(-1), 1.0 / pri


def to_spectrogram_128(sig: np.ndarray, fs: float) -> np.ndarray:
    """Convert 1D complex micro-Doppler segment to normalized 128x128 spectrogram."""
    sig = sig - np.mean(sig)
    _, _, Zxx = stft(
        sig,
        fs=fs,
        window="hann",
        nperseg=256,
        noverlap=200,
        nfft=512,
        return_onesided=False,
    )
    Zxx = np.fft.fftshift(Zxx, axes=0)
    spec_db = 20.0 * np.log10(np.abs(Zxx) + 1e-6)
    s_min, s_max = spec_db.min(), spec_db.max()
    spec_norm = (spec_db - s_min) / (s_max - s_min + 1e-6)

    # Resize to (128, 128)
    zoom_factors = (TARGET_SIZE / spec_norm.shape[0], TARGET_SIZE / spec_norm.shape[1])
    spec_resized = zoom(spec_norm, zoom_factors, order=1).astype(np.float32)
    return spec_resized


def main():
    X, y, recording_ids = [], [], []

    for folder, label, is_drone in [("bird24GHz", 0, False), ("drone24GHz", 1, True)]:
        files = sorted((RAW_DIR / folder).rglob("*.mat"))
        print(f"Processing {folder}: {len(files)} files...")
        for fpath in files:
            sig, fs = extract_micro_doppler(fpath, is_drone=is_drone)
            count = 0
            for start in range(0, len(sig) - SEGMENT_CHIRPS + 1, STEP_CHIRPS):
                seg = sig[start : start + SEGMENT_CHIRPS]
                X.append(to_spectrogram_128(seg, fs))
                y.append(label)
                recording_ids.append(fpath.stem)
                count += 1
            print(f"  - {fpath.name}: {count} spectrograms")

    X = np.array(X, dtype=np.float32)[..., np.newaxis]  # (N, 128, 128, 1)
    y = np.array(y, dtype=np.int64)
    recording_ids = np.array(recording_ids)

    np.savez_compressed(OUT_PATH, X=X, y=y, recording_ids=recording_ids)
    size_mb = OUT_PATH.stat().st_size / (1024 * 1024)
    print(f"\nSaved {OUT_PATH} ({size_mb:.2f} MB)")
    print(f"Shapes -> X: {X.shape}, y: {y.shape}, birds: {(y==0).sum()}, drones: {(y==1).sum()}")


if __name__ == "__main__":
    main()
