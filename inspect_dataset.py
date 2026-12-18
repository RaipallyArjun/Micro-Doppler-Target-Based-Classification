from pathlib import Path
import numpy as np
from scipy.io import loadmat

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

DATASET_DIR = Path("data/raw")

def load_mat_any(filepath: Path):
    try:
        data = loadmat(filepath, squeeze_me=True, struct_as_record=False)
        return {k: v for k, v in data.items() if not k.startswith("__")}, "scipy (<= v7)"
    except NotImplementedError:
        return h5py.File(filepath, "r"), "h5py (v7.3)"

for folder in ["bird24GHz", "drone24GHz"]:
    files = sorted((DATASET_DIR / folder).rglob("*.mat"))
    print(f"\n=== {folder}: {len(files)} .mat files ===")
    if not files:
        continue
    f = files[0]
    print(f"Sample file: {f.name} ({f.stat().st_size / (1024*1024):.2f} MB)")
    data, backend = load_mat_any(f)
    print(f"Loader: {backend}")
    print(f"Keys: {list(data.keys())}")
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            print(f"  [{k}] ndarray shape={v.shape}, dtype={v.dtype}")
        elif HAS_H5PY and isinstance(v, h5py.Dataset):
            print(f"  [{k}] h5 Dataset shape={v.shape}, dtype={v.dtype}")
        elif hasattr(v, "_fieldnames"):
            print(f"  [{k}] struct fields={v._fieldnames}")
            for field in v._fieldnames:
                print(f"    .{field} = {getattr(v, field)}")
        else:
            print(f"  [{k}] {type(v).__name__}: {v}")
    if HAS_H5PY and isinstance(data, h5py.File):
        data.close()
