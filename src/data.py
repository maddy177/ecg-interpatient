"""Data loading, patient-wise splits, timing features and patient-relative beats."""
from pathlib import Path

import numpy as np

CLASS_NAMES = ["N", "S", "V", "F", "Q"]

# doctors' beat symbols -> 5 groups (standard AAMI grouping)
AAMI_MAP = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,   # normal-type beats
    "A": 1, "a": 1, "J": 1, "S": 1,           # S: early beats from the upper chambers
    "V": 2, "E": 2,                           # V: early beats from the lower chambers
    "F": 3,                                   # F: fusion beats
    "/": 4, "f": 4, "Q": 4,                   # Q: paced / unknown
}

BEFORE, AFTER = 90, 110      # readings before / after the spike (360 readings = 1 second)

# standard inter-patient split (de Chazal et al., 2004); paced records 102, 104, 107, 217 are left out
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]          # 22 development patients
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
       213, 214, 219, 221, 222, 228, 231, 232, 233, 234]          # 22 test patients: evaluate ONCE


def download_mitdb(data_dir):
    import wfdb
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    if all((data_dir / f"{r}.dat").exists() for r in DS1 + DS2):
        return
    wfdb.dl_database("mitdb", dl_dir=str(data_dir))


def load_record_rr(rec_id, data_dir, before=BEFORE, after=AFTER):
    """One patient -> beat windows, labels and timing features."""
    import wfdb
    rec = wfdb.rdrecord(f"{data_dir}/{rec_id}")
    ann = wfdb.rdann(f"{data_dir}/{rec_id}", "atr")
    fs = rec.fs
    lead = rec.sig_name.index("MLII") if "MLII" in rec.sig_name else 0
    sig = rec.p_signal[:, lead]
    sig = (sig - np.median(sig)) / (np.std(sig) + 1e-8)

    # keep only real heartbeat annotations, with their positions
    keep = [i for i, s in enumerate(ann.symbol) if s in AAMI_MAP]
    pos = ann.sample[keep]
    labels_all = np.array([AAMI_MAP[ann.symbol[i]] for i in keep])

    # timing between beats, in seconds
    gaps = np.diff(pos) / fs
    typical = np.median(gaps)
    pre = np.concatenate([[typical], gaps])           # gap since the previous beat
    post = np.concatenate([gaps, [typical]])          # gap until the next beat
    local = np.array([pre[max(0, i - 10):i].mean() if i > 0 else typical for i in range(len(pre))])
    feats_all = np.stack([pre, post, pre / local, post / local], axis=1).astype(np.float32)

    windows, labels, feats = [], [], []
    for p, y, f in zip(pos, labels_all, feats_all):
        if p - before < 0 or p + after > len(sig):
            continue
        windows.append(sig[p - before: p + after])
        labels.append(y)
        feats.append(f)
    return (np.array(windows, dtype=np.float32), np.array(labels, dtype=np.int64),
            np.array(feats, dtype=np.float32))


def build_pool_rr(records, data_dir):
    """Several patients -> stacked beats, labels, patient ids and timing features."""
    Xs, ys, ids, Fs = [], [], [], []
    for r in records:
        X, y, F = load_record_rr(r, data_dir)
        Xs.append(X); ys.append(y); Fs.append(F)
        ids.append(np.full(len(y), r))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ids), np.concatenate(Fs)


def make_relative(X, ids):
    """Subtract each patient's own typical (median) beat. Uses waveforms only, never labels."""
    X_rel = np.empty_like(X)
    for pid in np.unique(ids):
        m = ids == pid
        typical = np.median(X[m], axis=0)
        X_rel[m] = X[m] - typical
    return X_rel