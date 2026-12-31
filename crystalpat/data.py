"""Readers for the two EEG datasets. No recordings are distributed with this code."""

import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .symbols import EMOTIV_14

ARTIFACT_NAME = re.compile(r"^(\d+)_(\d+)_(\d+)_(\d+)\.mat$")
ARTIFACT_COUNTS = {0: 1249, 1: 181, 2: 179, 3: 178, 4: 178, 5: 180, 6: 181, 7: 172}
N_CLEAN_BLOCKS = 31


def read_edf(path, channels):
    """Read selected channels of an EDF(+) file: (samples, channels) in physical units."""
    raw = Path(path).read_bytes()
    n_signals, n_records = int(raw[252:256]), int(raw[236:244])
    duration = float(raw[244:252])
    position = 256

    def fields(width):
        nonlocal position
        block = raw[position : position + width * n_signals].decode("latin-1")
        position += width * n_signals
        return [block[i * width : (i + 1) * width].strip() for i in range(n_signals)]

    labels = fields(16)
    fields(80), fields(8)
    phys_min, phys_max, dig_min, dig_max = (np.array(fields(8), float) for _ in range(4))
    fields(80)
    per_record = np.array(fields(8), int)
    offset = np.concatenate([[0], np.cumsum(per_record)])
    data = np.frombuffer(raw, "<i2", offset=int(raw[184:192]))
    records = data[: n_records * offset[-1]].reshape(n_records, offset[-1])

    names = [label.strip(".").upper() for label in labels]
    columns, rates = [], set()
    for channel in channels:
        s = names.index(channel.upper())
        gain = (phys_max[s] - phys_min[s]) / (dig_max[s] - dig_min[s])
        digital = records[:, offset[s] : offset[s + 1]].ravel().astype(float)
        columns.append((digital - dig_min[s]) * gain + phys_min[s])
        rates.add(per_record[s] / duration)
    if len(rates) != 1:
        raise ValueError(f"{path}: channels have different sampling rates")
    return np.stack(columns, axis=1), rates.pop()


def load_eyestate(root, seconds=5, n_segments=12):
    """Baseline runs of eegmmidb: x, y (0 open, 1 closed) and the volunteer number."""
    x, y, volunteer = [], [], []
    for subject in range(1, 110):
        for run in (1, 2):
            path = Path(root) / f"S{subject:03d}" / f"S{subject:03d}R{run:02d}.edf"
            signal, rate = read_edf(path, EMOTIV_14)
            if rate != 160:
                raise ValueError(f"{path}: {rate} Hz instead of 160 Hz")
            length = seconds * 160
            if len(signal) < n_segments * length:
                raise ValueError(f"{path}: too short for {n_segments} segments")
            x.append(signal[: n_segments * length].reshape(n_segments, length, -1))
            y += [run - 1] * n_segments
            volunteer += [subject] * n_segments
    return np.concatenate(x), np.array(y), np.array(volunteer)


def _signal_from_mat(path, n_samples, n_channels):
    found = []
    for name, value in loadmat(path).items():
        if name.startswith("__") or getattr(value, "ndim", 0) != 2:
            continue
        if value.shape == (n_samples, n_channels):
            found.append(value)
        elif value.shape == (n_channels, n_samples):
            found.append(value.T)
    if len(found) != 1:
        raise ValueError(
            f"{path}: expected one {n_samples} x {n_channels} array, found {len(found)}"
        )
    return found[0].astype(float)


def clean_block_labels(fields, is_clean):
    """Block label of each clean file, from whichever filename field has 31 values.

    The paper reports 31 clean blocks but not the field that numbers them, so an
    ambiguous or missing match is an error, not a guess.
    """
    matches = [f for f in (2, 3) if len(np.unique(fields[is_clean, f])) == N_CLEAN_BLOCKS]
    if len(matches) != 1:
        raise ValueError(
            f"{len(matches)} filename fields give {N_CLEAN_BLOCKS} clean blocks; "
            "set block_field to the correct zero-based field"
        )
    return matches[0]


def load_artifact(root, block_field=None, check_counts=True):
    """EEG artifact dataset, files named class_id_index_code.mat.

    Returns x, y, ids (second field), index (third field) and blocks. Blocks are
    the clean recording blocks; artifact files get -1.
    """
    paths = sorted(p for p in Path(root).rglob("*.mat") if ARTIFACT_NAME.match(p.name))
    if not paths:
        raise FileNotFoundError(f"no class_id_index_code.mat files below {root}")
    fields = np.array([[int(g) for g in ARTIFACT_NAME.match(p.name).groups()] for p in paths])
    y = fields[:, 0]
    if check_counts:
        counts = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
        if counts != ARTIFACT_COUNTS:
            raise ValueError(f"class counts {counts} differ from the paper: {ARTIFACT_COUNTS}")
    clean = y == 0
    blocks = np.full(len(y), -1)
    if clean.any():
        field = clean_block_labels(fields, clean) if block_field is None else block_field
        blocks[clean] = fields[clean, field]
    x = np.stack([_signal_from_mat(p, 640, 14) for p in paths])
    return x, y, fields[:, 1], fields[:, 2], blocks
