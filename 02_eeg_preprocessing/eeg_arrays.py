"""Cohorts and common array assembly from the archived EEG notebooks."""
import argparse
import os
import tarfile
import tempfile
import zipfile
from pathlib import Path

import mne
import numpy as np

PREPROCESSED = tuple(s for s in range(1, 57) if s != 18)
AVERAGED = tuple(s for s in PREPROCESSED if s not in (14, 23, 34))
SINGLE_TRIAL = tuple(s for s in AVERAGED if s not in (1, 2, 3, 38, 56))
POSTERIOR = "P1 P3 P5 P7 PO7 PO3 O1 Oz POz Pz P2 P4 P6 P8 PO8 PO4 O2".split()
CONDITIONS = ("tex", "fg", "original")


def stimulus_order(root, order_file):
    if order_file is None and (root / "im_list_THINGS.npy").is_file():
        order_file = root / "im_list_THINGS.npy"
    if order_file is not None:
        order = [str(n).split(".")[0] for n in np.load(order_file)]
    elif (root / "THINGS_test/original").is_dir():
        order = sorted(p.stem for p in (root / "THINGS_test/original").glob("*.jpg"))
    elif (root / "experimental_stimuli/original-natural.zip").is_file():
        with zipfile.ZipFile(root / "experimental_stimuli/original-natural.zip") as z:
            order = sorted(Path(n).stem for n in z.namelist()
                           if Path(n).parent == Path("original") and n.endswith(".jpg"))
    else:
        with tarfile.open(root / "tex_EEG_stimuli.tar.gz") as archive:
            order = sorted(Path(m.name).stem for m in archive if m.isfile()
                           and Path(m.name).parent == Path("THINGS_test/original") and m.name.endswith(".jpg"))
    if len(order) != 200 or len(set(order)) != 200:
        raise ValueError("Expected 200 distinct stimulus names")
    return order


def subject_array(folder, subject, images, single, all_electrodes):
    name = f"sub-{subject:03d}"
    filename = f"{name}_01hp_050723-epo.fif"
    path = folder / filename
    if not path.is_file():
        path = folder / name / filename
    epochs = mne.read_epochs(path, preload=False, verbose="error")
    picks = mne.pick_types(epochs.info, eeg=True) if all_electrodes else POSTERIOR
    data = epochs.get_data(picks=picks)
    labels = epochs.metadata.image_this_trial
    if data.shape[1:] != (64 if all_electrodes else 17, 154):
        raise ValueError(f"Unexpected epoch shape {data.shape} in {path}")
    if not np.array_equal(labels.index, np.arange(len(epochs))):
        raise ValueError(f"Expected contiguous trial indices in {path}")
    shape = (3, len(images), *((20,) if single else ()), *data.shape[1:])
    result = np.empty(shape, dtype=np.float64)
    for c, condition in enumerate(CONDITIONS):
        subset = labels[labels.str.contains(condition)]
        stems = subset.map(lambda x: "_".join(x.split("/")[1].split("_")[:-1]))
        for j, image in enumerate(images):
            rows = stems.index[stems == image].to_numpy()
            if not rows.size or (single and rows.size != 20):
                raise ValueError(f"{name}/{condition}/{image} has {rows.size} epochs")
            result[c, j] = data[rows] if single else np.nanmean(data[rows], axis=0)
    return result


def assemble(single):
    parser = argparse.ArgumentParser(description="Build the archived single-trial array." if single
                                     else "Build the archived trial-averaged array.")
    parser.add_argument("--project_dir", required=True, type=Path)
    parser.add_argument("--epochs-dir", type=Path, help="Default: PROJECT/derivatives/preproc")
    parser.add_argument("--output-dir", type=Path, help="Default: PROJECT/preprocessed_eeg")
    parser.add_argument("--image-order", type=Path, help="Optional archived filename list in .npy format")
    if not single:
        parser.add_argument("--all-electrodes", action="store_true", help="Include all 64 scalp channels")
    args = parser.parse_args()
    all_electrodes = not single and args.all_electrodes
    subject_axis = -2 if single else -1
    subjects = SINGLE_TRIAL if single else AVERAGED
    epochs = args.epochs_dir or args.project_dir / "derivatives/preproc"
    out = args.output_dir or args.project_dir / "preprocessed_eeg"
    out.mkdir(parents=True, exist_ok=True)
    region = "all_electrodes" if all_electrodes else "occipital"
    kind = "singletrial" if single else "trialaveraged"
    dest = out / f"eeg_{region}_{kind}.npy"
    images = stimulus_order(args.project_dir, args.image_order)
    # Temporary subject arrays keep peak RAM independent of the number of participants.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        parts = []
        for sub in subjects:
            print(f"Reading sub-{sub:03d}", flush=True)
            part = Path(tmp) / f"{sub}.npy"
            np.save(part, subject_array(epochs, sub, images, single, all_electrodes))
            parts.append(np.load(part, mmap_mode="r"))
        shape = list(parts[0].shape)
        shape.insert(len(shape) + 1 + subject_axis, len(parts))
        stage = Path(tmp) / dest.name
        with stage.open("wb") as f:
            np.lib.format.write_array_header_1_0(f, {"descr": "<f8", "fortran_order": False, "shape": tuple(shape)})
            for c in range(3):
                for j in range(0, 200, 2):
                    np.stack([p[c, j:j+2] for p in parts], axis=subject_axis).tofile(f)
        os.replace(stage, dest)
    print(dest, tuple(shape))
