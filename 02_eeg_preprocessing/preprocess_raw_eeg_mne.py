"""Reproduce the archived BDF preprocessing, including its trial-label assignments."""
import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from eeg_arrays import PREPROCESSED


def make_epochs(name, raw_dir, behav_dir, epoch_path):
    raw = mne.io.read_raw_bdf(raw_dir / f"{name}.bdf", preload=True,
                              exclude=["left", "right", "above", "below", "EXG7", "EXG8"])
    raw.rename_channels({"left-ref": "M1", "right-ref": "M2"})
    raw.set_eeg_reference(["M1", "M2"])
    raw.set_montage(mne.channels.make_standard_montage("standard_1005"))
    events = mne.pick_events(mne.find_events(raw, min_duration=5e-4, initial_event=False),
                             include=[1, 2, 3])
    # After event extraction, only the first 64 scalp channels enter the filter.
    raw.pick_channels(raw.ch_names[:64])
    raw.filter(l_freq=0.1, h_freq=30.0)

    frame = pd.read_csv(behav_dir / f"{name}.csv")
    frame.dropna(subset=["image_this_trial"], inplace=True)
    frame = frame[~frame.image_this_trial.str.contains("practice", case=False, na=False)]
    frame = frame[~frame.trial_type.str.contains("catch", case=False, na=False)]
    frame.reset_index(drop=True, inplace=True)
    if len(frame) != 12000:
        raise ValueError(f"Expected 12000 behavioral trials, found {len(frame)}")
    labels = frame.condition.values
    for i, trigger in enumerate(events[:, 2]):
        if labels[i] != trigger:
            # Retain the archived mix of DataFrame label and NumPy positional deletion.
            print("Mismatched row:", i, flush=True)
            frame.drop(i, inplace=True)
            labels = np.delete(labels, i)
    if len(frame) != len(events):
        raise ValueError(f"{len(frame)} metadata rows for {len(events)} condition triggers")
    metadata = frame[["image_this_trial", "trial_type", "accuracy", "beep_onset",
                      "participant", "condition"]]
    epochs = mne.Epochs(raw, events, tmin=-0.1, tmax=0.5, proj=False, baseline=(-0.1, 0),
                        metadata=metadata, preload=True, reject=None)
    del raw
    epochs.resample(256, npad="auto")
    epochs.save(epoch_path, overwrite=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, help="Default: PROJECT/raw_eeg")
    parser.add_argument("--behav-dir", type=Path, help="Default: PROJECT/behav")
    parser.add_argument("--output-dir", type=Path, help="Default: PROJECT/derivatives/preproc")
    parser.add_argument("--subject", type=int, choices=PREPROCESSED, help="Process one participant")
    args = parser.parse_args()
    out = args.output_dir or args.project_dir / "derivatives/preproc"
    out.mkdir(parents=True, exist_ok=True)
    for subject in ([args.subject] if args.subject else PREPROCESSED):
        name = f"sub-{subject:03d}"
        make_epochs(name, args.raw_dir or args.project_dir / "raw_eeg",
                    args.behav_dir or args.project_dir / "behav", out / f"{name}_01hp_050723-epo.fif")
