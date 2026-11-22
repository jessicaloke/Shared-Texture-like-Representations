import argparse
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from tqdm import tqdm

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Decode EEG image identity with the archived per-subject SVM.')
    parser.add_argument("--project_dir", type=Path, default=Path.cwd(), help="Root of the study data")
    parser.add_argument("--stratified", action="store_true",
                        help="Use the reconstructed split for the archived figure scores")
    args = parser.parse_args()
    root = args.project_dir.expanduser().resolve()
    all_data = np.load(root / "preprocessed_eeg/eeg_occipital_singletrial.npy", mmap_mode="r")
    out = root / "derivatives" / "decoding"
    out.mkdir(parents=True, exist_ok=True)

    # data shape = 3 conditions, 200 stimuli, 20 reps, 17 electrodes, 47 subjects, 154 timepoints
    num_conds = all_data.shape[0]
    num_stim = all_data.shape[1]
    num_reps = all_data.shape[2]
    num_subs = all_data.shape[4]
    num_time = all_data.shape[5]

    sub_acc = np.zeros((num_conds, num_subs,num_time))

    for c in range(num_conds):
        for s in tqdm(range(num_subs)):
            for t in tqdm(range(num_time)):

                # compile features 
                ch_data = []

                for im in range(num_stim):
                    for rep in range(num_reps):
                        ch_data.append(all_data[c,im,rep,:,s,t])

                y = np.repeat(np.arange(0,num_stim),num_reps)
                assert len(ch_data) == y.shape[0]

                # split data into train and test
                X_train, X_test, y_train, y_test = train_test_split(
                    ch_data, y, test_size=0.3, random_state=42,
                    stratify=y if args.stratified else None,
                )

                clf = make_pipeline(StandardScaler(), SVC(gamma='auto'))
                clf.fit(X_train, y_train)
                y_pred = clf.predict(X_test)

                # evaluate
                accuracy = accuracy_score(y_test, y_pred)
                sub_acc[c,s,t] = accuracy

    # save results
    filename = "decoding_sub_accs.npy" if args.stratified else "sub_accs.npy"
    np.save(out / filename, sub_acc)
