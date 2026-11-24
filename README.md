# Texture EEG analysis code

Code for *Shared texture-like representations underlie deep neural network alignment with human visual processing* (Loke et al., 2026). The study compares responses to 200 natural images, their isolated objects and synthesized textures. The numbered directories follow the experiment from stimulus presentation to published figures. [Paper](https://doi.org/10.1016/j.cub.2026.08.008) · [Study data on OSF](https://osf.io/afxg2/)

## Choose a starting point

| Goal | Start here | Inputs |
| --- | --- | --- |
| Inspect the paradigm | [00 Experimental paradigm](00_experimental_paradigm/) | PsychoPy 2022.2.5 and acquisition assets |
| Recreate texture stimuli | [01 Stimulus synthesis](01_stimulus_synthesis/) | Original images and a compatible `deeptextures` implementation |
| Rebuild EEG arrays | [02 EEG preprocessing](02_eeg_preprocessing/) | Raw BDFs, behavioral CSVs and image order |
| Extract DNN activations | [03 Feature maps](03_dnn_feature_maps_extraction/) | Ordered stimulus images and the trained checkpoints on OSF |
| Fit weighted representational similarity models | [04 Encoding](04_weighted_rsa_encoding/) | Trial-averaged EEG and layer features |
| Decode image identity | [05 Image decoding](05_eeg_image_decoding/) | Single-trial EEG or DNN features |
| Replot Figures 2–4 and S1–S5 | [06 Plotting](06_plotting/) | Saved model fits, training logs and decoding scores |

## Run the EEG workflow

Run commands from this directory. `--project_dir` points to the **data** directory, which may live outside the code checkout. From OSF, place the BDFs (Dropbox storage, `raw_eeg/`) in `raw_eeg/`, the participant logs (OSF Storage, `behav/`) in `behav/`, and the original-image ZIP in `experimental_stimuli/original-natural.zip`. The array builders also recognize the local `tex_EEG_stimuli.tar.gz`, an extracted `THINGS_test/original/`, or an explicit `--image-order` list.

```bash
conda env create -f environment.yml
conda activate texeeg-analysis
DATA_DIR=/path/to/study-data
python 02_eeg_preprocessing/preprocess_raw_eeg_mne.py --project_dir "$DATA_DIR"
python 02_eeg_preprocessing/create_trialaveraged_eeg_arrays.py --project_dir "$DATA_DIR"
python 02_eeg_preprocessing/create_trialaveraged_eeg_arrays.py --project_dir "$DATA_DIR" --all-electrodes
python 02_eeg_preprocessing/create_singletrial_eeg_array.py --project_dir "$DATA_DIR"
```

Preprocessing writes participant FIFs under `derivatives/preproc/`. Array assembly writes standard NumPy files under `preprocessed_eeg/` and uses temporary disk space for the participant slices. When comparing with OSF files already in that directory, pass `--output-dir "$DATA_DIR/derivatives/rebuilt_arrays"` to the array builders to retain both versions. For a one-participant preprocessing run, add `--subject 4`.

[Pipeline and input availability](docs/pipeline.md) · [Figure sources and commands](docs/analysis_sources.md)

## Reproduce the model results

Download `model_checkpoints/imagenet.tar.gz` from the OSF Dropbox storage (8.79 GB). It holds the 20 trained CNNs: AlexNet, ResNet-18, ResNet-50 and VGG-16, seeds 7, 8, 26, 53 and 87. ViT-B/16 uses torchvision's pretrained `ViT_B_16_Weights.DEFAULT`, which is downloaded automatically. Unpack the three image ZIPs from OSF Storage `experimental_stimuli/` under `THINGS_test/`, so that `THINGS_test/{original,objects,texture}/` each contain 200 JPEGs.

```bash
tar -xzf imagenet.tar.gz -C "$DATA_DIR"     # -> models/imagenet/{model}_seed_{seed}_model_best.pth.tar
python 03_dnn_feature_maps_extraction/extract_feature_maps_cnns.py --project_dir "$DATA_DIR" \
    --models alexnet resnet18 resnet50 vgg16
python 03_dnn_feature_maps_extraction/extract_feature_maps_vit_b_16.py --project_dir "$DATA_DIR"
python 04_weighted_rsa_encoding/fit_weighted_rsa_ridge_cv.py --project_dir "$DATA_DIR" \
    --models alexnet resnet18 resnet50 vgg16 vit_b_16
python 05_eeg_image_decoding/decode_images_svm_eeg.py --project_dir "$DATA_DIR" --stratified
```

Features go to `derivatives/model_feats/`, fits to `derivatives/model_fits/` and decoding scores to `derivatives/decoding/`. The plotting notebooks read `model_fits/` and `decoding_sub_accs.npy` in the data root, so link them there before plotting Figures 2–4. Feature extraction runs on the CPU one image at a time, and the fits reload the layer features in every fold. A full run therefore takes many CPU hours, tens of GB of RAM and several hundred GB of disk for the feature files.

**What to expect.**
- **Features.** These depend slightly on the JPEG decoder. With the default decoder in `environment.yml` (libjpeg-turbo), every layer's image-distance matrix correlates at r ≥ 0.9995 with the features used in the paper, and mean AUCs move by at most 0.3%. Decoding the JPEGs with IJG libjpeg 9e instead brings this to r ≥ 0.999999999.
- **Fits.** The fitting script draws its 50 cross-validation folds without a fixed seed, so new AUCs match the published ones within fold-sampling noise, not exactly. In a full refit from the checkpoints, the 0–500 ms AUCs correlated with the published fits at r = 0.991–0.998 for each architecture. Texture had the highest matched-condition alignment for every model and seed.
- **Statistics.** The refit gave the same Figure 2A result (Friedman χ²(2) = 37.68; texture > original and texture > object, both W = 0). Figure 2B normalized AUCs were 84.3 / 53.4 / 43.4 % (texture / object / original). For Figure 3A original-scene EEG the refit gave χ²(2) = 32.24 (published 30.48), with original > texture > object features, all significant after Bonferroni correction.
- **Decoding.** With `--stratified`, decoding reproduces the Figure 4 and S4 scores exactly.

## What the reproduction established

The archived BDF pipeline reproduced both 52-participant trial-averaged arrays within 0.37 pV across every value. The 47-participant single-trial array matched to storage precision. The archived trigger alignment reproduced 55 image assignments that differ from those inferred from presentation times. The stage 02 scripts preserve those assignments for reproducibility. In stage 05, use `--stratified` for the reconstructed Figure 4/S4 split (14 training and six test repetitions per image); the default reproduces the separately archived unstratified scores.

These trigger-alignment errors were checked to confirm that they do not affect the reported results. The 55 events (sub-001: 1, sub-002: 50, sub-038: 4) were relabelled using the recorded presentation times and the analyses were repeated. Correcting them changed any posterior image average by at most 0.17 µV and left every cohort RDM correlated at r ≥ 0.999 with the original. Refitting ViT-B/16 on both label versions changed alignment AUCs by at most 0.078%, and every condition ordering was unchanged across 50 shared cross-validation splits. The decoding results (Figures 4 and S4) are unaffected because these three participants are not in the 47-participant decoding cohort. The label-corrected refit was run for ViT-B/16.

## License

This code is released under the [Creative Commons Attribution-NonCommercial 4.0 International](LICENSE.md) license.
