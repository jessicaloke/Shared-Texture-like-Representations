# Texture EEG analysis code

Code for *Shared texture-like representations underlie deep neural network alignment with human visual processing* (Loke et al., 2026). The study compares responses to 200 natural images, their isolated objects and synthesized textures. The numbered directories follow the experiment from stimulus presentation to published figures. [Paper](https://doi.org/10.1016/j.cub.2026.08.008) · [Study data on OSF](https://osf.io/afxg2/)

| Stage | Directory | Inputs |
| --- | --- | --- |
| Experimental paradigm | [00](00_experimental_paradigm/) | PsychoPy 2022.2.5 |
| Texture synthesis | [01](01_stimulus_synthesis/) | Original images and a compatible `deeptextures` implementation |
| EEG preprocessing | [02](02_eeg_preprocessing/) | Raw BDFs, behavioral logs and original images |
| DNN feature maps | [03](03_dnn_feature_maps_extraction/) | Stimulus images and trained checkpoints |
| Weighted RSA encoding | [04](04_weighted_rsa_encoding/) | Trial-averaged EEG and layer features |
| Image decoding | [05](05_eeg_image_decoding/) | Single-trial EEG |
| Figures | [06](06_plotting/) | Model fits from stage 04 and decoding scores from stage 05 |

All inputs are on [OSF](https://osf.io/afxg2/). Commands take `--project_dir`, the **data** directory, which may live outside the code checkout.

## Rebuild the EEG arrays

Place the BDFs (Dropbox storage, `raw_eeg/`) in `raw_eeg/`, the behavioral logs (OSF Storage, `behav/`) in `behav/` and `experimental_stimuli/original-natural.zip` in `experimental_stimuli/`.

```bash
conda env create -f environment.yml
conda activate texeeg-analysis
DATA_DIR=/path/to/study-data
python 02_eeg_preprocessing/preprocess_raw_eeg_mne.py --project_dir "$DATA_DIR"
python 02_eeg_preprocessing/create_trialaveraged_eeg_arrays.py --project_dir "$DATA_DIR"
python 02_eeg_preprocessing/create_trialaveraged_eeg_arrays.py --project_dir "$DATA_DIR" --all-electrodes
python 02_eeg_preprocessing/create_singletrial_eeg_array.py --project_dir "$DATA_DIR"
```

Epochs go to `derivatives/preproc/` and arrays to `preprocessed_eeg/`. This reproduces both published trial-averaged arrays within 0.37 pV.

## Reproduce the model results

Unpack `model_checkpoints/imagenet.tar.gz` (OSF Dropbox storage, 8.79 GB; 20 CNNs) into the data directory, and the three image ZIPs from `experimental_stimuli/` into `THINGS_test/{original,objects,texture}/`. ViT-B/16 uses torchvision's pretrained weights.

```bash
tar -xzf imagenet.tar.gz -C "$DATA_DIR"
python 03_dnn_feature_maps_extraction/extract_feature_maps_cnns.py --project_dir "$DATA_DIR" \
    --models alexnet resnet18 resnet50 vgg16
python 03_dnn_feature_maps_extraction/extract_feature_maps_vit_b_16.py --project_dir "$DATA_DIR"
python 04_weighted_rsa_encoding/fit_weighted_rsa_ridge_cv.py --project_dir "$DATA_DIR" \
    --models alexnet resnet18 resnet50 vgg16 vit_b_16
python 05_eeg_image_decoding/decode_images_svm_eeg.py --project_dir "$DATA_DIR" --stratified
```

Outputs go to `derivatives/`. Before running the Figure 2–4 notebooks, link `derivatives/model_fits/` and `derivatives/decoding/decoding_sub_accs.npy` into the data directory. A full run takes many CPU hours, tens of GB of RAM and several hundred GB of disk.

The cross-validation folds are drawn without a fixed seed, so refitted AUCs match the published ones within fold-sampling noise (r = 0.991–0.998 per architecture) rather than exactly; the Figure 2 and 3 statistical conclusions are unchanged. Features depend slightly on the JPEG decoder (layer distance matrices r ≥ 0.9995). Decoding with `--stratified` reproduces the Figure 4 and S4 scores exactly.

## Trial labels

The archived trigger alignment assigned 55 events to the wrong image (sub-001: 1, sub-002: 50, sub-038: 4). Stage 02 keeps these assignments so that it reproduces the published arrays. Relabelling them from the recorded presentation times changed any posterior image average by at most 0.17 µV and ViT-B/16 alignment AUCs by at most 0.078%, with every condition ordering unchanged. These participants are not in the decoding cohort.

[Pipeline details](docs/pipeline.md) · [Analysis sources](docs/analysis_sources.md)

## License

This code is released under the [Creative Commons Attribution-NonCommercial 4.0 International](LICENSE.md) license.
