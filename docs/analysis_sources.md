# Analysis and figure sources

Stages 03–06 use `--project_dir` for the study data root. The plotting notebooks read `TEX_EEG_PROJECT_DIR` or the path set in their first cell. Generated files go under `derivatives/`. Stage 02 supplies the trial-averaged and single-trial NPY files in `preprocessed_eeg/`.

## Features, encoding and decoding

| Release entry point | Archived source | Inputs and output |
| --- | --- | --- |
| `extract_feature_maps_cnns.py` | `TUX20_extract_features.py` | Reads the extracted `THINGS_test/{objects,texture,original}/` images and trained CNN checkpoints in `models/imagenet/`. Writes layer-feature pickles to `derivatives/model_feats/{obj,conv_1,original}/`. |
| `extract_feature_maps_vit_b_16.py` | `TUX20_extract_features_THINGS_vit.py` | Uses the same image and output directories and Torchvision's default pretrained ViT-B/16 weights. All five archived seed labels load the same weights. |
| `fit_weighted_rsa_ridge_cv.py` | `TUX20_model_subs.py` | Reads feature pickles and `eeg_occipital_trialaveraged.npy`. Writes correlations, R² and bounds under `derivatives/model_fits/<model>/seed_number-<seed>/`. |
| `fit_weighted_rsa_objects_conv1_control.py` | `model_subs_optimized_obj_conv1.py` | Requires texture-synthesized object-only feature pickles in `derivatives/model_feats/obj_conv_1/`. Writes `derivatives/model_fits_obj_conv1/`. |
| `noise_ceiling_convergence_matched_cv.py` | `noise_ceiling_convergence_matched_corr.py` | Reads trial averages and writes the matched 0–500 ms convergence analysis, cache and plots under `derivatives/noise_ceiling/`. |
| `decode_images_svm_eeg.py` | `TUX20_decoding_subs.py` | Reads `eeg_occipital_singletrial.npy`. The archived split writes `derivatives/decoding/sub_accs.npy`. The reconstructed figure split (`--stratified`) writes `derivatives/decoding/decoding_sub_accs.npy`. |
| `decode_images_dnn_layers.py` | `decode_dnn_all_models_layers_resumable_memorysafe_persistent.py` | Reads saved layer features and writes per-layer scores, checkpoints and plots under `derivatives/decoding/dnn_all_layers/`. |

The CNN extractor defaults to ResNet-18. Select other architectures with `--models` and supply files such as `models/imagenet/resnet18_seed_7_model_best.pth.tar`. The historical CNN checkpoints and feature pickles are external inputs. Both extractors preserve sorted image order and accept `--texture-dir` to read newly synthesized images. The archived CNN forward pass runs on CPU. The release maps checkpoint tensors directly to CPU.

The ridge script defaults to AlexNet and its untrained counterpart. Use `--models alexnet resnet18 resnet50 vgg16 vit_b_16` to select the five trained architectures. Each fold holds out 100 images and 15 subjects. The main fit's random choices were unseeded. The archive contains correlations, R² and bounds with the expected layout. It also contains five AlexNet `betas.npy` files with shape `(9,154,9,20)`. Their producing code and fold membership are unresolved. Held-out IDs for the main 50-fold fits are unavailable. The object-only control metadata record its separate seeded split settings.

The archived EEG decoder pools all trials for the seeded 70/30 split. The figure variant stratifies that split by image and yields 14 training and six test repetitions per image. The historical source file for that variant is unknown. The DNN decoder is a separate analysis. Its archived VGG-16 CSV records `--cv-mode stratified_shuffle --test-size 0.2 --n-splits 10 --models vgg16 --feature-transform auto_reduce --pool-grid 1`.

## Figures

The local archive holds the assembled Figure 1 in `figures/Figure_1.pdf` and a separate `TUX20_plot_ERPs.ipynb` notebook. The numbered plotting entry points cover Figures 2–4 and S1–S5. Extract the fitted result archives at the data root before plotting. For example, extracting `model_fits.tar.gz` creates `model_fits/alexnet/seed_number-7/`. The first notebook cell exposes the input fit directory where applicable. Set `DECODING_FILE` to select a regenerated decoding array. Figures are saved in `derivatives/figures/`.

| Figure | Archived source | Additional input or identifying output |
| --- | --- | --- |
| 2 | `fig-2.ipynb` | Posterior `model_fits/`, saved `Figure_2.pdf` |
| 3 | `fig-3.ipynb` | Posterior `model_fits/`, saved `Figure_3.pdf` |
| 4 | `fig-4.ipynb` | Posterior `model_fits/` and `decoding_sub_accs.npy`, saved `Figure_4.pdf` |
| S1 | `MAC_plot_model_training_performance.ipynb` | Last validation accuracy in each `model_training_perf/*.txt` log and the archived fixed ViT accuracy of 81.072% |
| S2 | `plot_scrambled_control.py` | Extract `model_fits_scrambled_control.tar.gz`. The archived scrambled-control fitting script is unavailable. |
| S3 | `plot_model_fits_with_obj_conv1.py` | Extract the main fits and `model_fits_obj_conv1.tar.gz`. Use `--metrics corr` and the average across selected models. |
| S4 | `MAC_plot_decoding.ipynb` | Reads `decoding_sub_accs.npy` and computes SEM across its 47-subject axis |
| S5 | `fig-3_all-electrodes-overlay.ipynb` | Extract both main fits and `model_fits_all_elec.tar.gz`. The panel is `plot_figure_B_only`, with the posterior noise-ceiling band. |

The release notebooks retain the cells that generate these panels and associated Figure 2–3 statistics. Exploratory plots and scratch calculations remain in the archived notebooks. Figure 3 retains the archived `av_bounds[1]` selection. The convergence script retains its historical output labels for axes 1 and 2. Interpret the EEG axes in their verified order of texture, object-only, original.

All eight plotting entry points were run with the archived fits, training logs and figure decoding scores in an isolated study directory. All nine analysis and plotting Python entry points passed syntax and CLI checks. Small-input runs exercised both feature extractors, the object-only fitter, both EEG splits, the DNN decoder and the convergence analysis. On a small matched dataset the archived and release ridge/RDM routines and default EEG decoder returned equal arrays. The original full DNN fits have only been checked against their stored layout and plotting inputs.
