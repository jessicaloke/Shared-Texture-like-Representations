# Pipeline and input availability

## Presentation and synthesis

The two stage 00 files come from `visual_processing_eeg.psyexp` and its generated Python. Both resolve the repeat-trial image path against the experiment directory. Open the Builder file in PsychoPy 2022.2.5 or run the Python script with `--project_dir` pointing to a prepared experiment folder. The archived task expects a display, keyboard, audio and a parallel trigger port configured at `0x4050`. It reads `stimuli/conditions.xlsx`, `stimuli/practice_conditions.xlsx`, `stimuli/countdown.xlsx`, image paths named in those tables and practice images. Obtain the original acquisition assets before running a session. The public image ZIPs supply the three experimental image sets.

Stage 01 adapts `TUX20_gen_textures.py`. It uses VGG-19 conv1_1 Gram loss, seed 0 and the archived L-BFGS stopping rule. With the original `deeptextures` module installed, run `python 01_stimulus_synthesis/synthesize_texture_stimuli_gram_vgg19.py --project_dir "$DATA_DIR" --device cuda:0`. The original source pointed to a Cichy image directory. Its numerical identity with the published texture-generation run is unverified. The texture images actually used are available directly in `experimental_stimuli/texture-synthesized.zip` on OSF. [Synthesis setup](../01_stimulus_synthesis/README.md)

## EEG and axes

1. Start with 55 BDF/log pairs for subject IDs 1–56 excluding 18. The dataset also lists a BDF for sub-057. The archived loop stops at 56. The behavioral trial logs are in OSF Storage, `behav/`.
2. The stage 02 preprocessing script adapts the verified `TUX20_preprocessing.py`. Reference to the mean mastoids, retain 64 scalp channels, apply the 0.1–30 Hz FIR filter, and extract events 1–3. After the archived log alignment, apply baseline correction from −0.1 to 0 seconds, resample to 256 Hz and save FIF epochs. Array building **reloads the FIFs**, matching the original storage precision.
3. The averaged builder follows the OSF `create_EEG_struct.py` and the archived averaged notebook. The single-trial builder follows `TUX20_create_EEG_struct_without_av.ipynb` and the verified on-disk subject axis. Both use the same ascending image-basename and within-image trial order.

| Product | Axes (in stored order) | Participants |
| --- | --- | --- |
| `eeg_occipital_trialaveraged.npy` | condition × image × posterior electrode × time × subject (3 × 200 × 17 × 154 × 52) | IDs 1–56, excluding 14, 18, 23, 34 |
| `eeg_all_electrodes_trialaveraged.npy` | condition × image × scalp electrode × time × subject (3 × 200 × 64 × 154 × 52) | Same 52 |
| `eeg_occipital_singletrial.npy` | condition × image × repetition × posterior electrode × subject × time (3 × 200 × 20 × 17 × 47 × 154) | Also exclude 1, 2, 3, 38, 56 |

The condition axis is texture, isolated object, natural scene. The trigger encoding is 1 = texture, 2 = scene, 3 = object. The published OSF folder contains the two averaged NPYs. The local single-trial pickle supplies the archive reference for decoding. [Array usage example](https://osf.io/afxg2/)

## Features, encoding, decoding and figures

Extract the local stimulus archive to obtain `THINGS_test/{objects,texture,original}/`, or unpack the three corresponding OSF ZIPs under `THINGS_test/`. The 200 files per condition in the local archive matched the OSF ZIPs byte-for-byte. Stage 03 expects the trained CNN checkpoints in `models/imagenet/`; unpack `model_checkpoints/imagenet.tar.gz` from the OSF Dropbox storage into the data directory. The recorded ViT specification uses torchvision’s default pretrained ViT-B/16 weights. New model fits also require the matching feature tensors. Exactly replaying a historical fold requires its original participant and image split. The archived score arrays record results over folds, while the original main fitting script draws splits without a fixed seed.

Stages 04 and 05 read the EEG products above. Figures can be regenerated directly from the archived fits and decoding arrays, independently of re-extracting features or refitting. The exact figure producers, output locations, control limitations and plot-specific assumptions are listed with the analysis sources. [Analysis sources](analysis_sources.md)

Two figure conventions require an author decision for any revised analysis. The Figure 2 and Figure 3 notebooks use bound index 1 for a variable named upper bound, while the main fitter stores the lower bound there. The archived convergence scripts also have a condition-label discrepancy. The release retains the archived computations for comparison with the published figures.
