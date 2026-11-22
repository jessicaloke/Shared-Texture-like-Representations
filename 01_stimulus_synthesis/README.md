# VGG-19 texture synthesis

The script optimizes a 500-pixel texture to match the original image's first-convolution (`conv1_1`) Gram matrix. It uses seed 0, the pretrained VGG-19 weights and L-BFGS with the archived 1,000-closure setting. The study archive does not identify a historical dependency commit. The following pinned upstream version supplies the required API. [Deep Textures source and usage terms](https://github.com/trsvchn/deep-textures/tree/219e66e7c1d17dae5e28f529b3ee706138aa2a00)

## Tested Linux setup

Use a separate environment for this legacy Torchvision API. These wheels target Linux x86-64 with Python 3.8 and CUDA 11.0. Run the following commands from the release directory.

```bash
conda create -y -n texeeg-synthesis -c conda-forge python=3.8.5 numpy=1.19.5 pillow=8.1.0 matplotlib-base=3.3 tqdm typing_extensions pip
conda activate texeeg-synthesis
python -m pip install --no-index --no-deps \
  'https://download.pytorch.org/whl/cu110/torch-1.7.1%2Bcu110-cp38-cp38-linux_x86_64.whl' \
  'https://download.pytorch.org/whl/cu110/torchvision-0.8.2%2Bcu110-cp38-cp38-linux_x86_64.whl'

mkdir -p "$CONDA_PREFIX/src"
git clone https://github.com/trsvchn/deep-textures.git "$CONDA_PREFIX/src/deep-textures"
git -C "$CONDA_PREFIX/src/deep-textures" checkout --detach 219e66e7c1d17dae5e28f529b3ee706138aa2a00
export PYTHONPATH="$CONDA_PREFIX/src/deep-textures${PYTHONPATH:+:$PYTHONPATH}"
```

Torch downloads `vgg19-dcbb9e9d.pth` to its model cache on first use. Its verified SHA-256 is `dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44`.

## Run one image

```bash
study=$(mktemp -d)
tar -xzf /path/to/tex_EEG_stimuli.tar.gz -C "$study" \
  THINGS_test/original/aircraft_carrier_22s.jpg THINGS_test/texture/aircraft_carrier_22s.jpg
python 01_stimulus_synthesis/synthesize_texture_stimuli_gram_vgg19.py --project_dir "$study" --device cuda:0
```

The output is `derivatives/synthesized_textures/aircraft_carrier_22s.jpg`. For the full stimulus set, pass a data root containing the extracted `THINGS_test/original/` directory. The script processes filenames in sorted order and seeds the generator once at startup. Running one later image in isolation changes its starting noise.

## Observed comparison

On an NVIDIA A10G the one-image synthesis took 55 seconds. The weighted optimization loss fell from 86,685,168 at closure 0 to 0.05162 at closure 1,000. Both the released and rebuilt JPEGs are 500 × 500 RGB images. Their mean absolute difference was 82.52 on the 0–255 channel scale. The relative Frobenius error of each decoded JPEG's `conv1_1` Gram matrix against the source image was 1.042% for the released texture and 0.984% for the rebuild.

The script therefore recovers similar first-layer texture statistics for this example. Experiments requiring the exact displayed image should use `THINGS_test/texture/` from the stimulus archive. The cause of the pixel differences is undetermined.
