import argparse
import os
from pathlib import Path

parser = argparse.ArgumentParser(description="Synthesize VGG-19 conv1_1 textures with the archived optimizer.")
parser.add_argument("--project_dir", type=Path, required=True)
parser.add_argument("--input-dir", type=Path, help="Default: PROJECT/THINGS_test/original")
parser.add_argument("--output-dir", type=Path, help="Default: PROJECT/derivatives/synthesized_textures")
parser.add_argument("--device", default="cuda:0")
args = parser.parse_args()

import torch
import torch.optim as optim
import matplotlib.pyplot as plt
from torchvision.transforms.functional import normalize
from PIL import Image
from deeptextures import vgg19, gram_loss
from deeptextures.utils import set_seed, set_device, prep_img, to_pil, MEAN, STD
from tqdm import tqdm

# function for recursively locating images
def recursivelistims(path):
    """Function to load images [.jpg, .jpeg, .png] from a given path
    """
    l = []
    if os.path.isfile(path):
        return [path]
    else:
        for dirpath, dirnames, filenames in os.walk(path):
            for fname in filenames:
                if fname.lower().endswith('.jpg') or fname.lower().endswith('.jpeg') or fname.lower().endswith(
                        '.png'):
                    l.append(os.path.join(dirpath, fname))
                    #print(fname)
    return sorted(l)

# Set device and a seed
device = set_device(args.device)
seed = 0
set_seed(seed)

# Init model
model = vgg19().to(device)
img_size = 500
# n_iters = 100
n_iters = 1000 ###########################################################
# layers = ["conv1_1", "pool1", "pool2", "pool3", "pool4"]
layers = ["conv1_1"]
layers_weigths = [1e9] * len(layers)
log_every = 200


# Get image path
im_dir = args.input_dir or args.project_dir / 'THINGS_test/original'
des_dir = args.output_dir or args.project_dir / 'derivatives/synthesized_textures'
if not im_dir.is_dir():
    parser.error(f"Missing image directory: {im_dir}")
if not os.path.exists(des_dir):
    os.makedirs(des_dir)
im_list = recursivelistims(im_dir)

for im in tqdm(im_list):
    # Prepare texture data
    target = prep_img(im, img_size).to(device)
    if os.path.isfile(os.path.join(des_dir,os.path.basename(im))):
        continue
    else:

        # Init input image
        synth = torch.randint_like(target, 0, 256)
        synth = synth.div(255)
        synth = normalize(synth, MEAN, STD)
        synth.requires_grad_(True)

        # Set optimizer
        optimizer = optim.LBFGS(
            [synth],
            tolerance_grad=0.0,
            tolerance_change=0.0,
            line_search_fn="strong_wolfe",
        )

        # Get feature maps for the target texture
        target_activations = [*model(target, layers)]

        iter_ = 0
        while iter_ <= n_iters:

            def closure():
                global iter_

                optimizer.zero_grad()

                synth_activations = [*model(synth, layers)]

                assert len(synth_activations) == len(target_activations) == len(layers_weigths)
        
                # Compute loss for each activation
                losses = []
                for activations in zip(synth_activations, target_activations, layers_weigths):
                    losses.append(gram_loss(*activations).unsqueeze(0))

                total_loss = torch.cat(losses).sum()
                total_loss.backward()

                if iter_ == 0 or iter_ % log_every == 0:
                    # Print loss value
                    print(iter_, total_loss.item())

                    # # Show image
                    # plt.imshow(to_pil(synth.squeeze(0)))
                    # plt.show()

                iter_ += 1

                return total_loss

            optimizer.step(closure)

        # Save generated texture
        new_im_name = os.path.basename(im)
        to_pil(synth.squeeze()).save(os.path.join(des_dir,new_im_name))
