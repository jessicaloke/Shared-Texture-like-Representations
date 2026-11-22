import argparse
import numpy as np
import os
import torchvision
import torch
import torch.nn as nn
import pickle
from tqdm import tqdm
from pathlib import Path
from PIL import Image
from torchvision import transforms, models
from torchvision.models.vision_transformer import vit_b_16, ViT_B_16_Weights, vit_l_16, ViT_L_16_Weights

# function for recursively locating images
def recursivelistims(path):
    """Function to load images [.jpg, .jpeg, .png] from a given path
    """
    images = []

    for dirpath, _, filenames in os.walk(path):
        for fname in filenames:
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                images.append(os.path.join(dirpath, fname))
    return sorted(images)

# function for preprocessing images
def trans_new(imgfile):
    """Load and transform an image."""
    # load image
    img = Image.open(imgfile).convert('RGB')
    
    # Preprocess image
    t = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    # Reshape
    img = t(img).unsqueeze(0) # add batch dimension
    return img

# Function to register hooks for extracting features
def register_hooks(model):
    features = {}

    # Hook function to save the output of the layer
    def save_output(feature_dict, name):
        def hook(module, input, output):
            if isinstance(output, tuple):
                output = output[0]
            if name not in feature_dict:
                feature_dict[name] = []
            feature_dict[name].append(output.cpu().numpy())
        return hook

    # Register hook for the convolutional projection layer
    model.conv_proj.register_forward_hook(save_output(features, 'conv_proj'))
    
    # Register hooks for each self-attention and feedforward layer within each encoder block
    for i, block in enumerate(model.encoder.layers):
        sa_name = f'self_attention_{i+1}'
        ff_name = f'feedforward_{i+1}'
        block.self_attention.register_forward_hook(save_output(features, sa_name))
        block.mlp.register_forward_hook(save_output(features, ff_name))
    
    return features

def extract_features(data_dir_im, featdir, seed_numbers, tag, model_name='vit_b_16'):
    for seed_number in tqdm(seed_numbers):
        print(f'seed number - {seed_number}')

        # set manual seed
        torch.manual_seed(seed_number)
        torch.cuda.manual_seed(seed_number)

        model = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
        # print(model)
        model.eval()
        
        # Register hooks to capture featurs
        features = register_hooks(model)

        with torch.no_grad():
            imagefiles = recursivelistims(data_dir_im)

            for image in tqdm(imagefiles):
                im = trans_new(image)
                _ = model(im)  # Forward pass to trigger hooks

        concatenated_features = {}

        # Process and save the extracted features
        for feature_name, feats in features.items():
            concatenated_features[feature_name] = np.concatenate(feats, axis=0)
        
        save_path = os.path.join(featdir, f'feats_{model_name}_seed_{seed_number}_{tag}')

        with open(save_path, 'wb') as f:
            pickle.dump(concatenated_features, f, protocol=4)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Extract features with the archived pretrained ViT-B/16.')
    parser.add_argument("--project_dir", type=Path, default=Path.cwd(), help="Root of the study data")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 8, 26, 53, 87])
    parser.add_argument("--texture-dir", type=Path, help="Override THINGS_test/texture (e.g. stage 01 outputs)")
    args = parser.parse_args()
    root = args.project_dir.expanduser().resolve()
    for directory, folder, tag in (("objects", "obj", "objects"), ("texture", "conv_1", "conv_1"),
                                   ("original", "original", "original")):
        images = root / "THINGS_test" / directory
        if directory == "texture" and args.texture_dir is not None:
            images = args.texture_dir
        if not recursivelistims(images):
            raise FileNotFoundError(f"No stimulus images in {images}")
        target = root / "derivatives" / "model_feats" / folder
        target.mkdir(parents=True, exist_ok=True)
        extract_features(images, target, args.seeds, tag)
