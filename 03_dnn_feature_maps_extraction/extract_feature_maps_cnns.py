"""Extract archived CNN layer features from the three THINGS image sets."""
import argparse
import os
import pickle
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from tqdm import tqdm

def _store_feats(layer, inp, output):
    _model_feats.append(np.reshape(output, (len(output), -1)).numpy())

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

def trans_new(imgfile):
    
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
    img = t(img).view(1,3,224,224)
    return img

def rename_module_names(checkpoint):
    cp2={}
    for k,v in checkpoint['state_dict'].items():
        newk=k[7:]
        cp2[newk]=v

    return cp2 # new state dict
    

def extract_features(model_name, seed_number, data_dir_im, featdir, tag, resdir, order_file):
    global _model_feats
    training = [False]
    # Weights are copied into the CPU model used in the archived forward pass.
    device = torch.device("cpu")
    print(f'{model_name} : seed number - {seed_number}')

    # set manual seed
    torch.manual_seed(seed_number)
    torch.cuda.manual_seed(seed_number)

    for train in training:
        model = models.__dict__[model_name]()

        if train:
            # remove last layer
            if 'alexnet' in model_name or 'vgg' in model_name:
                num_ftrs = model.classifier[6].in_features
                model.classifier[6] = nn.Linear(num_ftrs,5)
            else:
                num_ftrs = model.fc.in_features
                model.fc = nn.Linear(num_ftrs,5)

            checkpoint = torch.load(resdir / f'{model_name}_seed_{seed_number}_finetuned_model_best.pth.tar', map_location=device)
            model.load_state_dict(checkpoint['state_dict'])
        else:
            checkpoint = torch.load(resdir / f'{model_name}_seed_{seed_number}_model_best.pth.tar', map_location=device)
            # model.load_state_dict(checkpoint['state_dict'])
            updated_state_dict = rename_module_names(checkpoint)
            model.load_state_dict(updated_state_dict)

        model.eval()
        features = OrderedDict()

        for name, m in tqdm(model.named_modules()):
            if isinstance(m, nn.Conv2d) == True  or isinstance(m, nn.AvgPool2d) == True or isinstance(m, nn.AdaptiveAvgPool2d) == True or isinstance(m, nn.Linear) == True:
                im_order = []
                handle = m.register_forward_hook(_store_feats)

                with torch.no_grad():
                    model_feats=[]
                    imagefiles = recursivelistims(data_dir_im)

                    for image in imagefiles:
                        im_order.append(os.path.basename(image))
                        _model_feats = []
                        im = trans_new(image)
                        model(im)
                        model_feats.append(_model_feats[0])
                    np.save(order_file, im_order)
                model_feats = np.concatenate(model_feats)

                features[name] = model_feats
                handle.remove()

        if train:

            with open(featdir / f'feats_finetuned_{model_name}_seed_{seed_number}_all_conditions', 'wb') as f:
                pickle.dump(features,f, protocol=4)
        else:

            with open(featdir / f'feats_{model_name}_seed_{seed_number}_{tag}', 'wb') as f:
                pickle.dump(features,f, protocol=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Extract features with locally supplied ImageNet CNN checkpoints.')
    parser.add_argument("--project_dir", type=Path, default=Path.cwd(), help="Root of the study data")
    parser.add_argument("--models", nargs="+", default=["resnet18"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 8, 26, 53, 87])
    parser.add_argument("--texture-dir", type=Path, help="Override THINGS_test/texture (e.g. stage 01 outputs)")
    args = parser.parse_args()
    root = args.project_dir.expanduser().resolve()
    feature_root = root / "derivatives" / "model_feats"
    checkpoints = root / "models" / "imagenet"
    for directory, folder, tag in (("objects", "obj", "objects"), ("texture", "conv_1", "conv_1"),
                                   ("original", "original", "original")):
        images = root / "THINGS_test" / directory
        if directory == "texture" and args.texture_dir is not None:
            images = args.texture_dir
        if not recursivelistims(images):
            raise FileNotFoundError(f"No stimulus images in {images}")
        target = feature_root / folder
        target.mkdir(parents=True, exist_ok=True)
        for model_name in args.models:
            for seed in args.seeds:
                extract_features(model_name, seed, images, target, tag, checkpoints,
                                 feature_root / "im_list_THINGS.npy")
