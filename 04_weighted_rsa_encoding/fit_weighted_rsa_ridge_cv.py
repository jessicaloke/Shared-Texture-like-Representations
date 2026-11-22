import argparse
from pathlib import Path
import numpy as np
import os
import pickle
from tqdm import tqdm
from scipy.stats import pearsonr
from statsmodels.tools import add_constant
from sklearn.metrics import r2_score
from collections import OrderedDict
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def gen_test_stim(total_stim, num_test_stim):
    # randomly selects num_test_stim stimuli
    s2 = np.sort(np.random.choice(total_stim, num_test_stim, False))
    return s2

def load(filename):
    f=open(filename, 'rb')
    file=pickle.load(f)
    return file

def get_RDM_from_feat(features):
    dict_shape = features[list(features.keys())[0]].shape
    rdm_model = np.zeros((dict_shape[0],dict_shape[0],len(features.items())))
    for i, (k,v) in enumerate(features.items()):
        # print(k, v.shape)
        if v.ndim > 2:
            v = v.reshape(v.shape[0],-1)
        if np.isnan(v).any() > 0:
            print(f'NaN found in layer_{i}')
            rdm_model[:,:,i] = np.nan
        else:
            rdm_model[:,:,i] = 1-np.corrcoef(v)

    return rdm_model

def create_train_test_feats(feats, test_stim):
    feats_test=OrderedDict()
    feats_train=OrderedDict()
    
    for i, (k,v) in enumerate(feats.items()):
        feats_test['layer_'+str(i)]=v[test_stim,:]
        feats_train['layer_'+str(i)]=np.delete(v,test_stim,axis=0)
    
    rdm_train = get_RDM_from_feat(feats_train)
    del feats_train
    X_feats_train = get_preds_from_RDM(rdm_train)
    del rdm_train
    
    rdm_test = get_RDM_from_feat(feats_test)
    del feats_test
    X_feats_test = get_preds_from_RDM(rdm_test)
    del rdm_test
    
    return X_feats_train, X_feats_test

def get_preds_from_RDM(rdm):
    '''
    This function takes in a RDM and returns a feature matrix
    The RDM is in a shape of (n_stimuli, n_stimuli, n_layers)
    '''
    # get shape of flattened upper triangle
    rdm_re = rdm[:,:,0][np.triu_indices(rdm[:,:,0].shape[0],k=1)]
    
    features = np.zeros((rdm_re.shape[0], rdm.shape[2])) # length of flattened upper triangle x number of layers
    
    for l in range(rdm.shape[2]):
        features[:,l] = rdm[:,:,l][np.triu_indices(rdm[:,:,l].shape[0],k=1)]
        
    # standardization step
    scaler = StandardScaler()
    features_s = np.zeros((features.shape))
    for l in range(features.shape[1]):
        feats_s = scaler.fit_transform(features[:,l].reshape(-1,1))
        features_s[:,l] = feats_s[:,0]
        
    return features_s

def get_part_RDM_train_test(all_part_data, test_stim, test_part):
    # gives four output
    # 1 training RDM with training stimuli x training participants
    # 2 test RDM with test stimuli x test participants
    # 3 test RDM with test stimuli x all participants
    # 4 test RDM with test stimuli x training participants

    # Axes: condition, image, electrode, time, subject.
        
    all_part_data_train = np.delete(all_part_data, test_stim, axis=1)
    all_part_data_test = all_part_data[:,test_stim,:,:,:]

    rdm_train = build_part_rdm(all_part_data_train)
    rdm_test = build_part_rdm(all_part_data_test)
    
    rdm_train_2 = np.delete(rdm_train, test_part, axis=4)
    rdm_test_2 = rdm_test[:,:,:,:,test_part]
    
    test_part_train = np.delete(rdm_test, test_part, axis=4)
    
    return rdm_train_2, rdm_test_2, rdm_test, test_part_train

def build_part_rdm(all_part_data):
    rdm_part = np.zeros((all_part_data.shape[0],all_part_data.shape[1],all_part_data.shape[1],
                         all_part_data.shape[3],all_part_data.shape[4]))
    
    for pp in range(all_part_data.shape[4]):
        for c in range(all_part_data.shape[0]):
            for t in range(all_part_data.shape[3]):
                if np.isnan(all_part_data[c,:,:,t,pp]).any() > 0:
                    print('NaN found')
                    rdm_part[c,:,:,t,pp] = np.nan
                else:
                    rdms = 1-np.corrcoef(all_part_data[c,:,:,t,pp])
                    if np.isnan(rdms).any() > 0:
                        print(f'NaN found in RDMs in participant_{pp}')
                        rdm_part[c,:,:,t,pp] = np.nan
                    else:
                        rdm_part[c,:,:,t,pp] = rdms
        
    return rdm_part

# function to extract upper triangle of RDM
def triu_vector(A):
    m = A.shape[0]
    r, c = np.triu_indices(m,1)
    return A[r,c]

def fit_RIDGE(rdm_part, feats_rdm):
    # rdm part 100 stimuli x 100 stimuli x 179 timepoints x 24 participants
    scaler=StandardScaler()
    alphas = np.logspace(-1, 5, 7)
    all_betas=np.zeros((rdm_part.shape[2], rdm_part.shape[3],feats_rdm.shape[1]))

    for pp in range(rdm_part.shape[3]):
        for t in range(rdm_part.shape[2]):
            rdm_part_2 = triu_vector(rdm_part[:,:,t,pp])
            rdm_part_2 = scaler.fit_transform(rdm_part_2.reshape(-1,1))
            # betas, resids = nnls(add_constant(feats_rdm),rdm_part_2[:,0])
            model = RidgeCV(alphas=alphas, scoring='explained_variance').fit(feats_rdm, rdm_part_2)
            betas = model.coef_
            all_betas[t,pp,:] = betas

    return np.nanmean(all_betas, axis=1)

def calc_upper_lower_bounds(all_test, train_test, rdm_test):
    up_bound = np.zeros((rdm_test.shape[0], rdm_test.shape[3], rdm_test.shape[4]))
    low_bound = np.zeros((rdm_test.shape[0], rdm_test.shape[3], rdm_test.shape[4]))

    # calculate upper and lower bounds of data
    mean_rdm_test = np.nanmean(all_test, axis=4)
    for c in range(rdm_test.shape[0]):
        for pp in range(rdm_test.shape[4]):
            for t in range(rdm_test.shape[3]):
                xx = triu_vector(mean_rdm_test[c,:,:,t])
                yy = triu_vector(rdm_test[c,:,:,t,pp])
                up_bound[c,t,pp] = pearsonr(xx,yy)[0]

    mean_rdm_train = np.nanmean(train_test, axis=4)
    for c in range(rdm_test.shape[0]):
        for pp in range(rdm_test.shape[4]):
            for t in range(rdm_test.shape[3]):
                xx = triu_vector(mean_rdm_train[c,:,:,t])
                yy = triu_vector(rdm_test[c,:,:,t,pp])
                low_bound[c,t,pp] = pearsonr(xx,yy)[0]
    return up_bound, low_bound

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Fit the archived weighted RSA ridge analysis.')
    parser.add_argument("--project_dir", type=Path, default=Path.cwd(), help="Root of the study data")
    parser.add_argument("--models", nargs="+", default=["alexnet", "untrained_alexnet"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 8, 26, 53, 87])
    parser.add_argument("--eeg-path", type=Path, help="Optional trial-averaged EEG NPY")
    parser.add_argument("--feature-root", type=Path, help="Override the model_feats directory")
    parser.add_argument("--save-root", type=Path, help="Override the model_fits output directory")
    args = parser.parse_args()
    root = args.project_dir.expanduser().resolve()
    features = args.feature_root or root / "derivatives" / "model_feats"
    all_data = np.load(args.eeg_path or root / "preprocessed_eeg/eeg_occipital_trialaveraged.npy", mmap_mode="r")
    num_conds = all_data.shape[0]
    num_stim = all_data.shape[1]
    num_elec = all_data.shape[2]
    num_time = all_data.shape[3]
    num_subs = all_data.shape[4]

    models = args.models
    seed_numbers = args.seeds

    num_test_stim = 100
    num_test_part = 15
    num_cv = 50

    for model in models:
        for seed in seed_numbers:

            print('model: ' + model, 'seed: ' + str(seed))

            all_corr_vals = np.zeros((9, num_time, num_test_part, num_cv))
            all_r2_vals = np.zeros((9, num_time, num_test_part, num_cv))
            all_bounds = np.zeros((2, 3, num_time, num_test_part, num_cv))

            for cv in tqdm(range(num_cv)):
                # randomly determine test stimuli and test participants
                test_stim = gen_test_stim(num_stim, num_test_stim)
                test_part = np.sort(np.random.choice(num_subs,num_test_part, False))

                # create training and test participants data
                rdm_train, rdm_test, rdm_test_all, test_part_train = get_part_RDM_train_test(all_data, test_stim, test_part)

                # get RDM for DNN-textures
                feats = load(features / "conv_1" / f"feats_{model}_seed_{seed}_conv_1")
                dnn_train_tex, dnn_test_tex = create_train_test_feats(feats, test_stim)

                # get RDM for objects
                feats = load(features / "obj" / f"feats_{model}_seed_{seed}_objects")
                dnn_train_obj, dnn_test_obj = create_train_test_feats(feats, test_stim)

                # get RDM for original image
                feats = load(features / "original" / f"feats_{model}_seed_{seed}_original")
                dnn_train_og, dnn_test_og = create_train_test_feats(feats, test_stim)
                del feats

                all_betas_tex = []
                all_betas_obj = []
                all_betas_og = []

                for c in range(rdm_train.shape[0]):
                    betas_tex = fit_RIDGE(rdm_train[c,:,:,:,:], dnn_train_tex)
                    betas_obj = fit_RIDGE(rdm_train[c,:,:,:,:], dnn_train_obj)
                    betas_og = fit_RIDGE(rdm_train[c,:,:,:,:], dnn_train_og)

                    all_betas_tex.append(betas_tex) # n_timepoints x n_predictors
                    all_betas_obj.append(betas_obj)
                    all_betas_og.append(betas_og)

                all_betas_tex = np.array(all_betas_tex)
                all_betas_obj = np.array(all_betas_obj)
                all_betas_og = np.array(all_betas_og)

                # cross-validate RIDGECV weights on test participants
                scaler = StandardScaler()

                for pp in tqdm(range(rdm_test.shape[4])):
                    for c in range(3):
                        for t in range(rdm_test.shape[3]):
                            rdm_test_2 = triu_vector(rdm_test[c,:,:,t,pp])
                            rdm_test_2 = scaler.fit_transform(rdm_test_2.reshape(-1,1))
                    
                            rdm_pred = np.dot(dnn_test_tex, all_betas_tex[c,t,:]) 
                            all_r2_vals[0+c,t,pp,cv] = r2_score(rdm_test_2[:,0], rdm_pred)
                            all_corr_vals[0+c,t,pp,cv] = pearsonr(rdm_test_2[:,0], rdm_pred)[0]

                            rdm_pred = np.dot(dnn_test_obj, all_betas_obj[c,t,:])         
                            all_r2_vals[3+c,t,pp,cv] = r2_score(rdm_test_2[:,0], rdm_pred)
                            all_corr_vals[3+c,t,pp,cv] = pearsonr(rdm_test_2[:,0], rdm_pred)[0]

                            rdm_pred = np.dot(dnn_test_og, all_betas_og[c,t,:])
                            all_r2_vals[6+c,t,pp,cv] = r2_score(rdm_test_2[:,0], rdm_pred)
                            all_corr_vals[6+c,t,pp,cv] = pearsonr(rdm_test_2[:,0], rdm_pred)[0]
            
                # calculate upper and lower bounds of data
                all_bounds[0,:,:,:,cv], all_bounds[1,:,:,:,cv] = calc_upper_lower_bounds(rdm_test_all, test_part_train, rdm_test) # shape = (time, pp)

            # save results
            save_dir = os.path.join(args.save_root or root / 'derivatives' / 'model_fits', model, 'seed_number-'+str(seed))
            if os.path.isdir(save_dir) == False:
                os.makedirs(save_dir)

            np.save(os.path.join(save_dir, 'r2_vals.npy'), all_r2_vals)
            np.save(os.path.join(save_dir, 'corr_vals.npy'), all_corr_vals)
            np.save(os.path.join(save_dir, 'bounds.npy'), all_bounds)
            print('Results saved')
