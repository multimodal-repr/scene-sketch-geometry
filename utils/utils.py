import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from dadapy import data


def plot_df(ax, df, columns, title, ylabel):
    colors = {"text": "tab:blue",
              "raster_sketch": "tab:orange",
              "images": "tab:green"}
    
    for c in columns:
        color=next(
            (value for key, value in colors.items() if c.startswith(key)),
            None  # fallback if no key matches
        )

        ax.plot(df[c].values, linestyle="--", marker="o", color=color, label=c)

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim([0, None])
    ax.grid(True)
    ax.legend(loc="best")

def load_line(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.readline().strip()

def load_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def clip_activations(activations, alphamin=0.05, alphamax=0.95):
    S, L, T, E = activations.shape # sample, layer, token, embedding

    act_flat = activations.float().view(S, L, T * E)
    qmin = act_flat.quantile(alphamin, dim=2, keepdim=True)
    qmax = act_flat.quantile(alphamax, dim=2, keepdim=True)

    clipped = act_flat.clamp(min=qmin, max=qmax).view(S, L, T, E)

    return clipped

def read_list_from_file(filename):
    with open(filename, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines()]

def write_list_to_file(filename, items):
    with open(filename, "w", encoding="utf-8") as f:
        for item in items:
            f.write(f"{item}\n")

def clean_txt_sentence(text: str) -> str:
    # Convert to lowercase
    result = text.lower()

    # Remove leading and trailing spaces
    result = result.strip()

    # Remove ending dot (if any)
    if result.endswith('.'):
        result = result[:-1]

    # Replace multiple spaces with a single space
    while '  ' in result:
        result = result.replace('  ', ' ')

    return result

def compute_dim(act, range_max_gride=None):
    # PCA
    model_PCA=PCA()
    model_PCA.fit(act)
    
    d_pca=np.sum(np.cumsum(model_PCA.explained_variance_ratio_) < 0.99)

    #
    _data = data.Data(act)
    _data.remove_identical_points()

    # twoNN
    id_twonn, _, _ = _data.compute_id_2NN()

    # gride
    if range_max_gride is None: range_max_gride=act.shape[0]-1
    
    ids_scaling_gride, _, _ = _data.return_id_scaling_gride(range_max = range_max_gride)

    diff=np.diff(ids_scaling_gride) # compute discrete derivative
    stat_point = np.where((diff[:-1] * diff[1:]) < 0)[0] # find where the derivative change sign
    if stat_point.size>0:
        id_gride=ids_scaling_gride[stat_point[0]+1]
    else: # if no stationary points, then take first element
        id_gride=ids_scaling_gride[0]
    
    # UNSTABLE solution to find stationary points at extrema:
    #else: # if no stationary points, then check if derivative is lower at index 0 or -1
        #id_gride=ids_scaling_gride[0] if np.abs(diff[0])<=np.abs(diff[-1]) else ids_scaling_gride[-1]
        
    return d_pca, id_twonn, id_gride, ids_scaling_gride
