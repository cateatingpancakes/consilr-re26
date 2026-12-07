# Converted from locality_metric.ipynb. Run from this directory: data paths are relative to it.


# ## Experiment 4
#
# We test the hypothesis that sentence patterns come from local patterns rather than a meaningful direction. For each direction, we will take the 10 top-activating sentences and compare each one of them against its 10 nearest neighbors and the other 9 top-activating sentences.


import numpy as np
import pandas as pd
import glob
import os
import json

# dataset names
ds_names = ['qqp', 'qnli', 'wiki', 'books']

# load embeddings for each of the 4 datasets
embeds = { name: np.load(f'../../../embeds/full/{name}_embed.npy', mmap_mode='r') 
           for name in ds_names }

# load annotated panels
panels = json.load(open('../../../panels/panels_dedup.json'))

# collect top sentences for neurons and directions here
# we already had the panel files, so we can just read those again
dirs = []

# paths of each panel file for neurons and directions
# neurons are also "directions", except they have one 1 component and all others 0
# the other random directions have all components equal to some random value
paths = (glob.glob('../../../panels/parquet/*_neur_*.parquet') + # neuron .parquets
         glob.glob('../../../panels/parquet/*_dir_*.parquet'))   # direction .parquets


for path in paths:
    # file format is "dataset_condition_index.parquet"
    dataset, condition, idx = (os.path.basename(path)
                               .replace('.parquet', '') # remove the extension
                               .split('_'))             # split by underline to get components
    
    # collect direction data
    dirs.append({'file': os.path.basename(path), 
                 'dataset': dataset, 
                 'condition': condition,
                 'idx': int(idx), # was a string from the .split(), need to convert
                 'top': pd.read_parquet(path)['id'].to_numpy()
                })


# We implement the locality metric given by the authors.


# Jaccard-like locality metric as defined by the paper
def loc(a, b):
    space = np.linspace(min(a.min(), b.min()), 
                        max(a.max(), b.max()), 
                        101)                   # binning count does matter 
    h1 = np.histogram(a, space)[0] / len(a)    # value of h1
    h2 = np.histogram(b, space)[0] / len(b)    # value of h2
    return np.sum(np.minimum(h1, h2)) / np.sum(np.maximum(h1, h2))


# mean locality per sentence
def loc_ps(nn, gram):
    # nn[i][j]   = similarity of i-th top-activating sentence with its j-th nearest neighbor
    # gram[i][j] = similarity of i-th top-activating sentence with j-th top activating sentence
    #              this is a matrix of dot products between 10 items = a Gram matrix
    return np.mean([loc(nn[k], np.delete(gram[k], k)) # delete similarity with self here
                    for k in range(10)])


from scipy.stats import mannwhitneyu

# seeded rng
rng = np.random.default_rng(1)

# construct the table here
tab = []

# go once for each dataset
for name in ds_names:
    # get the sentence embeddings for this dataset
    embed = np.array(embeds[name])

    # dirs collected top-activating sentences from all the files, across all datasets
    # we pass through each dataset in order so we filter out only the data for the current set
    ds_dirs = filter(lambda d: d['dataset'] == name, dirs)
    # for each set of top-activating sentences:
    # (be they from a neuron-direction or a random direction)
    for direction in ds_dirs:

        # index the embed variable to get embeds for top-activating sentences
        dir_embed = embed[direction['top']]
        # get sentence similarities for top sentences, shape (10, dataset size)
        ss = dir_embed @ embed.T
        # dot products between the top 10 sentences, resulting shape is (10, 10)
        gram = dir_embed @ dir_embed.T

        # if we look at a triangle of this matrix (which is symmetrical)
        # we obtain the similarity scores between pairs of top sentences
        top_pairs = gram[np.triu_indices(10, k=1)]

        # use a copy
        ss_copy = ss.copy()
        np.put_along_axis(ss_copy, direction['top'][:, None], -np.inf, axis=1)
        # find the top 10 nearest neighbors
        nn = np.sort(ss_copy, axis=1)[:, -10:]

        # also take 10 random sentences
        random = np.take_along_axis(ss, rng.choice(len(embed), (10, 10)), axis=1)
        random = random.ravel()

        meaningful = False
        # if we had annotations for the panel for this direction, it is meaningful
        if len(panels.get(direction['file'].replace('.parquet', '.csv'), [])) > 0:
            meaningful = True

        # add entry to the table
        tab.append({'dataset': name, 
                    'condition': direction['condition'], 
                    'idx': direction['idx'],
                    'meaningful': meaningful,
                    'nn': nn.ravel(),
                    'top_pairs': top_pairs, 
                    'random': random,
                    'locality': loc_ps(nn, gram)})


# result
res = pd.DataFrame(tab)
res


# Now that we have all the scores, we can compare and contrast the scores of meaningful and meaningless neurons, as identified through annotation.


tab = []

# construct table 5
for ds_name in ['all'] + ds_names:
    # for each datset, only use matching rows of the result
    # or all of them, if the dataset is "all of them"
    rows = None
    if ds_name == 'all':
        # handle separately, since it's not an actual 
        # dataset name in the collected result
        rows = res
    else:
        matching = res['dataset'] == ds_name
        rows = res[matching]

    # locality scores of meaningful (1) directions
    m1 = rows[rows['meaningful']]['locality']
    # locality scores of meaningless (0) directions
    m0 = rows[~rows['meaningful']]['locality']

    tab.append({
        'dataset':     ds_name,
        'meaningful':  m1.mean(),
        'meaningless': m0.mean(),
        'p':           mannwhitneyu(m0, m1).pvalue,
    })


# show it
df = pd.DataFrame(tab)
df.round(4)
