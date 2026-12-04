# scene-sketch-geometry

## How to install

1. Create and activate the Python virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate
```
2. Install PyTorch and Torchvision, following the instruction in https://pytorch.org/
3. Install the required packages listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```
4. Download the CLIP model:
```bash
cd internal_dim_clip/
git clone https://github.com/openai/CLIP.git
```
5. Download the CORnet model:
```bash
cd internal_dim_cornet/
git clone https://github.com/dicarlolab/CORnet.git
```
6. Download FS-COCO dataset from https://fscoco.github.io/ and place inside `dataset/fscoco/fscoco/`
### For the probing feature extraction:
7. Download COCO Stuff & Thing annotations file: `stuff_trainval2017.zip` `annotations_trainval2017.zip` from https://github.com/nightrome/cocostuff#downloads and place inside `probing_feature_extraction/annotations/`
7. Download spacy model:
```bash
python -m spacy download en_core_web_sm
```

## Data splits

For reproducibility, the indices of the data splits are provided in `dataset/fscoco/splits/`:
- `indices_1.txt`, `indices_2.txt`, `indices_3.txt`, `indices_4.txt`, `indices_5.txt` are splits of 4k data points randomly sampled from the 10k data points in FS-COCO
-  `indices_1_500.txt`, `indices_1_1000.txt`, `indices_1_2000.txt`, `indices_1_3000.txt` are the indices for the experiment with different sample sizes (500, 1000, 2000, 3000), randomly sampled from `indices_1.txt`

## How to run

### CLIP activation extraction
Run the Jupyter notebook inside `internal_dim_clip/`. Change the parameters inside the notebook to run the experiments on the different data splits.

### CORnet activation extraction
Run the Jupyter notebook inside `internal_dim_cornet/`. Change the parameters inside the notebook to run the experiments on the different data splits.

### Representational similarities
Run the Jupyter notebooks inside `activation_analysis/`.

## License

This code is provided for research purposes only. Dataset licenses remain with their original providers.