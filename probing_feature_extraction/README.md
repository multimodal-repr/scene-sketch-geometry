# Probing Feature Extraction for Vision–Language Analysis

This repository contains a Jupyter notebook for extracting **probing features** from paired visual and textual data. The features are designed to quantify low‑level visual properties, structural properties of sketches, and linguistic properties of captions, following a multimodal probing setup.

The pipeline is primarily built around the **FS-COCO** dataset and **COCO (Stuff + Thing)** annotations.

---

## Overview

The notebook extracts features in four main groups:

### 1. Semantic Presence
- Identification of images/sketches containing specific semantic categories (e.g. *person*)
- Categories are derived from MS‑COCO Stuff and Thing annotations
- Output stored as binary indicators

### 2. Linguistic Features (Captions)
Computed from cleaned textual captions:
- Word count
- Verb count
- Noun count
- Syntactic complexity (max dependency tree depth)

### 3. Sketch Features
Computed from raw FS‑COCO sketch data:
- Stroke count (pen‑up / pen‑down transitions)
- Stroke density

### 4. Visual Features (Photos and Sketches)
Extracted using classical computer vision techniques:
- Edge density (Canny)
- Shannon entropy
- Gradient magnitude variance
- Harris corner count
- Color diversity
- Local contrast

---

## Data Requirements

The notebook expects the following directory structure:

probing_feature_extraction/
├── annotations/
│   ├── stuff_train2017.json
│   └── instances_train2017.json
├── indices.txt
├── cleaned_captions.txt

dataset/fscoco/
├── fscoco/
│   ├── images/
│   ├── raster_sketches/
│   └── raw_data/

### External Datasets   
- **COCO Stuff & Thing annotations**
- **FS‑COCO dataset** (photos, sketches, raw stroke data, text captions)

These datasets must be obtained separately and are not included.

---

## Outputs

The notebook produces:
- `fscoco_el.csv`: mapping between images and semantic categories
- `fscoco_probing_features.csv`: final probing feature table including:
  - vision features
  - language features
  - semantic presence indicators
  - stroke-based features