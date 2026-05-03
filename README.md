<div align="center">

# CSBrain-Lite

_CSBrain-Lite: Re-implementation of CSBrain and
Proposal Enhancement for
EEG Representation Learning_

</div>

<p align="center">
    📖 <a href="#-overview">Overview</a>
    | 🔨 <a href="#-setup">Setup</a>
    | 🚢 <a href="#-pretrain">Pretrain</a>
    | ⛵ <a href="#-finetune">Finetune</a>
</p>


## 📖 Overview

CSBrain-Lite is a **from-scratch re-implementation of CSBrain**, designed to provide a modular framework for EEG representation learning.

This work aims to:
- reproduce the core design of CSBrain in a more flexible and maintainable form  
- enable controlled experimentation on training objectives and evaluation protocols  

The implementation is built:
- from scratch for the model architecture
- on top of CBraMod for data handling and preprocessing utilities

In addition to the baseline reconstruction objective, this repository also includes a **variant with a structure-aware alignment objective**, inspired by EEGPT.

- CSBrain: https://arxiv.org/abs/2506.23075  
- CBraMod: https://github.com/wjq-learning/CBraMod  
- EEGPT: https://proceedings.neurips.cc/paper_files/paper/2024/file/4540d267eeec4e5dbd9dae9448f0b739-Paper-Conference.pdf  


## ⚠️ Motivation

Based on analysis of the paper and its public implementation, the following limitations are identified:

- **Tightly coupled implementation**  
  The original codebase lacks modular structure, with several design choices implicitly fixed or hard-coded.  
  -> This makes it difficult to isolate components or perform controlled modifications.

- **Evaluation protocol bias**  
  The use of fixed dataset splits may introduce bias in EEG settings due to strong subject dependency.  
  -> This limits the reliability of performance comparison.

- **Reconstruction-only objective**  
  Pretraining relies solely on masked reconstruction.  
  -> This enforces signal-level fidelity but does not explicitly constrain representation consistency.

## 📂 Repository Structure

```
csbrainlite/
│
├── models/
│   ├── CSBrainLite.py
│   ├── CSBrainLite_transformer.py
│   └── (specific models for downstream tasks)
│
├── datasets/
│   ├── pretraining_dataset.py
│   ├── (k-fold / dataset handlers)
│   └── ...
│
├── configs/
│   └── (dataset-specific configs)
│
├── utils/
│   ├── montage.py
│   ├── util.py
│   └── ...
│
├── finetune_evaluator.py
├── finetune_main.py
├── finetune_trainer.py
│
├── pretrain_main.py
├── pretrain_trainer.py
│
└── requirements.txt
```


### 🔹 Model, Dataset and Pretraining Design

This repository reorganizes the original CSBrain framework to explicitly address three identified limitations:  
(1) tightly coupled implementation, (2) evaluation protocol bias, and (3) reconstruction-only pretraining objective.

---

#### (1) Addressing Tightly Coupled Implementation

Core implementation:
- `models/CSBrainLite.py`
- `models/CSBrainLite_transformer.py`

The model is refactored into a modular architecture consisting of:

- `CSBrainLite` (model wrapper)  
- `CSBrainLiteEncoder` (stacked encoder)  
- `CSBrainLiteBlock` (basic processing unit)  

Each block decomposes the original CSBrain design into explicit components:

| CSBrain concept | CSBrain-Lite implementation |
|----------------|----------------------------|
| Cross-scale spatiotemporal tokenization (CST) | `TemporalMixer` + `SpatialMixer` |
| Structured sparse attention (SSA) | `InterWindowAttention` + `SparseRegionAttention` |
| Feed-forward transformation | `FeedForwardBlock` |

- `TemporalMixer` and `SpatialMixer` implement multi-scale temporal and region-aware spatial processing.  
- `InterWindowAttention` and `SparseRegionAttention` model structured dependencies along temporal and spatial axes.  

The feed-forward module supports two variants:
- standard linear FFN  
- GLU-based FFN (default), which introduces a lightweight gating mechanism for more flexible feature modulation  

Key changes:
- decoupling of architectural components  
- removal of hard-coded design choices  
- exposure of configurable parameters 

---

#### (2) Addressing Evaluation Protocol Bias

Relevant components:
- `datasets/`
- `finetune_trainer.py`

The training and evaluation pipeline is extended to support:

- subject-level data splitting (to avoid leakage)  
- k-fold cross-validation  
- unified handling of single-run and multi-fold training  

The dataset layer follows a CBraMod-style design, enabling:
- consistent preprocessing across heterogeneous EEG datasets  
- flexible channel reordering and montage handling  

---

#### (3) Addressing Reconstruction-only Objective

Relevant component:
- `pretrain_trainer.py`

Two pretraining modes are supported:

**(a) Reconstruction-only (default)**  
- masked reconstruction objective  
- consistent with the original CSBrain setting  

**(b) Alignment-enhanced (optional)**  
Enabled via:
```
--use_alignment
```

This variant introduces a structure-aware alignment objective inspired by EEGPT, using a teacher–student framework (EMA encoder).  It encourages consistency between representations of masked (student) and unmasked (teacher) inputs at both temporal and region levels.

This extension complements reconstruction by introducing representation-level constraints, while remaining compatible with the original training formulation.

## 🔨 Setup

**Step 1:** Install Python  
https://www.python.org/downloads/

**Step 2:** Install PyTorch  
https://pytorch.org/get-started/locally/

**Step 3:** Install dependencies

```
pip install -r requirements.txt
```

---

## 🚢 Pretrain

```
python pretrain_main.py
```

With alignment objective:

```
python pretrain_main.py --use_alignment
```

---

## ⛵ Finetune

```
python finetune_main.py
```