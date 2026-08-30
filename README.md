# Aqueous Solubility Prediction with Graph Neural Networks

A molecular-machine-learning project for predicting aqueous solubility from chemical structure. It compares descriptor-based QSPR workflows with graph neural networks that learn directly from molecular graphs.

**Author:** [Sai-Vivek17](https://github.com/Sai-Vivek17)

## Project highlights

- Converts SMILES strings into molecular graphs with DeepChem and PyTorch Geometric.
- Implements graph convolutional (GCN) and graph attention (GAT) architectures for binary solubility classification.
- Trains and validates models with binary cross-entropy loss and ROC-AUC monitoring.
- Explores descriptor-based QSPR modeling with RDKit molecular descriptors and LightGBM.
- Includes exploratory analysis, hyperparameter search, model-evaluation notebooks, and result visualizations.

<p align="center">
  <img src="example%20molecules.png" width="700" alt="Example molecular structures">
</p>

<p align="center">
  <img src="params_tuning.png" width="600" alt="GCN hyperparameter-search results">
</p>

## Repository layout

```text
.
├── analytics.ipynb                        # Exploratory data analysis
├── descriptor-based-model.ipynb           # RDKit descriptor/QSPR workflow
├── hyperparameters search.ipynb           # GCN hyperparameter search
├── model training and evaluation.ipynb    # GCN/GAT training and evaluation
├── custom_dataset.py                      # SMILES-to-graph PyG dataset
├── model.py                               # GCN and GAT model definitions
├── trainer.py                             # Training, validation, and inference helper
├── utils.py                               # Metrics and visualization utilities
└── data/                                  # Included evaluation CSV
```

## Data

The notebooks use molecular records with at least `SMILES` and `isSoluble` columns. The included CSV provides an evaluation split. To reproduce training, place compatible training and test CSV files in the locations expected by the notebooks:

```text
Dataset/
└── raw/
    ├── solubility-dataset-train.csv
    └── solubility-dataset-test.csv
```

The dataset is derived from the aqueous-solubility resource described in [Scientific Data](https://doi.org/10.1038/s41597-019-0151-1). Review and comply with the source dataset’s terms before redistributing additional data.

## Installation

Python 3.10 is recommended. RDKit is most reliably installed from Conda Forge:

```bash
conda create -n solubility-gnn python=3.10
conda activate solubility-gnn
conda install -c conda-forge rdkit
pip install -r requirements.txt
```

`torch-geometric` must be compatible with your installed PyTorch and CUDA version. Consult the [PyTorch Geometric installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) if a platform-specific wheel is needed.

## Run the notebooks

```bash
jupyter lab
```

Recommended order:

1. Run `analytics.ipynb` to inspect the dataset and class distribution.
2. Run `descriptor-based-model.ipynb` to explore molecular-descriptor baselines.
3. Provide the train/test CSV files, then run `hyperparameters search.ipynb` to tune the GCN.
4. Run `model training and evaluation.ipynb` to train and evaluate GCN and GAT models.

Weights & Biases is optional and is used only by the hyperparameter-search notebook.

## Implementation notes

The graph pipeline uses `MolGraphConvFeaturizer` to turn molecular structures into node and edge features. The GCN and GAT models aggregate node embeddings with global mean pooling, then output a solubility probability. The training utility records loss and ROC-AUC for train and validation data.

The descriptor workflow provides a complementary QSPR baseline using RDKit-generated molecular features and LightGBM.

## License

Copyright 2021 Sai-Vivek17. Released under the [MIT License](LICENSE).
