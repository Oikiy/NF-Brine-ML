# NF-Brine Paper Workspace

This workspace contains the analysis and modeling code used for the NF-Brine paper. The project focuses on nanofiltration membrane inverse design, surrogate model training, and recipe optimization for candidate membrane formulations.

## Quick start

1. Create a Python environment and install the dependencies listed in `requirements.txt`.
2. Open the notebooks from the `12th_batch/` folder so relative paths resolve correctly.
3. Run `EDA_lit_vpaper.ipynb` first, then `Model_training_ETR_vpaper_SHAP.ipynb`, and finally `Recipe_generator/vpaper/Inverse_design_optimal_vpaper.ipynb`.

## What is in this folder

- `EDA_lit_vpaper.ipynb` for literature-driven exploration and feature review.
- `Model_training_ETR_vpaper_SHAP.ipynb` for training Extra Trees surrogate models and inspecting feature importance with SHAP.
- `Recipe_generator/vpaper/Inverse_design_optimal_vpaper.ipynb` for inverse design and Bayesian optimization of membrane recipes.
- `utl_Data_preprocess.py`, `utl_feateng.py`, `utl_Model.py`, and `utl_data_aug_full_symmetry_salt.py` for reusable preprocessing, feature engineering, modeling, and augmentation utilities.
- `Input/` for source data and intermediate inputs.
- `saved_models_lit/` for trained models, selected features, OOF predictions, and optimization outputs.

## Workflow overview

1. Prepare and inspect the input data.
2. Engineer features and train surrogate models for the membrane property targets.
3. Evaluate model performance and interpret the learned relationships.
4. Use the pretrained surrogates in the inverse design notebook to search for promising membrane recipes.
5. Save optimization summaries, candidate trials, and downstream artifacts in `saved_models_lit/`.

## Expected outputs

The repository stores trained model artifacts and optimization results alongside the notebooks so the paper workflow can be reproduced or extended without retraining everything from scratch.

## Reproducibility notes

- The notebooks resolve the project root from the workspace tree rather than relying on an absolute local path.
- Data files are expected under `Input/`, and generated artifacts are written under `saved_models_lit/`.
- If you move the notebooks outside this folder structure, update the path resolution cell before running them.

## Data availabilty 
- Data will be made available upon reasonable request.
