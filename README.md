# SEP-Prediction

** Solar Energetic Particle Forecasting with Multi-Task Deep Learning: SEPNet **

## Overview
SEP-Prediction is an open-source framework for forecasting Solar Energetic Particle (SEP) events using multi-task neural networks. This project leverages data from solar flares, coronal mass ejections (CMEs), and solar magnetic field parameters (SHARP) to provide reliable space weather alerts. SEPNet, our proposed model, integrates LSTM and transformer architectures to capture temporal and contextual dependencies in solar activity.

## Features
- Joint prediction of SEP occurrence and solar activity
- Incorporates SHARP magnetic field parameters, flare, and CME data
- Compares deep learning models with classical machine learning baselines
- Includes complete datasets and scripts for analysis and reproducibility


## Repository Structure
- `data/` — processed datasets for model training and evaluation
- `data_nrt/` — near real-time data files
- `data_unprocessed/` — unprocessed raw data obtained from sources
- `Data-Construct.R` & `Data-Construct-nrt.R` — scripts for constructing datasets
- `Main_SEPVAL.ipynb` — main notebook for benchmarking and SEPVAL dataset experiments
- `Main_RealTime.ipynb` — notebook for real-time SEP prediction
- `Main_Stratified.ipynb` — notebook for stratified experiments
- `OtherGeneralModels_SEPVAL.ipynb` — comparison with classical ML models
- `multitask_model.py` — SEPNet deep learning architecture code

## Citation
If you use SEP-Prediction, please cite the related publication(s) (to be added).


## Contact

For questions or collaboration, contact [yuyian@umich.edu](mailto:yuyian@umich.edu).
