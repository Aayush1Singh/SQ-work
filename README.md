# Student Engagement Recognition

This repository contains our Computer Vision (CV) project and its subsequent extension developed during the current semester. Both implementations use the DAiSEE dataset for four-level student engagement classification.

## Repository Structure

### [cv-old-work](./cv-old-work)
Contains the original multimodal engagement classification project using EfficientNet-B0, Transformer encoders and an audio CNN.

- [CV-1(0.5).ipynb](./cv-old-work/CV-1%280.5%29.ipynb) – Original implementation with training and evaluation outputs.
- [README.md](./cv-old-work/README.md) – Architecture, implementation details and training configuration.

### [sq-new-work](./sq-new-work)
Contains the extended project, **Beyond a Single Glance: Temporal Persistence Modelling for Student Engagement Recognition**.

The revised architecture incorporates facial expressions, facial geometry, upper body context, temporal convolutions and permutation-centred temporal persistence pooling.

- [SQ.ipynb](./sq-new-work/SQ.ipynb) – Complete implementation with saved training logs, evaluation results and graphs.
- [README.md](./sq-new-work/README.md) – Architectural modifications, motivation, proposed methodology and results comparison.

## Results

| Metric | Previous CV Project | Current SQ Project |
|---|---:|---:|
| Test Accuracy | 54.32% | 57.29% |
| Correct Predictions | 969 | 1,022 |
| Misclassifications | 815 | 762 |

## Dataset

[DAiSEE Dataset on Kaggle](https://www.kaggle.com/datasets/olgaparfenova/daisee)

Both notebooks contain saved execution outputs and can be reviewed without retraining.
