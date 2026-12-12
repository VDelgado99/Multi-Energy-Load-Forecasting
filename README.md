# Multi-Energy Load Forecasting Using iTransformer and Copulas

## Overview

This repository contains research code developed as part of my Erasmus Mundus Master's degree in Decentralized Smart Energy Systems (DENSYS), during my research stay at Zhejiang University, China, in 2026.

The objective of the research was to investigate whether statistical dependence modelling through copulas could improve electricity and heating demand forecasting using Transformer-based architectures.

This repository contains one of the four model implementations developed during the research, specifically the combination of iTransformer and copula-based post-processing.

## Research Context

The broader research investigated four methodological approaches:

- iTransformer with copula-based post-processing.
- iTransformer with copula-derived input features.
- Vanilla Transformer with copula-based post-processing.
- Vanilla Transformer with copula-derived input features.

Four copula families were investigated: Gaussian, Frank, Clayton and Gumbel.

The purpose was to assess whether incorporating statistical dependencies between energy variables could improve forecasting performance and to identify the limitations of these approaches.

## Dataset

The dataset consists of 8,760 hourly observations representing a synthetic energy system in Germany.

The available variables are:

| Variable | Unit |
|---|---|
| Electricity demand | kW |
| Heating demand | kW |
| Cooling demand | kW |
| Temperature | °C |
| Solar radiation | W/m² |
| Wind speed | m/s |

Electricity and heating demand were selected as the forecasting targets.

The dataset is provided in `mergedData.csv`. The file does not contain explicit timestamps, so the temporal sequence is represented using sequential hourly indices.

The synthetic nature of the dataset and its limited temporal and geographical coverage should be considered when interpreting the research findings.

## Methodology

The implemented workflow consists of:

1. Data preparation and preprocessing.
2. Chronological partitioning into training, validation and test subsets.
3. Data standardisation using training-set statistics.
4. Multivariate load forecasting using iTransformer.
5. Copula fitting and prediction correction.
6. Comparison between baseline and corrected predictions.
7. Performance evaluation and visualisation.
8. Export of predictions, evaluation metrics and experiment configurations.

The forecasting model uses the iTransformer implementation available through the NeuralForecast library, while copula-based correction is implemented separately using NumPy and SciPy.

## Repository Structure

| File | Description |
|---|---|
| `main.py` | Main experimental workflow |
| `config.py` | Model parameters and experiment configuration |
| `prepare.py` | Data preparation, transformation and partitioning |
| `transformer.py` | iTransformer training and forecasting |
| `copula.py` | Copula modelling and prediction correction |
| `metrics.py` | Forecasting performance evaluation |
| `plots.py` | Visualisation of forecasting results |
| `save_utils.py` | Experiment logging and results export |
| `mergedData.csv` | Energy dataset |
| `requirements.txt` | Python dependencies |

## Installation and Execution

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

Review the experiment parameters in `config.py` and the configuration specified in `main.py`.

Run the main script from the repository directory:

```bash
python main.py
```

The workflow is designed to generate an experiment folder containing predictions, evaluation metrics, visualisations, configuration parameters and execution logs.

## Performance Evaluation

Forecasting performance is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Symmetric Mean Absolute Percentage Error (SMAPE)
- Coefficient of Determination (R²)

These metrics are used to assess the performance of the baseline forecasting model and the impact of copula-based corrections.

## Research Findings

The broader research found that incorporating copulas does not necessarily improve forecasting accuracy.

Their effectiveness varied depending on the forecasting architecture, the energy variable, the copula family and the integration methodology.

In particular, copula-based post-processing frequently deteriorated forecasting performance when applied to an already well-performing iTransformer model.

These findings highlight the importance of evaluating additional model complexity against measurable improvements in forecasting accuracy.

## Limitations

- The dataset is synthetic and covers a single year.
- Further validation using real-world energy datasets is needed.
- Forecasting performance is sensitive to model configuration and methodological choices.
- This repository preserves an academic research implementation rather than production-ready software.
- The code has not been independently validated for reproducibility across different computing environments.

## Development

The research involved literature review, methodological design, data preparation, computational experimentation, performance evaluation and interpretation of results.

AI-assisted coding tools, including ChatGPT and DeepSeek, were used to support code implementation and debugging.

## Related Publication

Delgado Orozco, V. I., Zhu, J., Zhong, W., & Lin, X. (2026). *A Copula Post-Processing for iTransformer-Based Multi-Energy Load Forecasting.*

2026 11th International Conference on Power and Renewable Energy (ICPRE).

## Author

Vanesa Ivonne Delgado Orozco

Erasmus Mundus Master's in Decentralized Smart Energy Systems (DENSYS)

Université de Lorraine & KTH Royal Institute of Technology

Research conducted at Zhejiang University, China.
