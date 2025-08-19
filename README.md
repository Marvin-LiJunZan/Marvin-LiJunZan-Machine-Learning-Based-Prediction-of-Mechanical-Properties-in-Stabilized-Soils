# Machine Learning-Based Prediction of Mechanical Properties in Stabilized Soils

This repository contains a comprehensive machine learning framework for predicting the unconfined compressive strength (UCS) of stabilized soils using various algorithms and feature engineering techniques.

## Project Overview

This project implements multiple machine learning models to predict the mechanical properties of stabilized soils, with a focus on unconfined compressive strength. The framework includes data preprocessing, feature engineering, model training, evaluation, and comprehensive analysis tools.

![1755563704417](image/README/1755563704417.png)

## Framework Architecture

The above diagram illustrates the comprehensive machine learning framework for predicting mechanical properties in stabilized soils. The framework consists of four main components:

### 🔄 **Data Processing Pipeline**
- **Data Collection**: Multiple datasets from various sources including geopolymer soils, concrete, and stabilized soil studies
- **Data Preprocessing**: Statistical analysis, correlation studies, and feature engineering
- **Feature Selection**: Dimensionality reduction using PCA and correlation-based filtering
- **Data Splitting**: Train/validation/test splits with proper stratification

### 🧠 **Model Development**
- **Algorithm Selection**: Implementation of 20+ machine learning algorithms
- **Hyperparameter Optimization**: Automated tuning using grid search and Bayesian optimization
- **Cross-Validation**: K-fold validation for robust performance estimation
- **Ensemble Methods**: Advanced techniques like Deep Forest and stacking

### 📊 **Model Evaluation & Analysis**
- **Performance Metrics**: R², RMSE, MAE, and custom geotechnical metrics
- **Feature Importance**: SHAP values, permutation importance, and built-in feature rankings
- **Model Interpretability**: Partial dependence plots, interaction effects, and SHAP analysis
- **Uncertainty Quantification**: Prediction intervals using bootstrap and Monte Carlo methods

### 🎯 **Prediction & Application**
- **UCS Prediction**: Primary target for unconfined compressive strength
- **Composition Optimization**: Optimal mix design recommendations
- **Sensitivity Analysis**: Understanding parameter influence on soil strength
- **Practical Guidelines**: Engineering recommendations for soil stabilization

This integrated approach ensures robust, interpretable, and practically applicable predictions for geotechnical engineering applications.

## Repository Structure

### 📁 `datasets/`

Contains the training datasets used for model development:

- `Machine Learning-Based Prediction of Mechanical Properties in Stabilized Soils.xlsx` - Main dataset
- `Application of Artificial Intelligence to Determined Unconfined.xls` - Additional training data
- `Concrete_Data.xls` - Concrete properties dataset
- `Dataset-Prediction of unconfined compressive strength of geopolymer stabilized clayey soil using Artificial.xls` - Geopolymer soil data
- `Machine learning-driven prediction of mechanical properties for 3D printed concrete.xlsx` - 3D printed concrete data
- `Prediction of Compaction and Strength Properties of Amended Soil Using Machine Learning.xlsx` - Amended soil properties
- `Prediction of unconfined compressive strength of expansive soil amended with bagasse ash and lime using artificial neural network.xlsx` - Expansive soil data

### 📁 `feature_engineering/`

Data preprocessing and feature analysis tools:

#### 📁 `Data distribution statistics/`

- `Data distribution statistics.py` - Statistical analysis and histogram generation for dataset variables
- `histograms-Machine Learning-Based Prediction of Mechanical Properties in Stabilized Soils/` - Generated histogram plots and statistical summaries

#### 📁 `correlation_analysis/`

- `correlation_analysis.py` - Correlation matrix calculation and visualization
- `correlation_analysis.ipynb` - Interactive notebook for correlation analysis
- `correlation_analysis.png` / `correlation_analysis.tiff` - Correlation heatmap visualizations

#### 📁 `dimensionality reduction/`

Principal Component Analysis (PCA) implementations with various models:

- `PCA+CatBoost.py` / `PCA+CatBoost.ipynb` - PCA with CatBoost regression
- `PCA+Deep_Forest.py` / `PCA+Deep_Forest.ipynb` - PCA with Deep Forest
- `PCA+RandomForest.py` / `PCA+RandomForest.ipynb` - PCA with Random Forest
- `PCA+XGBoost.py` / `PCA+XGBoost.ipynb` - PCA with XGBoost
- `核PCA+XGBoost.py` - Kernel PCA with XGBoost
- `data_loader.py` - Unified data loading and preprocessing utilities
- `__init__.py` - Package initialization

### 📁 `model/`

Machine learning model implementations:

#### 📁 `Final_4_models/`

Optimized implementations of the four best-performing models:

- `ann.py` / `ann_notebook.ipynb` - Artificial Neural Network with hyperparameter tuning
- `deep_forest.py` / `deep_forest_notebook_250809.ipynb` - Deep Forest (gcForest) implementation
- `random_forest.py` / `random_forest_notebook.ipynb` - Random Forest with optimization
- `xgboost.py` / `xgboost_notebook.ipynb` - XGBoost with advanced features

#### 📁 `other_models/`

Experimental and alternative model implementations:

- `SimplifiedPINN.py` - Physics-Informed Neural Network (simplified version)
- `EnhancedPINN.py` - Enhanced Physics-Informed Neural Network
- `PINN_GEP.py` - PINN with Gene Expression Programming
- `Transformer.ipynb` - Transformer architecture for regression
- `CNN.ipynb` - Convolutional Neural Network
- `LSTM.ipynb` / `GRU.ipynb` - Recurrent neural networks
- `MLP.ipynb` - Multi-Layer Perceptron
- `CatBoost.ipynb` - CatBoost gradient boosting
- `GPR.ipynb` - Gaussian Process Regression
- `svm.ipynb` - Support Vector Machine
- `Bayes Regression.ipynb` - Bayesian regression
- `Bootstrap-XGBoost.ipynb` - Bootstrap aggregated XGBoost
- `automl.ipynb` - Automated machine learning
- `extra_trees.ipynb` - Extra Trees regressor
- `gep.ipynb` - Gene Expression Programming
- `kolmogorov_arnold_network.py` - Kolmogorov-Arnold Network
- `liquid_neural_network.ipynb` - Liquid Neural Network
- `semi_parametric.ipynb` - Semi-parametric models
- `MARS.py` - Multivariate Adaptive Regression Splines
- `Akritas AKE.ipynb` - Akritas AKE method
- `__init__.py` - Package initialization

### 📁 `MODEL_TRAINED/`

Trained model artifacts and results:

#### 📁 `ANN_MODEL/`

- `best_hyperparameters.json` - Optimized hyperparameters
- `cv_results.json` - Cross-validation results
- `scaler.pkl` - Feature scaling parameters
- `ANN_prediction_scatter.tiff` - Prediction vs actual scatter plot
- `ANN_scatter_plot_data.xlsx` - Scatter plot data
- `shap_global_impact.tiff` - SHAP feature importance visualization
- `checkpoints/` - Model training checkpoints
- `tuner/` - Hyperparameter tuning results

#### 📁 `DEEP_FOREST_MODEL/`

Comprehensive Deep Forest model outputs:

- `deep_forest_model.joblib` - Trained model
- `DF_prediction_scatter.tiff` - Prediction scatter plot
- `DF_scatter_plot_data.xlsx` - Scatter plot data
- `feature_importance.csv` - Feature importance rankings
- `global_feature_importance.tiff` - Feature importance visualization
- `permutation_feature_importance.csv` / `.tiff` - Permutation-based importance
- `shap_*.tiff` - SHAP analysis visualizations (summary, dependence, interaction)
- `shap_feature_importance.csv` - SHAP-based feature rankings
- `pdp_*.tiff` - Partial Dependence Plots for individual and interaction effects
- `pdp_3d_*.tiff` - 3D partial dependence visualizations
- `combined_effects_*.tiff` - Combined effect analysis plots
- `response_surface.tiff` - Response surface visualization
- `ternary_composition_*.tiff` - Ternary composition plots
- `alkali_composition_*.tiff` - Alkali composition analysis
- `bootstrap_prediction_interval*.csv/.png` - Bootstrap prediction intervals
- `mc_prediction_interval*.csv/.tiff` - Monte Carlo prediction intervals
- `quantile_regression_interval*.csv/.tiff` - Quantile regression intervals
- `robustness_*.csv/.tiff` - Model robustness analysis
- `optimization_*.json` - Hyperparameter optimization logs
- `alkali_activator_effect_analysis/` - Detailed alkali activator effect analysis

#### 📁 `RANDOM_FOREST_MODEL/`

- `random_forest_model.joblib` - Trained Random Forest model
- `scaler.joblib` - Feature scaler
- `feature_names.joblib` - Feature name mappings
- `RF_prediction_scatter.tiff` - Prediction scatter plot
- `RF_scatter_plot_data.xlsx` - Scatter plot data

#### 📁 `XGBOOST_MODEL/`

- `xgboost_model.json` - Trained XGBoost model
- `best_params.json` - Optimized hyperparameters
- `feature_names.joblib` - Feature name mappings
- `XGBoost_prediction_scatter.tiff` - Prediction scatter plot
- `XGB_scatter_plot_data.xlsx` - Scatter plot data

## Key Features

### 🔬 **Comprehensive Model Suite**

- **Deep Forest**: Advanced ensemble method with cascade structure
- **Artificial Neural Network**: Optimized with hyperparameter tuning
- **Random Forest**: Ensemble learning with feature importance analysis
- **XGBoost**: Gradient boosting with advanced regularization
- **Physics-Informed Neural Networks**: Domain knowledge integration
- **20+ Additional Models**: Including transformers, CNNs, LSTMs, and more

### 📊 **Advanced Analytics**

- **SHAP Analysis**: Model interpretability and feature importance
- **Partial Dependence Plots**: Individual and interaction effects
- **3D Visualizations**: Multi-dimensional relationship analysis
- **Prediction Intervals**: Bootstrap, Monte Carlo, and quantile regression
- **Robustness Testing**: Gaussian noise and outlier sensitivity
- **Alkali Activator Analysis**: Specialized geotechnical insights

### 🛠 **Feature Engineering**

- **Statistical Analysis**: Comprehensive dataset characterization
- **Correlation Analysis**: Feature relationship identification
- **Dimensionality Reduction**: PCA and kernel PCA implementations
- **Data Distribution**: Histogram analysis and zero-value handling

### 📈 **Visualization Suite**

- High-quality TIFF format plots for publication
- Interactive Jupyter notebooks for exploration
- Comprehensive scatter plots with statistical metrics
- 3D surface plots and ternary diagrams
- Feature importance and SHAP visualizations

## Getting Started

### Prerequisites

```bash
pip install numpy pandas scikit-learn xgboost tensorflow keras
pip install shap matplotlib seaborn plotly
pip install deepforest joblib openpyxl
```

### Quick Start

1. **Data Loading**: Use `feature_engineering/data_loader.py` for unified data access
2. **Feature Analysis**: Run `feature_engineering/Data distribution statistics/Data distribution statistics.py`
3. **Model Training**: Execute any model in `model/Final_4_models/`
4. **Results Analysis**: Check `MODEL_TRAINED/` for comprehensive outputs

### Example Usage

```python
from feature_engineering.data_loader import DataLoader
from model.Final_4_models.deep_forest import DeepForestModel

# Load data
loader = DataLoader()
X_train, X_test, y_train, y_test = loader.load_and_split()

# Train model
model = DeepForestModel()
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)
```

## Model Performance

The four final models have been extensively validated and show excellent performance:

- **Deep Forest**: Best overall performance with comprehensive analysis
- **ANN**: Strong non-linear pattern recognition
- **Random Forest**: Robust ensemble performance
- **XGBoost**: Efficient gradient boosting

Detailed performance metrics and comparisons are available in the respective model output directories.

## Research Applications

This framework is designed for:

- **Geotechnical Engineering**: Soil stabilization optimization
- **Construction Materials**: Mechanical property prediction
- **Research**: Advanced ML methodology development
- **Industry**: Quality control and mix design optimization

## Contributing

Contributions are welcome! Please ensure:

- Code follows existing patterns and documentation standards
- New models include comprehensive evaluation and visualization
- Feature engineering maintains compatibility with existing pipeline

## License

This project is available for academic and research purposes. Please cite appropriately if used in publications.

## Contact

For questions or collaboration opportunities, please refer to the associated research publications or contact the development team.

---

*This repository represents a comprehensive machine learning framework for predicting mechanical properties in stabilized soils, combining state-of-the-art algorithms with domain-specific insights for geotechnical engineering applications.*