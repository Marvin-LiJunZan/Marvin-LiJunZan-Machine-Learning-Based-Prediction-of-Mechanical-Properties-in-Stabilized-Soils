random forest.py
# ## Code Block 1: Import Libraries and Train Model

# %%
# Code Block 1: Import libraries and train model
import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score
from sklearn.preprocessing import RobustScaler
from skopt import BayesSearchCV
from skopt.space import Real, Integer, Categorical
import joblib
import json
import datetime
from skopt.callbacks import CheckpointSaver

# Set project path
project_root = r"C:\JunzanLi_project\Stabilized Soils"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from feature_engineering.data_loader import DataLoader

# Set matplotlib parameters
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 18
plt.rcParams['axes.labelsize'] = 22
plt.rcParams['xtick.labelsize'] = 18
plt.rcParams['ytick.labelsize'] = 18
plt.rcParams['legend.fontsize'] = 18
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# Load data using DataLoader
data_loader = DataLoader()
X, y = data_loader.load_data()
feature_names = data_loader.get_feature_names()

# Split training and test sets (30% test set)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, shuffle=True
)

# Data standardization
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Set model save path
models_dir = os.path.join(project_root, 'MODEL_TRAINED', 'RANDOM_FOREST_MODEL')
os.makedirs(models_dir, exist_ok=True)

# Define model file paths
model_save_path = os.path.join(models_dir, 'random_forest_model.joblib')
scaler_save_path = os.path.join(models_dir, 'scaler.joblib')
feature_names_path = os.path.join(models_dir, 'feature_names.joblib')

# Check if trained model exists
if os.path.exists(model_save_path):
    print("\nFound trained model, loading...")
    rf_model = joblib.load(model_save_path)
    print("Model loading completed!")
else:
    print("\nNo trained model found, starting to train new model...")
    
    # Define parameter space for Bayesian optimization
    param_space = {
        'n_estimators': Integer(50, 1000),
        'max_depth': Integer(3, 30),
        'min_samples_split': Integer(2, 20),
        'min_samples_leaf': Integer(1, 10),
        'max_features': Categorical(['sqrt', 'log2', None])
    }
    
    # Create base random forest model
    base_rf = RandomForestRegressor(random_state=42, n_jobs=-1, oob_score=True)
    
    # Bayesian optimization with 20-fold cross-validation
    optimizer = BayesSearchCV(
        base_rf,
        param_space,
        n_iter=50,
        cv=20,
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    print("\nStarting Bayesian optimization...")
    optimizer.fit(X_train_scaled, y_train)
    
    print("\nBest parameters:")
    for param, value in optimizer.best_params_.items():
        print(f"{param}: {value}")
    
    # Create final model with best parameters
    rf_model = RandomForestRegressor(**optimizer.best_params_, random_state=42, n_jobs=-1, oob_score=True)
    rf_model.fit(X_train_scaled, y_train)
    
    # Save model and related files
    joblib.dump(rf_model, model_save_path)
    joblib.dump(scaler, scaler_save_path)
    joblib.dump(feature_names, feature_names_path)
    print(f"\nModel saved to: {model_save_path}")

# %% [markdown]
# ## Code Block 2: Model Evaluation and Visualization

# %%
# Set matplotlib parameters
plt.rcParams.update({
    'text.usetex': False,
    'font.family': 'serif',
    'mathtext.fontset': 'stix',
    'axes.unicode_minus': False,
    'font.size': 30,
    'axes.labelsize': 30,
    'axes.titlesize': 30,
    'xtick.labelsize': 30,
    'ytick.labelsize': 30,
    'figure.dpi': 600,
    'savefig.dpi': 600
})
# Code Block 2: Model evaluation and visualization
def calculate_metrics(y_true, y_pred):
    """Calculate multiple evaluation metrics"""
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    rpd = np.std(y_true) / np.sqrt(mean_squared_error(y_true, y_pred))
    q75, q25 = np.percentile(y_true, [75, 25])
    iqr = q75 - q25
    rpiq = iqr / rmse
    mse = mean_squared_error(y_true, y_pred)
    evs = explained_variance_score(y_true, y_pred)
    mpe = np.mean((y_true - y_pred) / y_true) * 100
    
    return {
        'R²': r2, 'RMSE': rmse, 'MAE': mae,
        'MAPE (%)': mape, 'RPD': rpd, 'RPIQ': rpiq,
        'MSE': mse, 'EVS': evs, 'MPE (%)': mpe
    }

def plot_combined_prediction_scatter(y_train, y_train_pred, y_test, y_test_pred):
    """Plot combined prediction scatter plot for training and test sets"""
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111)
    
    y_all = np.concatenate([y_train, y_test])
    y_min, y_max = min(y_all), max(y_all)
    line_x = np.linspace(y_min*0.8, y_max*1.2, 100)
    
    ax.plot(line_x, line_x, 'k-', label='Perfect prediction', zorder=1)
    ax.plot(line_x, line_x*1.15, 'k--', label='±15% error', alpha=0.5, zorder=1)
    ax.plot(line_x, line_x*0.85, 'k--', alpha=0.5, zorder=1)
    
    ax.scatter(y_train, y_train_pred, c='#FF0000', alpha=0.6, label='Training set', s=100, zorder=2)
    ax.scatter(y_test, y_test_pred, c='#0000FF', alpha=0.6, label='Test set', s=100, zorder=2)
    
    ax.set_xlabel('Actual values (MPa)', fontsize=30)
    ax.set_ylabel('Predicted values (MPa)', fontsize=30)
    ax.set_title('Predicted vs Actual values', fontsize=30)
    
    ax.grid(True, linestyle='--', alpha=0.3, color='#cccccc')
    ax.set_facecolor('white')
    legend = ax.legend(frameon=True, fancybox=True, shadow=True, fontsize=30, loc='upper left')
    
    ax_min = min(ax.get_xlim()[0], ax.get_ylim()[0])
    ax_max = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.set_xlim(ax_min, ax_max)
    ax.set_ylim(ax_min, ax_max)
    
    plt.tight_layout()
    plt.savefig(os.path.join(models_dir, 'RF_prediction_scatter.tiff'), 
                dpi=300, format='tiff', bbox_inches='tight')
    plt.show()
    return train_metrics, test_metrics

# Prediction and evaluation
y_train_pred = rf_model.predict(X_train_scaled)
y_test_pred = rf_model.predict(X_test_scaled)

def export_scatter_data_to_excel(y_train, y_train_pred, y_test, y_test_pred):
    """Export scatter plot data to Excel file"""
    # Create DataFrame
    train_df = pd.DataFrame({
        'Actual Values (MPa)': y_train,
        'Predicted Values (MPa)': y_train_pred,
        'Dataset': 'Training'
    })
    
    test_df = pd.DataFrame({
        'Actual Values (MPa)': y_test,
        'Predicted Values (MPa)': y_test_pred,
        'Dataset': 'Test'
    })
    
    # Merge data
    combined_df = pd.concat([train_df, test_df], ignore_index=True)
    
    # Save to Excel
    excel_path = os.path.join(project_root, 'MODEL_TRAINED', 'RANDOM_FOREST_MODEL', 'RF_scatter_plot_data.xlsx')
    combined_df.to_excel(excel_path, index=False)
    print(f"\nScatter plot data exported to: {excel_path}")

# Export scatter plot data to Excel
print("\nExporting scatter plot data to Excel...")
export_scatter_data_to_excel(y_train, y_train_pred, y_test, y_test_pred)



# Calculate evaluation metrics
train_metrics = calculate_metrics(y_train, y_train_pred)
test_metrics = calculate_metrics(y_test, y_test_pred)



print("\nTraining set evaluation results:")
for metric, value in train_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nTest set evaluation results:")
for metric, value in test_metrics.items():
    print(f"{metric}: {value:.4f}")

# Plot combined prediction scatter plot
train_metrics, test_metrics = plot_combined_prediction_scatter(y_train, y_train_pred, y_test, y_test_pred)

# %% [markdown]
# ## Code Block 3: SHAP Analysis

# %%
# 代码块 3: SHAP分析
import shap
print("\n开始进行SHAP分析...")

# 计算SHAP值
print("\n计算SHAP值...")
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_train_scaled)

# 1. SHAP Summary Plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_train_scaled, feature_names=feature_names)
plt.savefig(os.path.join(models_dir, 'shap_summary.tiff'), 
            dpi=300, format='tiff', bbox_inches='tight')
plt.show()

# 2. SHAP Bar Plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_train_scaled, feature_names=feature_names, plot_type="bar")
plt.savefig(os.path.join(models_dir, 'shap_importance.tiff'), 
            dpi=300, format='tiff', bbox_inches='tight')
plt.show()

# 3. SHAP Dependence Plots
feature_importance = np.abs(shap_values).mean(0)
feature_importance_order = np.argsort(-feature_importance)

for i in range(5):
    feature_idx = feature_importance_order[i]
    plt.figure(figsize=(10, 6))
    shap.dependence_plot(
        feature_idx, 
        shap_values, 
        X_train_scaled,
        feature_names=feature_names
    )
    plt.savefig(os.path.join(models_dir, f'shap_dependence_{i+1}.tiff'), 
                dpi=300, format='tiff', bbox_inches='tight')
    plt.show()

# %% [markdown]
# ## 代码块 4: PDP分析

# %%
# 代码块 4: PDP分析
from pdpbox import pdp
print("\n开始进行PDP分析...")

# 获取特征重要性排序
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

# 1. 单变量PDP分析
print("\n进行单变量PDP分析...")
for feature in feature_importance['feature'].head():
    print(f"\n分析特征: {feature}")
    feature_idx = feature_names.index(feature)
    
    pdp_result = pdp.pdp_isolate(
        model=rf_model.predict,
        dataset=X_train_scaled,
        model_features=feature_names,
        feature=feature_idx
    )
    
    plt.figure(figsize=(10, 6))
    fig, axes = pdp.pdp_plot(
        pdp_result,
        feature_name=feature,
        center=True,
        plot_lines=True,
        frac_to_plot=100,
        plot_pts_dist=True
    )
    
    plt.suptitle(f'{feature}的局部依赖图', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(models_dir, f'pdp_single_{feature}.tiff'), 
                dpi=300, format='tiff', bbox_inches='tight')
    plt.show()

# 2. 双变量PDP分析
print("\n进行双变量PDP分析...")
top_features = feature_importance['feature'].head(3).tolist()
for i in range(len(top_features)):
    for j in range(i + 1, len(top_features)):
        feature1, feature2 = top_features[i], top_features[j]
        print(f"\n分析特征对: {feature1} - {feature2}")
        
        feature1_idx = feature_names.index(feature1)
        feature2_idx = feature_names.index(feature2)
        
        inter_result = pdp.pdp_interact(
            model=rf_model.predict,
            dataset=X_train_scaled,
            model_features=feature_names,
            features=[feature1_idx, feature2_idx]
        )
        
        plt.figure(figsize=(12, 8))
        fig, axes = pdp.pdp_interact_plot(
            pdp_interact_out=inter_result,
            feature_names=[feature1, feature2],
            plot_type='contour',
            x_quantile=True,
            plot_pdp=True
        )
        
        plt.suptitle(f'{feature1} 和 {feature2} 的交互依赖图', fontsize=14)
        plt.tight_layout()
        plt.savefig(os.path.join(models_dir, f'pdp_interaction_{feature1}_{feature2}.tiff'), 
                    dpi=300, format='tiff', bbox_inches='tight')
        plt.show()


