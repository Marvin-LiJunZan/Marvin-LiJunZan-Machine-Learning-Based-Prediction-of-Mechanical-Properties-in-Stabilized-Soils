xgboost.py
# # Code Block 1: Import necessary libraries and initialization settings

# %%
# Code Block 1: Import necessary libraries and train model
import sys
import os
import json  # Add this line
# Set project path
project_root = r"C:\JunzanLi_project\Stabilized Soils"
if project_root not in sys.path:
    sys.path.insert(0, project_root)
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score
import xgboost as xgb
import optuna
from feature_engineering.data_loader import DataLoader
import matplotlib.pyplot as plt



# Set matplotlib parameters
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 18
plt.rcParams['axes.labelsize'] = 30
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
train_X, test_X, train_y, test_y = train_test_split(X, y, test_size=0.3, random_state=42)

def objective(trial, train_X, train_y):
    params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'tree_method': 'hist',
        'max_depth': trial.suggest_int('max_depth', 2, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.001, 1, log=True),
        'subsample': trial.suggest_float('subsample', 0.8, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.8, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 5, 15),
        'gamma': trial.suggest_float('gamma', 0.5, 2.0),
        'alpha': trial.suggest_float('alpha', 0.5, 2.0),
        'lambda': trial.suggest_float('lambda', 2.0, 8.0),
        'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.8, 1.0),
        'colsample_bynode': trial.suggest_float('colsample_bynode', 0.8, 1.0),
        'random_state': 42,
        'device': 'cuda'
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []

    for train_idx, val_idx in kf.split(train_X):
        X_train_fold = train_X[train_idx]
        y_train_fold = train_y[train_idx]
        X_val_fold = train_X[val_idx]
        y_val_fold = train_y[val_idx]

        dtrain_fold = xgb.DMatrix(X_train_fold, label=y_train_fold)
        dval_fold = xgb.DMatrix(X_val_fold, label=y_val_fold)

        model = xgb.train(
            params,
            dtrain_fold,
            num_boost_round=300,
            early_stopping_rounds=50,
            evals=[(dtrain_fold, "train"), (dval_fold, "valid")],
            verbose_eval=False
        )

        y_pred = model.predict(dval_fold)
        fold_rmse = np.sqrt(mean_squared_error(y_val_fold, y_pred))
        cv_scores.append(fold_rmse)

    return np.mean(cv_scores)

# Set model save path
models_dir = os.path.join(project_root, 'MODEL_TRAINED', 'XGBOOST_MODEL')
os.makedirs(models_dir, exist_ok=True)

# Define model file paths
model_save_path = os.path.join(models_dir, 'xgboost_model.json')
feature_names_path = os.path.join(models_dir, 'feature_names.joblib')

# Check if trained model exists
if os.path.exists(model_save_path):
    print("\nFound trained model, loading...")
    xgb_model = xgb.Booster()
    xgb_model.load_model(model_save_path)
    print("Model loading completed!")
else:
    print("\nNo trained model found, starting to train new model...")
    
    # Create optimization study
    study = optuna.create_study(direction="minimize")
    study.optimize(lambda trial: objective(trial, train_X, train_y), n_trials=100)

    # Train final model with best parameters
    best_params = study.best_params
    best_params.update({
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'tree_method': 'hist',
        'device': 'cuda',
        'random_state': 42
    })

    # Create final training data
    dtrain = xgb.DMatrix(train_X, label=train_y)
    dtest = xgb.DMatrix(test_X)

    # Train final model
    xgb_model = xgb.train(best_params, dtrain, num_boost_round=300)
    
    # Save model and feature names
    xgb_model.save_model(model_save_path)
    import joblib
    joblib.dump(feature_names, feature_names_path)
    
    # Save best parameters
    best_params_path = os.path.join(models_dir, 'best_params.json')
    with open(best_params_path, 'w') as f:
        json.dump(best_params, f, indent=4)
    print(f"\nModel saved to: {model_save_path}")
    print(f"Best parameters saved to: {best_params_path}")

# %% [markdown]
# # Code Block 2: Model Evaluation and Visualization

# %%
## Set matplotlib parameters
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
# 
# 
# 
# 2: Model evaluation and visualization
import json  # Add this line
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
    plt.savefig(os.path.join(models_dir, 'XGBoost_prediction_scatter.tiff'), 
                dpi=300, format='tiff', bbox_inches='tight')
    plt.show()

# Print hyperparameter search range and optimal values
print("\nXGBoost hyperparameter optimization results:")
print("=" * 80)
print(f"{'Parameter':<20} {'Search Range':<30} {'Optimal Value':<15}")
print("-" * 80)

# Define parameter ranges
param_ranges = {
    'max_depth': '[2: 10]',
    'learning_rate': '[0.001: 1.0] (log scale)',
    'subsample': '[0.8: 1.0]',
    'colsample_bytree': '[0.8: 1.0]',
    'min_child_weight': '[5: 15]',
    'gamma': '[0.5: 2.0]',
    'alpha': '[0.5: 2.0]',
    'lambda': '[2.0: 8.0]',
    'colsample_bylevel': '[0.8: 1.0]',
    'colsample_bynode': '[0.8: 1.0]'
}

# Read saved optimal parameters
best_params_path = os.path.join(models_dir, 'best_params.json')
if os.path.exists(best_params_path):
    with open(best_params_path, 'r') as f:
        best_params = json.load(f)
else:
    best_params = {}

# Display parameter table
for param, range_val in param_ranges.items():
    value = best_params.get(param, 'N/A')
    if isinstance(value, float):
        value = f"{value:.6f}"
    print(f"{param:<20} {range_val:<30} {value:<15}")
print("=" * 80)

# Prediction
dtrain = xgb.DMatrix(train_X)
dtest = xgb.DMatrix(test_X)
y_train_pred = xgb_model.predict(dtrain)
y_test_pred = xgb_model.predict(dtest)

# Calculate and print evaluation metrics
train_metrics = calculate_metrics(train_y, y_train_pred)
test_metrics = calculate_metrics(test_y, y_test_pred)


print("\nTraining set evaluation results:")
print("-" * 40)
for metric, value in train_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nTest set evaluation results:")
print("-" * 40)
for metric, value in test_metrics.items():
    print(f"{metric}: {value:.4f}")

# Plot prediction scatter plot
plot_combined_prediction_scatter(train_y, y_train_pred, test_y, y_test_pred)

def export_scatter_data_to_excel(train_y, y_train_pred, test_y, y_test_pred):
    """Export scatter plot data to Excel file"""
    # Create DataFrame
    train_df = pd.DataFrame({
        'Actual Values (MPa)': train_y,
        'Predicted Values (MPa)': y_train_pred,
        'Dataset': 'Training'
    })
    
    test_df = pd.DataFrame({
        'Actual Values (MPa)': test_y,
        'Predicted Values (MPa)': y_test_pred,
        'Dataset': 'Test'
    })
    
    # Merge data
    combined_df = pd.concat([train_df, test_df], ignore_index=True)
    
    # Save to Excel
    excel_path = os.path.join(project_root, 'MODEL_TRAINED', 'XGBOOST_MODEL', 'XGB_scatter_plot_data.xlsx')
    combined_df.to_excel(excel_path, index=False)
    print(f"\nScatter plot data exported to: {excel_path}")

# Export scatter plot data to Excel
print("\nExporting scatter plot data to Excel...")
export_scatter_data_to_excel(train_y, y_train_pred, test_y, y_test_pred)

# %% [markdown]
# # 代码块 3：SHAP分析

# %%
# 代码块 3: SHAP分析
import shap
print("\n开始进行SHAP分析...")

# 计算SHAP值
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(train_X)

# 1. SHAP Summary Plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, train_X, feature_names=feature_names)
plt.savefig(os.path.join(models_dir, 'shap_summary.tiff'), 
            dpi=300, format='tiff', bbox_inches='tight')
plt.show()

# 2. SHAP Bar Plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, train_X, feature_names=feature_names, plot_type="bar")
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
        train_X,
        feature_names=feature_names
    )
    plt.savefig(os.path.join(models_dir, f'shap_dependence_{i+1}.tiff'), 
                dpi=300, format='tiff', bbox_inches='tight')
    plt.show()

# %% [markdown]
# # 代码块4 PDP分析

# %%
# 代码块 4: PDP分析
from pdpbox import pdp
print("\n开始进行PDP分析...")

# 创建一个预测函数包装器
def model_predict(X):
    dmatrix = xgb.DMatrix(X)
    return xgb_model.predict(dmatrix)

# 获取特征重要性排序
importance_dict = xgb_model.get_score(importance_type='gain')
feature_importance = []
for feature in feature_names:
    importance = importance_dict.get(feature, 0)
    feature_importance.append({'feature': feature, 'importance': importance})
feature_importance = pd.DataFrame(feature_importance).sort_values('importance', ascending=False)

# 1. 单变量PDP分析
print("\n进行单变量PDP分析...")
for feature in feature_importance['feature'].head():
    print(f"\n分析特征: {feature}")
    feature_idx = feature_names.index(feature)
    
    pdp_result = pdp.pdp_isolate(
        model=model_predict,  # 使用包装后的预测函数
        dataset=train_X,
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
            model=model_predict,  # 使用包装后的预测函数
            dataset=train_X,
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


