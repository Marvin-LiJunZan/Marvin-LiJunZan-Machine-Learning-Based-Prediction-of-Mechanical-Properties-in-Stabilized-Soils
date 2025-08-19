deep_forest.py# %% [markdown]
# # Code Block 1: Model Training and Saving

# %%
# 代码块 1: 导入必要的库和初始化设置 
import sys 
import os 

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
# 设置项目路径并确保它在Python路径中 
project_root = r"C:\JunzanLi_project\Stabilized Soils" 
if project_root not in sys.path:  
    sys.path.insert(0, project_root)
    print(f"Added {project_root} to Python path") 
 
# 导入所需的库 
import numpy as np 
import pandas as pd 
from sklearn.model_selection  import train_test_split, KFold 
from sklearn.preprocessing  import StandardScaler 
from sklearn.metrics  import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score 
from sklearn.ensemble  import RandomForestRegressor, GradientBoostingRegressor 
from sklearn.base  import BaseEstimator, RegressorMixin 
from feature_engineering.data_loader  import DataLoader 
from bayes_opt import BayesianOptimization 
from bayes_opt.logger  import JSONLogger 
from bayes_opt.event  import Events 
import matplotlib.pyplot  as plt 
import matplotlib as mpl
import shap 
from pdpbox import pdp 
 
# Set matplotlib parameters 
plt.rcParams['font.family']  = 'Times New Roman' 
plt.rcParams['font.size']  = 18 
plt.rcParams['axes.labelsize']  = 22 
plt.rcParams['xtick.labelsize']  = 18 
plt.rcParams['ytick.labelsize']  = 18 
plt.rcParams['legend.fontsize']  = 18 
plt.rcParams['figure.dpi']  = 300 
plt.rcParams['savefig.dpi']  = 300 
 
# 代码块 2: 定义深度森林模型类和评估函数 
class DeepForestRegression(BaseEstimator, RegressorMixin): 
    def __init__(self, n_estimators=100, max_depth=10, min_samples_split=5, min_samples_leaf=3, n_layers=2, n_jobs=-1): 
        self.n_estimators = n_estimators 
        self.max_depth  = max_depth 
        self.min_samples_split  = min_samples_split 
        self.min_samples_leaf  = min_samples_leaf 
        self.n_layers = n_layers 
        self.n_jobs = n_jobs 
        self.models  = [] 
        self.x_scaler = StandardScaler() 
        self.y_scaler = StandardScaler() 
        self.best_params  = None 
 
    def fit(self, X, y, n_layers=None): 
        if n_layers is None: 
            n_layers = self.n_layers 
             
        X_scaled = self.x_scaler.fit_transform(X)  
        y_scaled = self.y_scaler.fit_transform(y.reshape(-1,  1)).ravel() 
 
        self.models  = [] 
        for i in range(n_layers): 
            rf = RandomForestRegressor( 
                n_estimators=self.n_estimators, 
                max_depth=self.max_depth,  
                min_samples_split=self.min_samples_split,  
                min_samples_leaf=self.min_samples_leaf,  
                random_state=42 + i, 
                max_features='sqrt', 
                n_jobs=self.n_jobs, 
                oob_score=True 
            ) 
            self.models.append(rf)  
 
        X_current = X_scaled 
        for i, model in enumerate(self.models):  
            if i > 0: 
                prev_pred = self.models[i-1].predict(X_current)  
                if X_current.shape[1]  < 20: 
                    X_current = np.column_stack((X_current,  prev_pred)) 
                else: 
                    feature_importance = self.models[i-1].feature_importances_  
                    important_features = np.argsort(feature_importance)[-10:]  
                    X_current = X_current[:, important_features] 
                    X_current = np.column_stack((X_current,  prev_pred)) 
            
            model.fit(X_current,  y_scaled) 
            if hasattr(model, 'oob_score_'): 
                print(f"Layer {i+1} OOB R² score: {model.oob_score_:.4f}")  
 
    def predict(self, X): 
        X_scaled = self.x_scaler.transform(X)  
         
        X_current = X_scaled 
        for i, model in enumerate(self.models):  
            if i > 0: 
                prev_pred = self.models[i-1].predict(X_current)  
                if X_current.shape[1]  < 20: 
                    X_current = np.column_stack((X_current,  prev_pred)) 
                else: 
                    feature_importance = self.models[i-1].feature_importances_  
                    important_features = np.argsort(feature_importance)[-10:]  
                    X_current = X_current[:, important_features] 
                    X_current = np.column_stack((X_current,  prev_pred)) 
            
            if i == len(self.models)  - 1: 
                y_pred_scaled = model.predict(X_current)  
                y_pred = self.y_scaler.inverse_transform(y_pred_scaled.reshape(-1,  1)) 
                return y_pred.ravel()  

    def build_last_layer_input(self, X):
        """Construct input features for the last layer random forest (without retraining)."""
        X_scaled = self.x_scaler.transform(X)
        X_current = X_scaled
        for i, _ in enumerate(self.models):
            # 必须在最后一层之前也执行一次“使用上一层预测追加/筛选”的步骤，
            # 否则最后一层看到的特征维度会少一列
            if i > 0:
                prev_pred = self.models[i-1].predict(X_current)
                if X_current.shape[1] < 20:
                    X_current = np.column_stack((X_current, prev_pred))
                else:
                    feature_importance = self.models[i-1].feature_importances_
                    important_features = np.argsort(feature_importance)[-10:]
                    X_current = X_current[:, important_features]
                    X_current = np.column_stack((X_current, prev_pred))
        return X_current

    def predict_intervals_from_trained(self, X, quantiles=(0.1, 0.5, 0.9), quantile_tree_cap=200, random_state=42):
        """
        Use trained model (tree ensemble of the last layer RF) to calculate empirical quantile intervals and mean/std.
        No retraining is performed.
        Returns dict: {'mean','std','q10','q50','q90'}
        """
        X_last = self.build_last_layer_input(X)
        last_rf = self.models[-1]
        n_trees = len(last_rf.estimators_)

        # Streaming mean/variance to avoid stacking large matrices
        mean_scaled = None
        M2 = None
        count = 0
        for est in last_rf.estimators_:
            pred = est.predict(X_last)
            count += 1
            if mean_scaled is None:
                mean_scaled = pred.astype(np.float64)
                M2 = np.zeros_like(mean_scaled, dtype=np.float64)
            else:
                delta = pred - mean_scaled
                mean_scaled += delta / count
                M2 += delta * (pred - mean_scaled)
        std_scaled = np.sqrt(M2 / max(1, count - 1))

        # Sample partial trees for quantile estimation to reduce memory
        rs = np.random.RandomState(random_state)
        k = min(quantile_tree_cap, n_trees)
        if k < n_trees:
            sel = rs.choice(n_trees, size=k, replace=False)
        else:
            sel = np.arange(n_trees)
        sample_mat = np.vstack([last_rf.estimators_[i].predict(X_last).astype(np.float32) for i in sel])
        qs_scaled = [np.quantile(sample_mat, q, axis=0) for q in quantiles]

        # Inverse standardization
        def inv(v):
            return self.y_scaler.inverse_transform(v.reshape(-1, 1)).ravel()

        out = {
            'mean': inv(mean_scaled),
            'std': inv(std_scaled),
            'q10': inv(qs_scaled[0]),
            'q50': inv(qs_scaled[1]),
            'q90': inv(qs_scaled[2]),
        }
        return out
 
# Compatibility method: when external environment hasn't reloaded class definition, use the following function to directly calculate intervals based on trained model
def _build_last_layer_input_from_model(trained_model: DeepForestRegression, X: np.ndarray) -> np.ndarray:
    X_scaled = trained_model.x_scaler.transform(X)
    X_current = X_scaled
    for i, _ in enumerate(trained_model.models):
        # Similarly, don't break early, ensure proper input dimensions are constructed for the last layer
        if i > 0:
            prev_pred = trained_model.models[i-1].predict(X_current)
            if X_current.shape[1] < 20:
                X_current = np.column_stack((X_current, prev_pred))
            else:
                feature_importance = trained_model.models[i-1].feature_importances_
                important_features = np.argsort(feature_importance)[-10:]
                X_current = X_current[:, important_features]
                X_current = np.column_stack((X_current, prev_pred))
    return X_current

def predict_intervals_from_trained_model(trained_model: DeepForestRegression, X: np.ndarray, quantiles=(0.1, 0.5, 0.9), quantile_tree_cap=200, random_state=42):
    """Infer intervals directly using tree ensemble of trained deep forest model without retraining."""
    X_last = _build_last_layer_input_from_model(trained_model, X)
    last_rf = trained_model.models[-1]
    n_trees = len(last_rf.estimators_)

    # Streaming mean/variance
    mean_scaled = None
    M2 = None
    count = 0
    for est in last_rf.estimators_:
        pred = est.predict(X_last)
        count += 1
        if mean_scaled is None:
            mean_scaled = pred.astype(np.float64)
            M2 = np.zeros_like(mean_scaled, dtype=np.float64)
        else:
            delta = pred - mean_scaled
            mean_scaled += delta / count
            M2 += delta * (pred - mean_scaled)
    std_scaled = np.sqrt(M2 / max(1, count - 1))

    # Quantile sampling
    rs = np.random.RandomState(random_state)
    k = min(quantile_tree_cap, n_trees)
    if k < n_trees:
        sel = rs.choice(n_trees, size=k, replace=False)
    else:
        sel = np.arange(n_trees)
    sample_mat = np.vstack([last_rf.estimators_[i].predict(X_last).astype(np.float32) for i in sel])
    qs_scaled = [np.quantile(sample_mat, q, axis=0) for q in quantiles]

    inv = lambda v: trained_model.y_scaler.inverse_transform(v.reshape(-1, 1)).ravel()
    return {
        'mean': inv(mean_scaled),
        'std': inv(std_scaled),
        'q10': inv(qs_scaled[0]),
        'q50': inv(qs_scaled[1]),
        'q90': inv(qs_scaled[2]),
    }

def calculate_metrics(y_true, y_pred): 
    """Calculate multiple evaluation metrics""" 
    # 1. R² 
    r2 = r2_score(y_true, y_pred) 
    
    # 2. RMSE 
    rmse = np.sqrt(mean_squared_error(y_true,  y_pred)) 
    
    # 3. MAE 
    mae = mean_absolute_error(y_true, y_pred) 
    
    # 4. MAPE 
    mape = np.mean(np.abs((y_true  - y_pred) / y_true)) * 100 
    
    # 5. RPD (Ratio of Performance to Deviation) 
    rpd = np.std(y_true)  / np.sqrt(mean_squared_error(y_true,  y_pred)) 
    
    # 6. RPIQ (Ratio of Performance to Interquartile Range) 
    q75, q25 = np.percentile(y_true,  [75, 25]) 
    iqr = q75 - q25 
    rpiq = iqr / rmse 
    
    # 7. MSE 
    mse = mean_squared_error(y_true, y_pred) 
    
    # 8. EVS 
    evs = explained_variance_score(y_true, y_pred) 
    
    # 9. MPE 
    mpe = np.mean((y_true  - y_pred) / y_true) * 100 
    
    return { 
        'R²': r2, 
        'RMSE': rmse, 
        'MAE': mae, 
        'MAPE (%)': mape, 
        'RPD': rpd, 
        'RPIQ': rpiq, 
        'MSE': mse, 
        'EVS': evs, 
        'MPE (%)': mpe 
    } 
 
# Code Block 2.5: Bayesian Optimization Functions 
def optimize_hyperparameters(X, y, n_iter=20, init_points=5): 
    """Use Bayesian optimization to tune hyperparameters""" 
    import json 
    import datetime 
 
    # Define history record file path 
    history_file = os.path.join(project_root,  'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'optimization_history.json')  
 
    def load_history(): 
        """Load historical search records""" 
        if os.path.exists(history_file):  
            try: 
                with open(history_file, 'r') as f: 
                    return json.load(f)  
            except: 
                return {'points': [], 'best_params': None, 'completed_iterations': 0} 
        return {'points': [], 'best_params': None, 'completed_iterations': 0} 
 
    def save_point(params, score): 
        """Save the result of a search point""" 
        history = load_history() 
        point = { 
            'params': params, 
            'score': score, 
            'timestamp': datetime.datetime.now().strftime('%Y-%m-%d  %H:%M:%S') 
        } 
        history['points'].append(point) 
         
        # Update best parameters 
        if history['best_params'] is None or score > history['best_params']['score']: 
            history['best_params'] = { 
                'params': params, 
                'score': score 
            } 
         
        # Increment completed iterations 
        history['completed_iterations'] += 1 
         
        # Save to file 
        with open(history_file, 'w') as f: 
            json.dump(history,  f, indent=4) 
 
    def objective(n_estimators, max_depth, min_samples_split, min_samples_leaf, n_layers): 
        # Convert float parameters to integers 
        params = { 
            'n_estimators': int(n_estimators), 
            'max_depth': int(max_depth), 
            'min_samples_split': int(min_samples_split), 
            'min_samples_leaf': int(min_samples_leaf), 
            'n_layers': int(n_layers) 
        } 
         
        # Create model instance 
        model = DeepForestRegression( 
            n_estimators=params['n_estimators'], 
            max_depth=params['max_depth'], 
            min_samples_split=params['min_samples_split'], 
            min_samples_leaf=params['min_samples_leaf'], 
            n_layers=params['n_layers'], 
            n_jobs=-1 
        ) 
         
        # 20-fold cross validation 
        kf = KFold(n_splits=20, shuffle=True, random_state=42) 
        scores = [] 
         
        for train_idx, val_idx in kf.split(X):  
            X_train_cv, X_val_cv = X[train_idx], X[val_idx] 
            y_train_cv, y_val_cv = y[train_idx], y[val_idx] 
             
            try: 
                # Train model 
                model.fit(X_train_cv,  y_train_cv) 
                 
                # Evaluate model 
                y_pred_cv = model.predict(X_val_cv)  
                scores.append(r2_score(y_val_cv,  y_pred_cv)) 
            except Exception as e: 
                print(f"Error during cross-validation: {e}") 
                return -1 
         
        # Calculate average score 
        mean_score = np.mean(scores)  if scores else -1 
         
        # Save the result of this search 
        save_point(params, mean_score) 
         
        return mean_score 
 
    # Define parameter space 
    pbounds = { 
        'n_estimators': (100, 1000), 
        'max_depth': (3, 20), 
        'min_samples_split': (2, 20), 
        'min_samples_leaf': (1, 10), 
        'n_layers': (1, 20) 
    } 
 
    # Load history records 
    history = load_history() 
    completed_iterations = history['completed_iterations'] 
 
    if completed_iterations > 0: 
        print(f"\nFound {completed_iterations} existing search records") 
        print("Best parameters:") 
        for param, value in history['best_params']['params'].items(): 
            print(f"{param}: {value}") 
        print(f"Best score: {history['best_params']['score']:.4f}") 
 
        # Ask whether to continue previous search 
        if completed_iterations < n_iter: 
            remaining_iterations = n_iter - completed_iterations 
            print(f"\nNeed {remaining_iterations} more iterations to complete optimization") 
            print("Continuing previous search...") 
        else: 
            print("\nOptimization completed! Using historical best parameters") 
            return history['best_params']['params'] 
 
    # Create optimizer 
    optimizer = BayesianOptimization( 
        f=objective, 
        pbounds=pbounds, 
        random_state=42 
    ) 
 
    # If there are historical records, register known points 
    if completed_iterations > 0: 
        for point in history['points']: 
            try: 
                optimizer.register(  
                    params=point['params'], 
                    target=point['score'] 
                ) 
            except: 
                continue 
 
    # Set up logging 
    log_path = os.path.join(project_root,  'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'optimization_logs.json')  
    os.makedirs(os.path.dirname(log_path),  exist_ok=True) 
    logger = JSONLogger(path=log_path) 
    optimizer.subscribe(Events.OPTIMIZATION_STEP,  logger) 
 
    # Execute optimization 
    remaining_iterations = n_iter - completed_iterations 
    if remaining_iterations > 0: 
        print(f"\nStarting Bayesian optimization... need {remaining_iterations} more iterations") 
        optimizer.maximize(  
            init_points=max(0, init_points - completed_iterations), 
            n_iter=remaining_iterations 
        ) 
 
    # Get best parameters 
    best_params = optimizer.max['params']  
    best_params = { 
        'n_estimators': int(best_params['n_estimators']), 
        'max_depth': int(best_params['max_depth']), 
        'min_samples_split': int(best_params['min_samples_split']), 
        'min_samples_leaf': int(best_params['min_samples_leaf']), 
        'n_layers': int(best_params['n_layers']) 
    } 
 
    print("\nBest parameters:") 
    for param, value in best_params.items():  
        print(f"{param}: {value}") 
 
    return best_params 
 
# Code Block 3: Data Loading and Model Training 
# Load data using DataLoader 
data_loader = DataLoader() 
X, y = data_loader.load_data()  
 
# Print data information 
data_info = data_loader.get_data_info()  
print("\nDataset information:") 
for key, value in data_info.items():  
    if key != "Feature Names": 
        print(f"{key}: {value}") 
 
# Split training and test sets (20% test set) 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) 
 
# Execute Bayesian optimization 
best_params = optimize_hyperparameters(X_train, y_train, n_iter=20, init_points=5) 
 
# Create and train model using best parameters 
model = DeepForestRegression( 
    n_estimators=best_params['n_estimators'], 
    max_depth=best_params['max_depth'], 
    min_samples_split=best_params['min_samples_split'], 
    min_samples_leaf=best_params['min_samples_leaf'], 
    n_layers=best_params['n_layers'], 
    n_jobs=-1 
) 
 
print("\nStarting to train final model...") 
model.fit(X_train,  y_train) 
print("Model training completed!") 
 
# Save model 
model_save_dir = os.path.join(project_root,  'MODEL_TRAINED', 'DEEP_FOREST_MODEL') 
os.makedirs(model_save_dir,  exist_ok=True) 
 

##############################################################

# %% [markdown]
# # Code Block 2: Model Evaluation and Visualization

# %%
# Prediction
print("\nStarting model evaluation...")
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Calculate evaluation metrics
train_metrics = calculate_metrics(y_train, y_train_pred)
test_metrics = calculate_metrics(y_test, y_test_pred)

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
    excel_path = os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'DF_scatter_plot_data.xlsx')
    combined_df.to_excel(excel_path, index=False)
    print(f"\nScatter plot data exported to: {excel_path}")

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
    
    # ax.grid(True, linestyle='--', alpha=0.3, color='#cccccc')
    ax.set_facecolor('white')
    legend = ax.legend(frameon=True, fancybox=True, shadow=True, fontsize=26, loc='upper left')
    
    ax_min = min(ax.get_xlim()[0], ax.get_ylim()[0])
    ax_max = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.set_xlim(ax_min, ax_max)
    ax.set_ylim(ax_min, ax_max)
    
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'DF_prediction_scatter.tiff')), dpi=300, format='tiff', bbox_inches='tight')
    plt.show()
    return train_metrics, test_metrics




print("\nTraining set evaluation results:")
for metric, value in train_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nTest set evaluation results:")
for metric, value in test_metrics.items():
    print(f"{metric}: {value:.4f}")


# Export scatter plot data to Excel
print("\nExporting scatter plot data to Excel...")
export_scatter_data_to_excel(y_train, y_train_pred, y_test, y_test_pred)

# Plot scatter plot
print("\nGenerating prediction scatter plot...")
plot_combined_prediction_scatter(y_train, y_train_pred, y_test, y_test_pred)

# Code Block 5: SHAP Analysis
print("\n" + "="*50)
print("Starting SHAP analysis...")
print("="*50)

# Try to import packages required for GPU acceleration
try:
    import cupy as cp
    USE_GPU = True
    print("GPU acceleration enabled")
    # Get GPU information
    print(f"GPU device info: {cp.cuda.runtime.getDeviceProperties(0)['name']}")
    print(f"Available memory: {cp.cuda.runtime.memGetInfo()[0]/1024**3:.2f} GB")
except ImportError:
    USE_GPU = False
    print("cupy not found, will use CPU computation")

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

# Feature name mapping
raw_to_math = {
    'ωL/%': 'w[L]',
    'PI': 'PI',
    'wc (%)': 'w[c]',
    'ρdg·cm - 3': 'ρ[d]',
    'wc/C': 'w[c]/C',
    'OPC(Mpa)': 'OPC',
    'CC%': 'CC',
    'OPC%': 'n[OPC]',
    'GGBS(%)': 'GGBS',
    'FA(%)': 'FA',
    'Na2SiO3 (%)': 'Na2SiO3',
    'GBFS(%)': 'GBFS',
    'NaOH(%)': 'NaOH',
    'day': 'Day'
}


# %% [markdown]
# # SHAP Analysis

# %%
# print("\nPreparing SHAP analysis data...")
# feature_names = data_loader.get_feature_names()
# math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
# print(f"Feature names: {math_feature_names}")
# print(f"Number of features: {len(math_feature_names)}")

# # Use all training data
# X_sample_original = X_train[:, :len(math_feature_names)]  # Only take original features
# print(f"Feature shape used for SHAP analysis: {X_sample_original.shape}")

# print("\nStarting to calculate SHAP values...")
# try:
#     # Get the last layer model
#     last_model = model.models[-1]
    
#     print(f"Using all training data for SHAP analysis, sample count: {X_sample_original.shape[0]}")

#     # Try to use GPU computation
#     if USE_GPU:
#         try:
#             print("\nTrying to calculate SHAP values using GPU...")
#             # Transfer data to GPU
#             X_gpu = cp.array(X_sample_original)  # Use original features
            
#             # Create TreeExplainer with GPU support
#             explainer = shap.TreeExplainer(
#                 last_model,
#                 feature_perturbation="interventional",
#                 check_additivity=False,
#                 model_output='raw'
#             )
            
#             # Calculate SHAP values in batches
#             batch_size = 100  # Increase batch size
#             n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
#             all_shap_values = []
            
#             print(f"Calculating SHAP values in {n_batches} batches...")
#             for i in range(n_batches):
#                 start_idx = i * batch_size
#                 end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
#                 print(f"Processing batch {i+1}/{n_batches}...")
                
#                 batch_data = X_gpu[start_idx:end_idx]
#                 batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
#                 all_shap_values.append(batch_shap_values)
                
#                 # Clean GPU memory
#                 del batch_data
#                 del batch_shap_values
#                 cp.get_default_memory_pool().free_all_blocks()
            
#             # Merge results from all batches
#             shap_values = np.concatenate(all_shap_values, axis=0)
            
#             # Clean GPU memory
#             del X_gpu
#             cp.get_default_memory_pool().free_all_blocks()
#             print("GPU computation completed")
            
#         except Exception as e:
#             print(f"GPU computation failed: {str(e)}")
#             print("Switching to CPU computation...")
#             USE_GPU = False

#     # If GPU computation failed or not enabled, use CPU computation
#     if not USE_GPU:
#         print("\n使用CPU计算SHAP值...")
#         # 创建TreeExplainer
#         explainer = shap.TreeExplainer(
#             last_model,
#             feature_perturbation="interventional",
#             check_additivity=False,
#             model_output='raw'
#         )
        
#         # 分批计算SHAP值
#         batch_size = 100  # 增加批处理大小
#         n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
#         all_shap_values = []
        
#         print(f"分{n_batches}批计算SHAP值...")
#         for i in range(n_batches):
#             start_idx = i * batch_size
#             end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
#             print(f"处理批次 {i+1}/{n_batches}...")
            
#             batch_data = X_sample_original[start_idx:end_idx]  # 使用原始特征
#             batch_shap_values = explainer.shap_values(batch_data)
#             all_shap_values.append(batch_shap_values)
            
#             # 清理内存
#             del batch_data
#             del batch_shap_values
        
#         # 合并所有批次的结果
#         shap_values = np.concatenate(all_shap_values, axis=0)
#         print("CPU计算完成")

#     # 生成可视化
#     print("\n开始生成可视化...")

#     # 1. SHAP Summary Plot
#     print("生成SHAP Summary Plot...")
#     plt.figure(figsize=(10, 6))
#     shap.summary_plot(
#         shap_values, 
#         X_sample_original,  # 使用原始特征
#         feature_names=math_feature_names,
#         show=False,
#         plot_size=(10, 6)
#     )
#     plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
#     plt.tight_layout()
#     plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
#                 dpi=300, format='tiff', bbox_inches='tight',
#                 facecolor='white', edgecolor='none')
#     plt.close()

#     # 2. SHAP Bar Plot
#     print("生成SHAP Bar Plot...")
#     plt.figure(figsize=(10, 6))
#     shap.summary_plot(
#         shap_values, 
#         X_sample_original,  # 使用原始特征
#         feature_names=math_feature_names,
#         plot_type="bar",
#         show=False
#     )
#     plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
#     plt.tight_layout()
#     plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
#                 dpi=300, format='tiff', bbox_inches='tight',
#                 facecolor='white', edgecolor='none')
#     plt.close()

#     # 3. SHAP Dependence Plots (只分析最重要的特征)
#     print("生成SHAP Dependence Plots...")
#     feature_importance = np.abs(shap_values).mean(0)
#     top_features_idx = np.argsort(-feature_importance)[:2]  # 只分析前两个最重要的特征

#     for i, idx in enumerate(top_features_idx):
#         plt.figure(figsize=(8, 5))
        
#         # 计算特征交互
#         other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
#         interaction_values = np.zeros(len(other_features_idx))
        
#         for k, other_idx in enumerate(other_features_idx):
#             interaction_values[k] = np.abs(np.corrcoef(
#                 shap_values[:, idx],
#                 X_sample_original[:, other_idx]  # 使用原始特征
#             )[0,1])
        
#         interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
#         # 生成依赖图
#         shap.dependence_plot(
#             idx,
#             shap_values,
#             X_sample_original,  # 使用原始特征
#             feature_names=math_feature_names,
#             interaction_index=interaction_feature,
#             show=False
#         )
#         plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
#                  fontsize=16, pad=10)
#         plt.tight_layout()
#         plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
#                     dpi=300, format='tiff', bbox_inches='tight',
#                     facecolor='white', edgecolor='none')
#         plt.close()

#     # 4. Save analysis results
#     print("Saving analysis results...")
#     mean_abs_shap = pd.DataFrame({
#         'Feature': math_feature_names,
#         'SHAP_Importance': np.abs(shap_values).mean(0),
#         'Abs_Max_SHAP': np.abs(shap_values).max(0),
#         'Mean_SHAP': shap_values.mean(0),
#         'Std_SHAP': shap_values.std(0)
#     })
#     mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
#     mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
#     print("\nSHAP analysis completed! Results saved to output directory.")
#     print("\nFeature importance ranking (based on mean |SHAP values|):")
#     print(mean_abs_shap)

# except Exception as e:
#     print(f"\nError occurred during SHAP analysis: {str(e)}")
#     print("Using model native feature importance as alternative...")
    
#     feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # Only take original feature importance
#     feature_importance = pd.DataFrame({
#         'Feature': math_feature_names,
#         'Importance': feature_importance
#     })
#     feature_importance = feature_importance.sort_values('Importance', ascending=False)
#     feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
#     print("\nModel native feature importance saved.")
#     print("\nFeature importance ranking:")
#     print(feature_importance)

# %% [markdown]
# # PDP Analysis

# %%
   # Code Block 6: PDP Analysis
print("\nStarting PDP analysis...")

# Get original feature names
feature_names = data_loader.get_feature_names()
print(f"\nNumber of original features: {len(feature_names)}")
print("Original feature names:", feature_names)

# 创建一个包装类来处理预测
class ModelWrapper:
    def __init__(self, model):
        self.model = model
    
    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values
        return self.model.predict(X)

# 包装模型
model_wrapper = ModelWrapper(model)

# Get feature importance
print("\nCalculating feature importance...")
importances = model.models[-1].feature_importances_[:len(feature_names)]  # Only use original feature importance
print(f"Feature importance array length: {len(importances)}")

# 创建特征重要性DataFrame
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
})
feature_importance = feature_importance.sort_values('importance', ascending=False)

# Convert training data to DataFrame
X_train_df = pd.DataFrame(X_train, columns=feature_names)

# 1. Univariate PDP analysis
print("\nPerforming univariate PDP analysis...")
for feature in feature_importance['feature'].head():
    print(f"\nAnalyzing feature: {feature}")
    
    try:
        # 创建PDP对象
        pdp_result = pdp.pdp_isolate(
            model=model_wrapper,
            dataset=X_train_df,
            model_features=feature_names,
            feature=feature
        )
        
        # 绘制PDP图
        plt.figure(figsize=(10, 6))
        fig, axes = pdp.pdp_plot(
            pdp_result,
            feature_name=feature,
            center=True,
            plot_lines=True,
            frac_to_plot=100,
            plot_pts_dist=True
        )
        
        plt.suptitle(f'Partial Dependence Plot: {feature}', fontsize=22)
        plt.tight_layout()
        
        # 处理文件名中的特殊字符
        safe_feature_name = feature.replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '')
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'pdp_{safe_feature_name}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"Error generating PDP plot for {feature}: {str(e)}")
        continue

# 2. Bivariate PDP analysis
print("\nPerforming bivariate PDP analysis...")
top_features = feature_importance['feature'].head(3).tolist()

for i in range(len(top_features)):
    for j in range(i + 1, len(top_features)):
        feature1, feature2 = top_features[i], top_features[j]
        print(f"\nAnalyzing feature pair: {feature1} - {feature2}")
        
        try:
            inter_result = pdp.pdp_interact(
                model=model_wrapper,
                dataset=X_train_df,
                model_features=feature_names,
                features=[feature1, feature2]
            )
            
            plt.figure(figsize=(12, 8))
            fig, axes = pdp.pdp_interact_plot(
                pdp_interact_out=inter_result,
                feature_names=[feature1, feature2],
                plot_type='contour',
                x_quantile=True,
                plot_pdp=True
            )
            
            plt.suptitle(f'PDP Interaction: {feature1} vs {feature2}', fontsize=22)
            plt.tight_layout()
            
            # 处理文件名中的特殊字符
            safe_feature1 = feature1.replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '')
            safe_feature2 = feature2.replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '')
            plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 
                                    f'pdp_interaction_{safe_feature1}_{safe_feature2}.tiff'),
                        dpi=300, format='tiff', bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Error generating interaction PDP plot for {feature1}-{feature2}: {str(e)}")
            continue



# %% [markdown]
# # Code Block 7: Noise/Outlier Robustness Analysis

# %%
        
# =========================
# Code Block 7: Noise/Outlier Robustness Analysis
# =========================
print("\n" + "="*50)
print("Starting noise/outlier robustness analysis...")
print("="*50)

from sklearn.inspection import permutation_importance
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
robust_dir = os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL')
os.makedirs(robust_dir, exist_ok=True)

rng = np.random.RandomState(42)

def add_gaussian_noise(X, level, ref_std=None, random_state=None):
    """
    Add Gaussian additive noise to features.
    level: Ratio to feature standard deviation (e.g., 0.01 means 1% std).
    ref_std: Reference standard deviation, if None use X's own std.
    """
    rs = np.random.RandomState(None if random_state is None else random_state)
    if ref_std is None:
        ref_std = X.std(axis=0, ddof=0)
    noise = rs.normal(loc=0.0, scale=ref_std * float(level), size=X.shape)
    return X + noise

def inject_outliers(X, frac=0.02, severity=5.0, random_state=None):
    """
    Randomly select a certain proportion of samples as outliers and apply large perturbations.
    frac: Proportion of outlier samples
    severity: Perturbation intensity (multiplier times std)
    """
    rs = np.random.RandomState(None if random_state is None else random_state)
    X_out = X.copy()
    n = X.shape[0]
    k = max(1, int(frac * n))
    idx = rs.choice(n, size=k, replace=False)
    std = X.std(axis=0, ddof=0)
    shock = rs.normal(0.0, std * severity, size=(k, X.shape[1]))
    X_out[idx] = X_out[idx] + shock
    return X_out

def summarize_metrics(y_true, y_pred):
    return {
        'R2': float(r2_score(y_true, y_pred)),
        'RMSE': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'MAE': float(mean_absolute_error(y_true, y_pred))
    }

# 7.1 Gaussian noise robustness (feature level)
noise_levels = [0.0, 0.01, 0.02, 0.05, 0.1]
repeats = 5

print("\nPerforming Gaussian additive noise robustness evaluation...")
feature_std_ref = X_train.std(axis=0, ddof=0)
noise_rows = []
for lvl in noise_levels:
    metrics_rep = []
    for r in range(repeats):
        X_noisy = add_gaussian_noise(X_test, lvl, ref_std=feature_std_ref, random_state=42 + r)
        y_pred = model.predict(X_noisy)
        metrics_rep.append(summarize_metrics(y_test, y_pred))
    rmse_vals = [m['RMSE'] for m in metrics_rep]
    r2_vals = [m['R2'] for m in metrics_rep]
    mae_vals = [m['MAE'] for m in metrics_rep]
    noise_rows.append({
        'noise_level': lvl,
        'RMSE_mean': float(np.mean(rmse_vals)),
        'RMSE_std': float(np.std(rmse_vals, ddof=0)),
        'R2_mean': float(np.mean(r2_vals)),
        'R2_std': float(np.std(r2_vals, ddof=0)),
        'MAE_mean': float(np.mean(mae_vals)),
        'MAE_std': float(np.std(mae_vals, ddof=0))
    })

noise_df = pd.DataFrame(noise_rows)
noise_csv = os.path.join(robust_dir, 'robustness_gaussian_noise.csv')
noise_df.to_csv(noise_csv, index=False)
print(f"Gaussian noise robustness results saved: {noise_csv}")

plt.figure(figsize=(8, 6))
plt.errorbar(noise_df['noise_level']*100, noise_df['RMSE_mean'], yerr=noise_df['RMSE_std'], fmt='o-', capsize=4)
plt.gca().tick_params(axis='x', labelsize=12)
plt.gca().tick_params(axis='y', labelsize=12)
plt.xlabel('Noise level (% of feature std)',fontsize=14)
plt.ylabel('RMSE',fontsize=14)
plt.title('Robustness to Additive Gaussian Noise',fontsize=16)
# plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(robust_dir, 'robustness_gaussian_noise.tiff'), dpi=300, format='tiff', bbox_inches='tight')
plt.show()
plt.close()

# 7.2 Outlier robustness (sample level)
print("\nPerforming outlier injection robustness evaluation...")
outlier_fracs = [0.0, 0.01, 0.02, 0.05, 0.1]
severity = 5.0
outlier_rows = []
for frac in outlier_fracs:
    metrics_rep = []
    for r in range(repeats):
        X_out = inject_outliers(X_test, frac=frac, severity=severity, random_state=123 + r)
        y_pred = model.predict(X_out)
        metrics_rep.append(summarize_metrics(y_test, y_pred))
    rmse_vals = [m['RMSE'] for m in metrics_rep]
    r2_vals = [m['R2'] for m in metrics_rep]
    mae_vals = [m['MAE'] for m in metrics_rep]
    outlier_rows.append({
        'outlier_frac': frac,
        'RMSE_mean': float(np.mean(rmse_vals)),
        'RMSE_std': float(np.std(rmse_vals, ddof=0)),
        'R2_mean': float(np.mean(r2_vals)),
        'R2_std': float(np.std(r2_vals, ddof=0)),
        'MAE_mean': float(np.mean(mae_vals)),
        'MAE_std': float(np.std(mae_vals, ddof=0))
    })

outlier_df = pd.DataFrame(outlier_rows)
outlier_csv = os.path.join(robust_dir, 'robustness_outliers.csv')
outlier_df.to_csv(outlier_csv, index=False)
print(f"Outlier robustness results saved: {outlier_csv}")

plt.figure(figsize=(8, 6))
plt.errorbar(outlier_df['outlier_frac']*100, outlier_df['RMSE_mean'], yerr=outlier_df['RMSE_std'], fmt='o-', capsize=4)
plt.gca().tick_params(axis='x', labelsize=12)
plt.gca().tick_params(axis='y', labelsize=12)
plt.xlabel('Injected outliers (% of samples)',fontsize=14)
plt.ylabel('RMSE',fontsize=14)
plt.title(f'Robustness to Outliers (severity={severity}×std)',fontsize=16)
# plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(robust_dir, 'robustness_outliers.tiff'), dpi=300, format='tiff', bbox_inches='tight')
plt.show()
plt.close()

# 7.3 Permutation Feature Importance
print("\nCalculating Permutation Feature Importance...")
perm = permutation_importance(
    model, X_test, y_test,
    scoring='neg_mean_squared_error',
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

pfi_df = pd.DataFrame({
    'feature': feature_names,
    'importance_mean': np.abs(perm.importances_mean),
    'importance_std': perm.importances_std
}).sort_values('importance_mean', ascending=False)

pfi_csv = os.path.join(robust_dir, 'permutation_feature_importance.csv')
pfi_df.to_csv(pfi_csv, index=False)
print(f"Permutation Feature Importance saved: {pfi_csv}")

plt.figure(figsize=(10, 6))
top_k = min(15, len(feature_names))
plt.barh(pfi_df['feature'].head(top_k)[::-1], pfi_df['importance_mean'].head(top_k)[::-1], xerr=pfi_df['importance_std'].head(top_k)[::-1], color='steelblue', alpha=0.8)
plt.xlabel('Permutation Importance (|mean|)')
plt.gca().tick_params(axis='x', labelsize=12)
plt.gca().tick_params(axis='y', labelsize=12)
plt.title('Permutation Feature Importance (Top {})'.format(top_k),fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(robust_dir, 'permutation_feature_importance.tiff'), dpi=300, format='tiff', bbox_inches='tight')
plt.show()
plt.close()

print("\nRobustness analysis completed. CSV and images exported for manuscript supplementary materials and main text figures.")

# %% [markdown]
# # Enhanced Noise Plot Version

# %%
# =========================
# Code Block 7: Noise/Outlier Robustness Analysis
# =========================
print("\n" + "="*50)
print("Starting noise/outlier robustness analysis...")
print("="*50)

from sklearn.inspection import permutation_importance
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
robust_dir = os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL')
os.makedirs(robust_dir, exist_ok=True)

rng = np.random.RandomState(42)

def add_gaussian_noise(X, level, ref_std=None, random_state=None):
    """
    Add Gaussian additive noise to features.
    level: Ratio to feature standard deviation (e.g., 0.01 means 1% std).
    ref_std: Reference standard deviation, if None use X's own std.
    """
    rs = np.random.RandomState(None if random_state is None else random_state)
    if ref_std is None:
        ref_std = X.std(axis=0, ddof=0)
    noise = rs.normal(loc=0.0, scale=ref_std * float(level), size=X.shape)
    return X + noise

def inject_outliers(X, frac=0.02, severity=5.0, random_state=None):
    """
    Randomly select a certain proportion of samples as outliers and apply large perturbations.
    frac: Proportion of outlier samples
    severity: Perturbation intensity (multiplier times std)
    """
    rs = np.random.RandomState(None if random_state is None else random_state)
    X_out = X.copy()
    n = X.shape[0]
    k = max(1, int(frac * n))
    idx = rs.choice(n, size=k, replace=False)
    std = X.std(axis=0, ddof=0)
    shock = rs.normal(0.0, std * severity, size=(k, X.shape[1]))
    X_out[idx] = X_out[idx] + shock
    return X_out

def summarize_metrics(y_true, y_pred):
    return {
        'R2': float(r2_score(y_true, y_pred)),
        'RMSE': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'MAE': float(mean_absolute_error(y_true, y_pred))
    }

# 7.1 Gaussian noise robustness (feature level)
noise_levels = [0.0, 0.01, 0.02, 0.05, 0.1]
repeats = 5

print("\nPerforming Gaussian additive noise robustness evaluation...")
feature_std_ref = X_train.std(axis=0, ddof=0)
noise_rows = []
for lvl in noise_levels:
    metrics_rep = []
    for r in range(repeats):
        X_noisy = add_gaussian_noise(X_test, lvl, ref_std=feature_std_ref, random_state=42 + r)
        y_pred = model.predict(X_noisy)
        metrics_rep.append(summarize_metrics(y_test, y_pred))
    rmse_vals = [m['RMSE'] for m in metrics_rep]
    r2_vals = [m['R2'] for m in metrics_rep]
    mae_vals = [m['MAE'] for m in metrics_rep]
    noise_rows.append({
        'noise_level': lvl,
        'RMSE_mean': float(np.mean(rmse_vals)),
        'RMSE_std': float(np.std(rmse_vals, ddof=0)),
        'R2_mean': float(np.mean(r2_vals)),
        'R2_std': float(np.std(r2_vals, ddof=0)),
        'MAE_mean': float(np.mean(mae_vals)),
        'MAE_std': float(np.std(mae_vals, ddof=0))
    })

noise_df = pd.DataFrame(noise_rows)
noise_csv = os.path.join(robust_dir, 'robustness_gaussian_noise.csv')
noise_df.to_csv(noise_csv, index=False)
print(f"Gaussian noise robustness results saved: {noise_csv}")

# Create high-quality dual subplot layout
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Plot 1: Gaussian noise robustness
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#8B5A3C']
ax1.errorbar(noise_df['noise_level']*100, noise_df['RMSE_mean'], 
             yerr=noise_df['RMSE_std'], 
             fmt='o-', 
             color='#2E86AB',
             linewidth=3,
             markersize=8,
             capsize=6,
             capthick=2,
             elinewidth=2,
             markerfacecolor='white',
             markeredgewidth=2,
             markeredgecolor='#2E86AB')

ax1.set_xlabel('Noise level (% of feature std)', fontsize=20, fontweight='bold')
ax1.set_ylabel('RMSE (MPa)', fontsize=20, fontweight='bold')
ax1.set_title('Additive Gaussian Noise', fontsize=22, fontweight='bold', pad=20)
# ax1.grid(True, alpha=0.3, linestyle='--', linewidth=1)
ax1.tick_params(axis='both', labelsize=16, width=2, length=6)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['left'].set_linewidth(2)
ax1.spines['bottom'].set_linewidth(2)
ax1.set_facecolor('#FAFAFA')

# Add numerical annotations
for i, (x, y, err) in enumerate(zip(noise_df['noise_level']*100, noise_df['RMSE_mean'], noise_df['RMSE_std'])):
    ax1.annotate(f'{y:.3f}±{err:.3f}', 
                xy=(x, y), 
                xytext=(5, 10), 
                textcoords='offset points',
                fontsize=12,
                ha='left',
                va='bottom',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'))

# 7.2 Outlier robustness (sample level)
print("\nPerforming outlier injection robustness evaluation...")
outlier_fracs = [0.0, 0.01, 0.02, 0.05, 0.1]
severity = 5.0
outlier_rows = []
for frac in outlier_fracs:
    metrics_rep = []
    for r in range(repeats):
        X_out = inject_outliers(X_test, frac=frac, severity=severity, random_state=123 + r)
        y_pred = model.predict(X_out)
        metrics_rep.append(summarize_metrics(y_test, y_pred))
    rmse_vals = [m['RMSE'] for m in metrics_rep]
    r2_vals = [m['R2'] for m in metrics_rep]
    mae_vals = [m['MAE'] for m in metrics_rep]
    outlier_rows.append({
        'outlier_frac': frac,
        'RMSE_mean': float(np.mean(rmse_vals)),
        'RMSE_std': float(np.std(rmse_vals, ddof=0)),
        'R2_mean': float(np.mean(r2_vals)),
        'R2_std': float(np.std(r2_vals, ddof=0)),
        'MAE_mean': float(np.mean(mae_vals)),
        'MAE_std': float(np.std(mae_vals, ddof=0))
    })

outlier_df = pd.DataFrame(outlier_rows)
outlier_csv = os.path.join(robust_dir, 'robustness_outliers.csv')
outlier_df.to_csv(outlier_csv, index=False)
print(f"Outlier robustness results saved: {outlier_csv}")

# Plot 2: Outlier robustness
ax2.errorbar(outlier_df['outlier_frac']*100, outlier_df['RMSE_mean'], 
             yerr=outlier_df['RMSE_std'], 
             fmt='s-', 
             color='#C73E1D',
             linewidth=3,
             markersize=8,
             capsize=6,
             capthick=2,
             elinewidth=2,
             markerfacecolor='white',
             markeredgewidth=2,
             markeredgecolor='#C73E1D')

ax2.set_xlabel('Injected outliers (% of samples)', fontsize=20, fontweight='bold')
ax2.set_ylabel('RMSE (MPa)', fontsize=20, fontweight='bold')
ax2.set_title(f'Robustness to Outliers (severity={severity}×std)', fontsize=22, fontweight='bold', pad=20)
# ax2.grid(True, alpha=0.3, linestyle='--', linewidth=1)
ax2.tick_params(axis='both', labelsize=16, width=2, length=6)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['left'].set_linewidth(2)
ax2.spines['bottom'].set_linewidth(2)
ax2.set_facecolor('#FAFAFA')

# Add numerical annotations
for i, (x, y, err) in enumerate(zip(outlier_df['outlier_frac']*100, outlier_df['RMSE_mean'], outlier_df['RMSE_std'])):
    ax2.annotate(f'{y:.3f}±{err:.3f}', 
                xy=(x, y), 
                xytext=(5, 10), 
                textcoords='offset points',
                fontsize=12,
                ha='left',
                va='bottom',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'))

# Adjust subplot spacing and overall layout
plt.tight_layout(pad=3.0)

# Save high-quality images
plt.savefig(os.path.join(robust_dir, 'robustness_analysis_combined.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(robust_dir, 'robustness_analysis_combined.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(robust_dir, 'robustness_analysis_combined.pdf'), 
            format='pdf', bbox_inches='tight', 
            facecolor='white', edgecolor='none')

# Save each subplot separately (high-quality version)
# Plot 1: Gaussian noise robustness
plt.figure(figsize=(10, 8))
plt.errorbar(noise_df['noise_level']*100, noise_df['RMSE_mean'], 
             yerr=noise_df['RMSE_std'], 
             fmt='o-', 
             color='#2E86AB',
             linewidth=4,
             markersize=10,
             capsize=8,
             capthick=3,
             elinewidth=3,
             markerfacecolor='white',
             markeredgewidth=3,
             markeredgecolor='#2E86AB')

plt.xlabel('Noise level (% of feature std)', fontsize=24, fontweight='bold')
plt.ylabel('RMSE (MPa)', fontsize=24, fontweight='bold')
# plt.title('Additive Gaussian Noise', fontsize=26, fontweight='bold', pad=25)
# plt.grid(True, alpha=0.3, linestyle='--', linewidth=1.5)
plt.tick_params(axis='both', labelsize=20, width=2.5, length=8)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.set_facecolor('#FAFAFA')

# Add numerical annotations
for i, (x, y, err) in enumerate(zip(noise_df['noise_level']*100, noise_df['RMSE_mean'], noise_df['RMSE_std'])):
    plt.annotate(f'{y:.3f}±{err:.3f}', 
                xy=(x, y), 
                xytext=(8, 15), 
                textcoords='offset points',
                fontsize=14,
                ha='left',
                va='bottom',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.9, edgecolor='#2E86AB', linewidth=1))

plt.tight_layout()
plt.savefig(os.path.join(robust_dir, 'robustness_gaussian_noise_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(robust_dir, 'robustness_gaussian_noise_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# Plot 2: Outlier robustness
plt.figure(figsize=(10, 8))
plt.errorbar(outlier_df['outlier_frac']*100, outlier_df['RMSE_mean'], 
             yerr=outlier_df['RMSE_std'], 
             fmt='s-', 
             color='#C73E1D',
             linewidth=4,
             markersize=10,
             capsize=8,
             capthick=3,
             elinewidth=3,
             markerfacecolor='white',
             markeredgewidth=3,
             markeredgecolor='#C73E1D')

plt.xlabel('Injected outliers (% of samples)', fontsize=24, fontweight='bold')
plt.ylabel('RMSE (MPa)', fontsize=24, fontweight='bold')
# plt.title(f'Outliers (severity={severity}×std)', fontsize=26, fontweight='bold', pad=25)
# plt.grid(True, alpha=0.3, linestyle='--', linewidth=1.5)
plt.tick_params(axis='both', labelsize=20, width=2.5, length=8)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.set_facecolor('#FAFAFA')

# Add numerical annotations
for i, (x, y, err) in enumerate(zip(outlier_df['outlier_frac']*100, outlier_df['RMSE_mean'], outlier_df['RMSE_std'])):
    plt.annotate(f'{y:.3f}±{err:.3f}', 
                xy=(x, y), 
                xytext=(8, 15), 
                textcoords='offset points',
                fontsize=14,
                ha='left',
                va='bottom',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.9, edgecolor='#C73E1D', linewidth=1))

plt.tight_layout()
plt.savefig(os.path.join(robust_dir, 'robustness_outliers_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(robust_dir, 'robustness_outliers_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# 7.3 Permutation Feature Importance
print("\nCalculating Permutation Feature Importance...")
perm = permutation_importance(
    model, X_test, y_test,
    scoring='neg_mean_squared_error',
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

pfi_df = pd.DataFrame({
    'feature': feature_names,
    'importance_mean': np.abs(perm.importances_mean),
    'importance_std': perm.importances_std
}).sort_values('importance_mean', ascending=False)

pfi_csv = os.path.join(robust_dir, 'permutation_feature_importance.csv')
pfi_df.to_csv(pfi_csv, index=False)
print(f"Permutation Feature Importance saved: {pfi_csv}")

plt.figure(figsize=(10, 6))
top_k = min(15, len(feature_names))
plt.barh(pfi_df['feature'].head(top_k)[::-1], pfi_df['importance_mean'].head(top_k)[::-1], xerr=pfi_df['importance_std'].head(top_k)[::-1], color='steelblue', alpha=0.8)
plt.xlabel('Permutation Importance (|mean|)')
plt.gca().tick_params(axis='x', labelsize=12)
plt.gca().tick_params(axis='y', labelsize=12)
plt.title('Permutation Feature Importance (Top {})'.format(top_k),fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(robust_dir, 'permutation_feature_importance.tiff'), dpi=300, format='tiff', bbox_inches='tight')
plt.show()
plt.close()

print("\nRobustness analysis completed. CSV and images exported for manuscript supplementary materials and main figures.")

# %% [markdown]
# # Noise Plot with Gradient Fill

# %%
# 设置matplotlib参数 
plt.rcParams['font.family']  = 'Times New Roman' 
plt.rcParams['font.size']  = 18 
plt.rcParams['axes.labelsize']  = 22 
plt.rcParams['xtick.labelsize']  = 18 
plt.rcParams['ytick.labelsize']  = 18 
plt.rcParams['legend.fontsize']  = 18 
plt.rcParams['figure.dpi']  = 300 
plt.rcParams['savefig.dpi']  = 300 

# %%
# =========================
# Code Block 7: Noise/Outlier Robustness Analysis
# =========================
print("\n" + "="*50)
print("Starting noise/outlier robustness analysis...")
print("="*50)

from sklearn.inspection import permutation_importance
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
robust_dir = os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL')
os.makedirs(robust_dir, exist_ok=True)

rng = np.random.RandomState(42)

def add_gaussian_noise(X, level, ref_std=None, random_state=None):
    """
    Add Gaussian additive noise to features.
    level: Ratio to feature standard deviation (e.g., 0.01 means 1% std).
    ref_std: Reference standard deviation, if None, use X's own std.
    """
    rs = np.random.RandomState(None if random_state is None else random_state)
    if ref_std is None:
        ref_std = X.std(axis=0, ddof=0)
    noise = rs.normal(loc=0.0, scale=ref_std * float(level), size=X.shape)
    return X + noise

def inject_outliers(X, frac=0.02, severity=5.0, random_state=None):
    """
    Randomly select a certain proportion of samples as outliers and apply large perturbations to these samples.
    frac: Proportion of outlier samples
    severity: Perturbation intensity (multiplier times std)
    """
    rs = np.random.RandomState(None if random_state is None else random_state)
    X_out = X.copy()
    n = X.shape[0]
    k = max(1, int(frac * n))
    idx = rs.choice(n, size=k, replace=False)
    std = X.std(axis=0, ddof=0)
    shock = rs.normal(0.0, std * severity, size=(k, X.shape[1]))
    X_out[idx] = X_out[idx] + shock
    return X_out

def summarize_metrics(y_true, y_pred):
    return {
        'R2': float(r2_score(y_true, y_pred)),
        'RMSE': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'MAE': float(mean_absolute_error(y_true, y_pred))
    }

# 7.1 Gaussian Noise Robustness (Feature Level)
noise_levels = [0.0, 0.01, 0.02, 0.05, 0.1]
repeats = 5

print("\nPerforming Gaussian additive noise robustness evaluation...")
feature_std_ref = X_train.std(axis=0, ddof=0)
noise_rows = []
for lvl in noise_levels:
    metrics_rep = []
    for r in range(repeats):
        X_noisy = add_gaussian_noise(X_test, lvl, ref_std=feature_std_ref, random_state=42 + r)
        y_pred = model.predict(X_noisy)
        metrics_rep.append(summarize_metrics(y_test, y_pred))
    rmse_vals = [m['RMSE'] for m in metrics_rep]
    r2_vals = [m['R2'] for m in metrics_rep]
    mae_vals = [m['MAE'] for m in metrics_rep]
    noise_rows.append({
        'noise_level': lvl,
        'RMSE_mean': float(np.mean(rmse_vals)),
        'RMSE_std': float(np.std(rmse_vals, ddof=0)),
        'R2_mean': float(np.mean(r2_vals)),
        'R2_std': float(np.std(r2_vals, ddof=0)),
        'MAE_mean': float(np.mean(mae_vals)),
        'MAE_std': float(np.std(mae_vals, ddof=0))
    })

noise_df = pd.DataFrame(noise_rows)
noise_csv = os.path.join(robust_dir, 'robustness_gaussian_noise.csv')
noise_df.to_csv(noise_csv, index=False)
print(f"Gaussian noise robustness results saved: {noise_csv}")

# Create gradient color fill function
def create_gradient_colormap_robustness(base_color, n_levels=100):
    """Create gradient color mapping for robustness analysis"""
    from matplotlib.colors import LinearSegmentedColormap
    import matplotlib.colors as mcolors
    
    # Convert color to RGB
    if isinstance(base_color, str):
        rgb = mcolors.to_rgb(base_color)
    else:
        rgb = base_color
    
    # Create gradient from transparent to base color
    colors = [(rgb[0], rgb[1], rgb[2], 0.01),  # Bottom: almost transparent
              (rgb[0], rgb[1], rgb[2], 0.08)]   # Top: lighter
    
    return LinearSegmentedColormap.from_list('gradient', colors, N=n_levels)

# Create high-quality dual subplot layout
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# Plot 1: Gaussian noise robustness
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#8B5A3C']

# Add gradient color fill
x_noise = noise_df['noise_level']*100
y_noise = noise_df['RMSE_mean']
y_noise_err = noise_df['RMSE_std']

# Calculate appropriate Y-axis range, considering error bar range
y_min_noise = min(y_noise - y_noise_err) * 0.9   # Consider error bar lower limit
y_max_noise = max(y_noise + y_noise_err) * 1.15  # Consider error bar upper limit, leave more space for labels

# Create gradient color mapping
gradient_cmap_noise = create_gradient_colormap_robustness('#2E86AB', n_levels=100)

# Extend X-axis range to cover the entire chart
x_min_noise, x_max_noise = min(x_noise) - 0.5, max(x_noise) + 0.5
x_range_noise = np.linspace(x_min_noise, x_max_noise, 1000)

# Add gradient color fill, covering the complete Y-axis range
for i in range(100):
    alpha_val = 0.01 + (0.08 - 0.01) * i / 99
    y_bottom = y_min_noise + (y_max_noise - y_min_noise) * i / 100
    y_top = y_min_noise + (y_max_noise - y_min_noise) * (i + 1) / 100
    ax1.fill_between(x_range_noise, y_bottom, y_top, 
                     color='#2E86AB', alpha=alpha_val, zorder=0)

ax1.errorbar(noise_df['noise_level']*100, noise_df['RMSE_mean'], 
             yerr=noise_df['RMSE_std'], 
             fmt='o-', 
             color='#2E86AB',
             linewidth=3,
             markersize=8,
             capsize=6,
             capthick=2,
             elinewidth=2,
             markerfacecolor='white',
             markeredgewidth=2,
             markeredgecolor='#2E86AB',
             zorder=5)

ax1.set_xlabel('Noise level (% of feature std)', fontsize=20, fontweight='bold')
ax1.set_ylabel('RMSE (MPa)', fontsize=20, fontweight='bold')
ax1.set_title('Robustness to Additive Gaussian Noise', fontsize=22, fontweight='bold', pad=20)
ax1.grid(True, alpha=0.3, linestyle='--', linewidth=1, zorder=3)
ax1.tick_params(axis='both', labelsize=16, width=2, length=6)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['left'].set_linewidth(2)
ax1.spines['bottom'].set_linewidth(2)
ax1.set_facecolor('#FAFAFA')
ax1.set_xlim(x_min_noise, x_max_noise)
ax1.set_ylim(y_min_noise, y_max_noise)  # Set Y-axis range

# Add numerical annotations (highest level)
for i, (x, y, err) in enumerate(zip(noise_df['noise_level']*100, noise_df['RMSE_mean'], noise_df['RMSE_std'])):
    # Adjust label alignment based on position, align the last two labels inward
    if i >= len(noise_df) - 2:  # Last two labels
        ha_align = 'right'
        x_offset = -5
    else:
        ha_align = 'left'
        x_offset = 5
    
    ax1.annotate(f'{y:.3f}±{err:.3f}', 
                xy=(x, y), 
                xytext=(x_offset, 10), 
                textcoords='offset points',
                fontsize=12,
                ha=ha_align,
                va='bottom',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'),
                zorder=10)  # Set to highest level

# 7.2 Outlier Robustness (Sample Level)
print("\nPerforming outlier injection robustness evaluation...")
outlier_fracs = [0.0, 0.01, 0.02, 0.05, 0.1]
severity = 5.0
outlier_rows = []
for frac in outlier_fracs:
    metrics_rep = []
    for r in range(repeats):
        X_out = inject_outliers(X_test, frac=frac, severity=severity, random_state=123 + r)
        y_pred = model.predict(X_out)
        metrics_rep.append(summarize_metrics(y_test, y_pred))
    rmse_vals = [m['RMSE'] for m in metrics_rep]
    r2_vals = [m['R2'] for m in metrics_rep]
    mae_vals = [m['MAE'] for m in metrics_rep]
    outlier_rows.append({
        'outlier_frac': frac,
        'RMSE_mean': float(np.mean(rmse_vals)),
        'RMSE_std': float(np.std(rmse_vals, ddof=0)),
        'R2_mean': float(np.mean(r2_vals)),
        'R2_std': float(np.std(r2_vals, ddof=0)),
        'MAE_mean': float(np.mean(mae_vals)),
        'MAE_std': float(np.std(mae_vals, ddof=0))
    })

outlier_df = pd.DataFrame(outlier_rows)
outlier_csv = os.path.join(robust_dir, 'robustness_outliers.csv')
outlier_df.to_csv(outlier_csv, index=False)
print(f"Outlier robustness results saved: {outlier_csv}")

# Plot 2: Outlier robustness
# Add gradient color fill
x_outlier = outlier_df['outlier_frac']*100
y_outlier = outlier_df['RMSE_mean']
y_outlier_err = outlier_df['RMSE_std']

# Calculate appropriate Y-axis range, considering error bar range
y_min_outlier = min(y_outlier - y_outlier_err) * 0.9   # Consider error bar lower limit
y_max_outlier = max(y_outlier + y_outlier_err) * 1.15  # Consider error bar upper limit, leave more space for labels

# Extend X-axis range to cover the entire chart
x_min_outlier, x_max_outlier = min(x_outlier) - 0.5, max(x_outlier) + 0.5
x_range_outlier = np.linspace(x_min_outlier, x_max_outlier, 1000)

# Add gradient color fill, covering the complete Y-axis range
for i in range(100):
    alpha_val = 0.01 + (0.08 - 0.01) * i / 99
    y_bottom = y_min_outlier + (y_max_outlier - y_min_outlier) * i / 100
    y_top = y_min_outlier + (y_max_outlier - y_min_outlier) * (i + 1) / 100
    ax2.fill_between(x_range_outlier, y_bottom, y_top, 
                     color='#C73E1D', alpha=alpha_val, zorder=0)

ax2.errorbar(outlier_df['outlier_frac']*100, outlier_df['RMSE_mean'], 
             yerr=outlier_df['RMSE_std'], 
             fmt='s-', 
             color='#C73E1D',
             linewidth=3,
             markersize=8,
             capsize=6,
             capthick=2,
             elinewidth=2,
             markerfacecolor='white',
             markeredgewidth=2,
             markeredgecolor='#C73E1D',
             zorder=5)

ax2.set_xlabel('Injected outliers (% of samples)', fontsize=20, fontweight='bold')
ax2.set_ylabel('RMSE (MPa)', fontsize=20, fontweight='bold')
ax2.set_title(f'Robustness to Outliers (severity={severity}×std)', fontsize=22, fontweight='bold', pad=20)
ax2.grid(True, alpha=0.3, linestyle='--', linewidth=1, zorder=3)
ax2.tick_params(axis='both', labelsize=16, width=2, length=6)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['left'].set_linewidth(2)
ax2.spines['bottom'].set_linewidth(2)
ax2.set_facecolor('#FAFAFA')
ax2.set_xlim(x_min_outlier, x_max_outlier)
ax2.set_ylim(y_min_outlier, y_max_outlier)  # Set Y-axis range

# Add numerical annotations (highest level)
for i, (x, y, err) in enumerate(zip(outlier_df['outlier_frac']*100, outlier_df['RMSE_mean'], outlier_df['RMSE_std'])):
    # Adjust label alignment based on position, align the last two labels inward
    if i >= len(outlier_df) - 2:  # Last two labels
        ha_align = 'right'
        x_offset = -5
    else:
        ha_align = 'left'
        x_offset = 5
    
    ax2.annotate(f'{y:.3f}±{err:.3f}', 
                xy=(x, y), 
                xytext=(x_offset, 10), 
                textcoords='offset points',
                fontsize=12,
                ha=ha_align,
                va='bottom',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'),
                zorder=10)  # Set to highest level

# Adjust subplot spacing and overall layout
plt.tight_layout(pad=3.0)

# Save high-quality images
plt.savefig(os.path.join(robust_dir, 'robustness_analysis_combined.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(robust_dir, 'robustness_analysis_combined.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(robust_dir, 'robustness_analysis_combined.pdf'), 
            format='pdf', bbox_inches='tight', 
            facecolor='white', edgecolor='none')

# Save each subplot separately (high-quality version)
# Plot 1: Gaussian noise robustness
plt.figure(figsize=(10, 8))

# Add gradient color fill
x_noise_single = noise_df['noise_level']*100
y_noise_single = noise_df['RMSE_mean']
y_noise_single_err = noise_df['RMSE_std']

# Calculate appropriate Y-axis range, considering error bar range
y_min_noise_single = min(y_noise_single - y_noise_single_err) * 0.9   # Consider error bar lower limit
y_max_noise_single = max(y_noise_single + y_noise_single_err) * 1.15  # Consider error bar upper limit, leave more space for labels

x_min_noise_single, x_max_noise_single = min(x_noise_single) - 0.5, max(x_noise_single) + 0.5
x_range_noise_single = np.linspace(x_min_noise_single, x_max_noise_single, 1000)

# Add gradient color fill, covering the complete Y-axis range
for i in range(100):
    alpha_val = 0.01 + (0.08 - 0.01) * i / 99
    y_bottom = y_min_noise_single + (y_max_noise_single - y_min_noise_single) * i / 100
    y_top = y_min_noise_single + (y_max_noise_single - y_min_noise_single) * (i + 1) / 100
    plt.fill_between(x_range_noise_single, y_bottom, y_top, 
                     color='#2E86AB', alpha=alpha_val, zorder=0)

plt.errorbar(noise_df['noise_level']*100, noise_df['RMSE_mean'], 
             yerr=noise_df['RMSE_std'], 
             fmt='o-', 
             color='#2E86AB',
             linewidth=4,
             markersize=10,
             capsize=8,
             capthick=3,
             elinewidth=3,
             markerfacecolor='white',
             markeredgewidth=3,
             markeredgecolor='#2E86AB',
             zorder=5)

plt.xlabel('Noise level (% of feature std)', fontsize=24, fontweight='bold')
plt.ylabel('RMSE (MPa)', fontsize=24, fontweight='bold')
plt.title('Robustness to Additive Gaussian Noise', fontsize=26, fontweight='bold', pad=25)
plt.grid(True, alpha=0.3, linestyle='--', linewidth=1.5, zorder=3)
plt.tick_params(axis='both', labelsize=20, width=2.5, length=8)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.set_facecolor('#FAFAFA')
plt.xlim(x_min_noise_single, x_max_noise_single)
plt.ylim(y_min_noise_single, y_max_noise_single)  # Set Y-axis range

# Add numerical annotations (highest level)
for i, (x, y, err) in enumerate(zip(noise_df['noise_level']*100, noise_df['RMSE_mean'], noise_df['RMSE_std'])):
    # Adjust label alignment based on position, align the last two labels inward
    if i >= len(noise_df) - 2:  # Last two labels
        ha_align = 'right'
        x_offset = -8
    else:
        ha_align = 'left'
        x_offset = 8
    
    plt.annotate(f'{y:.3f}±{err:.3f}', 
                xy=(x, y), 
                xytext=(x_offset, 15), 
                textcoords='offset points',
                fontsize=14,
                ha=ha_align,
                va='bottom',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.9, edgecolor='#2E86AB', linewidth=1),
                zorder=10)  # Set to highest level

plt.tight_layout()
plt.savefig(os.path.join(robust_dir, 'robustness_gaussian_noise_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(robust_dir, 'robustness_gaussian_noise_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# Plot 2: Outlier robustness
plt.figure(figsize=(10, 8))

# Add gradient color fill
x_outlier_single = outlier_df['outlier_frac']*100
y_outlier_single = outlier_df['RMSE_mean']
y_outlier_single_err = outlier_df['RMSE_std']

# Calculate appropriate Y-axis range, considering error bar range
y_min_outlier_single = min(y_outlier_single - y_outlier_single_err) * 0.9   # Consider error bar lower limit
y_max_outlier_single = max(y_outlier_single + y_outlier_single_err) * 1.15  # Consider error bar upper limit, leave more space for labels

x_min_outlier_single, x_max_outlier_single = min(x_outlier_single) - 0.5, max(x_outlier_single) + 0.5
x_range_outlier_single = np.linspace(x_min_outlier_single, x_max_outlier_single, 1000)

# Add gradient color fill, covering the complete Y-axis range
for i in range(100):
    alpha_val = 0.01 + (0.08 - 0.01) * i / 99
    y_bottom = y_min_outlier_single + (y_max_outlier_single - y_min_outlier_single) * i / 100
    y_top = y_min_outlier_single + (y_max_outlier_single - y_min_outlier_single) * (i + 1) / 100
    plt.fill_between(x_range_outlier_single, y_bottom, y_top, 
                     color='#C73E1D', alpha=alpha_val, zorder=0)

plt.errorbar(outlier_df['outlier_frac']*100, outlier_df['RMSE_mean'], 
             yerr=outlier_df['RMSE_std'], 
             fmt='s-', 
             color='#C73E1D',
             linewidth=4,
             markersize=10,
             capsize=8,
             capthick=3,
             elinewidth=3,
             markerfacecolor='white',
             markeredgewidth=3,
             markeredgecolor='#C73E1D',
             zorder=5)

plt.xlabel('Injected outliers (% of samples)', fontsize=24, fontweight='bold')
plt.ylabel('RMSE (MPa)', fontsize=24, fontweight='bold')
plt.title(f'Robustness to Outliers (severity={severity}×std)', fontsize=26, fontweight='bold', pad=25)
plt.grid(True, alpha=0.3, linestyle='--', linewidth=1.5, zorder=3)
plt.tick_params(axis='both', labelsize=20, width=2.5, length=8)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.set_facecolor('#FAFAFA')
plt.xlim(x_min_outlier_single, x_max_outlier_single)
plt.ylim(y_min_outlier_single, y_max_outlier_single)  # Set Y-axis range

# Add numerical annotations (highest level)
for i, (x, y, err) in enumerate(zip(outlier_df['outlier_frac']*100, outlier_df['RMSE_mean'], outlier_df['RMSE_std'])):
    # Adjust label alignment based on position, align the last two labels inward
    if i >= len(outlier_df) - 2:  # Last two labels
        ha_align = 'right'
        x_offset = -8
    else:
        ha_align = 'left'
        x_offset = 8
    
    plt.annotate(f'{y:.3f}±{err:.3f}', 
                xy=(x, y), 
                xytext=(x_offset, 15), 
                textcoords='offset points',
                fontsize=14,
                ha=ha_align,
                va='bottom',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.9, edgecolor='#C73E1D', linewidth=1),
                zorder=10)  # Set to highest level

plt.tight_layout()
plt.savefig(os.path.join(robust_dir, 'robustness_outliers_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(robust_dir, 'robustness_outliers_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# 7.3 Permutation Feature Importance
print("\nCalculating Permutation Feature Importance...")
perm = permutation_importance(
    model, X_test, y_test,
    scoring='neg_mean_squared_error',
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

pfi_df = pd.DataFrame({
    'feature': feature_names,
    'importance_mean': np.abs(perm.importances_mean),
    'importance_std': perm.importances_std
}).sort_values('importance_mean', ascending=False)

pfi_csv = os.path.join(robust_dir, 'permutation_feature_importance.csv')
pfi_df.to_csv(pfi_csv, index=False)
print(f"Permutation Feature Importance saved: {pfi_csv}")

plt.figure(figsize=(10, 6))
top_k = min(15, len(feature_names))
plt.barh(pfi_df['feature'].head(top_k)[::-1], pfi_df['importance_mean'].head(top_k)[::-1], xerr=pfi_df['importance_std'].head(top_k)[::-1], color='steelblue', alpha=0.8)
plt.xlabel('Permutation Importance (|mean|)')
plt.gca().tick_params(axis='x', labelsize=12)
plt.gca().tick_params(axis='y', labelsize=12)
plt.title('Permutation Feature Importance (Top {})'.format(top_k),fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(robust_dir, 'permutation_feature_importance.tiff'), dpi=300, format='tiff', bbox_inches='tight')
plt.show()
plt.close()

print("\nRobustness analysis completed. CSV and images exported for manuscript supplementary materials and main figures.")

# %% [markdown]
# # Code Block 8: Prediction Uncertainty and Confidence Intervals

# %%
# =========================
# Code Block 8: Prediction Uncertainty and Confidence Intervals
# - Bootstrap confidence intervals
# - Monte Carlo Dropout-style random forest approximation (through RF subsample/random seed resampling)
# - Quantile regression (approximated with GBR Quantile)
# =========================
print("\n" + "="*50)
print("Starting prediction uncertainty and confidence interval evaluation...")
print("="*50)

uncertainty_dir = os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL')
os.makedirs(uncertainty_dir, exist_ok=True)

## 8.1 Direct interval estimation using trained model (based on empirical quantiles of tree ensemble)
print("\nUsing trained model to directly estimate prediction intervals (no retraining required)...")
try:
    intervals = model.predict_intervals_from_trained(X_test, quantiles=(0.1, 0.5, 0.9))
except AttributeError:
    # Compatibility with older environments: call from external function
    intervals = predict_intervals_from_trained_model(model, X_test, quantiles=(0.1, 0.5, 0.9))
boot_mean = intervals['mean']
boot_std = intervals['std']
boot_ci_low = intervals['q10']
boot_ci_high = intervals['q90']

boot_df = pd.DataFrame({
    'y_true': y_test,
    'y_pred_mean': boot_mean,
    'ci_low': boot_ci_low,
    'ci_high': boot_ci_high
})
boot_csv = os.path.join(uncertainty_dir, 'bootstrap_prediction_interval.csv')
boot_df.to_csv(boot_csv, index=False)
print(f"Empirical quantile intervals based on trained model saved: {boot_csv}")

## 8.2 Monte Carlo-like: Tree subset sampling using trained model (no retraining required)
print("\nExecuting Monte Carlo tree subset sampling (no retraining)...")
last_rf = model.models[-1]
n_trees = len(last_rf.estimators_)
rs_mc = np.random.RandomState(2025)
T = 50
subset_frac = 0.6
mc_preds = []
X_last = model.build_last_layer_input(X_test)
for t in range(T):
    idx = rs_mc.choice(n_trees, size=max(1, int(subset_frac*n_trees)), replace=False)
    pred_t = np.mean([last_rf.estimators_[i].predict(X_last) for i in idx], axis=0)
    # Inverse standardization
    pred_t = model.y_scaler.inverse_transform(pred_t.reshape(-1,1)).ravel()
    mc_preds.append(pred_t)

mc_preds = np.vstack(mc_preds)
mc_mean = mc_preds.mean(axis=0)
mc_std = mc_preds.std(axis=0, ddof=1)
mc_ci_low = np.quantile(mc_preds, 0.1, axis=0)
mc_ci_high = np.quantile(mc_preds, 0.9, axis=0)

mc_df = pd.DataFrame({
    'y_true': y_test,
    'y_pred_mean': mc_mean,
    'ci_low': mc_ci_low,
    'ci_high': mc_ci_high
})
mc_csv = os.path.join(uncertainty_dir, 'mc_prediction_interval.csv')
mc_df.to_csv(mc_csv, index=False)
print(f"Monte Carlo tree subset intervals saved: {mc_csv}")

# 8.3 Quantile regression (using GradientBoostingRegressor's Quantile loss as approximation)
print("\nTraining quantile regression models to obtain prediction quantile intervals...")
# Local import to avoid undefined errors when running only this code block
try:
    from sklearn.ensemble import GradientBoostingRegressor as _GBRQuantile
except Exception as _e:
    raise _e

q_models = {}
quantiles = [0.1, 0.5, 0.9]
for q in quantiles:
    gbr = _GBRQuantile(loss='quantile', alpha=q, random_state=42)
    gbr.fit(X_train, y_train)
    q_models[q] = gbr

q10 = q_models[0.1].predict(X_test)
q50 = q_models[0.5].predict(X_test)
q90 = q_models[0.9].predict(X_test)

qr_df = pd.DataFrame({
    'y_true': y_test,
    'q10': q10,
    'q50': q50,
    'q90': q90
})
qr_csv = os.path.join(uncertainty_dir, 'quantile_regression_intervals.csv')

# Add exception handling and file permission checking
try:
    # Check if file is in use, try to delete if so
    if os.path.exists(qr_csv):
        try:
            os.remove(qr_csv)
        except PermissionError:
            # If file is occupied, add timestamp suffix
            import time
            timestamp = int(time.time())
            qr_csv = os.path.join(uncertainty_dir, f'quantile_regression_intervals_{timestamp}.csv')
    
    qr_df.to_csv(qr_csv, index=False)
    print(f"Quantile regression intervals saved: {qr_csv}")
except PermissionError as e:
    print(f"Permission error: {e}")
    print("Please check if the file is occupied by other programs, or try running as administrator")
    # Try saving to temporary directory
    import tempfile
    temp_dir = tempfile.gettempdir()
    temp_csv = os.path.join(temp_dir, 'quantile_regression_intervals_temp.csv')
    qr_df.to_csv(temp_csv, index=False)
    print(f"Saved to temporary directory: {temp_csv}")
except Exception as e:
    print(f"Error occurred while saving file: {e}")
    print("Data calculation completed, but unable to save to file")

# Plot three types of prediction intervals
idx_plot = np.argsort(y_test)  # For easier visualization

# 1. Bootstrap prediction interval plot
plt.figure(figsize=(12, 6))
plt.plot(np.arange(len(y_test)), y_test[idx_plot], 'k.', label='True')
plt.plot(np.arange(len(y_test)), boot_mean[idx_plot], 'b-', label='Pred Mean (Bootstrap)')
plt.fill_between(np.arange(len(y_test)), boot_ci_low[idx_plot], boot_ci_high[idx_plot], color='blue', alpha=0.2, label='80% CI (Bootstrap)')
plt.xlabel('Samples (sorted by y_true)',fontsize=14)
plt.ylabel('Strength (MPa)',fontsize=14)
plt.gca().tick_params(axis='x', labelsize=12)
plt.gca().tick_params(axis='y', labelsize=12)
plt.title('Prediction Interval (Bootstrap)',fontsize=16)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(uncertainty_dir, 'bootstrap_prediction_interval.tiff'), dpi=300, format='tiff', bbox_inches='tight')
plt.show()
plt.close()

# 2. Monte Carlo prediction interval plot
plt.figure(figsize=(12, 6))
plt.plot(np.arange(len(y_test)), y_test[idx_plot], 'k.', label='True')
plt.plot(np.arange(len(y_test)), mc_mean[idx_plot], 'r-', label='Pred Mean (Monte Carlo)')
plt.fill_between(np.arange(len(y_test)), mc_ci_low[idx_plot], mc_ci_high[idx_plot], color='red', alpha=0.2, label='80% CI (Monte Carlo)')
plt.xlabel('Samples (sorted by y_true)',fontsize=14)
plt.ylabel('Strength (MPa)',fontsize=14)
plt.gca().tick_params(axis='x', labelsize=12)
plt.gca().tick_params(axis='y', labelsize=12)
plt.title('Prediction Interval (Monte Carlo)',fontsize=16)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(uncertainty_dir, 'mc_prediction_interval.tiff'), dpi=300, format='tiff', bbox_inches='tight')
plt.show()
plt.close()

# 3. Quantile regression prediction interval plot
plt.figure(figsize=(12, 6))
plt.plot(np.arange(len(y_test)), y_test[idx_plot], 'k.', label='True')
plt.plot(np.arange(len(y_test)), q50[idx_plot], 'g-', label='Pred Median (Quantile Regression)')
plt.fill_between(np.arange(len(y_test)), q10[idx_plot], q90[idx_plot], color='green', alpha=0.2, label='80% CI (Quantile Regression)')
plt.xlabel('Samples (sorted by y_true)',fontsize=14)
plt.ylabel('Strength (MPa)',fontsize=14)
plt.gca().tick_params(axis='x', labelsize=12)
plt.gca().tick_params(axis='y', labelsize=12)
plt.title('Prediction Interval (Quantile Regression)',fontsize=16)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(uncertainty_dir, 'quantile_regression_interval.tiff'), dpi=300, format='tiff', bbox_inches='tight')
plt.show()
plt.close()

print("\nPrediction uncertainty evaluation completed: Bootstrap, MC, and quantile regression interval results have been output.")



# %% [markdown]
# # Code Block 8: Improved Noise Plot

# %%
# =========================
# Code Block 8: Prediction Uncertainty and Confidence Intervals
# - Bootstrap confidence intervals
# - Monte Carlo Dropout-style random forest approximation (through RF subsample/random seed resampling)
# - Quantile regression (approximated with GBR Quantile)
# =========================
print("\n" + "="*50)
print("Starting prediction uncertainty and confidence interval evaluation...")
print("="*50)

uncertainty_dir = os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL')
os.makedirs(uncertainty_dir, exist_ok=True)

## 8.1 Direct interval estimation using trained model (based on empirical quantiles of tree ensemble)
print("\nUsing trained model to directly estimate prediction intervals (no retraining required)...")
try:
    intervals = model.predict_intervals_from_trained(X_test, quantiles=(0.1, 0.5, 0.9))
except AttributeError:
    # Compatibility with older environments: call from external function
    intervals = predict_intervals_from_trained_model(model, X_test, quantiles=(0.1, 0.5, 0.9))
boot_mean = intervals['mean']
boot_std = intervals['std']
boot_ci_low = intervals['q10']
boot_ci_high = intervals['q90']

boot_df = pd.DataFrame({
    'y_true': y_test,
    'y_pred_mean': boot_mean,
    'ci_low': boot_ci_low,
    'ci_high': boot_ci_high
})
boot_csv = os.path.join(uncertainty_dir, 'bootstrap_prediction_interval.csv')
boot_df.to_csv(boot_csv, index=False)
print(f"Empirical quantile intervals based on trained model saved: {boot_csv}")

## 8.2 Monte Carlo-like: Tree subset sampling using trained model (no retraining required)
print("\nExecuting Monte Carlo tree subset sampling (no retraining)...")
last_rf = model.models[-1]
n_trees = len(last_rf.estimators_)
rs_mc = np.random.RandomState(2025)
T = 50
subset_frac = 0.6
mc_preds = []
X_last = model.build_last_layer_input(X_test)
for t in range(T):
    idx = rs_mc.choice(n_trees, size=max(1, int(subset_frac*n_trees)), replace=False)
    pred_t = np.mean([last_rf.estimators_[i].predict(X_last) for i in idx], axis=0)
    # Inverse standardization
    pred_t = model.y_scaler.inverse_transform(pred_t.reshape(-1,1)).ravel()
    mc_preds.append(pred_t)

mc_preds = np.vstack(mc_preds)
mc_mean = mc_preds.mean(axis=0)
mc_std = mc_preds.std(axis=0, ddof=1)
mc_ci_low = np.quantile(mc_preds, 0.1, axis=0)
mc_ci_high = np.quantile(mc_preds, 0.9, axis=0)

mc_df = pd.DataFrame({
    'y_true': y_test,
    'y_pred_mean': mc_mean,
    'ci_low': mc_ci_low,
    'ci_high': mc_ci_high
})
mc_csv = os.path.join(uncertainty_dir, 'mc_prediction_interval.csv')
mc_df.to_csv(mc_csv, index=False)
print(f"Monte Carlo tree subset intervals saved: {mc_csv}")

# 8.3 Quantile regression (using GradientBoostingRegressor's Quantile loss as approximation)
print("\nTraining quantile regression models to obtain prediction quantile intervals...")
# Local import to avoid undefined errors when running only this code block
try:
    from sklearn.ensemble import GradientBoostingRegressor as _GBRQuantile
except Exception as _e:
    raise _e

q_models = {}
quantiles = [0.1, 0.5, 0.9]
for q in quantiles:
    gbr = _GBRQuantile(loss='quantile', alpha=q, random_state=42)
    gbr.fit(X_train, y_train)
    q_models[q] = gbr

q10 = q_models[0.1].predict(X_test)
q50 = q_models[0.5].predict(X_test)
q90 = q_models[0.9].predict(X_test)

qr_df = pd.DataFrame({
    'y_true': y_test,
    'q10': q10,
    'q50': q50,
    'q90': q90
})
qr_csv = os.path.join(uncertainty_dir, 'quantile_regression_intervals.csv')

# Add exception handling and file permission checking
try:
    # Check if file is in use, try to delete if so
    if os.path.exists(qr_csv):
        try:
            os.remove(qr_csv)
        except PermissionError:
            # If file is occupied, add timestamp suffix
            import time
            timestamp = int(time.time())
            qr_csv = os.path.join(uncertainty_dir, f'quantile_regression_intervals_{timestamp}.csv')
    
    qr_df.to_csv(qr_csv, index=False)
    print(f"Quantile regression intervals saved: {qr_csv}")
except PermissionError as e:
    print(f"Permission error: {e}")
    print("Please check if the file is occupied by other programs, or try running as administrator")
    # Try saving to temporary directory
    import tempfile
    temp_dir = tempfile.gettempdir()
    temp_csv = os.path.join(temp_dir, 'quantile_regression_intervals_temp.csv')
    qr_df.to_csv(temp_csv, index=False)
    print(f"Saved to temporary directory: {temp_csv}")
except Exception as e:
    print(f"Error occurred while saving file: {e}")
    print("Data calculation completed, but unable to save to file")

# Plot three types of prediction intervals - SCI-level enhanced version
idx_plot = np.argsort(y_test)  # For easier visualization

# Define professional color scheme
colors = {
    'true': '#2C3E50',
    'bootstrap': '#3498DB', 
    'monte_carlo': '#E74C3C',
    'quantile': '#27AE60',
    'ci_alpha': 0.25
}

# Create three-subplot layout
fig, axes = plt.subplots(1, 3, figsize=(24, 8))

# 1. Bootstrap prediction interval plot
ax1 = axes[0]
ax1.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=6, alpha=0.8, 
         label='Actual values', markeredgewidth=1, markeredgecolor='white')
ax1.plot(np.arange(len(y_test)), boot_mean[idx_plot], '-', 
         color=colors['bootstrap'], linewidth=3, 
         label='Predicted mean', alpha=0.9)
ax1.fill_between(np.arange(len(y_test)), boot_ci_low[idx_plot], boot_ci_high[idx_plot], 
                 color=colors['bootstrap'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval')

ax1.set_xlabel('Test samples (sorted by actual values)', fontsize=20, fontweight='bold')
ax1.set_ylabel('UCS (MPa)', fontsize=20, fontweight='bold')
ax1.set_title('Bootstrap Prediction Intervals', fontsize=22, fontweight='bold', pad=20)
ax1.set_ylim(0, 25)  # Unified Y-axis range 0-25MPa
ax1.grid(True, alpha=0.3, linestyle='--', linewidth=1)
ax1.tick_params(axis='both', labelsize=16, width=2, length=6)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['left'].set_linewidth(2)
ax1.spines['bottom'].set_linewidth(2)
ax1.set_facecolor('#FAFAFA')
legend1 = ax1.legend(frameon=True, fancybox=True, shadow=True, 
                     fontsize=14, loc='upper left', 
                     facecolor='white', edgecolor='gray', framealpha=0.9)

# 2. Monte Carlo prediction interval plot
ax2 = axes[1]
ax2.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=6, alpha=0.8, 
         label='Actual values', markeredgewidth=1, markeredgecolor='white')
ax2.plot(np.arange(len(y_test)), mc_mean[idx_plot], '-', 
         color=colors['monte_carlo'], linewidth=3, 
         label='Predicted mean', alpha=0.9)
ax2.fill_between(np.arange(len(y_test)), mc_ci_low[idx_plot], mc_ci_high[idx_plot], 
                 color=colors['monte_carlo'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval')

ax2.set_xlabel('Test samples (sorted by actual values)', fontsize=20, fontweight='bold')
ax2.set_ylabel('UCS (MPa)', fontsize=20, fontweight='bold')
ax2.set_title('Monte Carlo Prediction Intervals', fontsize=22, fontweight='bold', pad=20)
ax2.set_ylim(0, 25)  # Unified Y-axis range 0-25MPa
ax2.grid(True, alpha=0.3, linestyle='--', linewidth=1)
ax2.tick_params(axis='both', labelsize=16, width=2, length=6)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['left'].set_linewidth(2)
ax2.spines['bottom'].set_linewidth(2)
ax2.set_facecolor('#FAFAFA')
legend2 = ax2.legend(frameon=True, fancybox=True, shadow=True, 
                     fontsize=14, loc='upper left', 
                     facecolor='white', edgecolor='gray', framealpha=0.9)

# 3. Quantile regression prediction interval plot
ax3 = axes[2]
ax3.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=6, alpha=0.8, 
         label='Actual values', markeredgewidth=1, markeredgecolor='white')
ax3.plot(np.arange(len(y_test)), q50[idx_plot], '-', 
         color=colors['quantile'], linewidth=3, 
         label='Predicted median', alpha=0.9)
ax3.fill_between(np.arange(len(y_test)), q10[idx_plot], q90[idx_plot], 
                 color=colors['quantile'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval')

ax3.set_xlabel('Test samples (sorted by actual values)', fontsize=20, fontweight='bold')
ax3.set_ylabel('UCS (MPa)', fontsize=20, fontweight='bold')
ax3.set_title('Quantile Regression Intervals', fontsize=22, fontweight='bold', pad=20)
ax3.set_ylim(0, 25)  # Unified Y-axis range 0-25MPa
ax3.grid(True, alpha=0.3, linestyle='--', linewidth=1)
ax3.tick_params(axis='both', labelsize=16, width=2, length=6)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)
ax3.spines['left'].set_linewidth(2)
ax3.spines['bottom'].set_linewidth(2)
ax3.set_facecolor('#FAFAFA')
legend3 = ax3.legend(frameon=True, fancybox=True, shadow=True, 
                     fontsize=14, loc='upper left', 
                     facecolor='white', edgecolor='gray', framealpha=0.9)

# Adjust subplot spacing
plt.tight_layout(pad=3.0)

# Save combined image
plt.savefig(os.path.join(uncertainty_dir, 'prediction_intervals_combined_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'prediction_intervals_combined_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'prediction_intervals_combined_enhanced.pdf'), 
            format='pdf', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# Save individual high-quality versions of each plot
# 1. Bootstrap prediction interval plot - Enhanced version
plt.figure(figsize=(14, 10))
plt.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=8, alpha=0.8, 
         label='Actual values', markeredgewidth=2, markeredgecolor='white')
plt.plot(np.arange(len(y_test)), boot_mean[idx_plot], '-', 
         color=colors['bootstrap'], linewidth=4, 
         label='Predicted mean', alpha=0.9)
plt.fill_between(np.arange(len(y_test)), boot_ci_low[idx_plot], boot_ci_high[idx_plot], 
                 color=colors['bootstrap'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval')

plt.xlabel('Test samples (sorted by actual values)', fontsize=24, fontweight='bold')
plt.ylabel('UCS (MPa)', fontsize=24, fontweight='bold')
# plt.title('Bootstrap Prediction Intervals', fontsize=26, fontweight='bold', pad=25)
plt.ylim(0, 25)  # Unified Y-axis range 0-25MPa
plt.grid(True, alpha=0.3, linestyle='--', linewidth=1.5)
plt.tick_params(axis='both', labelsize=20, width=2.5, length=8)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.set_facecolor('#FAFAFA')
legend = plt.legend(frameon=True, fancybox=True, shadow=True, 
                   fontsize=18, loc='upper left', 
                   facecolor='white', edgecolor='gray', framealpha=0.9)

plt.tight_layout()
plt.savefig(os.path.join(uncertainty_dir, 'bootstrap_prediction_interval_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'bootstrap_prediction_interval_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# 2. Monte Carlo prediction interval plot - Enhanced version
plt.figure(figsize=(14, 10))
plt.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=8, alpha=0.8, 
         label='Actual values', markeredgewidth=2, markeredgecolor='white')
plt.plot(np.arange(len(y_test)), mc_mean[idx_plot], '-', 
         color=colors['monte_carlo'], linewidth=4, 
         label='Predicted mean', alpha=0.9)
plt.fill_between(np.arange(len(y_test)), mc_ci_low[idx_plot], mc_ci_high[idx_plot], 
                 color=colors['monte_carlo'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval')

plt.xlabel('Test samples (sorted by actual values)', fontsize=24, fontweight='bold')
plt.ylabel('UCS (MPa)', fontsize=24, fontweight='bold')
# plt.title('Monte Carlo Prediction Intervals', fontsize=26, fontweight='bold', pad=25)
plt.ylim(0, 25)  # Unified Y-axis range 0-25MPa
plt.grid(True, alpha=0.3, linestyle='--', linewidth=1.5)
plt.tick_params(axis='both', labelsize=20, width=2.5, length=8)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.set_facecolor('#FAFAFA')
legend = plt.legend(frameon=True, fancybox=True, shadow=True, 
                   fontsize=18, loc='upper left', 
                   facecolor='white', edgecolor='gray', framealpha=0.9)

plt.tight_layout()
plt.savefig(os.path.join(uncertainty_dir, 'mc_prediction_interval_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'mc_prediction_interval_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# 3. Quantile regression prediction interval plot - Enhanced version
plt.figure(figsize=(14, 10))
plt.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=8, alpha=0.8, 
         label='Actual values', markeredgewidth=2, markeredgecolor='white')
plt.plot(np.arange(len(y_test)), q50[idx_plot], '-', 
         color=colors['quantile'], linewidth=4, 
         label='Predicted median', alpha=0.9)
plt.fill_between(np.arange(len(y_test)), q10[idx_plot], q90[idx_plot], 
                 color=colors['quantile'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval')

plt.xlabel('Test samples (sorted by actual values)', fontsize=24, fontweight='bold')
plt.ylabel('UCS (MPa)', fontsize=24, fontweight='bold')
# plt.title('Quantile Regression Intervals', fontsize=26, fontweight='bold', pad=25)
plt.ylim(0, 25)  # Unified Y-axis range 0-25MPa
plt.grid(True, alpha=0.3, linestyle='--', linewidth=1.5)
plt.tick_params(axis='both', labelsize=20, width=2.5, length=8)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.set_facecolor('#FAFAFA')
legend = plt.legend(frameon=True, fancybox=True, shadow=True, 
                   fontsize=18, loc='upper left', 
                   facecolor='white', edgecolor='gray', framealpha=0.9)

plt.tight_layout()
plt.savefig(os.path.join(uncertainty_dir, 'quantile_regression_interval_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'quantile_regression_interval_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# Calculate and display interval coverage statistics
coverage_bootstrap = np.mean((y_test >= boot_ci_low) & (y_test <= boot_ci_high))
coverage_mc = np.mean((y_test >= mc_ci_low) & (y_test <= mc_ci_high))
coverage_qr = np.mean((y_test >= q10) & (y_test <= q90))

print(f"\nPrediction interval coverage statistics:")
print(f"Bootstrap method: {coverage_bootstrap:.3f} ({coverage_bootstrap*100:.1f}%)")
print(f"Monte Carlo method: {coverage_mc:.3f} ({coverage_mc*100:.1f}%)")
print(f"Quantile regression method: {coverage_qr:.3f} ({coverage_qr*100:.1f}%)")
print(f"Theoretical coverage: 0.800 (80.0%)")

# Save coverage statistics
coverage_stats = pd.DataFrame({
    'Method': ['Bootstrap', 'Monte Carlo', 'Quantile Regression', 'Theoretical'],
    'Coverage_Rate': [coverage_bootstrap, coverage_mc, coverage_qr, 0.8],
    'Coverage_Percentage': [coverage_bootstrap*100, coverage_mc*100, coverage_qr*100, 80.0]
})
coverage_csv = os.path.join(uncertainty_dir, 'prediction_interval_coverage_stats.csv')
coverage_stats.to_csv(coverage_csv, index=False)
print(f"Prediction interval coverage statistics saved: {coverage_csv}")

print("\nPrediction uncertainty evaluation completed: Bootstrap, MC, and quantile regression interval results have been output.")



# %% [markdown]
# # Code Block 8 Filled Noise Plot

# %%
# =========================
# Code Block 8: Prediction Uncertainty and Confidence Intervals
# - Bootstrap confidence intervals
# - Monte Carlo Dropout-style random forest approximation (through RF subsample/random seed resampling)
# - Quantile regression (approximated with GBR Quantile)
# =========================
print("\n" + "="*50)
print("Starting prediction uncertainty and confidence interval evaluation...")
print("="*50)

uncertainty_dir = os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL')
os.makedirs(uncertainty_dir, exist_ok=True)

## 8.1 Direct interval estimation using trained model (based on empirical quantiles from tree ensemble)
print("\nUsing trained model to directly estimate prediction intervals (no retraining required)...")
try:
    intervals = model.predict_intervals_from_trained(X_test, quantiles=(0.1, 0.5, 0.9))
except AttributeError:
    # Compatibility for older environments: call from external function
    intervals = predict_intervals_from_trained_model(model, X_test, quantiles=(0.1, 0.5, 0.9))
boot_mean = intervals['mean']
boot_std = intervals['std']
boot_ci_low = intervals['q10']
boot_ci_high = intervals['q90']

boot_df = pd.DataFrame({
    'y_true': y_test,
    'y_pred_mean': boot_mean,
    'ci_low': boot_ci_low,
    'ci_high': boot_ci_high
})
boot_csv = os.path.join(uncertainty_dir, 'bootstrap_prediction_interval.csv')
boot_df.to_csv(boot_csv, index=False)
print(f"Empirical quantile intervals based on trained model saved: {boot_csv}")

## 8.2 Monte Carlo-like: Tree subset sampling using trained model (no retraining required)
print("\nExecuting Monte Carlo tree subset sampling (no retraining)...")
last_rf = model.models[-1]
n_trees = len(last_rf.estimators_)
rs_mc = np.random.RandomState(2025)
T = 50
subset_frac = 0.6
mc_preds = []
X_last = model.build_last_layer_input(X_test)
for t in range(T):
    idx = rs_mc.choice(n_trees, size=max(1, int(subset_frac*n_trees)), replace=False)
    pred_t = np.mean([last_rf.estimators_[i].predict(X_last) for i in idx], axis=0)
    # Inverse standardization
    pred_t = model.y_scaler.inverse_transform(pred_t.reshape(-1,1)).ravel()
    mc_preds.append(pred_t)

mc_preds = np.vstack(mc_preds)
mc_mean = mc_preds.mean(axis=0)
mc_std = mc_preds.std(axis=0, ddof=1)
mc_ci_low = np.quantile(mc_preds, 0.1, axis=0)
mc_ci_high = np.quantile(mc_preds, 0.9, axis=0)

mc_df = pd.DataFrame({
    'y_true': y_test,
    'y_pred_mean': mc_mean,
    'ci_low': mc_ci_low,
    'ci_high': mc_ci_high
})
mc_csv = os.path.join(uncertainty_dir, 'mc_prediction_interval.csv')
mc_df.to_csv(mc_csv, index=False)
print(f"Monte Carlo tree subset intervals saved: {mc_csv}")

# 8.3 Quantile regression (using GradientBoostingRegressor's Quantile loss as approximation)
print("\nTraining quantile regression model to obtain prediction quantile intervals...")
# Local import to avoid undefined errors when running only this code block
try:
    from sklearn.ensemble import GradientBoostingRegressor as _GBRQuantile
except Exception as _e:
    raise _e

q_models = {}
quantiles = [0.1, 0.5, 0.9]
for q in quantiles:
    gbr = _GBRQuantile(loss='quantile', alpha=q, random_state=42)
    gbr.fit(X_train, y_train)
    q_models[q] = gbr

q10 = q_models[0.1].predict(X_test)
q50 = q_models[0.5].predict(X_test)
q90 = q_models[0.9].predict(X_test)

qr_df = pd.DataFrame({
    'y_true': y_test,
    'q10': q10,
    'q50': q50,
    'q90': q90
})
qr_csv = os.path.join(uncertainty_dir, 'quantile_regression_intervals.csv')

# Add exception handling and file permission checking
try:
    # 检查文件是否被占用，如果是则尝试删除
    if os.path.exists(qr_csv):
        try:
            os.remove(qr_csv)
        except PermissionError:
            # If file is in use, add timestamp suffix
            import time
            timestamp = int(time.time())
            qr_csv = os.path.join(uncertainty_dir, f'quantile_regression_intervals_{timestamp}.csv')
    
    qr_df.to_csv(qr_csv, index=False)
    print(f"Quantile regression intervals saved: {qr_csv}")
except PermissionError as e:
    print(f"Permission error: {e}")
    print("Please check if the file is being used by another program, or try running as administrator")
    # Try saving to temporary directory
    import tempfile
    temp_dir = tempfile.gettempdir()
    temp_csv = os.path.join(temp_dir, 'quantile_regression_intervals_temp.csv')
    qr_df.to_csv(temp_csv, index=False)
    print(f"Saved to temporary directory: {temp_csv}")
except Exception as e:
    print(f"Error occurred while saving file: {e}")
    print("Data calculation completed, but unable to save to file")

# Plot three types of prediction intervals - SCI-level enhanced version (with gradient color bottom fill)
idx_plot = np.argsort(y_test)  # For visualization convenience

# Import gradient color related modules
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as patches

# Define professional color scheme
colors = {
    'true': '#2C3E50',
    'bootstrap': '#3498DB', 
    'monte_carlo': '#E74C3C',
    'quantile': '#27AE60',
    'ci_alpha': 0.25
}

# Create gradient color mapping
def create_gradient_colormap(base_color, alpha_range=(0.05, 0.3)):
    """Create gradient color mapping from transparent to specified color"""
    colors_list = [(base_color, alpha_range[0]), (base_color, alpha_range[1])]
    n_bins = 100
    cmap = LinearSegmentedColormap.from_list('gradient', colors_list, N=n_bins)
    return cmap

# Create three-subplot layout
fig, axes = plt.subplots(1, 3, figsize=(24, 8))

# 1. Bootstrap prediction interval plot
ax1 = axes[0]

# Add bottom gradient color fill
x_min, x_max = -0.5, len(y_test) - 0.5  # Extend X-axis range for complete coverage
x_range = np.linspace(x_min, x_max, 1000)  # Use denser X points
y_min = 0
y_max = 25  # Gradient color fill to entire Y-axis range
gradient_height = np.linspace(y_min, y_max, 100)
for i, h in enumerate(gradient_height[:-1]):
    alpha = 0.01 + (0.08 * (1 - i / len(gradient_height)))  # From bottom 0.09 to top 0.01
    ax1.fill_between(x_range, h, gradient_height[i+1], 
                     color=colors['bootstrap'], alpha=alpha, zorder=0)

ax1.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=6, alpha=0.8, 
         label='Actual values', markeredgewidth=1, markeredgecolor='white', zorder=3)
ax1.plot(np.arange(len(y_test)), boot_mean[idx_plot], '-', 
         color=colors['bootstrap'], linewidth=3, 
         label='Predicted mean', alpha=0.9, zorder=2)
ax1.fill_between(np.arange(len(y_test)), boot_ci_low[idx_plot], boot_ci_high[idx_plot], 
                 color=colors['bootstrap'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval', zorder=1)

ax1.set_xlabel('Test samples (sorted by actual values)', fontsize=20, fontweight='bold')
ax1.set_ylabel('UCS (MPa)', fontsize=20, fontweight='bold')
ax1.set_title('Bootstrap Prediction Intervals', fontsize=22, fontweight='bold', pad=20)
ax1.set_xlim(x_min, x_max)  # Set X-axis range aligned with gradient color
ax1.set_ylim(0, 25)  # Unified Y-axis range 0-25MPa
ax1.grid(True, alpha=0.3, linestyle='--', linewidth=1, zorder=0.5)
ax1.tick_params(axis='both', labelsize=16, width=2, length=6)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['left'].set_linewidth(2)
ax1.spines['bottom'].set_linewidth(2)
ax1.set_facecolor('#FAFAFA')
legend1 = ax1.legend(frameon=True, fancybox=True, shadow=True, 
                     fontsize=14, loc='upper left', 
                     facecolor='white', edgecolor='gray', framealpha=0.9)

# 2. Monte Carlo prediction interval plot
ax2 = axes[1]

# Add bottom gradient color fill
for i, h in enumerate(gradient_height[:-1]):
    alpha = 0.01 + (0.08 * (1 - i / len(gradient_height)))  # From bottom 0.09 to top 0.01
    ax2.fill_between(x_range, h, gradient_height[i+1], 
                     color=colors['monte_carlo'], alpha=alpha, zorder=0)

ax2.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=6, alpha=0.8, 
         label='Actual values', markeredgewidth=1, markeredgecolor='white', zorder=3)
ax2.plot(np.arange(len(y_test)), mc_mean[idx_plot], '-', 
         color=colors['monte_carlo'], linewidth=3, 
         label='Predicted mean', alpha=0.9, zorder=2)
ax2.fill_between(np.arange(len(y_test)), mc_ci_low[idx_plot], mc_ci_high[idx_plot], 
                 color=colors['monte_carlo'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval', zorder=1)

ax2.set_xlabel('Test samples (sorted by actual values)', fontsize=20, fontweight='bold')
ax2.set_ylabel('UCS (MPa)', fontsize=20, fontweight='bold')
ax2.set_title('Monte Carlo Prediction Intervals', fontsize=22, fontweight='bold', pad=20)
ax2.set_xlim(x_min, x_max)  # Set X-axis range aligned with gradient color
ax2.set_ylim(0, 25)  # Unified Y-axis range 0-25MPa
ax2.grid(True, alpha=0.3, linestyle='--', linewidth=1, zorder=0.5)
ax2.tick_params(axis='both', labelsize=16, width=2, length=6)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['left'].set_linewidth(2)
ax2.spines['bottom'].set_linewidth(2)
ax2.set_facecolor('#FAFAFA')
legend2 = ax2.legend(frameon=True, fancybox=True, shadow=True, 
                     fontsize=14, loc='upper left', 
                     facecolor='white', edgecolor='gray', framealpha=0.9)

# 3. Quantile regression prediction interval plot
ax3 = axes[2]

# Add bottom gradient color fill
for i, h in enumerate(gradient_height[:-1]):
    alpha = 0.01 + (0.08 * (1 - i / len(gradient_height)))  # From bottom 0.09 to top 0.01
    ax3.fill_between(x_range, h, gradient_height[i+1], 
                     color=colors['quantile'], alpha=alpha, zorder=0)

ax3.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=6, alpha=0.8, 
         label='Actual values', markeredgewidth=1, markeredgecolor='white', zorder=3)
ax3.plot(np.arange(len(y_test)), q50[idx_plot], '-', 
         color=colors['quantile'], linewidth=3, 
         label='Predicted median', alpha=0.9, zorder=2)
ax3.fill_between(np.arange(len(y_test)), q10[idx_plot], q90[idx_plot], 
                 color=colors['quantile'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval', zorder=1)

ax3.set_xlabel('Test samples (sorted by actual values)', fontsize=20, fontweight='bold')
ax3.set_ylabel('UCS (MPa)', fontsize=20, fontweight='bold')
ax3.set_title('Quantile Regression Intervals', fontsize=22, fontweight='bold', pad=20)
ax3.set_xlim(x_min, x_max)  # Set X-axis range aligned with gradient color
ax3.set_ylim(0, 25)  # Unified Y-axis range 0-25MPa
ax3.grid(True, alpha=0.3, linestyle='--', linewidth=1, zorder=0.5)
ax3.tick_params(axis='both', labelsize=16, width=2, length=6)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)
ax3.spines['left'].set_linewidth(2)
ax3.spines['bottom'].set_linewidth(2)
ax3.set_facecolor('#FAFAFA')
legend3 = ax3.legend(frameon=True, fancybox=True, shadow=True, 
                     fontsize=14, loc='upper left', 
                     facecolor='white', edgecolor='gray', framealpha=0.9)

# Add detailed view of 0-60 samples for each subplot
from matplotlib.patches import ConnectionPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# Define range for 0-60 samples
detail_range = slice(0, 61)  # 0 to 60 samples
detail_x = np.arange(61)

# 1. Detailed view of Bootstrap subplot - using absolute coordinate positioning
from matplotlib.transforms import Bbox
# Create subplot, positioned from (10,5) to (90,20) in the main plot coordinate system
inset_ax1 = ax1.inset_axes([10, 5, 80, 15], transform=ax1.transData)

# Plot 0-60 sample data for Bootstrap method
inset_ax1.plot(detail_x, y_test[idx_plot][detail_range], 'o', 
               color=colors['true'], markersize=6, alpha=0.8, 
               markeredgewidth=1.5, markeredgecolor='white')
inset_ax1.plot(detail_x, boot_mean[idx_plot][detail_range], '-', 
               color=colors['bootstrap'], linewidth=1.5, alpha=0.9)
inset_ax1.fill_between(detail_x, boot_ci_low[idx_plot][detail_range], 
                       boot_ci_high[idx_plot][detail_range], 
                       color=colors['bootstrap'], alpha=0.2)

# Set Bootstrap subplot style
inset_ax1.set_xlim(0, 60)
inset_ax1.set_ylim(-0.5, 5)
inset_ax1.set_title('Samples 0-60', fontsize=9, fontweight='bold')
inset_ax1.set_xlabel('Samples 0-60', fontsize=8, fontweight='bold')
inset_ax1.set_ylabel('UCS (MPa)', fontsize=8, fontweight='bold')
inset_ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
inset_ax1.tick_params(axis='both', labelsize=7, width=0.8, length=2)
inset_ax1.set_facecolor('#FAFAFA')

# Add straight arrows from Bootstrap main plot to subplot
# Arrow 1: from main plot sample 0 to subplot point (0,-0.5)
ax1.annotate('', xy=(0, -0.5), xytext=(0, y_test[idx_plot][0]),
             xycoords=inset_ax1.transData, textcoords='data',
             arrowprops=dict(arrowstyle='->', color='red', alpha=0.7, lw=1.5))
# Arrow 2: from main plot sample 60 to subplot point (60,-0.5)
ax1.annotate('', xy=(60, -0.5), xytext=(60, y_test[idx_plot][60]),
             xycoords=inset_ax1.transData, textcoords='data',
             arrowprops=dict(arrowstyle='->', color='red', alpha=0.7, lw=1.5))

# 2. Detailed view of Monte Carlo subplot - using absolute coordinate positioning
# Create subplot, positioned from (10,5) to (90,20) in the main plot coordinate system
inset_ax2 = ax2.inset_axes([10, 5, 80, 15], transform=ax2.transData)

# Plot 0-60 sample data for Monte Carlo method
inset_ax2.plot(detail_x, y_test[idx_plot][detail_range], 'o', 
               color=colors['true'], markersize=6, alpha=0.8, 
               markeredgewidth=1.5, markeredgecolor='white')
inset_ax2.plot(detail_x, mc_mean[idx_plot][detail_range], '-', 
               color=colors['monte_carlo'], linewidth=1.5, alpha=0.9)
inset_ax2.fill_between(detail_x, mc_ci_low[idx_plot][detail_range], 
                       mc_ci_high[idx_plot][detail_range], 
                       color=colors['monte_carlo'], alpha=0.2)

# Set Monte Carlo subplot style
inset_ax2.set_xlim(0, 60)
inset_ax2.set_ylim(-0.5, 5)
inset_ax2.set_title('Samples 0-60', fontsize=9, fontweight='bold')
inset_ax2.set_xlabel('Samples 0-60', fontsize=8, fontweight='bold')
inset_ax2.set_ylabel('UCS (MPa)', fontsize=8, fontweight='bold')
inset_ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
inset_ax2.tick_params(axis='both', labelsize=7, width=0.8, length=2)
inset_ax2.set_facecolor('#FAFAFA')

# Add straight arrows from Monte Carlo main plot to subplot
# Arrow 1: from main plot sample 0 to subplot point (0,-0.5)
ax2.annotate('', xy=(0, -0.5), xytext=(0, y_test[idx_plot][0]),
             xycoords=inset_ax2.transData, textcoords='data',
             arrowprops=dict(arrowstyle='->', color='red', alpha=0.7, lw=1.5))
# Arrow 2: from main plot sample 60 to subplot point (60,-0.5)
ax2.annotate('', xy=(60, -0.5), xytext=(60, y_test[idx_plot][60]),
             xycoords=inset_ax2.transData, textcoords='data',
             arrowprops=dict(arrowstyle='->', color='red', alpha=0.7, lw=1.5))

# 3. Detailed view of quantile regression subplot - using absolute coordinate positioning
# Create subplot, positioned from (10,5) to (90,20) in the main plot coordinate system
inset_ax3 = ax3.inset_axes([10, 5, 80, 15], transform=ax3.transData)

# Plot 0-60 sample data for quantile regression method
inset_ax3.plot(detail_x, y_test[idx_plot][detail_range], 'o', 
               color=colors['true'], markersize=6, alpha=0.8, 
               markeredgewidth=1.5, markeredgecolor='white')
inset_ax3.plot(detail_x, q50[idx_plot][detail_range], '-', 
               color=colors['quantile'], linewidth=1.5, alpha=0.9)
inset_ax3.fill_between(detail_x, q10[idx_plot][detail_range], 
                       q90[idx_plot][detail_range], 
                       color=colors['quantile'], alpha=0.2)

# Set quantile regression subplot style
inset_ax3.set_xlim(0, 60)
inset_ax3.set_ylim(-0.5, 5)
inset_ax3.set_title('Samples 0-60', fontsize=9, fontweight='bold')
inset_ax3.set_xlabel('Samples 0-60', fontsize=8, fontweight='bold')
inset_ax3.set_ylabel('UCS (MPa)', fontsize=8, fontweight='bold')
inset_ax3.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
inset_ax3.tick_params(axis='both', labelsize=7, width=0.8, length=2)
inset_ax3.set_facecolor('#FAFAFA')

# Add straight arrows from quantile regression main plot to subplot
# Arrow 1: from main plot sample 0 to subplot point (0,-0.5)
ax3.annotate('', xy=(0, -0.5), xytext=(0, y_test[idx_plot][0]),
             xycoords=inset_ax3.transData, textcoords='data',
             arrowprops=dict(arrowstyle='->', color='red', alpha=0.7, lw=1.5))
# Arrow 2: from main plot sample 60 to subplot point (60,-0.5)
ax3.annotate('', xy=(60, -0.5), xytext=(60, y_test[idx_plot][60]),
             xycoords=inset_ax3.transData, textcoords='data',
             arrowprops=dict(arrowstyle='->', color='red', alpha=0.7, lw=1.5))

# Remove annotations for sample positions 0 and 60 on main plot (per user request)

# Adjust subplot spacing
plt.tight_layout(pad=3.0)

# Save combined images
plt.savefig(os.path.join(uncertainty_dir, 'prediction_intervals_combined_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'prediction_intervals_combined_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'prediction_intervals_combined_enhanced.pdf'), 
            format='pdf', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# Save individual high-quality versions of each plot
# 1. Bootstrap prediction interval plot - enhanced version (with gradient color)
plt.figure(figsize=(14, 10))

# Add bottom gradient color fill
x_min, x_max = -0.5, len(y_test) - 0.5  # 扩展X轴范围以完全覆盖
x_range_single = np.linspace(x_min, x_max, 1000)  # 使用更密集的X点
y_min = 0
y_max = 25  # 渐变色填充到整个Y轴范围
gradient_height = np.linspace(y_min, y_max, 100)
for i, h in enumerate(gradient_height[:-1]):
    alpha = 0.01 + (0.08 * (1 - i / len(gradient_height)))  # From bottom 0.09 to top 0.01
    plt.fill_between(x_range_single, h, gradient_height[i+1], 
                     color=colors['bootstrap'], alpha=alpha, zorder=0)

plt.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=8, alpha=0.8, 
         label='Actual values', markeredgewidth=2, markeredgecolor='white', zorder=3)
plt.plot(np.arange(len(y_test)), boot_mean[idx_plot], '-', 
         color=colors['bootstrap'], linewidth=4, 
         label='Predicted mean', alpha=0.9, zorder=2)
plt.fill_between(np.arange(len(y_test)), boot_ci_low[idx_plot], boot_ci_high[idx_plot], 
                 color=colors['bootstrap'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval', zorder=1)

plt.xlabel('Test samples (sorted by actual values)', fontsize=24, fontweight='bold')
plt.ylabel('UCS (MPa)', fontsize=24, fontweight='bold')
plt.title('Bootstrap Prediction Intervals', fontsize=26, fontweight='bold', pad=25)
plt.xlim(x_min, x_max)  # Set X-axis range aligned with gradient color
plt.ylim(0, 25)  # Unified Y-axis range 0-25MPa
plt.grid(True, alpha=0.3, linestyle='--', linewidth=1.5, zorder=0.5)
plt.tick_params(axis='both', labelsize=20, width=2.5, length=8)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.set_facecolor('#FAFAFA')
legend = plt.legend(frameon=True, fancybox=True, shadow=True, 
                   fontsize=18, loc='upper left', 
                   facecolor='white', edgecolor='gray', framealpha=0.9)

# Add subplot showing detailed view of 0-60 samples - using absolute coordinate positioning
# Create subplot, positioned from (10,5) to (90,20) in the main plot coordinate system
inset_ax = ax.inset_axes([10, 5, 80, 15], transform=ax.transData)

# Plot 0-60 sample data in subplot
inset_ax.plot(np.arange(61), y_test[idx_plot][:61], 'o', 
              color=colors['true'], markersize=6, alpha=0.8, 
              markeredgewidth=1.5, markeredgecolor='white')
inset_ax.plot(np.arange(61), boot_mean[idx_plot][:61], '-', 
              color=colors['bootstrap'], linewidth=2, alpha=0.9)
inset_ax.fill_between(np.arange(61), boot_ci_low[idx_plot][:61], boot_ci_high[idx_plot][:61], 
                      color=colors['bootstrap'], alpha=colors['ci_alpha'])

inset_ax.set_xlim(0, 60)
inset_ax.set_ylim(-0.5, 5)
inset_ax.set_xlabel('Samples 0-60', fontsize=12, fontweight='bold')
inset_ax.set_ylabel('UCS (MPa)', fontsize=12, fontweight='bold')
inset_ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
inset_ax.tick_params(axis='both', labelsize=10)
inset_ax.set_facecolor('#FAFAFA')
for spine in inset_ax.spines.values():
    spine.set_linewidth(1.5)

# Add arrow: from main plot sample 0 to subplot point (0,-0.5)
ax.annotate('', xy=(0, -0.5), xytext=(0, y_test[idx_plot][0]),
            arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.8),
            xycoords=inset_ax.transData, textcoords='data')

# Add arrow: from main plot sample 60 to subplot point (60,-0.5)  
ax.annotate('', xy=(60, -0.5), xytext=(60, y_test[idx_plot][60]),
            arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.8),
            xycoords=inset_ax.transData, textcoords='data')

plt.tight_layout()
plt.savefig(os.path.join(uncertainty_dir, 'bootstrap_prediction_interval_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'bootstrap_prediction_interval_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# 2. Monte Carlo prediction interval plot - enhanced version (with gradient color)
plt.figure(figsize=(14, 10))

# Add bottom gradient color fill
for i, h in enumerate(gradient_height[:-1]):
    alpha = 0.01 + (0.08 * (1 - i / len(gradient_height)))  # From bottom 0.09 to top 0.01
    plt.fill_between(x_range_single, h, gradient_height[i+1], 
                     color=colors['monte_carlo'], alpha=alpha, zorder=0)

plt.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=8, alpha=0.8, 
         label='Actual values', markeredgewidth=2, markeredgecolor='white', zorder=3)
plt.plot(np.arange(len(y_test)), mc_mean[idx_plot], '-', 
         color=colors['monte_carlo'], linewidth=4, 
         label='Predicted mean', alpha=0.9, zorder=2)
plt.fill_between(np.arange(len(y_test)), mc_ci_low[idx_plot], mc_ci_high[idx_plot], 
                 color=colors['monte_carlo'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval', zorder=1)

plt.xlabel('Test samples (sorted by actual values)', fontsize=24, fontweight='bold')
plt.ylabel('UCS (MPa)', fontsize=24, fontweight='bold')
plt.title('Monte Carlo Prediction Intervals', fontsize=26, fontweight='bold', pad=25)
plt.xlim(x_min, x_max)  # Set X-axis range aligned with gradient color
plt.ylim(0, 25)  # Unified Y-axis range 0-25MPa
plt.grid(True, alpha=0.3, linestyle='--', linewidth=1.5, zorder=0.5)
plt.tick_params(axis='both', labelsize=20, width=2.5, length=8)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.set_facecolor('#FAFAFA')
legend = plt.legend(frameon=True, fancybox=True, shadow=True, 
                   fontsize=18, loc='upper left', 
                   facecolor='white', edgecolor='gray', framealpha=0.9)

# Add subplot showing detailed view of 0-60 samples - using absolute coordinate positioning
# Create subplot, positioned from (10,5) to (90,20) in the main plot coordinate system
inset_ax = ax.inset_axes([10, 5, 80, 15], transform=ax.transData)

# Plot 0-60 sample data in subplot
inset_ax.plot(np.arange(61), y_test[idx_plot][:61], 'o', 
              color=colors['true'], markersize=6, alpha=0.8, 
              markeredgewidth=1.5, markeredgecolor='white')
inset_ax.plot(np.arange(61), mc_mean[idx_plot][:61], '-', 
              color=colors['monte_carlo'], linewidth=2, alpha=0.9)
inset_ax.fill_between(np.arange(61), mc_ci_low[idx_plot][:61], mc_ci_high[idx_plot][:61], 
                      color=colors['monte_carlo'], alpha=colors['ci_alpha'])

inset_ax.set_xlim(0, 60)
inset_ax.set_ylim(-0.5, 5)
inset_ax.set_xlabel('Samples 0-60', fontsize=12, fontweight='bold')
inset_ax.set_ylabel('UCS (MPa)', fontsize=12, fontweight='bold')
inset_ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
inset_ax.tick_params(axis='both', labelsize=10)
inset_ax.set_facecolor('#FAFAFA')
for spine in inset_ax.spines.values():
    spine.set_linewidth(1.5)

# Add arrow: from main plot sample 0 to subplot point (0,-0.5)
ax.annotate('', xy=(0, -0.5), xytext=(0, y_test[idx_plot][0]),
            arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.8),
            xycoords=inset_ax.transData, textcoords='data')

# Add arrow: from main plot sample 60 to subplot point (60,-0.5)  
ax.annotate('', xy=(60, -0.5), xytext=(60, y_test[idx_plot][60]),
            arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.8),
            xycoords=inset_ax.transData, textcoords='data')

plt.tight_layout()
plt.savefig(os.path.join(uncertainty_dir, 'mc_prediction_interval_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'mc_prediction_interval_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# 3. Quantile regression prediction interval plot - enhanced version (with gradient color)
plt.figure(figsize=(14, 10))

# Add bottom gradient color fill
for i, h in enumerate(gradient_height[:-1]):
    alpha = 0.01 + (0.08 * (1 - i / len(gradient_height)))  # From bottom 0.09 to top 0.01
    plt.fill_between(x_range_single, h, gradient_height[i+1], 
                     color=colors['quantile'], alpha=alpha, zorder=0)

plt.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=8, alpha=0.8, 
         label='Actual values', markeredgewidth=2, markeredgecolor='white', zorder=3)
plt.plot(np.arange(len(y_test)), q50[idx_plot], '-', 
         color=colors['quantile'], linewidth=4, 
         label='Predicted median', alpha=0.9, zorder=2)
plt.fill_between(np.arange(len(y_test)), q10[idx_plot], q90[idx_plot], 
                 color=colors['quantile'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval', zorder=1)

plt.xlabel('Test samples (sorted by actual values)', fontsize=24, fontweight='bold')
plt.ylabel('UCS (MPa)', fontsize=24, fontweight='bold')
plt.title('Quantile Regression Intervals', fontsize=26, fontweight='bold', pad=25)
plt.xlim(x_min, x_max)  # Set X-axis range aligned with gradient color
plt.ylim(0, 25)  # Unified Y-axis range 0-25MPa
plt.grid(True, alpha=0.3, linestyle='--', linewidth=1.5, zorder=0.5)
plt.tick_params(axis='both', labelsize=20, width=2.5, length=8)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.set_facecolor('#FAFAFA')
legend = plt.legend(frameon=True, fancybox=True, shadow=True, 
                   fontsize=18, loc='upper left', 
                   facecolor='white', edgecolor='gray', framealpha=0.9)

# Add subplot showing detailed view of 0-60 samples - using absolute coordinate positioning
# Create subplot, positioned from (10,5) to (90,20) in the main plot coordinate system
inset_ax = ax.inset_axes([10, 5, 80, 15], transform=ax.transData)

# Plot 0-60 sample data in subplot
inset_ax.plot(np.arange(61), y_test[idx_plot][:61], 'o', 
              color=colors['true'], markersize=6, alpha=0.8, 
              markeredgewidth=1.5, markeredgecolor='white')
inset_ax.plot(np.arange(61), q50[idx_plot][:61], '-', 
              color=colors['quantile'], linewidth=2, alpha=0.9)
inset_ax.fill_between(np.arange(61), q10[idx_plot][:61], q90[idx_plot][:61], 
                      color=colors['quantile'], alpha=colors['ci_alpha'])

inset_ax.set_xlim(0, 60)
inset_ax.set_ylim(-0.5, 5)
inset_ax.set_xlabel('Samples 0-60', fontsize=12, fontweight='bold')
inset_ax.set_ylabel('UCS (MPa)', fontsize=12, fontweight='bold')
inset_ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
inset_ax.tick_params(axis='both', labelsize=10)
inset_ax.set_facecolor('#FAFAFA')
for spine in inset_ax.spines.values():
    spine.set_linewidth(1.5)

# Add arrow: from main plot sample 0 to subplot point (0,-0.5)
ax.annotate('', xy=(0, -0.5), xytext=(0, y_test[idx_plot][0]),
            arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.8),
            xycoords=inset_ax.transData, textcoords='data')

# Add arrow: from main plot sample 60 to subplot point (60,-0.5)  
ax.annotate('', xy=(60, -0.5), xytext=(60, y_test[idx_plot][60]),
            arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.8),
            xycoords=inset_ax.transData, textcoords='data')

plt.tight_layout()
plt.savefig(os.path.join(uncertainty_dir, 'quantile_regression_interval_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'quantile_regression_interval_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# Calculate and display interval coverage statistics
coverage_bootstrap = np.mean((y_test >= boot_ci_low) & (y_test <= boot_ci_high))
coverage_mc = np.mean((y_test >= mc_ci_low) & (y_test <= mc_ci_high))
coverage_qr = np.mean((y_test >= q10) & (y_test <= q90))

print(f"\nPrediction interval coverage statistics:")
print(f"Bootstrap method: {coverage_bootstrap:.3f} ({coverage_bootstrap*100:.1f}%)")
print(f"Monte Carlo method: {coverage_mc:.3f} ({coverage_mc*100:.1f}%)")
print(f"Quantile regression method: {coverage_qr:.3f} ({coverage_qr*100:.1f}%)")
print(f"Theoretical coverage: 0.800 (80.0%)")

# Save coverage statistics
coverage_stats = pd.DataFrame({
    'Method': ['Bootstrap', 'Monte Carlo', 'Quantile Regression', 'Theoretical'],
    'Coverage_Rate': [coverage_bootstrap, coverage_mc, coverage_qr, 0.8],
    'Coverage_Percentage': [coverage_bootstrap*100, coverage_mc*100, coverage_qr*100, 80.0]
})
coverage_csv = os.path.join(uncertainty_dir, 'prediction_interval_coverage_stats.csv')
coverage_stats.to_csv(coverage_csv, index=False)
print(f"Prediction interval coverage statistics saved: {coverage_csv}")

print("\nPrediction uncertainty evaluation completed: Bootstrap, MC, and quantile regression interval results have been output.")


# %%
# =========================
# Code Block 8: Prediction Uncertainty and Confidence Intervals
# - Bootstrap confidence intervals
# - Monte Carlo Dropout-style random forest approximation (through RF subsample/random seed resampling)
# - Quantile regression (approximated with GBR Quantile)
# =========================
print("\n" + "="*50)
print("Starting prediction uncertainty and confidence interval evaluation...")
print("="*50)

uncertainty_dir = os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL')
os.makedirs(uncertainty_dir, exist_ok=True)

## 8.1 使用已训练模型直接估计区间（基于树集合的经验分位）
print("\nUsing trained model to directly estimate prediction intervals (no retraining required)...")
try:
    intervals = model.predict_intervals_from_trained(X_test, quantiles=(0.1, 0.5, 0.9))
except AttributeError:
    # Compatibility for older environments: call from external function
    intervals = predict_intervals_from_trained_model(model, X_test, quantiles=(0.1, 0.5, 0.9))
boot_mean = intervals['mean']
boot_std = intervals['std']
boot_ci_low = intervals['q10']
boot_ci_high = intervals['q90']

boot_df = pd.DataFrame({
    'y_true': y_test,
    'y_pred_mean': boot_mean,
    'ci_low': boot_ci_low,
    'ci_high': boot_ci_high
})
boot_csv = os.path.join(uncertainty_dir, 'bootstrap_prediction_interval.csv')
boot_df.to_csv(boot_csv, index=False)
print(f"Empirical quantile intervals based on trained model saved: {boot_csv}")

## 8.2 Monte Carlo-like: Tree subset sampling using trained model (no retraining required)
print("\nExecuting Monte Carlo tree subset sampling (no retraining)...")
last_rf = model.models[-1]
n_trees = len(last_rf.estimators_)
rs_mc = np.random.RandomState(2025)
T = 50
subset_frac = 0.6
mc_preds = []
X_last = model.build_last_layer_input(X_test)
for t in range(T):
    idx = rs_mc.choice(n_trees, size=max(1, int(subset_frac*n_trees)), replace=False)
    pred_t = np.mean([last_rf.estimators_[i].predict(X_last) for i in idx], axis=0)
    # Inverse standardization
    pred_t = model.y_scaler.inverse_transform(pred_t.reshape(-1,1)).ravel()
    mc_preds.append(pred_t)

mc_preds = np.vstack(mc_preds)
mc_mean = mc_preds.mean(axis=0)
mc_std = mc_preds.std(axis=0, ddof=1)
mc_ci_low = np.quantile(mc_preds, 0.1, axis=0)
mc_ci_high = np.quantile(mc_preds, 0.9, axis=0)

mc_df = pd.DataFrame({
    'y_true': y_test,
    'y_pred_mean': mc_mean,
    'ci_low': mc_ci_low,
    'ci_high': mc_ci_high
})
mc_csv = os.path.join(uncertainty_dir, 'mc_prediction_interval.csv')
mc_df.to_csv(mc_csv, index=False)
print(f"Monte Carlo tree subset intervals saved: {mc_csv}")

# 8.3 Quantile regression (using GradientBoostingRegressor's Quantile loss as approximation)
print("\nTraining quantile regression model to obtain prediction quantile intervals...")
# Local import to avoid undefined errors when running only this code block
try:
    from sklearn.ensemble import GradientBoostingRegressor as _GBRQuantile
except Exception as _e:
    raise _e

q_models = {}
quantiles = [0.1, 0.5, 0.9]
for q in quantiles:
    gbr = _GBRQuantile(loss='quantile', alpha=q, random_state=42)
    gbr.fit(X_train, y_train)
    q_models[q] = gbr

q10 = q_models[0.1].predict(X_test)
q50 = q_models[0.5].predict(X_test)
q90 = q_models[0.9].predict(X_test)

qr_df = pd.DataFrame({
    'y_true': y_test,
    'q10': q10,
    'q50': q50,
    'q90': q90
})
qr_csv = os.path.join(uncertainty_dir, 'quantile_regression_intervals.csv')

# Add exception handling and file permission checking
try:
    # 检查文件是否被占用，如果是则尝试删除
    if os.path.exists(qr_csv):
        try:
            os.remove(qr_csv)
        except PermissionError:
            # If file is in use, add timestamp suffix
            import time
            timestamp = int(time.time())
            qr_csv = os.path.join(uncertainty_dir, f'quantile_regression_intervals_{timestamp}.csv')
    
    qr_df.to_csv(qr_csv, index=False)
    print(f"Quantile regression intervals saved: {qr_csv}")
except PermissionError as e:
    print(f"Permission error: {e}")
    print("Please check if the file is being used by another program, or try running as administrator")
    # Try saving to temporary directory
    import tempfile
    temp_dir = tempfile.gettempdir()
    temp_csv = os.path.join(temp_dir, 'quantile_regression_intervals_temp.csv')
    qr_df.to_csv(temp_csv, index=False)
    print(f"Saved to temporary directory: {temp_csv}")
except Exception as e:
    print(f"Error occurred while saving file: {e}")
    print("Data calculation completed, but unable to save to file")

# Plot three types of prediction interval graphs - SCI-level enhanced version (with gradient color bottom fill)
idx_plot = np.argsort(y_test)  # For better visualization

# Import gradient color related modules
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as patches

# Define professional color scheme
colors = {
    'true': '#2C3E50',
    'bootstrap': '#3498DB', 
    'monte_carlo': '#E74C3C',
    'quantile': '#27AE60',
    'ci_alpha': 0.25
}

# Create gradient color mapping
def create_gradient_colormap(base_color, alpha_range=(0.05, 0.3)):
    """Create gradient color mapping from transparent to specified color"""
    colors_list = [(base_color, alpha_range[0]), (base_color, alpha_range[1])]
    n_bins = 100
    cmap = LinearSegmentedColormap.from_list('gradient', colors_list, N=n_bins)
    return cmap

# Create three-subplot layout
fig, axes = plt.subplots(1, 3, figsize=(24, 8))

# 1. Bootstrap prediction interval plot
ax1 = axes[0]

# Add bottom gradient color fill
x_min, x_max = -0.5, len(y_test) - 0.5  # Extend X-axis range for complete coverage
x_range = np.linspace(x_min, x_max, 1000)  # Use denser X points
y_min = 0
y_max = 25  # Gradient color fill to entire Y-axis range
gradient_height = np.linspace(y_min, y_max, 100)
for i, h in enumerate(gradient_height[:-1]):
    alpha = 0.01 + (0.08 * (1 - i / len(gradient_height)))  # From bottom 0.09 to top 0.01
    ax1.fill_between(x_range, h, gradient_height[i+1], 
                     color=colors['bootstrap'], alpha=alpha, zorder=0)

ax1.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=6, alpha=0.8, 
         label='Actual values', markeredgewidth=1, markeredgecolor='white', zorder=3)
ax1.plot(np.arange(len(y_test)), boot_mean[idx_plot], '-', 
         color=colors['bootstrap'], linewidth=3, 
         label='Predicted mean', alpha=0.9, zorder=2)
ax1.fill_between(np.arange(len(y_test)), boot_ci_low[idx_plot], boot_ci_high[idx_plot], 
                 color=colors['bootstrap'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval', zorder=1)

ax1.set_xlabel('Test samples (sorted by actual values)', fontsize=20, fontweight='bold')
ax1.set_ylabel('UCS (MPa)', fontsize=20, fontweight='bold')
ax1.set_title('Bootstrap Prediction Intervals', fontsize=22, fontweight='bold', pad=20)
ax1.set_xlim(x_min, x_max)  # Set X-axis range aligned with gradient color
ax1.set_ylim(0, 25)  # Unified Y-axis range to 0-25MPa
ax1.grid(True, alpha=0.3, linestyle='--', linewidth=1, zorder=0.5)
ax1.tick_params(axis='both', labelsize=16, width=2, length=6)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.spines['left'].set_linewidth(2)
ax1.spines['bottom'].set_linewidth(2)
ax1.set_facecolor('#FAFAFA')
legend1 = ax1.legend(frameon=True, fancybox=True, shadow=True, 
                     fontsize=14, loc='upper left', 
                     facecolor='white', edgecolor='gray', framealpha=0.9)

# 2. Monte Carlo prediction interval plot
ax2 = axes[1]

# Add bottom gradient color fill
for i, h in enumerate(gradient_height[:-1]):
    alpha = 0.01 + (0.08 * (1 - i / len(gradient_height)))  # From bottom 0.09 to top 0.01
    ax2.fill_between(x_range, h, gradient_height[i+1], 
                     color=colors['monte_carlo'], alpha=alpha, zorder=0)

ax2.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=6, alpha=0.8, 
         label='Actual values', markeredgewidth=1, markeredgecolor='white', zorder=3)
ax2.plot(np.arange(len(y_test)), mc_mean[idx_plot], '-', 
         color=colors['monte_carlo'], linewidth=3, 
         label='Predicted mean', alpha=0.9, zorder=2)
ax2.fill_between(np.arange(len(y_test)), mc_ci_low[idx_plot], mc_ci_high[idx_plot], 
                 color=colors['monte_carlo'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval', zorder=1)

ax2.set_xlabel('Test samples (sorted by actual values)', fontsize=20, fontweight='bold')
ax2.set_ylabel('UCS (MPa)', fontsize=20, fontweight='bold')
ax2.set_title('Monte Carlo Prediction Intervals', fontsize=22, fontweight='bold', pad=20)
ax2.set_xlim(x_min, x_max)  # Set X-axis range aligned with gradient color
ax2.set_ylim(0, 25)  # Unified Y-axis range to 0-25MPa
ax2.grid(True, alpha=0.3, linestyle='--', linewidth=1, zorder=0.5)
ax2.tick_params(axis='both', labelsize=16, width=2, length=6)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.spines['left'].set_linewidth(2)
ax2.spines['bottom'].set_linewidth(2)
ax2.set_facecolor('#FAFAFA')
legend2 = ax2.legend(frameon=True, fancybox=True, shadow=True, 
                     fontsize=14, loc='upper left', 
                     facecolor='white', edgecolor='gray', framealpha=0.9)

# 3. Quantile regression prediction interval plot
ax3 = axes[2]

# Add bottom gradient color fill
for i, h in enumerate(gradient_height[:-1]):
    alpha = 0.01 + (0.08 * (1 - i / len(gradient_height)))  # From bottom 0.09 to top 0.01
    ax3.fill_between(x_range, h, gradient_height[i+1], 
                     color=colors['quantile'], alpha=alpha, zorder=0)

ax3.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=6, alpha=0.8, 
         label='Actual values', markeredgewidth=1, markeredgecolor='white', zorder=3)
ax3.plot(np.arange(len(y_test)), q50[idx_plot], '-', 
         color=colors['quantile'], linewidth=3, 
         label='Predicted median', alpha=0.9, zorder=2)
ax3.fill_between(np.arange(len(y_test)), q10[idx_plot], q90[idx_plot], 
                 color=colors['quantile'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval', zorder=1)

ax3.set_xlabel('Test samples (sorted by actual values)', fontsize=20, fontweight='bold')
ax3.set_ylabel('UCS (MPa)', fontsize=20, fontweight='bold')
ax3.set_title('Quantile Regression Intervals', fontsize=22, fontweight='bold', pad=20)
ax3.set_xlim(x_min, x_max)  # Set X-axis range aligned with gradient color
ax3.set_ylim(0, 25)  # Unified Y-axis range to 0-25MPa
ax3.grid(True, alpha=0.3, linestyle='--', linewidth=1, zorder=0.5)
ax3.tick_params(axis='both', labelsize=16, width=2, length=6)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)
ax3.spines['left'].set_linewidth(2)
ax3.spines['bottom'].set_linewidth(2)
ax3.set_facecolor('#FAFAFA')
legend3 = ax3.legend(frameon=True, fancybox=True, shadow=True, 
                     fontsize=14, loc='upper left', 
                     facecolor='white', edgecolor='gray', framealpha=0.9)

# Add detailed views for 0-60 samples for each subplot
from matplotlib.patches import ConnectionPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# Define range for 0-60 samples
detail_range = slice(0, 61)  # Samples 0 to 60
detail_x = np.arange(61)

# 1. Bootstrap subplot detailed view - using absolute coordinate positioning
from matplotlib.transforms import Bbox
# Create subplot, positioned at (10,5) to (90,20) in main plot coordinate system
inset_ax1 = ax1.inset_axes([10, 5, 80, 15], transform=ax1.transData)

# Plot Bootstrap method 0-60 sample data
inset_ax1.plot(detail_x, y_test[idx_plot][detail_range], 'o', 
               color=colors['true'], markersize=6, alpha=0.8, 
               markeredgewidth=1.5, markeredgecolor='white')
inset_ax1.plot(detail_x, boot_mean[idx_plot][detail_range], '-', 
               color=colors['bootstrap'], linewidth=1.5, alpha=0.9)
inset_ax1.fill_between(detail_x, boot_ci_low[idx_plot][detail_range], 
                       boot_ci_high[idx_plot][detail_range], 
                       color=colors['bootstrap'], alpha=0.2)

# Set Bootstrap subplot style
inset_ax1.set_xlim(0, 60)
inset_ax1.set_ylim(-0.5, 5)
inset_ax1.set_title('Samples 0-60', fontsize=22, fontweight='bold')
inset_ax1.set_xlabel('Samples 0-60', fontsize=20, fontweight='bold')
inset_ax1.set_ylabel('UCS (MPa)', fontsize=20, fontweight='bold')
inset_ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
inset_ax1.tick_params(axis='both', labelsize=16, width=0.8, length=2)
inset_ax1.set_facecolor('#FAFAFA')

# Add straight arrows from Bootstrap main plot to subplot
# Arrow 1: from main plot sample 0 to subplot point (0,-0.5)
ax1.annotate('', xy=(0, -0.5), xytext=(0, y_test[idx_plot][0]),
             xycoords=inset_ax1.transData, textcoords='data',
             arrowprops=dict(arrowstyle='->', color='red', alpha=0.7, lw=1.5))
# Arrow 2: from main plot sample 60 to subplot point (60,-0.5)
ax1.annotate('', xy=(60, -0.5), xytext=(60, 0),
             xycoords=inset_ax1.transData, textcoords='data',
             arrowprops=dict(arrowstyle='->', color='red', alpha=0.7, lw=1.5))

# 2. Monte Carlo subplot detailed view - using absolute coordinate positioning
# Create subplot, positioned at (10,5) to (90,20) in main plot coordinate system
inset_ax2 = ax2.inset_axes([10, 5, 80, 15], transform=ax2.transData)

# Plot Monte Carlo method 0-60 sample data
inset_ax2.plot(detail_x, y_test[idx_plot][detail_range], 'o', 
               color=colors['true'], markersize=6, alpha=0.8, 
               markeredgewidth=1.5, markeredgecolor='white')
inset_ax2.plot(detail_x, mc_mean[idx_plot][detail_range], '-', 
               color=colors['monte_carlo'], linewidth=1.5, alpha=0.9)
inset_ax2.fill_between(detail_x, mc_ci_low[idx_plot][detail_range], 
                       mc_ci_high[idx_plot][detail_range], 
                       color=colors['monte_carlo'], alpha=0.2)

# Set Monte Carlo subplot style
inset_ax2.set_xlim(0, 60)
inset_ax2.set_ylim(-0.5, 5)
inset_ax2.set_title('Samples 0-60', fontsize=22, fontweight='bold')
inset_ax2.set_xlabel('Samples 0-60', fontsize=20, fontweight='bold')
inset_ax2.set_ylabel('UCS (MPa)', fontsize=20, fontweight='bold')
inset_ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
inset_ax2.tick_params(axis='both', labelsize=16, width=0.8, length=2)
inset_ax2.set_facecolor('#FAFAFA')

# Add straight arrows from Monte Carlo main plot to subplot
# Arrow 1: from main plot sample 0 to subplot point (0,-0.5)
ax2.annotate('', xy=(0, -0.5), xytext=(0, y_test[idx_plot][0]),
             xycoords=inset_ax2.transData, textcoords='data',
             arrowprops=dict(arrowstyle='->', color='red', alpha=0.7, lw=1.5))
# Arrow 2: from main plot sample 60 to subplot point (60,-0.5)
ax2.annotate('', xy=(60, -0.5), xytext=(60, 0),
             xycoords=inset_ax2.transData, textcoords='data',
             arrowprops=dict(arrowstyle='->', color='red', alpha=0.7, lw=1.5))

# 3. Quantile regression subplot detailed view - using absolute coordinate positioning
# Create subplot, positioned at (10,5) to (90,20) in main plot coordinate system
inset_ax3 = ax3.inset_axes([10, 5, 80, 15], transform=ax3.transData)

# Plot quantile regression method 0-60 sample data
inset_ax3.plot(detail_x, y_test[idx_plot][detail_range], 'o', 
               color=colors['true'], markersize=6, alpha=0.8, 
               markeredgewidth=1.5, markeredgecolor='white')
inset_ax3.plot(detail_x, q50[idx_plot][detail_range], '-', 
               color=colors['quantile'], linewidth=1.5, alpha=0.9)
inset_ax3.fill_between(detail_x, q10[idx_plot][detail_range], 
                       q90[idx_plot][detail_range], 
                       color=colors['quantile'], alpha=0.2)

# Set quantile regression subplot style
inset_ax3.set_xlim(0, 60)
inset_ax3.set_ylim(-0.5, 5)
inset_ax3.set_title('Samples 0-60', fontsize=22, fontweight='bold')
inset_ax3.set_xlabel('Samples 0-60', fontsize=20, fontweight='bold')
inset_ax3.set_ylabel('UCS (MPa)', fontsize=20, fontweight='bold')
inset_ax3.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
inset_ax3.tick_params(axis='both', labelsize=16, width=0.8, length=2)
inset_ax3.set_facecolor('#FAFAFA')

# Add straight arrows from quantile regression main plot to subplot
# Arrow 1: from main plot sample 0 to subplot point (0,-0.5)
ax3.annotate('', xy=(0, -0.5), xytext=(0, y_test[idx_plot][0]),
             xycoords=inset_ax3.transData, textcoords='data',
             arrowprops=dict(arrowstyle='->', color='red', alpha=0.7, lw=1.5))
# Arrow 2: from main plot sample 60 to subplot point (60,-0.5)
ax3.annotate('', xy=(60, -0.5), xytext=(60, 0),
             xycoords=inset_ax3.transData, textcoords='data',
             arrowprops=dict(arrowstyle='->', color='red', alpha=0.7, lw=1.5))

# Remove annotations for sample positions 0 and 60 on main plot (per user request)

# Adjust subplot spacing
plt.tight_layout(pad=3.0)

# Save combined images
plt.savefig(os.path.join(uncertainty_dir, 'prediction_intervals_combined_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'prediction_intervals_combined_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'prediction_intervals_combined_enhanced.pdf'), 
            format='pdf', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# Save each high-quality version separately
# 1. Bootstrap prediction interval plot - enhanced version (with gradient color)
plt.figure(figsize=(14, 10))

# Add bottom gradient color fill
x_min, x_max = -0.5, len(y_test) - 0.5  # Extend X-axis range for complete coverage
x_range_single = np.linspace(x_min, x_max, 1000)  # Use denser X points
y_min = 0
y_max = 25  # Gradient color fill to entire Y-axis range
gradient_height = np.linspace(y_min, y_max, 100)
for i, h in enumerate(gradient_height[:-1]):
    alpha = 0.01 + (0.08 * (1 - i / len(gradient_height)))  # 从底部0.09到顶部0.01
    plt.fill_between(x_range_single, h, gradient_height[i+1], 
                     color=colors['bootstrap'], alpha=alpha, zorder=0)

plt.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=8, alpha=0.8, 
         label='Actual values', markeredgewidth=2, markeredgecolor='white', zorder=3)
plt.plot(np.arange(len(y_test)), boot_mean[idx_plot], '-', 
         color=colors['bootstrap'], linewidth=4, 
         label='Predicted mean', alpha=0.9, zorder=2)
plt.fill_between(np.arange(len(y_test)), boot_ci_low[idx_plot], boot_ci_high[idx_plot], 
                 color=colors['bootstrap'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval', zorder=1)

plt.xlabel('Test samples (sorted by actual values)', fontsize=24, fontweight='bold')
plt.ylabel('UCS (MPa)', fontsize=24, fontweight='bold')
plt.title('Bootstrap Prediction Intervals', fontsize=26, fontweight='bold', pad=25)
plt.xlim(x_min, x_max)  # Set X-axis range aligned with gradient color
plt.ylim(0, 25)  # Unified Y-axis range to 0-25MPa
plt.grid(True, alpha=0.3, linestyle='--', linewidth=1.5, zorder=0.5)
plt.tick_params(axis='both', labelsize=20, width=2.5, length=8)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.set_facecolor('#FAFAFA')
legend = plt.legend(frameon=True, fancybox=True, shadow=True, 
                   fontsize=18, loc='upper left', 
                   facecolor='white', edgecolor='gray', framealpha=0.9)

# Add subplot showing detailed view of 0-60 samples - using absolute coordinate positioning
# Create subplot, positioned at (10,5) to (90,20) in main plot coordinate system
inset_ax = ax.inset_axes([10, 5, 80, 15], transform=ax.transData)

# Plot 0-60 sample data in subplot
inset_ax.plot(np.arange(61), y_test[idx_plot][:61], 'o', 
              color=colors['true'], markersize=6, alpha=0.8, 
              markeredgewidth=1.5, markeredgecolor='white')
inset_ax.plot(np.arange(61), boot_mean[idx_plot][:61], '-', 
              color=colors['bootstrap'], linewidth=2, alpha=0.9)
inset_ax.fill_between(np.arange(61), boot_ci_low[idx_plot][:61], boot_ci_high[idx_plot][:61], 
                      color=colors['bootstrap'], alpha=colors['ci_alpha'])

inset_ax.set_xlim(0, 60)
inset_ax.set_ylim(-0.5, 5)
inset_ax.set_xlabel('Samples 0-60', fontsize=24, fontweight='bold')
inset_ax.set_ylabel('UCS (MPa)', fontsize=24, fontweight='bold')
inset_ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
inset_ax.tick_params(axis='both', labelsize=20)
inset_ax.set_facecolor('#FAFAFA')
for spine in inset_ax.spines.values():
    spine.set_linewidth(1.5)

# Add arrow: from main plot sample 0 to subplot point (0,-0.5)
ax.annotate('', xy=(0, -0.5), xytext=(0, y_test[idx_plot][0]),
            arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.8),
            xycoords=inset_ax.transData, textcoords='data')

# Add arrow: from main plot sample 60 to subplot point (60,-0.5)  
ax.annotate('', xy=(60, -0.5), xytext=(60, 0),
            arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.8),
            xycoords=inset_ax.transData, textcoords='data')

plt.tight_layout()
plt.savefig(os.path.join(uncertainty_dir, 'bootstrap_prediction_interval_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'bootstrap_prediction_interval_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# 2. Monte Carlo prediction interval plot - enhanced version (with gradient color)
plt.figure(figsize=(14, 10))

# Add bottom gradient color fill
for i, h in enumerate(gradient_height[:-1]):
    alpha = 0.01 + (0.08 * (1 - i / len(gradient_height)))  # From bottom 0.09 to top 0.01
    plt.fill_between(x_range_single, h, gradient_height[i+1], 
                     color=colors['monte_carlo'], alpha=alpha, zorder=0)

plt.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=8, alpha=0.8, 
         label='Actual values', markeredgewidth=2, markeredgecolor='white', zorder=3)
plt.plot(np.arange(len(y_test)), mc_mean[idx_plot], '-', 
         color=colors['monte_carlo'], linewidth=4, 
         label='Predicted mean', alpha=0.9, zorder=2)
plt.fill_between(np.arange(len(y_test)), mc_ci_low[idx_plot], mc_ci_high[idx_plot], 
                 color=colors['monte_carlo'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval', zorder=1)

plt.xlabel('Test samples (sorted by actual values)', fontsize=24, fontweight='bold')
plt.ylabel('UCS (MPa)', fontsize=24, fontweight='bold')
plt.title('Monte Carlo Prediction Intervals', fontsize=26, fontweight='bold', pad=25)
plt.xlim(x_min, x_max)  # Set X-axis range aligned with gradient color
plt.ylim(0, 25)  # Unified Y-axis range to 0-25MPa
plt.grid(True, alpha=0.3, linestyle='--', linewidth=1.5, zorder=0.5)
plt.tick_params(axis='both', labelsize=20, width=2.5, length=8)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.set_facecolor('#FAFAFA')
legend = plt.legend(frameon=True, fancybox=True, shadow=True, 
                   fontsize=18, loc='upper left', 
                   facecolor='white', edgecolor='gray', framealpha=0.9)

# Add subplot showing detailed view of 0-60 samples - using absolute coordinate positioning
# Create subplot, positioned at (10,5) to (90,20) in main plot coordinate system
inset_ax = ax.inset_axes([10, 5, 80, 15], transform=ax.transData)

# Plot 0-60 sample data in subplot
inset_ax.plot(np.arange(61), y_test[idx_plot][:61], 'o', 
              color=colors['true'], markersize=6, alpha=0.8, 
              markeredgewidth=1.5, markeredgecolor='white')
inset_ax.plot(np.arange(61), mc_mean[idx_plot][:61], '-', 
              color=colors['monte_carlo'], linewidth=2, alpha=0.9)
inset_ax.fill_between(np.arange(61), mc_ci_low[idx_plot][:61], mc_ci_high[idx_plot][:61], 
                      color=colors['monte_carlo'], alpha=colors['ci_alpha'])

inset_ax.set_xlim(0, 60)
inset_ax.set_ylim(-0.5, 5)
inset_ax.set_xlabel('Samples 0-60', fontsize=24, fontweight='bold')
inset_ax.set_ylabel('UCS (MPa)', fontsize=24, fontweight='bold')
inset_ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
inset_ax.tick_params(axis='both', labelsize=20)
inset_ax.set_facecolor('#FAFAFA')
for spine in inset_ax.spines.values():
    spine.set_linewidth(1.5)

# Add arrow: from main plot sample 0 to subplot point (0,-0.5)
ax.annotate('', xy=(0, -0.5), xytext=(0, y_test[idx_plot][0]),
            arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.8),
            xycoords=inset_ax.transData, textcoords='data')

# Add arrow: from main plot sample 60 to subplot point (60,-0.5)  
ax.annotate('', xy=(60, -0.5), xytext=(60, 0),
            arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.8),
            xycoords=inset_ax.transData, textcoords='data')

plt.tight_layout()
plt.savefig(os.path.join(uncertainty_dir, 'mc_prediction_interval_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'mc_prediction_interval_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# 3. Quantile regression prediction interval plot - enhanced version (with gradient color)
plt.figure(figsize=(14, 10))

# Add bottom gradient color fill
for i, h in enumerate(gradient_height[:-1]):
    alpha = 0.01 + (0.08 * (1 - i / len(gradient_height)))  # From bottom 0.09 to top 0.01
    plt.fill_between(x_range_single, h, gradient_height[i+1], 
                     color=colors['quantile'], alpha=alpha, zorder=0)

plt.plot(np.arange(len(y_test)), y_test[idx_plot], 'o', 
         color=colors['true'], markersize=8, alpha=0.8, 
         label='Actual values', markeredgewidth=2, markeredgecolor='white', zorder=3)
plt.plot(np.arange(len(y_test)), q50[idx_plot], '-', 
         color=colors['quantile'], linewidth=4, 
         label='Predicted median', alpha=0.9, zorder=2)
plt.fill_between(np.arange(len(y_test)), q10[idx_plot], q90[idx_plot], 
                 color=colors['quantile'], alpha=colors['ci_alpha'], 
                 label='80% Prediction interval', zorder=1)

plt.xlabel('Test samples (sorted by actual values)', fontsize=24, fontweight='bold')
plt.ylabel('UCS (MPa)', fontsize=24, fontweight='bold')
plt.title('Quantile Regression Intervals', fontsize=26, fontweight='bold', pad=25)
plt.xlim(x_min, x_max)  # Set X-axis range aligned with gradient color
plt.ylim(0, 25)  # Unified Y-axis range to 0-25MPa
plt.grid(True, alpha=0.3, linestyle='--', linewidth=1.5, zorder=0.5)
plt.tick_params(axis='both', labelsize=20, width=2.5, length=8)
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.set_facecolor('#FAFAFA')
legend = plt.legend(frameon=True, fancybox=True, shadow=True, 
                   fontsize=18, loc='upper left', 
                   facecolor='white', edgecolor='gray', framealpha=0.9)

# Add subplot showing detailed view of 0-60 samples - using absolute coordinate positioning
# Create subplot, positioned at (10,5) to (90,20) in main plot coordinate system
inset_ax = ax.inset_axes([10, 5, 80, 15], transform=ax.transData)

# Plot 0-60 sample data in subplot
inset_ax.plot(np.arange(61), y_test[idx_plot][:61], 'o', 
              color=colors['true'], markersize=6, alpha=0.8, 
              markeredgewidth=1.5, markeredgecolor='white')
inset_ax.plot(np.arange(61), q50[idx_plot][:61], '-', 
              color=colors['quantile'], linewidth=2, alpha=0.9)
inset_ax.fill_between(np.arange(61), q10[idx_plot][:61], q90[idx_plot][:61], 
                      color=colors['quantile'], alpha=colors['ci_alpha'])

inset_ax.set_xlim(0, 60)
inset_ax.set_ylim(-0.5, 5)
inset_ax.set_xlabel('Samples 0-60', fontsize=24, fontweight='bold')
inset_ax.set_ylabel('UCS (MPa)', fontsize=24, fontweight='bold')
inset_ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
inset_ax.tick_params(axis='both', labelsize=20)
inset_ax.set_facecolor('#FAFAFA')
for spine in inset_ax.spines.values():
    spine.set_linewidth(1.5)

# Add arrow: from main plot sample 0 to subplot point (0,-0.5)
ax.annotate('', xy=(0, -0.5), xytext=(0, y_test[idx_plot][0]),
            arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.8),
            xycoords=inset_ax.transData, textcoords='data')

# Add arrow: from main plot sample 60 to subplot point (60,-0.5)  
ax.annotate('', xy=(60, -0.5), xytext=(60, 0),
            arrowprops=dict(arrowstyle='->', color='red', lw=2, alpha=0.8),
            xycoords=inset_ax.transData, textcoords='data')

plt.tight_layout()
plt.savefig(os.path.join(uncertainty_dir, 'quantile_regression_interval_enhanced.tiff'), 
            dpi=600, format='tiff', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.savefig(os.path.join(uncertainty_dir, 'quantile_regression_interval_enhanced.png'), 
            dpi=600, format='png', bbox_inches='tight', 
            facecolor='white', edgecolor='none')
plt.show()
plt.close()

# Calculate and display interval coverage statistics
coverage_bootstrap = np.mean((y_test >= boot_ci_low) & (y_test <= boot_ci_high))
coverage_mc = np.mean((y_test >= mc_ci_low) & (y_test <= mc_ci_high))
coverage_qr = np.mean((y_test >= q10) & (y_test <= q90))

print(f"\nPrediction interval coverage statistics:")
print(f"Bootstrap method: {coverage_bootstrap:.3f} ({coverage_bootstrap*100:.1f}%)")
print(f"Monte Carlo method: {coverage_mc:.3f} ({coverage_mc*100:.1f}%)")
print(f"Quantile regression method: {coverage_qr:.3f} ({coverage_qr*100:.1f}%)")
print(f"Theoretical coverage: 0.800 (80.0%)")

# Save coverage statistics
coverage_stats = pd.DataFrame({
    'Method': ['Bootstrap', 'Monte Carlo', 'Quantile Regression', 'Theoretical'],
    'Coverage_Rate': [coverage_bootstrap, coverage_mc, coverage_qr, 0.8],
    'Coverage_Percentage': [coverage_bootstrap*100, coverage_mc*100, coverage_qr*100, 80.0]
})
coverage_csv = os.path.join(uncertainty_dir, 'prediction_interval_coverage_stats.csv')
coverage_stats.to_csv(coverage_csv, index=False)
print(f"Prediction interval coverage statistics saved: {coverage_csv}")

print("\nPrediction uncertainty evaluation completed: Bootstrap, MC, and quantile regression interval results have been output.")


# %% [markdown]
# # Alkali Activation Effect

# %%
# =============================================================================
# 9. Alkali Activator Type Effect Analysis: NaOH vs NaOH+Na2SiO3
# =============================================================================
print("\n" + "="*80)
print("9. Alkali Activator Type Effect Analysis: NaOH Only vs NaOH+Na2SiO3 Combined")
print("="*80)

# 创建输出目录
output_dir = r'C:\JunzanLi_project\Stabilized Soils\MODEL_TRAINED\DEEP_FOREST_MODEL'
alkali_effect_dir = os.path.join(output_dir, 'alkali_activator_effect_analysis')
os.makedirs(alkali_effect_dir, exist_ok=True)

# 定义专业配色方案
alkali_colors = {
    'naoh_only': '#E74C3C',      # Red - NaOH only activation
    'naoh_silicate': '#2E86AB',   # Blue - NaOH+Na2SiO3 combined activation
    'improvement': '#27AE60',     # Green - improvement effect
    'background': '#ffffff',      # Background color
    'grid': '#E0E0E0',           # Grid color
    'text': '#2C3E50'            # Text color
}

# Identify activator types from data
# Assumes data contains NaOH and Na2SiO3 content information
# Adjust according to actual data column names
print("Analyzing activator combinations in data...")

# Reload complete dataset for activator analysis
import pandas as pd
full_data = pd.read_excel(data_loader.data_path)  # 获取包含所有列的原始数据

# Check data column names
print(f"Data columns: {list(full_data.columns)}")

# Create activator type identification
# Assumes Na2SiO3 content = 0 for NaOH only activation, >0 for combined activation
if 'Na2SiO3' in full_data.columns:
    naoh_only_mask = full_data['Na2SiO3'] == 0
    combined_mask = full_data['Na2SiO3'] > 0
elif 'Sodium silicate' in full_data.columns:
    naoh_only_mask = full_data['Sodium silicate'] == 0
    combined_mask = full_data['Sodium silicate'] > 0
elif 'Na2SiO3 (%)' in full_data.columns:
    naoh_only_mask = full_data['Na2SiO3 (%)'] == 0
    combined_mask = full_data['Na2SiO3 (%)'] > 0
else:
    # If no explicit Na2SiO3 column, group based on NaOH content
    naoh_col = 'NaOH' if 'NaOH' in full_data.columns else 'NaOH(%)'
    naoh_median = full_data[naoh_col].median()
    naoh_only_mask = full_data[naoh_col] <= naoh_median
    combined_mask = full_data[naoh_col] > naoh_median
    print("Note: Na2SiO3 column not found, grouping based on NaOH content median")

# Separate data for two activator types
naoh_only_data = full_data[naoh_only_mask]
combined_data = full_data[combined_mask]

print(f"NaOH-only activation samples: {len(naoh_only_data)}")
print(f"NaOH+Na2SiO3 combined activation samples: {len(combined_data)}")

if len(naoh_only_data) > 0 and len(combined_data) > 0:
    # Calculate UCS statistical features
    naoh_only_ucs = naoh_only_data['UCS(MPa)'].values
    combined_ucs = combined_data['UCS(MPa)'].values
    
    # Basic statistics
    stats_comparison = pd.DataFrame({
        'Activator_Type': ['NaOH_Only', 'NaOH_Na2SiO3_Combined'],
        'Sample_Count': [len(naoh_only_ucs), len(combined_ucs)],
        'Mean_UCS_MPa': [np.mean(naoh_only_ucs), np.mean(combined_ucs)],
        'Std_UCS_MPa': [np.std(naoh_only_ucs), np.std(combined_ucs)],
        'Min_UCS_MPa': [np.min(naoh_only_ucs), np.min(combined_ucs)],
        'Max_UCS_MPa': [np.max(naoh_only_ucs), np.max(combined_ucs)],
        'Median_UCS_MPa': [np.median(naoh_only_ucs), np.median(combined_ucs)],
        'Q25_UCS_MPa': [np.percentile(naoh_only_ucs, 25), np.percentile(combined_ucs, 25)],
        'Q75_UCS_MPa': [np.percentile(naoh_only_ucs, 75), np.percentile(combined_ucs, 75)]
    })
    
    # Calculate effect differences
    mean_improvement = np.mean(combined_ucs) - np.mean(naoh_only_ucs)
    relative_improvement = (mean_improvement / np.mean(naoh_only_ucs)) * 100
    
    print(f"\nActivator effect analysis results:")
    print(f"NaOH-only activation average UCS: {np.mean(naoh_only_ucs):.2f} ± {np.std(naoh_only_ucs):.2f} MPa")
    print(f"NaOH+Na2SiO3 combined activation average UCS: {np.mean(combined_ucs):.2f} ± {np.std(combined_ucs):.2f} MPa")
    print(f"Absolute improvement effect: {mean_improvement:.2f} MPa")
    print(f"Relative improvement effect: {relative_improvement:.1f}%")
    
    # Statistical significance test
    from scipy import stats as scipy_stats
    t_stat, p_value = scipy_stats.ttest_ind(combined_ucs, naoh_only_ucs)
    effect_size = (np.mean(combined_ucs) - np.mean(naoh_only_ucs)) / np.sqrt((np.var(combined_ucs) + np.var(naoh_only_ucs)) / 2)
    
    print(f"\nStatistical significance test:")
    print(f"t-statistic: {t_stat:.3f}")
    print(f"p-value: {p_value:.6f}")
    print(f"Cohen's d (effect size): {effect_size:.3f}")
    
    if p_value < 0.001:
        significance = "Highly Significant (p < 0.001)"
    elif p_value < 0.01:
        significance = "Very Significant (p < 0.01)"
    elif p_value < 0.05:
        significance = "Significant (p < 0.05)"
    else:
        significance = "Not Significant (p >= 0.05)"
    
    print(f"Significance level: {significance}")
    
    # Use trained model for prediction comparison
    print(f"\nUsing deep forest model for activator effect prediction...")
    
    # Prepare feature data for two activator types
    X_naoh_only = naoh_only_data[feature_names].values
    X_combined = combined_data[feature_names].values
    
    # Model prediction
    pred_naoh_only = model.predict(X_naoh_only)
    pred_combined = model.predict(X_combined)
    
    # Prediction effect analysis
    pred_mean_improvement = np.mean(pred_combined) - np.mean(pred_naoh_only)
    pred_relative_improvement = (pred_mean_improvement / np.mean(pred_naoh_only)) * 100
    
    print(f"Model predicted NaOH-only activation average UCS: {np.mean(pred_naoh_only):.2f} MPa")
    print(f"Model predicted NaOH+Na2SiO3 combined activation average UCS: {np.mean(pred_combined):.2f} MPa")
    print(f"Model predicted absolute improvement effect: {pred_mean_improvement:.2f} MPa")
    print(f"Model predicted relative improvement effect: {pred_relative_improvement:.1f}%")
    
    # Set font to avoid encoding issues
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans', 'Bitstream Vera Sans', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    
    # Create comparison visualization
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    # fig.suptitle('Alkali Activator Type Effect Analysis: NaOH vs NaOH+Na2SiO3', 
    #              fontsize=28, fontweight='bold', y=0.95)
    
    # 1. UCS distribution comparison boxplot
    ax1 = axes[0, 0]
    box_data = [naoh_only_ucs, combined_ucs]
    box_labels = ['NaOH Only', 'NaOH + Na2SiO3']
    
    bp = ax1.boxplot(box_data, labels=box_labels, patch_artist=True,
                     boxprops=dict(linewidth=2),
                     medianprops=dict(linewidth=3, color='white'),
                     whiskerprops=dict(linewidth=2),
                     capprops=dict(linewidth=2))
    
    bp['boxes'][0].set_facecolor(alkali_colors['naoh_only'])
    bp['boxes'][1].set_facecolor(alkali_colors['naoh_silicate'])
    
    ax1.set_ylabel('UCS (MPa)', fontsize=18, fontweight='bold')
    ax1.set_title('(a) UCS Distribution Comparison', fontsize=20, fontweight='bold', pad=15)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.tick_params(axis='both', labelsize=14, width=2)
    ax1.set_facecolor(alkali_colors['background'])
    
    # Add statistical information
    # Ensure significance is in English
    significance_en = "Highly Significant (p < 0.001)" if p_value < 0.001 else \
                     "Very Significant (p < 0.01)" if p_value < 0.01 else \
                     "Significant (p < 0.05)" if p_value < 0.05 else \
                     "Not Significant (p >= 0.05)"
    
    ax1.text(0.02, 0.98, f'Mean improvement: {mean_improvement:.2f} MPa\n'
                         f'Relative improvement: {relative_improvement:.1f}%\n'
                         f'Significance: {significance_en}',
             transform=ax1.transAxes, fontsize=12, fontweight='bold',
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 2. Actual vs predicted values scatter plot
    ax2 = axes[0, 1]
    ax2.scatter(naoh_only_ucs, pred_naoh_only, 
               color=alkali_colors['naoh_only'], alpha=0.7, s=60,
               label='NaOH Only', edgecolors='white', linewidth=1)
    ax2.scatter(combined_ucs, pred_combined, 
               color=alkali_colors['naoh_silicate'], alpha=0.7, s=60,
               label='NaOH + Na2SiO3', edgecolors='white', linewidth=1)
    
    # Add 1:1 line
    min_val = min(np.min(naoh_only_ucs), np.min(combined_ucs), 
                  np.min(pred_naoh_only), np.min(pred_combined))
    max_val = max(np.max(naoh_only_ucs), np.max(combined_ucs), 
                  np.max(pred_naoh_only), np.max(pred_combined))
    ax2.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, alpha=0.8)
    
    ax2.set_xlabel('Actual UCS (MPa)', fontsize=18, fontweight='bold')
    ax2.set_ylabel('Predicted UCS (MPa)', fontsize=18, fontweight='bold')
    ax2.set_title('(b) Model Prediction Accuracy by Activator Type', fontsize=20, fontweight='bold', pad=15)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.tick_params(axis='both', labelsize=14, width=2)
    ax2.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax2.set_facecolor(alkali_colors['background'])
    
    # 3. Quantified improvement effect bar chart
    ax3 = axes[1, 0]
    categories = ['Absolute\nImprovement\n(MPa)', 'Relative\nImprovement\n(%)']
    actual_values = [mean_improvement, relative_improvement]
    predicted_values = [pred_mean_improvement, pred_relative_improvement]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax3.bar(x - width/2, actual_values, width, 
                   color=alkali_colors['naoh_only'], alpha=0.8,
                   label='Actual Data', edgecolor='white', linewidth=2)
    bars2 = ax3.bar(x + width/2, predicted_values, width,
                   color=alkali_colors['naoh_silicate'], alpha=0.8,
                   label='Model Prediction', edgecolor='white', linewidth=2)
    
    # Add value labels
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        height1 = bar1.get_height()
        height2 = bar2.get_height()
        ax3.text(bar1.get_x() + bar1.get_width()/2., height1 + 0.1,
                f'{height1:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
        ax3.text(bar2.get_x() + bar2.get_width()/2., height2 + 0.1,
                f'{height2:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax3.set_ylabel('Improvement Value', fontsize=18, fontweight='bold')
    ax3.set_title('(c) Quantified Enhancement Effect', fontsize=20, fontweight='bold', pad=15)
    ax3.set_xticks(x)
    ax3.set_xticklabels(categories, fontsize=14)
    ax3.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax3.tick_params(axis='both', labelsize=14, width=2)
    ax3.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax3.set_facecolor(alkali_colors['background'])
    
    # 4. Activator content vs UCS relationship
    ax4 = axes[1, 1]
    
    # Plot NaOH content vs UCS relationship
    naoh_col = 'NaOH' if 'NaOH' in full_data.columns else 'NaOH(%)'
    naoh_content = full_data[naoh_col].values
    ucs_values = full_data['UCS(MPa)'].values
    
    # Color by activator type
    ax4.scatter(naoh_only_data[naoh_col], naoh_only_data['UCS(MPa)'],
               color=alkali_colors['naoh_only'], alpha=0.7, s=60,
               label='NaOH Only', edgecolors='white', linewidth=1)
    ax4.scatter(combined_data[naoh_col], combined_data['UCS(MPa)'],
               color=alkali_colors['naoh_silicate'], alpha=0.7, s=60,
               label='NaOH + Na2SiO3', edgecolors='white', linewidth=1)
    
    # Add trend lines
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.linear_model import LinearRegression
    
    # NaOH-only activation trend line
    if len(naoh_only_data) > 3:
        poly_features = PolynomialFeatures(degree=2)
        X_naoh_poly = poly_features.fit_transform(naoh_only_data[naoh_col].values.reshape(-1, 1))
        poly_reg = LinearRegression().fit(X_naoh_poly, naoh_only_data['UCS(MPa)'])
        
        naoh_range = np.linspace(naoh_only_data[naoh_col].min(), naoh_only_data[naoh_col].max(), 100)
        X_range_poly = poly_features.transform(naoh_range.reshape(-1, 1))
        y_trend = poly_reg.predict(X_range_poly)
        ax4.plot(naoh_range, y_trend, color=alkali_colors['naoh_only'], linewidth=3, alpha=0.8)
    
    # NaOH+Na2SiO3 combined activation trend line
    if len(combined_data) > 3:
        poly_features = PolynomialFeatures(degree=2)
        X_combined_poly = poly_features.fit_transform(combined_data[naoh_col].values.reshape(-1, 1))
        poly_reg = LinearRegression().fit(X_combined_poly, combined_data['UCS(MPa)'])
        
        combined_range = np.linspace(combined_data[naoh_col].min(), combined_data[naoh_col].max(), 100)
        X_range_poly = poly_features.transform(combined_range.reshape(-1, 1))
        y_trend = poly_reg.predict(X_range_poly)
        ax4.plot(combined_range, y_trend, color=alkali_colors['naoh_silicate'], linewidth=3, alpha=0.8)
    
    ax4.set_xlabel('NaOH Content (%)', fontsize=18, fontweight='bold')
    ax4.set_ylabel('UCS (MPa)', fontsize=18, fontweight='bold')
    ax4.set_title('(d) NaOH Content vs UCS by Activator Type', fontsize=20, fontweight='bold', pad=15)
    ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.tick_params(axis='both', labelsize=14, width=2)
    ax4.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax4.set_facecolor(alkali_colors['background'])
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Save images
    plt.savefig(os.path.join(alkali_effect_dir, 'alkali_activator_effect_analysis.tiff'), 
                dpi=600, format='tiff', bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'alkali_activator_effect_analysis.png'), 
                dpi=600, format='png', bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'alkali_activator_effect_analysis.pdf'), 
                format='pdf', bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.show()
    plt.close()
    
    # Save detailed statistical results
    stats_comparison.to_csv(os.path.join(alkali_effect_dir, 'activator_type_statistics.csv'), index=False)
    
    # Save effect analysis results
    effect_analysis = pd.DataFrame({
        'Metric': ['Absolute_Improvement_MPa', 'Relative_Improvement_Percent', 
                   'T_Statistic', 'P_Value', 'Effect_Size_Cohens_d',
                   'Model_Pred_Absolute_Improvement_MPa', 'Model_Pred_Relative_Improvement_Percent'],
        'Value': [mean_improvement, relative_improvement, t_stat, p_value, effect_size,
                  pred_mean_improvement, pred_relative_improvement],
        'Interpretation': [f'{mean_improvement:.2f} MPa improvement with combined activator',
                          f'{relative_improvement:.1f}% relative enhancement',
                          f'T-test statistic: {t_stat:.3f}',
                          significance_en,
                          f'Effect size: {effect_size:.3f} ({"Large" if abs(effect_size) > 0.8 else "Medium" if abs(effect_size) > 0.5 else "Small"})',
                          f'Model predicted {pred_mean_improvement:.2f} MPa improvement',
                          f'Model predicted {pred_relative_improvement:.1f}% enhancement']
    })
    
    effect_analysis.to_csv(os.path.join(alkali_effect_dir, 'alkali_effect_analysis_results.csv'), index=False)
    
    print(f"\nActivator effect analysis completed!")
    print(f"Results saved to: {alkali_effect_dir}")
    print(f"- Statistical comparison: activator_type_statistics.csv")
    print(f"- Effect analysis: alkali_effect_analysis_results.csv")
    print(f"- Visualization: alkali_activator_effect_analysis.{{'tiff','png','pdf'}}")
    
    # Engineering application recommendations
    print(f"\nEngineering application recommendations:")
    if relative_improvement > 20:
        recommendation = "Strongly recommend using NaOH+Na2SiO3 combined activator"
        reason = f"Can significantly improve UCS strength by {relative_improvement:.1f}%"
    elif relative_improvement > 10:
        recommendation = "Recommend using NaOH+Na2SiO3 combined activator"
        reason = f"Can effectively improve UCS strength by {relative_improvement:.1f}%"
    elif relative_improvement > 5:
        recommendation = "Consider using NaOH+Na2SiO3 combined activator"
        reason = f"Can moderately improve UCS strength by {relative_improvement:.1f}%"
    else:
        recommendation = "Both activators show similar effects"
        reason = "Selection can be based on cost and process requirements"
    
    print(f"Recommended approach: {recommendation}")
    print(f"Reason: {reason}")
    print(f"Statistical significance: {significance_en}")
    
else:
    print("Warning: Insufficient data grouping for effective activator effect analysis")
    print("Please check if the data contains sufficient NaOH-only and combined activation samples")

print("\n" + "="*80)
print("Alkali activator type effect analysis completed")
print("="*80)



# %% [markdown]
# # Alkali Activation Effect Enhanced Version

# %%
# =============================================================================
# 9. Alkali Activator Type Effect Analysis: NaOH vs NaOH+Na2SiO3
# =============================================================================
print("\n" + "="*80)
print("9. Alkali Activator Type Effect Analysis: NaOH Only vs NaOH+Na2SiO3 Combined")
print("="*80)

# 创建输出目录
output_dir = r'C:\JunzanLi_project\Stabilized Soils\MODEL_TRAINED\DEEP_FOREST_MODEL'
alkali_effect_dir = os.path.join(output_dir, 'alkali_activator_effect_analysis')
os.makedirs(alkali_effect_dir, exist_ok=True)

# 定义专业配色方案
alkali_colors = {
    'naoh_only': '#E74C3C',      # Red - NaOH only activation
    'naoh_silicate': '#2E86AB',   # Blue - NaOH+Na2SiO3 combined activation
    'improvement': '#27AE60',     # Green - improvement effect
    'background': '#FAFAFA',      # Background color
    'grid': '#E0E0E0',           # Grid color
    'text': '#2C3E50'            # Text color
}

# Identify activator types from data
# Assumes data contains NaOH and Na2SiO3 content information
# Adjust according to actual data column names
print("Analyzing activator combinations in data...")

# Reload complete dataset for activator analysis
import pandas as pd
full_data = pd.read_excel(data_loader.data_path)  # 获取包含所有列的原始数据

# Check data column names
print(f"Data columns: {list(full_data.columns)}")

# Create activator type identification
# Assume Na2SiO3 content = 0 for NaOH only activation, >0 for combined activation
if 'Na2SiO3' in full_data.columns:
    naoh_only_mask = full_data['Na2SiO3'] == 0
    combined_mask = full_data['Na2SiO3'] > 0
elif 'Sodium silicate' in full_data.columns:
    naoh_only_mask = full_data['Sodium silicate'] == 0
    combined_mask = full_data['Sodium silicate'] > 0
elif 'Na2SiO3 (%)' in full_data.columns:
    naoh_only_mask = full_data['Na2SiO3 (%)'] == 0
    combined_mask = full_data['Na2SiO3 (%)'] > 0
else:
    # If no explicit Na2SiO3 column, group based on NaOH content
    naoh_col = 'NaOH' if 'NaOH' in full_data.columns else 'NaOH(%)'
    naoh_median = full_data[naoh_col].median()
    naoh_only_mask = full_data[naoh_col] <= naoh_median
    combined_mask = full_data[naoh_col] > naoh_median
    print("Note: Na2SiO3 column not found, grouping based on NaOH content median")

# Separate data for two activator types
naoh_only_data = full_data[naoh_only_mask]
combined_data = full_data[combined_mask]

print(f"NaOH only activation samples: {len(naoh_only_data)}")
print(f"NaOH+Na2SiO3 combined activation samples: {len(combined_data)}")

if len(naoh_only_data) > 0 and len(combined_data) > 0:
    # Calculate UCS statistical features
    naoh_only_ucs = naoh_only_data['UCS(MPa)'].values
    combined_ucs = combined_data['UCS(MPa)'].values
    
    # Basic statistics
    stats_comparison = pd.DataFrame({
        'Activator_Type': ['NaOH_Only', 'NaOH_Na2SiO3_Combined'],
        'Sample_Count': [len(naoh_only_ucs), len(combined_ucs)],
        'Mean_UCS_MPa': [np.mean(naoh_only_ucs), np.mean(combined_ucs)],
        'Std_UCS_MPa': [np.std(naoh_only_ucs), np.std(combined_ucs)],
        'Min_UCS_MPa': [np.min(naoh_only_ucs), np.min(combined_ucs)],
        'Max_UCS_MPa': [np.max(naoh_only_ucs), np.max(combined_ucs)],
        'Median_UCS_MPa': [np.median(naoh_only_ucs), np.median(combined_ucs)],
        'Q25_UCS_MPa': [np.percentile(naoh_only_ucs, 25), np.percentile(combined_ucs, 25)],
        'Q75_UCS_MPa': [np.percentile(naoh_only_ucs, 75), np.percentile(combined_ucs, 75)]
    })
    
    # Calculate effect differences
    mean_improvement = np.mean(combined_ucs) - np.mean(naoh_only_ucs)
    relative_improvement = (mean_improvement / np.mean(naoh_only_ucs)) * 100
    
    print(f"\nActivator effect analysis results:")
    print(f"NaOH only activation average UCS: {np.mean(naoh_only_ucs):.2f} ± {np.std(naoh_only_ucs):.2f} MPa")
    print(f"NaOH+Na2SiO3 combined activation average UCS: {np.mean(combined_ucs):.2f} ± {np.std(combined_ucs):.2f} MPa")
    print(f"Absolute improvement effect: {mean_improvement:.2f} MPa")
    print(f"Relative improvement effect: {relative_improvement:.1f}%")
    
    # Statistical significance test
    from scipy import stats as scipy_stats
    t_stat, p_value = scipy_stats.ttest_ind(combined_ucs, naoh_only_ucs)
    effect_size = (np.mean(combined_ucs) - np.mean(naoh_only_ucs)) / np.sqrt((np.var(combined_ucs) + np.var(naoh_only_ucs)) / 2)
    
    print(f"\nStatistical significance test:")
    print(f"t-statistic: {t_stat:.3f}")
    print(f"p-value: {p_value:.6f}")
    print(f"Cohen's d (effect size): {effect_size:.3f}")
    
    if p_value < 0.001:
        significance = "Highly Significant (p < 0.001)"
    elif p_value < 0.01:
        significance = "Very Significant (p < 0.01)"
    elif p_value < 0.05:
        significance = "Significant (p < 0.05)"
    else:
        significance = "Not Significant (p >= 0.05)"
    
    print(f"Significance level: {significance}")
    
    # Use trained model for prediction comparison
    print(f"\nUsing deep forest model for activator effect prediction...")
    
    # Prepare feature data for two activator types
    X_naoh_only = naoh_only_data[feature_names].values
    X_combined = combined_data[feature_names].values
    
    # Model prediction
    pred_naoh_only = model.predict(X_naoh_only)
    pred_combined = model.predict(X_combined)
    
    # Prediction effect analysis
    pred_mean_improvement = np.mean(pred_combined) - np.mean(pred_naoh_only)
    pred_relative_improvement = (pred_mean_improvement / np.mean(pred_naoh_only)) * 100
    
    print(f"Model predicted NaOH only activation average UCS: {np.mean(pred_naoh_only):.2f} MPa")
    print(f"Model predicted NaOH+Na2SiO3 combined activation average UCS: {np.mean(pred_combined):.2f} MPa")
    print(f"Model predicted absolute improvement effect: {pred_mean_improvement:.2f} MPa")
    print(f"Model predicted relative improvement effect: {pred_relative_improvement:.1f}%")
    
    # Set font to avoid garbled characters
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans', 'Bitstream Vera Sans', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    
    # Define gradient fill parameters
    n_segments = 50  # Number of gradient segments
    
    # Calculate data ranges for gradient fill
    # Box plot range
    x_min_box = 0.5
    x_max_box = 2.5
    y_min_box = min(np.min(naoh_only_ucs), np.min(combined_ucs)) - 1
    y_max_box = max(np.max(naoh_only_ucs), np.max(combined_ucs)) + 1
    y_gradient = np.linspace(y_min_box, y_max_box, n_segments)
    
    # Scatter plot range - fixed scale settings
    x_min_scatter = -0.5
    x_max_scatter = 25
    y_min_scatter = -0.5
    y_max_scatter = 25
    
    # Bar chart range - consistent with separately saved plots
    x_min_bar = -0.5
    x_max_bar = 1.5  # len(categories) - 0.5 = 2 - 0.5 = 1.5
    
    # Fourth plot range - fixed scale settings
    x_min_content = -0.5
    x_max_content = 7
    y_min_content = -0.5
    y_max_content = 25
    
    # Create comparison visualization
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    # fig.suptitle('Alkali Activator Type Effect Analysis: NaOH vs NaOH+Na2SiO3', 
    #              fontsize=28, fontweight='bold', y=0.95)
    
    # 1. UCS distribution comparison box plot
    ax1 = axes[0, 0]
    
    # Add complete gradient fill background
    x_gradient = np.linspace(x_min_box, x_max_box, 1000)
    for i in range(n_segments - 1):
        alpha = 0.02 + 0.06 * (1 - i / n_segments)  # From bottom 0.08 to top 0.02
        color = plt.cm.Blues(0.2 + 0.5 * i / n_segments)  # Blue gradient
        ax1.fill_between(x_gradient, y_gradient[i], y_gradient[i+1], 
                        color=color, alpha=alpha, zorder=0)
    
    box_data = [naoh_only_ucs, combined_ucs]
    box_labels = ['NaOH Only', 'NaOH + Na2SiO3']
    
    bp = ax1.boxplot(box_data, labels=box_labels, patch_artist=True,
                     boxprops=dict(linewidth=2),
                     medianprops=dict(linewidth=3, color='white'),
                     whiskerprops=dict(linewidth=2),
                     capprops=dict(linewidth=2))
    
    bp['boxes'][0].set_facecolor(alkali_colors['naoh_only'])
    bp['boxes'][1].set_facecolor(alkali_colors['naoh_silicate'])
    
    ax1.set_ylabel('UCS (MPa)', fontsize=18, fontweight='bold')
    ax1.set_title('(a) UCS Distribution Comparison', fontsize=20, fontweight='bold', pad=15)
    # Remove grid lines
    # ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.tick_params(axis='both', labelsize=14, width=2)
    ax1.set_facecolor(alkali_colors['background'])
    ax1.set_xlim(x_min_box, x_max_box)
    ax1.set_ylim(y_min_box, y_max_box)
    
    # Add statistical information
    # Ensure significance is in English
    significance_en = "Highly Significant (p < 0.001)" if p_value < 0.001 else \
                     "Very Significant (p < 0.01)" if p_value < 0.01 else \
                     "Significant (p < 0.05)" if p_value < 0.05 else \
                     "Not Significant (p >= 0.05)"
    
    ax1.text(0.02, 0.98, f'Mean improvement: {mean_improvement:.2f} MPa\n'
                         f'Relative improvement: {relative_improvement:.1f}%\n'
                         f'Significance: {significance_en}',
             transform=ax1.transAxes, fontsize=12, fontweight='bold',
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 2. Actual vs predicted values scatter plot
    ax2 = axes[0, 1]
    
    # Add complete gradient fill background
    x_gradient_scatter = np.linspace(x_min_scatter, x_max_scatter, 1000)
    y_gradient_scatter = np.linspace(y_min_scatter, y_max_scatter, n_segments)
    for i in range(n_segments - 1):
        alpha = 0.02 + 0.06 * (1 - i / n_segments)  # From bottom 0.08 to top 0.02
        color = plt.cm.Greens(0.2 + 0.5 * i / n_segments)  # Green gradient
        ax2.fill_between(x_gradient_scatter, y_gradient_scatter[i], y_gradient_scatter[i+1], 
                       color=color, alpha=alpha, zorder=0)
    
    ax2.scatter(naoh_only_ucs, pred_naoh_only, 
               color=alkali_colors['naoh_only'], alpha=0.7, s=60,
               label='NaOH Only', edgecolors='white', linewidth=1)
    ax2.scatter(combined_ucs, pred_combined, 
               color=alkali_colors['naoh_silicate'], alpha=0.7, s=60,
               label='NaOH + Na2SiO3', edgecolors='white', linewidth=1)
    
    # Add 1:1 line
    ax2.plot([0, 25], [0, 25], 'k--', linewidth=2, alpha=0.8)
    
    ax2.set_xlabel('Actual UCS (MPa)', fontsize=18, fontweight='bold')
    ax2.set_ylabel('Predicted UCS (MPa)', fontsize=18, fontweight='bold')
    ax2.set_title('(b) Model Prediction Accuracy by Activator Type', fontsize=20, fontweight='bold', pad=15)
    # Remove grid lines
    # ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.tick_params(axis='both', labelsize=14, width=2)
    # Set ticks: from 0 to 25, 6 divisions
    ax2.set_xticks(np.linspace(0, 25, 6))
    ax2.set_yticks(np.linspace(0, 25, 6))
    ax2.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax2.set_facecolor(alkali_colors['background'])
    ax2.set_xlim(x_min_scatter, x_max_scatter)
    ax2.set_ylim(y_min_scatter, y_max_scatter)
    
    # 3. Quantified improvement effect bar chart
    ax3 = axes[1, 0]
    
    categories = ['Absolute\nImprovement\n(MPa)', 'Relative\nImprovement\n(%)']
    actual_values = [mean_improvement, relative_improvement]
    predicted_values = [pred_mean_improvement, pred_relative_improvement]
    
    # Add complete gradient fill background
    y_max_bar = max(max(actual_values), max(predicted_values)) + 5
    x_gradient_bar = np.linspace(x_min_bar, x_max_bar, 1000)
    y_gradient_bar = np.linspace(0, y_max_bar, n_segments)
    for i in range(n_segments - 1):
        alpha = 0.02 + 0.06 * (1 - i / n_segments)  # From bottom 0.08 to top 0.02
        color = plt.cm.Oranges(0.2 + 0.5 * i / n_segments)  # Orange gradient
        ax3.fill_between(x_gradient_bar, y_gradient_bar[i], y_gradient_bar[i+1], 
                        color=color, alpha=alpha, zorder=0)
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax3.bar(x - width/2, actual_values, width, 
                   color=alkali_colors['naoh_only'], alpha=0.8,
                   label='Actual Data', edgecolor='white', linewidth=2)
    bars2 = ax3.bar(x + width/2, predicted_values, width,
                   color=alkali_colors['naoh_silicate'], alpha=0.8,
                   label='Model Prediction', edgecolor='white', linewidth=2)
    
    # Add value labels
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        height1 = bar1.get_height()
        height2 = bar2.get_height()
        ax3.text(bar1.get_x() + bar1.get_width()/2., height1 + 0.1,
                f'{height1:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
        ax3.text(bar2.get_x() + bar2.get_width()/2., height2 + 0.1,
                f'{height2:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax3.set_ylabel('Improvement Value', fontsize=18, fontweight='bold')
    ax3.set_title('(c) Quantified Enhancement Effect', fontsize=20, fontweight='bold', pad=15)
    ax3.set_xticks(x)
    ax3.set_xticklabels(categories, fontsize=14)
    # Remove grid lines
    # ax3.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax3.tick_params(axis='both', labelsize=14, width=2)
    ax3.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax3.set_facecolor(alkali_colors['background'])
    ax3.set_xlim(x_min_bar, x_max_bar)
    ax3.set_ylim(0, y_max_bar)
    
    # 4. Activator content vs UCS relationship
    ax4 = axes[1, 1]
    
    # Add complete gradient fill background
    x_gradient_content = np.linspace(x_min_content, x_max_content, 1000)
    y_gradient_content = np.linspace(y_min_content, y_max_content, n_segments)
    for i in range(n_segments - 1):
        alpha = 0.02 + 0.06 * (1 - i / n_segments)  # From bottom 0.08 to top 0.02
        color = plt.cm.Purples(0.2 + 0.5 * i / n_segments)  # Purple gradient
        ax4.fill_between(x_gradient_content, y_gradient_content[i], y_gradient_content[i+1], 
                       color=color, alpha=alpha, zorder=0)
    
    # Plot NaOH content vs UCS relationship
    naoh_col = 'NaOH' if 'NaOH' in full_data.columns else 'NaOH(%)'
    naoh_content = full_data[naoh_col].values
    ucs_values = full_data['UCS(MPa)'].values
    
    # Color by activator type
    ax4.scatter(naoh_only_data[naoh_col], naoh_only_data['UCS(MPa)'],
               color=alkali_colors['naoh_only'], alpha=0.7, s=60,
               label='NaOH Only', edgecolors='white', linewidth=1)
    ax4.scatter(combined_data[naoh_col], combined_data['UCS(MPa)'],
               color=alkali_colors['naoh_silicate'], alpha=0.7, s=60,
               label='NaOH + Na2SiO3', edgecolors='white', linewidth=1)
    
    # Add trend lines
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.linear_model import LinearRegression
    
    # NaOH only activation trend line
    if len(naoh_only_data) > 3:
        poly_features = PolynomialFeatures(degree=2)
        X_naoh_poly = poly_features.fit_transform(naoh_only_data[naoh_col].values.reshape(-1, 1))
        poly_reg = LinearRegression().fit(X_naoh_poly, naoh_only_data['UCS(MPa)'])
        
        naoh_range = np.linspace(naoh_only_data[naoh_col].min(), naoh_only_data[naoh_col].max(), 100)
        X_range_poly = poly_features.transform(naoh_range.reshape(-1, 1))
        y_trend = poly_reg.predict(X_range_poly)
        ax4.plot(naoh_range, y_trend, color=alkali_colors['naoh_only'], linewidth=3, alpha=0.8)
    
    # NaOH+Na2SiO3 combined activation trend line
    if len(combined_data) > 3:
        poly_features = PolynomialFeatures(degree=2)
        X_combined_poly = poly_features.fit_transform(combined_data[naoh_col].values.reshape(-1, 1))
        poly_reg = LinearRegression().fit(X_combined_poly, combined_data['UCS(MPa)'])
        
        combined_range = np.linspace(combined_data[naoh_col].min(), combined_data[naoh_col].max(), 100)
        X_range_poly = poly_features.transform(combined_range.reshape(-1, 1))
        y_trend = poly_reg.predict(X_range_poly)
        ax4.plot(combined_range, y_trend, color=alkali_colors['naoh_silicate'], linewidth=3, alpha=0.8)
    
    ax4.set_xlabel('NaOH Content (%)', fontsize=18, fontweight='bold')
    ax4.set_ylabel('UCS (MPa)', fontsize=18, fontweight='bold')
    ax4.set_title('(d) NaOH Content vs UCS by Activator Type', fontsize=20, fontweight='bold', pad=15)
    # Remove grid lines
    # ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.tick_params(axis='both', labelsize=14, width=2)
    # Set ticks: x-axis 0 to 7, y-axis 0 to 25
    ax4.set_xticks(np.arange(0, 8, 1))  # 0 to 7, one tick per unit
    ax4.set_yticks(np.linspace(0, 25, 6))  # 0 to 25, 6 divisions
    ax4.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax4.set_facecolor(alkali_colors['background'])
    ax4.set_xlim(x_min_content, x_max_content)
    ax4.set_ylim(y_min_content, y_max_content)
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Save images
    plt.savefig(os.path.join(alkali_effect_dir, 'alkali_activator_effect_analysis.tiff'), 
                dpi=600, format='tiff', bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'alkali_activator_effect_analysis.png'), 
                dpi=600, format='png', bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'alkali_activator_effect_analysis.pdf'), 
                format='pdf', bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.show()
    plt.close()
    
    # Save and display each subplot separately
    print("\nSaving and displaying individual subplots...")
    
    # Subplot 1: UCS distribution comparison box plot
    fig1, ax1_single = plt.subplots(figsize=(10, 8))
    
    # Get current axis range
    temp_bp = ax1_single.boxplot(box_data, labels=box_labels, patch_artist=True)
    x_min_box, x_max_box = ax1_single.get_xlim()
    y_min_box, y_max_box = ax1_single.get_ylim()
    ax1_single.clear()
    
    # Add complete gradient fill background
    n_segments = 50
    x_gradient = np.linspace(x_min_box, x_max_box, 1000)
    y_gradient = np.linspace(y_min_box, y_max_box, n_segments)
    
    for i in range(n_segments - 1):
        alpha = 0.02 + 0.06 * (1 - i / n_segments)  # From bottom 0.08 to top 0.02
        color = plt.cm.Blues(0.2 + 0.5 * i / n_segments)
        ax1_single.fill_between(x_gradient, y_gradient[i], y_gradient[i+1], 
                               color=color, alpha=alpha, zorder=0)
    
    bp = ax1_single.boxplot(box_data, labels=box_labels, patch_artist=True,
                           boxprops=dict(linewidth=2),
                           medianprops=dict(linewidth=3, color='white'),
                           whiskerprops=dict(linewidth=2),
                           capprops=dict(linewidth=2))
    
    bp['boxes'][0].set_facecolor(alkali_colors['naoh_only'])
    bp['boxes'][1].set_facecolor(alkali_colors['naoh_silicate'])
    
    ax1_single.set_ylabel('UCS (MPa)', fontsize=18, fontweight='bold')
    ax1_single.set_title('UCS Distribution Comparison', fontsize=20, fontweight='bold', pad=15)
    # Remove grid lines
    # ax1_single.grid(True, alpha=0.3, linestyle='--')
    ax1_single.tick_params(axis='both', labelsize=14, width=2)
    ax1_single.set_facecolor(alkali_colors['background'])
    ax1_single.set_xlim(x_min_box, x_max_box)
    ax1_single.set_ylim(y_min_box, y_max_box)
    
    ax1_single.text(0.02, 0.98, f'Mean improvement: {mean_improvement:.2f} MPa\n'
                                f'Relative improvement: {relative_improvement:.1f}%\n'
                                f'Significance: {significance_en}',
                   transform=ax1_single.transAxes, fontsize=12, fontweight='bold',
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot1_ucs_distribution_comparison.tiff'), 
                dpi=600, format='tiff', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot1_ucs_distribution_comparison.png'), 
                dpi=600, format='png', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.show()
    plt.close()
    
    # Subplot 2: Actual vs predicted values scatter plot
    fig2, ax2_single = plt.subplots(figsize=(10, 8))
    
    # Set fixed range, consistent with main plot
    x_min_scatter = -0.5
    x_max_scatter = 25
    y_min_scatter = -0.5
    y_max_scatter = 25
    
    # Add complete gradient fill background
    n_segments = 50
    x_gradient_scatter = np.linspace(x_min_scatter, x_max_scatter, 1000)
    y_gradient_scatter = np.linspace(y_min_scatter, y_max_scatter, n_segments)
    
    for i in range(n_segments - 1):
        alpha = 0.02 + 0.06 * (1 - i / n_segments)  # From bottom 0.08 to top 0.02
        color = plt.cm.Greens(0.2 + 0.5 * i / n_segments)
        ax2_single.fill_between(x_gradient_scatter, y_gradient_scatter[i], y_gradient_scatter[i+1], 
                               color=color, alpha=alpha, zorder=0)
    
    ax2_single.scatter(naoh_only_ucs, pred_naoh_only, 
                      color=alkali_colors['naoh_only'], alpha=0.7, s=60,
                      label='NaOH Only', edgecolors='white', linewidth=1)
    ax2_single.scatter(combined_ucs, pred_combined, 
                      color=alkali_colors['naoh_silicate'], alpha=0.7, s=60,
                      label='NaOH + Na2SiO3', edgecolors='white', linewidth=1)
    
    ax2_single.plot([0, 25], [0, 25], 'k--', linewidth=2, alpha=0.8)
    
    ax2_single.set_xlabel('Actual UCS (MPa)', fontsize=18, fontweight='bold')
    ax2_single.set_ylabel('Predicted UCS (MPa)', fontsize=18, fontweight='bold')
    ax2_single.set_title('Model Prediction Accuracy by Activator Type', fontsize=20, fontweight='bold', pad=15)
    # Remove grid lines
    # ax2_single.grid(True, alpha=0.3, linestyle='--')
    ax2_single.tick_params(axis='both', labelsize=14, width=2)
    # Set ticks: both x and y axes from 0 to 25, 6 divisions
    ax2_single.set_xticks(np.linspace(0, 25, 6))  # 0 to 25, 6 divisions
    ax2_single.set_yticks(np.linspace(0, 25, 6))  # 0 to 25, 6 divisions
    ax2_single.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax2_single.set_facecolor(alkali_colors['background'])
    ax2_single.set_xlim(x_min_scatter, x_max_scatter)
    ax2_single.set_ylim(y_min_scatter, y_max_scatter)
    
    plt.tight_layout()
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot2_prediction_accuracy.tiff'), 
                dpi=600, format='tiff', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot2_prediction_accuracy.png'), 
                dpi=600, format='png', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.show()
    plt.close()
    
    # Subplot 3: Quantified improvement effect bar chart
    fig3, ax3_single = plt.subplots(figsize=(10, 8))
    
    # 添加完整的渐变填充背景
    y_max_bar = max(max(actual_values), max(predicted_values)) + 5
    x_min_bar = -0.5
    x_max_bar = len(categories) - 0.5
    
    n_segments = 50
    x_gradient_bar = np.linspace(x_min_bar, x_max_bar, 1000)
    y_gradient_bar = np.linspace(0, y_max_bar, n_segments)
    
    for i in range(n_segments - 1):
        alpha = 0.02 + 0.06 * (1 - i / n_segments)  # From bottom 0.08 to top 0.02
        color = plt.cm.Oranges(0.2 + 0.5 * i / n_segments)
        ax3_single.fill_between(x_gradient_bar, y_gradient_bar[i], y_gradient_bar[i+1], 
                               color=color, alpha=alpha, zorder=0)
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax3_single.bar(x - width/2, actual_values, width, 
                          color=alkali_colors['naoh_only'], alpha=0.8,
                          label='Actual Data', edgecolor='white', linewidth=2)
    bars2 = ax3_single.bar(x + width/2, predicted_values, width,
                          color=alkali_colors['naoh_silicate'], alpha=0.8,
                          label='Model Prediction', edgecolor='white', linewidth=2)
    
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        height1 = bar1.get_height()
        height2 = bar2.get_height()
        ax3_single.text(bar1.get_x() + bar1.get_width()/2., height1 + 0.1,
                       f'{height1:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
        ax3_single.text(bar2.get_x() + bar2.get_width()/2., height2 + 0.1,
                       f'{height2:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax3_single.set_ylabel('Improvement Value', fontsize=18, fontweight='bold')
    ax3_single.set_title('Quantified Enhancement Effect', fontsize=20, fontweight='bold', pad=15)
    ax3_single.set_xticks(x)
    ax3_single.set_xticklabels(categories, fontsize=14)
    # Remove grid lines
    # ax3_single.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax3_single.tick_params(axis='both', labelsize=14, width=2)
    ax3_single.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax3_single.set_facecolor(alkali_colors['background'])
    ax3_single.set_xlim(x_min_bar, x_max_bar)
    ax3_single.set_ylim(0, y_max_bar)
    
    plt.tight_layout()
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot3_enhancement_effect.tiff'), 
                dpi=600, format='tiff', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot3_enhancement_effect.png'), 
                dpi=600, format='png', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.show()
    plt.close()
    
    # Subplot 4: NaOH content vs UCS relationship
    fig4, ax4_single = plt.subplots(figsize=(10, 8))
    
    # Get data range
    all_naoh_content = pd.concat([naoh_only_data[naoh_col], combined_data[naoh_col]])
    all_ucs_values = pd.concat([naoh_only_data['UCS(MPa)'], combined_data['UCS(MPa)']])
    
    x_min_content = all_naoh_content.min() * 0.95
    x_max_content = all_naoh_content.max() * 1.05
    y_min_content = all_ucs_values.min() * 0.95
    y_max_content = all_ucs_values.max() * 1.05
    
    # 添加完整的渐变填充背景
    n_segments = 50
    x_gradient_content = np.linspace(x_min_content, x_max_content, 1000)
    y_gradient_content = np.linspace(y_min_content, y_max_content, n_segments)
    
    for i in range(n_segments - 1):
        alpha = 0.02 + 0.06 * (1 - i / n_segments)  # From bottom 0.08 to top 0.02
        color = plt.cm.Purples(0.2 + 0.5 * i / n_segments)
        ax4_single.fill_between(x_gradient_content, y_gradient_content[i], y_gradient_content[i+1], 
                               color=color, alpha=alpha, zorder=0)
    
    ax4_single.scatter(naoh_only_data[naoh_col], naoh_only_data['UCS(MPa)'],
                      color=alkali_colors['naoh_only'], alpha=0.7, s=60,
                      label='NaOH Only', edgecolors='white', linewidth=1)
    ax4_single.scatter(combined_data[naoh_col], combined_data['UCS(MPa)'],
                      color=alkali_colors['naoh_silicate'], alpha=0.7, s=60,
                      label='NaOH + Na2SiO3', edgecolors='white', linewidth=1)
    
    # Add trend lines
    if len(naoh_only_data) > 3:
        poly_features = PolynomialFeatures(degree=2)
        X_naoh_poly = poly_features.fit_transform(naoh_only_data[naoh_col].values.reshape(-1, 1))
        poly_reg = LinearRegression().fit(X_naoh_poly, naoh_only_data['UCS(MPa)'])
        
        naoh_range = np.linspace(naoh_only_data[naoh_col].min(), naoh_only_data[naoh_col].max(), 100)
        X_range_poly = poly_features.transform(naoh_range.reshape(-1, 1))
        y_trend = poly_reg.predict(X_range_poly)
        ax4_single.plot(naoh_range, y_trend, color=alkali_colors['naoh_only'], linewidth=3, alpha=0.8)
    
    if len(combined_data) > 3:
        poly_features = PolynomialFeatures(degree=2)
        X_combined_poly = poly_features.fit_transform(combined_data[naoh_col].values.reshape(-1, 1))
        poly_reg = LinearRegression().fit(X_combined_poly, combined_data['UCS(MPa)'])
        
        combined_range = np.linspace(combined_data[naoh_col].min(), combined_data[naoh_col].max(), 100)
        X_range_poly = poly_features.transform(combined_range.reshape(-1, 1))
        y_trend = poly_reg.predict(X_range_poly)
        ax4_single.plot(combined_range, y_trend, color=alkali_colors['naoh_silicate'], linewidth=3, alpha=0.8)
    
    ax4_single.set_xlabel('NaOH Content (%)', fontsize=18, fontweight='bold')
    ax4_single.set_ylabel('UCS (MPa)', fontsize=18, fontweight='bold')
    ax4_single.set_title('NaOH Content vs UCS by Activator Type', fontsize=20, fontweight='bold', pad=15)
    # Remove grid lines
    # ax4_single.grid(True, alpha=0.3, linestyle='--')
    ax4_single.tick_params(axis='both', labelsize=14, width=2)
    # Set ticks: x-axis 0 to 7, y-axis 0 to 25
    ax4_single.set_xticks(np.arange(0, 8, 1))  # 0 to 7, one tick per unit
    ax4_single.set_yticks(np.linspace(0, 25, 6))  # 0 to 25, 6 divisions
    ax4_single.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax4_single.set_facecolor(alkali_colors['background'])
    ax4_single.set_xlim(x_min_content, x_max_content)
    ax4_single.set_ylim(y_min_content, y_max_content)
    
    plt.tight_layout()
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot4_naoh_content_vs_ucs.tiff'), 
                dpi=600, format='tiff', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot4_naoh_content_vs_ucs.png'), 
                dpi=600, format='png', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.show()
    plt.close()
    
    print("All subplots have been saved and displayed separately!")
    print(f"Subplot save location: {alkali_effect_dir}")
    print("- subplot1_ucs_distribution_comparison.{tiff,png}")
    print("- subplot2_prediction_accuracy.{tiff,png}")
    print("- subplot3_enhancement_effect.{tiff,png}")
    print("- subplot4_naoh_content_vs_ucs.{tiff,png}")
    
    # Save detailed statistical results
    stats_comparison.to_csv(os.path.join(alkali_effect_dir, 'activator_type_statistics.csv'), index=False)
    
    # Save effect analysis results
    effect_analysis = pd.DataFrame({
        'Metric': ['Absolute_Improvement_MPa', 'Relative_Improvement_Percent', 
                   'T_Statistic', 'P_Value', 'Effect_Size_Cohens_d',
                   'Model_Pred_Absolute_Improvement_MPa', 'Model_Pred_Relative_Improvement_Percent'],
        'Value': [mean_improvement, relative_improvement, t_stat, p_value, effect_size,
                  pred_mean_improvement, pred_relative_improvement],
        'Interpretation': [f'{mean_improvement:.2f} MPa improvement with combined activator',
                          f'{relative_improvement:.1f}% relative enhancement',
                          f'T-test statistic: {t_stat:.3f}',
                          significance_en,
                          f'Effect size: {effect_size:.3f} ({"Large" if abs(effect_size) > 0.8 else "Medium" if abs(effect_size) > 0.5 else "Small"})',
                          f'Model predicted {pred_mean_improvement:.2f} MPa improvement',
                          f'Model predicted {pred_relative_improvement:.1f}% enhancement']
    })
    
    effect_analysis.to_csv(os.path.join(alkali_effect_dir, 'alkali_effect_analysis_results.csv'), index=False)
    
    print(f"\nActivator effect analysis completed!")
    print(f"Results saved to: {alkali_effect_dir}")
    print(f"- Statistical comparison: activator_type_statistics.csv")
    print(f"- Effect analysis: alkali_effect_analysis_results.csv")
    print(f"- Visualization plots: alkali_activator_effect_analysis.{{'tiff','png','pdf'}}")
    
    # Engineering application recommendations
    print(f"\nEngineering Application Recommendations:")
    if relative_improvement > 20:
        recommendation = "Strongly recommend using NaOH+Na2SiO3 combined activator"
        reason = f"Can significantly improve UCS strength by {relative_improvement:.1f}%"
    elif relative_improvement > 10:
        recommendation = "Recommend using NaOH+Na2SiO3 combined activator"
        reason = f"Can effectively improve UCS strength by {relative_improvement:.1f}%"
    elif relative_improvement > 5:
        recommendation = "Consider using NaOH+Na2SiO3 combined activator"
        reason = f"Can moderately improve UCS strength by {relative_improvement:.1f}%"
    else:
        recommendation = "Both activators show similar effects"
        reason = "Selection can be based on cost and process requirements"
    
    print(f"Recommended approach: {recommendation}")
    print(f"Reason: {reason}")
    print(f"Statistical significance: {significance_en}")
    
else:
    print("Warning: Insufficient data grouping for effective activator effect analysis")
    print("Please check if the data contains sufficient NaOH-only and combined activation samples")

print("\n" + "="*80)
print("Alkali Activator Type Effect Analysis Completed")
print("="*80)



# %% [markdown]
# # Alkali Activation Effect - Individual Subplot Saving without Fill

# %%
# =============================================================================
# 9. Alkali Activator Type Effect Analysis: NaOH vs NaOH+Na2SiO3
# =============================================================================
print("\n" + "="*80)
print("9. Alkali Activator Type Effect Analysis: NaOH Only vs NaOH+Na2SiO3 Combined")
print("="*80)

# 创建输出目录
output_dir = r'C:\JunzanLi_project\Stabilized Soils\MODEL_TRAINED\DEEP_FOREST_MODEL'
alkali_effect_dir = os.path.join(output_dir, 'alkali_activator_effect_analysis')
os.makedirs(alkali_effect_dir, exist_ok=True)

# 定义专业配色方案
alkali_colors = {
    'naoh_only': '#E74C3C',      # 红色 - NaOH单独激发
    'naoh_silicate': '#2E86AB',   # 蓝色 - NaOH+Na2SiO3联合激发
    'improvement': '#27AE60',     # 绿色 - 改善效果
    'background': '#ffffff',      # 背景色
    'grid': '#E0E0E0',           # 网格色
    'text': '#2C3E50'            # 文字色
}

# 从数据中识别激发剂类型
# 假设数据中包含NaOH和Na2SiO3的含量信息
# 需要根据实际数据列名调整
print("Analyzing activator combinations in data...")

# Reload complete dataset for activator analysis
import pandas as pd
full_data = pd.read_excel(data_loader.data_path)  # Get original data with all columns

# 检查数据列名
print(f"Data columns: {list(full_data.columns)}")

# 创建激发剂类型标识
# 假设Na2SiO3含量为0时为NaOH单独激发，>0时为联合激发
if 'Na2SiO3' in full_data.columns:
    naoh_only_mask = full_data['Na2SiO3'] == 0
    combined_mask = full_data['Na2SiO3'] > 0
elif 'Sodium silicate' in full_data.columns:
    naoh_only_mask = full_data['Sodium silicate'] == 0
    combined_mask = full_data['Sodium silicate'] > 0
elif 'Na2SiO3 (%)' in full_data.columns:
    naoh_only_mask = full_data['Na2SiO3 (%)'] == 0
    combined_mask = full_data['Na2SiO3 (%)'] > 0
else:
    # 如果没有明确的Na2SiO3列，根据NaOH含量分组
    naoh_col = 'NaOH' if 'NaOH' in full_data.columns else 'NaOH(%)'
    naoh_median = full_data[naoh_col].median()
    naoh_only_mask = full_data[naoh_col] <= naoh_median
    combined_mask = full_data[naoh_col] > naoh_median
    print("Note: Na2SiO3 column not found, grouping based on NaOH content median")

# 分离两种激发剂类型的数据
naoh_only_data = full_data[naoh_only_mask]
combined_data = full_data[combined_mask]

print(f"NaOH only activation samples: {len(naoh_only_data)}")
print(f"NaOH+Na2SiO3 combined activation samples: {len(combined_data)}")

if len(naoh_only_data) > 0 and len(combined_data) > 0:
    # Calculate UCS statistical features
    naoh_only_ucs = naoh_only_data['UCS(MPa)'].values
    combined_ucs = combined_data['UCS(MPa)'].values
    
    # Basic statistics
    stats_comparison = pd.DataFrame({
        'Activator_Type': ['NaOH_Only', 'NaOH_Na2SiO3_Combined'],
        'Sample_Count': [len(naoh_only_ucs), len(combined_ucs)],
        'Mean_UCS_MPa': [np.mean(naoh_only_ucs), np.mean(combined_ucs)],
        'Std_UCS_MPa': [np.std(naoh_only_ucs), np.std(combined_ucs)],
        'Min_UCS_MPa': [np.min(naoh_only_ucs), np.min(combined_ucs)],
        'Max_UCS_MPa': [np.max(naoh_only_ucs), np.max(combined_ucs)],
        'Median_UCS_MPa': [np.median(naoh_only_ucs), np.median(combined_ucs)],
        'Q25_UCS_MPa': [np.percentile(naoh_only_ucs, 25), np.percentile(combined_ucs, 25)],
        'Q75_UCS_MPa': [np.percentile(naoh_only_ucs, 75), np.percentile(combined_ucs, 75)]
    })
    
    # Calculate effect differences
    mean_improvement = np.mean(combined_ucs) - np.mean(naoh_only_ucs)
    relative_improvement = (mean_improvement / np.mean(naoh_only_ucs)) * 100
    
    print(f"\nActivator effect analysis results:")
    print(f"NaOH only activation average UCS: {np.mean(naoh_only_ucs):.2f} ± {np.std(naoh_only_ucs):.2f} MPa")
    print(f"NaOH+Na2SiO3 combined activation average UCS: {np.mean(combined_ucs):.2f} ± {np.std(combined_ucs):.2f} MPa")
    print(f"Absolute improvement effect: {mean_improvement:.2f} MPa")
    print(f"Relative improvement effect: {relative_improvement:.1f}%")
    
    # Statistical significance test
    from scipy import stats as scipy_stats
    t_stat, p_value = scipy_stats.ttest_ind(combined_ucs, naoh_only_ucs)
    effect_size = (np.mean(combined_ucs) - np.mean(naoh_only_ucs)) / np.sqrt((np.var(combined_ucs) + np.var(naoh_only_ucs)) / 2)
    
    print(f"\nStatistical significance test:")
    print(f"t-statistic: {t_stat:.3f}")
    print(f"p-value: {p_value:.6f}")
    print(f"Cohen's d (effect size): {effect_size:.3f}")
    
    if p_value < 0.001:
        significance = "Highly Significant (p < 0.001)"
    elif p_value < 0.01:
        significance = "Very Significant (p < 0.01)"
    elif p_value < 0.05:
        significance = "Significant (p < 0.05)"
    else:
        significance = "Not Significant (p >= 0.05)"
    
    print(f"Significance level: {significance}")
    
    # Use trained model for prediction comparison
    print(f"\nUsing deep forest model for activator effect prediction...")
    
    # Prepare feature data for two activator types
    X_naoh_only = naoh_only_data[feature_names].values
    X_combined = combined_data[feature_names].values
    
    # Model prediction
    pred_naoh_only = model.predict(X_naoh_only)
    pred_combined = model.predict(X_combined)
    
    # Prediction effect analysis
    pred_mean_improvement = np.mean(pred_combined) - np.mean(pred_naoh_only)
    pred_relative_improvement = (pred_mean_improvement / np.mean(pred_naoh_only)) * 100
    
    print(f"Model predicted NaOH only activation average UCS: {np.mean(pred_naoh_only):.2f} MPa")
    print(f"Model predicted NaOH+Na2SiO3 combined activation average UCS: {np.mean(pred_combined):.2f} MPa")
    print(f"Model predicted absolute improvement effect: {pred_mean_improvement:.2f} MPa")
    print(f"Model predicted relative improvement effect: {pred_relative_improvement:.1f}%")
    
    # Set font to avoid encoding issues
    plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans', 'Bitstream Vera Sans', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    
    # Create comparison visualization
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    # fig.suptitle('Alkali Activator Type Effect Analysis: NaOH vs NaOH+Na2SiO3', 
    #              fontsize=28, fontweight='bold', y=0.95)
    
    # 1. UCS distribution comparison box plot
    ax1 = axes[0, 0]
    box_data = [naoh_only_ucs, combined_ucs]
    box_labels = ['NaOH Only', 'NaOH + Na2SiO3']
    
    bp = ax1.boxplot(box_data, labels=box_labels, patch_artist=True,
                     boxprops=dict(linewidth=2),
                     medianprops=dict(linewidth=3, color='white'),
                     whiskerprops=dict(linewidth=2),
                     capprops=dict(linewidth=2))
    
    bp['boxes'][0].set_facecolor(alkali_colors['naoh_only'])
    bp['boxes'][1].set_facecolor(alkali_colors['naoh_silicate'])
    
    ax1.set_ylabel('UCS (MPa)', fontsize=18, fontweight='bold')
    ax1.set_title('(a) UCS Distribution Comparison', fontsize=20, fontweight='bold', pad=15)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.tick_params(axis='both', labelsize=14, width=2)
    ax1.set_facecolor(alkali_colors['background'])
    
    # Add statistical information
    # Ensure significance is in English
    significance_en = "Highly Significant (p < 0.001)" if p_value < 0.001 else \
                     "Very Significant (p < 0.01)" if p_value < 0.01 else \
                     "Significant (p < 0.05)" if p_value < 0.05 else \
                     "Not Significant (p >= 0.05)"
    
    ax1.text(0.02, 0.98, f'Mean improvement: {mean_improvement:.2f} MPa\n'
                         f'Relative improvement: {relative_improvement:.1f}%\n'
                         f'Significance: {significance_en}',
             transform=ax1.transAxes, fontsize=12, fontweight='bold',
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 2. Actual vs predicted values scatter plot
    ax2 = axes[0, 1]
    ax2.scatter(naoh_only_ucs, pred_naoh_only, 
               color=alkali_colors['naoh_only'], alpha=0.7, s=60,
               label='NaOH Only', edgecolors='white', linewidth=1)
    ax2.scatter(combined_ucs, pred_combined, 
               color=alkali_colors['naoh_silicate'], alpha=0.7, s=60,
               label='NaOH + Na2SiO3', edgecolors='white', linewidth=1)
    
    # Add 1:1 line
    min_val = min(np.min(naoh_only_ucs), np.min(combined_ucs), 
                  np.min(pred_naoh_only), np.min(pred_combined))
    max_val = max(np.max(naoh_only_ucs), np.max(combined_ucs), 
                  np.max(pred_naoh_only), np.max(pred_combined))
    ax2.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, alpha=0.8)
    
    ax2.set_xlabel('Actual UCS (MPa)', fontsize=18, fontweight='bold')
    ax2.set_ylabel('Predicted UCS (MPa)', fontsize=18, fontweight='bold')
    ax2.set_title('(b) Model Prediction Accuracy by Activator Type', fontsize=20, fontweight='bold', pad=15)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.tick_params(axis='both', labelsize=14, width=2)
    ax2.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax2.set_facecolor(alkali_colors['background'])
    
    # 3. Quantified improvement effect bar chart
    ax3 = axes[1, 0]
    categories = ['Absolute\nImprovement\n(MPa)', 'Relative\nImprovement\n(%)']
    actual_values = [mean_improvement, relative_improvement]
    predicted_values = [pred_mean_improvement, pred_relative_improvement]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax3.bar(x - width/2, actual_values, width, 
                   color=alkali_colors['naoh_only'], alpha=0.8,
                   label='Actual Data', edgecolor='white', linewidth=2)
    bars2 = ax3.bar(x + width/2, predicted_values, width,
                   color=alkali_colors['naoh_silicate'], alpha=0.8,
                   label='Model Prediction', edgecolor='white', linewidth=2)
    
    # Add numerical labels
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        height1 = bar1.get_height()
        height2 = bar2.get_height()
        ax3.text(bar1.get_x() + bar1.get_width()/2., height1 + 0.1,
                f'{height1:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
        ax3.text(bar2.get_x() + bar2.get_width()/2., height2 + 0.1,
                f'{height2:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax3.set_ylabel('Improvement Value', fontsize=18, fontweight='bold')
    ax3.set_title('(c) Quantified Enhancement Effect', fontsize=20, fontweight='bold', pad=15)
    ax3.set_xticks(x)
    ax3.set_xticklabels(categories, fontsize=14)
    ax3.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax3.tick_params(axis='both', labelsize=14, width=2)
    ax3.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax3.set_facecolor(alkali_colors['background'])
    
    # 4. Activator content vs UCS relationship
    ax4 = axes[1, 1]
    
    # Plot relationship between NaOH content and UCS
    naoh_col = 'NaOH' if 'NaOH' in full_data.columns else 'NaOH(%)'
    naoh_content = full_data[naoh_col].values
    ucs_values = full_data['UCS(MPa)'].values
    
    # Color by activator type
    ax4.scatter(naoh_only_data[naoh_col], naoh_only_data['UCS(MPa)'],
               color=alkali_colors['naoh_only'], alpha=0.7, s=60,
               label='NaOH Only', edgecolors='white', linewidth=1)
    ax4.scatter(combined_data[naoh_col], combined_data['UCS(MPa)'],
               color=alkali_colors['naoh_silicate'], alpha=0.7, s=60,
               label='NaOH + Na2SiO3', edgecolors='white', linewidth=1)
    
    # Add trend lines
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.linear_model import LinearRegression
    
    # NaOH only activation trend line
    if len(naoh_only_data) > 3:
        poly_features = PolynomialFeatures(degree=2)
        X_naoh_poly = poly_features.fit_transform(naoh_only_data[naoh_col].values.reshape(-1, 1))
        poly_reg = LinearRegression().fit(X_naoh_poly, naoh_only_data['UCS(MPa)'])
        
        naoh_range = np.linspace(naoh_only_data[naoh_col].min(), naoh_only_data[naoh_col].max(), 100)
        X_range_poly = poly_features.transform(naoh_range.reshape(-1, 1))
        y_trend = poly_reg.predict(X_range_poly)
        ax4.plot(naoh_range, y_trend, color=alkali_colors['naoh_only'], linewidth=3, alpha=0.8)
    
    # NaOH+Na2SiO3 combined activation trend line
    if len(combined_data) > 3:
        poly_features = PolynomialFeatures(degree=2)
        X_combined_poly = poly_features.fit_transform(combined_data[naoh_col].values.reshape(-1, 1))
        poly_reg = LinearRegression().fit(X_combined_poly, combined_data['UCS(MPa)'])
        
        combined_range = np.linspace(combined_data[naoh_col].min(), combined_data[naoh_col].max(), 100)
        X_range_poly = poly_features.transform(combined_range.reshape(-1, 1))
        y_trend = poly_reg.predict(X_range_poly)
        ax4.plot(combined_range, y_trend, color=alkali_colors['naoh_silicate'], linewidth=3, alpha=0.8)
    
    ax4.set_xlabel('NaOH Content (%)', fontsize=18, fontweight='bold')
    ax4.set_ylabel('UCS (MPa)', fontsize=18, fontweight='bold')
    ax4.set_title('(d) NaOH Content vs UCS by Activator Type', fontsize=20, fontweight='bold', pad=15)
    ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.tick_params(axis='both', labelsize=14, width=2)
    ax4.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax4.set_facecolor(alkali_colors['background'])
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Save images
    plt.savefig(os.path.join(alkali_effect_dir, 'alkali_activator_effect_analysis.tiff'), 
                dpi=600, format='tiff', bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'alkali_activator_effect_analysis.png'), 
                dpi=600, format='png', bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'alkali_activator_effect_analysis.pdf'), 
                format='pdf', bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.show()
    plt.close()
    
    # Save four subplots separately
    print("\nSaving four subplots separately...")
    
    # 1. Save first subplot separately - UCS distribution comparison box plot
    fig1, ax1 = plt.subplots(figsize=(10, 8))
    
    # Redraw box plot
    bp = ax1.boxplot([naoh_only_ucs, combined_ucs], 
                     labels=['NaOH Only', 'NaOH + Na2SiO3'],
                     patch_artist=True, notch=True, showmeans=True,
                     meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='black', markersize=8),
                     flierprops=dict(marker='o', markerfacecolor='red', markersize=5, alpha=0.5))
    
    bp['boxes'][0].set_facecolor(alkali_colors['naoh_only'])
    bp['boxes'][1].set_facecolor(alkali_colors['naoh_silicate'])
    
    ax1.set_ylabel('UCS (MPa)', fontsize=18, fontweight='bold')
    ax1.set_title('(a) UCS Distribution Comparison by Activator Type', fontsize=20, fontweight='bold', pad=15)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.tick_params(axis='both', labelsize=14, width=2)
    ax1.set_facecolor(alkali_colors['background'])
    
    # Add statistical information
    significance_en = "Highly Significant (p < 0.001)" if p_value < 0.001 else \
                     "Very Significant (p < 0.01)" if p_value < 0.01 else \
                     "Significant (p < 0.05)" if p_value < 0.05 else \
                     "Not Significant (p >= 0.05)"
    
    ax1.text(0.02, 0.98, f'Mean improvement: {mean_improvement:.2f} MPa\n'
                         f'Relative improvement: {relative_improvement:.1f}%\n'
                         f'Significance: {significance_en}',
             transform=ax1.transAxes, fontsize=12, fontweight='bold',
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot1_ucs_distribution_comparison.tiff'), 
                dpi=600, format='tiff', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot1_ucs_distribution_comparison.png'), 
                dpi=600, format='png', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot1_ucs_distribution_comparison.pdf'), 
                format='pdf', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.show()            
    plt.close()
    
    # 2. Save second subplot separately - model prediction accuracy scatter plot
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    
    ax2.scatter(naoh_only_ucs, pred_naoh_only, 
               color=alkali_colors['naoh_only'], alpha=0.7, s=60,
               label='NaOH Only', edgecolors='white', linewidth=1)
    ax2.scatter(combined_ucs, pred_combined, 
               color=alkali_colors['naoh_silicate'], alpha=0.7, s=60,
               label='NaOH + Na2SiO3', edgecolors='white', linewidth=1)
    
    # Add 1:1 line
    min_val = min(np.min(naoh_only_ucs), np.min(combined_ucs), 
                  np.min(pred_naoh_only), np.min(pred_combined))
    max_val = max(np.max(naoh_only_ucs), np.max(combined_ucs), 
                  np.max(pred_naoh_only), np.max(pred_combined))
    ax2.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, alpha=0.8)
    
    ax2.set_xlabel('Actual UCS (MPa)', fontsize=18, fontweight='bold')
    ax2.set_ylabel('Predicted UCS (MPa)', fontsize=18, fontweight='bold')
    ax2.set_title('(b) Model Prediction Accuracy by Activator Type', fontsize=20, fontweight='bold', pad=15)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.tick_params(axis='both', labelsize=14, width=2)
    ax2.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax2.set_facecolor(alkali_colors['background'])
    
    plt.tight_layout()
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot2_model_prediction_accuracy.tiff'), 
                dpi=600, format='tiff', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot2_model_prediction_accuracy.png'), 
                dpi=600, format='png', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot2_model_prediction_accuracy.pdf'), 
                format='pdf', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.show()            
    plt.close()
    
    # 3. Save third subplot separately - quantified improvement effect bar chart
    fig3, ax3 = plt.subplots(figsize=(10, 8))
    
    categories = ['Absolute\nImprovement\n(MPa)', 'Relative\nImprovement\n(%)']
    actual_values = [mean_improvement, relative_improvement]
    predicted_values = [pred_mean_improvement, pred_relative_improvement]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax3.bar(x - width/2, actual_values, width, 
                   color=alkali_colors['naoh_only'], alpha=0.8,
                   label='Actual Data', edgecolor='white', linewidth=2)
    bars2 = ax3.bar(x + width/2, predicted_values, width,
                   color=alkali_colors['naoh_silicate'], alpha=0.8,
                   label='Model Prediction', edgecolor='white', linewidth=2)
    
    # Add numerical labels
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        height1 = bar1.get_height()
        height2 = bar2.get_height()
        ax3.text(bar1.get_x() + bar1.get_width()/2., height1 + 0.1,
                f'{height1:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
        ax3.text(bar2.get_x() + bar2.get_width()/2., height2 + 0.1,
                f'{height2:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax3.set_ylabel('Improvement Value', fontsize=18, fontweight='bold')
    ax3.set_title('(c) Quantified Enhancement Effect', fontsize=20, fontweight='bold', pad=15)

    ax3.set_xticks(x)
    ax3.set_xticklabels(categories, fontsize=14)
    ax3.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax3.tick_params(axis='both', labelsize=14, width=2)
    ax3.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax3.set_facecolor(alkali_colors['background'])
    
    plt.tight_layout()
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot3_quantified_enhancement_effect.tiff'), 
                dpi=600, format='tiff', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot3_quantified_enhancement_effect.png'), 
                dpi=600, format='png', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot3_quantified_enhancement_effect.pdf'), 
                format='pdf', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.show()            
    plt.close()
    
    # 4. Save fourth subplot separately - NaOH content vs UCS relationship
    fig4, ax4 = plt.subplots(figsize=(10, 8))
    
    # Plot relationship between NaOH content and UCS
    naoh_col = 'NaOH' if 'NaOH' in full_data.columns else 'NaOH(%)'
    
    # Color by activator type
    ax4.scatter(naoh_only_data[naoh_col], naoh_only_data['UCS(MPa)'],
               color=alkali_colors['naoh_only'], alpha=0.7, s=60,
               label='NaOH Only', edgecolors='white', linewidth=1)
    ax4.scatter(combined_data[naoh_col], combined_data['UCS(MPa)'],
               color=alkali_colors['naoh_silicate'], alpha=0.7, s=60,
               label='NaOH + Na2SiO3', edgecolors='white', linewidth=1)
    
    # Add trend lines
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.linear_model import LinearRegression
    
    # NaOH only activation trend line
    if len(naoh_only_data) > 3:
        poly_features = PolynomialFeatures(degree=2)
        X_naoh_poly = poly_features.fit_transform(naoh_only_data[naoh_col].values.reshape(-1, 1))
        poly_reg = LinearRegression().fit(X_naoh_poly, naoh_only_data['UCS(MPa)'])
        
        naoh_range = np.linspace(naoh_only_data[naoh_col].min(), naoh_only_data[naoh_col].max(), 100)
        X_range_poly = poly_features.transform(naoh_range.reshape(-1, 1))
        y_trend = poly_reg.predict(X_range_poly)
        ax4.plot(naoh_range, y_trend, color=alkali_colors['naoh_only'], linewidth=3, alpha=0.8)
    
    # NaOH+Na2SiO3 combined activation trend line
    if len(combined_data) > 3:
        poly_features = PolynomialFeatures(degree=2)
        X_combined_poly = poly_features.fit_transform(combined_data[naoh_col].values.reshape(-1, 1))
        poly_reg = LinearRegression().fit(X_combined_poly, combined_data['UCS(MPa)'])
        
        combined_range = np.linspace(combined_data[naoh_col].min(), combined_data[naoh_col].max(), 100)
        X_range_poly = poly_features.transform(combined_range.reshape(-1, 1))
        y_trend = poly_reg.predict(X_range_poly)
        ax4.plot(combined_range, y_trend, color=alkali_colors['naoh_silicate'], linewidth=3, alpha=0.8)
    
    ax4.set_xlabel('NaOH Content (%)', fontsize=18, fontweight='bold')
    ax4.set_ylabel('UCS (MPa)', fontsize=18, fontweight='bold')
    ax4.set_title('(d) NaOH Content vs UCS by Activator Type', fontsize=20, fontweight='bold', pad=15)
    ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.tick_params(axis='both', labelsize=14, width=2)
    ax4.legend(fontsize=14, frameon=True, fancybox=True, shadow=True)
    ax4.set_facecolor(alkali_colors['background'])
    
    plt.tight_layout()
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot4_naoh_content_vs_ucs.tiff'), 
                dpi=600, format='tiff', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot4_naoh_content_vs_ucs.png'), 
                dpi=600, format='png', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(alkali_effect_dir, 'subplot4_naoh_content_vs_ucs.pdf'), 
                format='pdf', bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.show()            
    plt.close()
    
    print("Four subplots saved separately!")
    print("Saved subplot files:")
    print("- subplot1_ucs_distribution_comparison.{tiff,png,pdf}")
    print("- subplot2_model_prediction_accuracy.{tiff,png,pdf}")
    print("- subplot3_quantified_enhancement_effect.{tiff,png,pdf}")
    print("- subplot4_naoh_content_vs_ucs.{tiff,png,pdf}")
    
    # Save detailed statistical results
    stats_comparison.to_csv(os.path.join(alkali_effect_dir, 'activator_type_statistics.csv'), index=False)
    
    # Save effect analysis results
    effect_analysis = pd.DataFrame({
        'Metric': ['Absolute_Improvement_MPa', 'Relative_Improvement_Percent', 
                   'T_Statistic', 'P_Value', 'Effect_Size_Cohens_d',
                   'Model_Pred_Absolute_Improvement_MPa', 'Model_Pred_Relative_Improvement_Percent'],
        'Value': [mean_improvement, relative_improvement, t_stat, p_value, effect_size,
                  pred_mean_improvement, pred_relative_improvement],
        'Interpretation': [f'{mean_improvement:.2f} MPa improvement with combined activator',
                          f'{relative_improvement:.1f}% relative enhancement',
                          f'T-test statistic: {t_stat:.3f}',
                          significance_en,
                          f'Effect size: {effect_size:.3f} ({"Large" if abs(effect_size) > 0.8 else "Medium" if abs(effect_size) > 0.5 else "Small"})',
                          f'Model predicted {pred_mean_improvement:.2f} MPa improvement',
                          f'Model predicted {pred_relative_improvement:.1f}% enhancement']
    })
    
    effect_analysis.to_csv(os.path.join(alkali_effect_dir, 'alkali_effect_analysis_results.csv'), index=False)
    
    print(f"\nActivator effect analysis completed!")
    print(f"Results saved to: {alkali_effect_dir}")
    print(f"- Statistical comparison: activator_type_statistics.csv")
    print(f"- Effect analysis: alkali_effect_analysis_results.csv")
    print(f"- Visualization: alkali_activator_effect_analysis.{{'tiff','png','pdf'}}")
    
    # Engineering application recommendations
    print(f"\nEngineering application recommendations:")
    if relative_improvement > 20:
        recommendation = "Strongly recommend using NaOH+Na2SiO3 combined activator"
        reason = f"Can significantly improve UCS strength by {relative_improvement:.1f}%"
    elif relative_improvement > 10:
        recommendation = "Recommend using NaOH+Na2SiO3 combined activator"
        reason = f"Can effectively improve UCS strength by {relative_improvement:.1f}%"
    elif relative_improvement > 5:
        recommendation = "Consider using NaOH+Na2SiO3 combined activator"
        reason = f"Can moderately improve UCS strength by {relative_improvement:.1f}%"
    else:
        recommendation = "Both activators show similar effects"
        reason = "Selection can be based on cost and process requirements"
    
    print(f"Recommended approach: {recommendation}")
    print(f"Reason: {reason}")
    print(f"Statistical significance: {significance_en}")
    
else:
    print("Warning: Insufficient data grouping for effective activator effect analysis")
    print("Please check if the data contains sufficient NaOH only and combined activation samples")

print("\n" + "="*80)
print("Alkali Activator Type Effect Analysis Completed")
print("="*80)



