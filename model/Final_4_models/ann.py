
# # Code Block 1: Import necessary libraries and initialize settings

# %%
# Code Block 1: Import necessary libraries and initialization settings
import sys
import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Activation
from tensorflow.keras.regularizers import l1_l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from keras_tuner.tuners import BayesianOptimization
import keras_tuner
from pathlib import Path
import joblib
from tensorflow.keras.optimizers import Adam
import shap
from pdpbox import pdp

# Set project path
project_root = r"C:\JunzanLi_project\Stabilized Soils\upload_to_github"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from feature_engineering.data_loader import DataLoader

# GPU settings
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("GPU available, memory growth enabled")
    except RuntimeError as e:
        print(e)
else:
    print("GPU not available, will use CPU")

# Mixed precision training settings
policy = tf.keras.mixed_precision.Policy('mixed_float16')
tf.keras.mixed_precision.set_global_policy(policy)

# matplotlib settings
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 18
plt.rcParams['axes.labelsize'] = 30
plt.rcParams['xtick.labelsize'] = 18
plt.rcParams['ytick.labelsize'] = 18
plt.rcParams['legend.fontsize'] = 18
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# Set random seeds
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# Define paths
MODELS_DIR = os.path.join(project_root, 'MODEL_TRAINED', 'ANN_MODEL')
TUNER_DIR = os.path.join(MODELS_DIR, 'tuner')
CHECKPOINT_DIR = os.path.join(MODELS_DIR, 'checkpoints')
HISTORY_FILE = os.path.join(MODELS_DIR, 'training_history.json')
SCALER_FILE = os.path.join(MODELS_DIR, 'scaler.pkl')

# Create necessary directories
for directory in [MODELS_DIR, TUNER_DIR, CHECKPOINT_DIR]:
    os.makedirs(directory, exist_ok=True)

# Code Block 2: Define model building and evaluation functions
def build_model(hp, input_shape):
    """Build neural network model"""
    model = Sequential()
    
    # First layer (input layer)
    model.add(Dense(
        units=hp.Int('units1', min_value=32, max_value=256, step=32),
        input_shape=input_shape,
        kernel_regularizer=l1_l2(l1=hp.Float('l1', 1e-6, 1e-2, sampling='log'),
                                l2=hp.Float('l2', 1e-6, 1e-2, sampling='log'))
    ))
    model.add(BatchNormalization())
    model.add(Activation('relu'))
    model.add(Dropout(hp.Float('dropout1', 0.1, 0.5, step=0.1)))
    
    # Intermediate layers
    for i in range(hp.Int('n_layers', 1, 3)):
        model.add(Dense(
            units=hp.Int(f'units{i+2}', min_value=16, max_value=128, step=16),
            kernel_regularizer=l1_l2(l1=hp.Float(f'l1_{i+2}', 1e-6, 1e-2, sampling='log'),
                                   l2=hp.Float(f'l2_{i+2}', 1e-6, 1e-2, sampling='log'))
        ))
        model.add(BatchNormalization())
        model.add(Activation('relu'))
        model.add(Dropout(hp.Float(f'dropout{i+2}', 0.1, 0.5, step=0.1)))
    
    # Output layer
    model.add(Dense(1))
    
    # Compile model
    optimizer = Adam(
        learning_rate=hp.Float('learning_rate', 1e-4, 1e-2, sampling='log')
    )
    model.compile(
        optimizer=optimizer,
        loss='mse',
        metrics=['mae', 'mse', 'mape']
    )
    
    return model

def calculate_metrics(y_true, y_pred):
    """Calculate multiple evaluation metrics"""
    # 1. R²
    r2 = r2_score(y_true, y_pred)
    
    # 2. RMSE
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # 3. MAE
    mae = mean_absolute_error(y_true, y_pred)
    
    # 4. MAPE
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    # 5. RPD (Ratio of Performance to Deviation)
    rpd = np.std(y_true) / np.sqrt(mean_squared_error(y_true, y_pred))
    
    # 6. RPIQ (Ratio of Performance to Interquartile Range)
    q75, q25 = np.percentile(y_true, [75, 25])
    iqr = q75 - q25
    rpiq = iqr / rmse

    # 7. MSE
    mse = mean_squared_error(y_true, y_pred)
    
    # 8. EVS
    evs = explained_variance_score(y_true, y_pred)
    
    # 9. MPE
    mpe = np.mean((y_true - y_pred) / y_true) * 100
    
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

# Code Block 3: Data loading and model training
def load_and_preprocess_data():
    """Load and preprocess data"""
    # Load data
    data_loader = DataLoader()
    X, y = data_loader.load_data()
    feature_names = data_loader.get_feature_names()
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_SEED, shuffle=True
    )
    
    # Standardize data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    joblib.dump(scaler, SCALER_FILE)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, feature_names

def load_training_history():
    """Load training history"""
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    return {
        'trials': [],
        'best_trial': None,
        'completed_trials': 0
    }

def save_training_history(history):
    """Save training history"""
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=4)

def create_callbacks(trial_id):
    """Create callback functions"""
    callbacks = [
        # Early stopping
        EarlyStopping(
            monitor='val_loss',
            patience=50,
            restore_best_weights=True,
            verbose=1
        ),
        # Learning rate scheduling
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=20,
            min_lr=1e-6,
            verbose=1
        ),
        # Model checkpoint
        ModelCheckpoint(
            filepath=os.path.join(CHECKPOINT_DIR, f'trial_{trial_id}_checkpoint.h5'),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]
    return callbacks

# 使用普通的BayesianOptimization代替自定义类
def train_model(X_train, y_train, input_shape):
    """Train model with support for resuming training and cross-validation"""
    # Check if trained model exists
    model_save_path = os.path.join(MODELS_DIR, 'best_model.h5')
    hp_save_path = os.path.join(MODELS_DIR, 'best_hyperparameters.json')
    cv_results_path = os.path.join(MODELS_DIR, 'cv_results.json')
    
    if os.path.exists(model_save_path) and os.path.exists(hp_save_path):
        print("\nFound trained model, loading...")
        best_model = tf.keras.models.load_model(model_save_path)
        
        # Load hyperparameters
        with open(hp_save_path, 'r') as f:
            hp_dict = json.load(f)
            print("\nLoaded model hyperparameters:")
            for param, value in hp_dict.items():
                print(f"{param}: {value}")
        
        # Ask user whether to continue using existing model
        use_existing = input("\nUse existing model? (y/n): ").strip().lower()
        if use_existing == 'y':
            print("Using trained model...")
            # Create a dummy history object to avoid subsequent code errors
            history = type('obj', (object,), {'history': {'val_loss': [0], 'loss': [0]}})
            return best_model, history, hp_dict
        else:
            print("\nWill retrain model...")
    else:
        print("\nNo trained model found, starting new training process...")
    
    print("\nStarting model training...")
    
    # Create tuner - use standard BayesianOptimization to avoid serialization issues
    print("\nCreating hyperparameter tuner...")
    
    # Check if tuner directory exists and decide whether to reuse based on user choice
    if os.path.exists(TUNER_DIR) and os.path.isdir(TUNER_DIR) and os.listdir(TUNER_DIR):
        reuse_tuner = input("\nFound existing hyperparameter search records, continue previous search? (y/n): ").strip().lower()
        overwrite = reuse_tuner != 'y'
        if not overwrite:
            print("Continuing previous hyperparameter search...")
        else:
            print("Will restart hyperparameter search...")
    else:
        overwrite = True
        print("Will start new hyperparameter search...")}]}}}
    
    tuner = keras_tuner.BayesianOptimization(
        hypermodel=lambda hp: build_model(hp, input_shape),
        objective=keras_tuner.Objective('val_mae', direction='min'),
        max_trials=100,
        directory=TUNER_DIR,
        project_name='ann_tuning',
        overwrite=overwrite
    )
    
    # Set search strategy
    print("\nHyperparameter search space:")
    tuner.search_space_summary()
    
    # If continuing previous search, show number of completed trials
    if not overwrite and hasattr(tuner, 'oracle') and hasattr(tuner.oracle, 'trials'):
        completed_trials = len(tuner.oracle.trials)
        print(f"\nCompleted {completed_trials} trials")
        
        # If best parameters exist, show current best parameters
        if completed_trials > 0:
            try:
                best_hp = tuner.get_best_hyperparameters()[0]
                print("\nCurrent best hyperparameters:")
                for param, value in best_hp.values.items():
                    print(f"{param}: {value}")
                
                best_trial = tuner.oracle.get_best_trials(1)[0]
                print(f"Best validation MAE: {best_trial.score:.4f}")
            except:
                print("Unable to get current best parameters")
    
    # Set up cross-validation
    n_splits = 5
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    
    # Store cross-validation results
    cv_results = {
        'fold_scores': [],
        'fold_histories': [],
        'best_fold': None,
        'best_score': float('inf')
    }
    
    # Search for best hyperparameters
    print("\nStarting hyperparameter search...")
    tuner.search(
        X_train,
        y_train,
        epochs=500,
        batch_size=32,
        validation_split=0.2,
        callbacks=create_callbacks('search'),
        verbose=1
    )
    
    # Get best hyperparameters
    print("\nGetting best hyperparameters...")
    best_hp = tuner.get_best_hyperparameters()[0]
    print("\nBest hyperparameters:")
    for param, value in best_hp.values.items():
        print(f"{param}: {value}")
    
    # Perform cross-validation with best hyperparameters
    print(f"\nStarting {n_splits}-fold cross-validation...")
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
        print(f"\nTraining fold {fold+1}...")
        
        # Split training and validation sets
        X_train_fold, X_val_fold = X_train[train_idx], X_train[val_idx]
        y_train_fold, y_val_fold = y_train[train_idx], y_train[val_idx]
        
        # Build model
        model = tuner.hypermodel.build(best_hp)
        
        # Train model
        history = model.fit(
            X_train_fold,
            y_train_fold,
            epochs=1000,
            batch_size=32,
            validation_data=(X_val_fold, y_val_fold),
            callbacks=create_callbacks(f'fold_{fold}'),
            verbose=1
        )
        
        # Evaluate model
        val_mae = history.history['val_mae'][-1]
        cv_results['fold_scores'].append(val_mae)
        cv_results['fold_histories'].append(history.history)
        
        # Update best model
        if val_mae < cv_results['best_score']:
            cv_results['best_score'] = val_mae
            cv_results['best_fold'] = fold
            best_model = model
    
    # Save cross-validation results
    with open(cv_results_path, 'w') as f:
        json.dump({
            'fold_scores': cv_results['fold_scores'],
            'best_fold': cv_results['best_fold'],
            'best_score': cv_results['best_score'],
            'mean_score': np.mean(cv_results['fold_scores']),
            'std_score': np.std(cv_results['fold_scores'])
        }, f, indent=4)
    
    # Save best model
    best_model.save(model_save_path)
    print(f"\nBest model saved to: {model_save_path}")
    
    # Manually save hyperparameters
    with open(hp_save_path, 'w') as f:
        json.dump({k: str(v) for k, v in best_hp.values.items()}, f, indent=4)
    print(f"Best hyperparameters saved to: {hp_save_path}")
    
    # Print cross-validation results
    print("\nCross-validation results:")
    print(f"Best fold: {cv_results['best_fold'] + 1}")
    print(f"Best validation MAE: {cv_results['best_score']:.4f}")
    print(f"Average validation MAE: {np.mean(cv_results['fold_scores']):.4f}")
    print(f"Validation MAE standard deviation: {np.std(cv_results['fold_scores']):.4f}")
    
    return best_model, cv_results['fold_histories'][cv_results['best_fold']], best_hp

if __name__ == "__main__":
    print("\nStarting data loading and preprocessing...")
    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data()
    print(f"\nDataset size:")
    print(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"Test set: {X_test.shape[0]} samples, {X_test.shape[1]} features")
    
    input_shape = (X_train.shape[1],)
    best_model, history, best_hp = train_model(X_train, y_train, input_shape)
    
    # Model evaluation
    print("\nModel evaluation:")
    y_train_pred = best_model.predict(X_train).flatten()
    y_test_pred = best_model.predict(X_test).flatten()
    
    print("\nTraining set evaluation results:")
    train_metrics = calculate_metrics(y_train, y_train_pred)
    for metric, value in train_metrics.items():
        print(f"{metric}: {value:.4f}")
    
    print("\nTest set evaluation results:")
    test_metrics = calculate_metrics(y_test, y_test_pred)
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")
    
    print("\nTraining completed!")



# %%
print("\nPreparing SHAP analysis data...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"Feature names: {math_feature_names}")
print(f"Number of features: {len(math_feature_names)}")

# 使用所有训练数据
X_sample_original = X_train[:, :len(math_feature_names)]  # Only take original features
print(f"Feature shape for SHAP analysis: {X_sample_original.shape}")

print("\nStarting SHAP value calculation...")
try:
    # 获取最后一层模型
    last_model = model.models[-1]
    
    print(f"Using all training data for SHAP analysis, sample count: {X_sample_original.shape[0]}")

    # Try using GPU computation
    if USE_GPU:
        try:
            print("\nTrying to compute SHAP values using GPU...")
            # Transfer data to GPU
            X_gpu = cp.array(X_sample_original)  # Use original features
            
            # Create TreeExplainer with GPU support
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # Compute SHAP values in batches
            batch_size = 100  # Increase batch size
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"Computing SHAP values in {n_batches} batches...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"Processing batch {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # Clean up GPU memory
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # Merge results from all batches
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # Clean up GPU memory
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU computation completed")
            
        except Exception as e:
            print(f"GPU computation failed: {str(e)}")
            print("Switching to CPU computation...")
            USE_GPU = False

    # If GPU computation failed or not enabled, use CPU computation
    if not USE_GPU:
        print("\nUsing CPU to compute SHAP values...")
        # Create TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # Compute SHAP values in batches
        batch_size = 100  # Increase batch size
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"Computing SHAP values in {n_batches} batches...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"Processing batch {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # Use original features
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # Clean up memory
            del batch_data
            del batch_shap_values
        
        # Merge results from all batches
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU computation completed")

    # 生成可视化
    print("\nStarting visualization generation...")

    # 1. SHAP Summary Plot
    print("Generating SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("Generating SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (Only analyze the most important features)
    print("Generating SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # Only analyze top 2 most important features

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # Calculate feature interactions
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # Use original features
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # Generate dependency plot
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # Use original features
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. Save analysis results
    print("Saving analysis results...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP analysis completed! Results saved to output directory.")
    print("\nFeature importance ranking (based on mean |SHAP values|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nError occurred during SHAP analysis: {str(e)}")
    print("Using model native feature importance as alternative...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # Only take original feature importance
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\nModel native feature importance saved.")
    print("\nFeature importance ranking:")
    print(feature_importance)

# %%
print("\nPreparing SHAP analysis data...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"Feature names: {math_feature_names}")
print(f"Number of features: {len(math_feature_names)}")

# 使用所有训练数据
X_sample_original = X_train[:, :len(math_feature_names)]  # Only take original features
print(f"Feature shape for SHAP analysis: {X_sample_original.shape}")

print("\nStarting SHAP value calculation...")
try:
    # 获取最后一层模型
    last_model = model.models[-1]
    
    print(f"Using all training data for SHAP analysis, sample count: {X_sample_original.shape[0]}")

    # 尝试使用GPU计算
    if USE_GPU:
        try:
            print("\nTrying to compute SHAP values using GPU...")
            # Transfer data to GPU
            X_gpu = cp.array(X_sample_original)  # Use original features
            
            # Create TreeExplainer with GPU support
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # Compute SHAP values in batches
            batch_size = 100  # Increase batch size
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"Computing SHAP values in {n_batches} batches...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"Processing batch {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # Clean up GPU memory
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # Merge results from all batches
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # Clean up GPU memory
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU computation completed")
            
        except Exception as e:
            print(f"GPU computation failed: {str(e)}")
            print("Switching to CPU computation...")
            USE_GPU = False

    # If GPU computation failed or not enabled, use CPU computation
    if not USE_GPU:
        print("\nUsing CPU to compute SHAP values...")
        # 创建TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # Compute SHAP values in batches
        batch_size = 100  # Increase batch size
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"Computing SHAP values in {n_batches} batches...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"Processing batch {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # Use original features
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # Clean memory
            del batch_data
            del batch_shap_values
        
        # Merge all batch results
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU computation completed")

    # 生成可视化
    print("\nStarting visualization generation...")

    # 1. SHAP Summary Plot
    print("Generating SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("Generating SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (只分析最重要的特征)
    print("Generating SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # Only analyze top 2 most important features

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # Calculate feature interactions
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # Use original features
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # Generate dependence plot
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # Use original features
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. Save analysis results
    print("Saving analysis results...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP analysis completed! Results saved to output directory.")
    print("\nFeature importance ranking (based on mean |SHAP values|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nError occurred during SHAP analysis: {str(e)}")
    print("Using model native feature importance as alternative...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # Only take original feature importance
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\nModel native feature importance saved.")
    print("\nFeature importance ranking:")
    print(feature_importance)

# %%
print("\nPreparing SHAP analysis data...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"Feature names: {math_feature_names}")
print(f"Number of features: {len(math_feature_names)}")

# 使用所有训练数据
X_sample_original = X_train[:, :len(math_feature_names)]  # Only take original features
print(f"Feature shape for SHAP analysis: {X_sample_original.shape}")

print("\nStarting SHAP value calculation...")
try:
    # 获取最后一层模型
    last_model = model.models[-1]
    
    print(f"Using all training data for SHAP analysis, sample count: {X_sample_original.shape[0]}")

    # 尝试使用GPU计算
    if USE_GPU:
        try:
            print("\nAttempting GPU computation for SHAP values...")
            # Transfer data to GPU
            X_gpu = cp.array(X_sample_original)  # Use original features
            
            # 创建带有GPU支持的TreeExplainer
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # Compute SHAP values in batches
            batch_size = 100  # Increase batch size
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"Computing SHAP values in {n_batches} batches...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"Processing batch {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # Clean GPU memory
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # Merge all batch results
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # 清理GPU内存
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU computation completed")
            
        except Exception as e:
            print(f"GPU computation failed: {str(e)}")
            print("Switching to CPU computation...")
            USE_GPU = False

    # If GPU computation failed or not enabled, use CPU computation
    if not USE_GPU:
        print("\nUsing CPU to compute SHAP values...")
        # 创建TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # 分批计算SHAP值
        batch_size = 100  # Increase batch size
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"Computing SHAP values in {n_batches} batches...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"Processing batch {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # Use original features
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # 清理内存
            del batch_data
            del batch_shap_values
        
        # 合并所有批次的结果
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU computation completed")

    # 生成可视化
    print("\nStarting visualization generation...")

    # 1. SHAP Summary Plot
    print("Generating SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("Generating SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (只分析最重要的特征)
    print("Generating SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # Only analyze top 2 most important features

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # Calculate feature interaction
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # Use original features
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # Generate dependence plot
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # Use original features
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. 保存分析结果
    print("Saving analysis results...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP analysis completed! Results saved to output directory.")
    print("\nFeature importance ranking (based on mean |SHAP values|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nError occurred during SHAP analysis: {str(e)}")
    print("Using native feature importance as alternative...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # Only take original feature importance
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\nNative feature importance saved.")
    print("\nFeature importance ranking:")
    print(feature_importance)

# %%
print("\nPreparing SHAP analysis data...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"Feature names: {math_feature_names}")
print(f"Number of features: {len(math_feature_names)}")

# 使用所有训练数据
X_sample_original = X_train[:, :len(math_feature_names)]  # 只取原始特征
print(f"Feature shape for SHAP analysis: {X_sample_original.shape}")

print("\nStarting SHAP value calculation...")
try:
    # 获取最后一层模型
    last_model = model.models[-1]
    
    print(f"Using all training data for SHAP analysis, sample count: {X_sample_original.shape[0]}")

    # Try using GPU computation
    if USE_GPU:
        try:
            print("\nTrying to compute SHAP values using GPU...")
            # Transfer data to GPU
            X_gpu = cp.array(X_sample_original)  # Use original features
            
            # 创建带有GPU支持的TreeExplainer
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # Compute SHAP values in batches
            batch_size = 100  # Increase batch size
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"Computing SHAP values in {n_batches} batches...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"Processing batch {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # 清理GPU内存
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # 合并所有批次的结果
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # 清理GPU内存
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU computation completed")
            
        except Exception as e:
            print(f"GPU computation failed: {str(e)}")
            print("Switching to CPU computation...")
            USE_GPU = False

    # 如果GPU计算失败或未启用，使用CPU计算
    if not USE_GPU:
        print("\nUsing CPU to compute SHAP values...")
        # 创建TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # 分批计算SHAP值
        batch_size = 100  # Increase batch size
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"Computing SHAP values in {n_batches} batches...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"Processing batch {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # Use original features
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # 清理内存
            del batch_data
            del batch_shap_values
        
        # 合并所有批次的结果
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU computation completed")

    # 生成可视化
    print("\nStarting visualization generation...")

    # 1. SHAP Summary Plot
    print("Generating SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("Generating SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (只分析最重要的特征)
    print("Generating SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # Only analyze top 2 most important features

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # 计算特征交互
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # Use original features
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # 生成依赖图
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # Use original features
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. 保存分析结果
    print("Saving analysis results...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP analysis completed! Results saved to output directory.")
    print("\nFeature importance ranking (based on mean |SHAP values|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nError occurred during SHAP analysis: {str(e)}")
    print("Using native feature importance as alternative...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # Only take importance of original features
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\nNative model feature importance saved.")
    print("\nFeature importance ranking:")
    print(feature_importance)

# %%
print("\nPreparing SHAP analysis data...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"Feature names: {math_feature_names}")
print(f"Number of features: {len(math_feature_names)}")

# 使用所有训练数据
X_sample_original = X_train[:, :len(math_feature_names)]  # Only take original features
print(f"Feature shape for SHAP analysis: {X_sample_original.shape}")

print("\nStarting SHAP value calculation...")
try:
    # 获取最后一层模型
    last_model = model.models[-1]
    
    print(f"Using all training data for SHAP analysis, sample count: {X_sample_original.shape[0]}")

    # 尝试使用GPU计算
    if USE_GPU:
        try:
            print("\nTrying to compute SHAP values using GPU...")
            # 将数据转移到GPU
            X_gpu = cp.array(X_sample_original)  # Use original features
            
            # 创建带有GPU支持的TreeExplainer
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # 分批计算SHAP值
            batch_size = 100  # Increase batch size
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"Computing SHAP values in {n_batches} batches...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"Processing batch {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # 清理GPU内存
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # 合并所有批次的结果
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # 清理GPU内存
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU computation completed")
            
        except Exception as e:
            print(f"GPU computation failed: {str(e)}")
            print("Switching to CPU computation...")
            USE_GPU = False

    # If GPU computation failed or not enabled, use CPU computation
    if not USE_GPU:
        print("\nUsing CPU to compute SHAP values...")
        # 创建TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # 分批计算SHAP值
        batch_size = 100  # 增加批处理大小
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"Computing SHAP values in {n_batches} batches...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"Processing batch {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # Use original features
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # 清理内存
            del batch_data
            del batch_shap_values
        
        # 合并所有批次的结果
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU computation completed")

    # 生成可视化
    print("\nStarting visualization generation...")

    # 1. SHAP Summary Plot
    print("Generating SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("Generating SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (只分析最重要的特征)
    print("Generating SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # Only analyze top 2 most important features

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # 计算特征交互
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # Use original features
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # 生成依赖图
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # Use original features
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. 保存分析结果
    print("Saving analysis results...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP analysis completed! Results saved to output directory.")
    print("\nFeature importance ranking (based on mean |SHAP value|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nError occurred during SHAP analysis: {str(e)}")
    print("Using native model feature importance as alternative...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # Only take original feature importance
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\nNative model feature importance saved.")
    print("\nFeature importance ranking:")
    print(feature_importance)

# %%
print("\nPreparing SHAP analysis data...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"Feature names: {math_feature_names}")
print(f"Number of features: {len(math_feature_names)}")

# Use all training data
X_sample_original = X_train[:, :len(math_feature_names)]  # Only take original features
print(f"Feature shape for SHAP analysis: {X_sample_original.shape}")

print("\nStarting SHAP value calculation...")
try:
    # Get the last layer model
    last_model = model.models[-1]
    
    print(f"Using all training data for SHAP analysis, sample count: {X_sample_original.shape[0]}")

    # Try using GPU computation
    if USE_GPU:
        try:
            print("\nTrying to compute SHAP values using GPU...")
            # Transfer data to GPU
            X_gpu = cp.array(X_sample_original)  # Use original features
            
            # 创建带有GPU支持的TreeExplainer
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # 分批计算SHAP值
            batch_size = 100  # Increase batch size
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"Computing SHAP values in {n_batches} batches...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"Processing batch {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # Clean up GPU memory
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # Merge results from all batches
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # Clean up GPU memory
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU computation completed")
            
        except Exception as e:
            print(f"GPU computation failed: {str(e)}")
            print("Switching to CPU computation...")
            USE_GPU = False

    # 如果GPU计算失败或未启用，使用CPU计算
    if not USE_GPU:
        print("\nUsing CPU to compute SHAP values...")
        # 创建TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # Batch processing SHAP values
        batch_size = 100  # Increase batch size
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"Computing SHAP values in {n_batches} batches...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"Processing batch {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # 使用原始特征
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # 清理内存
            del batch_data
            del batch_shap_values
        
        # Merge all batch results
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU computation completed")

    # Generate visualizations
    print("\nStarting visualization generation...")

    # 1. SHAP Summary Plot
    print("Generating SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("Generating SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (只分析最重要的特征)
    print("Generating SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # 只分析前两个最重要的特征

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # 计算特征交互
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # Use original features
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # 生成依赖图
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # Use original features
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. 保存分析结果
    print("Saving analysis results...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP analysis completed! Results have been saved to the output directory.")
    print("\nFeature importance ranking (based on mean |SHAP value|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nError occurred during SHAP analysis: {str(e)}")
    print("Using native model feature importance as alternative...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # Only take original features' importance
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\nSaved native model feature importance.")
    print("\nFeature importance ranking:")
    print(feature_importance)

# %%
print("\nPreparing SHAP analysis data...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"Feature names: {math_feature_names}")
print(f"Number of features: {len(math_feature_names)}")

# Use all training data
X_sample_original = X_train[:, :len(math_feature_names)]  # Only take original features
print(f"Feature shape for SHAP analysis: {X_sample_original.shape}")

print("\nStarting SHAP value calculation...")
try:
    # Get the last model
    last_model = model.models[-1]
    
    print(f"Using all training data for SHAP analysis, sample count: {X_sample_original.shape[0]}")

    # 尝试使用GPU计算
    if USE_GPU:
        try:
            print("\n尝试使用GPU计算SHAP值...")
            # 将数据转移到GPU
            X_gpu = cp.array(X_sample_original)  # 使用原始特征
            
            # 创建带有GPU支持的TreeExplainer
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # Compute SHAP values in batches
            batch_size = 100  # Increase batch size
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"Computing SHAP values in {n_batches} batches...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"Processing batch {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # 清理GPU内存
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # 合并所有批次的结果
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # Clean GPU memory
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU computation completed")
            
        except Exception as e:
            print(f"GPU computation failed: {str(e)}")
            print("Switching to CPU computation...")
            USE_GPU = False

    # 如果GPU计算失败或未启用，使用CPU计算
    if not USE_GPU:
        print("\nUsing CPU to compute SHAP values...")
        # 创建TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # 分批计算SHAP值
        batch_size = 100  # 增加批处理大小
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"Computing SHAP values in {n_batches} batches...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"Processing batch {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # Use original features
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # 清理内存
            del batch_data
            del batch_shap_values
        
        # 合并所有批次的结果
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU computation completed")

    # Generate visualizations
    print("\nStarting visualization generation...")

    # 1. SHAP Summary Plot
    print("Generating SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("Generating SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (Only analyze the most important features)
    print("Generating SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # Only analyze top 2 most important features

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # Calculate feature interactions
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # Use original features
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # Generate dependence plots
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # Use original features
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. Save analysis results
    print("Saving analysis results...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP analysis completed! Results saved to output directory.")
    print("\nFeature importance ranking (based on mean |SHAP value|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nError occurred during SHAP analysis: {str(e)}")
    print("Using native model feature importance as alternative...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # Only take original feature importance
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\nNative model feature importance saved.")
    print("\nFeature importance ranking:")
    print(feature_importance)

# %% [markdown]
# # Code Block 2: Model Evaluation and Visualization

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
# Prediction
y_train_pred = best_model.predict(X_train).flatten()
y_test_pred = best_model.predict(X_test).flatten()

# Calculate evaluation metrics
train_metrics = calculate_metrics(y_train, y_train_pred)
test_metrics = calculate_metrics(y_test, y_test_pred)

print("\nTraining set evaluation results:")
for metric, value in train_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nTest set evaluation results:")
for metric, value in test_metrics.items():
    print(f"{metric}: {value:.4f}")

def plot_combined_prediction_scatter(y_train, y_train_pred, y_test, y_test_pred):
    """Plot combined prediction scatter plot for training and test sets"""
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111)
    
    # Calculate overall prediction range
    y_all = np.concatenate([y_train, y_test])
    y_min, y_max = min(y_all), max(y_all)
    line_x = np.linspace(y_min*0.8, y_max*1.2, 100)
    
    # Plot diagonal line and error lines
    ax.plot(line_x, line_x, 'k-', label='Perfect prediction', zorder=1)
    ax.plot(line_x, line_x*1.15, 'k--', label='±15% error', alpha=0.5, zorder=1)
    ax.plot(line_x, line_x*0.85, 'k--', alpha=0.5, zorder=1)
    
    # Plot training and test set scatter points
    ax.scatter(y_train, y_train_pred, c='#FF0000', alpha=0.6, label='Training set', s=100, zorder=2)
    ax.scatter(y_test, y_test_pred, c='#0000FF', alpha=0.6, label='Test set', s=100, zorder=2)
    
    # Set labels and title
    ax.set_xlabel('Actual values (MPa)', fontsize=30)
    ax.set_ylabel('Predicted values (MPa)', fontsize=30)
    ax.set_title('Predicted vs Actual values', fontsize=30)
    
    # Set grid and legend
    ax.grid(True, linestyle='--', alpha=0.3, color='#cccccc')
    ax.set_facecolor('white')
    legend = ax.legend(frameon=True, fancybox=True, shadow=True, fontsize=30, loc='upper left')
    
    # Set axis range
    ax_min = min(ax.get_xlim()[0], ax.get_ylim()[0])
    ax_max = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.set_xlim(ax_min, ax_max)
    ax.set_ylim(ax_min, ax_max)
    
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'ANN_MODEL','ANN_prediction_scatter.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    return train_metrics, test_metrics
def export_scatter_data_to_excel(y_train, y_train_pred, y_test, y_test_pred):
    """Export scatter plot data to Excel file"""
    # 创建DataFrame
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
    
    # 合并数据
    combined_df = pd.concat([train_df, test_df], ignore_index=True)
    
    # 保存到Excel
    excel_path = os.path.join(project_root, 'MODEL_TRAINED', 'ANN_MODEL', 'ANN_scatter_plot_data.xlsx')
    combined_df.to_excel(excel_path, index=False)
    print(f"\nScatter plot data exported to: {excel_path}")

# Export scatter plot data to Excel
print("\nExporting scatter plot data to Excel...")
export_scatter_data_to_excel(y_train, y_train_pred, y_test, y_test_pred)


# 绘制组合预测散点图
train_metrics, test_metrics = plot_combined_prediction_scatter(y_train, y_train_pred, y_test, y_test_pred)


# %%
print("\n准备SHAP分析数据...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"Feature names: {math_feature_names}")
print(f"Number of features: {len(math_feature_names)}")

# Use all training data
X_sample_original = X_train[:, :len(math_feature_names)]  # Only take original features
print(f"Feature shape for SHAP analysis: {X_sample_original.shape}")

print("\nStarting SHAP value calculation...")
try:
    # Get the last model
    last_model = model.models[-1]
    
    print(f"Using all training data for SHAP analysis, sample count: {X_sample_original.shape[0]}")

    # Try using GPU computation
    if USE_GPU:
        try:
            print("\nTrying to compute SHAP values using GPU...")
            # Transfer data to GPU
            X_gpu = cp.array(X_sample_original)  # Use original features
            
            # 创建带有GPU支持的TreeExplainer
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # 分批计算SHAP值
            batch_size = 100  # 增加批处理大小
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"Computing SHAP values in {n_batches} batches...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"Processing batch {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # 清理GPU内存
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # 合并所有批次的结果
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # 清理GPU内存
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU computation completed")
            
        except Exception as e:
            print(f"GPU computation failed: {str(e)}")
            print("Switching to CPU computation...")
            USE_GPU = False

    # If GPU computation failed or not enabled, use CPU computation
    if not USE_GPU:
        print("\nUsing CPU to compute SHAP values...")
        # 创建TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # 分批计算SHAP值
        batch_size = 100  # 增加批处理大小
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"分{n_batches}批计算SHAP值...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"Processing batch {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # 使用原始特征
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # 清理内存
            del batch_data
            del batch_shap_values
        
        # 合并所有批次的结果
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU计算完成")

    # Generate visualizations
    print("\nStarting visualization generation...")

    # 1. SHAP Summary Plot
    print("Generating SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("Generating SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (only analyze most important features)
    print("Generating SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # Only analyze top 2 most important features

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # 计算特征交互
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # Use original features
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # 生成依赖图
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # Use original features
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. Save analysis results
    print("Saving analysis results...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP analysis completed! Results have been saved to the output directory.")
    print("\nFeature importance ranking (based on mean |SHAP values|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nError occurred during SHAP analysis: {str(e)}")
    print("Using native model feature importance as an alternative...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # Only take original feature importance
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\nNative model feature importance has been saved.")
    print("\nFeature importance ranking:")
    print(feature_importance)

# %%
print("\n准备SHAP分析数据...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"特征名称: {math_feature_names}")
print(f"特征数量: {len(math_feature_names)}")

# 使用所有训练数据
X_sample_original = X_train[:, :len(math_feature_names)]  # 只取原始特征
print(f"SHAP分析使用的特征形状: {X_sample_original.shape}")

print("\n开始计算SHAP值...")
try:
    # 获取最后一层模型
    last_model = model.models[-1]
    
    print(f"使用所有训练数据进行SHAP分析，样本数量: {X_sample_original.shape[0]}")

    # Try using GPU computation
    if USE_GPU:
        try:
            print("\nTrying to compute SHAP values using GPU...")
            # Transfer data to GPU
            X_gpu = cp.array(X_sample_original)  # Use original features
            
            # Create TreeExplainer with GPU support
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # Batch processing of SHAP values
            batch_size = 100  # Increase batch size
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"Computing SHAP values in {n_batches} batches...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"Processing batch {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # Clean GPU memory
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # Merge results from all batches
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # Clean GPU memory
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU computation completed")
            
        except Exception as e:
            print(f"GPU computation failed: {str(e)}")
            print("Switching to CPU computation...")
            USE_GPU = False

    # If GPU computation failed or not enabled, use CPU computation
    if not USE_GPU:
        print("\nUsing CPU to compute SHAP values...")
        # Create TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # Batch compute SHAP values
        batch_size = 100  # Increase batch size
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"Computing SHAP values in {n_batches} batches...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"Processing batch {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # Use original features
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # Clean memory
            del batch_data
            del batch_shap_values
        
        # Merge results from all batches
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU computation completed")

    # Generate visualizations
    print("\nStarting visualization generation...")

    # 1. SHAP Summary Plot
    print("Generating SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("Generating SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (only analyze most important features)
    print("Generating SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # Only analyze top 2 most important features

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # Calculate feature interaction
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # Use original features
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # Generate dependence plot
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # Use original features
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. Save analysis results
    print("Saving analysis results...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP analysis completed! Results have been saved to the output directory.")
    print("\nFeature importance ranking (based on mean |SHAP values|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nError occurred during SHAP analysis: {str(e)}")
    print("Using native model feature importance as an alternative...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # Only take original feature importance
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\nNative model feature importance has been saved.")
    print("\nFeature importance ranking:")
    print(feature_importance)

# %%
print("\n准备SHAP分析数据...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"特征名称: {math_feature_names}")
print(f"特征数量: {len(math_feature_names)}")

# 使用所有训练数据
X_sample_original = X_train[:, :len(math_feature_names)]  # 只取原始特征
print(f"SHAP分析使用的特征形状: {X_sample_original.shape}")

print("\n开始计算SHAP值...")
try:
    # 获取最后一层模型
    last_model = model.models[-1]
    
    print(f"使用所有训练数据进行SHAP分析，样本数量: {X_sample_original.shape[0]}")

    # Try GPU computation
    if USE_GPU:
        try:
            print("\nTrying to compute SHAP values using GPU...")
            # Transfer data to GPU
            X_gpu = cp.array(X_sample_original)  # Use original features
            
            # Create TreeExplainer with GPU support
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # Batch processing SHAP values
            batch_size = 100  # Increase batch size
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"Computing SHAP values in {n_batches} batches...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"Processing batch {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # Clean GPU memory
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # Merge results from all batches
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # Clean GPU memory
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU计算完成")
            
        except Exception as e:
            print(f"GPU计算失败: {str(e)}")
            print("切换到CPU计算...")
            USE_GPU = False

    # 如果GPU计算失败或未启用，使用CPU计算
    if not USE_GPU:
        print("\n使用CPU计算SHAP值...")
        # 创建TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # Batch processing SHAP values
        batch_size = 100  # Increase batch size
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"Computing SHAP values in {n_batches} batches...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"Processing batch {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # Use original features
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # Clean memory
            del batch_data
            del batch_shap_values
        
        # Merge results from all batches
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU computation completed")

    # 生成可视化
    print("\n开始生成可视化...")

    # 1. SHAP Summary Plot
    print("生成SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("生成SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (only analyze most important features)
    print("Generating SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # Only analyze top 2 most important features

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # Calculate feature interaction
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # Use original features
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # Generate dependence plot
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # Use original features
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. Save analysis results
    print("Saving analysis results...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP analysis completed! Results have been saved to output directory.")
    print("\nFeature importance ranking (based on mean |SHAP value|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nError occurred during SHAP analysis: {str(e)}")
    print("Using native model feature importance as alternative...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # Only take original feature importance
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\nNative model feature importance has been saved.")
    print("\nFeature importance ranking:")
    print(feature_importance)

# %%
print("\nPreparing SHAP analysis data...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"特征名称: {math_feature_names}")
print(f"特征数量: {len(math_feature_names)}")

# 使用所有训练数据
X_sample_original = X_train[:, :len(math_feature_names)]  # 只取原始特征
print(f"SHAP分析使用的特征形状: {X_sample_original.shape}")

print("\n开始计算SHAP值...")
try:
    # 获取最后一层模型
    last_model = model.models[-1]
    
    print(f"使用所有训练数据进行SHAP分析，样本数量: {X_sample_original.shape[0]}")

    # 尝试使用GPU计算
    if USE_GPU:
        try:
            print("\n尝试使用GPU计算SHAP值...")
            # 将数据转移到GPU
            X_gpu = cp.array(X_sample_original)  # 使用原始特征
            
            # Create TreeExplainer with GPU support
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # Batch compute SHAP values
            batch_size = 100  # Increase batch size
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"Computing SHAP values in {n_batches} batches...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"Processing batch {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # Clean GPU memory
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # Merge all batch results
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # Clean GPU memory
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU computation completed")
            
        except Exception as e:
            print(f"GPU computation failed: {str(e)}")
            print("Switching to CPU computation...")
            USE_GPU = False

    # If GPU computation failed or not enabled, use CPU computation
    if not USE_GPU:
        print("\nUsing CPU to compute SHAP values...")
        # Create TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # Batch compute SHAP values
        batch_size = 100  # Increase batch size
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"Computing SHAP values in {n_batches} batches...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"Processing batch {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # Use original features
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # Clean memory
            del batch_data
            del batch_shap_values
        
        # Merge all batch results
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU computation completed")

    # Generate visualizations
    print("\nStarting visualization generation...")

    # 1. SHAP Summary Plot
    print("Generating SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("Generating SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # Use original features
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (only analyze the most important features)
    print("Generating SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # Only analyze top 2 most important features

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # Calculate feature interaction
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # Use original features
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # Generate dependence plot
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # Use original features
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. Save analysis results
    print("Saving analysis results...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP analysis completed! Results have been saved to output directory.")
    print("\nFeature importance ranking (based on mean |SHAP value|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nError occurred during SHAP analysis: {str(e)}")
    print("Using native model feature importance as alternative...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # Only take original feature importance
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\nNative model feature importance has been saved.")
    print("\nFeature importance ranking:")
    print(feature_importance)

# %%
print("\n准备SHAP分析数据...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"特征名称: {math_feature_names}")
print(f"特征数量: {len(math_feature_names)}")

# 使用所有训练数据
X_sample_original = X_train[:, :len(math_feature_names)]  # 只取原始特征
print(f"SHAP分析使用的特征形状: {X_sample_original.shape}")

print("\n开始计算SHAP值...")
try:
    # 获取最后一层模型
    last_model = model.models[-1]
    
    print(f"使用所有训练数据进行SHAP分析，样本数量: {X_sample_original.shape[0]}")

    # 尝试使用GPU计算
    if USE_GPU:
        try:
            print("\n尝试使用GPU计算SHAP值...")
            # 将数据转移到GPU
            X_gpu = cp.array(X_sample_original)  # 使用原始特征
            
            # 创建带有GPU支持的TreeExplainer
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # 分批计算SHAP值
            batch_size = 100  # 增加批处理大小
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"分{n_batches}批计算SHAP值...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"处理批次 {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # 清理GPU内存
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # 合并所有批次的结果
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # 清理GPU内存
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU计算完成")
            
        except Exception as e:
            print(f"GPU计算失败: {str(e)}")
            print("切换到CPU计算...")
            USE_GPU = False

    # 如果GPU计算失败或未启用，使用CPU计算
    if not USE_GPU:
        print("\n使用CPU计算SHAP值...")
        # 创建TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # 分批计算SHAP值
        batch_size = 100  # 增加批处理大小
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"分{n_batches}批计算SHAP值...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"处理批次 {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # 使用原始特征
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # 清理内存
            del batch_data
            del batch_shap_values
        
        # 合并所有批次的结果
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU计算完成")

    # 生成可视化
    print("\n开始生成可视化...")

    # 1. SHAP Summary Plot
    print("生成SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("生成SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (只分析最重要的特征)
    print("生成SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # 只分析前两个最重要的特征

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # 计算特征交互
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # 使用原始特征
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # 生成依赖图
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # 使用原始特征
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. 保存分析结果
    print("保存分析结果...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP分析完成！结果已保存到输出目录。")
    print("\n特征重要性排名 (基于平均|SHAP值|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nSHAP分析过程中出现错误: {str(e)}")
    print("使用模型原生特征重要性作为替代...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # 只取原始特征的重要性
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\n已保存模型原生特征重要性。")
    print("\n特征重要性排名:")
    print(feature_importance)

# %%
print("\n准备SHAP分析数据...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"特征名称: {math_feature_names}")
print(f"特征数量: {len(math_feature_names)}")

# 使用所有训练数据
X_sample_original = X_train[:, :len(math_feature_names)]  # 只取原始特征
print(f"SHAP分析使用的特征形状: {X_sample_original.shape}")

print("\n开始计算SHAP值...")
try:
    # 获取最后一层模型
    last_model = model.models[-1]
    
    print(f"使用所有训练数据进行SHAP分析，样本数量: {X_sample_original.shape[0]}")

    # 尝试使用GPU计算
    if USE_GPU:
        try:
            print("\n尝试使用GPU计算SHAP值...")
            # 将数据转移到GPU
            X_gpu = cp.array(X_sample_original)  # 使用原始特征
            
            # 创建带有GPU支持的TreeExplainer
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # 分批计算SHAP值
            batch_size = 100  # 增加批处理大小
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"分{n_batches}批计算SHAP值...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"处理批次 {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # 清理GPU内存
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # 合并所有批次的结果
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # 清理GPU内存
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU计算完成")
            
        except Exception as e:
            print(f"GPU计算失败: {str(e)}")
            print("切换到CPU计算...")
            USE_GPU = False

    # 如果GPU计算失败或未启用，使用CPU计算
    if not USE_GPU:
        print("\n使用CPU计算SHAP值...")
        # 创建TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # 分批计算SHAP值
        batch_size = 100  # 增加批处理大小
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"分{n_batches}批计算SHAP值...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"处理批次 {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # 使用原始特征
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # 清理内存
            del batch_data
            del batch_shap_values
        
        # 合并所有批次的结果
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU计算完成")

    # 生成可视化
    print("\n开始生成可视化...")

    # 1. SHAP Summary Plot
    print("生成SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("生成SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (只分析最重要的特征)
    print("生成SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # 只分析前两个最重要的特征

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # 计算特征交互
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # 使用原始特征
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # 生成依赖图
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # 使用原始特征
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. 保存分析结果
    print("保存分析结果...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP分析完成！结果已保存到输出目录。")
    print("\n特征重要性排名 (基于平均|SHAP值|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nSHAP分析过程中出现错误: {str(e)}")
    print("使用模型原生特征重要性作为替代...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # 只取原始特征的重要性
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\n已保存模型原生特征重要性。")
    print("\n特征重要性排名:")
    print(feature_importance)

# %%
print("\n准备SHAP分析数据...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"特征名称: {math_feature_names}")
print(f"特征数量: {len(math_feature_names)}")

# 使用所有训练数据
X_sample_original = X_train[:, :len(math_feature_names)]  # 只取原始特征
print(f"SHAP分析使用的特征形状: {X_sample_original.shape}")

print("\n开始计算SHAP值...")
try:
    # 获取最后一层模型
    last_model = model.models[-1]
    
    print(f"使用所有训练数据进行SHAP分析，样本数量: {X_sample_original.shape[0]}")

    # 尝试使用GPU计算
    if USE_GPU:
        try:
            print("\n尝试使用GPU计算SHAP值...")
            # 将数据转移到GPU
            X_gpu = cp.array(X_sample_original)  # 使用原始特征
            
            # 创建带有GPU支持的TreeExplainer
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # 分批计算SHAP值
            batch_size = 100  # 增加批处理大小
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"分{n_batches}批计算SHAP值...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"处理批次 {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # 清理GPU内存
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # 合并所有批次的结果
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # 清理GPU内存
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU计算完成")
            
        except Exception as e:
            print(f"GPU计算失败: {str(e)}")
            print("切换到CPU计算...")
            USE_GPU = False

    # 如果GPU计算失败或未启用，使用CPU计算
    if not USE_GPU:
        print("\n使用CPU计算SHAP值...")
        # 创建TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # 分批计算SHAP值
        batch_size = 100  # 增加批处理大小
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"分{n_batches}批计算SHAP值...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"处理批次 {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # 使用原始特征
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # 清理内存
            del batch_data
            del batch_shap_values
        
        # 合并所有批次的结果
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU计算完成")

    # 生成可视化
    print("\n开始生成可视化...")

    # 1. SHAP Summary Plot
    print("生成SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("生成SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (只分析最重要的特征)
    print("生成SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # 只分析前两个最重要的特征

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # 计算特征交互
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # 使用原始特征
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # 生成依赖图
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # 使用原始特征
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. 保存分析结果
    print("保存分析结果...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP分析完成！结果已保存到输出目录。")
    print("\n特征重要性排名 (基于平均|SHAP值|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nSHAP分析过程中出现错误: {str(e)}")
    print("使用模型原生特征重要性作为替代...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # 只取原始特征的重要性
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\n已保存模型原生特征重要性。")
    print("\n特征重要性排名:")
    print(feature_importance)

# %%
print("\n准备SHAP分析数据...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"特征名称: {math_feature_names}")
print(f"特征数量: {len(math_feature_names)}")

# 使用所有训练数据
X_sample_original = X_train[:, :len(math_feature_names)]  # 只取原始特征
print(f"SHAP分析使用的特征形状: {X_sample_original.shape}")

print("\n开始计算SHAP值...")
try:
    # 获取最后一层模型
    last_model = model.models[-1]
    
    print(f"使用所有训练数据进行SHAP分析，样本数量: {X_sample_original.shape[0]}")

    # 尝试使用GPU计算
    if USE_GPU:
        try:
            print("\n尝试使用GPU计算SHAP值...")
            # 将数据转移到GPU
            X_gpu = cp.array(X_sample_original)  # 使用原始特征
            
            # 创建带有GPU支持的TreeExplainer
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # 分批计算SHAP值
            batch_size = 100  # 增加批处理大小
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"分{n_batches}批计算SHAP值...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"处理批次 {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # 清理GPU内存
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # 合并所有批次的结果
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # 清理GPU内存
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU计算完成")
            
        except Exception as e:
            print(f"GPU计算失败: {str(e)}")
            print("切换到CPU计算...")
            USE_GPU = False

    # 如果GPU计算失败或未启用，使用CPU计算
    if not USE_GPU:
        print("\n使用CPU计算SHAP值...")
        # 创建TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # 分批计算SHAP值
        batch_size = 100  # 增加批处理大小
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"分{n_batches}批计算SHAP值...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"处理批次 {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # 使用原始特征
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # 清理内存
            del batch_data
            del batch_shap_values
        
        # 合并所有批次的结果
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU计算完成")

    # 生成可视化
    print("\n开始生成可视化...")

    # 1. SHAP Summary Plot
    print("生成SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("生成SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (只分析最重要的特征)
    print("生成SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # 只分析前两个最重要的特征

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # 计算特征交互
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # 使用原始特征
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # 生成依赖图
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # 使用原始特征
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. 保存分析结果
    print("保存分析结果...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP分析完成！结果已保存到输出目录。")
    print("\n特征重要性排名 (基于平均|SHAP值|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nSHAP分析过程中出现错误: {str(e)}")
    print("使用模型原生特征重要性作为替代...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # 只取原始特征的重要性
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\n已保存模型原生特征重要性。")
    print("\n特征重要性排名:")
    print(feature_importance)

# %%
print("\n准备SHAP分析数据...")
feature_names = data_loader.get_feature_names()
math_feature_names = [raw_to_math.get(name, name) for name in feature_names]
print(f"特征名称: {math_feature_names}")
print(f"特征数量: {len(math_feature_names)}")

# 使用所有训练数据
X_sample_original = X_train[:, :len(math_feature_names)]  # 只取原始特征
print(f"SHAP分析使用的特征形状: {X_sample_original.shape}")

print("\n开始计算SHAP值...")
try:
    # 获取最后一层模型
    last_model = model.models[-1]
    
    print(f"使用所有训练数据进行SHAP分析，样本数量: {X_sample_original.shape[0]}")

    # 尝试使用GPU计算
    if USE_GPU:
        try:
            print("\n尝试使用GPU计算SHAP值...")
            # 将数据转移到GPU
            X_gpu = cp.array(X_sample_original)  # 使用原始特征
            
            # 创建带有GPU支持的TreeExplainer
            explainer = shap.TreeExplainer(
                last_model,
                feature_perturbation="interventional",
                check_additivity=False,
                model_output='raw'
            )
            
            # 分批计算SHAP值
            batch_size = 100  # 增加批处理大小
            n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
            all_shap_values = []
            
            print(f"分{n_batches}批计算SHAP值...")
            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
                print(f"处理批次 {i+1}/{n_batches}...")
                
                batch_data = X_gpu[start_idx:end_idx]
                batch_shap_values = explainer.shap_values(cp.asnumpy(batch_data))
                all_shap_values.append(batch_shap_values)
                
                # 清理GPU内存
                del batch_data
                del batch_shap_values
                cp.get_default_memory_pool().free_all_blocks()
            
            # 合并所有批次的结果
            shap_values = np.concatenate(all_shap_values, axis=0)
            
            # 清理GPU内存
            del X_gpu
            cp.get_default_memory_pool().free_all_blocks()
            print("GPU计算完成")
            
        except Exception as e:
            print(f"GPU计算失败: {str(e)}")
            print("切换到CPU计算...")
            USE_GPU = False

    # 如果GPU计算失败或未启用，使用CPU计算
    if not USE_GPU:
        print("\n使用CPU计算SHAP值...")
        # 创建TreeExplainer
        explainer = shap.TreeExplainer(
            last_model,
            feature_perturbation="interventional",
            check_additivity=False,
            model_output='raw'
        )
        
        # 分批计算SHAP值
        batch_size = 100  # 增加批处理大小
        n_batches = int(np.ceil(X_sample_original.shape[0] / batch_size))
        all_shap_values = []
        
        print(f"分{n_batches}批计算SHAP值...")
        for i in range(n_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, X_sample_original.shape[0])
            print(f"处理批次 {i+1}/{n_batches}...")
            
            batch_data = X_sample_original[start_idx:end_idx]  # 使用原始特征
            batch_shap_values = explainer.shap_values(batch_data)
            all_shap_values.append(batch_shap_values)
            
            # 清理内存
            del batch_data
            del batch_shap_values
        
        # 合并所有批次的结果
        shap_values = np.concatenate(all_shap_values, axis=0)
        print("CPU计算完成")

    # 生成可视化
    print("\n开始生成可视化...")

    # 1. SHAP Summary Plot
    print("生成SHAP Summary Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        show=False,
        plot_size=(10, 6)
    )
    plt.title('Global SHAP Feature Impact', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_summary.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 2. SHAP Bar Plot
    print("生成SHAP Bar Plot...")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_values, 
        X_sample_original,  # 使用原始特征
        feature_names=math_feature_names,
        plot_type="bar",
        show=False
    )
    plt.title('SHAP Feature Importance Ranking', fontsize=16, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_importance.tiff'),
                dpi=300, format='tiff', bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 3. SHAP Dependence Plots (只分析最重要的特征)
    print("生成SHAP Dependence Plots...")
    feature_importance = np.abs(shap_values).mean(0)
    top_features_idx = np.argsort(-feature_importance)[:2]  # 只分析前两个最重要的特征

    for i, idx in enumerate(top_features_idx):
        plt.figure(figsize=(8, 5))
        
        # 计算特征交互
        other_features_idx = [j for j in range(len(math_feature_names)) if j != idx]
        interaction_values = np.zeros(len(other_features_idx))
        
        for k, other_idx in enumerate(other_features_idx):
            interaction_values[k] = np.abs(np.corrcoef(
                shap_values[:, idx],
                X_sample_original[:, other_idx]  # 使用原始特征
            )[0,1])
        
        interaction_feature = other_features_idx[np.argmax(interaction_values)]
        
        # 生成依赖图
        shap.dependence_plot(
            idx,
            shap_values,
            X_sample_original,  # 使用原始特征
            feature_names=math_feature_names,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence Plot: {math_feature_names[idx]}', 
                 fontsize=16, pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', f'shap_dependence_{i+1}.tiff'),
                    dpi=300, format='tiff', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()

    # 4. 保存分析结果
    print("保存分析结果...")
    mean_abs_shap = pd.DataFrame({
        'Feature': math_feature_names,
        'SHAP_Importance': np.abs(shap_values).mean(0),
        'Abs_Max_SHAP': np.abs(shap_values).max(0),
        'Mean_SHAP': shap_values.mean(0),
        'Std_SHAP': shap_values.std(0)
    })
    mean_abs_shap = mean_abs_shap.sort_values('SHAP_Importance', ascending=False)
    mean_abs_shap.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'shap_feature_importance.csv'), index=False)
    
    print("\nSHAP分析完成！结果已保存到输出目录。")
    print("\n特征重要性排名 (基于平均|SHAP值|):")
    print(mean_abs_shap)

except Exception as e:
    print(f"\nSHAP分析过程中出现错误: {str(e)}")
    print("使用模型原生特征重要性作为替代...")
    
    feature_importance = model.models[-1].feature_importances_[:len(math_feature_names)]  # 只取原始特征的重要性
    feature_importance = pd.DataFrame({
        'Feature': math_feature_names,
        'Importance': feature_importance
    })
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    feature_importance.to_csv(os.path.join(project_root, 'MODEL_TRAINED', 'DEEP_FOREST_MODEL', 'feature_importance.csv'), index=False)
    print("\n已保存模型原生特征重要性。")
    print("\n特征重要性排名:")
    print(feature_importance)

# %% [markdown]
# # Code Block 3: SHAP Analysis

# %%
# Code Block 5: SHAP analysis
print("\nStarting SHAP analysis...")

# 创建背景数据集
background = shap.sample(X_train, 100)  # Use 100 samples as background

# 创建SHAP解释器
explainer = shap.KernelExplainer(model.predict, background)

# 计算SHAP值
shap_values = explainer.shap_values(X_train[:100])  # Calculate SHAP values using first 100 samples
if isinstance(shap_values, list):
    shap_values = shap_values[0]  # For regression output, take the first element

# 1. SHAP Summary Plot (Waterfall Plot)
print("\nDisplaying SHAP summary plot...")
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_train[:100], feature_names=feature_names)
plt.savefig(os.path.join(MODEL_SAVE_DIR, 'shap_summary.tiff'), 
            dpi=300, format='tiff', bbox_inches='tight')
plt.show()

# 2. SHAP Bar Plot (Feature Importance Bar Chart)
print("\nDisplaying SHAP feature importance bar chart...")
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_train[:100], feature_names=feature_names, plot_type="bar")
plt.savefig(os.path.join(MODEL_SAVE_DIR, 'shap_importance.tiff'), 
            dpi=300, format='tiff', bbox_inches='tight')
plt.show()

# 3. SHAP Global Analysis (Global Interpretation Plot)
print("\nDisplaying SHAP global interpretation plot...")
plt.figure(figsize=(15, 10))
# Calculate global impact of each feature
global_shap_values = np.abs(shap_values).mean(0)
feature_importance = pd.DataFrame(list(zip(feature_names, global_shap_values)), 
                                columns=['Feature', 'SHAP Value'])
feature_importance = feature_importance.sort_values('SHAP Value', ascending=True)

# Create horizontal bar chart
plt.barh(feature_importance['Feature'], feature_importance['SHAP Value'])
plt.xlabel('Mean |SHAP Value|')
plt.title('Global Feature Impact')
plt.tight_layout()
plt.savefig(os.path.join(MODEL_SAVE_DIR, 'shap_global_impact.tiff'), 
            dpi=300, format='tiff', bbox_inches='tight')
plt.show()

# 4. SHAP Dependence Plots (Dependency Plots)
print("\nDisplaying SHAP dependence plots for top 5 most important features...")
feature_importance = np.abs(shap_values).mean(0)
feature_importance_order = np.argsort(-feature_importance)

for i in range(5):
    feature_idx = feature_importance_order[i]
    plt.figure(figsize=(10, 6))
    shap.dependence_plot(
        feature_idx, 
        shap_values, 
        X_train[:100],
        feature_names=feature_names
    )
    plt.savefig(os.path.join(MODEL_SAVE_DIR, f'shap_dependence_{i+1}.tiff'), 
                dpi=300, format='tiff', bbox_inches='tight')
    plt.show()

# 5. SHAP Force Plot (局部解释)
print("\nDisplaying SHAP Force Plot for the first sample...")
plt.figure(figsize=(15, 3))
shap.force_plot(
    explainer.expected_value[0] if isinstance(explainer.expected_value, list) else explainer.expected_value,
    shap_values[0,:],
    X_train[0,:],
    feature_names=feature_names,
    matplotlib=True
)
plt.savefig(os.path.join(MODEL_SAVE_DIR, 'shap_force_plot.tiff'), 
            dpi=300, format='tiff', bbox_inches='tight')
plt.show()

# Print feature importance ranking
print("\nFeature importance ranking (based on mean |SHAP value|):")
mean_abs_shap = pd.DataFrame({
    'Feature': feature_names,
    'Importance': np.abs(shap_values).mean(0)
})
mean_abs_shap = mean_abs_shap.sort_values('Importance', ascending=False)
print(mean_abs_shap)

# %% [markdown]
# # Code Block 4: PDP Analysis

# %%
# Code Block 6: PDP Analysis
print("\nStarting PDP analysis...")

# 1. Univariate PDP Analysis
print("\nPerforming univariate PDP analysis...")
# Create PDP for the top 5 most important features
for feature in mean_abs_shap['Feature'].head():
    print(f"\nAnalyzing feature: {feature}")
    feature_idx = feature_names.index(feature)
    
    # Create PDP object
    pdp_result = pdp.pdp_isolate(
        model=model.predict,
        dataset=X_train,
        model_features=feature_names,
        feature=feature_idx
    )
    
    # Plot PDP chart
    plt.figure(figsize=(10, 6))
    fig, axes = pdp.pdp_plot(
        pdp_result,
        feature_name=feature,
        center=True,
        plot_lines=True,
        frac_to_plot=100,
        plot_pts_dist=True
    )
    
    plt.suptitle(f'Partial Dependence Plot for {feature}', fontsize=14)
    plt.tight_layout()
    plt.show()
    
    # Print statistics
    print(f"PDP statistics for feature {feature}:")
    print(f"Minimum impact value: {pdp_result.pdp.min():.4f}")
    print(f"Maximum impact value: {pdp_result.pdp.max():.4f}")
    print(f"Impact range: {pdp_result.pdp.max() - pdp_result.pdp.min():.4f}")

# 2. Bivariate PDP Analysis
print("\nPerforming bivariate PDP analysis...")

# Select the top 3 most important features for pairwise combination analysis
top_features = mean_abs_shap['Feature'].head(3).tolist()
for i in range(len(top_features)):
    for j in range(i + 1, len(top_features)):
        feature1, feature2 = top_features[i], top_features[j]
        print(f"\nAnalyzing feature pair: {feature1} - {feature2}")
        
        # Get feature indices
        feature1_idx = feature_names.index(feature1)
        feature2_idx = feature_names.index(feature2)
        
        # Create interaction PDP and plot
        inter_result = pdp.pdp_interact(
            model=model.predict,
            dataset=X_train,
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
        
        plt.suptitle(f'Interaction Dependence Plot for {feature1} and {feature2}', fontsize=14)
        plt.tight_layout()
        plt.show()
        
        # Print interaction statistics
        print(f"Interaction statistics for feature pair {feature1}-{feature2}:")
        print(f"Minimum interaction impact value: {inter_result.pdp.min():.4f}")
        print(f"Maximum interaction impact value: {inter_result.pdp.max():.4f}")
        print(f"Interaction impact range: {inter_result.pdp.max() - inter_result.pdp.min():.4f}")

# 3. Print summary information
print("\nPDP Analysis Summary:")
print("\nUnivariate PDP analysis shows the marginal effects of each important feature on model predictions.")
print("These charts show how changes in feature values affect model prediction results,")
print("helping us understand the nonlinear relationships between features and target variables.")

print("\nBivariate PDP analysis reveals interaction effects between important features,")
print("showing the joint impact on prediction results when two features change simultaneously through contour plots.")
print("This helps us understand the synergistic effects between features.")


