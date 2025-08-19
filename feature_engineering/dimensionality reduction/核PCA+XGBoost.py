import sys
import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
from bayes_opt import BayesianOptimization
import xgboost as xgb
import multiprocessing
import warnings
import pandas as pd
from matplotlib.patches import Rectangle
warnings.filterwarnings('ignore')

# 设置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 添加父目录到系统路径
try:
    # 当作为脚本运行时
    current_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # 当在Jupyter Notebook中运行时
    current_dir = os.path.abspath('')
    
parent_dir = os.path.dirname(os.path.dirname(current_dir))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from feature_engineering.data_loader import DataLoader

def predict_with_best_iteration(model, X):
    """Predict using the best iteration if available to reduce overfitting bias."""
    try:
        # xgboost>=1.6
        return model.predict(X, iteration_range=(0, model.best_iteration + 1))
    except Exception:
        try:
            # fallback for older versions
            booster = model.get_booster()
            if hasattr(booster, 'best_ntree_limit'):
                return model.predict(X, ntree_limit=booster.best_ntree_limit)
        except Exception:
            pass
    return model.predict(X)

def analyze_pca_components(explained_variance_ratios):
    """
    分析PCA主成分的重要性
    """
    # 计算累积方差解释比例
    cumulative_variance = np.cumsum(explained_variance_ratios)
    
    print("=== Principal Component Importance Analysis ===\n")
    
    # 1. Individual importance analysis
    print("1. Individual contribution of each principal component:")
    for i, ratio in enumerate(explained_variance_ratios, 1):
        importance_level = "Extremely High" if ratio > 0.15 else "High" if ratio > 0.10 else "Medium" if ratio > 0.05 else "Low" if ratio > 0.03 else "Very Low"
        print(f"   PC{i}: {ratio:.4f} ({ratio*100:.2f}%) - {importance_level} importance")
    
    print("\n" + "="*60)
    
    # 2. Cumulative importance analysis
    print("2. Cumulative explained variance ratio:")
    milestones = [0.5, 0.7, 0.8, 0.9, 0.95]
    milestone_components = []
    
    for i, cum_var in enumerate(cumulative_variance, 1):
        print(f"   First {i:2d} components: {cum_var:.4f} ({cum_var*100:.2f}%)")
        
        # Check if important milestones are reached
        for milestone in milestones:
            if cum_var >= milestone and milestone not in [m[1] for m in milestone_components]:
                milestone_components.append((i, milestone))
    
    print("\n" + "="*60)
    
    # 3. Important milestone analysis
    print("3. Important milestones:")
    for components, threshold in milestone_components:
        print(f"   First {components} components explain {threshold*100:.0f}% of variance")
    
    print("\n" + "="*60)
    
    # 4. Principal component classification
    print("4. Principal component importance classification:")
    
    # Core components (>10%)
    core_components = [i+1 for i, ratio in enumerate(explained_variance_ratios) if ratio > 0.10]
    print(f"   Core components (>10%): PC{core_components} - These are the most critical")
    
    # Important components (5-10%)
    important_components = [i+1 for i, ratio in enumerate(explained_variance_ratios) if 0.05 < ratio <= 0.10]
    print(f"   Important components (5-10%): PC{important_components} - These are very important, should not be ignored")
    
    # Auxiliary components (3-5%)
    auxiliary_components = [i+1 for i, ratio in enumerate(explained_variance_ratios) if 0.03 < ratio <= 0.05]
    print(f"   Auxiliary components (3-5%): PC{auxiliary_components} - These have moderate impact")
    
    # Marginal components (<3%)
    marginal_components = [i+1 for i, ratio in enumerate(explained_variance_ratios) if ratio <= 0.03]
    print(f"   Marginal components (<3%): PC{marginal_components} - These have minimal impact")
    
    print("\n" + "="*60)
    
    # 5. Recommendation analysis
    print("5. Dimensionality reduction strategy recommendations:")
    
    # Find the number of components for 95% variance
    try:
        components_95 = next(i for i, cum_var in enumerate(cumulative_variance, 1) if cum_var >= 0.95)
    except StopIteration:
        components_95 = len(explained_variance_ratios)
    
    try:
        components_90 = next(i for i, cum_var in enumerate(cumulative_variance, 1) if cum_var >= 0.90)
    except StopIteration:
        components_90 = len(explained_variance_ratios)
    
    try:
        components_80 = next(i for i, cum_var in enumerate(cumulative_variance, 1) if cum_var >= 0.80)
    except StopIteration:
        components_80 = len(explained_variance_ratios)
    
    print(f"   • Conservative strategy: Use first {components_95} components (retain 95% variance)")
    print(f"   • Balanced strategy: Use first {components_90} components (retain 90% variance)")
    print(f"   • Aggressive strategy: Use first {components_80} components (retain 80% variance)")
    
    print(f"\n   Recommendation: Considering the balance between computational efficiency and information retention, suggest using the first {components_90} components")
    
    # 6. Visualization analysis
    create_pca_visualization(explained_variance_ratios, cumulative_variance)
    
    return {
        'explained_variance_ratios': explained_variance_ratios,
        'cumulative_variance': cumulative_variance,
        'core_components': core_components,
        'important_components': important_components,
        'auxiliary_components': auxiliary_components,
        'marginal_components': marginal_components,
        'components_95': components_95,
        'components_90': components_90,
        'components_80': components_80
    }

def create_pca_visualization(explained_variance_ratios, cumulative_variance):
    """
    Create PCA analysis visualization charts
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    n_components = len(explained_variance_ratios)
    components = range(1, n_components + 1)
    
    # 1. Individual explained variance ratio bar chart
    colors = ['red' if ratio > 0.10 else 'orange' if ratio > 0.05 else 'yellow' if ratio > 0.03 else 'lightblue' 
              for ratio in explained_variance_ratios]
    
    bars = ax1.bar(components, explained_variance_ratios, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Principal Components')
    ax1.set_ylabel('Explained Variance Ratio')
    ax1.set_title('Explained Variance Ratio of Each Principal Component')
    ax1.grid(True, alpha=0.3)
    
    # Add value labels
    for i, (bar, ratio) in enumerate(zip(bars, explained_variance_ratios)):
        if ratio > 0.04:  # Only add labels for more important components
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002, 
                    f'{ratio:.3f}', ha='center', va='bottom', fontsize=8)
    
    # 2. Cumulative explained variance ratio
    ax2.plot(components, cumulative_variance, 'bo-', linewidth=2, markersize=6)
    ax2.axhline(y=0.95, color='red', linestyle='--', alpha=0.7, label='95% threshold')
    ax2.axhline(y=0.90, color='orange', linestyle='--', alpha=0.7, label='90% threshold')
    ax2.axhline(y=0.80, color='green', linestyle='--', alpha=0.7, label='80% threshold')
    ax2.set_xlabel('Number of Components')
    ax2.set_ylabel('Cumulative Explained Variance Ratio')
    ax2.set_title('Cumulative Explained Variance Ratio')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # 3. Principal component importance classification pie chart
    core_count = sum(1 for ratio in explained_variance_ratios if ratio > 0.10)
    important_count = sum(1 for ratio in explained_variance_ratios if 0.05 < ratio <= 0.10)
    auxiliary_count = sum(1 for ratio in explained_variance_ratios if 0.03 < ratio <= 0.05)
    marginal_count = sum(1 for ratio in explained_variance_ratios if ratio <= 0.03)
    
    categories = ['Core\n(>10%)', 'Important\n(5-10%)', 'Auxiliary\n(3-5%)', 'Marginal\n(≤3%)']
    counts = [core_count, important_count, auxiliary_count, marginal_count]
    colors_pie = ['red', 'orange', 'yellow', 'lightblue']
    
    wedges, texts, autotexts = ax3.pie(counts, labels=categories, colors=colors_pie, autopct='%1.0f',
                                      startangle=90, textprops={'fontsize': 10})
    ax3.set_title('Principal Component Importance Classification')
    
    # 4. Detailed analysis of top components
    top_10_ratios = explained_variance_ratios[:min(10, len(explained_variance_ratios))]
    top_10_cumulative = cumulative_variance[:min(10, len(cumulative_variance))]
    
    x_pos = np.arange(1, len(top_10_ratios) + 1)
    width = 0.35
    
    bars1 = ax4.bar(x_pos - width/2, top_10_ratios, width, label='Individual Contribution', alpha=0.7, color='skyblue')
    
    ax4_twin = ax4.twinx()
    line = ax4_twin.plot(x_pos, top_10_cumulative, 'ro-', label='Cumulative Contribution', linewidth=2, markersize=6)
    
    ax4.set_xlabel('Principal Components')
    ax4.set_ylabel('Individual Explained Variance Ratio', color='blue')
    ax4_twin.set_ylabel('Cumulative Explained Variance Ratio', color='red')
    ax4.set_title(f'Detailed Analysis of Top {len(top_10_ratios)} Principal Components')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f'PC{i}' for i in x_pos])
    ax4.grid(True, alpha=0.3)
    
    # Add legend
    lines1, labels1 = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4_twin.get_legend_handles_labels()
    ax4.legend(lines1 + lines2, labels1 + labels2, loc='center right')
    
    plt.tight_layout()
    plt.show()

class DimensionReductionXGBoost:
    def __init__(self, n_components=0.95):
        """
        初始化降维模型
        参数:
            n_components: float or int
                如果是float(0,1)，表示保留的方差比例
                如果是int，表示保留的特征数量
        """
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)
        self.scaler = StandardScaler()
        self.model = None  # 将在优化后初始化
        self.feature_names = None
        self.explained_variance_ratio_ = None
        self.n_cores = multiprocessing.cpu_count()  # 获取CPU核心数
        
    def fit_transform(self, X):
        """
        对数据进行标准化和PCA降维
        """
        X_scaled = self.scaler.fit_transform(X)
        X_pca = self.pca.fit_transform(X_scaled)
        self.explained_variance_ratio_ = self.pca.explained_variance_ratio_
        return X_pca
    
    def transform(self, X):
        """
        对新数据进行转换
        """
        X_scaled = self.scaler.transform(X)
        return self.pca.transform(X_scaled)
    
    def plot_explained_variance(self):
        """
        绘制解释方差比例图
        """
        plt.figure(figsize=(10, 6))
        cumsum = np.cumsum(self.explained_variance_ratio_)
        n_components = len(self.explained_variance_ratio_)
        
        plt.plot(range(1, n_components + 1), cumsum, 'bo-')
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Explained Variance Ratio')
        plt.title('PCA Explained Variance Ratio Plot')
        plt.grid(True)
        plt.show()

    def optimize_hyperparameters(self, X, y):
        """
        使用贝叶斯优化进行超参数调优
        """
        def objective(learning_rate, max_depth, reg_lambda, n_estimators, subsample, colsample_bytree, min_child_weight, gamma):
            model = xgb.XGBRegressor(
                learning_rate=learning_rate,
                max_depth=int(max_depth),
                reg_lambda=reg_lambda,
                n_estimators=int(n_estimators),
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                min_child_weight=min_child_weight,
                gamma=gamma,
                n_jobs=self.n_cores,
                random_state=42,
                verbosity=0
            )
            
            # 使用5折交叉验证
            cv_scores = cross_val_score(
                model, X, y, 
                cv=5, 
                scoring='neg_mean_squared_error',
                n_jobs=self.n_cores
            )
            
            return -np.mean(cv_scores)  # 返回负MSE（最大化负MSE等于最小化MSE）

        # 定义参数范围 (XGBoost参数)
        pbounds = {
            'learning_rate': (0.01, 0.3),
            'max_depth': (3, 10),
            'reg_lambda': (0.1, 10),
            'n_estimators': (100, 1000),
            'subsample': (0.6, 1.0),
            'colsample_bytree': (0.6, 1.0),
            'min_child_weight': (1, 10),
            'gamma': (0.0, 5.0)
        }

        # 执行贝叶斯优化
        optimizer = BayesianOptimization(
            f=objective,
            pbounds=pbounds,
            random_state=42
        )

        optimizer.maximize(
            init_points=5,
            n_iter=25
        )

        # 使用最佳参数创建模型
        best_params = optimizer.max['params']
        self.model = xgb.XGBRegressor(
            learning_rate=best_params['learning_rate'],
            max_depth=int(best_params['max_depth']),
            reg_lambda=best_params['reg_lambda'],
            n_estimators=int(best_params['n_estimators']),
            subsample=best_params['subsample'],
            colsample_bytree=best_params['colsample_bytree'],
            min_child_weight=best_params['min_child_weight'],
            gamma=best_params['gamma'],
            n_jobs=self.n_cores,
            random_state=42,
            verbosity=0
        )

        print("\nBest parameters:")
        for param, value in best_params.items():
            if param in ['max_depth', 'n_estimators']:
                print(f"{param}: {int(value)}")
            else:
                print(f"{param}: {value:.4f}")
    
    def train_and_evaluate(self):
        """
        训练模型并评估性能
        """
        # 加载数据
        data_loader = DataLoader()
        X, y = data_loader.load_data()
        self.feature_names = data_loader.get_feature_names()
        
        # 数据降维
        X_pca = self.fit_transform(X)
        print(f"Original number of features: {X.shape[1]}")
        print(f"Number of features after dimensionality reduction: {X_pca.shape[1]}")
        print("\nExplained variance ratio of each principal component:")
        for i, ratio in enumerate(self.explained_variance_ratio_, 1):
            print(f"PC{i}: {ratio:.4f}")
        
        # 绘制解释方差图
        self.plot_explained_variance()
        
        # 调用PCA分析函数
        print("\n" + "="*80)
        analyze_pca_components(self.explained_variance_ratio_)
        print("="*80)
        
        # 超参数优化
        print("\nStarting Bayesian optimization for hyperparameters...")
        self.optimize_hyperparameters(X_pca, y)
        
        # Use 5-fold cross-validation to evaluate the model
        print("\nPerforming 5-fold cross-validation...")
        cv_scores = cross_val_score(
            self.model, X_pca, y, 
            cv=5, 
            scoring='neg_mean_squared_error',
            n_jobs=self.n_cores
        )
        cv_rmse = np.sqrt(-cv_scores)
        print(f"5-fold cross-validation RMSE: {cv_rmse.mean():.4f} (+/- {cv_rmse.std() * 2:.4f})")
        
        # Split training and test sets
        X_train, X_valid, y_train, y_valid = train_test_split(
            X_pca, y, test_size=0.2, random_state=42
        )
        
        # Train final model with early stopping to combat overfitting
        print("\nTraining final model with early stopping...")
        self.model.set_params(**{
            'early_stopping_rounds': 50,
            'eval_metric': 'rmse'
        })
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_valid, y_valid)],
            verbose=False
        )
        
        # Predictions using best iteration
        y_train_pred = predict_with_best_iteration(self.model, X_train)
        y_test_pred = predict_with_best_iteration(self.model, X_valid)
        
        # 计算评估指标
        train_metrics = {
            'MSE': mean_squared_error(y_train, y_train_pred),
            'RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'MAE': mean_absolute_error(y_train, y_train_pred),
            'R2': r2_score(y_train, y_train_pred)
        }
        
        test_metrics = {
            'MSE': mean_squared_error(y_valid, y_test_pred),
            'RMSE': np.sqrt(mean_squared_error(y_valid, y_test_pred)),
            'MAE': mean_absolute_error(y_valid, y_test_pred),
            'R2': r2_score(y_valid, y_test_pred)
        }
        
        # Print evaluation results
        print("\nTraining set evaluation results:")
        for metric, value in train_metrics.items():
            print(f"{metric}: {value:.4f}")
        
        print("\nTest set evaluation results:")
        for metric, value in test_metrics.items():
            print(f"{metric}: {value:.4f}")
        
        # Plot comparison between predicted and actual values
        plt.figure(figsize=(12, 5))
        
        # Training set
        plt.subplot(1, 2, 1)
        plt.scatter(y_train, y_train_pred, alpha=0.5)
        plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title('Training Set: Actual vs Predicted Values')
        
        # Test set
        plt.subplot(1, 2, 2)
        plt.scatter(y_valid, y_test_pred, alpha=0.5)
        plt.plot([y_valid.min(), y_valid.max()], [y_valid.min(), y_valid.max()], 'r--', lw=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title('Test Set: Actual vs Predicted Values')
        
        plt.tight_layout()
        plt.show()
        
        return train_metrics, test_metrics

if __name__ == "__main__":
    # Create model instance (retain 95% of variance)
    model = DimensionReductionXGBoost(n_components=0.95)
    
    # Train and evaluate model
    train_metrics, test_metrics = model.train_and_evaluate() 