import sys
import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
from bayes_opt import BayesianOptimization
import multiprocessing
import warnings
warnings.filterwarnings('ignore')

# 添加项目根目录到系统路径
try:
    # 如果在脚本中运行
    current_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # 如果在Jupyter notebook中运行
    current_dir = os.getcwd()

# 获取项目根目录
project_root = os.path.dirname(os.path.dirname(current_dir))

# 将项目根目录添加到系统路径
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 创建输出目录
output_dir = os.path.join(current_dir, 'output')
os.makedirs(output_dir, exist_ok=True)

# 导入自定义模块
from feature_engineering.data_loader import DataLoader
from model.Deep_Forest import DeepForestRegression

class DimensionReductionModel:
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
        self.output_dir = output_dir  # 保存输出目录路径
        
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
        plt.xlabel('主成分数量')
        plt.ylabel('累积解释方差比例')
        plt.title('主成分分析解释方差比例图')
        plt.grid(True)
        plt.savefig(os.path.join(self.output_dir, 'pca_explained_variance.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def optimize_hyperparameters(self, X, y):
        """
        使用贝叶斯优化进行超参数调优
        """
        def objective(n_estimators, max_depth, min_samples_split, min_samples_leaf):
            model = DeepForestRegression(
                n_estimators=int(n_estimators),
                max_depth=int(max_depth),
                min_samples_split=int(min_samples_split),
                min_samples_leaf=int(min_samples_leaf),
                n_jobs=self.n_cores
            )
            
            # 使用5折交叉验证
            cv_scores = cross_val_score(
                model, X, y, 
                cv=5, 
                scoring='neg_mean_squared_error',
                n_jobs=self.n_cores
            )
            
            mse_scores = -cv_scores
            rmse_scores = np.sqrt(mse_scores)
            mean_rmse = np.mean(rmse_scores)
            
            # 打印当前参数和得分
            print(f"\n当前参数:")
            print(f"n_estimators: {int(n_estimators)}")
            print(f"max_depth: {int(max_depth)}")
            print(f"min_samples_split: {int(min_samples_split)}")
            print(f"min_samples_leaf: {int(min_samples_leaf)}")
            print(f"5折交叉验证 RMSE: {mean_rmse:.4f} (+/- {rmse_scores.std() * 2:.4f})")
            
            return -mean_rmse  # 返回负RMSE（最大化负RMSE等于最小化RMSE）

        # 定义参数范围
        pbounds = {
            'n_estimators': (50, 300),
            'max_depth': (3, 20),
            'min_samples_split': (2, 20),
            'min_samples_leaf': (1, 10)
        }

        print("\n开始贝叶斯优化...")
        print("参数搜索范围:")
        for param, (min_val, max_val) in pbounds.items():
            print(f"{param}: [{min_val}, {max_val}]")

        # 创建优化器
        optimizer = BayesianOptimization(
            f=objective,
            pbounds=pbounds,
            random_state=42,
            verbose=2  # 设置为2以显示详细信息
        )

        # 执行优化
        optimizer.maximize(
            init_points=5,
            n_iter=25
        )

        # 使用最佳参数创建模型
        best_params = optimizer.max['params']
        self.model = DeepForestRegression(
            n_estimators=int(best_params['n_estimators']),
            max_depth=int(best_params['max_depth']),
            min_samples_split=int(best_params['min_samples_split']),
            min_samples_leaf=int(best_params['min_samples_leaf']),
            n_jobs=self.n_cores
        )

        print("\n优化完成!")
        print("\n最佳参数:")
        for param, value in best_params.items():
            print(f"{param}: {int(value)}")
        print(f"最佳RMSE得分: {-optimizer.max['target']:.4f}")
    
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
        print(f"原始特征数量: {X.shape[1]}")
        print(f"降维后特征数量: {X_pca.shape[1]}")
        print("\n各主成分解释方差比例:")
        for i, ratio in enumerate(self.explained_variance_ratio_, 1):
            print(f"PC{i}: {ratio:.4f}")
        
        # 绘制解释方差图
        self.plot_explained_variance()
        
        # 超参数优化
        print("\n开始贝叶斯优化超参数...")
        self.optimize_hyperparameters(X_pca, y)
        
        # 使用5折交叉验证评估模型
        print("\n执行5折交叉验证...")
        cv_scores = cross_val_score(
            self.model, X_pca, y, 
            cv=5, 
            scoring='neg_mean_squared_error',
            n_jobs=self.n_cores
        )
        cv_rmse = np.sqrt(-cv_scores)
        print(f"5折交叉验证RMSE: {cv_rmse.mean():.4f} (+/- {cv_rmse.std() * 2:.4f})")
        
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X_pca, y, test_size=0.2, random_state=42
        )
        
        # 训练最终模型
        print("\n训练最终模型...")
        self.model.fit(X_train, y_train)
        
        # 预测
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)
        
        # 计算评估指标
        train_metrics = {
            'MSE': mean_squared_error(y_train, y_train_pred),
            'RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'MAE': mean_absolute_error(y_train, y_train_pred),
            'R2': r2_score(y_train, y_train_pred)
        }
        
        test_metrics = {
            'MSE': mean_squared_error(y_test, y_test_pred),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            'MAE': mean_absolute_error(y_test, y_test_pred),
            'R2': r2_score(y_test, y_test_pred)
        }
        
        # 打印评估结果
        print("\n训练集评估结果:")
        for metric, value in train_metrics.items():
            print(f"{metric}: {value:.4f}")
        
        print("\n测试集评估结果:")
        for metric, value in test_metrics.items():
            print(f"{metric}: {value:.4f}")
        
        # 绘制预测值与实际值的对比图
        plt.figure(figsize=(12, 5))
        
        # 训练集
        plt.subplot(1, 2, 1)
        plt.scatter(y_train, y_train_pred, alpha=0.5)
        plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
        plt.xlabel('实际值')
        plt.ylabel('预测值')
        plt.title('训练集: 实际值 vs 预测值')
        
        # 测试集
        plt.subplot(1, 2, 2)
        plt.scatter(y_test, y_test_pred, alpha=0.5)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('实际值')
        plt.ylabel('预测值')
        plt.title('测试集: 实际值 vs 预测值')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'prediction_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        return train_metrics, test_metrics

if __name__ == "__main__":
    # 创建模型实例（保留95%的方差）
    model = DimensionReductionModel(n_components=0.95)
    
    # 训练和评估模型
    train_metrics, test_metrics = model.train_and_evaluate() 