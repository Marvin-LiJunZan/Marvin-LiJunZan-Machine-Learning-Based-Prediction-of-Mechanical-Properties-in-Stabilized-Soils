import sys
import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
from bayes_opt import BayesianOptimization
from catboost import CatBoostRegressor, CatBoostError
import multiprocessing
import warnings
import pandas as pd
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

class DimensionReductionCatBoost:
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
        
        # 检查GPU可用性
        try:
            self.use_gpu = CatBoostRegressor(task_type='GPU').get_params()['task_type'] == 'GPU'
            print(f"\nGPU可用性检查: {'可用' if self.use_gpu else '不可用'}")
        except CatBoostError:
            self.use_gpu = False
            print("\nGPU可用性检查: 不可用")
        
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
        plt.show()

    def optimize_hyperparameters(self, X, y):
        """
        使用贝叶斯优化进行超参数调优
        """
        def objective(learning_rate, depth, l2_leaf_reg, iterations):
            model = CatBoostRegressor(
                learning_rate=learning_rate,
                depth=int(depth),
                l2_leaf_reg=l2_leaf_reg,
                iterations=int(iterations),
                thread_count=self.n_cores,
                random_seed=42,
                verbose=False,
                task_type='GPU' if self.use_gpu else 'CPU'
            )
            
            # 使用5折交叉验证
            cv_scores = cross_val_score(
                model, X, y, 
                cv=5, 
                scoring='neg_mean_squared_error',
                n_jobs=self.n_cores
            )
            
            return -np.mean(cv_scores)  # 返回负MSE（最大化负MSE等于最小化MSE）

        # 定义参数范围
        pbounds = {
            'learning_rate': (0.01, 0.3),
            'depth': (3, 10),
            'l2_leaf_reg': (1, 10),
            'iterations': (100, 1000)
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
        self.model = CatBoostRegressor(
            learning_rate=best_params['learning_rate'],
            depth=int(best_params['depth']),
            l2_leaf_reg=best_params['l2_leaf_reg'],
            iterations=int(best_params['iterations']),
            thread_count=self.n_cores,
            random_seed=42,
            verbose=False,
            task_type='GPU' if self.use_gpu else 'CPU'
        )

        print("\n最佳参数:")
        for param, value in best_params.items():
            if param in ['depth', 'iterations']:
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
        
        # 检查并处理NaN值
        print("\n检查数据中的NaN值：")
        print("X中的NaN值数量:", np.isnan(X).sum())
        print("y中的NaN值数量:", np.isnan(y).sum())
        
        # 删除包含NaN值的行
        mask = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        X = X[mask]
        y = y[mask]
        
        print("\n清理后的数据形状：")
        print("X:", X.shape)
        print("y:", y.shape)
        
        # 数据降维
        X_pca = self.fit_transform(X)
        print(f"\n原始特征数量: {X.shape[1]}")
        print(f"降维后特征数量: {X_pca.shape[1]}")
        
        # 打印详细的方差解释信息
        print("\n各主成分解释方差比例:")
        for i, ratio in enumerate(self.explained_variance_ratio_, 1):
            print(f"PC{i}: {ratio:.4f}")
        
        # 计算累积方差解释比例
        cumulative_variance = np.cumsum(self.explained_variance_ratio_)
        print("\n累积方差解释比例:")
        for i, ratio in enumerate(cumulative_variance, 1):
            print(f"前{i}个主成分: {ratio:.4f}")
        
        # 显示主成分与原始特征的关系
        print("\n主成分与原始特征的关系（前5个主成分）：")
        components = self.pca.components_[:5]  # 获取前5个主成分的系数
        for i, component in enumerate(components, 1):
            print(f"\nPC{i}的系数（权重）:")
            # 获取权重绝对值最大的前5个特征
            top_indices = np.argsort(np.abs(component))[-5:][::-1]
            for idx in top_indices:
                print(f"  {self.feature_names[idx]}: {component[idx]:.4f}")
        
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
        plt.show()
        
        return train_metrics, test_metrics

if __name__ == "__main__":
    # 创建模型实例（保留95%的方差）
    model = DimensionReductionCatBoost(n_components=0.95)
    
    # 训练和评估模型
    train_metrics, test_metrics = model.train_and_evaluate() 