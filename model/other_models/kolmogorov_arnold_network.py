import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score
import optuna
import traceback
from feature_engineering.data_loader import DataLoader as CustomDataLoader

class SplineActivation(nn.Module):
    """样条激活函数实现，作为KAN网络的单变量函数"""
    def __init__(self, num_basis=10, domain_min=-5, domain_max=5):
        super(SplineActivation, self).__init__()
        self.num_basis = num_basis
        self.domain_min = domain_min
        self.domain_max = domain_max
        
        # 初始化网格点
        self.grid_points = torch.linspace(domain_min, domain_max, num_basis)
        
        # 初始化样条权重
        self.weights = nn.Parameter(torch.randn(num_basis) * 0.1)
    
    def forward(self, x):
        # 将输入裁剪到域范围内
        x = torch.clamp(x, self.domain_min, self.domain_max)
        
        # 计算B样条基函数
        distances = torch.abs(x.unsqueeze(-1) - self.grid_points)
        values = torch.maximum(1.0 - distances / (self.domain_max - self.domain_min) * self.num_basis, torch.tensor(0.0))
        
        # 计算加权和
        output = torch.matmul(values, self.weights)
        return output

class KANLayer(nn.Module):
    """Kolmogorov-Arnold网络层"""
    def __init__(self, in_features, out_features, num_basis=10, domain_min=-5, domain_max=5):
        super(KANLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # 创建线性映射
        self.linear = nn.Linear(in_features, out_features)
        
        # 为每个输出创建样条激活函数
        self.activations = nn.ModuleList([
            SplineActivation(num_basis=num_basis, domain_min=domain_min, domain_max=domain_max) 
            for _ in range(out_features)
        ])
    
    def forward(self, x):
        # 线性变换
        z = self.linear(x)
        
        # 对每个输出应用不同的样条激活函数
        outputs = []
        for i in range(self.out_features):
            outputs.append(self.activations[i](z[:, i]).unsqueeze(1))
        
        # 连接所有输出
        return torch.cat(outputs, dim=1)

class KANetwork(nn.Module):
    """Kolmogorov-Arnold网络模型"""
    def __init__(self, input_size, hidden_sizes, output_size, num_basis=10, domain_min=-5, domain_max=5):
        super(KANetwork, self).__init__()
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        
        # 构建网络层
        layers = []
        
        # 输入层到第一个隐藏层
        layers.append(KANLayer(input_size, hidden_sizes[0], num_basis, domain_min, domain_max))
        
        # 隐藏层之间的连接
        for i in range(len(hidden_sizes) - 1):
            layers.append(KANLayer(hidden_sizes[i], hidden_sizes[i+1], num_basis, domain_min, domain_max))
        
        # 最后一个隐藏层到输出层
        layers.append(KANLayer(hidden_sizes[-1], output_size, num_basis, domain_min, domain_max))
        
        self.layers = nn.ModuleList(layers)
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class KANetworkRegressor:
    """Kolmogorov-Arnold网络回归器"""
    def __init__(self, hidden_sizes=[32, 16], num_basis=10, domain_min=-5, domain_max=5,
                 learning_rate=0.001, batch_size=16, epochs=100, early_stopping=10):
        self.hidden_sizes = hidden_sizes
        self.num_basis = num_basis
        self.domain_min = domain_min
        self.domain_max = domain_max
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.early_stopping = early_stopping
        
        self.model = None
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.data_loader = None
        self.best_params = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {self.device}")
    
    def set_data_loader(self, data_loader):
        """设置数据加载器"""
        self.data_loader = data_loader
    
    def optimize_hyperparameters(self, X, y, n_trials=50):
        """
        使用Optuna优化超参数
        
        参数:
        X: 特征矩阵
        y: 目标变量
        n_trials: 优化试验次数
        """
        # 划分数据集
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 数据标准化
        X_train = self.x_scaler.fit_transform(X_train)
        X_val = self.x_scaler.transform(X_val)
        y_train = self.y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
        y_val = self.y_scaler.transform(y_val.reshape(-1, 1)).ravel()
        
        # 获取特征数量
        n_features = X_train.shape[1]
        
        def objective(trial):
            # 超参数搜索空间 - 限制隐藏层大小和基函数数量
            hidden_size1 = trial.suggest_int('hidden_size1', 8, min(128, n_features * 4))
            hidden_size2 = trial.suggest_int('hidden_size2', 4, min(64, hidden_size1))
            num_basis = trial.suggest_int('num_basis', 5, 20)
            domain_min = trial.suggest_float('domain_min', -10.0, -1.0)
            domain_max = trial.suggest_float('domain_max', 1.0, 10.0)
            learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-1, log=True)
            batch_size = trial.suggest_categorical('batch_size', [8, 16, 32, 64])
            
            # 创建模型
            model_params = {
                'hidden_sizes': [hidden_size1, hidden_size2],
                'num_basis': num_basis,
                'domain_min': domain_min,
                'domain_max': domain_max,
                'learning_rate': learning_rate,
                'batch_size': batch_size,
                'epochs': 30,  # 优化时使用较少的轮次
                'early_stopping': 5
            }
            
            # 训练模型
            try:
                # 使用验证集训练和评估
                model = KANetworkRegressor(**model_params)
                model.fit(X_train, y_train, X_val, y_val)
                
                # 评估模型
                y_pred = model.predict(X_val)
                mse = mean_squared_error(y_val, y_pred)
                
                # 如果MSE是无穷大或NaN，返回一个大数值
                if np.isnan(mse) or np.isinf(mse):
                    return 1.0e10
                
                return mse
            except Exception as e:
                print(f"训练过程中出错: {str(e)}")
                return 1.0e10  # 返回一个较大的错误值而不是无穷大
        
        # 创建和运行优化器
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials)
        
        # 检查是否找到了有效的参数
        if study.best_value >= 1.0e10:
            print("警告: 未能找到有效的超参数组合，使用默认参数")
            self.best_params = {
                'hidden_sizes': [min(32, n_features * 2), min(16, n_features)],
                'num_basis': 10,
                'domain_min': -5,
                'domain_max': 5,
                'learning_rate': 0.001,
                'batch_size': 16,
                'epochs': self.epochs,
                'early_stopping': self.early_stopping
            }
        else:
            # 保存最佳参数
            self.best_params = {
                'hidden_sizes': [study.best_params['hidden_size1'], study.best_params['hidden_size2']],
                'num_basis': study.best_params['num_basis'],
                'domain_min': study.best_params['domain_min'],
                'domain_max': study.best_params['domain_max'],
                'learning_rate': study.best_params['learning_rate'],
                'batch_size': study.best_params['batch_size'],
                'epochs': self.epochs,
                'early_stopping': self.early_stopping
            }
        
        # 更新模型参数
        self.hidden_sizes = self.best_params['hidden_sizes']
        self.num_basis = self.best_params['num_basis']
        self.domain_min = self.best_params['domain_min']
        self.domain_max = self.best_params['domain_max']
        self.learning_rate = self.best_params['learning_rate']
        self.batch_size = self.best_params['batch_size']
        
        print("最佳超参数:", self.best_params)
        return self.best_params
    
    def fit(self, X, y, X_val=None, y_val=None):
        """训练模型"""
        # 数据标准化
        X_train = self.x_scaler.fit_transform(X)
        y_train = self.y_scaler.fit_transform(y.reshape(-1, 1)).ravel()
        
        # 如果没有提供验证集，从训练集划分
        if X_val is None or y_val is None:
            X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
        else:
            X_val = self.x_scaler.transform(X_val)
            y_val = self.y_scaler.transform(y_val.reshape(-1, 1)).ravel()
        
        # 检查数据维度
        n_features = X_train.shape[1]
        if self.hidden_sizes[0] > n_features * 5:
            print(f"警告: 第一隐藏层大小 ({self.hidden_sizes[0]}) 显著大于特征数量 ({n_features})，可能导致过拟合")
            print(f"自动调整隐藏层大小以适应数据维度")
            self.hidden_sizes = [min(self.hidden_sizes[0], n_features * 4), 
                                min(self.hidden_sizes[1], n_features * 2)]
            print(f"调整后的隐藏层大小: {self.hidden_sizes}")
        
        # 转换为PyTorch张量
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val).to(self.device)
        
        # 创建数据加载器
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor.unsqueeze(1))
        train_loader = torch.utils.data.DataLoader(
            train_dataset, 
            batch_size=min(self.batch_size, len(train_dataset)),  # 确保批量大小不超过数据集大小
            shuffle=True
        )
        
        # 创建模型
        input_size = X_train.shape[1]
        try:
            self.model = KANetwork(
                input_size=input_size,
                hidden_sizes=self.hidden_sizes,
                output_size=1,
                num_basis=self.num_basis,
                domain_min=self.domain_min,
                domain_max=self.domain_max
            ).to(self.device)
            
            # 打印模型架构
            print(f"模型架构: 输入维度={input_size}, 隐藏层={self.hidden_sizes}, 输出维度=1")
            print(f"总参数数量: {self.model.count_parameters()}")
            print(f"B样条基函数数量: {self.num_basis}, 域范围: [{self.domain_min}, {self.domain_max}]")
            
            # 定义损失函数和优化器
            criterion = nn.MSELoss()
            optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
            
            # 训练循环
            best_val_loss = float('inf')
            patience_counter = 0
            
            for epoch in range(self.epochs):
                # 训练模式
                self.model.train()
                train_loss = 0.0
                
                for inputs, targets in train_loader:
                    # 前向传播
                    optimizer.zero_grad()
                    try:
                        outputs = self.model(inputs)
                        loss = criterion(outputs, targets)
                        
                        # 反向传播
                        loss.backward()
                        optimizer.step()
                        train_loss += loss.item()
                    except RuntimeError as e:
                        if "out of memory" in str(e):
                            print("警告: GPU内存不足，尝试减小批量大小")
                            if hasattr(torch.cuda, 'empty_cache'):
                                torch.cuda.empty_cache()
                        else:
                            print(f"训练过程中出错: {str(e)}")
                            print("跳过此批次")
                
                # 计算平均训练损失
                avg_train_loss = train_loss / len(train_loader)
                
                # 验证模式
                self.model.eval()
                with torch.no_grad():
                    val_outputs = self.model(X_val_tensor)
                    val_loss = criterion(val_outputs, y_val_tensor.unsqueeze(1)).item()
                
                # 打印进度
                if (epoch+1) % 10 == 0 or epoch == 0:
                    print(f"Epoch [{epoch+1}/{self.epochs}], "
                        f"Train Loss: {avg_train_loss:.6f}, "
                        f"Val Loss: {val_loss:.6f}")
                
                # 早停
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    # 保存最佳模型
                    best_model_state = self.model.state_dict()
                else:
                    patience_counter += 1
                    if patience_counter >= self.early_stopping:
                        print(f"Early stopping at epoch {epoch+1}")
                        # 恢复最佳模型
                        self.model.load_state_dict(best_model_state)
                        break
            
            print(f"训练完成，最佳验证损失: {best_val_loss:.6f}")
            return self
            
        except Exception as e:
            print(f"模型训练失败: {str(e)}")
            print(traceback.format_exc())
            raise RuntimeError("模型训练失败，请尝试不同的参数设置")
    
    def predict(self, X):
        """预测"""
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        # 数据标准化
        X_scaled = self.x_scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        # 预测
        self.model.eval()
        with torch.no_grad():
            y_pred_scaled = self.model(X_tensor).cpu().numpy()
        
        # 反向转换
        y_pred = self.y_scaler.inverse_transform(y_pred_scaled)
        
        return y_pred.ravel()
    
    def evaluate(self, X, y, dataset_type="Test"):
        """评估模型性能"""
        y_pred = self.predict(X)
        
        # 计算指标
        mse = mean_squared_error(y, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        
        # 计算平均百分比误差 (MPE)
        try:
            mpe = np.mean(np.abs((y - y_pred) / np.where(y == 0, 1, y))) * 100
        except:
            mpe = None
        
        # 计算解释方差得分
        try:
            evs = explained_variance_score(y, y_pred)
        except:
            evs = None
        
        # 创建指标字典
        metrics = {
            "Mean Squared Error (MSE)": mse,
            "Root Mean Squared Error (RMSE)": rmse,
            "Mean Absolute Error (MAE)": mae,
            "R-squared (R²)": r2,
            "Mean Percentage Error (MPE)": mpe,
            "Explained Variance Score": evs
        }
        
        # 打印指标
        print(f"\n{dataset_type} 数据集评估指标:")
        print("-" * 50)
        
        # 安全打印指标，处理None值
        for metric_name, value in metrics.items():
            if value is None:
                print(f"{metric_name}: N/A")
            else:
                try:
                    print(f"{metric_name}: {value:.6f}")
                except:
                    print(f"{metric_name}: {value}")
        
        return metrics
    
    def plot_results(self, X_train, y_train, X_test, y_test):
        """绘制结果"""
        # 预测
        y_pred_train = self.predict(X_train)
        y_pred_test = self.predict(X_test)
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 创建图形
        plt.figure(figsize=(15, 10))
        
        # 1. 训练集预测vs实际
        plt.subplot(2, 2, 1)
        plt.scatter(y_train, y_pred_train, alpha=0.6, color='blue', label='训练数据')
        plt.plot([min(y_train), max(y_train)], [min(y_train), max(y_train)], 'r--', label='理想预测线')
        plt.xlabel('实际值')
        plt.ylabel('预测值')
        plt.title('训练集: 预测 vs 实际')
        plt.legend()
        
        # 2. 测试集预测vs实际
        plt.subplot(2, 2, 2)
        plt.scatter(y_test, y_pred_test, alpha=0.6, color='green', label='测试数据')
        plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--', label='理想预测线')
        plt.xlabel('实际值')
        plt.ylabel('预测值')
        plt.title('测试集: 预测 vs 实际')
        plt.legend()
        
        # 3. 训练集残差
        plt.subplot(2, 2, 3)
        train_residuals = y_train - y_pred_train
        plt.scatter(y_pred_train, train_residuals, alpha=0.6, color='blue')
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('预测值')
        plt.ylabel('残差')
        plt.title('训练集残差')
        
        # 4. 测试集残差
        plt.subplot(2, 2, 4)
        test_residuals = y_test - y_pred_test
        plt.scatter(y_pred_test, test_residuals, alpha=0.6, color='green')
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('预测值')
        plt.ylabel('残差')
        plt.title('测试集残差')
        
        plt.tight_layout()
        plt.show()
    
    def visualize_spline_activations(self):
        """可视化样条激活函数"""
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        # 获取第一层的激活函数
        first_layer = self.model.layers[0]
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 为每个激活函数创建一个图
        n_rows = min(4, len(first_layer.activations))
        n_cols = (len(first_layer.activations) + n_rows - 1) // n_rows
        
        plt.figure(figsize=(15, 3 * n_rows))
        
        # 生成x值
        x_values = torch.linspace(self.domain_min, self.domain_max, 100).to(self.device)
        
        for i, activation in enumerate(first_layer.activations):
            # 确保i不超过显示限制
            if i >= n_rows * n_cols:
                break
                
            plt.subplot(n_rows, n_cols, i+1)
            
            # 计算激活函数值
            with torch.no_grad():
                y_values = activation(x_values).cpu().numpy()
            
            # 绘制激活函数
            plt.plot(x_values.cpu().numpy(), y_values)
            plt.grid(True)
            plt.title(f'激活函数 #{i+1}')
            plt.xlabel('输入')
            plt.ylabel('输出')
        
        plt.tight_layout()
        plt.show()

# 使用示例
if __name__ == "__main__":
    import sys
    import os
    import traceback
    from sklearn.model_selection import train_test_split
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    print("=" * 80)
    print("Kolmogorov-Arnold网络(KAN)模型示例")
    print("=" * 80)
    
    try:
        # 创建数据加载器
        data_loader = CustomDataLoader()
        
        # 加载数据
        print("\n加载数据...")
        X, y = data_loader.load_data()
        
        # 打印数据信息
        print("\n数据概要:")
        info = data_loader.get_data_info()
        for key, value in info.items():
            print(f"  {key}: {value}")
        
        # 获取特征数量
        n_features = X.shape[1]
        
        # 划分训练集和测试集
        print("\n划分训练集和测试集...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        print(f"  训练集: {X_train.shape[0]} 样本, {X_train.shape[1]} 特征")
        print(f"  测试集: {X_test.shape[0]} 样本, {X_test.shape[1]} 特征")
        
        # 初始隐藏层大小，基于特征数量自动调整
        hidden1 = min(32, n_features * 2)
        hidden2 = min(16, n_features)
        
        # 创建KAN网络模型
        print("\n初始化Kolmogorov-Arnold网络(KAN)模型...")
        model = KANetworkRegressor(
            hidden_sizes=[hidden1, hidden2],
            num_basis=10,
            domain_min=-5,
            domain_max=5,
            learning_rate=0.001,
            batch_size=min(16, X_train.shape[0]),  # 确保批量大小不超过样本数
            epochs=100,
            early_stopping=10
        )
        model.set_data_loader(data_loader)
        
        # 是否优化超参数
        print("\n推荐选项:")
        print("1. 先用默认参数训练模型 (快速)")
        print("2. 进行超参数优化后训练 (更精确但耗时)")
        
        choice = input("\n请选择 (1/2) [1]: ").strip() or "1"
        
        if choice == "2":
            # 确定试验次数
            default_trials = min(30, n_features * 2)  # 根据特征数量调整试验次数
            n_trials = int(input(f"  优化试验次数 [{default_trials}]: ") or default_trials)
            
            print(f"\n开始超参数优化 ({n_trials} 次试验)...")
            try:
                best_params = model.optimize_hyperparameters(X_train, y_train, n_trials=n_trials)
                print("\n最佳超参数:")
                for param, value in best_params.items():
                    print(f"  {param}: {value}")
            except Exception as e:
                print(f"超参数优化失败: {str(e)}")
                print("将使用默认参数继续训练")
        
        # 训练模型
        print("\n开始训练模型...")
        try:
            model.fit(X_train, y_train)
            print("模型训练完成!")
            
            # 评估模型
            print("\n评估模型性能:")
            print("\n训练集评估:")
            train_metrics = model.evaluate(X_train, y_train, "训练集")
            
            print("\n测试集评估:")
            test_metrics = model.evaluate(X_test, y_test, "测试集")
            
            # 可视化样条激活函数
            print("\n可视化样条激活函数...")
            model.visualize_spline_activations()
            
            # 绘制结果
            print("\n生成结果可视化...")
            model.plot_results(X_train, y_train, X_test, y_test)
            
            print("\n示例运行完成!")
            
        except Exception as e:
            print(f"训练过程中出错: {str(e)}")
            print(traceback.format_exc())
            print("\n建议:")
            print("1. 尝试减小隐藏层大小")
            print("2. 调整样条基函数数量")
            print("3. 修改域范围")
            print("4. 检查数据预处理步骤")
            
    except Exception as e:
        print(f"程序执行出错: {str(e)}")
        print(traceback.format_exc()) 