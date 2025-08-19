import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score
from feature_engineering.data_loader import DataLoader
import math

# 设置matplotlib显示参数
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']  # 修改中文字体
plt.rcParams['axes.unicode_minus'] = False  # 显示负号

class ResidualBlock(nn.Module):
    """残差块，用于构建更深的网络"""
    def __init__(self, dim):
        super().__init__()
        self.lin1 = nn.Linear(dim, dim)
        self.lin2 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.bn2 = nn.BatchNorm1d(dim)
        
    def forward(self, x):
        residual = x
        out = F.selu(self.bn1(self.lin1(x)))
        out = self.bn2(self.lin2(out))
        out += residual  # 残差连接
        out = F.selu(out)
        return out

class EnhancedPINN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, depth=4, k=1.0, decay_coef=0.1, dropout_rate=0.1):
        super().__init__()
        
        # 输入层 -> 第一个隐藏层
        layers = [nn.Linear(input_dim, hidden_dim), 
                 nn.SELU(),
                 nn.BatchNorm1d(hidden_dim),
                 nn.Dropout(dropout_rate)]
        
        # 添加多个残差块
        for _ in range(depth):
            layers.append(ResidualBlock(hidden_dim))
            
        # 加入一层提升表达能力的隐藏层
        layers.extend([
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.SELU(),
            nn.BatchNorm1d(hidden_dim//2),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim//2, 1)
        ])
        
        self.network = nn.Sequential(*layers)
        
        # 物理参数
        self.k = nn.Parameter(torch.tensor([k]), requires_grad=True)  # 水灰比与强度反比关系系数
        self.decay_coef = decay_coef  # 强度增长率衰减系数
        self.feature_importance = None  # 特征重要性
        self.feature_names = None  # 特征名称
        self.history = None  # 训练历史
        self.data_loader = None  # 数据加载器
        
        # 特征索引映射
        self.water_cement_ratio_idx = None  # 水灰比特征索引
        self.age_idx = None  # 龄期特征索引
        
    def set_data_loader(self, data_loader):
        """设置数据加载器"""
        self.data_loader = data_loader
        self.feature_names = data_loader.get_feature_names()
        
        # 尝试查找水灰比和龄期的特征索引
        self._find_feature_indices()
        
    def _find_feature_indices(self):
        """查找关键特征的索引"""
        if self.feature_names is None:
            print("警告: 特征名称未设置，无法查找水灰比和龄期索引")
            return
            
        feature_count = len(self.feature_names)
        print(f"检测到特征数量: {feature_count}")
        print(f"特征列表: {self.feature_names}")
        
        # 尝试识别水灰比特征 - 首先通过特征名称检测
        self.water_cement_ratio_idx = None
        for i, name in enumerate(self.feature_names):
            if any(term in name.lower() for term in ['水灰比', 'wc', 'w/c', '水胶比', 'w/b']):
                self.water_cement_ratio_idx = i
                print(f"基于名称找到水灰比特征: {name}，索引为 {i}")
                break
        
        # 如果没找到水灰比特征，则使用第一列作为默认值
        if self.water_cement_ratio_idx is None:
            self.water_cement_ratio_idx = 0
            print(f"未找到水灰比特征，将使用第一个特征({self.feature_names[0]})作为替代")
        
        # 尝试识别龄期特征 - 首先通过特征名称检测
        self.age_idx = None
        for i, name in enumerate(self.feature_names):
            if any(term in name.lower() for term in ['龄期', '天数', 'day', 'age', '时间']):
                self.age_idx = i
                print(f"基于名称找到龄期特征: {name}，索引为 {i}")
                break
        
        # 如果没找到龄期特征，则使用倒数第二列作为默认值
        if self.age_idx is None and feature_count > 1:
            self.age_idx = feature_count - 2  # 倒数第二列
            print(f"未找到龄期特征，将使用倒数第二个特征({self.feature_names[self.age_idx]})作为替代")
        
    def set_feature_names(self, feature_names):
        """设置特征名称"""
        self.feature_names = feature_names
        self._find_feature_indices()
        
    def forward(self, x):
        """前向传播"""
        # 处理batch=1的情况下BatchNorm失效的问题
        if x.shape[0] == 1:
            x = torch.cat([x, x])  # 复制一份输入数据
            y = self.network(x)
            y = y[:1]  # 只取第一个样本的输出
        else:
            y = self.network(x)
            
        return self.positive_output(y)
    
    def positive_output(self, y):
        """确保输出为正值"""
        return F.softplus(y)  # 保证输出始终为正
    
    def decay_rate(self, time):
        """定义强度增长率随时间的衰减函数"""
        return torch.exp(-self.decay_coef * time)
        
    def physics_loss(self, x, y_pred):
        """计算物理损失"""
        # 确保x需要梯度计算
        x_with_grad = x.clone().detach().requires_grad_(True)
        # 重新计算预测值以确保梯度正确传播
        y_pred = self.forward(x_with_grad)
        
        # 初始化物理损失
        physics_losses = []
        
        # 物理约束2: 水灰比与强度成反比关系 - 如果有水灰比特征
        if self.water_cement_ratio_idx is not None:
            water_cement_ratio = x_with_grad[:, self.water_cement_ratio_idx]
            inverse_relation_loss = torch.mean(torch.abs(y_pred * water_cement_ratio - self.k))
            physics_losses.append(inverse_relation_loss)
        
        # 物理约束3: 强度增长率随时间递减 - 如果有龄期特征
        if self.age_idx is not None:
            try:
                time = x_with_grad[:, self.age_idx]
                # 计算强度相对于时间的梯度
                strength_gradient = torch.autograd.grad(
                    outputs=y_pred.sum(), 
                    inputs=x_with_grad, 
                    create_graph=True
                )[0][:, self.age_idx]  # 取出对时间的梯度分量
                
                # 强制强度增长率小于衰减率
                growth_rate_loss = torch.mean(F.relu(strength_gradient - self.decay_rate(time)))
                physics_losses.append(growth_rate_loss)
            except Exception as e:
                print(f"警告: 计算龄期梯度损失失败: {e}")
        
        # 如果没有物理损失，返回零张量
        if len(physics_losses) == 0:
            return torch.tensor(0.0, device=x.device, requires_grad=True)
        
        # 返回所有物理损失的总和
        return sum(physics_losses)
    
    def total_loss(self, x, y_true, physics_weight=0.1):
        """计算总损失"""
        y_pred = self.forward(x)
        
        # MSE损失
        data_loss = F.mse_loss(y_pred, y_true)
        
        # 物理损失
        phys_loss = self.physics_loss(x, y_pred)
        
        # 总损失
        total_loss = data_loss + physics_weight * phys_loss
        
        return total_loss, data_loss, phys_loss
    
    def train_model(self, x_train, y_train, x_val=None, y_val=None, 
                   epochs=2000, lr=0.005, min_lr=1e-5, physics_weight=0.1, 
                   patience=100, batch_size=32):
        """
        训练PINN模型
        
        参数:
        x_train: 训练特征
        y_train: 训练标签
        x_val: 验证集特征
        y_val: 验证集标签
        epochs: 最大训练轮数
        lr: 初始学习率
        min_lr: 最小学习率
        physics_weight: 物理损失权重
        patience: 早停耐心值
        batch_size: 批大小
        """
        # 定义优化器
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-5)
        
        # 使用余弦退火学习率
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)
        
        # 记录训练历史
        self.history = {
            'total_loss': [], 
            'data_loss': [], 
            'physics_loss': [],
            'val_loss': [] if x_val is not None else None,
            'lr': []
        }
        
        # 早停相关变量
        best_val_loss = float('inf')
        best_model_state = None
        no_improve_count = 0
        
        # 准备数据加载器
        if batch_size >= len(x_train):
            # 如果批大小大于等于数据量，直接使用全量数据
            batches = [(x_train, y_train)]
            print(f"使用全量训练数据: {len(x_train)}样本")
        else:
            # 创建数据索引
            dataset_size = len(x_train)
            indices = torch.randperm(dataset_size)
            
            # 分批
            batches = []
            for i in range(0, dataset_size, batch_size):
                end = min(i + batch_size, dataset_size)
                batch_indices = indices[i:end]
                batches.append((x_train[batch_indices], y_train[batch_indices]))
            print(f"将训练数据分成{len(batches)}批，每批{batch_size}样本")
        
        # 训练循环
        for epoch in range(epochs):
            # 每个epoch重新打乱数据
            if batch_size < len(x_train):
                dataset_size = len(x_train)
                indices = torch.randperm(dataset_size)
                batches = []
                for i in range(0, dataset_size, batch_size):
                    end = min(i + batch_size, dataset_size)
                    batch_indices = indices[i:end]
                    batches.append((x_train[batch_indices], y_train[batch_indices]))
            
            # 保存当前学习率
            self.history['lr'].append(optimizer.param_groups[0]['lr'])
            
            # 训练单个epoch
            epoch_total_loss = 0
            epoch_data_loss = 0
            epoch_phys_loss = 0
            
            for x_batch, y_batch in batches:
                optimizer.zero_grad()
                
                total_loss, data_loss, phys_loss = self.total_loss(x_batch, y_batch, physics_weight)
                
                total_loss.backward()
                
                # 梯度裁剪，防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                # 累计损失
                epoch_total_loss += total_loss.item() * len(x_batch)
                epoch_data_loss += data_loss.item() * len(x_batch)
                epoch_phys_loss += phys_loss.item() * len(x_batch)
            
            # 计算平均损失
            epoch_total_loss /= len(x_train)
            epoch_data_loss /= len(x_train)
            epoch_phys_loss /= len(x_train)
            
            # 记录损失
            self.history['total_loss'].append(epoch_total_loss)
            self.history['data_loss'].append(epoch_data_loss)
            self.history['physics_loss'].append(epoch_phys_loss)
            
            # 验证集评估
            if x_val is not None and y_val is not None:
                with torch.no_grad():
                    val_pred = self.forward(x_val)
                    val_loss = F.mse_loss(val_pred, y_val).item()
                    self.history['val_loss'].append(val_loss)
                
                # 早停检查
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = self.state_dict().copy()
                    no_improve_count = 0
                else:
                    no_improve_count += 1
                
                if no_improve_count >= patience:
                    print(f'早停: {epoch+1}轮，验证集损失{patience}轮未改善')
                    # 恢复最佳模型
                    self.load_state_dict(best_model_state)
                    break
            
            # 更新学习率
            scheduler.step()
            
            # 打印训练进度
            if (epoch + 1) % 100 == 0 or epoch == 0:
                if x_val is not None:
                    print(f'Epoch {epoch+1}/{epochs}, Loss: {epoch_total_loss:.4f}, '
                          f'Data: {epoch_data_loss:.4f}, Phys: {epoch_phys_loss:.4f}, '
                          f'Val: {val_loss:.4f}, LR: {optimizer.param_groups[0]["lr"]:.6f}')
                else:
                    print(f'Epoch {epoch+1}/{epochs}, Loss: {epoch_total_loss:.4f}, '
                          f'Data: {epoch_data_loss:.4f}, Phys: {epoch_phys_loss:.4f}, '
                          f'LR: {optimizer.param_groups[0]["lr"]:.6f}')
        
        # 计算特征重要性
        self._calculate_feature_importance(x_train)
        
        return self.history
    
    def _calculate_feature_importance(self, x):
        """计算特征重要性"""
        if self.feature_names is None and self.data_loader is not None:
            self.feature_names = self.data_loader.get_feature_names()
        elif self.feature_names is None:
            self.feature_names = [f'Feature_{i}' for i in range(x.shape[1])]
            
        # 使用输入特征对输出的梯度计算特征重要性
        x_grad = x.clone().detach().requires_grad_(True)
        y_pred = self.forward(x_grad)
        
        # 计算输出对每个特征的梯度
        grads = torch.autograd.grad(y_pred.sum(), x_grad)[0]
        
        # 梯度的绝对值平均作为特征重要性
        importance = torch.mean(torch.abs(grads), dim=0).detach().cpu().numpy()
        
        # 归一化重要性分数
        importance = importance / np.sum(importance)
        
        # 创建特征重要性DataFrame
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
    
    def predict(self, X):
        """预测"""
        with torch.no_grad():
            return self.forward(X)
    
    def evaluate(self, X, y, dataset_type="Test"):
        """评估模型性能"""
        with torch.no_grad():
            y_pred = self.predict(X)
            
            # 转换为numpy数组便于计算
            y_np = y.cpu().numpy()
            y_pred_np = y_pred.cpu().numpy()
            
            mse = mean_squared_error(y_np, y_pred_np)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_np, y_pred_np)
            r_squared = r2_score(y_np, y_pred_np)
            mpe = np.mean(np.abs((y_np - y_pred_np) / np.where(y_np == 0, 1, y_np))) * 100
            evs = explained_variance_score(y_np, y_pred_np)
            
            print(f"\n{dataset_type} Set Performance:")
            print("-" * 40)
            metrics = {
                "Mean Squared Error (MSE)": mse,
                "Root Mean Squared Error (RMSE)": rmse,
                "Mean Absolute Error (MAE)": mae,
                "R-squared (R²)": r_squared,
                "Mean Percentage Error (MPE)": mpe,
                "Explained Variance Score": evs
            }
            
            for metric_name, value in metrics.items():
                print(f"{metric_name:<30}: {value:>.4f}")
                
            return metrics
    
    def plot_loss_history(self):
        """绘制损失历史曲线"""
        plt.figure(figsize=(12, 8))
        
        # 绘制损失曲线
        plt.subplot(2, 1, 1)
        plt.plot(self.history['total_loss'], label='Total Loss')
        plt.plot(self.history['data_loss'], label='Data Loss')
        plt.plot(self.history['physics_loss'], label='Physics Loss')
        
        if self.history['val_loss'] is not None:
            plt.plot(self.history['val_loss'], label='Validation Loss')
            
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss History')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        
        # 绘制学习率曲线
        plt.subplot(2, 1, 2)
        plt.plot(self.history['lr'])
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.title('Learning Rate Schedule')
        plt.yscale('log')
        plt.grid(True, linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        plt.show()
    
    def plot_feature_importance(self):
        """绘制特征重要性"""
        if self.feature_importance is None:
            print("需要先训练模型或手动计算特征重要性")
            return
            
        plt.figure(figsize=(12, 6))
        sns.barplot(data=self.feature_importance, x='importance', y='feature')
        plt.title('Feature Importance')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()
    
    def plot_results(self, X_train, y_train, X_test, y_test):
        """绘制模型预测结果"""
        with torch.no_grad():
            y_pred_train = self.predict(X_train).cpu().numpy()
            y_pred_test = self.predict(X_test).cpu().numpy()
            
            y_train_np = y_train.cpu().numpy()
            y_test_np = y_test.cpu().numpy()
        
        # 绘制预测值vs实际值的散点图
        plt.figure(figsize=(10, 6))
        plt.scatter(y_train_np, y_pred_train, c='blue', alpha=0.5, label='Training Set')
        plt.scatter(y_test_np, y_pred_test, c='red', alpha=0.5, label='Test Set')
        
        # 获取数据范围
        min_val = min(np.min(y_train_np), np.min(y_test_np))
        max_val = max(np.max(y_train_np), np.max(y_test_np))
        
        # 绘制理想预测线（45度线）
        plt.plot([min_val, max_val], [min_val, max_val], 'k--', label='Ideal Prediction')
        
        # 绘制±15%误差线
        x_range = np.linspace(min_val, max_val, 100)
        plt.plot(x_range, x_range * 1.15, 'r:', label='+15% Error')
        plt.plot(x_range, x_range * 0.85, 'r:', label='-15% Error')
        
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title('Predicted vs Actual Values')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()
        
        # 绘制残差图
        plt.figure(figsize=(10, 6))
        train_residuals = y_train_np - y_pred_train
        test_residuals = y_test_np - y_pred_test
        
        plt.scatter(y_train_np, train_residuals, c='blue', alpha=0.5, label='Training Set')
        plt.scatter(y_test_np, test_residuals, c='red', alpha=0.5, label='Test Set')
        
        plt.axhline(y=0, color='k', linestyle='--')
        plt.xlabel('Actual Values')
        plt.ylabel('Residuals')
        plt.title('Residual Plot')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()
        
        # 绘制直方图比较预测分布
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.hist(y_train_np.flatten(), bins=20, alpha=0.5, label='Actual Train')
        plt.hist(y_pred_train.flatten(), bins=20, alpha=0.5, label='Predicted Train')
        plt.xlabel('Strength')
        plt.ylabel('Count')
        plt.title('Training Set Distribution')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.hist(y_test_np.flatten(), bins=20, alpha=0.5, label='Actual Test')
        plt.hist(y_pred_test.flatten(), bins=20, alpha=0.5, label='Predicted Test')
        plt.xlabel('Strength')
        plt.ylabel('Count')
        plt.title('Test Set Distribution')
        plt.legend()
        
        plt.tight_layout()
        plt.show()

# 使用示例
if __name__ == "__main__":
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    
    # 创建数据加载器
    data_loader = DataLoader()
    
    # 加载数据
    X, y = data_loader.load_data()
    
    # 打印数据信息
    print("数据信息：")
    for key, value in data_loader.get_data_info().items():
        print(f"{key}: {value}")
    
    # 标准化特征
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 转换为PyTorch张量
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y.reshape(-1, 1), dtype=torch.float32)
    
    # 分割数据集为训练集、验证集和测试集
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_tensor, y_tensor, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42  # 0.25 * 0.8 = 0.2
    )
    
    print(f"训练集: {X_train.shape[0]}样本, 验证集: {X_val.shape[0]}样本, 测试集: {X_test.shape[0]}样本")
    
    # 创建增强PINN模型
    input_dim = X_scaled.shape[1]
    model = EnhancedPINN(
        input_dim=input_dim, 
        hidden_dim=128,  # 更大的隐藏层
        depth=4,         # 更深的网络
        k=20.0, 
        decay_coef=0.05,
        dropout_rate=0.1 # 轻微的dropout
    )
    
    # 设置数据加载器
    model.set_data_loader(data_loader)
    
    # 训练模型
    print("开始训练增强PINN模型...")
    history = model.train_model(
        X_train, y_train, 
        x_val=X_val, y_val=y_val,
        epochs=2000,       # 增加训练轮数
        lr=0.005,          # 较高初始学习率
        min_lr=1e-5,       # 最小学习率
        physics_weight=0.2,
        patience=150,      # 足够的早停耐心值
        batch_size=32      # 批处理训练
    )
    print("训练完成！")
    
    # 评估模型
    print("\n训练集评估指标:")
    train_metrics = model.evaluate(X_train, y_train, "Train")
    
    print("\n验证集评估指标:")
    val_metrics = model.evaluate(X_val, y_val, "Validation")
    
    print("\n测试集评估指标:")
    test_metrics = model.evaluate(X_test, y_test, "Test")
    
    # 绘制损失历史
    model.plot_loss_history()
    
    # 绘制特征重要性
    model.plot_feature_importance()
    
    # 绘制预测结果
    model.plot_results(X_train, y_train, X_test, y_test)
    
    # 输出水灰比与强度关系系数
    print(f"\n学习到的水灰比与强度关系系数k: {model.k.item():.4f}") 