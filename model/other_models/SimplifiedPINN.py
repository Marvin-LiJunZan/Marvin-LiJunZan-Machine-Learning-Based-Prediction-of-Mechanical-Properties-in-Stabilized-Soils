import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score
from feature_engineering.data_loader import DataLoader
from model.EnhancedPINN import EnhancedPINN

# Set matplotlib display parameters
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']  # Set Chinese font
plt.rcParams['axes.unicode_minus'] = False  # Display minus sign

class SimplifiedPINN(nn.Module):
    def __init__(self, input_dim, hidden_dim, k=1.0, decay_coef=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        # Physical parameters
        self.k = nn.Parameter(torch.tensor([k]), requires_grad=True)  # Water-cement ratio and strength inverse relationship coefficient
        self.decay_coef = decay_coef  # Strength growth rate decay coefficient
        self.feature_importance = None  # Add feature importance attribute
        self.feature_names = None  # Feature names
        self.history = None  # Training history
        self.data_loader = None  # Data loader
        
        # Feature index mapping
        self.water_cement_ratio_idx = None  # Water-cement ratio feature index
        self.age_idx = None  # Age feature index
        
    def set_data_loader(self, data_loader):
        """Set data loader"""
        self.data_loader = data_loader
        self.feature_names = data_loader.get_feature_names()
        
        # Try to find feature indices for water-cement ratio and age
        self._find_feature_indices()
        
    def _find_feature_indices(self):
        """Find indices of key features"""
        if self.feature_names is None:
            print("Warning: Feature names not set, cannot find water-cement ratio and age indices")
            return
            
        # Set feature indices according to specified positions
        # Water-cement ratio in first column (index 0)
        self.water_cement_ratio_idx = 0
        print(f"Set water-cement ratio feature index to: 0, feature name: {self.feature_names[0]}")
        
        # Age in second-to-last column
        self.age_idx = len(self.feature_names) - 2
        print(f"Set age feature index to: {self.age_idx}, feature name: {self.feature_names[self.age_idx]}")
        
        # The following is the original code, kept as a backup solution
        '''
        # 查找水灰比的索引 - 假设特征名称中含有"水灰比"的字样
        for i, name in enumerate(self.feature_names):
            if "水灰比" in name:
                self.water_cement_ratio_idx = i
                print(f"找到水灰比特征: {name}，索引为 {i}")
                break
        
        # 查找龄期的索引 - 假设特征名称中含有"龄期"或"天"的字样
        for i, name in enumerate(self.feature_names):
            if "龄期" in name or "天" in name:
                self.age_idx = i
                print(f"找到龄期特征: {name}，索引为 {i}")
                break
                
        if self.water_cement_ratio_idx is None:
            print("警告: 未找到水灰比特征，将使用第一个特征作为替代，物理约束可能无效")
            self.water_cement_ratio_idx = 0
            
        if self.age_idx is None:
            print("警告: 未找到龄期特征，将使用最后一个特征作为替代，物理约束可能无效")
            self.age_idx = len(self.feature_names) - 1
        '''
        
    def set_feature_names(self, feature_names):
        """设置特征名称"""
        self.feature_names = feature_names
        self._find_feature_indices()
        
    def forward(self, x):
        return self.positive_output(self.net(x))
    
    def positive_output(self, y):
        # 物理约束1: 强度必须为正
        return F.softplus(y)  # 保证输出始终为正
    
    def decay_rate(self, time):
        # 定义强度增长率随时间的衰减函数
        # As time increases, the maximum allowable growth rate decreases
        return torch.exp(-self.decay_coef * time)
        
    def physics_loss(self, x, y_pred):
        # Ensure x requires gradient computation
        x_with_grad = x.clone().detach().requires_grad_(True)
        # Recalculate predictions to ensure correct gradient propagation
        y_pred = self.forward(x_with_grad)
        
        # Physical constraint 2: Water-cement ratio (based on found index) has inverse relationship with strength
        water_cement_ratio = x_with_grad[:, self.water_cement_ratio_idx]
        inverse_relation_loss = torch.mean(torch.abs(y_pred * water_cement_ratio - self.k))
        
        # Physical constraint 3: Strength growth rate decreases with time (based on found index)
        if self.age_idx is not None:
            time = x_with_grad[:, self.age_idx]
            # Calculate strength gradient with respect to time
            strength_gradient = torch.autograd.grad(
                outputs=y_pred.sum(), 
                inputs=x_with_grad, 
                create_graph=True
            )[0][:, self.age_idx]  # Extract gradient component with respect to time
            
            # Force strength growth rate to be less than decay rate
            growth_rate_loss = torch.mean(F.relu(strength_gradient - self.decay_rate(time)))
        else:
            growth_rate_loss = torch.tensor(0.0, device=x.device)
        
        return inverse_relation_loss + growth_rate_loss
    
    def total_loss(self, x, y_true, physics_weight=0.1):
        """
        Calculate total loss = data loss + physics loss
        
        Parameters:
        x: input features
        y_true: actual strength values
        physics_weight: weight coefficient for physics loss
        """
        y_pred = self.forward(x)
        
        # Data loss - using mean squared error
        data_loss = F.mse_loss(y_pred, y_true)
        
        # Physics loss
        phys_loss = self.physics_loss(x, y_pred)
        
        # Total loss
        total_loss = data_loss + physics_weight * phys_loss
        
        return total_loss, data_loss, phys_loss
    
    def train_model(self, x_train, y_train, epochs=5000, lr=0.001, physics_weight=0.1):
        """
        Train PINN model
        
        Parameters:
        x_train: training features
        y_train: training labels
        epochs: number of training epochs
        lr: learning rate
        physics_weight: physics loss weight
        """
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=50, factor=0.5)
        
        self.history = {
            'total_loss': [], 
            'data_loss': [], 
            'physics_loss': [],
            'lr': []
        }
        
        for epoch in range(epochs):
            optimizer.zero_grad()
            
            total_loss, data_loss, phys_loss = self.total_loss(x_train, y_train, physics_weight)
            
            total_loss.backward()
            optimizer.step()
            
            # Record losses
            self.history['total_loss'].append(total_loss.item())
            self.history['data_loss'].append(data_loss.item())
            self.history['physics_loss'].append(phys_loss.item())
            self.history['lr'].append(optimizer.param_groups[0]['lr'])
            
            # Update learning rate
            scheduler.step(total_loss)
            
            # Print training progress
            if (epoch + 1) % 100 == 0:
                print(f'Epoch {epoch+1}/{epochs}, Total Loss: {total_loss.item():.4f}, '
                      f'Data Loss: {data_loss.item():.4f}, Physics Loss: {phys_loss.item():.4f}')
        
        # Calculate feature importance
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

    def plot_physical_insights(self, x_test, scaler=None):
        """
        绘制物理洞察图
        
        参数:
        x_test: 测试集特征
        scaler: 特征标准化器，用于反向转换特征到原始尺度
        """
        if self.water_cement_ratio_idx is None:
            print("警告: 未找到水灰比特征，无法绘制物理洞察图")
            return
            
        with torch.no_grad():
            # 创建一个测试集的复制
            x_test_np = x_test.cpu().numpy()
            
            # 如果提供了scaler，将标准化的特征转换回原始尺度
            if scaler is not None:
                # 创建一个全零的数组用于反向转换
                x_inverse = np.zeros_like(x_test_np)
                for i in range(x_test_np.shape[1]):
                    # 反向转换单个特征
                    x_inverse[:, i] = x_test_np[:, i] * scaler.scale_[i] + scaler.mean_[i]
                x_test_np = x_inverse
            
            # 水灰比与强度关系图
            plt.figure(figsize=(15, 6))
            
            # 原始水灰比值
            water_cem_vals = x_test_np[:, self.water_cement_ratio_idx]
            
            # 原始强度预测
            y_pred_orig = self.predict(x_test).cpu().numpy()
            
            # 绘制散点图
            plt.subplot(1, 3, 1)
            plt.scatter(water_cem_vals, y_pred_orig, alpha=0.5, c='b')
            plt.xlabel('水灰比')
            plt.ylabel('预测强度 (MPa)')
            plt.title('水灰比与强度关系')
            plt.grid(True, linestyle='--', alpha=0.7)
            
            # 为了更好地显示反比关系，创建更多点来绘制曲线
            if scaler is not None:
                # 使用反向转换后的实际水灰比范围
                min_wcr = np.min(water_cem_vals)
                max_wcr = np.max(water_cem_vals)
            else:
                # 固定一个合理的水灰比范围用于绘图
                min_wcr = 0.3
                max_wcr = 0.7
                
            wcr_range = np.linspace(min_wcr, max_wcr, 100)
            
            # 计算反比关系 y = k/x
            k_value = self.k.item()
            # 对标准化数据，k值可能需要调整
            if scaler is None:
                plt.plot(wcr_range, k_value / wcr_range, 'r-', 
                         label=f'物理模型: Strength = {k_value:.2f}/WCR')
            else:
                # 对于原始数据尺度，可能需要调整系数
                adjusted_k = k_value * np.mean(water_cem_vals * y_pred_orig)
                plt.plot(wcr_range, adjusted_k / wcr_range, 'r-', 
                         label=f'物理模型: Strength = {adjusted_k:.2f}/WCR')
            
            plt.legend()
            
            # 如果有龄期特征，绘制龄期与强度的关系
            if self.age_idx is not None:
                age_vals = x_test_np[:, self.age_idx]
                
                plt.subplot(1, 3, 2)
                plt.scatter(age_vals, y_pred_orig, alpha=0.5, c='g')
                plt.xlabel('龄期(天)')
                plt.ylabel('预测强度 (MPa)')
                plt.title('龄期与强度关系')
                plt.grid(True, linestyle='--', alpha=0.7)
                
                # 创建更多点来绘制曲线
                if scaler is not None:
                    # 使用反向转换后的实际龄期范围
                    min_age = np.min(age_vals)
                    max_age = np.max(age_vals)
                else:
                    # 固定一个合理的龄期范围用于绘图
                    min_age = 1
                    max_age = 90
                    
                age_range = np.linspace(min_age, max_age, 100)
                
                # 计算标准化因子以匹配预测强度的范围
                max_strength = np.max(y_pred_orig)
                decay_coef = self.decay_coef
                
                # 使用拟合的参数模拟强度随龄期的增长关系
                # 假设关系为: y = A * (1 - exp(-decay_coef * t))
                plt.plot(age_range, max_strength * (1 - np.exp(-decay_coef * age_range)), 
                         'r-', label=f'物理模型: Strength = {max_strength:.2f}(1-e^(-{decay_coef:.3f}·Age))')
                plt.legend()
                
                # 添加水灰比与龄期的交互图
                plt.subplot(1, 3, 3)
                
                # 创建色彩映射
                scatter = plt.scatter(water_cem_vals, age_vals, c=y_pred_orig, cmap='viridis', 
                                     alpha=0.7, s=50)
                plt.colorbar(scatter, label='预测强度 (MPa)')
                plt.xlabel('水灰比')
                plt.ylabel('龄期(天)')
                plt.title('水灰比与龄期交互作用对强度的影响')
                plt.grid(True, linestyle='--', alpha=0.7)
            
            plt.tight_layout()
            plt.show()
            
            # 额外的图：不同龄期下水灰比与强度的关系
            if self.age_idx is not None:
                plt.figure(figsize=(12, 6))
                
                # 根据龄期将数据分为3-4组
                age_groups = []
                colors = ['blue', 'green', 'orange', 'red']
                
                if len(np.unique(age_vals)) > 3:  # 如果龄期值足够多
                    # 根据分位数将龄期分组
                    age_percentiles = np.percentile(age_vals, [25, 50, 75])
                    
                    age_groups = [
                        (age_vals <= age_percentiles[0], f'龄期 ≤ {age_percentiles[0]:.1f}天', colors[0]),
                        ((age_vals > age_percentiles[0]) & (age_vals <= age_percentiles[1]), 
                         f'{age_percentiles[0]:.1f} < 龄期 ≤ {age_percentiles[1]:.1f}天', colors[1]),
                        ((age_vals > age_percentiles[1]) & (age_vals <= age_percentiles[2]), 
                         f'{age_percentiles[1]:.1f} < 龄期 ≤ {age_percentiles[2]:.1f}天', colors[2]),
                        (age_vals > age_percentiles[2], f'龄期 > {age_percentiles[2]:.1f}天', colors[3])
                    ]
                else:  # 龄期值较少，直接按唯一值分组
                    unique_ages = np.sort(np.unique(age_vals))
                    age_groups = [(age_vals == age, f'龄期 = {age}天', colors[i % len(colors)]) 
                                 for i, age in enumerate(unique_ages)]
                
                # 绘制不同龄期组的散点图
                for mask, label, color in age_groups:
                    if np.sum(mask) > 0:  # 确保该组有数据
                        plt.scatter(water_cem_vals[mask], y_pred_orig[mask], 
                                   alpha=0.7, label=label, color=color)
                
                plt.xlabel('水灰比')
                plt.ylabel('预测强度 (MPa)')
                plt.title('不同龄期下水灰比对强度的影响')
                plt.grid(True, linestyle='--', alpha=0.7)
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
    
    # Print data information
    print("Data Information:")
    for key, value in data_loader.get_data_info().items():
        print(f"{key}: {value}")
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Convert to PyTorch tensors
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y.reshape(-1, 1), dtype=torch.float32)
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X_tensor, y_tensor, test_size=0.2, random_state=42
    )
    
    # Create and train PINN model
    input_dim = X_scaled.shape[1]
    hidden_dim = 32
    pinn_model = SimplifiedPINN(input_dim, hidden_dim, k=20.0, decay_coef=0.05)
    
    # Set data loader
    pinn_model.set_data_loader(data_loader)
    
    # Train model
    print("Starting PINN model training...")
    history = pinn_model.train_model(X_train, y_train, epochs=500, lr=0.01, physics_weight=0.2)
    print("Training completed!")
    
    # Evaluate model
    print("\nTraining set evaluation metrics:")
    train_metrics = pinn_model.evaluate(X_train, y_train, "Train")
    
    print("\nTest set evaluation metrics:")
    test_metrics = pinn_model.evaluate(X_test, y_test, "Test")
    
    # Plot loss history
    pinn_model.plot_loss_history()
    
    # Plot feature importance
    pinn_model.plot_feature_importance()
    
    # Plot prediction results
    pinn_model.plot_results(X_train, y_train, X_test, y_test)
    
    # Plot physical insights
    pinn_model.plot_physical_insights(X_test, scaler)
    
    # Output water-cement ratio and strength relationship coefficient
    print(f"\nLearned water-cement ratio and strength relationship coefficient k: {pinn_model.k.item():.4f}")

    # Create enhanced PINN model
    model = EnhancedPINN(
        input_dim=X_scaled.shape[1], 
        hidden_dim=128,
        depth=4,
        k=20.0,
        decay_coef=0.05
    )

    # Set data loader
    model.set_data_loader(data_loader)

    # Train model with validation set early stopping
    history = model.train_model(
        X_train, y_train,
        x_val=X_test, y_val=y_test,
        epochs=2000,
        lr=0.005,
        batch_size=32,
        physics_weight=0.2
    )
    
    # Evaluate model
    print("\nTraining set evaluation metrics:")
    train_metrics = model.evaluate(X_train, y_train, "Train")
    
    print("\nTest set evaluation metrics:")
    test_metrics = model.evaluate(X_test, y_test, "Test")