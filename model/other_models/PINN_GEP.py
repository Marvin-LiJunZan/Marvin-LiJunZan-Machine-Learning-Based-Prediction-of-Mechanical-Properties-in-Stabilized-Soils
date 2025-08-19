import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score
from sklearn.model_selection import train_test_split
import random
from feature_engineering.data_loader import DataLoader

# 设置matplotlib显示参数
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']
plt.rcParams['axes.unicode_minus'] = False

class PINN_GEP(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, k=1.0, decay_coef=0.1, 
                gep_pop_size=150, gep_generations=150, gep_expr_length=40,
                low_strength_threshold=30.0):
        super().__init__()
        # PINN部分 - 更深更宽的神经网络架构，添加分支结构
        
        # 共享编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.15),
        )
        
        # 低强度专用分支
        self.low_strength_branch = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(0.2),
        )
        
        # 高强度专用分支
        self.high_strength_branch = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(0.2),
        )
        
        # 输出层
        self.output_layer = nn.Linear(hidden_dim, 1)
        
        # 物理参数
        self.k = nn.Parameter(torch.tensor([k]), requires_grad=True)  # 水灰比与强度反比关系系数
        self.decay_coef = decay_coef  # 强度增长率衰减系数
        self.low_strength_threshold = low_strength_threshold  # 低强度阈值
        
        # GEP参数
        self.gep_pop_size = gep_pop_size  # GEP种群大小
        self.gep_generations = gep_generations  # GEP迭代次数
        self.gep_expr_length = gep_expr_length  # GEP表达式长度
        self.best_expression = None  # 最佳GEP表达式
        
        # 其他属性
        self.feature_importance = None
        self.feature_names = None
        self.history = None
        self.data_loader = None
        
        # 特征索引映射
        self.water_cement_ratio_idx = None  # 水灰比特征索引
        self.age_idx = None  # 龄期特征索引
        
        # 添加残差连接的辅助变量
        self.use_residual = True
        
    def set_data_loader(self, data_loader):
        """设置数据加载器"""
        self.data_loader = data_loader
        self.feature_names = data_loader.get_feature_names()
        
        # 查找水灰比和龄期的特征索引
        self._find_feature_indices()
        
    def _find_feature_indices(self):
        """查找关键特征的索引"""
        if self.feature_names is None:
            print("警告: 特征名称未设置，无法查找水灰比和龄期索引")
            return
            
        # 根据指定的位置设置特征索引
        # 水灰比在第一列(索引0)
        self.water_cement_ratio_idx = 0
        print(f"设置水灰比特征索引为: 0，特征名: {self.feature_names[0]}")
        
        # 龄期在第8列(索引7)
        self.age_idx = 8
        print(f"设置龄期特征索引为: {self.age_idx}，特征名: {self.feature_names[self.age_idx]}")
    
    def forward(self, x):
        # 编码器
        features = self.encoder(x)
        
        # 分支处理
        low_features = self.low_strength_branch(features)
        high_features = self.high_strength_branch(features)
        
        # 合并特征
        combined_features = torch.cat([low_features, high_features], dim=1)
        
        # 输出预测
        out = self.output_layer(combined_features)
        
        return self.positive_output(out)
    
    def positive_output(self, y):
        # 物理约束1: 强度必须为正
        return F.relu(y) + 1e-6  # 使用ReLU并加小常数确保输出为正
    
    def decay_rate(self, time):
        # 修改为更符合实际的对数衰减函数
        return 0.5 / (1.0 + torch.log1p(self.decay_coef * time))
    
    def physics_loss(self, x, y_pred):
        # 确保x需要梯度计算
        x_with_grad = x.clone().detach().requires_grad_(True)
        # 重新计算预测值以确保梯度正确传播
        y_pred = self.forward(x_with_grad)
        
        physics_losses = []
        
        # 物理约束2: 水灰比与强度成反比关系
        if self.water_cement_ratio_idx is not None:
            water_cement_ratio = x_with_grad[:, self.water_cement_ratio_idx]
            # 使用自适应权重，数值越大权重越小
            w_c_weights = 1.0 / (1.0 + torch.abs(water_cement_ratio))
            inverse_relation_factor = 0.2
            inverse_relation_loss = torch.mean(torch.abs(y_pred * water_cement_ratio - self.k) * w_c_weights) * inverse_relation_factor
            physics_losses.append(inverse_relation_loss)
        
        # 物理约束3: 强度增长率随时间递减
        if self.age_idx is not None:
            time = x_with_grad[:, self.age_idx]
            try:
                # 计算强度相对于时间的梯度
                strength_gradient = torch.autograd.grad(
                    outputs=y_pred.sum(), 
                    inputs=x_with_grad, 
                    create_graph=True
                )[0][:, self.age_idx]
                
                # 使用修正的对数衰减率
                target_growth_rate = self.decay_rate(time)
                
                # 添加单调性约束 - 强度随时间增加必须为正
                monotonicity_loss = torch.mean(F.relu(-strength_gradient)) * 0.3
                physics_losses.append(monotonicity_loss)
                
                # 强制强度增长率小于衰减率，使用平滑L1损失
                growth_rate_factor = 0.15
                growth_diff = strength_gradient - target_growth_rate
                growth_rate_loss = torch.mean(F.smooth_l1_loss(
                    strength_gradient, 
                    target_growth_rate
                )) * growth_rate_factor
                physics_losses.append(growth_rate_loss)
                
            except Exception as e:
                print(f"计算强度梯度约束时出错: {e}")
                # 发生错误时使用零损失
                growth_rate_loss = torch.tensor(0.0, device=x.device)
                physics_losses.append(growth_rate_loss)
        
        # 添加新的物理约束: 材料强度必须随水泥含量增加而增加
        if self.data_loader and hasattr(self.data_loader, 'cement_idx') and self.data_loader.cement_idx is not None:
            cement_idx = self.data_loader.cement_idx
            cement_content = x_with_grad[:, cement_idx]
            try:
                # 计算强度相对于水泥含量的梯度
                cement_gradient = torch.autograd.grad(
                    outputs=y_pred.sum(), 
                    inputs=x_with_grad, 
                    create_graph=True
                )[0][:, cement_idx]
                
                # 水泥含量与强度正相关约束
                cement_relation_loss = torch.mean(F.relu(-cement_gradient)) * 0.25
                physics_losses.append(cement_relation_loss)
            except Exception as e:
                print(f"计算水泥梯度约束时出错: {e}")
                
        # 新增物理约束：低强度区域特殊处理
        # 在低强度区域，强度应该与配比关系更加线性
        try:
            # 找出低强度样本
            low_strength_mask = (y_pred <= self.low_strength_threshold).squeeze()
            if torch.sum(low_strength_mask) > 0:
                low_strength_samples = x_with_grad[low_strength_mask]
                low_strength_preds = y_pred[low_strength_mask]
                
                if self.water_cement_ratio_idx is not None and low_strength_samples.shape[0] > 0:
                    # 低强度区域水灰比与强度的关系应更接近线性反比
                    low_wc_ratio = low_strength_samples[:, self.water_cement_ratio_idx]
                    # 增强低强度区域的物理约束
                    low_strength_wc_loss = torch.mean(
                        torch.abs(low_strength_preds * low_wc_ratio - 0.8 * self.k)
                    ) * 0.35
                    physics_losses.append(low_strength_wc_loss)
        except Exception as e:
            print(f"计算低强度物理约束时出错: {e}")
        
        # 总物理损失
        return sum(physics_losses) if physics_losses else torch.tensor(0.0, device=x.device)
    
    def total_loss(self, x, y_true, physics_weight=0.1):
        """计算总损失 = 数据损失 + 物理损失"""
        y_pred = self.forward(x)
        
        # 数据损失 - 使用复合损失函数
        mse_loss = F.mse_loss(y_pred, y_true)
        mae_loss = F.l1_loss(y_pred, y_true)
        huber_loss = F.smooth_l1_loss(y_pred, y_true)
        
        # 低强度区域加权损失 - 对低强度样本给予更高权重
        # 创建权重，低强度区域权重更大
        strength_weights = 1.0 + torch.exp(-0.1 * (y_true - 30))  # 低于30的强度权重显著增加
        weighted_mse = torch.mean(strength_weights * (y_pred - y_true) ** 2)
        
        # 结合不同损失函数，更注重异常值处理和低强度区域
        data_loss = 0.4 * mse_loss + 0.2 * mae_loss + 0.1 * huber_loss + 0.3 * weighted_mse
        
        # 物理损失，动态权重
        phys_loss = self.physics_loss(x, y_pred)
        
        # 自适应物理权重：当数据损失较大时减小物理权重，数据损失较小时增大物理权重
        adaptive_physics_weight = physics_weight * torch.exp(-0.1 * data_loss)
        
        # 总损失
        total_loss = data_loss + adaptive_physics_weight * phys_loss
        
        return total_loss, data_loss, phys_loss
    
    # GEP相关方法
    def initialize_gep_population(self):
        """初始化GEP种群"""
        population = []
        for _ in range(self.gep_pop_size):
            # 创建一个随机表达式，包括运算符、变量和常数
            individual = self._generate_random_expression()
            population.append(individual)
        return population
    
    def _generate_random_expression(self):
        """生成一个随机表达式，增加复杂度和变量使用，提高表达能力"""
        operators = ['+', '-', '*']  # 移除除法运算符以减少错误
        # 增加一些数学函数，但仍保持适度
        function_ops = ['np.exp', 'np.sqrt', 'np.log1p']
        constants = [str(round(i/10, 1)) for i in range(1, 50)]  # 保持合理的常数集
        
        # 创建变量名列表 x0, x1, x2, ...
        if self.feature_names:
            variables = [f'x{i}' for i in range(len(self.feature_names))]
            # 重要变量权重更高
            important_vars = []
            if self.water_cement_ratio_idx is not None:
                important_vars.append(f'x{self.water_cement_ratio_idx}')
            if self.age_idx is not None:
                important_vars.append(f'x{self.age_idx}')
            
            # 添加其他可能重要的变量 - 例如水泥含量、粉煤灰等
            if self.feature_importance is not None:
                # 如果已经计算过特征重要性，使用前5个最重要的特征
                top_features = self.feature_importance.head(5)['feature'].tolist()
                for feat in top_features:
                    idx = self.feature_names.index(feat)
                    var = f'x{idx}'
                    if var not in important_vars:
                        important_vars.append(var)
            
            # 如果重要变量不足3个，添加一些其他变量
            if len(important_vars) < 3:
                for i in range(min(3, len(variables))):
                    var = f'x{i}'
                    if var not in important_vars:
                        important_vars.append(var)
        else:
            variables = ['x0', 'x1', 'x2', 'x3', 'x4']  # 默认变量名
            important_vars = ['x0', 'x1']  # 假定前两个特征比较重要
        
        # 确保选择足够多的变量，优先选择重要变量，同时随机选择几个其他变量
        # 确保至少使用4-6个变量
        min_vars = 4
        max_vars = min(6, len(variables))
        num_vars = random.randint(min_vars, max_vars)
        
        # 尝试包含所有重要变量
        selected_vars = []
        for var in important_vars:
            if var not in selected_vars:  # 避免重复
                selected_vars.append(var)
        
        # 随机选择其他变量直到达到目标数量
        remaining_vars = [v for v in variables if v not in selected_vars]
        random.shuffle(remaining_vars)  # 随机打乱顺序
        while len(selected_vars) < num_vars and remaining_vars:
            selected_vars.append(remaining_vars.pop(0))
        
        # 构建表达式 - 确保每个选择的变量都被使用
        terms = []
        
        # 为每个变量创建一个线性项
        for var in selected_vars:
            coef = str(round(random.uniform(0.1, 10.0), 2))
            terms.append(f"{coef}*{var}")
        
        # 40%概率添加交互项（二次项）
        if random.random() < 0.4 and len(selected_vars) >= 2:
            var_pairs = []
            for _ in range(min(2, len(selected_vars)//2)):
                var1, var2 = random.sample(selected_vars, 2)
                while (var1, var2) in var_pairs or (var2, var1) in var_pairs:  # 避免重复
                    var1, var2 = random.sample(selected_vars, 2)
                var_pairs.append((var1, var2))
                
                coef = str(round(random.uniform(0.05, 2.0), 2))
                terms.append(f"{coef}*{var1}*{var2}")
        
        # 30%概率添加一个变换项
        if random.random() < 0.3 and function_ops:
            var = random.choice(selected_vars)
            func = random.choice(function_ops)
            coef = str(round(random.uniform(0.1, 3.0), 2))
            terms.append(f"{coef}*{func}({var})")
        
        # 加入常数项
        const = str(round(random.uniform(0, 50), 1))
        
        # 构建最终表达式 - 确保不会生成双加号
        expression = "+".join(terms) + "+" + const
        
        # 修复可能的语法问题
        expression = expression.replace("++", "+")
        
        return expression
    
    def evaluate_gep_fitness(self, expression, X, y):
        """评估GEP表达式的适应度（越低越好），改进评估标准，平衡拟合与复杂度"""
        try:
            # 创建局部变量字典，包含x0, x1, x2...的映射
            locals_dict = {}
            for i in range(X.shape[1]):
                locals_dict[f'x{i}'] = X[:, i]
            
            # 添加安全函数
            def safe_div(a, b):
                return np.divide(a, b, out=np.zeros_like(a), where=b!=0)
            
            locals_dict['safe_div'] = safe_div
            locals_dict['np'] = np  # 添加numpy作为np
            
            # 替换除法为安全除法
            safe_expression = expression.replace('/', 'safe_div')
            
            # 使用eval计算表达式
            y_pred = eval(safe_expression, {"__builtins__": {}}, locals_dict)
            
            # 处理无穷大和NaN值
            y_pred = np.nan_to_num(y_pred, nan=0.0, posinf=1e6, neginf=-1e6)
            
            # 主要使用R2指标
            if np.var(y_pred) < 1e-10:  # 几乎没有变化的预测值
                return float('inf')
                
            # 计算R2分数
            r2 = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)
            
            # 复杂度惩罚
            complexity_penalty = len(expression) / 100  # 表达式长度惩罚
            
            # 表达式中的数学函数数量
            func_count = sum(expression.count(f) for f in ['np.sin', 'np.exp', 'np.log', 'np.square'])
            func_penalty = func_count * 0.05  # 函数使用惩罚
            
            # 组合得分 - 将R2转换为需要最小化的目标
            score = (1 - r2) + complexity_penalty + func_penalty
            
            return max(0, score)  # 确保不会返回负值
        except Exception as e:
            # 如果表达式无效，返回无穷大
            return float('inf')
    
    def gep_crossover(self, parent1, parent2):
        """GEP交叉操作"""
        point = random.randint(1, min(len(parent1), len(parent2)) - 1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
        return child1, child2
    
    def gep_mutate(self, individual):
        """GEP变异操作"""
        operators = ['+', '-', '*', '/']
        constants = [str(i/10) for i in range(1, 100)]
        
        if self.feature_names:
            variables = [f'x{i}' for i in range(len(self.feature_names))]
        else:
            variables = ['x0', 'x1', 'x2', 'x3', 'x4']
            
        elements = operators + variables + constants
        
        # 选择一个随机位置进行变异
        if len(individual) > 0:
            point = random.randint(0, len(individual) - 1)
            mutated = individual[:point] + random.choice(elements) + individual[point+1:]
            return mutated
        return individual
    
    def run_gep(self, X, y):
        """运行GEP算法查找最佳表达式，改进搜索策略和多样性维护"""
        # 初始化种群
        population = self.initialize_gep_population()
        
        # 跟踪最佳表达式
        best_overall_fitness = float('inf')
        best_overall_expression = None
        
        # 添加种群多样性跟踪
        unique_expressions = set()
        stagnation_counter = 0
        
        # 打印一下初始种群中变量的使用情况
        print("初始种群中变量使用情况:")
        var_usage = {f'x{i}': 0 for i in range(X.shape[1])}
        for expr in population:
            for i in range(X.shape[1]):
                if f'x{i}' in expr:
                    var_usage[f'x{i}'] += 1
        
        for var, count in sorted(var_usage.items(), key=lambda x: x[1], reverse=True):
            print(f"  {var}: {count}/{len(population)} ({count*100/len(population):.1f}%)")
        
        for gen in range(self.gep_generations):
            # 计算每个个体的适应度
            fitness_scores = [self.evaluate_gep_fitness(ind, X, y) for ind in population]
            
            # 将种群按适应度排序（越低越好）
            sorted_indices = np.argsort(fitness_scores)
            sorted_population = [population[i] for i in sorted_indices]
            sorted_fitness = [fitness_scores[i] for i in sorted_indices]
            
            # 更新全局最佳表达式
            if sorted_fitness[0] < best_overall_fitness:
                best_overall_fitness = sorted_fitness[0]
                best_overall_expression = sorted_population[0]
                stagnation_counter = 0
            else:
                stagnation_counter += 1
            
            if gen % 10 == 0 or gen == self.gep_generations - 1:
                print(f"GEP Generation {gen}: Best Fitness = {sorted_fitness[0]:.4f}")
                print(f"  Best Expression: {sorted_population[0]}")
                
                # 统计当前最佳种群中的变量使用情况
                if gen % 50 == 0:
                    var_usage = {f'x{i}': 0 for i in range(X.shape[1])}
                    for expr in sorted_population[:10]:  # 检查前10个表达式
                        for i in range(X.shape[1]):
                            if f'x{i}' in expr:
                                var_usage[f'x{i}'] += 1
                    
                    print("  当前最佳种群变量使用情况:")
                    for var, count in sorted(var_usage.items(), key=lambda x: x[1], reverse=True):
                        if count > 0:
                            print(f"    {var}: {count}/10")
            
            # 检查种群多样性
            unique_expressions = set(sorted_population)
            diversity = len(unique_expressions) / len(population)
            
            # 精英选择 - 保留最佳个体
            elitism_rate = max(0.1, min(0.3, 0.3 - 0.2 * (gen / self.gep_generations)))  # 随时间减小精英比例
            next_population = sorted_population[:max(2, int(self.gep_pop_size * elitism_rate))]
            
            # 如果多样性太低或性能停滞，增加变异率
            mutation_rate = 0.3
            if diversity < 0.4 or stagnation_counter > 5:
                mutation_rate = 0.5
                # 引入一些全新的随机表达式
                new_random = int(self.gep_pop_size * 0.2)
                for _ in range(new_random):
                    next_population.append(self._generate_random_expression())
            
            # 生成新一代
            while len(next_population) < self.gep_pop_size:
                # 选择两个父母 - 使用锦标赛选择
                tournament_size = max(3, int(len(sorted_population) * 0.1))
                candidates = random.sample(range(len(sorted_population)), min(tournament_size, len(sorted_population)))
                candidates = sorted(candidates)[:2]  # 选择最好的两个
                parent1, parent2 = sorted_population[candidates[0]], sorted_population[candidates[1]]
                
                # 交叉
                child1, child2 = self.gep_crossover(parent1, parent2)
                
                # 变异
                if random.random() < mutation_rate:
                    child1 = self.gep_mutate(child1)
                if random.random() < mutation_rate:
                    child2 = self.gep_mutate(child2)
                
                # 验证表达式有效性
                if self.evaluate_gep_fitness(child1, X, y) < float('inf'):
                    next_population.append(child1)
                if len(next_population) < self.gep_pop_size and self.evaluate_gep_fitness(child2, X, y) < float('inf'):
                    next_population.append(child2)
            
            # 截断种群大小
            population = next_population[:self.gep_pop_size]
        
        # 找出最终的最佳表达式
        final_fitness = [self.evaluate_gep_fitness(ind, X, y) for ind in population]
        best_idx = np.argmin(final_fitness)
        best_expression = population[best_idx]
        
        # 选择全局最佳表达式和最后一代最佳表达式中更好的一个
        if best_overall_fitness <= final_fitness[best_idx]:
            self.best_expression = best_overall_expression
            best_fitness = best_overall_fitness
        else:
            self.best_expression = best_expression
            best_fitness = final_fitness[best_idx]
        
        # 尝试简化表达式
        try:
            simplified_expr = self.simplify_expression(self.best_expression)
            if self.evaluate_gep_fitness(simplified_expr, X, y) <= best_fitness * 1.05:  # 允许5%的性能损失换取简化
                self.best_expression = simplified_expr
                print(f"表达式已简化")
        except:
            pass
        
        # 测试最佳表达式的有效性
        try:
            test_pred = self.predict_gep(X)
            test_r2 = 1 - np.sum((y - test_pred) ** 2) / np.sum((y - np.mean(y)) ** 2)
            print(f"\n最佳GEP表达式: {self.best_expression}")
            print(f"适应度: {best_fitness:.4f}")
            print(f"验证R2: {test_r2:.4f}")
            
            # 分析最佳表达式中的变量使用情况
            used_vars = []
            for i in range(X.shape[1]):
                if f'x{i}' in self.best_expression:
                    used_vars.append(f'x{i}')
            print(f"表达式使用的变量: {', '.join(used_vars)} (共{len(used_vars)}个)")
            
            # 检查是否变量使用过少，如果是，尝试从前10个表达式中选择一个使用更多变量的
            if len(used_vars) < 4 and len(population) > 10:
                print("尝试寻找使用更多变量的表达式...")
                alt_expressions = []
                for expr in sorted_population[:10]:
                    vars_in_expr = []
                    for i in range(X.shape[1]):
                        if f'x{i}' in expr:
                            vars_in_expr.append(f'x{i}')
                    alt_expressions.append((expr, len(vars_in_expr), self.evaluate_gep_fitness(expr, X, y)))
                
                # 按变量数量和适应度排序
                alt_expressions.sort(key=lambda x: (-x[1], x[2]))  # 变量越多越好，适应度越低越好
                
                # 如果存在使用更多变量且适应度合理的表达式，使用它
                if alt_expressions and alt_expressions[0][1] > len(used_vars) and alt_expressions[0][2] < best_fitness * 1.2:
                    alt_expr, var_count, alt_fitness = alt_expressions[0]
                    alt_r2 = 1 - np.sum((y - self.predict_gep_with_expr(X, alt_expr)) ** 2) / np.sum((y - np.mean(y)) ** 2)
                    print(f"找到更好的替代表达式: {alt_expr}")
                    print(f"变量数量: {var_count}, 适应度: {alt_fitness:.4f}, R2: {alt_r2:.4f}")
                    
                    if alt_r2 > test_r2 * 0.9:  # 如果R2至少达到原来的90%
                        self.best_expression = alt_expr
                        print("使用替代表达式作为最终表达式")
                
        except Exception as e:
            print(f"\n警告: 最佳表达式测试失败: {e}")
            # 生成一个简单的表达式作为备选
            self.best_expression = "x0" if X.shape[1] > 0 else "0.5"
            print(f"使用备选表达式: {self.best_expression}")
        
        return self.best_expression
    
    def predict_gep_with_expr(self, X, expression):
        """使用指定的GEP表达式预测"""
        try:
            # 创建局部变量字典
            locals_dict = {}
            for i in range(X.shape[1]):
                locals_dict[f'x{i}'] = X[:, i]
            
            # 添加安全除法函数，避免除零错误
            def safe_div(a, b):
                return np.divide(a, b, out=np.zeros_like(a), where=b!=0)
            
            locals_dict['safe_div'] = safe_div
            locals_dict['np'] = np  # 添加numpy作为np
            
            # 替换除法为安全除法
            safe_expression = expression.replace('/', 'safe_div')
            
            # 使用eval计算表达式
            result = eval(safe_expression, {"__builtins__": {}}, locals_dict)
            
            # 处理无穷大和NaN值
            result = np.nan_to_num(result, nan=0.0, posinf=1e6, neginf=-1e6)
            return result
        except Exception as e:
            print(f"表达式评估出错: {e}")
            # 在出错的情况下，返回一个合理的预测值（全零）
            return np.zeros(X.shape[0])
    
    def simplify_expression(self, expr):
        """尝试简化表达式，移除冗余部分"""
        # 移除不必要的括号
        simplified = expr
        
        # 替换0+x 为 x
        simplified = simplified.replace("0+", "")
        simplified = simplified.replace("+0", "")
        
        # 替换1*x 为 x
        simplified = simplified.replace("1.0*", "")
        simplified = simplified.replace("1*", "")
        
        # 修复双加号问题
        simplified = simplified.replace("++", "+")
        
        # 替换x*0 或 0*x 为 0
        if '*0' in simplified or '0*' in simplified:
            terms = simplified.split('+')
            filtered_terms = [t for t in terms if '*0' not in t and '0*' not in t]
            simplified = '+'.join(filtered_terms) if filtered_terms else '0'
            
        return simplified
    
    def train_model(self, x_train, y_train, epochs=5000, lr=0.001, physics_weight=0.1, 
                   patience=150, min_lr=1e-6, batch_size=64):
        """训练PINN部分的模型"""
        # 使用AdamW优化器
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=5e-5)
        
        # 使用OneCycleLR学习率调度器
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, 
            max_lr=lr*2,
            epochs=epochs,
            steps_per_epoch=max(1, x_train.shape[0] // batch_size),
            pct_start=0.3,
            div_factor=10,
            final_div_factor=100
        )
        
        # 初始化早停检测
        best_loss = float('inf')
        best_state = None
        patience_counter = 0
        
        self.history = {
            'total_loss': [], 
            'data_loss': [], 
            'physics_loss': [],
            'lr': [],
            'val_loss': [] if y_train.shape[0] > 100 else None,  # 如果数据足够，创建验证集
        }
        
        # 如果数据量足够，分出一小部分作为验证集
        if y_train.shape[0] > 100:
            indices = torch.randperm(x_train.shape[0])
            val_size = min(int(x_train.shape[0] * 0.15), 80)  # 最多使用15%的数据作为验证集
            train_indices = indices[val_size:]
            val_indices = indices[:val_size]
            
            x_val = x_train[val_indices]
            y_val = y_train[val_indices]
            x_train_sub = x_train[train_indices]
            y_train_sub = y_train[train_indices]
        else:
            x_train_sub = x_train
            y_train_sub = y_train
            x_val = None
            y_val = None
        
        # 计算总批次数
        n_samples = x_train_sub.shape[0]
        n_batches = max(1, n_samples // batch_size)
        
        # 学习率预热
        warmup_epochs = int(epochs * 0.1)  # 10%的epoch用于预热
        
        for epoch in range(epochs):
            epoch_total_loss = 0
            epoch_data_loss = 0
            epoch_phys_loss = 0
            
            # 学习率预热
            if epoch < warmup_epochs:
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr * (epoch + 1) / warmup_epochs
            
            # 小批量训练
            indices = torch.randperm(n_samples)
            for i in range(n_batches):
                batch_indices = indices[i*batch_size:(i+1)*batch_size]
                x_batch = x_train_sub[batch_indices]
                y_batch = y_train_sub[batch_indices]
                
                # 清零梯度
                optimizer.zero_grad()
                
                # 计算损失
                batch_total_loss, batch_data_loss, batch_phys_loss = self.total_loss(
                    x_batch, y_batch, 
                    physics_weight * (1 + epoch / epochs)  # 逐渐增加物理约束权重
                )
                
                # 反向传播
                batch_total_loss.backward()
                
                # 梯度裁剪，防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                
                # 参数更新
                optimizer.step()
                
                # 更新学习率
                scheduler.step()
                
                # 累计损失
                epoch_total_loss += batch_total_loss.item()
                epoch_data_loss += batch_data_loss.item()
                epoch_phys_loss += batch_phys_loss.item()
            
            # 计算平均损失
            epoch_total_loss /= n_batches
            epoch_data_loss /= n_batches
            epoch_phys_loss /= n_batches
            
            # 记录训练损失
            self.history['total_loss'].append(epoch_total_loss)
            self.history['data_loss'].append(epoch_data_loss)
            self.history['physics_loss'].append(epoch_phys_loss)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])
            
            # 验证损失
            if x_val is not None:
                with torch.no_grad():
                    val_pred = self.forward(x_val)
                    val_loss = F.mse_loss(val_pred, y_val)
                self.history['val_loss'].append(val_loss.item())
                monitor_loss = val_loss.item()
            else:
                monitor_loss = epoch_total_loss
            
            # 早停检测
            if monitor_loss < best_loss * 0.995:  # 至少要有0.5%的改进
                best_loss = monitor_loss
                best_state = {k: v.cpu() for k, v in self.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f'Early stopping at epoch {epoch+1}')
                    # 恢复到最佳状态
                    self.load_state_dict(best_state)
                    break
            
            # 打印训练进度
            if (epoch + 1) % 50 == 0 or epoch == 0 or epoch == epochs - 1:
                print(f'Epoch {epoch+1}/{epochs}, Total Loss: {epoch_total_loss:.4f}, '
                      f'Data Loss: {epoch_data_loss:.4f}, Physics Loss: {epoch_phys_loss:.4f}, '
                      f'LR: {optimizer.param_groups[0]["lr"]:.6f}')
                if x_val is not None:
                    print(f'  Validation Loss: {val_loss.item():.4f}')
        
        # 计算特征重要性
        self._calculate_feature_importance(x_train)
        
        # 如果早停没有触发，保存最佳状态
        if epoch == epochs - 1 and best_state is not None:
            print("训练完成，恢复到最佳状态")
            self.load_state_dict(best_state)
        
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
    
    def predict_nn(self, X):
        """使用PINN神经网络预测"""
        with torch.no_grad():
            return self.forward(X).cpu().numpy().flatten()
    
    def predict_gep(self, X):
        """使用GEP表达式预测"""
        if self.best_expression is None:
            raise ValueError("GEP表达式尚未训练，请先运行run_gep方法")
            
        try:
            # 创建局部变量字典
            locals_dict = {}
            for i in range(X.shape[1]):
                locals_dict[f'x{i}'] = X[:, i]
            
            # 添加安全除法函数，避免除零错误
            def safe_div(a, b):
                return np.divide(a, b, out=np.zeros_like(a), where=b!=0)
            
            locals_dict['safe_div'] = safe_div
            locals_dict['np'] = np  # 添加numpy作为np
            
            # 替换除法为安全除法
            safe_expression = self.best_expression.replace('/', 'safe_div')
            
            # 使用eval计算表达式
            result = eval(safe_expression, {"__builtins__": {}}, locals_dict)
            
            # 处理无穷大和NaN值
            result = np.nan_to_num(result, nan=0.0, posinf=1e6, neginf=-1e6)
            return result
        except Exception as e:
            print(f"GEP表达式评估出错: {e}")
            # 在出错的情况下，返回一个合理的预测值（全零）
            return np.zeros(X.shape[0])
    
    def predict_hybrid(self, X, alpha=0.7):
        """混合预测，结合NN和GEP的结果，使用更智能的融合策略
        
        参数:
            X: 输入特征
            alpha: 混合权重，alpha=0完全使用GEP，alpha=1完全使用NN
        """
        nn_pred = self.predict_nn(X)
        
        try:
            gep_pred = self.predict_gep(X)
            # 如果GEP预测失败，使用NN预测结果
            if np.all(gep_pred == 0) and self.best_expression is not None:
                print("警告: GEP预测失败，使用神经网络预测代替")
                return nn_pred
            
            # 自适应混合权重 - 根据两者预测值的方差动态调整
            nn_var = np.var(nn_pred)
            gep_var = np.var(gep_pred)
            
            if nn_var + gep_var > 0:
                # 预测方差大的模型权重应该更小
                dynamic_alpha = nn_var / (nn_var + gep_var)
                # 限制在0.3-0.9之间，并与用户提供的alpha融合
                dynamic_alpha = 0.3 + (dynamic_alpha * 0.6)
                # 用户指定的alpha权重为0.7，动态计算的为0.3
                final_alpha = 0.7 * alpha + 0.3 * dynamic_alpha
            else:
                final_alpha = alpha
                
            # 返回混合预测
            return final_alpha * nn_pred + (1 - final_alpha) * gep_pred
            
        except Exception as e:
            print(f"混合预测出错，使用神经网络预测代替: {e}")
            return nn_pred
    
    def evaluate(self, X, y, dataset_type="Test", alpha=0.5):
        """评估模型性能"""
        # 使用混合预测
        y_pred = self.predict_hybrid(X, alpha)
        
        # 计算评估指标
        mse = mean_squared_error(y, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        evs = explained_variance_score(y, y_pred)
        
        # 打印评估结果
        print(f"\n{dataset_type}集评估结果:")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"R2: {r2:.4f}")
        print(f"EVS: {evs:.4f}")
        
        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'EVS': evs,
            'y_pred': y_pred
        }
    
    def plot_loss_history(self):
        """绘制损失历史"""
        if self.history is None:
            print("尚未训练模型，没有损失历史")
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # 绘制总损失、数据损失和物理损失
        ax1.plot(self.history['total_loss'], label='总损失')
        ax1.plot(self.history['data_loss'], label='数据损失')
        ax1.plot(self.history['physics_loss'], label='物理损失')
        ax1.set_xlabel('训练轮次')
        ax1.set_ylabel('损失值')
        ax1.set_title('损失历史')
        ax1.legend()
        ax1.grid(True)
        
        # 绘制学习率变化
        ax2.plot(self.history['lr'])
        ax2.set_xlabel('训练轮次')
        ax2.set_ylabel('学习率')
        ax2.set_title('学习率历史')
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()
        
    def plot_feature_importance(self):
        """绘制特征重要性"""
        if self.feature_importance is None:
            print("尚未计算特征重要性")
            return
            
        plt.figure(figsize=(10, 6))
        sns.barplot(x='importance', y='feature', data=self.feature_importance)
        plt.title('特征重要性')
        plt.xlabel('重要性')
        plt.ylabel('特征')
        plt.tight_layout()
        plt.show()
        
    def plot_results(self, X_train, y_train, X_test, y_test, alpha=0.5):
        """绘制预测结果"""
        # 训练集预测
        train_pred = self.predict_hybrid(X_train, alpha)
        # 测试集预测
        test_pred = self.predict_hybrid(X_test, alpha)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 训练集: 预测值 vs 实际值
        axes[0, 0].scatter(y_train, train_pred, alpha=0.5)
        axes[0, 0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--')
        axes[0, 0].set_xlabel('实际值')
        axes[0, 0].set_ylabel('预测值')
        axes[0, 0].set_title('训练集: 预测值 vs 实际值')
        
        # 训练集: 残差图
        train_residuals = y_train - train_pred
        axes[0, 1].scatter(train_pred, train_residuals, alpha=0.5)
        axes[0, 1].axhline(y=0, color='r', linestyle='--')
        axes[0, 1].set_xlabel('预测值')
        axes[0, 1].set_ylabel('残差')
        axes[0, 1].set_title('训练集: 残差图')
        
        # 测试集: 预测值 vs 实际值
        axes[1, 0].scatter(y_test, test_pred, alpha=0.5)
        axes[1, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        axes[1, 0].set_xlabel('实际值')
        axes[1, 0].set_ylabel('预测值')
        axes[1, 0].set_title('测试集: 预测值 vs 实际值')
        
        # 测试集: 残差图
        test_residuals = y_test - test_pred
        axes[1, 1].scatter(test_pred, test_residuals, alpha=0.5)
        axes[1, 1].axhline(y=0, color='r', linestyle='--')
        axes[1, 1].set_xlabel('预测值')
        axes[1, 1].set_ylabel('残差')
        axes[1, 1].set_title('测试集: 残差图')
        
        plt.tight_layout()
        plt.show()
        
    def plot_expression_tree(self):
        """可视化GEP表达式（简化版本）"""
        if self.best_expression is None:
            print("GEP表达式尚未训练")
            return
            
        print("最佳GEP表达式:")
        print(self.best_expression)
        
        # 注意：完整的表达式树可视化需要更复杂的解析和绘图，这里只显示表达式文本

class SegmentedPINN_GEP(nn.Module):
    """分段PINN-GEP模型，专门解决低强度和高强度区域的不同特性"""
    def __init__(self, input_dim, hidden_dim=256, strength_threshold=35.0, 
                 low_hidden_dim=192, high_hidden_dim=256):
        super().__init__()
        self.strength_threshold = strength_threshold
        
        # 低强度模型 - 更简单的结构，专注于局部特性
        self.low_strength_model = nn.Sequential(
            nn.Linear(input_dim, low_hidden_dim),
            nn.BatchNorm1d(low_hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.15),
            nn.Linear(low_hidden_dim, low_hidden_dim),
            nn.BatchNorm1d(low_hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.15),
            nn.Linear(low_hidden_dim, low_hidden_dim // 2),
            nn.BatchNorm1d(low_hidden_dim // 2),
            nn.LeakyReLU(0.1),
            nn.Linear(low_hidden_dim // 2, 1)
        )
        
        # 高强度模型 - 更复杂的结构，捕捉复杂关系
        self.high_strength_model = nn.Sequential(
            nn.Linear(input_dim, high_hidden_dim),
            nn.BatchNorm1d(high_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(high_hidden_dim, high_hidden_dim),
            nn.BatchNorm1d(high_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(high_hidden_dim, high_hidden_dim // 2),
            nn.BatchNorm1d(high_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(high_hidden_dim // 2, 1)
        )
        
        # 区域判断网络 - 决定使用哪个模型
        self.region_classifier = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # 物理约束参数
        self.water_cement_ratio_idx = None
        self.age_idx = None
        self.k_low = nn.Parameter(torch.tensor([0.8]), requires_grad=True)  # 低强度水灰比系数
        self.k_high = nn.Parameter(torch.tensor([1.2]), requires_grad=True)  # 高强度水灰比系数
        
        # 其他属性
        self.feature_names = None
        self.data_loader = None
        self.history = None
        self.best_low_expression = None
        self.best_high_expression = None
    
    def set_data_loader(self, data_loader):
        """设置数据加载器"""
        self.data_loader = data_loader
        self.feature_names = data_loader.get_feature_names()
        
        # 查找水灰比和龄期的特征索引
        self._find_feature_indices()
    
    def _find_feature_indices(self):
        """查找关键特征的索引"""
        if self.feature_names is None:
            print("警告: 特征名称未设置，无法查找水灰比和龄期索引")
            return
            
        # 根据指定的位置设置特征索引
        # 水灰比在第一列(索引0)
        self.water_cement_ratio_idx = 0
        print(f"设置水灰比特征索引为: 0，特征名: {self.feature_names[0]}")
        
        # 龄期在第8列(索引7)
        self.age_idx = 7
        print(f"设置龄期特征索引为: {self.age_idx}，特征名: {self.feature_names[self.age_idx]}")
    
    def forward(self, x):
        # 获取区域权重
        region_weight = self.region_classifier(x)
        
        # 获取低强度和高强度预测
        low_strength_pred = self.low_strength_model(x)
        high_strength_pred = self.high_strength_model(x)
        
        # 确保预测值为正
        low_strength_pred = F.relu(low_strength_pred) + 1e-6
        high_strength_pred = F.relu(high_strength_pred) + 1e-6
        
        # 平滑过渡的混合输出
        y_pred = (1 - region_weight) * low_strength_pred + region_weight * high_strength_pred
        
        return y_pred
    
    def physics_loss(self, x, y_pred):
        """计算物理损失"""
        x_with_grad = x.clone().detach().requires_grad_(True)
        y_pred = self.forward(x_with_grad)
        
        physics_losses = []
        
        # 区域权重
        region_weight = self.region_classifier(x_with_grad)
        
        # 水灰比与强度反比关系
        if self.water_cement_ratio_idx is not None:
            water_cement_ratio = x_with_grad[:, self.water_cement_ratio_idx]
            
            # 对低强度和高强度区域使用不同系数
            k_combined = (1 - region_weight) * self.k_low + region_weight * self.k_high
            
            # 水灰比关系损失，使用自适应权重
            w_c_weights = 1.0 / (1.0 + torch.abs(water_cement_ratio))
            inverse_relation_loss = torch.mean(
                torch.abs(y_pred * water_cement_ratio - k_combined) * w_c_weights
            ) * 0.2
            physics_losses.append(inverse_relation_loss)
        
        # 时间与强度关系
        if self.age_idx is not None:
            time = x_with_grad[:, self.age_idx]
            try:
                # 计算强度相对于时间的梯度
                strength_gradient = torch.autograd.grad(
                    outputs=y_pred.sum(), 
                    inputs=x_with_grad, 
                    create_graph=True
                )[0][:, self.age_idx]
                
                # 强制增长率为正
                monotonicity_loss = torch.mean(F.relu(-strength_gradient)) * 0.3
                physics_losses.append(monotonicity_loss)
                
                # 高强度区域增长率应更慢
                high_strength_factor = region_weight.squeeze()
                decay_rate = 0.5 / (1.0 + torch.log1p(0.1 * time))
                growth_rate_loss = torch.mean(
                    F.smooth_l1_loss(strength_gradient, decay_rate * (1 - high_strength_factor*0.5))
                ) * 0.15
                physics_losses.append(growth_rate_loss)
                
            except Exception as e:
                print(f"计算强度梯度约束时出错: {e}")
        
        # 专门针对低强度的约束
        try:
            low_region_mask = (region_weight < 0.3).squeeze()
            if torch.sum(low_region_mask) > 0:
                low_samples = x_with_grad[low_region_mask]
                low_preds = y_pred[low_region_mask]
                
                # 确保低强度区域预测在合理范围内
                min_constraint = torch.mean(F.relu(25.0 - low_preds)) * 0.2
                max_constraint = torch.mean(F.relu(low_preds - 40.0)) * 0.2
                physics_losses.append(min_constraint + max_constraint)
        except Exception as e:
            print(f"计算低强度区域约束时出错: {e}")
            
        return sum(physics_losses) if physics_losses else torch.tensor(0.0, device=x.device)
    
    def total_loss(self, x, y_true, physics_weight=0.1):
        """计算总损失"""
        y_pred = self.forward(x)
        
        # 获取区域权重
        region_weight = self.region_classifier(x)
        low_region_mask = (region_weight < 0.5).squeeze()
        high_region_mask = (region_weight >= 0.5).squeeze()
        
        # 基本损失函数
        mse_loss = F.mse_loss(y_pred, y_true)
        mae_loss = F.l1_loss(y_pred, y_true)
        huber_loss = F.smooth_l1_loss(y_pred, y_true)
        
        # 区域特定损失
        low_region_loss = 0
        high_region_loss = 0
        
        if torch.sum(low_region_mask) > 0:
            low_preds = y_pred[low_region_mask]
            low_true = y_true[low_region_mask]
            # 给低强度区域更高权重
            low_region_loss = F.mse_loss(low_preds, low_true) * 1.5
        
        if torch.sum(high_region_mask) > 0:
            high_preds = y_pred[high_region_mask]
            high_true = y_true[high_region_mask]
            high_region_loss = F.mse_loss(high_preds, high_true)
        
        # 组合损失
        data_loss = 0.3 * mse_loss + 0.2 * mae_loss + 0.1 * huber_loss
        
        # 添加区域特定损失
        if low_region_loss > 0:
            data_loss += 0.25 * low_region_loss
        if high_region_loss > 0:
            data_loss += 0.15 * high_region_loss
            
        # 物理损失
        phys_loss = self.physics_loss(x, y_pred)
        
        # 最终损失
        total_loss = data_loss + physics_weight * phys_loss
        
        return total_loss, data_loss, phys_loss
    
    def train_model(self, x_train, y_train, epochs=3000, lr=0.002, physics_weight=0.1, 
                   batch_size=64, patience=200):
        """训练模型"""
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=5e-5)
        
        # 学习率调度器
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr*2, epochs=epochs,
            steps_per_epoch=max(1, x_train.shape[0] // batch_size),
            pct_start=0.3, div_factor=10, final_div_factor=100
        )
        
        # 训练跟踪
        best_loss = float('inf')
        best_state = None
        patience_counter = 0
        
        self.history = {
            'total_loss': [], 
            'data_loss': [], 
            'physics_loss': [],
            'lr': [],
            'val_loss': [] if y_train.shape[0] > 100 else None
        }
        
        # 划分验证集
        if y_train.shape[0] > 100:
            indices = torch.randperm(x_train.shape[0])
            val_size = min(int(x_train.shape[0] * 0.15), 80)
            train_indices = indices[val_size:]
            val_indices = indices[:val_size]
            
            x_val = x_train[val_indices]
            y_val = y_train[val_indices]
            x_train_sub = x_train[train_indices]
            y_train_sub = y_train[train_indices]
        else:
            x_train_sub = x_train
            y_train_sub = y_train
            x_val = None
            y_val = None
        
        # 批次训练
        n_samples = x_train_sub.shape[0]
        n_batches = max(1, n_samples // batch_size)
        
        for epoch in range(epochs):
            epoch_total_loss = 0
            epoch_data_loss = 0
            epoch_phys_loss = 0
            
            # 批次训练
            indices = torch.randperm(n_samples)
            for i in range(n_batches):
                batch_indices = indices[i*batch_size:(i+1)*batch_size]
                x_batch = x_train_sub[batch_indices]
                y_batch = y_train_sub[batch_indices]
                
                optimizer.zero_grad()
                
                # 计算损失
                batch_total_loss, batch_data_loss, batch_phys_loss = self.total_loss(
                    x_batch, y_batch, 
                    physics_weight * (1 + epoch / epochs)
                )
                
                batch_total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                optimizer.step()
                
                # 收集损失
                epoch_total_loss += batch_total_loss.item()
                epoch_data_loss += batch_data_loss.item()
                epoch_phys_loss += batch_phys_loss.item()
                
                # 更新学习率
                scheduler.step()
            
            # 计算平均损失
            epoch_total_loss /= n_batches
            epoch_data_loss /= n_batches
            epoch_phys_loss /= n_batches
            
            # 记录训练损失
            self.history['total_loss'].append(epoch_total_loss)
            self.history['data_loss'].append(epoch_data_loss)
            self.history['physics_loss'].append(epoch_phys_loss)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])
            
            # 验证损失
            if x_val is not None:
                with torch.no_grad():
                    val_pred = self.forward(x_val)
                    val_loss = F.mse_loss(val_pred, y_val)
                self.history['val_loss'].append(val_loss.item())
                monitor_loss = val_loss.item()
            else:
                monitor_loss = epoch_total_loss
            
            # 早停检测
            if monitor_loss < best_loss * 0.995:
                best_loss = monitor_loss
                best_state = {k: v.cpu() for k, v in self.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f'Early stopping at epoch {epoch+1}')
                    self.load_state_dict(best_state)
                    break
            
            # 打印进度
            if (epoch + 1) % 50 == 0 or epoch == 0 or epoch == epochs - 1:
                print(f'Epoch {epoch+1}/{epochs}, Total Loss: {epoch_total_loss:.4f}, '
                      f'Data Loss: {epoch_data_loss:.4f}, Physics Loss: {epoch_phys_loss:.4f}, '
                      f'LR: {optimizer.param_groups[0]["lr"]:.6f}')
                if x_val is not None:
                    print(f'  Validation Loss: {val_loss.item():.4f}')
        
        # 如果早停没有触发，保存最佳状态
        if epoch == epochs - 1 and best_state is not None:
            print("训练完成，恢复到最佳状态")
            self.load_state_dict(best_state)
        
        return self.history
    
    def predict(self, X):
        """预测"""
        with torch.no_grad():
            return self.forward(X).cpu().numpy().flatten()
    
    def evaluate(self, X, y, dataset_type="Test"):
        """评估模型性能"""
        # 确保X是tensor
        if isinstance(X, np.ndarray):
            X = torch.FloatTensor(X)
            
        # 获取预测值
        y_pred = self.predict(X)
        
        # 计算评估指标
        mse = mean_squared_error(y, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        evs = explained_variance_score(y, y_pred)
        
        # 评估分段性能
        low_mask = y <= self.strength_threshold
        high_mask = y > self.strength_threshold
        
        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'EVS': evs,
            'y_pred': y_pred
        }
        
        if np.sum(low_mask) > 0:
            metrics['Low_R2'] = r2_score(y[low_mask], y_pred[low_mask])
            metrics['Low_MSE'] = mean_squared_error(y[low_mask], y_pred[low_mask])
        
        if np.sum(high_mask) > 0:
            metrics['High_R2'] = r2_score(y[high_mask], y_pred[high_mask])
            metrics['High_MSE'] = mean_squared_error(y[high_mask], y_pred[high_mask])
        
        # 打印评估结果
        print(f"\n{dataset_type}集评估结果:")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"R2: {r2:.4f}")
        print(f"EVS: {evs:.4f}")
        
        if 'Low_R2' in metrics:
            print(f"低强度区域 R2: {metrics['Low_R2']:.4f}, MSE: {metrics['Low_MSE']:.4f}")
        if 'High_R2' in metrics:
            print(f"高强度区域 R2: {metrics['High_R2']:.4f}, MSE: {metrics['High_MSE']:.4f}")
            
        return metrics
    
    def plot_loss_history(self):
        """绘制损失历史"""
        if self.history is None:
            print("尚未训练模型，没有损失历史")
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # 绘制总损失、数据损失和物理损失
        ax1.plot(self.history['total_loss'], label='总损失')
        ax1.plot(self.history['data_loss'], label='数据损失')
        ax1.plot(self.history['physics_loss'], label='物理损失')
        ax1.set_xlabel('训练轮次')
        ax1.set_ylabel('损失值')
        ax1.set_title('损失历史')
        ax1.legend()
        ax1.grid(True)
        
        # 绘制学习率变化
        ax2.plot(self.history['lr'])
        ax2.set_xlabel('训练轮次')
        ax2.set_ylabel('学习率')
        ax2.set_title('学习率历史')
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def plot_results(self, X_train, y_train, X_test, y_test):
        """绘制预测结果"""
        # 训练集预测
        train_pred = self.predict(X_train)
        # 测试集预测
        test_pred = self.predict(X_test)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 训练集: 预测值 vs 实际值
        axes[0, 0].scatter(y_train, train_pred, alpha=0.5)
        axes[0, 0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--')
        axes[0, 0].set_xlabel('实际值')
        axes[0, 0].set_ylabel('预测值')
        axes[0, 0].set_title('训练集: 预测值 vs 实际值')
        
        # 训练集: 残差图
        train_residuals = y_train - train_pred
        axes[0, 1].scatter(train_pred, train_residuals, alpha=0.5)
        axes[0, 1].axhline(y=0, color='r', linestyle='--')
        axes[0, 1].set_xlabel('预测值')
        axes[0, 1].set_ylabel('残差')
        axes[0, 1].set_title('训练集: 残差图')
        
        # 测试集: 预测值 vs 实际值
        axes[1, 0].scatter(y_test, test_pred, alpha=0.5)
        axes[1, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        axes[1, 0].set_xlabel('实际值')
        axes[1, 0].set_ylabel('预测值')
        axes[1, 0].set_title('测试集: 预测值 vs 实际值')
        
        # 测试集: 残差图
        test_residuals = y_test - test_pred
        axes[1, 1].scatter(test_pred, test_residuals, alpha=0.5)
        axes[1, 1].axhline(y=0, color='r', linestyle='--')
        axes[1, 1].set_xlabel('预测值')
        axes[1, 1].set_ylabel('残差')
        axes[1, 1].set_title('测试集: 残差图')
        
        plt.tight_layout()
        plt.show()

# 修改主函数
def run_segmented_model(data_path=None, test_size=0.2, random_state=42,
                        hidden_dim=256, physics_weight=0.15, epochs=3000, 
                        batch_size=64, lr=0.002, patience=250,
                        strength_threshold=35.0, normalize_data=True):
    """运行分段模型"""
    # 加载数据
    data_loader = DataLoader()
    if data_path:
        data_loader.data_path = data_path
    
    X, y = data_loader.load_data()
    
    # 数据标准化
    if normalize_data:
        from sklearn.preprocessing import RobustScaler
        X_scaler = RobustScaler()
        
        X_scaled = X_scaler.fit_transform(X)
        # 目标只做减均值处理，不缩放方差
        y_mean = np.mean(y)
        y_scaled = y - y_mean
        
        print(f"特征中心: {X_scaler.center_}")
        print(f"特征缩放: {X_scaler.scale_}")
        print(f"目标均值: {y_mean}")
    else:
        X_scaled = X
        y_scaled = y
        X_scaler = None
        y_mean = 0
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled, test_size=test_size, random_state=random_state, 
        shuffle=True
    )
    
    # 转换为PyTorch张量
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.FloatTensor(y_test).reshape(-1, 1)
    
    # 创建分段模型
    model = SegmentedPINN_GEP(
        input_dim=X.shape[1], 
        hidden_dim=hidden_dim,
        strength_threshold=strength_threshold - y_mean  # 减去均值后的阈值
    )
    
    # 设置数据加载器
    model.set_data_loader(data_loader)
    
    # 训练模型
    print("\n=== 训练分段模型 ===")
    model.train_model(X_train_tensor, y_train_tensor, epochs=epochs, 
                     physics_weight=physics_weight, batch_size=batch_size,
                     patience=patience, lr=lr)
    
    # 绘制损失历史
    model.plot_loss_history()
    
    # 反标准化评估数据
    def inverse_transform_y(y_scaled_data):
        return y_scaled_data + y_mean
    
    # 评估模型
    print("\n=== 原始尺度下的评估结果 ===")
    # 训练集评估
    train_pred_scaled = model.predict(X_train_tensor)
    train_pred = inverse_transform_y(train_pred_scaled)
    y_train_orig = inverse_transform_y(y_train)
    
    # 测试集评估
    test_pred_scaled = model.predict(X_test_tensor)
    test_pred = inverse_transform_y(test_pred_scaled)
    y_test_orig = inverse_transform_y(y_test)
    
    # 设置原始尺度下的阈值
    model.strength_threshold = strength_threshold
    
    # 计算评估指标 - 注意这里X参数传的是tensor，y和y_pred是numpy array
    train_metrics = model.evaluate(X_train_tensor, y_train_orig, "训练集")
    test_metrics = model.evaluate(X_test_tensor, y_test_orig, "测试集")
    
    # 绘制预测结果
    plt.figure(figsize=(12, 5))
    
    # 训练集: 预测值 vs 实际值
    plt.subplot(1, 2, 1)
    plt.scatter(y_train_orig, train_metrics['y_pred'], alpha=0.5)
    min_val = min(y_train_orig.min(), train_metrics['y_pred'].min())
    max_val = max(y_train_orig.max(), train_metrics['y_pred'].max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    plt.xlabel('实际值')
    plt.ylabel('预测值')
    plt.title(f'训练集: R² = {train_metrics["R2"]:.4f}')
    
    # 测试集: 预测值 vs 实际值
    plt.subplot(1, 2, 2)
    plt.scatter(y_test_orig, test_metrics['y_pred'], alpha=0.5)
    min_val = min(y_test_orig.min(), test_metrics['y_pred'].min())
    max_val = max(y_test_orig.max(), test_metrics['y_pred'].max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    plt.xlabel('实际值')
    plt.ylabel('预测值')
    plt.title(f'测试集: R² = {test_metrics["R2"]:.4f}')
    
    plt.tight_layout()
    plt.show()
    
    return model, train_metrics, test_metrics, (X_scaler, y_mean)

if __name__ == "__main__":
    # 使用物理信息神经网络和遗传表达式编程方法
    # 加载数据
    data_loader = DataLoader()
    X, y = data_loader.load_data()
    
    # 数据标准化
    from sklearn.preprocessing import RobustScaler
    X_scaler = RobustScaler()
    X_scaled = X_scaler.fit_transform(X)
    
    # 创建训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, shuffle=True
    )
    
    # 转换为PyTorch张量
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.FloatTensor(y_test).reshape(-1, 1)
    
    # 创建和训练PINN_GEP模型
    model = PINN_GEP(input_dim=X.shape[1], hidden_dim=512, low_strength_threshold=35.0)
    model.set_data_loader(data_loader)
    
    # 训练神经网络部分
    print("训练PINN部分...")
    history = model.train_model(
        X_train_tensor, y_train_tensor, 
        epochs=3500,
        lr=0.001, 
        physics_weight=0.15, 
        batch_size=64, 
        patience=250
    )
    
    # 绘制损失历史
    model.plot_loss_history()
    
    # 显示特征重要性，帮助理解哪些变量更重要
    print("\n计算特征重要性...")
    model._calculate_feature_importance(X_train_tensor)
    model.plot_feature_importance()
    
    # 训练GEP部分，利用已计算的特征重要性
    print("\n训练GEP部分...")
    model.run_gep(X_train, y_train)
    
    # 评估模型
    print("\n最终模型评估:")
    # 使用混合预测模式，结合神经网络和GEP
    # 将alpha设为0.6，稍微增加神经网络的权重
    train_metrics = model.evaluate(X_train_tensor, y_train, "训练集", alpha=0.6)
    test_metrics = model.evaluate(X_test_tensor, y_test, "测试集", alpha=0.6)
    
    # 绘制预测结果
    model.plot_results(X_train_tensor, y_train, X_test_tensor, y_test, alpha=0.6)
    
    # 显示最佳GEP表达式
    print("\n最佳GEP表达式:")
    print(model.best_expression)
    
    # 单独评估GEP表达式的性能
    print("\nGEP表达式单独评估:")
    gep_train_pred = model.predict_gep(X_train)
    gep_test_pred = model.predict_gep(X_test)
    
    gep_train_r2 = r2_score(y_train, gep_train_pred)
    gep_test_r2 = r2_score(y_test, gep_test_pred)
    
    print(f"GEP训练集R²: {gep_train_r2:.4f}")
    print(f"GEP测试集R²: {gep_test_r2:.4f}")