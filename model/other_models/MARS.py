import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score
from pyearth import Earth
import optuna

def optimize_mars_with_bayesian(path):
    # 导入数据
    data = pd.read_excel(path)
    x = np.array(data.iloc[:, 3:-1])
    y = np.array(data.iloc[:, -1]).ravel()

    # 划分数据集
    train_X, test_X, train_y, test_y = train_test_split(x, y, test_size=0.2, random_state=42)

    def objective(trial):
        # 定义 MARS 模型的参数空间
        max_degree = trial.suggest_int('max_degree', 1, 10)
        penalty = trial.suggest_float('penalty', 0.0, 1.0)
        minspan_alpha = trial.suggest_float('minspan_alpha', 0.0, 1.0)

        # 创建 MARS 模型
        model = Earth(max_degree=max_degree, penalty=penalty, minspan_alpha=minspan_alpha)

        # 训练模型
        model.fit(train_X, train_y)

        # 预测
        y_pred = model.predict(test_X)

        # 计算 RMSE
        rmse = np.sqrt(mean_squared_error(test_y, y_pred))
        return rmse

    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=50)

    print("Best trial:")
    trial = study.best_trial
    print(f"  Value: {trial.value}")
    print("  Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")

    # 使用最佳参数训练模型
    best_params = trial.params
    model = Earth(max_degree=best_params['max_degree'], penalty=best_params['penalty'], minspan_alpha=best_params['minspan_alpha'])
    model.fit(train_X, train_y)

    # 使用最佳模型进行预测
    y_pred_test = model.predict(test_X)
    y_pred_train = model.predict(train_X)

    # 定义一个函数计算和打印性能指标
    def print_performance_metrics(y_true, y_pred, dataset_type="Test"):
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r_squared = r2_score(y_true, y_pred)
        mpe = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100
        evs = explained_variance_score(y_true, y_pred)

        print(f"{dataset_type} Set Performance:")
        print(f"均方误差（MSE）: {mse}")
        print(f"均方根误差（RMSE）: {rmse}")
        print(f"平均绝对误差（MAE）: {mae}")
        print(f"R方（R^2）: {r_squared}")
        print(f"平均绝对百分比误差（MPE）: {mpe}")
        print(f"解释方差得分（EVS）: {evs}")

        return mse, rmse, mae, r_squared, mpe, evs

    # 打印测试集和训练集上的性能指标
    print('训练集指标')
    train_metrics = print_performance_metrics(train_y, y_pred_train, "Train")
    print('测试集指标')
    test_metrics = print_performance_metrics(test_y, y_pred_test, "Test")

# 示例调用
optimize_mars_with_bayesian("C:\Marvin's project\固化土\datasets\最终处理0415-Automl.xlsx")