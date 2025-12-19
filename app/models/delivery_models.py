#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
交货期预测模型模块

实现各种交货期预测算法，包括线性回归、随机森林、XGBoost等。
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
import xgboost as xgb
from statsmodels.tsa.arima.model import ARIMA
import logging

from .model_utils import tune_hyperparameters, evaluate_model

# 获取日志记录器
logger = logging.getLogger(__name__)


def train_delivery_model(X_train, y_train, model_type="线性回归", params=None, tune=False):
    """
    训练交货期预测模型
    
    参数:
        X_train: pandas.DataFrame, 训练特征
        y_train: pandas.Series, 训练目标变量（交货期）
        model_type: str, 模型类型
            - "线性回归"
            - "随机森林"
            - "XGBoost"
            - "支持向量机"
            - "神经网络"
            - "ARIMA"
            - "岭回归"
            - "Lasso回归"
            - "弹性网络"
            - "梯度提升"
        params: dict, 模型参数，如果为None则使用默认参数
        tune: bool, 是否进行超参数调优
        
    返回:
        训练好的模型
    """
    try:
        logger.info(f"开始训练交货期预测模型，模型类型: {model_type}")
        
        # 如果params为None，初始化为空字典
        if params is None:
            params = {}
        
        # 选择模型类型
        if model_type == "线性回归":
            model = LinearRegression(**params)
            logger.info("使用线性回归模型")
            
        elif model_type == "随机森林":
            # 默认参数
            default_params = {
                'n_estimators': 100,
                'max_depth': None,
                'random_state': 42
            }
            # 更新参数
            default_params.update({k: v for k, v in params.items() if v is not None})
            
            model = RandomForestRegressor(**default_params)
            logger.info(f"使用随机森林模型，参数: {default_params}")
            
            # 如果需要调优
            if tune:
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [None, 10, 20, 30],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
                model, best_params = tune_hyperparameters(
                    model, param_grid, X_train, y_train
                )
                logger.info(f"随机森林超参数调优完成，最佳参数: {best_params}")
        
        elif model_type == "XGBoost":
            # 默认参数
            default_params = {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 6,
                'random_state': 42
            }
            # 更新参数
            default_params.update({k: v for k, v in params.items() if v is not None})
            
            model = xgb.XGBRegressor(**default_params)
            logger.info(f"使用XGBoost模型，参数: {default_params}")
            
            # 如果需要调优
            if tune:
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.05, 0.1, 0.2],
                    'max_depth': [3, 6, 9],
                    'subsample': [0.7, 0.8, 0.9, 1.0],
                    'colsample_bytree': [0.7, 0.8, 0.9, 1.0]
                }
                model, best_params = tune_hyperparameters(
                    model, param_grid, X_train, y_train
                )
                logger.info(f"XGBoost超参数调优完成，最佳参数: {best_params}")
        
        elif model_type == "支持向量机":
            # 默认参数
            default_params = {
                'kernel': 'rbf',
                'C': 1.0,
                'epsilon': 0.1
            }
            # 更新参数
            default_params.update({k: v for k, v in params.items() if v is not None})
            
            model = SVR(**default_params)
            logger.info(f"使用支持向量机模型，参数: {default_params}")
            
            # 如果需要调优且数据量不太大
            if tune and len(X_train) <= 10000:  # SVR在大数据集上调优很慢
                param_grid = {
                    'kernel': ['linear', 'rbf', 'poly'],
                    'C': [0.1, 1, 10],
                    'epsilon': [0.01, 0.1, 0.5]
                }
                model, best_params = tune_hyperparameters(
                    model, param_grid, X_train, y_train
                )
                logger.info(f"支持向量机超参数调优完成，最佳参数: {best_params}")
        
        elif model_type == "神经网络":
            # 默认参数
            default_params = {
                'hidden_layer_sizes': (100,),
                'activation': 'relu',
                'solver': 'adam',
                'alpha': 0.0001,
                'max_iter': 200,
                'random_state': 42
            }
            # 更新参数
            default_params.update({k: v for k, v in params.items() if v is not None})
            
            model = MLPRegressor(**default_params)
            logger.info(f"使用神经网络模型，参数: {default_params}")
            
            # 如果需要调优
            if tune:
                param_grid = {
                    'hidden_layer_sizes': [(50,), (100,), (100, 50)],
                    'activation': ['relu', 'tanh'],
                    'alpha': [0.0001, 0.001, 0.01],
                    'learning_rate_init': [0.001, 0.01]
                }
                model, best_params = tune_hyperparameters(
                    model, param_grid, X_train, y_train
                )
                logger.info(f"神经网络超参数调优完成，最佳参数: {best_params}")
        
        elif model_type == "ARIMA":
            # ARIMA模型需要时间序列数据，不适用普通的X_train, y_train格式
            # 这里提供一个简单的实现，实际使用时可能需要根据具体情况调整
            try:
                # 假设y_train是带索引的时间序列
                if not isinstance(y_train, pd.Series):
                    y_train = pd.Series(y_train)
                
                # 默认参数
                p = params.get('p', 1)  # AR阶数
                d = params.get('d', 1)  # 差分阶数
                q = params.get('q', 1)  # MA阶数
                
                model = ARIMA(y_train, order=(p, d, q))
                model = model.fit()
                logger.info(f"使用ARIMA({p},{d},{q})模型")
                
                return model
            except Exception as e:
                logger.error(f"ARIMA模型训练失败: {str(e)}")
                logger.info("回退至线性回归模型")
                model = LinearRegression()
        
        elif model_type == "岭回归":
            # 默认参数
            default_params = {
                'alpha': 1.0
            }
            # 更新参数
            default_params.update({k: v for k, v in params.items() if v is not None})
            
            model = Ridge(**default_params)
            logger.info(f"使用岭回归模型，参数: {default_params}")
            
            # 如果需要调优
            if tune:
                param_grid = {
                    'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]
                }
                model, best_params = tune_hyperparameters(
                    model, param_grid, X_train, y_train
                )
                logger.info(f"岭回归超参数调优完成，最佳参数: {best_params}")
        
        elif model_type == "Lasso回归":
            # 默认参数
            default_params = {
                'alpha': 1.0
            }
            # 更新参数
            default_params.update({k: v for k, v in params.items() if v is not None})
            
            model = Lasso(**default_params)
            logger.info(f"使用Lasso回归模型，参数: {default_params}")
            
            # 如果需要调优
            if tune:
                param_grid = {
                    'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]
                }
                model, best_params = tune_hyperparameters(
                    model, param_grid, X_train, y_train
                )
                logger.info(f"Lasso回归超参数调优完成，最佳参数: {best_params}")
        
        elif model_type == "弹性网络":
            # 默认参数
            default_params = {
                'alpha': 1.0,
                'l1_ratio': 0.5
            }
            # 更新参数
            default_params.update({k: v for k, v in params.items() if v is not None})
            
            model = ElasticNet(**default_params)
            logger.info(f"使用弹性网络模型，参数: {default_params}")
            
            # 如果需要调优
            if tune:
                param_grid = {
                    'alpha': [0.01, 0.1, 1.0, 10.0],
                    'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
                }
                model, best_params = tune_hyperparameters(
                    model, param_grid, X_train, y_train
                )
                logger.info(f"弹性网络超参数调优完成，最佳参数: {best_params}")
        
        elif model_type == "梯度提升":
            # 默认参数
            default_params = {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 3,
                'random_state': 42
            }
            # 更新参数
            default_params.update({k: v for k, v in params.items() if v is not None})
            
            model = GradientBoostingRegressor(**default_params)
            logger.info(f"使用梯度提升模型，参数: {default_params}")
            
            # 如果需要调优
            if tune:
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.05, 0.1, 0.2],
                    'max_depth': [3, 5, 7],
                    'min_samples_split': [2, 5, 10]
                }
                model, best_params = tune_hyperparameters(
                    model, param_grid, X_train, y_train
                )
                logger.info(f"梯度提升超参数调优完成，最佳参数: {best_params}")
        
        else:
            logger.warning(f"未知的模型类型: {model_type}，使用线性回归代替")
            model = LinearRegression()
        
        # 训练模型（除了ARIMA，它在上面已经训练了）
        if model_type != "ARIMA":
            logger.info("开始训练模型...")
            model.fit(X_train, y_train)
            logger.info("模型训练完成")
        
        return model
        
    except Exception as e:
        logger.exception(f"训练交货期预测模型时出错: {str(e)}")
        # 出错时使用简单线性回归作为后备
        logger.warning("使用线性回归模型作为后备选择")
        model = LinearRegression()
        model.fit(X_train, y_train)
        return model


def predict_delivery(model, X):
    """
    使用训练好的模型预测交货期
    
    参数:
        model: 训练好的模型
        X: pandas.DataFrame, 预测特征
        
    返回:
        numpy.array: 预测的交货期
    """
    try:
        # 检查是否是ARIMA模型
        if hasattr(model, 'forecast'):  # ARIMA模型有forecast方法
            # 预测未来n_periods个值
            n_periods = len(X) if hasattr(X, '__len__') else 1
            predictions = model.forecast(steps=n_periods)
            
            # 交货期应该是正整数，向上取整
            predictions = np.ceil(predictions).astype(int)
            # 确保所有预测值至少为1
            predictions = np.maximum(predictions, 1)
            
            return predictions
        else:
            # 使用常规模型预测
            predictions = model.predict(X)
            
            # 交货期应该是正整数，向上取整
            predictions = np.ceil(predictions).astype(int)
            # 确保所有预测值至少为1
            predictions = np.maximum(predictions, 1)
            
            return predictions
        
    except Exception as e:
        logger.exception(f"预测交货期时出错: {str(e)}")
        # 出错时返回默认交货期（30天）
        return np.ones(len(X), dtype=int) * 30


def optimize_delivery_schedule(delivery_predictions, inventory_levels, production_capacity, order_priority, constraints=None):
    """
    使用优化算法优化交货期安排
    
    参数:
        delivery_predictions: numpy.array, 交货期预测
        inventory_levels: numpy.array, 库存水平
        production_capacity: numpy.array, 生产能力
        order_priority: numpy.array, 订单优先级
        constraints: dict, 约束条件
        
    返回:
        optimal_schedule: numpy.array, 最优交货期安排
        schedule_metrics: dict, 排程指标
    """
    try:
        # 导入OR-Tools求解器
        from ortools.linear_solver import pywraplp
        
        # 创建求解器
        solver = pywraplp.Solver.CreateSolver('GLOP')
        
        if not solver:
            logger.error("无法创建求解器")
            return delivery_predictions, {}
            
        # 获取预测周期数
        n_periods = len(delivery_predictions)
        n_orders = len(order_priority) if isinstance(order_priority, (list, np.ndarray)) else n_periods
        
        # 设置默认约束
        if constraints is None:
            constraints = {
                'min_delivery': 1,  # 最小交货期
                'max_delivery': max(60, np.max(delivery_predictions) * 1.5),  # 最大交货期
                'max_deviation': 10,  # 与预测的最大偏差
                'min_inventory': 50  # 最小库存
            }
        
        # 创建决策变量：每个订单的交货期
        delivery_schedule = {}
        for i in range(n_orders):
            delivery_schedule[i] = solver.NumVar(
                constraints['min_delivery'],
                constraints['max_delivery'],
                f'delivery_{i}'
            )
        
        # 创建辅助变量：每期的生产量
        production = {}
        for t in range(n_periods):
            # 生产量上限为当期生产能力
            prod_capacity = production_capacity[t] if isinstance(production_capacity, (list, np.ndarray)) and t < len(production_capacity) else 100
            production[t] = solver.NumVar(0, prod_capacity, f'production_{t}')
        
        # 创建辅助变量：每期的库存
        inventory = {}
        for t in range(n_periods):
            max_inventory = 10000  # 库存上限
            inventory[t] = solver.NumVar(0, max_inventory, f'inventory_{t}')
            
        # 创建辅助变量：交货期与预测的偏差（绝对值）
        deviations = {}
        for i in range(min(n_orders, len(delivery_predictions))):
            deviations[i] = solver.NumVar(0, constraints['max_deviation'], f'deviation_{i}')
            # 设置偏差约束
            solver.Add(delivery_schedule[i] - delivery_predictions[i] <= deviations[i])
            solver.Add(delivery_predictions[i] - delivery_schedule[i] <= deviations[i])
        
        # 设置约束
        
        # 1. 库存平衡约束
        for t in range(1, n_periods):
            # 库存平衡：上期库存 + 本期生产 - 本期发货 = 本期库存
            # 简化处理：假设每期有固定需求
            period_demand = 50  # 每期固定需求
            solver.Add(
                inventory[t] == inventory[t-1] + production[t] - period_demand
            )
        
        # 初始库存
        initial_inventory = inventory_levels[0] if isinstance(inventory_levels, (list, np.ndarray)) and len(inventory_levels) > 0 else 500
        solver.Add(inventory[0] == initial_inventory + production[0] - 50)  # 第一期的需求也假设为50
        
        # 2. 最小库存约束
        for t in range(n_periods):
            solver.Add(inventory[t] >= constraints['min_inventory'])
        
        # 3. 交货期约束：更高优先级的订单应该有更短的交货期
        # 按优先级高低排序的订单索引
        prioritized_indices = np.argsort(-np.array(order_priority)) if isinstance(order_priority, (list, np.ndarray)) else np.arange(n_orders)
        
        for i in range(len(prioritized_indices) - 1):
            high_priority_idx = prioritized_indices[i]
            low_priority_idx = prioritized_indices[i+1]
            # 高优先级订单的交货期应小于等于低优先级订单
            if high_priority_idx < n_orders and low_priority_idx < n_orders:
                solver.Add(delivery_schedule[high_priority_idx] <= delivery_schedule[low_priority_idx])
        
        # 设置优化目标：最小化交货期偏差和均衡生产负荷
        objective = solver.Objective()
        
        # 最小化交货期偏差
        for i in range(min(n_orders, len(delivery_predictions))):
            weight = order_priority[i] if isinstance(order_priority, (list, np.ndarray)) and i < len(order_priority) else 1
            objective.SetCoefficient(deviations[i], weight * 10)  # 偏差权重随优先级增加
            
        # 均衡生产负荷（最小化相邻期生产量差异）
        for t in range(n_periods - 1):
            # 创建辅助变量表示生产偏差
            prod_diff = solver.NumVar(0, 1000, f'prod_diff_{t}')
            solver.Add(production[t] - production[t+1] <= prod_diff)
            solver.Add(production[t+1] - production[t] <= prod_diff)
            
            objective.SetCoefficient(prod_diff, 5)  # 生产平衡权重
        
        # 最小化总交货期（加速整体交付）
        for i in range(n_orders):
            objective.SetCoefficient(delivery_schedule[i], 1)
        
        objective.SetMinimization()
        
        # 求解模型
        status = solver.Solve()
        
        if status == pywraplp.Solver.OPTIMAL:
            # 提取最优解
            optimal_delivery = np.array([delivery_schedule[i].solution_value() for i in range(n_orders)])
            
            # 将交货期四舍五入为整数
            optimal_delivery = np.round(optimal_delivery).astype(int)
            
            # 计算调度指标
            avg_delivery = np.mean(optimal_delivery)
            max_delivery = np.max(optimal_delivery)
            mean_absolute_deviation = np.mean(
                np.abs(optimal_delivery[:min(n_orders, len(delivery_predictions))] - 
                       delivery_predictions[:min(n_orders, len(delivery_predictions))])
            )
            
            # 计算生产平衡度
            optimal_production = np.array([production[t].solution_value() for t in range(n_periods)])
            production_stability = np.std(optimal_production) / np.mean(optimal_production) if np.mean(optimal_production) > 0 else 0
            
            schedule_metrics = {
                '平均交货期': avg_delivery,
                '最大交货期': max_delivery,
                '平均绝对偏差': mean_absolute_deviation,
                '生产稳定性': production_stability
            }
            
            logger.info(f"优化成功: 平均交货期 = {avg_delivery:.2f}, 平均偏差 = {mean_absolute_deviation:.2f}")
            return optimal_delivery, schedule_metrics
        else:
            logger.warning(f"优化失败: 状态码 = {status}")
            return delivery_predictions, {}
        
    except Exception as e:
        logger.exception(f"优化交货期安排时出错: {str(e)}")
        return delivery_predictions, {}


if __name__ == "__main__":
    # 测试函数
    import numpy as np
    from sklearn.datasets import make_regression
    
    # 设置日志格式
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 生成测试数据
    X, y = make_regression(n_samples=1000, n_features=10, random_state=42)
    # 确保交货期为正值
    y = np.abs(y) + 10
    
    # 转换为DataFrame和Series
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    y_series = pd.Series(y, name='delivery_time')
    
    # 分割训练集和测试集
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X_df, y_series, test_size=0.2, random_state=42)
    
    # 测试各种模型
    for model_type in ["线性回归", "随机森林", "XGBoost", "岭回归", "Lasso回归", "梯度提升"]:
        print(f"\n测试 {model_type} 模型:")
        model = train_delivery_model(X_train, y_train, model_type=model_type)
        
        # 预测并评估
        y_pred = predict_delivery(model, X_test)
        
        metrics = evaluate_model(y_test, y_pred)
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
            
    # 测试交货期优化
    print("\n测试交货期优化:")
    delivery_predictions = np.array([30, 35, 25, 40, 30])  # 预测的交货期
    inventory_levels = np.array([500, 450, 400, 500, 550])  # 当前库存水平
    production_capacity = np.array([100, 120, 110, 90, 100])  # 生产能力
    order_priority = np.array([3, 1, 5, 2, 4])  # 订单优先级（越高越优先）
    
    # 进行优化
    try:
        optimal_schedule, metrics = optimize_delivery_schedule(
            delivery_predictions, inventory_levels, production_capacity, order_priority
        )
        
        print(f"原始交货期预测: {delivery_predictions}")
        print(f"优化后交货期: {optimal_schedule}")
        print(f"调度指标: {metrics}")
    except Exception as e:
        print(f"优化失败: {str(e)}")