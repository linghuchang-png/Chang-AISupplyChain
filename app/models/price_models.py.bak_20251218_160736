#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
价格预测模型模块

实现各种价格预测算法，包括线性回归、随机森林、XGBoost等。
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


def train_price_model(X_train, y_train, model_type="线性回归", params=None, tune=False):
    """
    训练价格预测模型
    
    参数:
        X_train: pandas.DataFrame, 训练特征
        y_train: pandas.Series, 训练目标变量（价格）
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
        logger.info(f"开始训练价格预测模型，模型类型: {model_type}")
        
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
        logger.exception(f"训练价格预测模型时出错: {str(e)}")
        # 出错时使用简单线性回归作为后备
        logger.warning("使用线性回归模型作为后备选择")
        model = LinearRegression()
        model.fit(X_train, y_train)
        return model


def predict_prices(model, X):
    """
    使用训练好的模型预测价格
    
    参数:
        model: 训练好的模型
        X: pandas.DataFrame, 预测特征
        
    返回:
        numpy.array: 预测价格
    """
    try:
        # 检查是否是ARIMA模型
        if hasattr(model, 'forecast'):  # ARIMA模型有forecast方法
            # 预测未来n_periods个值
            n_periods = len(X) if hasattr(X, '__len__') else 1
            predictions = model.forecast(steps=n_periods)
            return predictions
        else:
            # 使用常规模型预测
            predictions = model.predict(X)
            return predictions
        
    except Exception as e:
        logger.exception(f"预测价格时出错: {str(e)}")
        # 出错时返回零预测
        return np.zeros(len(X))


def optimize_price_decision(price_predictions, delivery_predictions, demand_curve, inventory_levels, constraints=None):
    """
    使用优化算法优化价格决策
    
    参数:
        price_predictions: numpy.array, 价格预测
        delivery_predictions: numpy.array, 交货期预测
        demand_curve: function, 需求曲线函数
        inventory_levels: numpy.array, 库存水平
        constraints: dict, 约束条件
        
    返回:
        optimal_prices: numpy.array, 最优价格
        expected_profit: float, 预期利润
    """
    try:
        # 导入OR-Tools求解器
        from ortools.linear_solver import pywraplp
        
        # 创建求解器
        solver = pywraplp.Solver.CreateSolver('GLOP')
        
        if not solver:
            logger.error("无法创建求解器")
            return price_predictions, 0
            
        # 获取预测周期数
        n_periods = len(price_predictions)
        
        # 设置默认约束
        if constraints is None:
            constraints = {
                'min_price': np.min(price_predictions) * 0.8,
                'max_price': np.max(price_predictions) * 1.2,
                'max_price_change': np.mean(price_predictions) * 0.1,  # 每期最大价格变动
                'min_inventory': 100  # 最小库存
            }
        
        # 创建决策变量：每期的价格
        prices = {}
        for t in range(n_periods):
            prices[t] = solver.NumVar(
                constraints['min_price'],
                constraints['max_price'],
                f'price_{t}'
            )
        
        # 创建辅助变量：每期的需求
        demand = {}
        for t in range(n_periods):
            # 需求上限（可调整）
            max_demand = 1000
            demand[t] = solver.NumVar(0, max_demand, f'demand_{t}')
        
        # 创建辅助变量：每期的库存
        inventory = {}
        for t in range(n_periods):
            max_inventory = 10000  # 库存上限
            inventory[t] = solver.NumVar(0, max_inventory, f'inventory_{t}')
            
        # 设置约束
        
        # 1. 库存平衡约束
        for t in range(1, n_periods):
            solver.Add(
                inventory[t] == inventory[t-1] + (inventory_levels[t] if t < len(inventory_levels) else 0) - demand[t-1]
            )
        
        # 初始库存
        solver.Add(inventory[0] == inventory_levels[0] if len(inventory_levels) > 0 else 500)
        
        # 2. 最小库存约束
        for t in range(n_periods):
            solver.Add(inventory[t] >= constraints['min_inventory'])
        
        # 3. 价格变动限制
        for t in range(1, n_periods):
            solver.Add(prices[t] - prices[t-1] <= constraints['max_price_change'])
            solver.Add(prices[t-1] - prices[t] <= constraints['max_price_change'])
            
        # 4. 需求约束 (简化的线性需求函数)
        # 假设需求与价格成反比，与交货期成反比
        base_price = np.mean(price_predictions)
        base_demand = 500  # 基准需求
        price_elasticity = -0.7  # 价格弹性
        delivery_elasticity = -0.3  # 交货期弹性
        
        for t in range(n_periods):
            # 价格影响因子
            price_factor = (prices[t] / base_price) ** price_elasticity
            
            # 交货期影响因子 (交货期越长，需求越少)
            delivery_factor = 1.0
            if t < len(delivery_predictions):
                delivery_time = delivery_predictions[t]
                avg_delivery = np.mean(delivery_predictions)
                delivery_factor = (delivery_time / avg_delivery) ** delivery_elasticity
            
            # 需求公式: 基准需求 * 价格因子 * 交货期因子
            solver.Add(demand[t] == base_demand * price_factor * delivery_factor)
        
        # 设置优化目标：最大化总利润 (收入 - 成本)
        objective = solver.Objective()
        
        # 假设成本是价格的70%
        cost_ratio = 0.7
        
        for t in range(n_periods):
            # 收入 = 价格 * 需求
            revenue = prices[t] * demand[t]
            
            # 成本 = 价格 * 成本比例 * 需求
            cost = prices[t] * cost_ratio * demand[t]
            
            # 利润 = 收入 - 成本
            profit = revenue - cost
            
            # 添加到优化目标
            objective.SetCoefficient(prices[t], demand[t] * (1 - cost_ratio))
            objective.SetCoefficient(demand[t], prices[t] * (1 - cost_ratio))
        
        objective.SetMaximization()
        
        # 求解模型
        status = solver.Solve()
        
        if status == pywraplp.Solver.OPTIMAL:
            # 提取最优解
            optimal_prices = np.array([prices[t].solution_value() for t in range(n_periods)])
            optimal_demand = np.array([demand[t].solution_value() for t in range(n_periods)])
            
            # 计算预期利润
            expected_profit = np.sum(optimal_prices * optimal_demand * (1 - cost_ratio))
            
            logger.info(f"优化成功: 总预期利润 = {expected_profit:.2f}")
            return optimal_prices, expected_profit
        else:
            logger.warning(f"优化失败: 状态码 = {status}")
            return price_predictions, 0
        
    except Exception as e:
        logger.exception(f"优化价格决策时出错: {str(e)}")
        return price_predictions, 0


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
    
    # 转换为DataFrame和Series
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    y_series = pd.Series(y, name='price')
    
    # 分割训练集和测试集
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X_df, y_series, test_size=0.2, random_state=42)
    
    # 测试各种模型
    for model_type in ["线性回归", "随机森林", "XGBoost", "岭回归", "Lasso回归", "弹性网络", "梯度提升"]:
        print(f"\n测试 {model_type} 模型:")
        model = train_price_model(X_train, y_train, model_type=model_type)
        
        # 预测并评估
        y_pred = predict_prices(model, X_test)
        
        metrics = evaluate_model(y_test, y_pred)
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
            
    # 测试价格优化
    print("\n测试价格优化:")
    price_predictions = np.linspace(100, 120, 5)  # 预测的价格
    delivery_predictions = np.ones(5) * 30  # 预测的交货期
    inventory_levels = np.ones(5) * 500  # 当前库存水平
    
    # 进行优化
    try:
        optimal_prices, expected_profit = optimize_price_decision(
            price_predictions, delivery_predictions, None, inventory_levels
        )
        
        print(f"原始价格预测: {price_predictions}")
        print(f"优化后价格: {optimal_prices}")
        print(f"预期利润: {expected_profit:.2f}")
    except Exception as e:
        print(f"优化失败: {str(e)}")