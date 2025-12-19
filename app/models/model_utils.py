#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
模型工具模块

提供模型训练、评估和数据分割等通用功能。
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging
from joblib import dump, load
import os

# 获取日志记录器
logger = logging.getLogger(__name__)


def split_data(X, y_price, y_delivery, test_size=0.2, random_state=42, time_series=False, date_col=None):
    """
    将数据分割为训练集和测试集
    
    参数:
        X: pandas.DataFrame, 特征数据
        y_price: pandas.Series, 价格目标变量
        y_delivery: pandas.Series, 交货期目标变量
        test_size: float, 测试集比例
        random_state: int, 随机种子
        time_series: bool, 是否使用时间序列分割
        date_col: str, 日期列名称，用于时间序列分割排序
        
    返回:
        训练集和测试集: X_train, X_test, y_price_train, y_price_test, y_delivery_train, y_delivery_test
    """
    try:
        if time_series and date_col is not None and date_col in X.columns:
            # 时间序列分割
            logger.info("使用时间序列分割方法")
            
            # 确保按日期排序
            if not pd.api.types.is_datetime64_dtype(X[date_col]):
                X[date_col] = pd.to_datetime(X[date_col])
            
            # 排序数据
            sorted_indices = X[date_col].sort_values().index
            X_sorted = X.loc[sorted_indices]
            y_price_sorted = y_price.loc[sorted_indices]
            y_delivery_sorted = y_delivery.loc[sorted_indices]
            
            # 计算分割点
            split_idx = int(len(X) * (1 - test_size))
            
            # 分割数据
            X_train = X_sorted.iloc[:split_idx].copy()
            X_test = X_sorted.iloc[split_idx:].copy()
            y_price_train = y_price_sorted.iloc[:split_idx].copy()
            y_price_test = y_price_sorted.iloc[split_idx:].copy()
            y_delivery_train = y_delivery_sorted.iloc[:split_idx].copy()
            y_delivery_test = y_delivery_sorted.iloc[split_idx:].copy()
            
            # 删除日期列（如果不是特征）
            #if date_col in X_train.columns:
            #    X_train = X_train.drop(columns=[date_col])
            #    X_test = X_test.drop(columns=[date_col])
        else:
            # 随机分割
            logger.info(f"使用随机分割方法，测试集比例: {test_size}")
            X_train, X_test, y_price_train, y_price_test, y_delivery_train, y_delivery_test = train_test_split(
                X, y_price, y_delivery, test_size=test_size, random_state=random_state
            )
        
        logger.info(f"数据分割完成。训练集: {X_train.shape[0]} 样本, 测试集: {X_test.shape[0]} 样本")
        return X_train, X_test, y_price_train, y_price_test, y_delivery_train, y_delivery_test
        
    except Exception as e:
        logger.exception(f"数据分割出错: {str(e)}")
        raise


def evaluate_model(y_true, y_pred):
    """
    评估模型性能
    
    参数:
        y_true: pandas.Series或numpy.array, 真实值
        y_pred: pandas.Series或numpy.array, 预测值
        
    返回:
        metrics: dict, 包含各评估指标
    """
    try:
        metrics = {}
        
        # 均方根误差 (RMSE)
        metrics['RMSE'] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        
        # 平均绝对误差 (MAE)
        metrics['MAE'] = float(mean_absolute_error(y_true, y_pred))
        
        # 决定系数 (R²)
        metrics['R²'] = float(r2_score(y_true, y_pred))
        
        # 平均绝对百分比误差 (MAPE)
        # 避免除以零，将零值替换为极小值
        y_true_safe = np.where(np.array(y_true) == 0, 1e-10, np.array(y_true))
        mape = np.mean(np.abs((np.array(y_true) - np.array(y_pred)) / y_true_safe)) * 100
        metrics['MAPE'] = float(mape)
        
        # 偏差（平均误差）
        bias = np.mean(np.array(y_pred) - np.array(y_true))
        metrics['Bias'] = float(bias)
        
        logger.info(f"模型评估指标: RMSE={metrics['RMSE']:.4f}, MAE={metrics['MAE']:.4f}, R²={metrics['R²']:.4f}")
        
        return metrics
        
    except Exception as e:
        logger.exception(f"模型评估出错: {str(e)}")
        # 出错时返回基本指标
        return {
            'RMSE': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'MAE': float(mean_absolute_error(y_true, y_pred)),
            'R²': float(r2_score(y_true, y_pred))
        }


def tune_hyperparameters(model, param_grid, X_train, y_train, cv=5, method='grid', scoring='neg_mean_squared_error', n_iter=10):
    """
    超参数调优
    
    参数:
        model: 待调优的模型
        param_grid: dict, 参数网格
        X_train: pandas.DataFrame, 训练特征
        y_train: pandas.Series, 训练目标变量
        cv: int, 交叉验证折数
        method: str, 调优方法 ('grid'或'random')
        scoring: str, 评分指标
        n_iter: int, 随机搜索迭代次数
        
    返回:
        best_model: 调优后的最佳模型
        best_params: dict, 最佳参数
    """
    try:
        # 如果数据较大，调整CV折数
        if len(X_train) > 10000:
            cv = min(cv, 3)
            logger.info(f"由于数据量较大，调整交叉验证折数为 {cv}")
        
        logger.info(f"开始超参数调优，方法: {method}, 评分指标: {scoring}")
        
        # 根据方法选择不同的调优器
        if method.lower() == 'random':
            # 随机搜索
            search = RandomizedSearchCV(
                model, param_grid, n_iter=n_iter,
                cv=cv, scoring=scoring, 
                n_jobs=-1, verbose=1, random_state=42
            )
        else:
            # 网格搜索
            search = GridSearchCV(
                model, param_grid, 
                cv=cv, scoring=scoring,
                n_jobs=-1, verbose=1
            )
        
        # 执行搜索
        search.fit(X_train, y_train)
        
        logger.info(f"超参数调优完成。最佳参数: {search.best_params_}")
        logger.info(f"最佳得分: {search.best_score_:.4f}")
        
        return search.best_estimator_, search.best_params_
        
    except Exception as e:
        logger.exception(f"超参数调优出错: {str(e)}")
        logger.warning("使用原始模型继续")
        # 出错时返回原始模型
        model.fit(X_train, y_train)
        return model, {}


def time_series_cross_validation(model, X, y, date_col, n_splits=5):
    """
    时间序列交叉验证
    
    参数:
        model: 待评估的模型
        X: pandas.DataFrame, 特征数据
        y: pandas.Series, 目标变量
        date_col: str, 日期列名称
        n_splits: int, 分割数
        
    返回:
        scores: list, 各折评分
        avg_score: float, 平均评分
    """
    try:
        # 确保按日期排序
        if not pd.api.types.is_datetime64_dtype(X[date_col]):
            X[date_col] = pd.to_datetime(X[date_col])
        
        # 按日期排序
        sorted_indices = X[date_col].sort_values().index
        X_sorted = X.loc[sorted_indices].drop(columns=[date_col])
        y_sorted = y.loc[sorted_indices]
        
        # 创建时间序列分割器
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        # 存储各折评分
        scores = []
        
        for i, (train_idx, test_idx) in enumerate(tscv.split(X_sorted)):
            X_train, X_test = X_sorted.iloc[train_idx], X_sorted.iloc[test_idx]
            y_train, y_test = y_sorted.iloc[train_idx], y_sorted.iloc[test_idx]
            
            # 训练模型
            model.fit(X_train, y_train)
            
            # 预测并评估
            y_pred = model.predict(X_test)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            scores.append(rmse)
            
            logger.info(f"折 {i+1}/{n_splits}: RMSE = {rmse:.4f}")
        
        avg_score = np.mean(scores)
        logger.info(f"平均RMSE: {avg_score:.4f}")
        
        return scores, avg_score
        
    except Exception as e:
        logger.exception(f"时间序列交叉验证出错: {str(e)}")
        return [], 0


def save_model(model, filepath):
    """
    保存模型
    
    参数:
        model: 训练好的模型
        filepath: str, 保存路径
    
    返回:
        bool: 保存是否成功
    """
    try:
        # 确保目录存在
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        
        # 保存模型
        dump(model, filepath)
        logger.info(f"模型已保存到: {filepath}")
        return True
        
    except Exception as e:
        logger.exception(f"保存模型出错: {str(e)}")
        return False


def load_model(filepath):
    """
    加载模型
    
    参数:
        filepath: str, 模型文件路径
    
    返回:
        加载的模型，如果加载失败返回None
    """
    try:
        # 检查文件是否存在
        if not os.path.exists(filepath):
            logger.error(f"模型文件不存在: {filepath}")
            return None
        
        # 加载模型
        model = load(filepath)
        logger.info(f"模型已从 {filepath} 加载")
        return model
        
    except Exception as e:
        logger.exception(f"加载模型出错: {str(e)}")
        return None


# 添加封装类
class ModelTrainer:
    """
    模型训练器类
    
    封装了模型训练、超参数调优、模型保存和加载等功能
    """
    
    def __init__(self):
        """初始化模型训练器"""
        logger.info("初始化模型训练器")
    
    def split_data(self, X, y_price, y_delivery, test_size=0.2, random_state=42, time_series=False, date_col=None):
        """
        将数据分割为训练集和测试集
        
        参数:
            X: pandas.DataFrame, 特征数据
            y_price: pandas.Series, 价格目标变量
            y_delivery: pandas.Series, 交货期目标变量
            test_size: float, 测试集比例
            random_state: int, 随机种子
            time_series: bool, 是否使用时间序列分割
            date_col: str, 日期列名称，用于时间序列分割排序
            
        返回:
            训练集和测试集: X_train, X_test, y_price_train, y_price_test, y_delivery_train, y_delivery_test
        """
        return split_data(X, y_price, y_delivery, test_size, random_state, time_series, date_col)
    
    def tune_hyperparameters(self, model, param_grid, X_train, y_train, cv=5, method='grid', scoring='neg_mean_squared_error', n_iter=10):
        """
        超参数调优
        
        参数:
            model: 待调优的模型
            param_grid: dict, 参数网格
            X_train: pandas.DataFrame, 训练特征
            y_train: pandas.Series, 训练目标变量
            cv: int, 交叉验证折数
            method: str, 调优方法 ('grid'或'random')
            scoring: str, 评分指标
            n_iter: int, 随机搜索迭代次数
            
        返回:
            best_model: 调优后的最佳模型
            best_params: dict, 最佳参数
        """
        return tune_hyperparameters(model, param_grid, X_train, y_train, cv, method, scoring, n_iter)
    
    def train_model(self, model, X_train, y_train):
        """
        训练模型
        
        参数:
            model: 待训练的模型
            X_train: pandas.DataFrame, 训练特征
            y_train: pandas.Series, 训练目标变量
            
        返回:
            训练好的模型
        """
        try:
            logger.info("开始训练模型")
            model.fit(X_train, y_train)
            logger.info("模型训练完成")
            return model
        except Exception as e:
            logger.exception(f"模型训练出错: {str(e)}")
            raise
    
    def time_series_cross_validation(self, model, X, y, date_col, n_splits=5):
        """
        时间序列交叉验证
        
        参数:
            model: 待评估的模型
            X: pandas.DataFrame, 特征数据
            y: pandas.Series, 目标变量
            date_col: str, 日期列名称
            n_splits: int, 分割数
            
        返回:
            scores: list, 各折评分
            avg_score: float, 平均评分
        """
        return time_series_cross_validation(model, X, y, date_col, n_splits)
    
    def save_model(self, model, filepath):
        """
        保存模型
        
        参数:
            model: 训练好的模型
            filepath: str, 保存路径
        
        返回:
            bool: 保存是否成功
        """
        return save_model(model, filepath)
    
    def load_model(self, filepath):
        """
        加载模型
        
        参数:
            filepath: str, 模型文件路径
        
        返回:
            加载的模型，如果加载失败返回None
        """
        return load_model(filepath)


class ModelEvaluator:
    """
    模型评估器类
    
    封装了模型评估和性能度量等功能
    """
    
    def __init__(self):
        """初始化模型评估器"""
        logger.info("初始化模型评估器")
    
    def evaluate_model(self, y_true, y_pred):
        """
        评估模型性能
        
        参数:
            y_true: pandas.Series或numpy.array, 真实值
            y_pred: pandas.Series或numpy.array, 预测值
            
        返回:
            metrics: dict, 包含各评估指标
        """
        return evaluate_model(y_true, y_pred)
    
    def get_feature_importance(self, model, feature_names):
        """
        获取特征重要性
        
        参数:
            model: 已训练的模型，需要有feature_importances_属性
            feature_names: list, 特征名列表
            
        返回:
            DataFrame: 包含特征及其重要性的数据框
        """
        try:
            # 检查模型是否具有feature_importances_属性
            if hasattr(model, 'feature_importances_'):
                # 创建特征重要性的数据框
                importance = pd.DataFrame({
                    'feature': feature_names,
                    'importance': model.feature_importances_
                })
                
                # 排序并返回
                importance = importance.sort_values('importance', ascending=False).reset_index(drop=True)
                return importance
            else:
                logger.warning("模型不支持特征重要性计算")
                return pd.DataFrame({'feature': feature_names, 'importance': np.nan})
        except Exception as e:
            logger.exception(f"计算特征重要性出错: {str(e)}")
            return pd.DataFrame({'feature': feature_names, 'importance': np.nan})
    
    def calculate_residuals(self, y_true, y_pred):
        """
        计算残差
        
        参数:
            y_true: pandas.Series或numpy.array, 真实值
            y_pred: pandas.Series或numpy.array, 预测值
            
        返回:
            residuals: numpy.array, 残差值
        """
        try:
            residuals = np.array(y_true) - np.array(y_pred)
            return residuals
        except Exception as e:
            logger.exception(f"计算残差出错: {str(e)}")
            return None


if __name__ == "__main__":
    # 测试函数
    import numpy as np
    from sklearn.datasets import make_regression
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    
    # 设置日志格式
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 生成测试数据
    X, y_price = make_regression(n_samples=1000, n_features=10, random_state=42)
    y_delivery = y_price * 0.5 + np.random.randn(1000) * 5  # 相关但不同的目标变量
    
    # 转换为DataFrame和Series
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    X_df['date'] = pd.date_range(start='2023-01-01', periods=1000)
    y_price_series = pd.Series(y_price, name='price')
    y_delivery_series = pd.Series(y_delivery, name='delivery')
    
    print("测试数据分割函数")
    # 普通分割
    X_train, X_test, y_price_train, y_price_test, y_delivery_train, y_delivery_test = split_data(
        X_df, y_price_series, y_delivery_series, test_size=0.2
    )
    print(f"普通分割 - 训练集: {X_train.shape[0]}, 测试集: {X_test.shape[0]}")
    
    # 时间序列分割
    X_train_ts, X_test_ts, y_price_train_ts, y_price_test_ts, y_delivery_train_ts, y_delivery_test_ts = split_data(
        X_df, y_price_series, y_delivery_series, test_size=0.2, time_series=True, date_col='date'
    )
    print(f"时间序列分割 - 训练集: {X_train_ts.shape[0]}, 测试集: {X_test_ts.shape[0]}")
    
    # 训练简单模型并评估
    print("\n测试模型评估函数")
    model = LinearRegression()
    model.fit(X_train.drop(columns=['date']), y_price_train)
    y_pred = model.predict(X_test.drop(columns=['date']))
    
    metrics = evaluate_model(y_price_test, y_pred)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
        
    # 测试超参数调优
    print("\n测试超参数调优")
    rf_model = RandomForestRegressor(random_state=42)
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [None, 10, 20]
    }
    
    best_model, best_params = tune_hyperparameters(
        rf_model, param_grid, X_train.drop(columns=['date']), y_price_train,
        cv=3, method='grid'
    )
    
    print(f"最佳参数: {best_params}")
    
    # 测试时间序列交叉验证
    print("\n测试时间序列交叉验证")
    scores, avg_score = time_series_cross_validation(
        LinearRegression(), X_df, y_price_series, date_col='date', n_splits=3
    )
    
    print(f"各折RMSE: {scores}")
    print(f"平均RMSE: {avg_score:.4f}")
    
    # 测试模型保存和加载
    print("\n测试模型保存和加载")
    save_success = save_model(best_model, "test_model.joblib")
    print(f"保存模型{'成功' if save_success else '失败'}")
    
    loaded_model = load_model("test_model.joblib")
    print(f"加载模型{'成功' if loaded_model is not None else '失败'}")
    
    # 清理测试文件
    if os.path.exists("test_model.joblib"):
        os.remove("test_model.joblib")
        print("已删除测试模型文件")
    
    # 测试类封装
    print("\n测试类封装")
    trainer = ModelTrainer()
    evaluator = ModelEvaluator()
    
    # 使用ModelTrainer
    model = LinearRegression()
    trained_model = trainer.train_model(model, X_train.drop(columns=['date']), y_price_train)
    y_pred = trained_model.predict(X_test.drop(columns=['date']))
    
    # 使用ModelEvaluator
    metrics = evaluator.evaluate_model(y_price_test, y_pred)
    print("通过ModelEvaluator评估:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")