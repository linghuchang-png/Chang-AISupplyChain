#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
配置管理模块

管理应用程序配置，包括文件路径、默认参数、日志设置等。
提供集中式配置管理，便于维护和自定义。
"""

import os
import json
import logging
from datetime import datetime
import platform

# 获取日志记录器
logger = logging.getLogger(__name__)

# 基础路径配置
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))

# 应用程序配置
class AppConfig:
    """
    应用程序配置类，管理所有配置项
    """
    def __init__(self, config_file=None):
        """
        初始化配置
        
        参数:
            config_file: str, 配置文件路径，如果为None则使用默认配置
        """
        # 设置基础目录
        self.base_dir = BASE_DIR
        
        # 设置各子目录
        self.data_dir = os.path.join(self.base_dir, "data")
        self.models_dir = os.path.join(self.base_dir, "models")
        self.logs_dir = os.path.join(self.base_dir, "logs")
        self.reports_dir = os.path.join(self.base_dir, "reports")
        self.exports_dir = os.path.join(self.base_dir, "exports")
        
        # 确保所有目录存在
        for directory in [self.data_dir, self.models_dir, self.logs_dir, 
                          self.reports_dir, self.exports_dir]:
            os.makedirs(directory, exist_ok=True)
        
        # 更具体的数据目录
        self.raw_data_dir = os.path.join(self.data_dir, "raw")
        self.processed_data_dir = os.path.join(self.data_dir, "processed")
        self.sample_data_dir = os.path.join(self.data_dir, "sample")
        
        for directory in [self.raw_data_dir, self.processed_data_dir, self.sample_data_dir]:
            os.makedirs(directory, exist_ok=True)
        
        # 样例数据文件路径
        self.sample_data_file = os.path.join(self.sample_data_dir, "sample_data.csv")
        
        # 设置默认参数
        self.set_default_params()
        
        # 日志配置
        self.configure_logging()
        
        # 如果提供了配置文件，从文件加载配置
        if config_file:
            self.load_config(config_file)
    
    def set_default_params(self):
        """
        设置默认参数
        """
        # 数据处理默认参数
        self.data_params = {
            "date_format": "%Y-%m-%d",
            "sample_size": 1000,
            "random_seed": 42,
            "test_size": 0.2,
            "price_column": "价格",
            "delivery_column": "交货期",
            "date_column": "日期",
            "missing_value_strategy": "mean",
            "outlier_detection_method": "iqr",
            "outlier_threshold": 1.5,
            "normalization_method": "minmax",
            "enable_feature_engineering": True,
            "lagging_periods": [1, 7, 30],
            "rolling_windows": [7, 30, 90],
            "create_date_features": True
        }
        
        # 模型默认参数
        self.model_params = {
            "price_model": {
                "algorithm": "random_forest",
                "params": {
                    "n_estimators": 100,
                    "max_depth": None,
                    "min_samples_split": 2,
                    "min_samples_leaf": 1,
                    "max_features": "auto",
                    "bootstrap": True,
                    "random_state": 42
                }
            },
            "delivery_model": {
                "algorithm": "xgboost",
                "params": {
                    "n_estimators": 100,
                    "learning_rate": 0.1,
                    "max_depth": 5,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "objective": "reg:squarederror",
                    "random_state": 42
                }
            },
            "multi_output_model": {
                "algorithm": "random_forest",
                "params": {
                    "n_estimators": 100,
                    "max_depth": None,
                    "min_samples_split": 2,
                    "min_samples_leaf": 1,
                    "max_features": "auto",
                    "bootstrap": True,
                    "random_state": 42
                }
            }
        }
        
        # 训练默认参数
        self.training_params = {
            "cv_folds": 5,
            "hyperparameter_tuning": True,
            "early_stopping": True,
            "early_stopping_rounds": 10,
            "optimize_metric": "rmse",
            "n_iter": 50,
            "eval_metric": ["rmse", "mae", "r2"],
            "save_model": True
        }
        
        # 可视化默认参数
        self.visualization_params = {
            "theme": "plotly_white",
            "color_scheme": "viridis",
            "chart_width": 800,
            "chart_height": 500,
            "show_grid": True,
            "interactive": True,
            "prediction_interval": 0.95,
            "max_points": 10000
        }
        
        # 导出默认参数
        self.export_params = {
            "default_format": "png",
            "default_scale": 2,
            "default_width": 1200,
            "default_height": 800,
            "default_report_type": "html",
            "auto_export_predictions": True,
            "export_directory": self.exports_dir
        }
        
        # 应用程序设置
        self.app_settings = {
            "app_name": "价格与交货期预测系统",
            "app_version": "1.0.0",
            "debug_mode": False,
            "auto_reload": True,
            "default_language": "zh-CN",
            "default_page": "home",
            "session_timeout": 3600,
            "max_upload_size_mb": 50,
            "allowed_file_extensions": [".csv", ".xlsx", ".xls"],
            "theme": "light"
        }
    
    def configure_logging(self):
        """
        配置日志
        """
        # 创建日志文件名（包含日期）
        log_filename = f"app_{datetime.now().strftime('%Y%m%d')}.log"
        log_filepath = os.path.join(self.logs_dir, log_filename)
        
        # 配置根日志记录器
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_filepath, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        
        # 设置第三方库的日志级别
        logging.getLogger('matplotlib').setLevel(logging.WARNING)
        logging.getLogger('PIL').setLevel(logging.WARNING)
        logging.getLogger('streamlit').setLevel(logging.INFO)
        logging.getLogger('urllib3').setLevel(logging.WARNING)
    
    def load_config(self, config_file):
        """
        从配置文件加载配置
        
        参数:
            config_file: str, 配置文件路径
        """
        try:
            if not os.path.exists(config_file):
                logger.warning(f"配置文件不存在: {config_file}，使用默认配置")
                return
            
            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            # 更新各部分配置
            if 'data_params' in config:
                self.data_params.update(config['data_params'])
            
            if 'model_params' in config:
                self.model_params.update(config['model_params'])
            
            if 'training_params' in config:
                self.training_params.update(config['training_params'])
            
            if 'visualization_params' in config:
                self.visualization_params.update(config['visualization_params'])
            
            if 'export_params' in config:
                self.export_params.update(config['export_params'])
            
            if 'app_settings' in config:
                self.app_settings.update(config['app_settings'])
            
            logger.info(f"已加载配置: {config_file}")
            
        except Exception as e:
            logger.exception(f"加载配置文件出错: {str(e)}")
    
    def save_config(self, config_file):
        """
        将当前配置保存到文件
        
        参数:
            config_file: str, 配置文件保存路径
        """
        try:
            config = {
                'data_params': self.data_params,
                'model_params': self.model_params,
                'training_params': self.training_params,
                'visualization_params': self.visualization_params,
                'export_params': self.export_params,
                'app_settings': self.app_settings
            }
            
            # 确保目录存在
            os.makedirs(os.path.dirname(os.path.abspath(config_file)), exist_ok=True)
            
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
            
            logger.info(f"已保存配置: {config_file}")
            
        except Exception as e:
            logger.exception(f"保存配置文件出错: {str(e)}")
    
    def get_system_info(self):
        """
        获取系统信息
        
        返回:
            dict: 系统信息
        """
        import sys
        
        try:
            import pandas as pd
            pandas_version = pd.__version__
        except:
            pandas_version = "未安装"
        
        try:
            import numpy as np
            numpy_version = np.__version__
        except:
            numpy_version = "未安装"
        
        try:
            import sklearn
            sklearn_version = sklearn.__version__
        except:
            sklearn_version = "未安装"
        
        try:
            import streamlit as st
            streamlit_version = st.__version__
        except:
            streamlit_version = "未安装"
            
        try:
            import plotly
            plotly_version = plotly.__version__
        except:
            plotly_version = "未安装"
            
        try:
            import xgboost
            xgboost_version = xgboost.__version__
        except:
            xgboost_version = "未安装"
        
        return {
            'system': platform.system(),
            'release': platform.release(),
            'version': platform.version(),
            'machine': platform.machine(),
            'processor': platform.processor(),
            'python_version': sys.version,
            'pandas_version': pandas_version,
            'numpy_version': numpy_version,
            'sklearn_version': sklearn_version,
            'streamlit_version': streamlit_version,
            'plotly_version': plotly_version,
            'xgboost_version': xgboost_version,
            'app_version': self.app_settings['app_version'],
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

    def get_available_algorithms(self, task='regression'):
        """
        获取可用的算法列表
        
        参数:
            task: str, 任务类型，'regression'或'classification'
        
        返回:
            dict: 算法名称和显示名称的映射
        """
        if task == 'regression':
            return {
                'linear_regression': '线性回归',
                'ridge': 'Ridge回归',
                'lasso': 'Lasso回归',
                'svr': '支持向量回归',
                'decision_tree': '决策树回归',
                'random_forest': '随机森林回归',
                'gradient_boosting': '梯度提升回归',
                'xgboost': 'XGBoost回归',
                'lightgbm': 'LightGBM回归',
                'neural_network': '神经网络回归'
            }
        elif task == 'classification':
            return {
                'logistic_regression': '逻辑回归',
                'svc': '支持向量分类',
                'decision_tree': '决策树分类',
                'random_forest': '随机森林分类',
                'gradient_boosting': '梯度提升分类',
                'xgboost': 'XGBoost分类',
                'lightgbm': 'LightGBM分类',
                'neural_network': '神经网络分类'
            }
        else:
            logger.warning(f"未知任务类型: {task}")
            return {}
    
    def get_preprocessing_methods(self):
        """
        获取可用的预处理方法
        
        返回:
            dict: 预处理方法字典
        """
        return {
            'missing_value_strategy': {
                'mean': '均值填充',
                'median': '中位数填充',
                'mode': '众数填充',
                'constant': '常数填充',
                'interpolate': '插值填充',
                'drop': '删除含缺失值的行',
                'none': '不处理'
            },
            'outlier_detection_method': {
                'zscore': 'Z-Score',
                'iqr': '四分位距',
                'isolation_forest': '隔离森林',
                'dbscan': 'DBSCAN聚类',
                'none': '不处理'
            },
            'normalization_method': {
                'minmax': 'Min-Max标准化',
                'zscore': 'Z-Score标准化',
                'robust': '稳健标准化',
                'log': '对数转换',
                'none': '不处理'
            }
        }
    
    def get_default_hyperparameters(self, algorithm):
        """
        获取算法默认超参数
        
        参数:
            algorithm: str, 算法名称
            
        返回:
            dict: 默认超参数
        """
        hyperparameters = {
            'linear_regression': {},
            'ridge': {
                'alpha': 1.0,
                'solver': 'auto',
                'random_state': 42
            },
            'lasso': {
                'alpha': 1.0,
                'random_state': 42
            },
            'svr': {
                'kernel': 'rbf',
                'C': 1.0,
                'epsilon': 0.1,
                'gamma': 'scale'
            },
            'decision_tree': {
                'max_depth': None,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'random_state': 42
            },
            'random_forest': {
                'n_estimators': 100,
                'max_depth': None,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'max_features': 'auto',
                'bootstrap': True,
                'random_state': 42
            },
            'gradient_boosting': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 3,
                'subsample': 1.0,
                'random_state': 42
            },
            'xgboost': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 5,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'objective': 'reg:squarederror',
                'random_state': 42
            },
            'lightgbm': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': -1,
                'num_leaves': 31,
                'subsample': 1.0,
                'colsample_bytree': 1.0,
                'objective': 'regression',
                'random_state': 42
            },
            'neural_network': {
                'hidden_layer_sizes': (100,),
                'activation': 'relu',
                'solver': 'adam',
                'alpha': 0.0001,
                'batch_size': 'auto',
                'learning_rate': 'constant',
                'learning_rate_init': 0.001,
                'max_iter': 200,
                'random_state': 42
            }
        }
        
        if algorithm in hyperparameters:
            return hyperparameters[algorithm]
        else:
            logger.warning(f"未知算法: {algorithm}，返回空参数")
            return {}

# 创建全局配置实例
config = AppConfig()

if __name__ == "__main__":
    # 测试配置
    print("系统配置测试")
    
    # 初始化配置
    app_config = AppConfig()
    
    # 打印目录配置
    print(f"基础目录: {app_config.base_dir}")
    print(f"数据目录: {app_config.data_dir}")
    print(f"模型目录: {app_config.models_dir}")
    print(f"日志目录: {app_config.logs_dir}")
    
    # 打印系统信息
    sys_info = app_config.get_system_info()
    print("\n系统信息:")
    for key, value in sys_info.items():
        print(f"{key}: {value}")
    
    # 获取可用算法
    algorithms = app_config.get_available_algorithms()
    print("\n可用回归算法:")
    for key, value in algorithms.items():
        print(f"{key}: {value}")
    
    # 获取预处理方法
    preprocessing = app_config.get_preprocessing_methods()
    print("\n可用的缺失值处理方法:")
    for key, value in preprocessing['missing_value_strategy'].items():
        print(f"{key}: {value}")
    
    # 保存配置
    app_config.save_config("test_config.json")
    
    print("\n测试完成!")