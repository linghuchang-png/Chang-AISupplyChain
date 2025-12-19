#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
日志和错误处理模块

提供统一的日志记录和错误处理功能，确保应用程序错误被适当地捕获、记录和处理。
"""

import os
import sys
import logging
import traceback
import functools
import json
from datetime import datetime
import streamlit as st
from contextlib import contextmanager


class LoggingManager:
    """
    日志管理器类，提供集中式日志配置和记录功能
    """
    def __init__(self, logs_dir=None, log_level=logging.INFO, console_output=True):
        """
        初始化日志管理器
        
        参数:
            logs_dir: str, 日志文件目录
            log_level: int, 日志级别
            console_output: bool, 是否输出到控制台
        """
        self.logs_dir = logs_dir
        self.log_level = log_level
        self.console_output = console_output
        self.logger = None
        
        # 设置默认日志目录
        if not self.logs_dir:
            base_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))
            self.logs_dir = os.path.join(base_dir, "logs")
        
        # 确保日志目录存在
        os.makedirs(self.logs_dir, exist_ok=True)
        
        # 配置日志记录器
        self.configure()
    
    def configure(self):
        """
        配置日志系统
        """
        # 创建日志文件名（包含日期）
        log_filename = f"app_{datetime.now().strftime('%Y%m%d')}.log"
        log_filepath = os.path.join(self.logs_dir, log_filename)
        
        # 配置根日志记录器
        root_logger = logging.getLogger()
        root_logger.setLevel(self.log_level)
        
        # 清除已有的处理器
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
        
        # 创建格式化器
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        # 文件处理器
        file_handler = logging.FileHandler(log_filepath, encoding='utf-8')
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
        
        # 控制台处理器（如果需要）
        if self.console_output:
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            root_logger.addHandler(console_handler)
        
        # 设置第三方库的日志级别
        logging.getLogger('matplotlib').setLevel(logging.WARNING)
        logging.getLogger('PIL').setLevel(logging.WARNING)
        logging.getLogger('streamlit').setLevel(logging.INFO)
        logging.getLogger('urllib3').setLevel(logging.WARNING)
        
        # 创建应用程序日志记录器
        self.logger = logging.getLogger('price_delivery_prediction')
        
        self.logger.info("日志系统已初始化")
    
    def get_logger(self, name=None):
        """
        获取指定名称的日志记录器
        
        参数:
            name: str, 日志记录器名称
            
        返回:
            logging.Logger: 日志记录器
        """
        if name:
            return logging.getLogger(f'price_delivery_prediction.{name}')
        else:
            return self.logger


class ErrorHandler:
    """
    错误处理器类，提供统一的错误处理功能
    """
    def __init__(self, logger=None):
        """
        初始化错误处理器
        
        参数:
            logger: logging.Logger, 日志记录器
        """
        self.logger = logger or logging.getLogger('price_delivery_prediction')
    
    def log_exception(self, exc_type, exc_value, exc_traceback):
        """
        记录未捕获的异常
        
        参数:
            exc_type: 异常类型
            exc_value: 异常值
            exc_traceback: 异常调用栈
        """
        if issubclass(exc_type, KeyboardInterrupt):
            # 不记录键盘中断
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        
        self.logger.error("未捕获的异常:", exc_info=(exc_type, exc_value, exc_traceback))
    
    def install_global_handler(self):
        """
        安装全局异常处理器
        """
        sys.excepthook = self.log_exception
        self.logger.info("全局异常处理器已安装")
    
    @contextmanager
    def catch_and_log(self, error_message=None, reraise=True):
        """
        捕获并记录异常的上下文管理器
        
        参数:
            error_message: str, 自定义错误消息
            reraise: bool, 是否重新抛出异常
        
        用法:
            with error_handler.catch_and_log("数据处理失败"):
                process_data()
        """
        try:
            yield
        except Exception as e:
            msg = f"{error_message}: {str(e)}" if error_message else str(e)
            self.logger.exception(msg)
            
            if reraise:
                raise
    
    def handle_streamlit_error(self, func):
        """
        用于Streamlit应用程序的异常处理装饰器
        
        参数:
            func: 要装饰的函数
            
        返回:
            装饰后的函数
        
        用法:
            @error_handler.handle_streamlit_error
            def process_and_display_data():
                # 处理数据...
        """
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                self.logger.exception(f"Streamlit应用程序错误: {str(e)}")
                
                # 在Streamlit应用程序中显示错误
                st.error(f"操作失败: {str(e)}")
                
                # 在开发模式下显示详细信息
                if os.environ.get('STREAMLIT_DEBUG', '').lower() in ('true', '1', 't'):
                    st.expander("错误详情").code(traceback.format_exc())
                
                # 返回None表示操作失败
                return None
        
        return wrapper


# 初始化日志管理器的单例实例
logging_manager = LoggingManager()

# 初始化错误处理器的单例实例
error_handler = ErrorHandler(logging_manager.get_logger())


def log_function_call(func=None, *, logger=None, log_args=True, log_result=False):
    """
    记录函数调用的装饰器
    
    参数:
        func: 要装饰的函数
        logger: logging.Logger, 自定义日志记录器
        log_args: bool, 是否记录函数参数
        log_result: bool, 是否记录函数返回值
        
    返回:
        装饰后的函数
    
    用法:
        @log_function_call
        def process_data(data):
            # 处理数据...
            
        @log_function_call(log_args=True, log_result=True)
        def calculate_result(a, b):
            return a + b
    """
    if func is None:
        return lambda f: log_function_call(f, logger=logger, log_args=log_args, log_result=log_result)
    
    logger = logger or logging_manager.get_logger(func.__module__)
    
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        func_name = f"{func.__module__}.{func.__name__}"
        
        # 记录函数调用
        if log_args:
            # 将参数转换为字符串，但限制长度以避免日志过大
            args_str = ', '.join([str(arg)[:100] + ('...' if len(str(arg)) > 100 else '') for arg in args])
            kwargs_str = ', '.join([f"{k}={str(v)[:100]}{'...' if len(str(v)) > 100 else ''}" for k, v in kwargs.items()])
            params_str = f"{args_str}{', ' + kwargs_str if kwargs_str else ''}"
            
            logger.info(f"调用 {func_name}({params_str})")
        else:
            logger.info(f"调用 {func_name}")
        
        # 执行函数
        start_time = datetime.now()
        try:
            result = func(*args, **kwargs)
            
            # 记录执行时间
            execution_time = (datetime.now() - start_time).total_seconds()
            
            # 记录返回值（如果需要）
            if log_result:
                result_str = str(result)[:200] + ('...' if len(str(result)) > 200 else '')
                logger.info(f"{func_name} 返回: {result_str} (执行时间: {execution_time:.3f}秒)")
            else:
                logger.info(f"{func_name} 执行完成 (执行时间: {execution_time:.3f}秒)")
            
            return result
            
        except Exception as e:
            # 记录异常
            logger.exception(f"{func_name} 失败: {str(e)}")
            
            # 重新抛出异常
            raise
    
    return wrapper


def setup_exception_logging():
    """
    设置全局异常日志记录
    """
    error_handler.install_global_handler()


def format_error_for_user(error, include_traceback=False):
    """
    将错误格式化为用户友好的消息
    
    参数:
        error: Exception, 错误对象
        include_traceback: bool, 是否包含调用栈信息
        
    返回:
        str: 格式化的错误消息
    """
    error_type = type(error).__name__
    error_message = str(error)
    
    # 创建用户友好的消息
    friendly_message = f"发生错误 ({error_type}): {error_message}"
    
    # 添加调用栈信息（如果需要）
    if include_traceback:
        tb = traceback.format_exception(type(error), error, error.__traceback__)
        friendly_message += f"\n\n调用栈信息:\n{''.join(tb)}"
    
    return friendly_message


class ErrorTypes:
    """
    定义应用程序中的错误类型
    """
    # 数据相关错误
    DATA_LOADING_ERROR = "数据加载错误"
    DATA_VALIDATION_ERROR = "数据验证错误"
    DATA_PROCESSING_ERROR = "数据处理错误"
    MISSING_COLUMN_ERROR = "缺少列错误"
    INVALID_FORMAT_ERROR = "无效格式错误"
    
    # 模型相关错误
    MODEL_TRAINING_ERROR = "模型训练错误"
    MODEL_PREDICTION_ERROR = "模型预测错误"
    MODEL_LOADING_ERROR = "模型加载错误"
    MODEL_SAVING_ERROR = "模型保存错误"
    
    # 系统相关错误
    FILE_IO_ERROR = "文件IO错误"
    PERMISSION_ERROR = "权限错误"
    RESOURCE_ERROR = "资源错误"
    
    # 应用程序错误
    CONFIGURATION_ERROR = "配置错误"
    RUNTIME_ERROR = "运行时错误"
    USER_INPUT_ERROR = "用户输入错误"
    VISUALIZATION_ERROR = "可视化错误"


class AppException(Exception):
    """
    应用程序自定义异常基类
    """
    def __init__(self, message, error_type=None, details=None):
        """
        初始化异常
        
        参数:
            message: str, 错误消息
            error_type: str, 错误类型
            details: dict, 错误详情
        """
        self.message = message
        self.error_type = error_type or ErrorTypes.RUNTIME_ERROR
        self.details = details or {}
        self.timestamp = datetime.now().isoformat()
        
        super().__init__(self.message)
    
    def to_dict(self):
        """
        将异常转换为字典
        
        返回:
            dict: 异常信息字典
        """
        return {
            'error_type': self.error_type,
            'message': self.message,
            'details': self.details,
            'timestamp': self.timestamp
        }
    
    def to_json(self):
        """
        将异常转换为JSON字符串
        
        返回:
            str: JSON格式的异常信息
        """
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


class DataError(AppException):
    """
    数据相关错误
    """
    def __init__(self, message, error_type=ErrorTypes.DATA_PROCESSING_ERROR, details=None):
        super().__init__(message, error_type, details)


class ModelError(AppException):
    """
    模型相关错误
    """
    def __init__(self, message, error_type=ErrorTypes.MODEL_TRAINING_ERROR, details=None):
        super().__init__(message, error_type, details)


class ConfigError(AppException):
    """
    配置相关错误
    """
    def __init__(self, message, details=None):
        super().__init__(message, ErrorTypes.CONFIGURATION_ERROR, details)


class ValidationError(AppException):
    """
    验证错误
    """
    def __init__(self, message, details=None):
        super().__init__(message, ErrorTypes.DATA_VALIDATION_ERROR, details)


class SystemError(AppException):
    """
    系统错误
    """
    def __init__(self, message, error_type=ErrorTypes.RUNTIME_ERROR, details=None):
        super().__init__(message, error_type, details)


# 初始化时安装全局异常处理器
setup_exception_logging()


if __name__ == "__main__":
    # 测试日志和错误处理功能
    logger = logging_manager.get_logger("test")
    
    # 测试基本日志功能
    logger.debug("这是一条调试信息")
    logger.info("这是一条信息")
    logger.warning("这是一条警告")
    logger.error("这是一条错误")
    
    # 测试装饰器
    @log_function_call
    def test_function(a, b):
        return a + b
    
    result = test_function(5, 10)
    print(f"函数返回: {result}")
    
    # 测试错误处理上下文管理器
    try:
        with error_handler.catch_and_log("测试错误处理", reraise=True):
            # 故意引发异常
            # 1 / 0
            print("此行正常执行")
    except Exception as e:
        print(f"捕获到异常: {str(e)}")
    
    # 测试自定义异常
    try:
        raise DataError("数据中有无效值", ErrorTypes.DATA_VALIDATION_ERROR, {"row": 5, "column": "价格"})
    except AppException as e:
        print(f"自定义异常: {e.to_json()}")
    
    print("测试完成!")