#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
数据清洗模块

提供数据清洗功能，包括缺失值处理、异常值检测和处理。
"""

import pandas as pd
import numpy as np
from scipy import stats
import logging

# 获取日志记录器
logger = logging.getLogger(__name__)


def handle_missing_values(data, method="填充均值", exclude_cols=None):
    """
    处理缺失值
    
    参数:
        data: pandas.DataFrame, 要处理的数据
        method: str, 缺失值处理方法
            - "删除含缺失值的行": 删除包含缺失值的行
            - "填充均值": 用列均值填充缺失值
            - "填充中位数": 用列中位数填充缺失值
            - "填充众数": 用列众数填充缺失值
            - "前向填充": 用前一个有效值填充
            - "后向填充": 用后一个有效值填充
            - "插值填充": 使用插值法填充
        exclude_cols: list, 不处理的列
        
    返回:
        pandas.DataFrame: 处理后的数据
    """
    try:
        # 创建数据副本
        df = data.copy()
        
        # 如果没有指定排除列，初始化为空列表
        if exclude_cols is None:
            exclude_cols = []
        
        # 检查缺失值
        missing_summary = df.isnull().sum()
        missing_cols = missing_summary[missing_summary > 0].index.tolist()
        missing_cols = [col for col in missing_cols if col not in exclude_cols]
        
        if not missing_cols:
            logger.info("数据中没有缺失值需要处理")
            return df
        
        logger.info(f"缺失值处理方法: {method}")
        logger.info(f"包含缺失值的列: {missing_cols}")
        
        # 根据选择的方法处理缺失值
        if method == "删除含缺失值的行":
            # 删除包含任何缺失值的行
            df = df.dropna(subset=missing_cols)
            logger.info(f"删除了包含缺失值的行，剩余 {len(df)} 行数据")
            
        elif method == "填充均值":
            # 对数值列使用均值填充
            for col in missing_cols:
                if pd.api.types.is_numeric_dtype(df[col]):
                    mean_value = df[col].mean()
                    df[col] = df[col].fillna(mean_value)
                    logger.info(f"列 '{col}' 的缺失值使用均值 {mean_value:.4f} 填充")
                else:
                    logger.warning(f"列 '{col}' 不是数值类型，不能使用均值填充")
            
        elif method == "填充中位数":
            # 对数值列使用中位数填充
            for col in missing_cols:
                if pd.api.types.is_numeric_dtype(df[col]):
                    median_value = df[col].median()
                    df[col] = df[col].fillna(median_value)
                    logger.info(f"列 '{col}' 的缺失值使用中位数 {median_value:.4f} 填充")
                else:
                    logger.warning(f"列 '{col}' 不是数值类型，不能使用中位数填充")
                    
        elif method == "填充众数":
            # 使用众数填充
            for col in missing_cols:
                mode_value = df[col].mode()[0]  # mode()返回Series
                df[col] = df[col].fillna(mode_value)
                logger.info(f"列 '{col}' 的缺失值使用众数填充")
                
        elif method == "前向填充":
            # 使用前一个有效值填充
            df[missing_cols] = df[missing_cols].fillna(method='ffill')
            logger.info("使用前向填充法处理缺失值")
            
        elif method == "后向填充":
            # 使用后一个有效值填充
            df[missing_cols] = df[missing_cols].fillna(method='bfill')
            logger.info("使用后向填充法处理缺失值")
            
        elif method == "插值填充":
            # 使用插值法填充
            for col in missing_cols:
                if pd.api.types.is_numeric_dtype(df[col]):
                    # 线性插值
                    df[col] = df[col].interpolate(method='linear')
                    # 处理可能仍存在的缺失值（开头和结尾）
                    if df[col].isna().any():
                        mean_value = df[col].mean()
                        df[col] = df[col].fillna(mean_value)
                    logger.info(f"列 '{col}' 的缺失值使用插值法填充")
                else:
                    logger.warning(f"列 '{col}' 不是数值类型，不能使用插值法填充")
        
        else:
            logger.warning(f"未知的缺失值处理方法: {method}，使用均值填充代替")
            # 默认使用均值填充
            for col in missing_cols:
                if pd.api.types.is_numeric_dtype(df[col]):
                    mean_value = df[col].mean()
                    df[col] = df[col].fillna(mean_value)
                    logger.info(f"列 '{col}' 的缺失值使用均值 {mean_value:.4f} 填充")
        
        return df
        
    except Exception as e:
        logger.exception(f"处理缺失值时出错: {str(e)}")
        # 出错时返回原数据
        return data


def detect_outliers(data, method="IQR法", columns=None, action="替换为上/下限", exclude_cols=None):
    """
    检测并处理异常值
    
    参数:
        data: pandas.DataFrame, 要处理的数据
        method: str, 异常值检测方法
            - "IQR法": 使用四分位距检测异常值 (Q1 - 1.5*IQR, Q3 + 1.5*IQR)
            - "Z-score法": 使用Z分数检测异常值 (通常|Z| > 3视为异常)
        columns: list, 要检测的列，如果为None则检测所有数值列
        action: str, 检测到异常值后的处理方式
            - "替换为上/下限": 用上/下限值替换异常值
            - "删除": 删除包含异常值的行
            - "不处理": 仅标记异常值，不进行处理
        exclude_cols: list, 不处理的列
        
    返回:
        pandas.DataFrame: 处理后的数据
    """
    try:
        # 创建数据副本
        df = data.copy()
        
        # 如果没有指定排除列，初始化为空列表
        if exclude_cols is None:
            exclude_cols = []
            
        # 如果没有指定要检测的列，则选择所有数值列
        if columns is None:
            numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
            columns = [col for col in numeric_cols if col not in exclude_cols]
        else:
            # 确保指定的列都是数值型
            columns = [col for col in columns if col in df.columns and 
                      pd.api.types.is_numeric_dtype(df[col]) and 
                      col not in exclude_cols]
        
        if not columns:
            logger.info("没有适合进行异常值检测的数值列")
            return df
        
        logger.info(f"异常值检测方法: {method}")
        logger.info(f"要检测的列: {columns}")
        
        # 存储异常值信息
        outliers_info = {}
        
        # 根据所选方法检测异常值
        if method == "IQR法":
            for col in columns:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                
                # 定义上下限
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # 检测异常值
                outliers = ((df[col] < lower_bound) | (df[col] > upper_bound))
                outliers_count = outliers.sum()
                
                # 记录异常值信息
                outliers_info[col] = {
                    'method': 'IQR',
                    'lower_bound': lower_bound,
                    'upper_bound': upper_bound,
                    'count': outliers_count
                }
                
                logger.info(f"列 '{col}' 使用IQR法检测到 {outliers_count} 个异常值")
                
                # 处理异常值
                if action == "替换为上/下限" and outliers_count > 0:
                    # 替换为上/下限
                    df.loc[df[col] < lower_bound, col] = lower_bound
                    df.loc[df[col] > upper_bound, col] = upper_bound
                    logger.info(f"列 '{col}' 的异常值已替换为上/下限值")
                
                elif action == "删除" and outliers_count > 0:
                    # 标记要删除的行
                    df = df[~outliers]
                    logger.info(f"已删除包含列 '{col}' 异常值的行，剩余 {len(df)} 行数据")
        
        elif method == "Z-score法":
            for col in columns:
                # 计算Z分数
                z_scores = np.abs(stats.zscore(df[col], nan_policy='omit'))
                
                # 通常|Z| > 3视为异常
                outliers = z_scores > 3
                outliers_count = outliers.sum()
                
                # 记录异常值信息
                outliers_info[col] = {
                    'method': 'Z-score',
                    'threshold': 3,
                    'count': outliers_count
                }
                
                logger.info(f"列 '{col}' 使用Z-score法检测到 {outliers_count} 个异常值")
                
                # 处理异常值
                if action == "替换为上/下限" and outliers_count > 0:
                    # 对于Z-score法，替换为均值加减3个标准差
                    mean = df[col].mean()
                    std = df[col].std()
                    lower_bound = mean - 3 * std
                    upper_bound = mean + 3 * std
                    
                    df.loc[df[col] < lower_bound, col] = lower_bound
                    df.loc[df[col] > upper_bound, col] = upper_bound
                    logger.info(f"列 '{col}' 的异常值已替换为上/下限值")
                
                elif action == "删除" and outliers_count > 0:
                    # 标记要删除的行
                    df = df[~outliers]
                    logger.info(f"已删除包含列 '{col}' 异常值的行，剩余 {len(df)} 行数据")
        
        else:
            logger.warning(f"未知的异常值检测方法: {method}")
        
        # 将异常值信息保存到数据属性中（可选）
        df.attrs['outliers_info'] = outliers_info
        
        return df
        
    except Exception as e:
        logger.exception(f"检测异常值时出错: {str(e)}")
        # 出错时返回原数据
        return data


if __name__ == "__main__":
    # 测试函数
    import numpy as np
    
    # 创建测试数据
    np.random.seed(42)
    test_data = pd.DataFrame({
        'A': np.random.randn(100),
        'B': np.random.randn(100),
        'C': ['cat', 'dog'] * 50,
    })
    
    # 添加一些缺失值
    test_data.loc[10:15, 'A'] = np.nan
    test_data.loc[20:25, 'B'] = np.nan
    
    # 添加一些异常值
    test_data.loc[50, 'A'] = 100
    test_data.loc[60, 'B'] = -100
    
    print("原始数据:")
    print(test_data.describe())
    
    # 测试缺失值处理
    for method in ["填充均值", "填充中位数", "填充众数", "前向填充", "后向填充", "插值填充", "删除含缺失值的行"]:
        print(f"\n使用方法 '{method}' 处理缺失值:")
        processed_data = handle_missing_values(test_data, method=method)
        print(f"处理后数据缺失值数量: {processed_data.isna().sum()}")
    
    # 测试异常值检测和处理
    for method in ["IQR法", "Z-score法"]:
        for action in ["替换为上/下限", "删除", "不处理"]:
            print(f"\n使用方法 '{method}' 检测异常值，处理方式: '{action}'")
            processed_data = detect_outliers(test_data, method=method, action=action)
            print(f"处理后数据形状: {processed_data.shape}")
            print(processed_data.describe())