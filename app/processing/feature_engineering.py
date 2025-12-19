#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
特征工程模块

提供特征工程功能，包括时间特征提取、滞后特征创建和特征标准化。
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import logging

# 获取日志记录器
logger = logging.getLogger(__name__)


def create_time_features(data, date_col=None):
    """
    从日期列创建时间特征
    
    参数:
        data: pandas.DataFrame, 要处理的数据
        date_col: str, 日期列名，如果为None则自动查找包含'日期'的列
        
    返回:
        pandas.DataFrame: 添加了时间特征的数据
    """
    try:
        # 创建数据副本
        df = data.copy()
        
        # 如果未指定日期列，查找包含"日期"的列或尝试常见名称
        if date_col is None:
            date_cols = [col for col in df.columns if '日期' in col or 'date' in col.lower()]
            if date_cols:
                date_col = date_cols[0]
            else:
                # 尝试其他常见名称
                common_date_cols = ['date', 'time', 'timestamp', 'datetime']
                for col in common_date_cols:
                    if col in df.columns:
                        date_col = col
                        break
        
        if date_col is None or date_col not in df.columns:
            logger.warning("未找到有效的日期列，无法创建时间特征")
            return df
            
        # 确保日期列是日期时间类型
        if not pd.api.types.is_datetime64_dtype(df[date_col]):
            try:
                df[date_col] = pd.to_datetime(df[date_col])
            except Exception as e:
                logger.error(f"无法将列 '{date_col}' 转换为日期时间格式: {str(e)}")
                return df
                
        logger.info(f"使用列 '{date_col}' 创建时间特征")
        
        # 创建基本时间特征
        date_prefix = 'date_' if '日期' not in date_col.lower() else ''
        
        # 年、月、日
        df[f'{date_prefix}年'] = df[date_col].dt.year
        df[f'{date_prefix}月'] = df[date_col].dt.month
        df[f'{date_prefix}日'] = df[date_col].dt.day
        
        # 星期几 (0=星期一, 6=星期日)
        df[f'{date_prefix}星期'] = df[date_col].dt.dayofweek
        
        # 是否周末
        df[f'{date_prefix}是否周末'] = df[f'{date_prefix}星期'].apply(lambda x: 1 if x >= 5 else 0)
        
        # 季度
        df[f'{date_prefix}季度'] = df[date_col].dt.quarter
        
        # 月份的天数
        df[f'{date_prefix}月天数'] = df[date_col].dt.days_in_month
        
        # 一年中的第几天
        df[f'{date_prefix}年日'] = df[date_col].dt.dayofyear
        
        # 一年中的第几周
        df[f'{date_prefix}年周'] = df[date_col].dt.isocalendar().week
        
        # 是否月初(1-5日)或月末(月末5日)
        df[f'{date_prefix}是否月初'] = df[f'{date_prefix}日'].apply(lambda x: 1 if x <= 5 else 0)
        df[f'{date_prefix}是否月末'] = df.apply(
            lambda x: 1 if x[f'{date_prefix}月天数'] - x[f'{date_prefix}日'] < 5 else 0, 
            axis=1
        )
        
        # 是否季度初(季度第一个月)或季度末(季度最后一个月)
        df[f'{date_prefix}是否季初'] = df[f'{date_prefix}月'].apply(lambda x: 1 if x in [1, 4, 7, 10] else 0)
        df[f'{date_prefix}是否季末'] = df[f'{date_prefix}月'].apply(lambda x: 1 if x in [3, 6, 9, 12] else 0)
        
        # 是否年初(1月)或年末(12月)
        df[f'{date_prefix}是否年初'] = df[f'{date_prefix}月'].apply(lambda x: 1 if x == 1 else 0)
        df[f'{date_prefix}是否年末'] = df[f'{date_prefix}月'].apply(lambda x: 1 if x == 12 else 0)
        
        # 季节 (北半球): 春 3-5, 夏 6-8, 秋 9-11, 冬 12-2
        season_map = {
            1: '冬', 2: '冬', 3: '春', 4: '春', 5: '春',
            6: '夏', 7: '夏', 8: '夏', 9: '秋', 10: '秋',
            11: '秋', 12: '冬'
        }
        df[f'{date_prefix}季节'] = df[f'{date_prefix}月'].map(season_map)
        
        # 正弦和余弦变换，捕获周期性
        # 月份的周期性
        df[f'{date_prefix}月_sin'] = np.sin(2 * np.pi * df[f'{date_prefix}月'] / 12)
        df[f'{date_prefix}月_cos'] = np.cos(2 * np.pi * df[f'{date_prefix}月'] / 12)
        
        # 星期的周期性
        df[f'{date_prefix}星期_sin'] = np.sin(2 * np.pi * df[f'{date_prefix}星期'] / 7)
        df[f'{date_prefix}星期_cos'] = np.cos(2 * np.pi * df[f'{date_prefix}星期'] / 7)
        
        # 一年中的天数周期性
        df[f'{date_prefix}年日_sin'] = np.sin(2 * np.pi * df[f'{date_prefix}年日'] / 365)
        df[f'{date_prefix}年日_cos'] = np.cos(2 * np.pi * df[f'{date_prefix}年日'] / 365)
        
        # 转换季节为数值变量（使用独热编码）
        season_dummies = pd.get_dummies(df[f'{date_prefix}季节'], prefix=f'{date_prefix}季节')
        df = pd.concat([df, season_dummies], axis=1)
        
        logger.info(f"已创建 {len(df.columns) - len(data.columns)} 个新的时间特征")
        
        return df
        
    except Exception as e:
        logger.exception(f"创建时间特征时出错: {str(e)}")
        # 出错时返回原数据
        return data


def create_lag_features(data, target_cols=None, periods=[1, 3, 7, 14], date_col=None, sort_by_date=True):
    """
    创建滞后特征
    
    参数:
        data: pandas.DataFrame, 要处理的数据
        target_cols: list, 要创建滞后特征的目标列，如果为None则尝试使用"价格"和"交货期"列
        periods: list, 滞后周期列表
        date_col: str, 日期列名，用于排序数据，如果为None则自动查找
        sort_by_date: bool, 是否按日期列排序数据
        
    返回:
        pandas.DataFrame: 添加了滞后特征的数据
    """
    try:
        # 创建数据副本
        df = data.copy()
        
        # 如果未指定目标列，尝试使用"价格"和"交货期"列
        if target_cols is None:
            target_cols = []
            for col in ['价格', '交货期', 'price', 'delivery']:
                if col in df.columns:
                    target_cols.append(col)
        
        if not target_cols:
            logger.warning("未指定目标列或未找到有效的目标列，无法创建滞后特征")
            return df
            
        # 确保目标列都在数据中
        target_cols = [col for col in target_cols if col in df.columns]
        
        if not target_cols:
            logger.warning("指定的目标列不在数据中，无法创建滞后特征")
            return df
        
        # 如果需要按日期排序数据
        if sort_by_date:
            # 如果未指定日期列，尝试查找
            if date_col is None:
                date_cols = [col for col in df.columns if '日期' in col or 'date' in col.lower()]
                if date_cols:
                    date_col = date_cols[0]
                else:
                    # 尝试其他常见名称
                    common_date_cols = ['date', 'time', 'timestamp', 'datetime']
                    for col in common_date_cols:
                        if col in df.columns:
                            date_col = col
                            break
            
            # 如果找到日期列，按日期排序
            if date_col is not None and date_col in df.columns:
                # 确保日期列是日期时间类型
                if not pd.api.types.is_datetime64_dtype(df[date_col]):
                    try:
                        df[date_col] = pd.to_datetime(df[date_col])
                    except Exception as e:
                        logger.error(f"无法将列 '{date_col}' 转换为日期时间格式: {str(e)}")
                
                # 按日期排序
                df = df.sort_values(by=date_col)
                logger.info(f"数据已按列 '{date_col}' 排序")
        
        # 创建滞后特征
        for col in target_cols:
            for period in periods:
                lag_col_name = f'{col}_滞后{period}'
                df[lag_col_name] = df[col].shift(period)
                logger.info(f"已创建滞后特征: {lag_col_name}")
                
        # 创建滚动平均特征
        for col in target_cols:
            for period in [7, 14, 30]:
                if len(df) >= period:
                    rolling_mean_col = f'{col}_滚动均值{period}'
                    df[rolling_mean_col] = df[col].rolling(window=period, min_periods=1).mean()
                    logger.info(f"已创建滚动均值特征: {rolling_mean_col}")
        
                    rolling_std_col = f'{col}_滚动标准差{period}'
                    df[rolling_std_col] = df[col].rolling(window=period, min_periods=1).std()
                    logger.info(f"已创建滚动标准差特征: {rolling_std_col}")
        
        # 创建差分特征（环比变化）
        for col in target_cols:
            diff_col = f'{col}_环比变化'
            df[diff_col] = df[col].diff()
            logger.info(f"已创建差分特征: {diff_col}")
            
            # 环比变化率
            pct_change_col = f'{col}_环比变化率'
            df[pct_change_col] = df[col].pct_change()
            logger.info(f"已创建环比变化率特征: {pct_change_col}")
        
        # 目标变量间的相互影响特征
        if len(target_cols) >= 2:
            for i, col1 in enumerate(target_cols):
                for col2 in target_cols[i+1:]:
                    ratio_col = f'{col1}_{col2}_比值'
                    df[ratio_col] = df[col1] / df[col2].replace(0, np.nan)
                    logger.info(f"已创建比值特征: {ratio_col}")
        
        logger.info(f"共创建了 {len(df.columns) - len(data.columns)} 个新的滞后和派生特征")
        
        return df
        
    except Exception as e:
        logger.exception(f"创建滞后特征时出错: {str(e)}")
        # 出错时返回原数据
        return data


def normalize_features(data, method="Z-score标准化", columns=None, exclude_cols=None):
    """
    标准化/归一化特征
    
    参数:
        data: pandas.DataFrame, 要处理的数据
        method: str, 标准化方法
            - "Z-score标准化": 使用均值和标准差进行标准化 (x - mean) / std
            - "Min-Max归一化": 将数据缩放到[0, 1]区间
            - "Robust标准化": 使用中位数和四分位距标准化，对异常值更稳健
        columns: list, 要标准化的列，如果为None则标准化所有数值列
        exclude_cols: list, 不处理的列
        
    返回:
        pandas.DataFrame: 标准化后的数据
    """
    try:
        # 创建数据副本
        df = data.copy()
        
        # 如果没有指定排除列，初始化为空列表
        if exclude_cols is None:
            exclude_cols = []
            
        # 如果没有指定要标准化的列，则选择所有数值列
        if columns is None:
            # 要排除类别型特征（如年、月、日、季度等）
            # 自动排除常见的时间特征列，以及分类变量和标识符
            date_fields = ['年', '月', '日', '星期', '季度']
            auto_exclude = []
            for col in df.columns:
                # 排除常见的时间特征
                if any(date_field in col for date_field in date_fields):
                    auto_exclude.append(col)
                # 排除类别列、ID列、名称列
                elif any(keyword in col.lower() for keyword in ['id', 'product', 'supplier', 'name', 'category', '产品', '供应商', '类别', '活动', '名称']):
                    auto_exclude.append(col)
            
            # 合并自动排除和手动排除的列
            exclude_cols = list(set(exclude_cols + auto_exclude))
            
            # 选择可处理的数值列
            numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
            columns = [col for col in numeric_cols if col not in exclude_cols]
        else:
            # 确保指定的列都是数值型且不在排除列中
            columns = [col for col in columns if col in df.columns and 
                      pd.api.types.is_numeric_dtype(df[col]) and 
                      col not in exclude_cols]
        
        if not columns:
            logger.info("没有适合进行标准化的数值列")
            return df
        
        logger.info(f"标准化方法: {method}")
        logger.info(f"要标准化的列: {columns}")
        
        # 根据所选方法进行标准化
        if method == "Z-score标准化":
            # 使用StandardScaler进行Z-score标准化
            scaler = StandardScaler()
            df[columns] = scaler.fit_transform(df[columns])
            logger.info("已使用Z-score方法标准化数据")
            
            # 存储标准化参数（可选）
            df.attrs['scaler_mean'] = scaler.mean_
            df.attrs['scaler_scale'] = scaler.scale_
            
        elif method == "Min-Max归一化":
            # 使用MinMaxScaler进行归一化到[0,1]区间
            scaler = MinMaxScaler()
            df[columns] = scaler.fit_transform(df[columns])
            logger.info("已使用Min-Max方法归一化数据")
            
            # 存储标准化参数（可选）
            df.attrs['scaler_min'] = scaler.data_min_
            df.attrs['scaler_max'] = scaler.data_max_
            
        elif method == "Robust标准化":
            # 使用RobustScaler进行稳健标准化（基于中位数和四分位距）
            scaler = RobustScaler()
            df[columns] = scaler.fit_transform(df[columns])
            logger.info("已使用Robust方法标准化数据")
            
            # 存储标准化参数（可选）
            df.attrs['scaler_center'] = scaler.center_
            df.attrs['scaler_scale'] = scaler.scale_
            
        else:
            logger.warning(f"未知的标准化方法: {method}，使用Z-score标准化代替")
            # 默认使用Z-score标准化
            scaler = StandardScaler()
            df[columns] = scaler.fit_transform(df[columns])
            logger.info("已使用Z-score方法标准化数据")
        
        return df
        
    except Exception as e:
        logger.exception(f"标准化特征时出错: {str(e)}")
        # 出错时返回原数据
        return data


if __name__ == "__main__":
    # 测试函数
    import pandas as pd
    import numpy as np
    
    # 创建测试数据
    np.random.seed(42)
    
    # 创建日期范围
    date_range = pd.date_range(start='2023-01-01', end='2023-03-01')
    
    # 创建测试数据
    test_data = pd.DataFrame({
        '日期': date_range,
        '价格': np.random.normal(100, 15, len(date_range)) + np.sin(np.arange(len(date_range)) / 10) * 10,
        '交货期': np.random.normal(30, 5, len(date_range)) + np.cos(np.arange(len(date_range)) / 15) * 5,
        '产品ID': np.random.choice(['A123', 'B456', 'C789'], len(date_range)),
        '供应商': np.random.choice(['供应商1', '供应商2', '供应商3'], len(date_range)),
        '库存': np.random.randint(100, 1000, len(date_range))
    })
    
    print("原始数据:")
    print(test_data.head())
    
    # 测试时间特征创建
    print("\n测试创建时间特征:")
    test_with_time = create_time_features(test_data)
    print(f"创建了 {len(test_with_time.columns) - len(test_data.columns)} 个新时间特征")
    print(test_with_time.columns.tolist())
    
    # 测试滞后特征创建
    print("\n测试创建滞后特征:")
    test_with_time_lag = create_lag_features(test_with_time)
    print(f"创建了 {len(test_with_time_lag.columns) - len(test_with_time.columns)} 个新滞后特征")
    print(test_with_time_lag.columns.tolist())
    
    # 测试特征标准化
    for method in ["Z-score标准化", "Min-Max归一化", "Robust标准化"]:
        print(f"\n测试 {method}:")
        test_normalized = normalize_features(test_with_time_lag, method=method)
        print(f"标准化后的统计信息:")
        print(test_normalized[['价格', '交货期', '库存']].describe())