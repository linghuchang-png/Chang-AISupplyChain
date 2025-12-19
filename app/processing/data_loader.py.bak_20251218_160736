#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
数据加载模块

处理CSV和Excel文件的上传、加载和基本验证。
同时提供生成示例数据的功能用于演示。
"""

import pandas as pd
import numpy as np
import os
import io
import datetime
import logging
from pathlib import Path

# 获取日志记录器
logger = logging.getLogger(__name__)


def load_data(file_obj, file_type=None):
    """
    从上传的文件对象中加载数据
    
    参数:
        file_obj: 文件对象（通常来自st.file_uploader）
        file_type: 文件类型（可选，如果为None则自动检测）
        
    返回:
        pandas.DataFrame: 加载的数据
    """
    try:
        # 如果file_obj是字符串，则视为路径
        if isinstance(file_obj, str):
            file_path = file_obj
            if os.path.exists(file_path):
                file_ext = os.path.splitext(file_path)[1].lower()
                if file_ext == '.csv':
                    return pd.read_csv(file_path)
                elif file_ext in ['.xlsx', '.xls']:
                    return pd.read_excel(file_path)
                else:
                    raise ValueError(f"不支持的文件类型: {file_ext}")
            else:
                raise FileNotFoundError(f"文件不存在: {file_path}")
        
        # 从file_uploader获取的文件对象
        # 获取文件名
        filename = file_obj.name if hasattr(file_obj, 'name') else "未知文件"
        
        # 推断文件类型
        if file_type is None:
            if hasattr(file_obj, 'name'):
                if file_obj.name.lower().endswith('.csv'):
                    file_type = 'csv'
                elif file_obj.name.lower().endswith(('.xlsx', '.xls')):
                    file_type = 'excel'
                else:
                    # 尝试根据内容识别
                    file_type = 'csv'  # 默认CSV
            else:
                file_type = 'csv'  # 默认CSV
        
        logger.info(f"加载文件: {filename}, 类型: {file_type}")
        
        # 读取文件
        if file_type.lower() == 'csv':
            # 尝试不同的编码
            encodings = ['utf-8', 'gbk', 'gb2312', 'latin1']
            for encoding in encodings:
                try:
                    df = pd.read_csv(file_obj, encoding=encoding)
                    # 成功读取后，重新设置文件指针位置
                    file_obj.seek(0)
                    return df
                except UnicodeDecodeError:
                    # 编码不匹配，尝试下一个
                    file_obj.seek(0)
                    continue
                except Exception as e:
                    file_obj.seek(0)
                    logger.error(f"使用编码 {encoding} 读取CSV失败: {str(e)}")
                    continue
            
            # 所有编码尝试失败
            raise ValueError(f"无法读取CSV文件 {filename}，请检查文件编码和格式")
                
        elif file_type.lower() in ['excel', 'xlsx', 'xls']:
            try:
                return pd.read_excel(file_obj)
            except Exception as e:
                logger.error(f"读取Excel文件失败: {str(e)}")
                raise ValueError(f"无法读取Excel文件 {filename}，请检查文件格式")
        else:
            raise ValueError(f"不支持的文件类型: {file_type}")
        
    except Exception as e:
        logger.exception(f"加载数据时出错: {str(e)}")
        raise
        

def validate_data(data):
    """
    验证数据是否符合要求
    
    参数:
        data: pandas.DataFrame，要验证的数据
        
    返回:
        (bool, str): 验证结果和消息
    """
    try:
        # 检查数据是否为空
        if data is None or data.empty:
            return False, "数据为空"
        
        # 检查必要字段
        required_cols = ['价格', '交货期']
        missing_cols = [col for col in required_cols if col not in data.columns]
        
        if missing_cols:
            # 如果缺少必要字段，尝试其他可能的字段名
            alternative_names = {
                '价格': ['price', 'Price', 'PRICE', '单价', '售价'],
                '交货期': ['delivery', 'Delivery', 'DELIVERY', '交期', '送货周期', '发货天数']
            }
            
            found_alternatives = {}
            for missing_col in missing_cols:
                for alt in alternative_names.get(missing_col, []):
                    if alt in data.columns:
                        found_alternatives[missing_col] = alt
                        break
            
            # 如果找到了替代列名，重命名数据列
            if found_alternatives:
                rename_dict = {v: k for k, v in found_alternatives.items()}
                data.rename(columns=rename_dict, inplace=True)
                
                # 重新检查缺失的列
                missing_cols = [col for col in required_cols if col not in data.columns]
        
        if missing_cols:
            return False, f"数据缺少必要字段: {', '.join(missing_cols)}"
        
        # 检查数据类型和有效值
        # 价格必须是数值类型
        if not pd.api.types.is_numeric_dtype(data['价格']):
            try:
                # 尝试转换为数值
                data['价格'] = pd.to_numeric(data['价格'], errors='coerce')
                # 检查是否有含缺失值
                if data['价格'].isna().any():
                    return False, "价格列包含无法转换为数值的数据"
            except Exception:
                return False, "价格列必须是数值类型"
                
        # 交货期必须是数值类型
        if not pd.api.types.is_numeric_dtype(data['交货期']):
            try:
                # 尝试转换为数值
                data['交货期'] = pd.to_numeric(data['交货期'], errors='coerce')
                # 检查是否有含缺失值
                if data['交货期'].isna().any():
                    return False, "交货期列包含无法转换为数值的数据"
            except Exception:
                return False, "交货期列必须是数值类型"
        
        # 检查是否有日期列
        date_cols = [col for col in data.columns if '日期' in col or 'date' in col.lower() or 'time' in col.lower()]
        
        if date_cols:
            # 尝试转换为日期时间格式
            for date_col in date_cols:
                if not pd.api.types.is_datetime64_dtype(data[date_col]):
                    try:
                        data[date_col] = pd.to_datetime(data[date_col], errors='coerce')
                    except Exception:
                        logger.warning(f"无法将列 {date_col} 转换为日期时间格式")
        
        # 如果没有找到日期列，检查是否有索引可以用作日期
        if not date_cols and isinstance(data.index, pd.DatetimeIndex):
            # 将索引转换为列
            data['日期'] = data.index
            data.reset_index(drop=True, inplace=True)
        
        # 数据验证通过
        return True, "数据验证通过"
        
    except Exception as e:
        logger.exception(f"验证数据时出错: {str(e)}")
        return False, f"验证数据时出错: {str(e)}"


def generate_sample_data(n_samples=100):
    """
    生成示例数据用于演示
    
    参数:
        n_samples: int, 数据点数量
        
    返回:
        pandas.DataFrame: 生成的示例数据
    """
    # 创建日期序列
    start_date = datetime.datetime(2023, 1, 1)
    end_date = start_date + datetime.timedelta(days=n_samples-1)
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # 创建基础数据框
    df = pd.DataFrame({"日期": date_range})
    
    # 添加产品ID
    products = ["A123", "B456", "C789", "D012"]
    df["产品ID"] = np.random.choice(products, size=len(df))
    
    # 添加供应商
    suppliers = ["供应商1", "供应商2", "供应商3"]
    df["供应商"] = np.random.choice(suppliers, size=len(df))
    
    # 生成价格数据（带有趋势和季节性）
    base_price = 100
    trend = np.linspace(0, 20, len(df))  # 上升趋势
    seasonality = 10 * np.sin(2 * np.pi * np.arange(len(df)) / 60)  # 季节性波动（周期约60天）
    noise = np.random.normal(0, 5, len(df))  # 随机噪声
    
    df["价格"] = base_price + trend + seasonality + noise
    df["价格"] = df["价格"].round(2)  # 四舍五入到2位小数
    
    # 生成交货期数据（与价格相关但有自己的模式）
    base_delivery = 30  # 基础交货期30天
    delivery_trend = np.linspace(-5, 5, len(df))  # 轻微变化趋势
    delivery_seasonality = 5 * np.sin(2 * np.pi * np.arange(len(df)) / 30)  # 月度季节性
    delivery_noise = np.random.normal(0, 3, len(df))
    
    # 添加与价格的关系（价格上涨时交货期会有所延长）
    price_effect = (df["价格"] - 100) * 0.1
    
    df["交货期"] = base_delivery + delivery_trend + delivery_seasonality + price_effect + delivery_noise
    df["交货期"] = df["交货期"].round().astype(int)
    
    # 确保交货期为正值
    df["交货期"] = df["交货期"].clip(lower=5)
    
    # 添加订单数量
    df["订单数量"] = np.random.randint(10, 200, size=len(df))
    
    # 添加市场指数（外部因素）
    market_base = 1000
    market_trend = np.linspace(0, 200, len(df))
    market_seasonality = 50 * np.sin(2 * np.pi * np.arange(len(df)) / 90)  # 季度季节性
    market_noise = np.random.normal(0, 20, len(df))
    
    df["市场指数"] = market_base + market_trend + market_seasonality + market_noise
    df["市场指数"] = df["市场指数"].round(1)
    
    # 添加库存水平
    inventory_base = 500
    inventory_variation = 100 * np.sin(2 * np.pi * np.arange(len(df)) / 45)  # 季节性库存变化
    inventory_noise = np.random.normal(0, 30, len(df))
    
    df["库存水平"] = inventory_base + inventory_variation + inventory_noise
    df["库存水平"] = df["库存水平"].round().astype(int)
    
    # 添加随机缺失值
    mask = np.random.random(size=len(df)) < 0.02  # 2%的缺失率
    df.loc[mask, "价格"] = np.nan
    
    mask = np.random.random(size=len(df)) < 0.03  # 3%的缺失率
    df.loc[mask, "交货期"] = np.nan
    
    # 添加货币汇率
    currency_base = 1.0
    currency_trend = np.linspace(0, 0.2, len(df))
    currency_seasonality = 0.05 * np.sin(2 * np.pi * np.arange(len(df)) / 90)
    currency_noise = np.random.normal(0, 0.01, len(df))
    
    df["汇率"] = currency_base + currency_trend + currency_seasonality + currency_noise
    df["汇率"] = df["汇率"].round(2)
    
    # 添加产品类别
    categories = ["电子", "机械", "化工", "原材料"]
    df["产品类别"] = np.random.choice(categories, size=len(df))
    
    # 添加是否促销
    df["促销活动"] = np.random.choice([0, 1], size=len(df), p=[0.8, 0.2])
    
    # 添加季度
    df["季度"] = pd.DatetimeIndex(df["日期"]).quarter
    
    return df


if __name__ == "__main__":
    # 测试函数
    test_data = generate_sample_data(50)
    print("生成的示例数据:")
    print(test_data.head())
    
    valid, message = validate_data(test_data)
    print(f"数据验证结果: {valid}, 消息: {message}")