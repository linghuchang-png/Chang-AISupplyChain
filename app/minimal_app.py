#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
价格与交货期预测系统 - 简化版本

这是一个简化版本的应用，消除了语法错误并保留核心功能。
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os
import sys
from datetime import datetime

# 设置页面配置
st.set_page_config(
    page_title="价格与交货期预测系统 - 简化版",
    page_icon="📊",
    layout="wide"
)

# 设置全局变量
if 'data' not in st.session_state:
    st.session_state.data = None
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None

# 页面标题
st.title("📊 价格与交货期预测系统 - 简化版")

# 显示提示信息的函数 - 确保没有嵌套引号问题
def show_info(title, text, type="info"):
    icon = {
        "info": "ℹ️",
        "success": "✅",
        "warning": "⚠️",
        "error": "❌",
        "tip": "💡"
    }
    
    bg_color = "#e8f4f8" if type == "info" else \
               "#e7f9e7" if type == "success" else \
               "#fff4e5" if type == "warning" else \
               "#ffebee" if type == "error" else \
               "#f0f7ff" if type == "tip" else "#f5f5f5"
               
    text_color = "#0288d1" if type == "info" else \
                 "#388e3c" if type == "success" else \
                 "#f57c00" if type == "warning" else \
                 "#d32f2f" if type == "error" else \
                 "#1976d2" if type == "tip" else "#424242"
                 
    # 避免使用嵌套引号，直接使用变量
    st.markdown(f"""
    <div style="padding: 10px; border-radius: 5px; background-color: {bg_color};">
        <h4 style="margin-top: 0; margin-bottom: 10px; color: {text_color};">{icon.get(type, 'ℹ️')} {title}</h4>
        <p style="margin-bottom: 0;">{text}</p>
    </div>
    """, unsafe_allow_html=True)

# 侧边栏导航
with st.sidebar:
    st.title("导航")
    page = st.radio(
        "选择功能模块",
        ["数据管理", "数据可视化", "关于系统"]
    )
    
    # 版本信息
    st.markdown("---")
    st.caption(f"系统版本: 1.0.0 (简化版)")
    
    # 系统信息
    with st.expander("系统信息"):
        st.text(f"操作系统: {os.name}")
        st.text(f"Python版本: {sys.version.split()[0]}")
        st.text(f"更新时间: {datetime.now().strftime('%Y-%m-%d')}")

# 数据管理页面
if page == "数据管理":
    st.header("数据管理")
    
    tabs = st.tabs(["上传数据", "示例数据", "数据预览"])
    
    # 上传数据选项卡
    with tabs[0]:
        st.write("上传历史价格和交货期数据文件。")
        
        uploaded_file = st.file_uploader(
            "选择CSV或Excel文件",
            type=["csv", "xlsx", "xls"],
            help="上传包含日期、价格、交货期的数据文件"
        )
        
        # 简化版中移除了文件参数配置部分
        
        if uploaded_file is not None:
            try:
                # 读取CSV或Excel文件
                if uploaded_file.name.endswith('.csv'):
                    data = pd.read_csv(uploaded_file)
                else:
                    data = pd.read_excel(uploaded_file)
                
                st.session_state.data = data
                
                # 显示成功消息
                show_info(
                    "数据加载成功",
                    f"成功加载数据：{data.shape[0]} 行，{data.shape[1]} 列",
                    "success"
                )
            except Exception as e:
                show_info(
                    "数据加载错误",
                    f"加载数据时出错：{str(e)}",
                    "error"
                )
    
    # 示例数据选项卡
    with tabs[1]:
        st.write("加载示例数据进行测试和体验。")
        
        if st.button("加载示例数据"):
            try:
                # 创建随机示例数据
                np.random.seed(42)
                dates = pd.date_range(start='2022-01-01', end='2023-12-31', freq='D')
                
                # 基础价格和趋势
                base_price = 100
                trend = np.linspace(0, 30, len(dates))
                seasonality = 15 * np.sin(2 * np.pi * np.arange(len(dates)) / 365)
                weekly = 5 * np.sin(2 * np.pi * np.arange(len(dates)) / 7)
                noise = np.random.normal(0, 5, len(dates))
                
                prices = base_price + trend + seasonality + weekly + noise
                
                # 交货期
                base_delivery = 30
                delivery_trend = np.linspace(5, -5, len(dates))
                delivery_seasonality = 7 * np.sin(2 * np.pi * np.arange(len(dates)) / 365 + np.pi)
                delivery_noise = np.random.normal(0, 3, len(dates))
                
                delivery_times = np.maximum(5, base_delivery + delivery_trend + delivery_seasonality + delivery_noise)
                
                # 创建数据框
                sample_data = pd.DataFrame({
                    "日期": dates,
                    "价格": prices,
                    "交货期": delivery_times,
                    "供应商": np.random.choice(["A", "B", "C"], size=len(dates)),
                    "产品类型": np.random.choice(["标准", "定制", "高端"], size=len(dates)),
                    "数量": np.random.randint(50, 500, size=len(dates))
                })
                
                st.session_state.data = sample_data
                
                # 显示成功消息
                show_info(
                    "示例数据加载成功",
                    f"成功加载示例数据：{sample_data.shape[0]} 行，{sample_data.shape[1]} 列",
                    "success"
                )
            except Exception as e:
                show_info(
                    "示例数据加载错误",
                    f"加载示例数据时出错：{str(e)}",
                    "error"
                )
    
    # 数据预览选项卡
    with tabs[2]:
        if st.session_state.data is not None:
            data = st.session_state.data
            
            # 统计信息
            stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
            
            with stat_col1:
                st.metric("记录数", f"{data.shape[0]:,}")
            with stat_col2:
                st.metric("字段数", str(data.shape[1]))
            with stat_col3:
                date_cols = [col for col in data.columns if '日期' in col or 'date' in col.lower()]
                date_col = date_cols[0] if date_cols else None
                
                if date_col:
                    min_date = data[date_col].min()
                    max_date = data[date_col].max()
                    if isinstance(min_date, pd.Timestamp):
                        date_range = f"{min_date.strftime('%Y-%m-%d')} 至 {max_date.strftime('%Y-%m-%d')}"
                    else:
                        date_range = "未识别"
                else:
                    date_range = "无日期列"
                
                st.metric("日期范围", date_range)
            with stat_col4:
                missing_pct = (data.isna().sum().sum() / (data.shape[0] * data.shape[1]) * 100)
                st.metric("缺失值占比", f"{missing_pct:.2f}%")
            
            # 数据预览
            st.subheader("数据预览")
            st.dataframe(data.head(10), use_container_width=True)
            
            # 数据统计
            st.subheader("数据统计")
            st.dataframe(data.describe().round(2), use_container_width=True)
        else:
            # 使用可靠的消息格式，避免嵌套引号问题
            show_info(
                "暂无数据",
                "请在上传数据选项卡上传数据，或在示例数据选项卡加载示例数据。",
                "info"
            )

# 数据可视化页面
elif page == "数据可视化":
    st.header("数据可视化")
    
    if st.session_state.data is None:
        # 使用可靠的消息格式，避免嵌套引号问题
        show_info(
            "暂无数据",
            "请先在数据管理页面加载数据。",
            "warning"
        )
    else:
        data = st.session_state.data
        
        # 获取日期列名称
        date_cols = [col for col in data.columns if '日期' in col or 'date' in col.lower()]
        if date_cols:
            date_column = date_cols[0]
        else:
            date_column = None
        
        # 获取价格和交货期列名称
        price_cols = [col for col in data.columns if '价格' in col or 'price' in col.lower()]
        price_column = price_cols[0] if price_cols else None
        
        delivery_cols = [col for col in data.columns if '交货期' in col or 'delivery' in col.lower()]
        delivery_column = delivery_cols[0] if delivery_cols else None
        
        # 创建可视化选项卡
        viz_tabs = st.tabs(["时间序列分析", "相关性分析"])
        
        # 时间序列分析选项卡
        with viz_tabs[0]:
            st.subheader("时间序列分析")
            
            if date_column is None:
                st.warning("未检测到日期列，无法进行时间序列分析。")
            else:
                # 时间序列配置
                ts_col1, ts_col2 = st.columns([3, 1])
                
                with ts_col1:
                    # 选择要分析的列
                    value_columns = st.multiselect(
                        "选择要分析的列",
                        options=[col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])],
                        default=[price_column, delivery_column] if price_column and delivery_column else None
                    )
                
                with ts_col2:
                    # 绘图选项
                    resample = st.selectbox(
                        "时间聚合",
                        options=["无", "日", "周", "月", "季", "年"],
                        index=0
                    )
                
                # 绘制时间序列曲线
                if value_columns:
                    try:
                        # 确保日期列是日期型
                        if not pd.api.types.is_datetime64_dtype(data[date_column]):
                            data[date_column] = pd.to_datetime(data[date_column])
                        
                        # 根据需要进行时间聚合
                        if resample != "无":
                            freq_map = {"日": "D", "周": "W", "月": "M", "季": "Q", "年": "Y"}
                            freq = freq_map[resample]
                            
                            # 设置日期索引
                            plot_data = data.set_index(date_column)
                            
                            # 按指定频率重采样并计算均值
                            plot_data = plot_data[value_columns].resample(freq).mean().reset_index()
                            
                            date_col_name = plot_data.columns[0]
                        else:
                            plot_data = data
                            date_col_name = date_column
                        
                        # 创建多变量时间序列图
                        fig = px.line(
                            plot_data,
                            x=date_col_name,
                            y=value_columns,
                            title="时间序列趋势分析",
                            labels={col: col for col in value_columns},
                            template="plotly_white"
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                    except Exception as e:
                        st.error(f"创建时间序列图表时出错：{str(e)}")
                else:
                    st.warning("请选择至少一个数值列进行分析")
        
        # 相关性分析选项卡
        with viz_tabs[1]:
            st.subheader("相关性分析")
            
            # 相关性分析配置
            corr_col1, corr_col2 = st.columns([3, 1])
            
            with corr_col1:
                # 选择要分析的列
                corr_columns = st.multiselect(
                    "选择要分析的列",
                    options=[col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])],
                    default=[col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])][:5]
                )
            
            with corr_col2:
                # 相关系数方法
                corr_method = st.selectbox(
                    "相关系数方法",
                    options=["pearson", "spearman", "kendall"],
                    format_func=lambda x: {"pearson": "Pearson", "spearman": "Spearman", "kendall": "Kendall"}[x],
                    index=0
                )
            
            # 绘制相关性热图
            if corr_columns and len(corr_columns) >= 2:
                try:
                    # 计算相关系数矩阵
                    corr_matrix = data[corr_columns].corr(method=corr_method).round(2)
                    
                    # 创建热力图
                    fig = px.imshow(
                        corr_matrix,
                        text_auto=True,
                        color_continuous_scale='RdBu_r',
                        title=f"特征相关性分析 ({corr_method})"
                    )
                    
                    fig.update_layout(
                        xaxis_title="特征",
                        yaxis_title="特征",
                        template="plotly_white"
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # 显示相关性矩阵
                    st.subheader("相关性矩阵")
                    st.dataframe(corr_matrix, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"创建相关性分析图表时出错：{str(e)}")
            else:
                st.warning("请选择至少两个数值列进行相关性分析")

# 关于系统页面
else:
    st.header("关于系统")
    
    st.markdown(f"""
    ## 价格与交货期预测系统
    
    这是一个简化版本的价格与交货期预测系统，用于演示和测试。
    
    ### 主要特性
    
    * 数据加载与预览
    * 基础数据可视化
    * 简单的时间序列分析
    
    ### 注意事项
    
    这个简化版本省略了以下功能：
    
    1. 数据预处理与特征工程
    2. 模型训练与预测
    3. 决策优化
    4. 结果导出
    
    请访问完整版本获取更多功能。
    
    ### 版本信息
    
    * 系统版本：1.0.0 (简化版)
    * 更新日期：{datetime.now().strftime('%Y-%m-%d')}
    """)
    
    # 显示兼容性说明
    show_info(
        "兼容性说明",
        "此简化版本专为解决Python 3.14环境下的兼容性问题而设计，避免了原版本中的语法错误。",
        "tip"
    )