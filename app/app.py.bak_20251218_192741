#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
价格与交货期预测系统主应用

集成了数据处理、特征工程、模型训练、可视化、优化决策和结果导出等功能。
使用Streamlit提供交互式用户界面。
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os
import sys
import json
import base64
import pickle
import matplotlib.pyplot as plt
from io import BytesIO

# 添加项目根目录到路径，使app包可访问
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(parent_dir)

# 导入自定义模块
# 修正导入:使用实际的函数名称而不是假设的类名
from processing.data_loader import load_data, validate_data, generate_sample_data
from processing.data_cleaner import handle_missing_values, detect_outliers
from processing.feature_engineering import create_time_features, create_lag_features, normalize_features
from models.model_utils import ModelTrainer, ModelEvaluator  # Use class names instead of functions
from models.price_models import PriceModelBuilder  # Use class name instead of function
from models.delivery_models import DeliveryModelBuilder  # Use class name instead of function
from visualization.data_viz import (
    plot_time_series, plot_correlation, plot_distribution,
    plot_scatter_matrix, plot_boxplot, plot_seasonal_decomposition
)
from visualization.prediction_viz import (
    plot_predictions, plot_forecast, plot_feature_importance,
    plot_residuals, plot_model_comparison, plot_learning_curve
)
from utils.export import (
    export_data_to_csv, export_data_to_excel, export_figure_to_image,
    get_download_link, generate_analysis_report, export_model_config
)
from utils.config import AppConfig
from utils.logging_utils import logging_manager, error_handler
from utils.optimization import (
    find_optimal_purchase_time, optimize_purchase_schedule,
    balance_price_delivery_tradeoff, optimize_supplier_allocation,
    pareto_optimization
)

# 获取日志记录器
logger = logging_manager.get_logger("app")

# 获取配置
config = AppConfig()

# 设置页面配置
st.set_page_config(
    page_title=config.app_settings["app_name"],
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 设置全局变量
if 'data' not in st.session_state:
    st.session_state.data = None
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'price_model' not in st.session_state:
    st.session_state.price_model = None
if 'delivery_model' not in st.session_state:
    st.session_state.delivery_model = None
if 'features' not in st.session_state:
    st.session_state.features = None
if 'prediction_results' not in st.session_state:
    st.session_state.prediction_results = None
if 'figures' not in st.session_state:
    st.session_state.figures = {}
if 'model_metrics' not in st.session_state:
    st.session_state.model_metrics = {}
if 'optimization_results' not in st.session_state:
    st.session_state.optimization_results = None

# 页面标题
st.title("📊 价格与交货期预测系统")

# 侧边栏导航
with st.sidebar:
    st.title("导航")
    page = st.radio(
        "选择功能模块",
        ["数据管理", "数据预处理", "数据可视化", "模型训练", "预测分析", "决策优化", "结果导出", "系统设置"]
    )
    
    # 版本信息
    st.markdown("---")
    st.caption(f"系统版本: {config.app_settings['app_version']}")
    
    # 系统信息
    with st.expander("系统信息"):
        system_info = config.get_system_info()
        st.text(f"操作系统: {system_info['system']} {system_info['version']}")
        st.text(f"Python版本: {system_info['python_version'].split()[0]}")
        st.text(f"框架版本: Streamlit {system_info.get('streamlit_version', 'N/A')}")
        st.text(f"更新时间: {datetime.now().strftime('%Y-%m-%d')}")

# 加载自定义CSS
st.markdown("""
<style>
    .main .block-container {padding-top: 2rem;}
    .stTabs [data-baseweb="tab-list"] {gap: 2rem;}
    .stTabs [data-baseweb="tab"] {height: 3rem;}
    div[data-testid="stMetricValue"] {font-size: 1.5rem;}
    div[data-testid="stMetricLabel"] {font-size: 1rem;}
</style>
""", unsafe_allow_html=True)

# 显示提示信息的函数
def show_info(title, text, type="info"):
    icon = {
        "info": "ℹ️",
        "success": "✅",
        "warning": "⚠️",
        "error": "❌",
        "tip": "💡"
    }
    st.markdown(f"""
    <div style="padding: 10px; border-radius: 5px; background-color: {
        '#e8f4f8' if type=='info' else
        '#e7f9e7' if type=='success' else
        '#fff4e5' if type=='warning' else
        '#ffebee' if type=='error' else
        '#f0f7ff' if type=='tip' else '#f5f5f5'
    };">
        <h4 style="margin-top: 0; margin-bottom: 10px; color: {
            '#0288d1' if type=='info' else
            '#388e3c' if type=='success' else
            '#f57c00' if type=='warning' else
            '#d32f2f' if type=='error' else
            '#1976d2' if type=='tip' else '#424242'
        };">{icon.get(type, 'ℹ️')} {title}</h4>
        <p style="margin-bottom: 0;">{text}</p>
    </div>
    """, unsafe_allow_html=True)

# 保存图表的函数
def save_figure(fig, name):
    st.session_state.figures[name] = fig
    return fig

# 数据管理页面
if page == "数据管理":
    st.header("数据管理")
    
    tabs = st.tabs(["上传数据", "示例数据", "数据预览"])
    
    # 上传数据选项卡
    with tabs[0]:
        st.write("上传历史价格和交货期数据文件。")
        
        upload_col1, upload_col2 = st.columns([2, 1])
            
        with upload_col1:
            uploaded_file = st.file_uploader(
                "选择CSV或Excel文件",
                type=["csv", "xlsx", "xls"],
                help="上传包含日期、价格、交货期的数据文件"
            )
        
        with upload_col2:
            file_options = st.radio(
                "文件设置",
                ["自动检测", "指定参数"],
                horizontal=True
            )
            
            if file_options == "指定参数":
                with st.expander("文件参数设置", expanded=True):
                    file_encoding = st.selectbox(
                        "文件编码",
                        ["utf-8", "utf-8-sig", "gbk", "gb2312", "iso-8859-1"],
                        index=0
                    )
                    csv_separator = st.selectbox(
                        "CSV分隔符",
                        [", ", ";", "\t", "|"],
                        index=0
                    )
                    sheet_name = st.text_input("Excel工作表名称", "Sheet1")
            else:
                file_encoding = "auto"
                csv_separator = "auto"
                sheet_name = 0
            
        if uploaded_file is not None:
            try:
                with st.spinner("正在加载数据..."):
                    # 使用直接函数调用而非类实例
                    data = load_data(
                        uploaded_file,
                        encoding=None if file_encoding == "auto" else file_encoding,
                        separator=None if csv_separator == "auto" else csv_separator,
                        sheet_name=sheet_name
                    )
                    st.session_state.data = data
                    
                    # 记录成功消息
                    logger.info(f"成功加载数据：{data.shape[0]} 行，{data.shape[1]} 列")
                    show_info(
                        "数据加载成功",
                        f"成功加载数据：{data.shape[0]} 行，{data.shape[1]} 列",
                        "success"
                    )
                    
                    # 自动激活"数据预览"选项卡
                    st.experimental_rerun()
            except Exception as e:
                logger.error(f"加载数据时出错：{str(e)}")
                show_info(
                    "数据加载错误",
                    f"加载数据时出错：{str(e)}",
                    "error"
                )
    
    # 示例数据选项卡
    with tabs[1]:
        st.write("加载示例数据进行测试和体验。")
        
        sample_col1, sample_col2 = st.columns([3, 1])
        
        with sample_col1:
            sample_choice = st.selectbox(
                "选择示例数据",
                ["基础价格和交货期数据", "季节性价格波动数据", "多供应商比较数据"],
                index=0
            )
        
        with sample_col2:
            if st.button("加载示例数据", use_container_width=True):
                try:
                    with st.spinner("正在加载示例数据..."):
                        sample_file_map = {
                            "基础价格和交货期数据": "sample_data.csv",
                            "季节性价格波动数据": "seasonal_data.csv",
                            "多供应商比较数据": "supplier_data.csv"
                        }
                        
                        file_name = sample_file_map.get(sample_choice, "sample_data.csv")
                        sample_path = os.path.join(config.sample_data_dir, file_name)
                        
                        # 如果示例文件不存在，使用默认样本
                        if not os.path.exists(sample_path):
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
                            
                            # 保存示例数据
                            os.makedirs(config.sample_data_dir, exist_ok=True)
                            sample_data.to_csv(sample_path, index=False, encoding='utf-8')
                        
                        # 加载示例数据
                        # 使用直接函数调用代替类实例方法
                        data = load_data(sample_path)  # 假设load_data函数可以处理文件路径
                        st.session_state.data = data
                        
                        logger.info(f"成功加载示例数据：{data.shape[0]} 行，{data.shape[1]} 列")
                        show_info(
                            "示例数据加载成功",
                            f"成功加载示例数据：{data.shape[0]} 行，{data.shape[1]} 列",
                            "success"
                        )
                        
                        # 自动激活"数据预览"选项卡
                        st.experimental_rerun()
                except Exception as e:
                    logger.error(f"加载示例数据时出错：{str(e)}")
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
            preview_tabs = st.tabs(["数据表", "数据统计", "数据图表"])
            
            with preview_tabs[0]:
                # 数据过滤选项
                with st.expander("数据过滤选项", expanded=False):
                    filter_col1, filter_col2 = st.columns(2)
                    
                    with filter_col1:
                        rows_to_show = st.slider("显示行数", 5, 100, 10, 5)
                    
                    with filter_col2:
                        columns_to_show = st.multiselect(
                            "选择要显示的列",
                            options=data.columns.tolist(),
                            default=data.columns.tolist()[:5]
                        )
                
                # 显示数据表
                if columns_to_show:
                    st.dataframe(data[columns_to_show].head(rows_to_show), use_container_width=True)
                else:
                    st.dataframe(data.head(rows_to_show), use_container_width=True)
            
            with preview_tabs[1]:
                # 数据统计信息
                st.subheader("数据描述性统计")
                st.dataframe(data.describe().round(2), use_container_width=True)
                
                # 数据类型信息
                st.subheader("数据类型信息")
                
                # 创建数据类型和缺失值统计
                dtype_stats = pd.DataFrame({
                    '数据类型': data.dtypes,
                    '非空值数': data.count(),
                    '缺失值数': data.isna().sum(),
                    '缺失值百分比': (data.isna().sum() / len(data) * 100).round(2)
                }).reset_index().rename(columns={'index': '列名'})
                
                st.dataframe(dtype_stats, use_container_width=True)
            
            with preview_tabs[2]:
                # 快速查看数据图表
                st.subheader("数据快速可视化")
                
                viz_col1, viz_col2 = st.columns(2)
                
                with viz_col1:
                    # 尝试找出数字列
                    num_cols = data.select_dtypes(include=np.number).columns.tolist()
                    if num_cols:
                        x_col = st.selectbox(
                            "选择X轴列 (通常为日期)",
                            options=data.columns.tolist(),
                            index=data.columns.get_loc(date_col) if date_col in data.columns else 0
                        )
                        
                        y_col = st.selectbox(
                            "选择Y轴列",
                            options=num_cols,
                            index=num_cols.index('价格') if '价格' in num_cols else 0
                        )
                        
                        color_col = st.selectbox(
                            "选择颜色分组列 (可选)",
                            options=['无'] + [c for c in data.columns if data[c].nunique() < 10],
                            index=0
                        )
                        
                        color_col = None if color_col == '无' else color_col
                        
                with viz_col2:
                    chart_type = st.selectbox(
                        "图表类型",
                        options=["折线图", "散点图", "柱状图", "箱线图"],
                        index=0
                    )
                    
                    # 只在有日期列时显示此选项
                    if date_col in data.columns:
                        try:
                            data[date_col] = pd.to_datetime(data[date_col])
                            resample_options = ["无", "日", "周", "月", "季", "年"]
                            resample_freq = st.selectbox("时间聚合", options=resample_options, index=0)
                        except:
                            resample_freq = "无"
                    else:
                        resample_freq = "无"
                
                # 绘制图表
                try:
                    # 准备数据
                    plot_data = data.copy()
                    
                    # 如果需要时间聚合
                    if resample_freq != "无" and date_col in plot_data.columns:
                        freq_map = {"日": "D", "周": "W", "月": "M", "季": "Q", "年": "Y"}
                        # 确保日期列是日期时间类型
                        plot_data[date_col] = pd.to_datetime(plot_data[date_col])
                        
                        # 根据选择的颜色分组列进行分组聚合
                        if color_col:
                            # 按日期和颜色列分组
                            grouped = plot_data.groupby([pd.Grouper(key=date_col, freq=freq_map[resample_freq]), color_col])
                            # 聚合数值列
                            agg_data = grouped.agg({y_col: 'mean'}).reset_index()
                            plot_data = agg_data
                        else:
                            # 只按日期分组
                            plot_data = plot_data.set_index(date_col)
                            plot_data = plot_data.resample(freq_map[resample_freq]).agg({y_col: 'mean'}).reset_index()
                    
                    # 绘制不同类型的图表
                    if chart_type == "折线图":
                        if color_col:
                            fig = px.line(
                                plot_data, x=x_col, y=y_col, color=color_col,
                                title=f"{y_col}随{x_col}的变化趋势",
                                labels={x_col: x_col, y_col: y_col},
                                template="plotly_white"
                            )
                        else:
                            fig = px.line(
                                plot_data, x=x_col, y=y_col,
                                title=f"{y_col}随{x_col}的变化趋势",
                                labels={x_col: x_col, y_col: y_col},
                                template="plotly_white"
                            )
                    
                    elif chart_type == "散点图":
                        fig = px.scatter(
                            plot_data, x=x_col, y=y_col, color=color_col,
                            title=f"{y_col}与{x_col}的关系",
                            labels={x_col: x_col, y_col: y_col},
                            template="plotly_white"
                        )
                        
                        # 添加趋势线
                        fig.update_traces(marker=dict(size=8))
                        fig.update_layout(
                            xaxis=dict(showgrid=True, gridwidth=1, gridcolor='lightgray'),
                            yaxis=dict(showgrid=True, gridwidth=1, gridcolor='lightgray')
                        )
                        
                        if not color_col:  # 如果没有颜色分组，添加趋势线
                            fig.update_traces(marker=dict(size=8))
                            fig.add_traces(
                                px.scatter(
                                    plot_data, x=x_col, y=y_col, trendline="ols"
                                ).data[1]
                            )
                    
                    elif chart_type == "柱状图":
                        fig = px.bar(
                            plot_data, x=x_col, y=y_col, color=color_col,
                            title=f"{y_col}按{x_col}分组",
                            labels={x_col: x_col, y_col: y_col},
                            template="plotly_white"
                        )
                    
                    elif chart_type == "箱线图":
                        if color_col:
                            fig = px.box(
                                plot_data, x=color_col, y=y_col,
                                title=f"{y_col}按{color_col}分组的分布",
                                labels={color_col: color_col, y_col: y_col},
                                template="plotly_white"
                            )
                        else:
                            fig = px.box(
                                plot_data, x=None, y=y_col,
                                title=f"{y_col}的分布",
                                labels={y_col: y_col},
                                template="plotly_white"
                            )
                    
                    # 保存图表并显示
                    save_figure(fig, '快速数据可视化')
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # 提供图表导出选项
                    with st.expander("导出图表", expanded=False):
                        export_col1, export_col2, export_col3 = st.columns(3)
                        
                        with export_col1:
                            if st.button("导出为PNG"):
                                img_bytes = export_figure_to_image(fig, format='png')
                                st.download_button(
                                    "下载PNG图片",
                                    img_bytes,
                                    file_name=f"chart_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                                    mime="image/png"
                                )
                        
                        with export_col2:
                            if st.button("导出为SVG"):
                                img_bytes = export_figure_to_image(fig, format='svg')
                                st.download_button(
                                    "下载SVG图片",
                                    img_bytes,
                                    file_name=f"chart_{datetime.now().strftime('%Y%m%d_%H%M%S')}.svg",
                                    mime="image/svg+xml"
                                )
                        
                        with export_col3:
                            if st.button("导出为交互式HTML"):
                                html_str = fig.to_html(include_plotlyjs="cdn")
                                html_bytes = html_str.encode()
                                st.download_button(
                                    "下载HTML文件",
                                    html_bytes,
                                    file_name=f"chart_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                                    mime="text/html"
                                )
                except Exception as e:
                    logger.error(f"创建图表时出错：{str(e)}")
                    show_info(
                        "图表创建失败",
                        f"创建图表时出错：{str(e)}",
                        "error"
                    )
        else:
            show_info(
                "暂无数据",
                "请在上传数据选项卡上传数据，或在示例数据选项卡加载示例数据。",
                "info"
            )

# 数据预处理页面
elif page == "数据预处理":
    st.header("数据预处理")
    
    if st.session_state.data is None:
        show_info(
            "暂无数据",
            "请先在数据管理页面加载数据。",
            "warning"
        )
    else:
        data = st.session_state.data
        
        # 创建选项卡
        preprocess_tabs = st.tabs(["列配置", "数据清洗", "特征工程", "执行处理"])
        
        # 列配置选项卡
        with preprocess_tabs[0]:
            st.subheader("数据列配置")
            st.write("配置关键列和数据类型。")
            
            # 显示数据前几行以供参考
            st.dataframe(data.head(5), use_container_width=True)
            
            # 列配置
            col_config_col1, col_config_col2 = st.columns(2)
            
            with col_config_col1:
                # 日期列选择
                date_cols = [col for col in data.columns if ('日期' in col or 'date' in col.lower() 
                    or 'time' in col.lower() or '时间' in col.lower())]
                
                if date_cols:
                    default_date_col = date_cols[0]
                else:
                    default_date_col = data.columns[0] if not data.columns.empty else None
                
                date_column = st.selectbox(
                    "日期列",
                    options=data.columns.tolist(),
                    index=data.columns.get_loc(default_date_col) if default_date_col in data.columns else 0,
                    help="包含日期信息的列"
                )
                
                # 日期格式选择
                date_format = st.selectbox(
                    "日期格式",
                    options=[
                        "自动检测", "%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y",
                        "%d/%m/%Y", "%m-%d-%Y", "%m/%d/%Y",
                        "%Y-%m-%d %H:%M:%S", "Unix时间戳"
                    ],
                    index=0,
                    help="选择日期列的格式"
                )
                
                # 价格列选择
                price_cols = [col for col in data.columns if ('价格' in col or 'price' in col.lower() 
                    or 'cost' in col.lower() or 'value' in col.lower() or '成本' in col)]
                
                if price_cols:
                    default_price_col = price_cols[0]
                else:
                    default_price_col = data.columns[1] if len(data.columns) > 1 else None
                
                price_column = st.selectbox(
                    "价格列",
                    options=data.columns.tolist(),
                    index=data.columns.get_loc(default_price_col) if default_price_col in data.columns else 1,
                    help="包含价格信息的列"
                )
                
            with col_config_col2:
                # 交货期列选择
                delivery_cols = [col for col in data.columns if ('交货期' in col or 'delivery' in col.lower() 
                    or 'lead' in col.lower() or 'time' in col.lower() or '周期' in col)]
                
                if delivery_cols:
                    default_delivery_col = delivery_cols[0]
                else:
                    default_delivery_col = data.columns[2] if len(data.columns) > 2 else None
                
                delivery_column = st.selectbox(
                    "交货期列",
                    options=data.columns.tolist(),
                    index=data.columns.get_loc(default_delivery_col) if default_delivery_col in data.columns else 2,
                    help="包含交货期信息的列（天数）"
                )
                
                # 其他可选配置
                with st.expander("其他列配置（可选）"):
                    supplier_cols = [col for col in data.columns if ('供应商' in col or 'supplier' in col.lower()
                        or 'vendor' in col.lower())]
                    
                    supplier_column = st.selectbox(
                        "供应商列（可选）",
                        options=['无'] + data.columns.tolist(),
                        index=0
                    )
                    
                    quantity_cols = [col for col in data.columns if ('数量' in col or 'quantity' in col.lower()
                        or 'amount' in col.lower() or 'volume' in col.lower())]
                    
                    quantity_column = st.selectbox(
                        "数量列（可选）",
                        options=['无'] + data.columns.tolist(),
                        index=0
                    )
            
            # 保存列配置到session_state
            if st.button("保存列配置"):
                st.session_state.column_config = {
                    'date_column': date_column,
                    'date_format': None if date_format == "自动检测" else date_format,
                    'price_column': price_column,
                    'delivery_column': delivery_column,
                    'supplier_column': None if supplier_column == "无" else supplier_column,
                    'quantity_column': None if quantity_column == "无" else quantity_column
                }
                
                show_info(
                    "列配置已保存",
                    "列配置已成功保存，请继续进行数据清洗。",
                    "success"
                )
        
        # 数据清洗选项卡
        with preprocess_tabs[1]:
            st.subheader("数据清洗")
            st.write("配置数据清洗选项，处理缺失值、异常值和数据格式。")
            
            # 如果没有列配置，提示用户先配置列
            if 'column_config' not in st.session_state:
                show_info(
                    "未配置列",
                    "请先在列配置选项卡中配置数据列。",
                    "warning"
                )
            else:
                # 数据清洗选项
                clean_col1, clean_col2 = st.columns(2)
                
                with clean_col1:
                    # 缺失值处理
                    missing_strategy = st.selectbox(
                        "缺失值处理策略",
                        options=list(config.get_preprocessing_methods()['missing_value_strategy'].items()),
                        format_func=lambda x: x[1],
                        index=0,
                        help="选择如何处理数据中的缺失值"
                    )
                    
                    if missing_strategy[0] == 'constant':
                        fill_value = st.number_input("填充值", value=0.0)
                    else:
                        fill_value = None
                    
                    # 日期格式化
                    format_dates = st.checkbox("格式化日期", value=True)
                
                with clean_col2:
                    # 异常值处理
                    outlier_strategy = st.selectbox(
                        "异常值处理策略",
                        options=list(config.get_preprocessing_methods()['outlier_detection_method'].items()),
                        format_func=lambda x: x[1],
                        index=1,
                        help="选择如何检测和处理异常值"
                    )
                    
                    if outlier_strategy[0] not in ['none', 'drop']:
                        outlier_threshold = st.slider(
                            "异常值阈值",
                            min_value=1.0,
                            max_value=5.0,
                            value=1.5,
                            step=0.1,
                            help="IQR方法的倍数或Z-Score方法的标准差倍数"
                        )
                    else:
                        outlier_threshold = None
                    
                    # 数据类型转换
                    convert_types = st.checkbox("自动转换数据类型", value=True)
                
                # 保存数据清洗配置
                if st.button("保存清洗配置"):
                    st.session_state.cleaning_config = {
                        'missing_strategy': missing_strategy[0],
                        'fill_value': fill_value,
                        'outlier_strategy': outlier_strategy[0],
                        'outlier_threshold': outlier_threshold,
                        'format_dates': format_dates,
                        'convert_types': convert_types
                    }
                    
                    show_info(
                        "清洗配置已保存",
                        "数据清洗配置已成功保存，请继续配置特征工程或执行数据处理。",
                        "success"
                    )
        
        # 特征工程选项卡
        with preprocess_tabs[2]:
            st.subheader("特征工程")
            st.write("配置特征工程选项，创建新特征以提升模型性能。")
            
            # 如果没有列配置，提示用户先配置列
            if 'column_config' not in st.session_state:
                show_info(
                    "未配置列",
                    "请先在列配置选项卡中配置数据列。",
                    "warning"
                )
            else:
                # 特征工程开关
                enable_feature_engineering = st.checkbox("启用特征工程", value=True)
                
                if enable_feature_engineering:
                    fe_col1, fe_col2 = st.columns(2)
                    
                    with fe_col1:
                        # 时间特征
                        create_date_features = st.checkbox("创建日期特征", value=True,
                            help="从日期列创建年、月、日、星期几等特征")
                        
                        # 滞后特征
                        create_lag_features = st.checkbox("创建滞后特征", value=True,
                            help="创建历史价格和交货期的滞后值作为特征")
                        
                        if create_lag_features:
                            lag_periods = st.multiselect(
                                "滞后周期（天）",
                                options=[1, 3, 7, 14, 30, 60, 90, 180, 365],
                                default=[1, 7, 30]
                            )
                    
                    with fe_col2:
                        # 滚动统计特征
                        create_rolling_features = st.checkbox("创建滚动统计特征", value=True,
                            help="创建价格和交货期的移动平均、标准差等特征")
                        
                        if create_rolling_features:
                            rolling_windows = st.multiselect(
                                "滚动窗口大小（天）",
                                options=[3, 7, 14, 30, 60, 90, 180],
                                default=[7, 30]
                            )
                            
                            rolling_stats = st.multiselect(
                                "滚动统计量",
                                options=["mean", "std", "min", "max", "median"],
                                default=["mean", "std"],
                                format_func=lambda x: {
                                    "mean": "均值", "std": "标准差",
                                    "min": "最小值", "max": "最大值",
                                    "median": "中位数"
                                }[x]
                            )
                        
                        # 标准化
                        normalization = st.selectbox(
                            "特征标准化方法",
                            options=list(config.get_preprocessing_methods()['normalization_method'].items()),
                            format_func=lambda x: x[1],
                            index=0
                        )
                    
                    # 高级特征
                    with st.expander("高级特征选项", expanded=False):
                        adv_fe_col1, adv_fe_col2 = st.columns(2)
                        
                        with adv_fe_col1:
                            create_cyclical_features = st.checkbox("创建周期性特征", value=False,
                                help="将周期性时间特征（如月份、星期几）转换为循环特征")
                            
                            create_interaction_features = st.checkbox("创建交互特征", value=False,
                                help="创建特征之间的乘积作为新特征")
                        
                        with adv_fe_col2:
                            create_polynomial_features = st.checkbox("创建多项式特征", value=False,
                                help="创建现有特征的多项式变换")
                            
                            if create_polynomial_features:
                                poly_degree = st.slider("多项式次数", 2, 5, 2)
                            else:
                                poly_degree = None
                            
                            apply_pca = st.checkbox("应用PCA降维", value=False,
                                help="使用主成分分析减少特征维度")
                            
                            if apply_pca:
                                pca_components = st.slider("主成分数量", 5, 50, 10, 5)
                            else:
                                pca_components = None
                    
                    # 保存特征工程配置
                    if st.button("保存特征工程配置"):
                        st.session_state.feature_config = {
                            'enable_feature_engineering': enable_feature_engineering,
                            'create_date_features': create_date_features,
                            'create_lag_features': create_lag_features,
                            'lag_periods': lag_periods if create_lag_features else None,
                            'create_rolling_features': create_rolling_features,
                            'rolling_windows': rolling_windows if create_rolling_features else None,
                            'rolling_stats': rolling_stats if create_rolling_features else None,
                            'normalization': normalization[0],
                            'create_cyclical_features': create_cyclical_features,
                            'create_interaction_features': create_interaction_features,
                            'create_polynomial_features': create_polynomial_features,
                            'poly_degree': poly_degree,
                            'apply_pca': apply_pca,
                            'pca_components': pca_components
                        }
                        
                        show_info(
                            "特征工程配置已保存",
                            "特征工程配置已成功保存，请进入执行处理选项卡执行数据预处理。",
                            "success"
                        )
                else:
                    # 如果不启用特征工程，保存简单配置
                    if st.button("保存特征工程配置"):
                        st.session_state.feature_config = {
                            'enable_feature_engineering': False
                        }
                        
                        show_info(
                            "特征工程配置已保存",
                            "已禁用特征工程，将仅执行数据清洗。",
                            "warning"
                        )
        
        # 执行处理选项卡
        with preprocess_tabs[3]:
            st.subheader("执行数据预处理")
            st.write("应用之前配置的清洗和特征工程步骤处理数据。")
            
            # 检查是否已配置所有必要的步骤
            all_configured = (
                'column_config' in st.session_state and
                'cleaning_config' in st.session_state and
                'feature_config' in st.session_state
            )
            
            if not all_configured:
                show_info(
                    "配置不完整",
                    "请先完成所有配置步骤（列配置、数据清洗、特征工程）。",
                    "warning"
                )
            else:
                # 显示配置摘要
                st.subheader("配置摘要")
                
                summary_col1, summary_col2 = st.columns(2)
                
                with summary_col1:
                    st.write("**列配置**")
                    st.write(f"- 日期列: {st.session_state.column_config['date_column']}")
                    st.write(f"- 价格列: {st.session_state.column_config['price_column']}")
                    st.write(f"- 交货期列: {st.session_state.column_config['delivery_column']}")
                    
                    st.write("**数据清洗**")
                    st.write(f"- 缺失值处理: {config.get_preprocessing_methods()['missing_value_strategy'][st.session_state.cleaning_config['missing_strategy']]}")
                    st.write(f"- 异常值处理: {config.get_preprocessing_methods()['outlier_detection_method'][st.session_state.cleaning_config['outlier_strategy']]}")
                
                with summary_col2:
                    st.write("**特征工程**")
                    if st.session_state.feature_config['enable_feature_engineering']:
                        fe_features = []
                        if st.session_state.feature_config['create_date_features']:
                            fe_features.append("日期特征")
                        if st.session_state.feature_config['create_lag_features']:
                            fe_features.append("滞后特征")
                        if st.session_state.feature_config['create_rolling_features']:
                            fe_features.append("滚动统计特征")
                        if st.session_state.feature_config['create_cyclical_features']:
                            fe_features.append("周期性特征")
                        if st.session_state.feature_config['create_interaction_features']:
                            fe_features.append("交互特征")
                        if st.session_state.feature_config['create_polynomial_features']:
                            fe_features.append("多项式特征")
                        
                        st.write(f"- 启用特征: {', '.join(fe_features)}")
                        st.write(f"- 标准化方法: {config.get_preprocessing_methods()['normalization_method'][st.session_state.feature_config['normalization']]}")
                    else:
                        st.write("- 特征工程已禁用")
                
                # 执行预处理
                if st.button("执行数据预处理", use_container_width=True):
                    try:
                        with st.spinner("正在处理数据..."):
                            # 1. 数据清洗
                            # 替换类实例方法为直接函数调用
                            
                            # 设置列映射
                            column_mapping = {
                                'date_column': st.session_state.column_config['date_column'],
                                'price_column': st.session_state.column_config['price_column'],
                                'delivery_column': st.session_state.column_config['delivery_column']
                            }
                            
                            # 应用数据清洗 - 先处理缺失值
                            temp_data = handle_missing_values(
                                data.copy(),
                                method=st.session_state.cleaning_config['missing_strategy'],
                                exclude_cols=None
                            )
                            
                            # 然后处理异常值
                            cleaned_data = detect_outliers(
                                temp_data,
                                method=st.session_state.cleaning_config['outlier_strategy'],
                                columns=[st.session_state.column_config['price_column'],
                                        st.session_state.column_config['delivery_column']],
                                action="替换为上/下限"
                            )
                            
                            # 转换日期格式如果需要
                            if st.session_state.column_config['date_format'] and st.session_state.cleaning_config.get('convert_types', True):
                                try:
                                    date_col = st.session_state.column_config['date_column']
                                    cleaned_data[date_col] = pd.to_datetime(
                                        cleaned_data[date_col],
                                        format=st.session_state.column_config['date_format']
                                    )
                                except Exception as e:
                                    logger.warning(f"日期转换失败: {str(e)}")
                            
                            # 2. 特征工程 (如果启用)
                            if st.session_state.feature_config['enable_feature_engineering']:
                                # 替换类实例方法为直接函数调用
                                
                                # 应用特征工程 - 分步骤调用特征工程函数
                                processed_data = cleaned_data.copy()
                                
                                # 1. 创建时间特征（如果启用）
                                if st.session_state.feature_config['create_date_features']:
                                    processed_data = create_time_features(
                                        processed_data,
                                        date_col=st.session_state.column_config['date_column']
                                    )
                                
                                # 2. 创建滞后特征（如果启用）
                                if st.session_state.feature_config['create_lag_features']:
                                    target_cols = [st.session_state.column_config['price_column'],
                                                  st.session_state.column_config['delivery_column']]
                                    processed_data = create_lag_features(
                                        processed_data,
                                        target_cols=target_cols,
                                        periods=st.session_state.feature_config['lag_periods'],
                                        date_col=st.session_state.column_config['date_column']
                                    )
                                
                                # 3. 标准化特征（如果需要）
                                if st.session_state.feature_config['normalization'] != 'none':
                                    # 将normalization参数映射到标准化方法
                                    norm_method_map = {
                                        'standardize': 'Z-score标准化',
                                        'minmax': 'Min-Max归一化',
                                        'robust': 'Robust标准化'
                                    }
                                    norm_method = norm_method_map.get(
                                        st.session_state.feature_config['normalization'],
                                        'Z-score标准化'
                                    )
                                    
                                    processed_data = normalize_features(
                                        processed_data,
                                        method=norm_method
                                    )
                            else:
                                processed_data = cleaned_data
                            
                            # 保存处理结果到 session_state
                            st.session_state.processed_data = processed_data
                            
                            # 记录特征信息
                            new_features = [col for col in processed_data.columns 
                                            if col not in data.columns]
                            
                            st.session_state.features = {
                                'original_columns': data.columns.tolist(),
                                'processed_columns': processed_data.columns.tolist(),
                                'new_features': new_features,
                                'feature_config': st.session_state.feature_config,
                                'column_mapping': column_mapping
                            }
                            
                            logger.info(f"数据预处理成功: 从{data.shape}处理到{processed_data.shape}")
                            show_info(
                                "数据预处理成功",
                                f"原始数据: {data.shape[0]}行, {data.shape[1]}列 → 处理后: {processed_data.shape[0]}行, {processed_data.shape[1]}列",
                                "success"
                            )
                    except Exception as e:
                        logger.error(f"数据预处理出错: {str(e)}")
                        show_info(
                            "处理失败",
                            f"数据预处理出错: {str(e)}",
                            "error"
                        )
                
                # 显示处理结果
                if 'processed_data' in st.session_state and st.session_state.processed_data is not None:
                    processed_data = st.session_state.processed_data
                    
                    st.subheader("处理后的数据")
                    
                    # 数据大小和更改摘要
                    change_col1, change_col2, change_col3, change_col4 = st.columns(4)
                    
                    with change_col1:
                        st.metric("处理后行数", f"{processed_data.shape[0]:,}")
                    with change_col2:
                        st.metric("处理后列数", str(processed_data.shape[1]),
                                 delta=f"+{processed_data.shape[1] - data.shape[1]}" if processed_data.shape[1] > data.shape[1] else None)
                    with change_col3:
                        missing_before = data.isna().sum().sum()
                        missing_after = processed_data.isna().sum().sum()
                        st.metric("缺失值数量", missing_after, delta=f"{missing_after - missing_before}")
                    with change_col4:
                        st.metric("新增特征", len(st.session_state.features['new_features']))
                    
                    # 数据预览
                    with st.expander("预览处理后的数据", expanded=True):
                        st.dataframe(processed_data.head(10), use_container_width=True)
                    
                    # 新特征列表
                    if st.session_state.features['new_features']:
                        with st.expander("新增特征列表", expanded=True):
                            # 按特征类型分组
                            date_features = [f for f in st.session_state.features['new_features'] 
                                            if any(k in f for k in ['year', 'month', 'day', 'week', 'quarter', '年', '月', '日', '周', '季度'])]
                            lag_features = [f for f in st.session_state.features['new_features'] 
                                           if 'lag' in f.lower() or '滞后' in f]
                            rolling_features = [f for f in st.session_state.features['new_features'] 
                                               if any(k in f.lower() for k in ['roll', 'ma', 'std', 'min', 'max', 'mean', '移动', '滚动'])]
                            other_features = [f for f in st.session_state.features['new_features'] 
                                             if f not in date_features + lag_features + rolling_features]
                            
                            feature_cols1, feature_cols2 = st.columns(2)
                            
                            with feature_cols1:
                                if date_features:
                                    st.write("**日期特征:**")
                                    st.write(", ".join(date_features))
                                
                                if lag_features:
                                    st.write("**滞后特征:**")
                                    st.write(", ".join(lag_features))
                            
                            with feature_cols2:
                                if rolling_features:
                                    st.write("**滚动统计特征:**")
                                    st.write(", ".join(rolling_features))
                                
                                if other_features:
                                    st.write("**其他特征:**")
                                    st.write(", ".join(other_features))
                    
                    # 保存数据选项
                    with st.expander("保存处理后的数据", expanded=False):
                        save_col1, save_col2, save_col3 = st.columns(3)
                        
                        with save_col1:
                            if st.button("导出为CSV"):
                                csv_data = export_data_to_csv(processed_data)
                                st.download_button(
                                    "下载CSV文件",
                                    csv_data,
                                    file_name=f"processed_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                    mime="text/csv"
                                )
                        
                        with save_col2:
                            if st.button("导出为Excel"):
                                excel_data = export_data_to_excel(processed_data)
                                st.download_button(
                                    "下载Excel文件",
                                    excel_data,
                                    file_name=f"processed_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                                )
                        
                        with save_col3:
                            if st.button("保存处理配置"):
                                config_data = {
                                    'column_config': st.session_state.column_config,
                                    'cleaning_config': st.session_state.cleaning_config,
                                    'feature_config': st.session_state.feature_config
                                }
                                config_json = json.dumps(config_data, indent=2)
                                st.download_button(
                                    "下载配置文件",
                                    config_json,
                                    file_name=f"preprocessing_config_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                                    mime="application/json"
                                )

# 数据可视化页面
elif page == "数据可视化":
    st.header("数据可视化")
    
    if st.session_state.data is None:
        show_info(
            "暂无数据",
            "请先在数据管理页面加载数据。",
            "warning"
        )
    else:
        # 选择使用原始数据还是处理后的数据
        data_source = "原始数据"
        if st.session_state.processed_data is not None:
            data_source = st.radio(
                "选择数据源",
                ["原始数据", "处理后的数据"],
                horizontal=True
            )
        
        # 确定要使用的数据
        if data_source == "处理后的数据" and st.session_state.processed_data is not None:
            data = st.session_state.processed_data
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
        viz_tabs = st.tabs([
            "时间序列分析", "相关性分析", "分布分析",
            "季节性分解", "多维分析"
        ])
        
        # 时间序列分析选项卡
        with viz_tabs[0]:
            st.subheader("时间序列分析")
            
            if date_column is None:
                show_info(
                    "缺少日期列",
                    "未检测到日期列，无法进行时间序列分析。",
                    "warning"
                )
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
                
                # 时间范围选择器
                try:
                    # 确保日期列是日期类型
                    if not pd.api.types.is_datetime64_dtype(data[date_column]):
                        data[date_column] = pd.to_datetime(data[date_column])
                    
                    min_date = data[date_column].min()
                    max_date = data[date_column].max()
                    
                    date_range = st.slider(
                        "选择时间范围",
                        min_value=min_date,
                        max_value=max_date,
                        value=(min_date, max_date)
                    )
                    
                    # 过滤数据
                    filtered_data = data[(data[date_column] >= date_range[0]) & 
                                         (data[date_column] <= date_range[1])]
                except Exception as e:
                    st.error(f"处理日期数据时出错：{str(e)}")
                    filtered_data = data
                
                # 绘制时间序列曲线
                if value_columns:
                    try:
                        # 根据需要进行时间聚合
                        if resample != "无":
                            freq_map = {"日": "D", "周": "W", "月": "M", "季": "Q", "年": "Y"}
                            freq = freq_map[resample]
                            
                            # 确保日期列是日期类型
                            if not pd.api.types.is_datetime64_dtype(filtered_data[date_column]):
                                filtered_data[date_column] = pd.to_datetime(filtered_data[date_column])
                            
                            # 设置日期索引
                            plot_data = filtered_data.set_index(date_column)
                            
                            # 按指定频率重采样并计算均值
                            plot_data = plot_data[value_columns].resample(freq).mean().reset_index()
                        else:
                            plot_data = filtered_data
                        
                        # 使用自定义函数绘制时间序列图
                        fig = plot_time_series(
                            plot_data,
                            date_col=date_column if resample == "无" else plot_data.columns[0],
                            value_cols=value_columns,
                            title="时间序列趋势分析"
                        )
                        
                        # 保存并显示图表
                        save_figure(fig, '时间序列分析')
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # 显示平均值和增长率
                        with st.expander("时间序列统计信息", expanded=False):
                            stat_cols = st.columns(len(value_columns))
                            
                            for i, col in enumerate(value_columns):
                                with stat_cols[i]:
                                    st.markdown(f"**{col}**")
                                    
                                    if resample == "无":
                                        avg_value = filtered_data[col].mean()
                                        min_value = filtered_data[col].min()
                                        max_value = filtered_data[col].max()
                                        
                                        first_value = filtered_data.iloc[0][col]
                                        last_value = filtered_data.iloc[-1][col]
                                        
                                        growth = (last_value - first_value) / first_value * 100 if first_value != 0 else 0
                                    else:
                                        avg_value = plot_data[col].mean()
                                        min_value = plot_data[col].min()
                                        max_value = plot_data[col].max()
                                        
                                        first_value = plot_data.iloc[0][col]
                                        last_value = plot_data.iloc[-1][col]
                                        
                                        growth = (last_value - first_value) / first_value * 100 if first_value != 0 else 0
                                    
                                    st.metric("平均值", f"{avg_value:.2f}")
                                    st.metric("最小值", f"{min_value:.2f}")
                                    st.metric("最大值", f"{max_value:.2f}")
                                    st.metric("增长率", f"{growth:.2f}%", delta=f"{growth:.2f}%")
                    except Exception as e:
                        logger.error(f"创建时间序列图表时出错：{str(e)}")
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
                    # 使用自定义函数绘制相关性热图
                    fig = plot_correlation(
                        data,
                        columns=corr_columns,
                        method=corr_method,
                        title=f"特征相关性分析 ({corr_method})"
                    )
                    
                    # 保存并显示图表
                    save_figure(fig, '相关性分析')
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # 显示相关性矩阵
                    with st.expander("相关性矩阵", expanded=False):
                        corr_matrix = data[corr_columns].corr(method=corr_method).round(2)
                        st.dataframe(corr_matrix, use_container_width=True)
                        
                        # 突出显示较强的相关关系
                        strong_corr = []
                        for i in range(len(corr_columns)):
                            for j in range(i+1, len(corr_columns)):
                                col1, col2 = corr_columns[i], corr_columns[j]
                                corr_value = corr_matrix.loc[col1, col2]
                                if abs(corr_value) > 0.5:  # 相关系数绝对值大于0.5
                                    strong_corr.append({
                                        "变量1": col1,
                                        "变量2": col2,
                                        "相关系数": corr_value,
                                        "关系": "正相关" if corr_value > 0 else "负相关"
                                    })
                        
                        if strong_corr:
                            st.markdown("**较强的相关关系:**")
                            st.dataframe(pd.DataFrame(strong_corr))
                except Exception as e:
                    logger.error(f"创建相关性分析图表时出错：{str(e)}")
                    st.error(f"创建相关性分析图表时出错：{str(e)}")
            else:
                st.warning("请选择至少两个数值列进行相关性分析")
        
        # 分布分析选项卡
        with viz_tabs[2]:
            st.subheader("分布分析")
            
            # 分布分析配置
            dist_col1, dist_col2 = st.columns([3, 1])
            
            with dist_col1:
                # 选择要分析的列
                dist_column = st.selectbox(
                    "选择要分析的列",
                    options=[col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])],
                    index=0 if [col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])] else None
                )
            
            with dist_col2:
                # 分组列
                group_options = ["无"] + [col for col in data.columns
                                         if col != dist_column and data[col].nunique() < 10]
                group_column = st.selectbox("分组列 (可选)", options=group_options, index=0)
                group_column = None if group_column == "无" else group_column
            
            # 绘制分布图
            if dist_column:
                dist_viz_types = ["直方图与密度曲线", "箱线图", "经验累积分布函数"]
                dist_viz_type = st.radio("选择可视化类型", dist_viz_types, horizontal=True)
                
                try:
                    if dist_viz_type == "直方图与密度曲线":
                        # 使用自定义函数绘制分布图
                        fig = plot_distribution(
                            data,
                            column=dist_column,
                            title=f"{dist_column}的分布"
                        )
                        
                    elif dist_viz_type == "箱线图":
                        # 使用自定义函数绘制箱线图
                        fig = plot_boxplot(
                            data,
                            columns=[dist_column],
                            group_by=group_column,
                            title=f"{dist_column}的箱线图分析"
                        )
                        
                    elif dist_viz_type == "经验累积分布函数":
                        # 创建ECDF图
                        if group_column:
                            groups = data[group_column].unique()
                            fig = go.Figure()
                            
                            for group in groups:
                                group_data = data[data[group_column] == group]
                                x = np.sort(group_data[dist_column].dropna())
                                y = np.arange(1, len(x)+1) / len(x)
                                
                                fig.add_trace(go.Scatter(
                                    x=x, y=y, mode='lines', name=f'{group}'
                                ))
                                
                            fig.update_layout(
                                title=f"{dist_column}的ECDF (按{group_column}分组)",
                                xaxis_title=dist_column,
                                yaxis_title="累积概率",
                                template="plotly_white"
                            )
                        else:
                            x = np.sort(data[dist_column].dropna())
                            y = np.arange(1, len(x)+1) / len(x)
                            
                            fig = go.Figure()
                            fig.add_trace(go.Scatter(
                                x=x, y=y, mode='lines', name='ECDF'
                            ))
                            
                            fig.update_layout(
                                title=f"{dist_column}的经验累积分布函数",
                                xaxis_title=dist_column,
                                yaxis_title="累积概率",
                                template="plotly_white"
                            )
                    
                    # 保存并显示图表
                    save_figure(fig, '分布分析')
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # 显示统计信息
                    with st.expander("统计信息", expanded=True):
                        if group_column:
                            # 按组显示统计信息
                            grouped_stats = data.groupby(group_column)[dist_column].describe().reset_index()
                            st.dataframe(grouped_stats, use_container_width=True)
                            
                            # 方差分析
                            try:
                                from scipy import stats
                                groups = [data[data[group_column] == group][dist_column].dropna()
                                          for group in data[group_column].unique()]
                                
                                if all(len(g) > 0 for g in groups):
                                    f_stat, p_val = stats.f_oneway(*groups)
                                    
                                    st.markdown("**组间差异分析 (ANOVA)**")
                                    st.markdown(f"F统计量: {f_stat:.4f}")
                                    st.markdown(f"P值: {p_val:.4f}")
                                    st.markdown(f"结论: 组间{'存在' if p_val < 0.05 else '不存在'}显著差异 (α=0.05)")
                            except Exception as e:
                                logger.warning(f"计算ANOVA时出错: {str(e)}")
                        else:
                            # 显示整体统计信息
                            stats_df = pd.DataFrame({
                                '统计量': ['计数', '均值', '标准差', '最小值', '25%分位数', '中位数', '75%分位数', '最大值'],
                                '值': [
                                    data[dist_column].count(),
                                    data[dist_column].mean(),
                                    data[dist_column].std(),
                                    data[dist_column].min(),
                                    data[dist_column].quantile(0.25),
                                    data[dist_column].median(),
                                    data[dist_column].quantile(0.75),
                                    data[dist_column].max()
                                ]
                            })
                            
                            st.dataframe(stats_df, use_container_width=True)
                            
                            # 检查正态性
                            try:
                                from scipy import stats
                                
                                # Shapiro-Wilk测试
                                sample = data[dist_column].dropna()
                                if len(sample) > 3 and len(sample) <= 5000:  # Shapiro-Wilk仅适用于3到5000个样本
                                    sw_stat, sw_p = stats.shapiro(sample)
                                    
                                    st.markdown("**正态性检验 (Shapiro-Wilk)**")
                                    st.markdown(f"W统计量: {sw_stat:.4f}")
                                    st.markdown(f"P值: {sw_p:.4f}")
                                    st.markdown(f"结论: 数据{'不服从' if sw_p < 0.05 else '可能服从'}正态分布 (α=0.05)")
                            except Exception as e:
                                logger.warning(f"正态性检验时出错: {str(e)}")
                except Exception as e:
                    logger.error(f"创建分布分析图表时出错：{str(e)}")
                    st.error(f"创建分布分析图表时出错：{str(e)}")
            else:
                st.warning("请选择一个数值列进行分布分析")
        
        # 季节性分解选项卡
        with viz_tabs[3]:
            st.subheader("季节性分解")
            
            if date_column is None:
                st.warning("未检测到日期列，无法进行季节性分解")
            else:
                # 季节性分解配置
                seasonal_col1, seasonal_col2 = st.columns(2)
                
                with seasonal_col1:
                    # 选择要分析的列
                    seasonal_column = st.selectbox(
                        "选择要分析的列",
                        options=[col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])],
                        index=0 if [col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])] else None,
                        key="seasonal_column"
                    )
                
                with seasonal_col2:
                    # 季节性周期
                    if data[date_column].nunique() > 4:
                        freq_options = ["自动检测", "7天 (周)", "30天 (月)", "90天 (季)", "365天 (年)"]
                        selected_freq = st.selectbox("季节性周期", options=freq_options, index=0)
                        
                        if selected_freq == "自动检测":
                            period = None
                        else:
                            period_map = {"7天 (周)": 7, "30天 (月)": 30, "90天 (季)": 90, "365天 (年)": 365}
                            period = period_map[selected_freq]
                    else:
                        st.warning("数据点不足以进行季节性分解")
                        period = None
                
                # 绘制季节性分解图
                if seasonal_column and date_column and period is not None:
                    try:
                        # 确保日期列是日期时间类型
                        if not pd.api.types.is_datetime64_dtype(data[date_column]):
                            data[date_column] = pd.to_datetime(data[date_column])
                        
                        # 使用自定义函数绘制季节性分解图
                        fig = plot_seasonal_decomposition(
                            data,
                            date_col=date_column,
                            value_col=seasonal_column,
                            period=period,
                            title=f"{seasonal_column}的季节性分解"
                        )
                        
                        # 保存并显示图表
                        save_figure(fig, '季节性分解')
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # 显示季节性分析结果
                        with st.expander("季节性分析解读", expanded=True):
                            st.markdown("""
                            **季节性分解解读:**
                            
                            - **趋势成分**: 显示数据的长期变化趋势，不包括季节性波动和噪声。
                            - **季节性成分**: 显示周期性的波动模式，例如每周、每月或每年重复出现的模式。
                            - **残差成分**: 显示去除趋势和季节性成分后的随机波动，通常代表噪声或不可预测部分。
                            
                            **如何利用这些信息:**
                            
                            - 了解数据的长期趋势可以帮助预测未来的总体方向
                            - 识别季节性模式可以帮助更好地规划库存和采购
                            - 残差分析可以发现异常值和特殊事件的影响
                            """)
                    except Exception as e:
                        logger.error(f"创建季节性分解图表时出错：{str(e)}")
                        st.error(f"创建季节性分解图表时出错：{str(e)}")
                else:
                    if seasonal_column and date_column:
                        st.info("请选择季节性周期，或确保数据点数量足够")
                    else:
                        st.warning("请选择数值列和日期列进行季节性分解")
        
        # 多维分析选项卡
        with viz_tabs[4]:
            st.subheader("多维分析")
            
            # 多维分析配置
            multi_analysis_type = st.radio(
                "分析类型",
                ["散点矩阵", "热力图", "3D散点图", "平行坐标图"],
                horizontal=True
            )
            
            if multi_analysis_type == "散点矩阵":
                # 散点矩阵配置
                scatter_col1, scatter_col2 = st.columns(2)
                
                with scatter_col1:
                    # 选择要分析的列
                    scatter_columns = st.multiselect(
                        "选择要分析的列 (2-5个)",
                        options=[col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])],
                        default=[col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])][:3]
                    )
                
                with scatter_col2:
                    # 颜色分组列
                    color_options = ["无"] + [col for col in data.columns if data[col].nunique() < 10]
                    color_column = st.selectbox("颜色分组列", options=color_options, index=0)
                    color_column = None if color_column == "无" else color_column
                
                # 绘制散点矩阵
                if scatter_columns and len(scatter_columns) >= 2:
                    try:
                        # 使用自定义函数绘制散点矩阵
                        fig = plot_scatter_matrix(
                            data,
                            columns=scatter_columns,
                            color=color_column,
                            title="特征散点矩阵"
                        )
                        
                        # 保存并显示图表
                        save_figure(fig, '散点矩阵')
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        logger.error(f"创建散点矩阵图表时出错：{str(e)}")
                        st.error(f"创建散点矩阵图表时出错：{str(e)}")
                else:
                    st.warning("请选择2-5个数值列进行散点矩阵分析")
            
            elif multi_analysis_type == "热力图":
                # 热力图配置
                heatmap_col1, heatmap_col2 = st.columns(2)
                
                with heatmap_col1:
                    # 选择X轴和Y轴
                    x_col_options = [col for col in data.columns if data[col].nunique() < 50]
                    x_column = st.selectbox("X轴 (类别)", options=x_col_options if x_col_options else data.columns)
                    
                    y_col_options = [col for col in data.columns if col != x_column and data[col].nunique() < 50]
                    y_column = st.selectbox("Y轴 (类别)", options=y_col_options if y_col_options else [c for c in data.columns if c != x_column])
                
                with heatmap_col2:
                    # 选择数值列和聚合方法
                    value_column = st.selectbox(
                        "数值列",
                        options=[col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])]
                    )
                    
                    agg_method = st.selectbox(
                        "聚合方法",
                        options=["平均值", "总和", "计数", "最大值", "最小值"],
                        format_func=lambda x: {"平均值": "平均值", "总和": "总和", "计数": "计数", "最大值": "最大值", "最小值": "最小值"}[x]
                    )
                    
                    agg_func = {"平均值": "mean", "总和": "sum", "计数": "count", "最大值": "max", "最小值": "min"}[agg_method]
                
                # 绘制热力图
                if x_column and y_column and value_column:
                    try:
                        # 创建透视表
                        pivot_data = pd.pivot_table(
                            data,
                            values=value_column,
                            index=y_column,
                            columns=x_column,
                            aggfunc=agg_func,
                            fill_value=0
                        )
                        
                        # 创建热力图
                        fig = go.Figure(data=go.Heatmap(
                            z=pivot_data.values,
                            x=pivot_data.columns,
                            y=pivot_data.index,
                            colorscale='Viridis',
                            colorbar=dict(title=f"{value_column} ({agg_method})"),
                            hoverongaps=False
                        ))
                        
                        fig.update_layout(
                            title=f"{value_column}的热力图 (按{x_column}和{y_column}分组)",
                            xaxis_title=x_column,
                            yaxis_title=y_column,
                            template="plotly_white"
                        )
                        
                        # 保存并显示图表
                        save_figure(fig, '热力图')
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        logger.error(f"创建热力图时出错：{str(e)}")
                        st.error(f"创建热力图时出错：{str(e)}")
                else:
                    st.warning("请选择X轴、Y轴和数值列进行热力图分析")
            
            elif multi_analysis_type == "3D散点图":
                # 3D散点图配置
                scatter3d_col1, scatter3d_col2 = st.columns(2)
                
                with scatter3d_col1:
                    # 选择X、Y、Z轴
                    num_cols = [col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])]
                    
                    if len(num_cols) >= 3:
                        x_column_3d = st.selectbox("X轴", options=num_cols, index=0)
                        
                        y_options_3d = [col for col in num_cols if col != x_column_3d]
                        y_column_3d = st.selectbox("Y轴", options=y_options_3d, index=0)
                        
                        z_options_3d = [col for col in num_cols if col != x_column_3d and col != y_column_3d]
                        z_column_3d = st.selectbox("Z轴", options=z_options_3d, index=0)
                    else:
                        st.warning("需要至少3个数值列进行3D散点图分析")
                        x_column_3d = y_column_3d = z_column_3d = None
                
                with scatter3d_col2:
                    # 颜色和大小
                    color_options_3d = ["无"] + [col for col in data.columns]
                    color_column_3d = st.selectbox("颜色", options=color_options_3d, index=0, key="color_3d")
                    color_column_3d = None if color_column_3d == "无" else color_column_3d
                    
                    size_options_3d = ["无"] + [col for col in num_cols]
                    size_column_3d = st.selectbox("大小", options=size_options_3d, index=0)
                    size_column_3d = None if size_column_3d == "无" else size_column_3d
                
                # 绘制3D散点图
                if x_column_3d and y_column_3d and z_column_3d:
                    try:
                        # 创建3D散点图
                        if color_column_3d:
                            fig = px.scatter_3d(
                                data,
                                x=x_column_3d,
                                y=y_column_3d,
                                z=z_column_3d,
                                color=color_column_3d,
                                size=size_column_3d,
                                opacity=0.7,
                                title="3D散点图"
                            )
                        else:
                            fig = px.scatter_3d(
                                data,
                                x=x_column_3d,
                                y=y_column_3d,
                                z=z_column_3d,
                                size=size_column_3d,
                                opacity=0.7,
                                title="3D散点图"
                            )
                        
                        fig.update_layout(template="plotly_white")
                        
                        # 保存并显示图表
                        save_figure(fig, '3D散点图')
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        logger.error(f"创建3D散点图时出错：{str(e)}")
                        st.error(f"创建3D散点图时出错：{str(e)}")
                else:
                    st.warning("请选择X轴、Y轴和Z轴进行3D散点图分析")
            
            elif multi_analysis_type == "平行坐标图":
                # 平行坐标图配置
                parallel_cols = st.multiselect(
                    "选择要包含的维度 (建议3-7个)",
                    options=data.columns.tolist(),
                    default=[col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])][:5]
                )
                
                color_options_parallel = ["无"] + [col for col in data.columns if data[col].nunique() < 10]
                color_column_parallel = st.selectbox("颜色分组列", options=color_options_parallel, index=0, key="color_parallel")
                color_column_parallel = None if color_column_parallel == "无" else color_column_parallel
                
                # 绘制平行坐标图
                if parallel_cols and len(parallel_cols) >= 2:
                    try:
                        # 创建平行坐标图
                        if color_column_parallel:
                            fig = px.parallel_coordinates(
                                data,
                                dimensions=parallel_cols,
                                color=color_column_parallel,
                                title="平行坐标图"
                            )
                        else:
                            fig = px.parallel_coordinates(
                                data,
                                dimensions=parallel_cols,
                                title="平行坐标图"
                            )
                        
                        # 保存并显示图表
                        save_figure(fig, '平行坐标图')
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        logger.error(f"创建平行坐标图时出错：{str(e)}")
                        st.error(f"创建平行坐标图时出错：{str(e)}")
                else:
                    st.warning("请选择至少2个维度进行平行坐标图分析")

# 模型训练页面
elif page == "模型训练":
    st.header("模型训练")
    
    if st.session_state.processed_data is None:
        show_info(
            "暂无处理后的数据",
            "请先在数据预处理页面处理数据。",
            "warning"
        )
    else:
        # 创建选项卡
        train_tabs = st.tabs(["模型配置", "特征选择", "训练与评估", "模型比较"])
        
        # 模型配置选项卡
        with train_tabs[0]:
            st.subheader("模型配置")
            
            # 获取特征信息
            if 'features' not in st.session_state or not st.session_state.features:
                show_info(
                    "特征信息不可用",
                    "请先在数据预处理页面进行数据处理。",
                    "warning"
                )
            else:
                # 基本配置
                model_col1, model_col2 = st.columns(2)
                
                with model_col1:
                    # 目标变量
                    target_options = ["价格", "交货期", "价格和交货期"]
                    
                    # 获取价格和交货期列名
                    if 'column_mapping' in st.session_state.features:
                        price_column = st.session_state.features['column_mapping']['price_column']
                        delivery_column = st.session_state.features['column_mapping']['delivery_column']
                    else:
                        price_cols = [col for col in st.session_state.processed_data.columns if '价格' in col or 'price' in col.lower()]
                        price_column = price_cols[0] if price_cols else None
                        
                        delivery_cols = [col for col in st.session_state.processed_data.columns if '交货期' in col or 'delivery' in col.lower()]
                        delivery_column = delivery_cols[0] if delivery_cols else None
                    
                    prediction_target = st.selectbox(
                        "预测目标",
                        options=target_options,
                        index=2
                    )
                    
                    # 测试集大小
                    test_size = st.slider("测试集大小", 0.1, 0.5, 0.2, 0.05)
                    
                    # 评估指标
                    eval_metrics = st.multiselect(
                        "评估指标",
                        options=["MAE", "MSE", "RMSE", "R²", "MAPE"],
                        default=["MAE", "RMSE", "R²"]
                    )
                
                with model_col2:
                    # 随机种子
                    random_seed = st.number_input("随机种子", value=42, min_value=0, max_value=9999)
                    
                    # 交叉验证
                    use_cv = st.checkbox("使用交叉验证", value=True)
                    
                    if use_cv:
                        cv_folds = st.slider("交叉验证折数", 2, 10, 5)
                    else:
                        cv_folds = None
                
                # 价格模型配置
                if prediction_target in ["价格", "价格和交货期"]:
                    st.subheader("价格预测模型")
                    
                    price_model_col1, price_model_col2 = st.columns(2)
                    
                    with price_model_col1:
                        # 模型选择
                        available_algorithms = config.get_available_algorithms()
                        price_model_type = st.selectbox(
                            "价格模型类型",
                            options=list(available_algorithms.items()),
                            format_func=lambda x: x[1],
                            index=5  # 默认选择随机森林
                        )
                    
                    with price_model_col2:
                        # 超参数调优
                        price_tune_hyperparams = st.checkbox("启用超参数调优 (价格模型)", value=True)
                        
                        if price_tune_hyperparams:
                            price_tuning_method = st.selectbox(
                                "调优方法 (价格模型)",
                                options=["grid", "random", "bayesian"],
                                format_func=lambda x: {"grid": "网格搜索", "random": "随机搜索", "bayesian": "贝叶斯优化"}[x],
                                index=1
                            )
                            
                            price_tuning_iterations = st.slider("调优迭代次数 (价格模型)", 10, 100, 30, 10)
                        else:
                            price_tuning_method = None
                            price_tuning_iterations = None
                    
                    # 高级模型参数
                    with st.expander("高级模型参数 (价格模型)", expanded=False):
                        # 获取所选模型的默认参数
                        default_params = config.get_default_hyperparameters(price_model_type[0])
                        
                        # 动态创建参数输入
                        price_params = {}
                        
                        if default_params:
                            param_cols = st.columns(2)
                            
                            for i, (param_name, param_default) in enumerate(default_params.items()):
                                col_idx = i % 2
                                
                                with param_cols[col_idx]:
                                    if isinstance(param_default, bool):
                                        price_params[param_name] = st.checkbox(
                                            f"{param_name}",
                                            value=param_default
                                        )
                                    elif isinstance(param_default, int):
                                        price_params[param_name] = st.number_input(
                                            f"{param_name}",
                                            value=param_default,
                                            min_value=0
                                        )
                                    elif isinstance(param_default, float):
                                        price_params[param_name] = st.number_input(
                                            f"{param_name}",
                                            value=param_default,
                                            min_value=0.0,
                                            format="%.4f"
                                        )
                                    elif isinstance(param_default, str):
                                        price_params[param_name] = st.text_input(
                                            f"{param_name}",
                                            value=param_default
                                        )
                                    else:
                                        st.write(f"{param_name}: 不支持的参数类型")
                
                # 交货期模型配置
                if prediction_target in ["交货期", "价格和交货期"]:
                    st.subheader("交货期预测模型")
                    
                    delivery_model_col1, delivery_model_col2 = st.columns(2)
                    
                    with delivery_model_col1:
                        # 模型选择
                        available_algorithms = config.get_available_algorithms()
                        delivery_model_type = st.selectbox(
                            "交货期模型类型",
                            options=list(available_algorithms.items()),
                            format_func=lambda x: x[1],
                            index=7  # 默认选择XGBoost
                        )
                    
                    with delivery_model_col2:
                        # 超参数调优
                        delivery_tune_hyperparams = st.checkbox("启用超参数调优 (交货期模型)", value=True)
                        
                        if delivery_tune_hyperparams:
                            delivery_tuning_method = st.selectbox(
                                "调优方法 (交货期模型)",
                                options=["grid", "random", "bayesian"],
                                format_func=lambda x: {"grid": "网格搜索", "random": "随机搜索", "bayesian": "贝叶斯优化"}[x],
                                index=1
                            )
                            
                            delivery_tuning_iterations = st.slider("调优迭代次数 (交货期模型)", 10, 100, 30, 10)
                        else:
                            delivery_tuning_method = None
                            delivery_tuning_iterations = None
                    
                    # 高级模型参数
                    with st.expander("高级模型参数 (交货期模型)", expanded=False):
                        # 获取所选模型的默认参数
                        default_params = config.get_default_hyperparameters(delivery_model_type[0])
                        
                        # 动态创建参数输入
                        delivery_params = {}
                        
                        if default_params:
                            param_cols = st.columns(2)
                            
                            for i, (param_name, param_default) in enumerate(default_params.items()):
                                col_idx = i % 2
                                
                                with param_cols[col_idx]:
                                    if isinstance(param_default, bool):
                                        delivery_params[param_name] = st.checkbox(
                                            f"{param_name}",
                                            value=param_default,
                                            key=f"delivery_{param_name}"
                                        )
                                    elif isinstance(param_default, int):
                                        delivery_params[param_name] = st.number_input(
                                            f"{param_name}",
                                            value=param_default,
                                            min_value=0,
                                            key=f"delivery_{param_name}"
                                        )
                                    elif isinstance(param_default, float):
                                        delivery_params[param_name] = st.number_input(
                                            f"{param_name}",
                                            value=param_default,
                                            min_value=0.0,
                                            format="%.4f",
                                            key=f"delivery_{param_name}"
                                        )
                                    elif isinstance(param_default, str):
                                        delivery_params[param_name] = st.text_input(
                                            f"{param_name}",
                                            value=param_default,
                                            key=f"delivery_{param_name}"
                                        )
                                    else:
                                        st.write(f"{param_name}: 不支持的参数类型")