#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
价格与交货期预测系统 - 预测分析模块

提供预测分析的页面组件，整合预测可视化和导出功能。
用于在Streamlit应用中创建预测分析页面。
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import tempfile
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 导入自定义模块
from app.visualization.prediction_viz import (
    plot_predictions, plot_interactive_forecast, plot_forecast,
    export_prediction_chart, export_predictions_to_csv, export_predictions_to_excel,
    generate_prediction_report
)
from app.utils.export import get_download_link

def render_prediction_page():
    """
    渲染预测分析页面
    """
    st.header("预测分析")
    
    # 检查是否有预测结果
    if 'prediction_results' not in st.session_state or st.session_state.prediction_results is None:
        st.warning("请先在\"模型训练\"页面训练模型并生成预测结果。")
        
        # 如果有处理后的数据，提供快速预测选项
        if 'processed_data' in st.session_state and st.session_state.processed_data is not None:
            with st.expander("使用简单模型生成示例预测", expanded=False):
                st.info("这将使用简单的时间序列模型生成示例预测，仅用于演示。")
                
                # 获取日期列、价格列和交货期列
                if 'column_config' in st.session_state:
                    date_col = st.session_state.column_config.get('date_column')
                    price_col = st.session_state.column_config.get('price_column')
                    delivery_col = st.session_state.column_config.get('delivery_column')
                else:
                    # 尝试从数据中推断
                    data = st.session_state.processed_data
                    date_cols = [col for col in data.columns if '日期' in col or 'date' in col.lower()]
                    price_cols = [col for col in data.columns if '价格' in col or 'price' in col.lower()]
                    delivery_cols = [col for col in data.columns if '交货期' in col or 'delivery' in col.lower()]
                    
                    date_col = date_cols[0] if date_cols else None
                    price_col = price_cols[0] if price_cols else None
                    delivery_col = delivery_cols[0] if delivery_cols else None
                
                if date_col and (price_col or delivery_col):
                    horizon = st.slider("预测天数", 7, 90, 30, 1)
                    
                    if st.button("生成示例预测"):
                        with st.spinner("正在生成示例预测..."):
                            # 准备数据
                            data = st.session_state.processed_data.copy()
                            
                            # 确保日期列是日期时间类型
                            if not pd.api.types.is_datetime64_dtype(data[date_col]):
                                data[date_col] = pd.to_datetime(data[date_col])
                            
                            # 获取最后日期
                            last_date = data[date_col].max()
                            
                            # 创建未来日期
                            future_dates = [last_date + timedelta(days=i+1) for i in range(horizon)]
                            
                            # 创建预测数据框
                            predictions = pd.DataFrame({date_col: future_dates})
                            
                            # 简单的时间序列预测
                            window = min(30, len(data))
                            
                            # 预测价格
                            if price_col:
                                # 计算简单趋势
                                avg_price = data[price_col].tail(window).mean()
                                price_values = data[price_col].tail(window).values
                                price_trend = (price_values[-1] - price_values[0]) / (window - 1) if window > 1 else 0
                                
                                # 添加季节性
                                price_std = data[price_col].tail(window).std()
                                price_seasonal = np.sin(np.linspace(0, 2*np.pi, horizon)) * price_std * 0.5
                                
                                # 生成预测
                                predictions[price_col] = [avg_price + price_trend * i + price_seasonal[i] for i in range(horizon)]
                                
                                # 添加上下界
                                z_value = 1.96  # 95% 置信区间
                                predictions[f"{price_col}_lower"] = predictions[price_col] - z_value * price_std
                                predictions[f"{price_col}_upper"] = predictions[price_col] + z_value * price_std
                            
                            # 预测交货期
                            if delivery_col:
                                # 计算简单趋势
                                avg_delivery = data[delivery_col].tail(window).mean()
                                delivery_values = data[delivery_col].tail(window).values
                                delivery_trend = (delivery_values[-1] - delivery_values[0]) / (window - 1) if window > 1 else 0
                                
                                # 添加季节性
                                delivery_std = data[delivery_col].tail(window).std()
                                delivery_seasonal = np.cos(np.linspace(0, 2*np.pi, horizon)) * delivery_std * 0.3
                                
                                # 生成预测
                                predictions[delivery_col] = [avg_delivery + delivery_trend * i + delivery_seasonal[i] for i in range(horizon)]
                                
                                # 添加上下界
                                z_value = 1.96  # 95% 置信区间
                                predictions[f"{delivery_col}_lower"] = predictions[delivery_col] - z_value * delivery_std
                                predictions[f"{delivery_col}_upper"] = predictions[delivery_col] + z_value * delivery_std
                            
                            # 保存预测结果到session_state
                            st.session_state.prediction_results = {
                                'historical_data': data,
                                'predictions': predictions,
                                'price_column': price_col,
                                'delivery_column': delivery_col,
                                'date_column': date_col
                            }
                            
                            st.success("示例预测已生成！")
                            st.experimental_rerun()
                else:
                    st.error("无法识别日期、价格或交货期列，请先在\"数据预处理\"页面配置列。")
        
        return
    
    # 提取预测结果
    prediction_results = st.session_state.prediction_results
    historical_data = prediction_results.get('historical_data')
    predictions = prediction_results.get('predictions')
    date_col = prediction_results.get('date_column')
    price_col = prediction_results.get('price_column')
    delivery_col = prediction_results.get('delivery_column')
    
    # 创建选项卡
    tabs = st.tabs([
        "价格预测分析", 
        "交货期预测分析", 
        "交互式预测调整", 
        "导出结果"
    ])
    
    # 价格预测分析选项卡
    with tabs[0]:
        st.subheader("价格预测分析")
        
        if price_col:
            # 合并历史数据和预测数据进行可视化
            historical_preview = historical_data[[date_col, price_col]].tail(30).copy()
            
            # 创建预测结果的副本，确保包含必要的列
            pred_preview = predictions[[date_col, price_col]].copy()
            
            # 添加预测区间（如果可用）
            has_intervals = False
            lower_col = f"{price_col}_lower"
            upper_col = f"{price_col}_upper"
            
            if lower_col in predictions.columns and upper_col in predictions.columns:
                pred_preview['lower_bound'] = predictions[lower_col]
                pred_preview['upper_bound'] = predictions[upper_col]
                has_intervals = True
            
            # 创建价格预测图表
            fig_price = plot_predictions(
                historical_preview, 
                pred_preview,
                date_col, 
                price_col,
                title="价格预测结果",
                add_intervals=has_intervals
            )
            
            # 显示图表
            st.plotly_chart(fig_price, use_container_width=True)
            
            # 添加预测统计信息
            with st.expander("预测统计信息", expanded=False):
                # 计算统计信息
                last_historical = historical_data[price_col].iloc[-1]
                avg_pred = predictions[price_col].mean()
                min_pred = predictions[price_col].min()
                max_pred = predictions[price_col].max()
                first_pred = predictions[price_col].iloc[0]
                last_pred = predictions[price_col].iloc[-1]
                
                # 计算变化百分比
                change_from_last = (first_pred - last_historical) / last_historical * 100 if last_historical != 0 else 0
                overall_trend = (last_pred - first_pred) / first_pred * 100 if first_pred != 0 else 0
                
                # 创建列布局
                stat_col1, stat_col2, stat_col3 = st.columns(3)
                
                with stat_col1:
                    st.metric("最近实际价格", f"{last_historical:.2f}")
                    st.metric("预测起始价格", f"{first_pred:.2f}", delta=f"{change_from_last:.2f}%")
                
                with stat_col2:
                    st.metric("预测均价", f"{avg_pred:.2f}")
                    st.metric("预测最低价", f"{min_pred:.2f}")
                    st.metric("预测最高价", f"{max_pred:.2f}")
                
                with stat_col3:
                    st.metric("预测结束价格", f"{last_pred:.2f}")
                    st.metric("预测期内价格趋势", f"{overall_trend:.2f}%", delta=f"{overall_trend:.2f}%")
        else:
            st.info("未找到价格预测结果。")
    
    # 交货期预测分析选项卡
    with tabs[1]:
        st.subheader("交货期预测分析")
        
        if delivery_col:
            # 合并历史数据和预测数据进行可视化
            historical_preview = historical_data[[date_col, delivery_col]].tail(30).copy()
            
            # 创建预测结果的副本
            pred_preview = predictions[[date_col, delivery_col]].copy()
            
            # 添加预测区间（如果可用）
            has_intervals = False
            lower_col = f"{delivery_col}_lower"
            upper_col = f"{delivery_col}_upper"
            
            if lower_col in predictions.columns and upper_col in predictions.columns:
                pred_preview['lower_bound'] = predictions[lower_col]
                pred_preview['upper_bound'] = predictions[upper_col]
                has_intervals = True
            
            # 创建交货期预测图表
            fig_delivery = plot_predictions(
                historical_preview, 
                pred_preview,
                date_col, 
                delivery_col,
                title="交货期预测结果",
                add_intervals=has_intervals
            )
            
            # 显示图表
            st.plotly_chart(fig_delivery, use_container_width=True)
            
            # 添加预测统计信息
            with st.expander("预测统计信息", expanded=False):
                # 计算统计信息
                last_historical = historical_data[delivery_col].iloc[-1]
                avg_pred = predictions[delivery_col].mean()
                min_pred = predictions[delivery_col].min()
                max_pred = predictions[delivery_col].max()
                first_pred = predictions[delivery_col].iloc[0]
                last_pred = predictions[delivery_col].iloc[-1]
                
                # 计算变化百分比
                change_from_last = (first_pred - last_historical) / last_historical * 100 if last_historical != 0 else 0
                overall_trend = (last_pred - first_pred) / first_pred * 100 if first_pred != 0 else 0
                
                # 创建列布局
                stat_col1, stat_col2, stat_col3 = st.columns(3)
                
                with stat_col1:
                    st.metric("最近实际交货期", f"{last_historical:.2f}天")
                    st.metric("预测起始交货期", f"{first_pred:.2f}天", delta=f"{change_from_last:.2f}%")
                
                with stat_col2:
                    st.metric("预测平均交货期", f"{avg_pred:.2f}天")
                    st.metric("预测最短交货期", f"{min_pred:.2f}天")
                    st.metric("预测最长交货期", f"{max_pred:.2f}天")
                
                with stat_col3:
                    st.metric("预测结束交货期", f"{last_pred:.2f}天")
                    st.metric("预测期内交货期趋势", f"{overall_trend:.2f}%", delta=f"{overall_trend:.2f}%")
        else:
            st.info("未找到交货期预测结果。")
    
    # 交互式预测调整选项卡
    with tabs[2]:
        st.subheader("交互式预测调整")
        st.write("调整影响因素，查看不同情景下的预测结果")
        
        # 创建交互式控件
        adjust_col1, adjust_col2 = st.columns([1, 3])
        
        with adjust_col1:
            # 创建调整因素滑块
            st.write("##### 调整影响因素")
            
            seasonal_factor = st.slider("季节性因素", 0.0, 2.0, 1.0, 0.1, 
                                      help="调整季节性波动的强度，1.0表示正常季节性，0表示无季节性")
            
            trend_factor = st.slider("价格趋势", 0.5, 1.5, 1.0, 0.05, 
                                    help="调整价格趋势的斜率，1.0表示保持当前趋势，小于1减缓趋势，大于1增强趋势")
            
            volatility = st.slider("市场波动", 0.7, 1.3, 1.0, 0.05, 
                                  help="调整价格波动性，1.0表示正常波动，小于1减少波动，大于1增加波动")
            
            # 选择视图
            view_mode = st.radio("显示预测", ["价格", "交货期", "价格和交货期"])
        
        with adjust_col2:
            # 根据选择的视图显示相应的图表
            if view_mode == "价格" and price_col:
                # 应用调整因素到预测
                adjusted_predictions = predictions.copy()
                
                # 计算基础预测和原始趋势
                base_pred = adjusted_predictions[price_col].values
                pred_len = len(base_pred)
                
                # 计算趋势组件
                if pred_len > 1:
                    trend = (base_pred[-1] - base_pred[0]) / pred_len
                    trend_component = np.array([i * trend * (trend_factor - 1) for i in range(pred_len)])
                else:
                    trend_component = np.zeros(pred_len)
                
                # 计算季节性组件
                seasonal_component = np.sin(np.linspace(0, 2*np.pi, pred_len)) * np.std(base_pred) * (seasonal_factor - 1)
                
                # 计算波动组件
                volatility_component = np.random.normal(0, np.std(base_pred) * 0.1, pred_len) * (volatility - 1)
                
                # 组合所有组件
                adjusted_predictions[price_col] = base_pred + trend_component + seasonal_component + volatility_component
                
                # 调整预测区间（如果有）
                if f"{price_col}_lower" in adjusted_predictions.columns and f"{price_col}_upper" in adjusted_predictions.columns:
                    std = (adjusted_predictions[f"{price_col}_upper"] - adjusted_predictions[f"{price_col}_lower"]) / 3.92  # 95%置信区间约为1.96*std
                    new_std = std * volatility
                    
                    adjusted_predictions[f"{price_col}_lower"] = adjusted_predictions[price_col] - 1.96 * new_std
                    adjusted_predictions[f"{price_col}_upper"] = adjusted_predictions[price_col] + 1.96 * new_std
                    
                    pred_preview = adjusted_predictions[[date_col, price_col]].copy()
                    pred_preview['lower_bound'] = adjusted_predictions[f"{price_col}_lower"]
                    pred_preview['upper_bound'] = adjusted_predictions[f"{price_col}_upper"]
                    has_intervals = True
                else:
                    pred_preview = adjusted_predictions[[date_col, price_col]].copy()
                    has_intervals = False
                
                # 创建调整后的价格预测图表
                fig = plot_predictions(
                    historical_data[[date_col, price_col]].tail(30), 
                    pred_preview,
                    date_col, 
                    price_col,
                    title=f"调整后的价格预测 (季节性:{seasonal_factor}, 趋势:{trend_factor}, 波动:{volatility})",
                    add_intervals=has_intervals
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # 显示调整前后的对比
                st.write("##### 调整前后价格变化")
                
                # 计算关键指标的变化
                orig_avg = predictions[price_col].mean()
                orig_end = predictions[price_col].iloc[-1]
                
                adj_avg = adjusted_predictions[price_col].mean()
                adj_end = adjusted_predictions[price_col].iloc[-1]
                
                avg_change = (adj_avg - orig_avg) / orig_avg * 100
                end_change = (adj_end - orig_end) / orig_end * 100
                
                metric_col1, metric_col2, metric_col3 = st.columns(3)
                
                with metric_col1:
                    st.metric("预测均价", f"{adj_avg:.2f}", delta=f"{avg_change:.2f}%")
                
                with metric_col2:
                    st.metric("预测结束价格", f"{adj_end:.2f}", delta=f"{end_change:.2f}%")
                
                with metric_col3:
                    max_price = adjusted_predictions[price_col].max()
                    min_price = adjusted_predictions[price_col].min()
                    range_pct = (max_price - min_price) / min_price * 100 if min_price > 0 else 0
                    st.metric("价格波动范围", f"{range_pct:.2f}%")
            
            elif view_mode == "交货期" and delivery_col:
                # 应用类似的调整逻辑到交货期预测
                adjusted_predictions = predictions.copy()
                
                # 计算基础预测和原始趋势
                base_pred = adjusted_predictions[delivery_col].values
                pred_len = len(base_pred)
                
                # 计算趋势组件
                if pred_len > 1:
                    trend = (base_pred[-1] - base_pred[0]) / pred_len
                    trend_component = np.array([i * trend * (trend_factor - 1) for i in range(pred_len)])
                else:
                    trend_component = np.zeros(pred_len)
                
                # 计算季节性组件 - 交货期通常与价格季节性相反
                seasonal_component = np.cos(np.linspace(0, 2*np.pi, pred_len)) * np.std(base_pred) * (seasonal_factor - 1)
                
                # 计算波动组件
                volatility_component = np.random.normal(0, np.std(base_pred) * 0.1, pred_len) * (volatility - 1)
                
                # 组合所有组件
                adjusted_predictions[delivery_col] = base_pred + trend_component + seasonal_component + volatility_component
                
                # 调整预测区间（如果有）
                if f"{delivery_col}_lower" in adjusted_predictions.columns and f"{delivery_col}_upper" in adjusted_predictions.columns:
                    std = (adjusted_predictions[f"{delivery_col}_upper"] - adjusted_predictions[f"{delivery_col}_lower"]) / 3.92
                    new_std = std * volatility
                    
                    adjusted_predictions[f"{delivery_col}_lower"] = adjusted_predictions[delivery_col] - 1.96 * new_std
                    adjusted_predictions[f"{delivery_col}_upper"] = adjusted_predictions[delivery_col] + 1.96 * new_std
                    
                    pred_preview = adjusted_predictions[[date_col, delivery_col]].copy()
                    pred_preview['lower_bound'] = adjusted_predictions[f"{delivery_col}_lower"]
                    pred_preview['upper_bound'] = adjusted_predictions[f"{delivery_col}_upper"]
                    has_intervals = True
                else:
                    pred_preview = adjusted_predictions[[date_col, delivery_col]].copy()
                    has_intervals = False
                
                # 创建调整后的交货期预测图表
                fig = plot_predictions(
                    historical_data[[date_col, delivery_col]].tail(30), 
                    pred_preview,
                    date_col, 
                    delivery_col,
                    title=f"调整后的交货期预测 (季节性:{seasonal_factor}, 趋势:{trend_factor}, 波动:{volatility})",
                    add_intervals=has_intervals
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # 显示调整前后的对比
                st.write("##### 调整前后交货期变化")
                
                # 计算关键指标的变化
                orig_avg = predictions[delivery_col].mean()
                orig_end = predictions[delivery_col].iloc[-1]
                
                adj_avg = adjusted_predictions[delivery_col].mean()
                adj_end = adjusted_predictions[delivery_col].iloc[-1]
                
                avg_change = (adj_avg - orig_avg) / orig_avg * 100
                end_change = (adj_end - orig_end) / orig_end * 100
                
                metric_col1, metric_col2, metric_col3 = st.columns(3)
                
                with metric_col1:
                    st.metric("平均交货期", f"{adj_avg:.2f}天", delta=f"{avg_change:.2f}%")
                
                with metric_col2:
                    st.metric("预测结束交货期", f"{adj_end:.2f}天", delta=f"{end_change:.2f}%")
                
                with metric_col3:
                    max_delivery = adjusted_predictions[delivery_col].max()
                    min_delivery = adjusted_predictions[delivery_col].min()
                    range_days = max_delivery - min_delivery
                    st.metric("交货期波动范围", f"{range_days:.2f}天")
            
            elif view_mode == "价格和交货期" and price_col and delivery_col:
                # 创建价格和交货期的双图表
                adjusted_predictions = predictions.copy()
                
                # 调整价格预测
                base_price = adjusted_predictions[price_col].values
                price_len = len(base_price)
                
                if price_len > 1:
                    price_trend = (base_price[-1] - base_price[0]) / price_len
                    price_trend_component = np.array([i * price_trend * (trend_factor - 1) for i in range(price_len)])
                else:
                    price_trend_component = np.zeros(price_len)
                
                price_seasonal_component = np.sin(np.linspace(0, 2*np.pi, price_len)) * np.std(base_price) * (seasonal_factor - 1)
                price_volatility_component = np.random.normal(0, np.std(base_price) * 0.1, price_len) * (volatility - 1)
                
                adjusted_predictions[price_col] = base_price + price_trend_component + price_seasonal_component + price_volatility_component
                
                # 调整交货期预测
                base_delivery = adjusted_predictions[delivery_col].values
                delivery_len = len(base_delivery)
                
                if delivery_len > 1:
                    delivery_trend = (base_delivery[-1] - base_delivery[0]) / delivery_len
                    delivery_trend_component = np.array([i * delivery_trend * (trend_factor - 1) for i in range(delivery_len)])
                else:
                    delivery_trend_component = np.zeros(delivery_len)
                
                delivery_seasonal_component = np.cos(np.linspace(0, 2*np.pi, delivery_len)) * np.std(base_delivery) * (seasonal_factor - 1)
                delivery_volatility_component = np.random.normal(0, np.std(base_delivery) * 0.1, delivery_len) * (volatility - 1)
                
                adjusted_predictions[delivery_col] = base_delivery + delivery_trend_component + delivery_seasonal_component + delivery_volatility_component
                
                # 创建双图表
                fig = make_subplots(
                    rows=2, cols=1,
                    subplot_titles=(
                        f"调整后的价格预测 (季节性:{seasonal_factor}, 趋势:{trend_factor}, 波动:{volatility})",
                        f"调整后的交货期预测 (季节性:{seasonal_factor}, 趋势:{trend_factor}, 波动:{volatility})"
                    ),
                    shared_xaxes=True,
                    vertical_spacing=0.1
                )
                
                # 添加价格历史数据
                fig.add_trace(
                    go.Scatter(
                        x=historical_data[date_col].tail(30),
                        y=historical_data[price_col].tail(30),
                        mode='lines+markers',
                        name='历史价格',
                        line=dict(color='royalblue', width=2),
                        marker=dict(size=5, color='royalblue')
                    ),
                    row=1, col=1
                )
                
                # 添加价格预测
                fig.add_trace(
                    go.Scatter(
                        x=adjusted_predictions[date_col],
                        y=adjusted_predictions[price_col],
                        mode='lines+markers',
                        name='预测价格',
                        line=dict(color='firebrick', width=2),
                        marker=dict(size=5, color='firebrick')
                    ),
                    row=1, col=1
                )
                
                # 添加交货期历史数据
                fig.add_trace(
                    go.Scatter(
                        x=historical_data[date_col].tail(30),
                        y=historical_data[delivery_col].tail(30),
                        mode='lines+markers',
                        name='历史交货期',
                        line=dict(color='green', width=2),
                        marker=dict(size=5, color='green')
                    ),
                    row=2, col=1
                )
                
                # 添加交货期预测
                fig.add_trace(
                    go.Scatter(
                        x=adjusted_predictions[date_col],
                        y=adjusted_predictions[delivery_col],
                        mode='lines+markers',
                        name='预测交货期',
                        line=dict(color='orange', width=2),
                        marker=dict(size=5, color='orange')
                    ),
                    row=2, col=1
                )
                
                # 更新布局
                fig.update_layout(
                    height=700,
                    template='plotly_white',
                    legend=dict(orientation="h", y=1.1),
                    hovermode="x unified"
                )
                
                # 添加y轴标题
                fig.update_yaxes(title_text="价格", row=1, col=1)
                fig.update_yaxes(title_text="交货期 (天)", row=2, col=1)
                
                # 显示图表
                st.plotly_chart(fig, use_container_width=True)
                
                # 创建价格与交货期的关联分析
                st.write("##### 价格与交货期关联分析")
                
                corr_col1, corr_col2 = st.columns(2)
                
                with corr_col1:
                    # 计算相关系数
                    corr = np.corrcoef(adjusted_predictions[price_col], adjusted_predictions[delivery_col])[0, 1]
                    corr_color = "green" if corr < 0 else "red"
                    
                    st.markdown(f"""
                    **价格与交货期相关系数**: <span style='color:{corr_color};font-weight:bold;'>{corr:.3f}</span>
                    """, unsafe_allow_html=True)
                    
                    if corr < -0.5:
                        st.write("价格与交货期呈明显负相关，价格上涨时交货期通常缩短。")
                    elif corr > 0.5:
                        st.write("价格与交货期呈明显正相关，价格上涨时交货期通常延长。")
                    else:
                        st.write("价格与交货期相关性不明显。")
                
                with corr_col2:
                    # 创建散点图
                    fig_scatter = px.scatter(
                        adjusted_predictions,
                        x=price_col, 
                        y=delivery_col,
                        trendline="ols",
                        title="价格与交货期关系",
                        labels={price_col: "价格", delivery_col: "交货期 (天)"}
                    )
                    
                    st.plotly_chart(fig_scatter, use_container_width=True)
            else:
                st.warning("选择的视图所需数据不可用。")
            
            # 保存调整后的预测
            st.session_state.adjusted_predictions = adjusted_predictions
    
    # 导出结果选项卡
    with tabs[3]:
        st.subheader("导出预测结果")
        
        # 选择导出内容
        export_content = st.radio(
            "选择要导出的内容",
            ["原始预测结果", "调整后的预测结果"],
            horizontal=True
        )
        
        export_data = predictions if export_content == "原始预测结果" else st.session_state.get('adjusted_predictions', predictions)
        
        # 选择导出格式
        export_format = st.radio(
            "选择导出格式",
            ["CSV", "Excel", "HTML报告", "PDF报告", "交互式图表"],
            horizontal=True
        )
        
        # 创建列布局
        export_col1, export_col2 = st.columns([2, 1])
        
        with export_col1:
            # 预览导出数据
            st.write("##### 数据预览")
            st.dataframe(export_data.head(10), use_container_width=True)
        
        with export_col2:
            # 导出配置
            st.write("##### 导出配置")
            
            if export_format in ["HTML报告", "PDF报告"]:
                report_title = st.text_input("报告标题", "价格与交货期预测分析报告")
                include_charts = st.checkbox("包含可视化图表", value=True)
                include_metrics = st.checkbox("包含评估指标", value=True)
            elif export_format == "交互式图表":
                chart_title = st.text_input("图表标题", "价格与交货期预测")
                chart_type = st.selectbox("图表类型", ["价格预测", "交货期预测", "价格和交货期对比"])
                chart_height = st.slider("图表高度", 400, 1000, 600, 50)
        
        # 导出按钮
        if st.button("导出数据", use_container_width=True):
            try:
                with st.spinner("正在生成导出文件..."):
                    # 根据格式导出
                    if export_format == "CSV":
                        # 导出为CSV
                        csv_data = export_predictions_to_csv(export_data)
                        
                        # 创建下载链接
                        st.markdown(
                            get_download_link(
                                csv_data, 
                                f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                "text/csv",
                                "📥 下载CSV文件"
                            ),
                            unsafe_allow_html=True
                        )
                        
                        st.success("CSV文件生成成功！")
                    
                    elif export_format == "Excel":
                        # 导出为Excel
                        excel_data = export_predictions_to_excel(export_data)
                        
                        # 创建下载链接
                        st.markdown(
                            get_download_link(
                                excel_data, 
                                f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                "📥 下载Excel文件"
                            ),
                            unsafe_allow_html=True
                        )
                        
                        st.success("Excel文件生成成功！")
                    
                    elif export_format == "HTML报告" or export_format == "PDF报告":
                        # 创建模型信息字典
                        model_info = {
                            "生成时间": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                            "预测周期": f"{len(export_data)}天",
                            "起始日期": export_data[date_col].min().strftime('%Y-%m-%d'),
                            "结束日期": export_data[date_col].max().strftime('%Y-%m-%d')
                        }
                        
                        # 创建评估指标字典
                        metrics = {}
                        if price_col:
                            metrics["价格"] = {
                                "平均预测值": f"{export_data[price_col].mean():.2f}",
                                "预测变化率": f"{((export_data[price_col].iloc[-1] - export_data[price_col].iloc[0]) / export_data[price_col].iloc[0] * 100):.2f}%",
                            }
                        
                        if delivery_col:
                            metrics["交货期"] = {
                                "平均预测值": f"{export_data[delivery_col].mean():.2f}天",
                                "预测变化率": f"{((export_data[delivery_col].iloc[-1] - export_data[delivery_col].iloc[0]) / export_data[delivery_col].iloc[0] * 100):.2f}%",
                            }
                        
                        # 生成报告
                        report = generate_prediction_report(
                            historical_data,
                            export_data,
                            model_info,
                            metrics
                        )
                        
                        if export_format == "HTML报告":
                            # 创建下载链接
                            st.markdown(
                                get_download_link(
                                    report, 
                                    f"prediction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                                    "text/html",
                                    "📥 下载HTML报告"
                                ),
                                unsafe_allow_html=True
                            )
                            
                            # 显示HTML预览
                            with st.expander("HTML报告预览", expanded=False):
                                st.components.v1.html(report, height=500, scrolling=True)
                            
                            st.success("HTML报告生成成功！")
                        else:
                            # 尝试生成PDF
                            try:
                                # 创建临时HTML文件
                                temp_dir = tempfile.mkdtemp()
                                temp_html = os.path.join(temp_dir, "temp_report.html")
                                temp_pdf = os.path.join(temp_dir, "report.pdf")
                                
                                # 保存HTML
                                with open(temp_html, 'w', encoding='utf-8') as f:
                                    f.write(report)
                                
                                # 尝试使用wkhtmltopdf生成PDF
                                import subprocess
                                try:
                                    subprocess.run(["wkhtmltopdf", temp_html, temp_pdf], check=True)
                                    
                                    # 读取PDF
                                    with open(temp_pdf, 'rb') as f:
                                        pdf_data = f.read()
                                    
                                    # 创建下载链接
                                    st.markdown(
                                        get_download_link(
                                            pdf_data, 
                                            f"prediction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                                            "application/pdf",
                                            "📥 下载PDF报告"
                                        ),
                                        unsafe_allow_html=True
                                    )
                                    
                                    st.success("PDF报告生成成功！")
                                except Exception as e:
                                    st.warning(f"PDF生成失败，提供HTML报告作为替代: {str(e)}")
                                    
                                    # 提供HTML下载
                                    st.markdown(
                                        get_download_link(
                                            report, 
                                            f"prediction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                                            "text/html",
                                            "📥 下载HTML报告"
                                        ),
                                        unsafe_allow_html=True
                                    )
                            except Exception as e:
                                st.error(f"报告生成失败: {str(e)}")
                    elif export_format == "交互式图表":
                        # 创建交互式图表
                        if chart_type == "价格预测" and price_col:
                            historical_preview = historical_data[[date_col, price_col]].tail(30).copy()
                            pred_preview = export_data[[date_col, price_col]].copy()
                            
                            # 检查是否有预测区间
                            lower_col = f"{price_col}_lower"
                            upper_col = f"{price_col}_upper"
                            
                            if lower_col in export_data.columns and upper_col in export_data.columns:
                                pred_preview['lower_bound'] = export_data[lower_col]
                                pred_preview['upper_bound'] = export_data[upper_col]
                                has_intervals = True
                            else:
                                has_intervals = False
                            
                            # 创建图表
                            fig = plot_predictions(
                                historical_preview, 
                                pred_preview,
                                date_col, 
                                price_col,
                                title=chart_title,
                                add_intervals=has_intervals
                            )
                        elif chart_type == "交货期预测" and delivery_col:
                            historical_preview = historical_data[[date_col, delivery_col]].tail(30).copy()
                            pred_preview = export_data[[date_col, delivery_col]].copy()
                            
                            # 检查是否有预测区间
                            lower_col = f"{delivery_col}_lower"
                            upper_col = f"{delivery_col}_upper"
                            
                            if lower_col in export_data.columns and upper_col in export_data.columns:
                                pred_preview['lower_bound'] = export_data[lower_col]
                                pred_preview['upper_bound'] = export_data[upper_col]
                                has_intervals = True
                            else:
                                has_intervals = False
                            
                            # 创建图表
                            fig = plot_predictions(
                                historical_preview, 
                                pred_preview,
                                date_col, 
                                delivery_col,
                                title=chart_title,
                                add_intervals=has_intervals
                            )
                        elif chart_type == "价格和交货期对比" and price_col and delivery_col:
                            # 创建双图表
                            fig = make_subplots(
                                rows=2, cols=1,
                                subplot_titles=(
                                    f"价格预测",
                                    f"交货期预测"
                                ),
                                shared_xaxes=True,
                                vertical_spacing=0.1
                            )
                            
                            # 添加价格历史数据
                            fig.add_trace(
                                go.Scatter(
                                    x=historical_data[date_col].tail(30),
                                    y=historical_data[price_col].tail(30),
                                    mode='lines+markers',
                                    name='历史价格',
                                    line=dict(color='royalblue', width=2),
                                    marker=dict(size=5, color='royalblue')
                                ),
                                row=1, col=1
                            )
                            
                            # 添加价格预测
                            fig.add_trace(
                                go.Scatter(
                                    x=export_data[date_col],
                                    y=export_data[price_col],
                                    mode='lines+markers',
                                    name='预测价格',
                                    line=dict(color='firebrick', width=2),
                                    marker=dict(size=5, color='firebrick')
                                ),
                                row=1, col=1
                            )
                            
                            # 添加交货期历史数据
                            fig.add_trace(
                                go.Scatter(
                                    x=historical_data[date_col].tail(30),
                                    y=historical_data[delivery_col].tail(30),
                                    mode='lines+markers',
                                    name='历史交货期',
                                    line=dict(color='green', width=2),
                                    marker=dict(size=5, color='green')
                                ),
                                row=2, col=1
                            )
                            
                            # 添加交货期预测
                            fig.add_trace(
                                go.Scatter(
                                    x=export_data[date_col],
                                    y=export_data[delivery_col],
                                    mode='lines+markers',
                                    name='预测交货期',
                                    line=dict(color='orange', width=2),
                                    marker=dict(size=5, color='orange')
                                ),
                                row=2, col=1
                            )
                            
                            # 更新布局
                            fig.update_layout(
                                height=chart_height,
                                template='plotly_white',
                                title=chart_title,
                                legend=dict(orientation="h", y=1.1),
                                hovermode="x unified"
                            )
                            
                            # 添加y轴标题
                            fig.update_yaxes(title_text="价格", row=1, col=1)
                            fig.update_yaxes(title_text="交货期 (天)", row=2, col=1)
                        else:
                            st.warning("选择的图表类型所需数据不可用。")
                            # 修正: 移除continue语句，它不在循环中
                            # 使用return代替
                            return
                        
                        # 更新图表高度
                        fig.update_layout(height=chart_height)
                        
                        # 导出为HTML
                        html_chart = export_prediction_chart(fig, format='html')
                        
                        # 创建下载链接
                        st.markdown(
                            get_download_link(
                                html_chart, 
                                f"interactive_chart_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                                "text/html",
                                "📥 下载交互式图表"
                            ),
                            unsafe_allow_html=True
                        )
                        
                        # 显示预览
                        st.plotly_chart(fig, use_container_width=True)
                        st.success("交互式图表生成成功！")
                    else:
                        st.error("未知的导出格式。")
            
            except Exception as e:
                st.error(f"导出失败: {str(e)}")

if __name__ == "__main__":
    render_prediction_page()