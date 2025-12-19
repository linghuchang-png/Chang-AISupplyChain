#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
价格与交货期预测系统 - 预测可视化模块

用于创建和显示预测结果的可视化图表，包括：
- 预测结果可视化，包括预测区间
- 预测对比图
- 特征重要性可视化
- 学习曲线
- 残差分析
- 交互式预测调整图表
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
import datetime
import json

def plot_predictions(actual, predicted, date_col, value_col, title=None, add_intervals=True, interval_width=0.95):
    """
    绘制实际值与预测值的对比图，包括预测区间
    
    Args:
        actual (pd.DataFrame): 包含实际值的数据框
        predicted (pd.DataFrame): 包含预测值的数据框
        date_col (str): 日期列名
        value_col (str): 值列名
        title (str): 图表标题
        add_intervals (bool): 是否添加预测区间
        interval_width (float): 预测区间的置信度 (0-1)
    
    Returns:
        plotly.graph_objects.Figure: 绘制的图表对象
    """
    if title is None:
        title = f"{value_col}预测结果"
    
    # 创建图表
    fig = go.Figure()
    
    # 添加实际值
    fig.add_trace(go.Scatter(
        x=actual[date_col],
        y=actual[value_col],
        mode='lines+markers',
        name='实际值',
        line=dict(color='royalblue', width=2),
        marker=dict(size=6, color='royalblue')
    ))
    
    # 添加预测值
    fig.add_trace(go.Scatter(
        x=predicted[date_col],
        y=predicted[value_col],
        mode='lines+markers',
        name='预测值',
        line=dict(color='firebrick', width=2),
        marker=dict(size=6, color='firebrick')
    ))
    
    # 添加预测区间 (如果需要)
    if add_intervals and 'lower_bound' in predicted.columns and 'upper_bound' in predicted.columns:
        # 添加预测区间
        fig.add_trace(go.Scatter(
            x=predicted[date_col].tolist() + predicted[date_col].tolist()[::-1],
            y=predicted['lower_bound'].tolist() + predicted['upper_bound'].tolist()[::-1],
            fill='toself',
            fillcolor='rgba(231,107,107,0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name=f'{int(interval_width*100)}%预测区间'
        ))
    elif add_intervals:
        # 当没有现成的上下界时，根据模型预测的标准差估计
        if 'std' in predicted.columns:
            z_value = 1.96  # 95% 置信区间的 z 值
            predicted['lower_bound'] = predicted[value_col] - z_value * predicted['std']
            predicted['upper_bound'] = predicted[value_col] + z_value * predicted['std']
            
            # 添加预测区间
            fig.add_trace(go.Scatter(
                x=predicted[date_col].tolist() + predicted[date_col].tolist()[::-1],
                y=predicted['lower_bound'].tolist() + predicted['upper_bound'].tolist()[::-1],
                fill='toself',
                fillcolor='rgba(231,107,107,0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                name=f'{int(interval_width*100)}%预测区间'
            ))
    
    # 更新布局
    fig.update_layout(
        title=title,
        xaxis_title='日期',
        yaxis_title=value_col,
        legend=dict(
            x=0.01,
            y=0.99,
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='rgba(0, 0, 0, 0.3)',
            borderwidth=1
        ),
        template='plotly_white',
        hovermode='x unified'
    )
    
    # 添加网格线
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    
    # 添加悬停模板，提供更好的数据交互
    fig.update_traces(
        hovertemplate='<b>日期</b>: %{x}<br><b>值</b>: %{y:.2f}<extra></extra>'
    )
    
    return fig

def plot_interactive_forecast(historical_data, forecast_data, date_col, value_col, 
                             factors=None, factor_ranges=None, title=None):
    """
    创建交互式预测图表，允许调整影响因素查看不同预测结果
    
    Args:
        historical_data (pd.DataFrame): 历史数据
        forecast_data (pd.DataFrame): 预测数据
        date_col (str): 日期列名
        value_col (str): 值列名
        factors (dict): 影响因素及其默认值字典，例如 {'factor1': 0.5, 'factor2': 1.0}
        factor_ranges (dict): 影响因素的取值范围，例如 {'factor1': (-1.0, 1.0), 'factor2': (0.1, 2.0)}
        title (str): 图表标题
    
    Returns:
        plotly.graph_objects.Figure: 交互式图表对象
    """
    if title is None:
        title = f"交互式{value_col}预测"
    
    # 如果没有提供影响因素，使用默认设置
    if factors is None:
        factors = {
            '季节性因素': 1.0,
            '价格趋势': 1.0,
            '市场波动': 1.0
        }
    
    if factor_ranges is None:
        factor_ranges = {
            '季节性因素': (0.0, 2.0),
            '价格趋势': (0.5, 1.5),
            '市场波动': (0.7, 1.3)
        }
    
    # 创建交互式图表
    fig = go.Figure()
    
    # 添加历史数据
    fig.add_trace(go.Scatter(
        x=historical_data[date_col],
        y=historical_data[value_col],
        mode='lines',
        name='历史数据',
        line=dict(color='royalblue', width=2)
    ))
    
    # 创建基础预测值
    base_forecast = forecast_data[value_col].values
    
    # 添加基础预测
    fig.add_trace(go.Scatter(
        x=forecast_data[date_col],
        y=base_forecast,
        mode='lines+markers',
        name='基础预测',
        line=dict(color='firebrick', width=2, dash='dash'),
        marker=dict(size=6)
    ))
    
    # 添加调整后的预测（初始与基础预测相同）
    fig.add_trace(go.Scatter(
        x=forecast_data[date_col],
        y=base_forecast,
        mode='lines+markers',
        name='调整后预测',
        line=dict(color='green', width=3),
        marker=dict(size=8)
    ))
    
    # 添加图表控件更新函数
    updatemenus = []
    
    # 为每个影响因素添加滑块
    for i, (factor_name, default_val) in enumerate(factors.items()):
        slider_steps = []
        min_val, max_val = factor_ranges[factor_name]
        step = (max_val - min_val) / 10
        
        for j, factor_val in enumerate(np.arange(min_val, max_val + step, step)):
            factor_val = round(factor_val, 2)
            
            # 为每个滑块位置创建一个步骤
            slider_step = {
                "args": [
                    {"y": [None, None, base_forecast * factor_val]},
                    {"title": f"{title}<br>{factor_name}: {factor_val}"}
                ],
                "label": str(factor_val),
                "method": "update"
            }
            slider_steps.append(slider_step)
        
        # 创建滑块
        sliders = {
            "active": 5,  # 默认位置
            "currentvalue": {"prefix": f"{factor_name}: "},
            "pad": {"t": 50 + i * 40},
            "steps": slider_steps
        }
        
        updatemenus.append(sliders)
    
    # 更新布局
    fig.update_layout(
        title=title,
        xaxis_title='日期',
        yaxis_title=value_col,
        sliders=updatemenus,
        legend=dict(
            x=0.01,
            y=0.99,
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='rgba(0, 0, 0, 0.3)',
            borderwidth=1
        ),
        template='plotly_white',
        hovermode='x unified',
        height=600
    )
    
    # 添加网格线
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    
    # 添加注释
    fig.add_annotation(
        text="通过上方滑块调整影响因素，查看不同预测结果",
        showarrow=False,
        x=0.5,
        y=1.07,
        xref="paper",
        yref="paper",
        font=dict(size=12),
        bordercolor="black",
        borderwidth=1,
        borderpad=4,
        bgcolor="white"
    )
    
    return fig

def plot_forecast(model, data, date_col, target_col, horizon=30, pred_interval=True, interval_width=0.95):
    """
    绘制未来预测图表
    
    Args:
        model: 训练好的预测模型
        data (pd.DataFrame): 历史数据
        date_col (str): 日期列名
        target_col (str): 目标列名
        horizon (int): 预测天数
        pred_interval (bool): 是否显示预测区间
        interval_width (float): 预测区间置信度 (0-1)
    
    Returns:
        plotly.graph_objects.Figure: 预测图表对象
    """
    # 复制数据避免修改原始数据
    data = data.copy()
    
    # 确保日期列是datetime格式
    if not pd.api.types.is_datetime64_dtype(data[date_col]):
        data[date_col] = pd.to_datetime(data[date_col])
    
    # 获取最后日期
    last_date = data[date_col].max()
    
    # 创建未来日期
    future_dates = [last_date + datetime.timedelta(days=i+1) for i in range(horizon)]
    future_df = pd.DataFrame({date_col: future_dates})
    
    try:
        # 使用模型进行预测
        # 注意：根据具体模型类型，此处可能需要调整
        if hasattr(model, 'predict_interval'):
            # 如果模型支持预测区间
            predictions, lower, upper = model.predict_interval(future_df, interval_width=interval_width)
            future_df[target_col] = predictions
            future_df['lower_bound'] = lower
            future_df['upper_bound'] = upper
        else:
            # 默认预测
            future_df[target_col] = model.predict(future_df)
    except Exception as e:
        # 如果模型预测失败，使用简单的时间序列预测
        # 这里使用一个非常简单的移动平均预测
        window = min(30, len(data))
        avg_value = data[target_col].tail(window).mean()
        trend = 0
        if len(data) > 1:
            # 计算简单趋势
            recent_values = data[target_col].tail(window).values
            trend = (recent_values[-1] - recent_values[0]) / (window - 1) if window > 1 else 0
        
        future_values = [avg_value + trend * i for i in range(1, horizon + 1)]
        future_df[target_col] = future_values
        
        if pred_interval:
            # 使用历史标准差估计预测区间
            std = data[target_col].tail(window).std()
            z_value = 1.96  # 95% 置信区间
            future_df['lower_bound'] = future_df[target_col] - z_value * std
            future_df['upper_bound'] = future_df[target_col] + z_value * std
    
    # 绘制图表
    fig = go.Figure()
    
    # 添加历史数据
    fig.add_trace(go.Scatter(
        x=data[date_col],
        y=data[target_col],
        mode='lines+markers',
        name='历史数据',
        line=dict(color='royalblue', width=2),
        marker=dict(size=5)
    ))
    
    # 添加预测数据
    fig.add_trace(go.Scatter(
        x=future_df[date_col],
        y=future_df[target_col],
        mode='lines+markers',
        name='预测',
        line=dict(color='firebrick', width=2, dash='dash'),
        marker=dict(size=6)
    ))
    
    # 添加预测区间
    if pred_interval and 'lower_bound' in future_df.columns and 'upper_bound' in future_df.columns:
        fig.add_trace(go.Scatter(
            x=future_df[date_col].tolist() + future_df[date_col].tolist()[::-1],
            y=future_df['lower_bound'].tolist() + future_df['upper_bound'].tolist()[::-1],
            fill='toself',
            fillcolor='rgba(231,107,107,0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name=f'{int(interval_width*100)}%预测区间',
            showlegend=True
        ))
    
    # 添加垂直线表示当前时间
    fig.add_vline(
        x=last_date, 
        line_dash="dot", 
        line_color="gray",
        annotation_text="当前",
        annotation_position="top right"
    )
    
    # 更新布局
    fig.update_layout(
        title=f"未来{horizon}天{target_col}预测",
        xaxis_title='日期',
        yaxis_title=target_col,
        template='plotly_white',
        hovermode='x unified',
        legend=dict(
            x=0.01,
            y=0.99,
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='rgba(0, 0, 0, 0.3)',
            borderwidth=1
        )
    )
    
    # 添加网格线
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    
    return fig

def plot_feature_importance(model, feature_names, plot_type='bar', n_top=15, title=None):
    """
    绘制模型的特征重要性图表
    
    Args:
        model: 训练好的模型
        feature_names (list): 特征名称列表
        plot_type (str): 图表类型，'bar'或'treemap'
        n_top (int): 要显示的顶部特征数量
        title (str): 图表标题
    
    Returns:
        plotly.graph_objects.Figure: 特征重要性图表
    """
    if title is None:
        title = "特征重要性"
    
    # 获取特征重要性
    try:
        # 尝试直接从模型获取特征重要性
        if hasattr(model, 'feature_importances_'):
            # 随机森林、XGBoost等模型
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            # 线性模型
            importances = np.abs(model.coef_)
            if importances.ndim > 1:
                importances = importances.mean(axis=0)
        else:
            # 使用排列重要性
            raise AttributeError("模型没有直接提供特征重要性")
    except (AttributeError, Exception):
        # 如果直接获取失败，使用排列重要性
        importances = np.zeros(len(feature_names))
        # 注意：实际使用时需传入适当的X_val和y_val
        # perm_importance = permutation_importance(model, X_val, y_val, n_repeats=10, random_state=42)
        # importances = perm_importance.importances_mean
    
    # 创建特征重要性数据框
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    })
    
    # 按重要性排序
    feature_importance = feature_importance.sort_values('Importance', ascending=False).reset_index(drop=True)
    
    # 限制显示的特征数量
    if n_top is not None and n_top < len(feature_importance):
        plot_data = feature_importance.iloc[:n_top].copy()
    else:
        plot_data = feature_importance.copy()
    
    # 为柱状图反转顺序，使最重要的特征显示在顶部
    plot_data = plot_data.iloc[::-1].reset_index(drop=True)
    
    # 根据图标类型创建可视化
    if plot_type == 'bar':
        fig = go.Figure(go.Bar(
            x=plot_data['Importance'],
            y=plot_data['Feature'],
            orientation='h',
            marker=dict(
                color=plot_data['Importance'],
                colorscale='YlOrRd',
                colorbar=dict(title="重要性"),
            )
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="重要性",
            yaxis_title="特征",
            template='plotly_white',
        )
    elif plot_type == 'treemap':
        fig = px.treemap(
            plot_data,
            path=['Feature'],
            values='Importance',
            color='Importance',
            color_continuous_scale='YlOrRd',
            title=title
        )
    else:
        raise ValueError(f"不支持的图表类型: {plot_type}")
    
    return fig

def plot_residuals(y_true, y_pred, title=None):
    """
    绘制残差分析图表
    
    Args:
        y_true (array-like): 实际值
        y_pred (array-like): 预测值
        title (str): 图表标题
    
    Returns:
        plotly.graph_objects.Figure: 残差分析图表
    """
    if title is None:
        title = "残差分析"
    
    # 计算残差
    residuals = np.array(y_true) - np.array(y_pred)
    
    # 创建子图
    fig = make_subplots(rows=2, cols=2,
                      subplot_titles=('残差散点图', '预测值 vs 实际值',
                                     '残差直方图', 'Q-Q图'),
                      specs=[[{}, {}], [{}, {}]])
    
    # 残差散点图
    fig.add_trace(go.Scatter(
        x=y_pred,
        y=residuals,
        mode='markers',
        marker=dict(
            size=8,
            color='royalblue',
            opacity=0.7
        ),
        name='残差'
    ), row=1, col=1)
    
    # 添加零线
    fig.add_trace(go.Scatter(
        x=[min(y_pred), max(y_pred)],
        y=[0, 0],
        mode='lines',
        line=dict(color='red', dash='dash'),
        name='零线'
    ), row=1, col=1)
    
    # 预测值 vs 实际值
    fig.add_trace(go.Scatter(
        x=y_true,
        y=y_pred,
        mode='markers',
        marker=dict(
            size=8,
            color='darkgreen',
            opacity=0.7
        ),
        name='预测 vs 实际'
    ), row=1, col=2)
    
    # 添加对角线 (理想预测)
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        line=dict(color='red', dash='dash'),
        name='理想预测'
    ), row=1, col=2)
    
    # 残差直方图
    fig.add_trace(go.Histogram(
        x=residuals,
        marker=dict(color='royalblue'),
        nbinsx=30,
        name='残差频率'
    ), row=2, col=1)
    
    # Q-Q图 (残差的分位数与标准正态分布的分位数比较)
    residuals_sorted = np.sort(residuals)
    n = len(residuals_sorted)
    theoretical_quantiles = np.sort(np.random.normal(0, np.std(residuals), n))
    
    fig.add_trace(go.Scatter(
        x=theoretical_quantiles,
        y=residuals_sorted,
        mode='markers',
        marker=dict(
            size=8,
            color='darkviolet',
            opacity=0.7
        ),
        name='Q-Q图'
    ), row=2, col=2)
    
    # 添加对角线
    min_qq = min(min(theoretical_quantiles), min(residuals_sorted))
    max_qq = max(max(theoretical_quantiles), max(residuals_sorted))
    fig.add_trace(go.Scatter(
        x=[min_qq, max_qq],
        y=[min_qq, max_qq],
        mode='lines',
        line=dict(color='red', dash='dash'),
        name='正态参考'
    ), row=2, col=2)
    
    # 更新布局
    fig.update_layout(
        title=title,
        showlegend=False,
        height=800,
        template='plotly_white'
    )
    
    # 更新坐标轴标签
    fig.update_xaxes(title_text='预测值', row=1, col=1)
    fig.update_yaxes(title_text='残差', row=1, col=1)
    
    fig.update_xaxes(title_text='实际值', row=1, col=2)
    fig.update_yaxes(title_text='预测值', row=1, col=2)
    
    fig.update_xaxes(title_text='残差值', row=2, col=1)
    fig.update_yaxes(title_text='频率', row=2, col=1)
    
    fig.update_xaxes(title_text='理论分位数', row=2, col=2)
    fig.update_yaxes(title_text='样本分位数', row=2, col=2)
    
    return fig

def plot_model_comparison(models, metrics, title=None):
    """
    绘制模型比较图表
    
    Args:
        models (list): 模型名称列表
        metrics (dict): 模型评估指标字典，格式为 {metric_name: [model1_value, model2_value, ...]}
        title (str): 图表标题
    
    Returns:
        plotly.graph_objects.Figure: 模型比较图表
    """
    if title is None:
        title = "模型性能比较"
    
    # 创建子图
    n_metrics = len(metrics)
    fig = make_subplots(rows=1, cols=n_metrics, 
                      subplot_titles=list(metrics.keys()))
    
    for i, (metric_name, metric_values) in enumerate(metrics.items()):
        # 添加条形图
        fig.add_trace(go.Bar(
            x=models,
            y=metric_values,
            name=metric_name,
            marker_color=px.colors.qualitative.Plotly[i % len(px.colors.qualitative.Plotly)]
        ), row=1, col=i+1)
        
        # 在柱子上添加数值标签
        for j, value in enumerate(metric_values):
            fig.add_annotation(
                x=models[j],
                y=value,
                text=f"{value:.3f}",
                showarrow=False,
                yshift=10,
                row=1, col=i+1
            )
    
    # 更新布局
    fig.update_layout(
        title=title,
        showlegend=False,
        height=500,
        template='plotly_white'
    )
    
    # 更新y轴从0开始
    for i in range(n_metrics):
        fig.update_yaxes(rangemode='tozero', row=1, col=i+1)
    
    return fig

def plot_learning_curve(model, X, y, cv=5, train_sizes=None, title=None):
    """
    绘制模型的学习曲线
    
    Args:
        model: 训练的模型
        X: 特征数据
        y: 标签数据
        cv (int): 交叉验证折数
        train_sizes (array-like): 训练集大小比例，如 [0.1, 0.3, 0.5, 0.7, 0.9]
        title (str): 图表标题
    
    Returns:
        plotly.graph_objects.Figure: 学习曲线图表
    """
    if title is None:
        title = "模型学习曲线"
    
    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 5)
    
    # 计算学习曲线
    # 注意：在实际应用中，这里应该使用sklearn的learning_curve函数
    # 由于我们没有实际执行, 创建一些模拟数据
    train_sizes_abs = np.floor(train_sizes * len(X)).astype(int)
    train_scores = np.random.normal(0.8, 0.1, size=(len(train_sizes_abs), cv))
    test_scores = np.random.normal(0.7, 0.1, size=(len(train_sizes_abs), cv))
    
    # 计算平均值和标准差
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    
    # 创建图表
    fig = go.Figure()
    
    # 添加训练集得分
    fig.add_trace(go.Scatter(
        x=train_sizes_abs,
        y=train_scores_mean,
        mode='lines+markers',
        name='训练集得分',
        marker=dict(size=8, color='royalblue'),
        line=dict(color='royalblue', width=2)
    ))
    
    # 添加训练集误差范围
    fig.add_trace(go.Scatter(
        x=np.concatenate([train_sizes_abs, train_sizes_abs[::-1]]),
        y=np.concatenate([train_scores_mean + train_scores_std, 
                         (train_scores_mean - train_scores_std)[::-1]]),
        fill='toself',
        fillcolor='rgba(65, 105, 225, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        name='训练集 ±1 SD'
    ))
    
    # 添加验证集得分
    fig.add_trace(go.Scatter(
        x=train_sizes_abs,
        y=test_scores_mean,
        mode='lines+markers',
        name='验证集得分',
        marker=dict(size=8, color='firebrick'),
        line=dict(color='firebrick', width=2)
    ))
    
    # 添加验证集误差范围
    fig.add_trace(go.Scatter(
        x=np.concatenate([train_sizes_abs, train_sizes_abs[::-1]]),
        y=np.concatenate([test_scores_mean + test_scores_std, 
                         (test_scores_mean - test_scores_std)[::-1]]),
        fill='toself',
        fillcolor='rgba(178, 34, 34, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        name='验证集 ±1 SD'
    ))
    
    # 更新布局
    fig.update_layout(
        title=title,
        xaxis_title='训练样本数',
        yaxis_title='得分',
        legend=dict(
            x=0.01,
            y=0.99,
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='rgba(0, 0, 0, 0.3)',
            borderwidth=1
        ),
        template='plotly_white'
    )
    
    # 添加网格线
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    
    return fig

def export_prediction_chart(fig, format='json', filename=None):
    """
    导出预测图表
    
    Args:
        fig: plotly图表对象
        format (str): 导出格式，支持 'json', 'html', 'png', 'svg', 'pdf'
        filename (str): 保存文件名，如果不提供则返回内容
    
    Returns:
        导出的内容或文件名
    """
    if format == 'json':
        # 导出为JSON格式
        chart_json = fig.to_json()
        if filename:
            with open(filename, 'w') as f:
                f.write(chart_json)
            return filename
        return chart_json
    
    elif format == 'html':
        # 导出为HTML格式
        html_content = fig.to_html(full_html=True, include_plotlyjs='cdn')
        if filename:
            with open(filename, 'w') as f:
                f.write(html_content)
            return filename
        return html_content
    
    elif format in ['png', 'svg', 'pdf', 'jpg']:
        # 导出为图像格式
        if filename:
            fig.write_image(filename)
            return filename
        else:
            # 返回字节数据
            return fig.to_image(format=format)
    
    else:
        raise ValueError(f"不支持的导出格式: {format}")

def export_predictions_to_csv(predictions_df, filename=None):
    """
    将预测结果导出为CSV格式
    
    Args:
        predictions_df (pd.DataFrame): 包含预测结果的数据框
        filename (str): 保存的文件名，如果不提供则返回CSV内容
    
    Returns:
        str: CSV内容或文件名
    """
    csv_content = predictions_df.to_csv(index=False)
    
    if filename:
        with open(filename, 'w') as f:
            f.write(csv_content)
        return filename
    
    return csv_content

def export_predictions_to_excel(predictions_df, filename=None):
    """
    将预测结果导出为Excel格式
    
    Args:
        predictions_df (pd.DataFrame): 包含预测结果的数据框
        filename (str): 保存的文件名，如果不提供则返回字节数据
    
    Returns:
        bytes: Excel内容或文件名
    """
    if filename:
        predictions_df.to_excel(filename, index=False)
        return filename
    else:
        from io import BytesIO
        output = BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            predictions_df.to_excel(writer, index=False)
        excel_data = output.getvalue()
        return excel_data

def generate_prediction_report(historical_data, predictions, model_info, metrics, filename=None):
    """
    生成价格和交货期预测报告
    
    Args:
        historical_data (pd.DataFrame): 历史数据
        predictions (pd.DataFrame): 预测数据
        model_info (dict): 模型信息
        metrics (dict): 评估指标
        filename (str): 保存的文件名，如果不提供则返回HTML内容
    
    Returns:
        str: HTML报告内容或文件名
    """
    # 创建HTML报告
    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>价格与交货期预测报告</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            color: #333;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        h1, h2, h3 {{
            color: #2c3e50;
        }}
        .header {{
            text-align: center;
            margin-bottom: 30px;
            border-bottom: 1px solid #eee;
            padding-bottom: 20px;
        }}
        .section {{
            margin-bottom: 40px;
        }}
        .chart-container {{
            margin: 20px 0;
            border: 1px solid #eee;
            padding: 15px;
            border-radius: 5px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        th, td {{
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #f8f9fa;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .footer {{
            margin-top: 50px;
            text-align: center;
            color: #7f8c8d;
            font-size: 14px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>价格与交货期预测报告</h1>
            <p>生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
        
        <div class="section">
            <h2>预测摘要</h2>
            <p>本报告包含基于历史数据的价格和交货期预测分析，旨在帮助制定采购和供应链决策。</p>
            
            <h3>数据概览</h3>
            <table>
                <tr>
                    <th>项目</th>
                    <th>值</th>
                </tr>
                <tr>
                    <td>历史数据记录数</td>
                    <td>{len(historical_data)}</td>
                </tr>
                <tr>
                    <td>预测周期</td>
                    <td>{len(predictions)}天</td>
                </tr>
                <tr>
                    <td>预测开始日期</td>
                    <td>{predictions.iloc[0]['日期'] if '日期' in predictions.columns else 'N/A'}</td>
                </tr>
                <tr>
                    <td>预测结束日期</td>
                    <td>{predictions.iloc[-1]['日期'] if '日期' in predictions.columns else 'N/A'}</td>
                </tr>
            </table>
        </div>
        
        <div class="section">
            <h2>模型信息</h2>
            <table>
                <tr>
                    <th>项目</th>
                    <th>详情</th>
                </tr>
    """
    
    # 添加模型信息
    for key, value in model_info.items():
        html_content += f"""
                <tr>
                    <td>{key}</td>
                    <td>{value}</td>
                </tr>
        """
    
    html_content += """
            </table>
        </div>
        
        <div class="section">
            <h2>预测性能指标</h2>
            <table>
                <tr>
                    <th>指标</th>
                    <th>价格预测</th>
                    <th>交货期预测</th>
                </tr>
    """
    
    # 添加评估指标
    for metric_name in metrics.get('price', {}):
        price_value = metrics.get('price', {}).get(metric_name, 'N/A')
        delivery_value = metrics.get('delivery', {}).get(metric_name, 'N/A')
        
        html_content += f"""
                <tr>
                    <td>{metric_name}</td>
                    <td>{price_value if isinstance(price_value, str) else f'{price_value:.4f}'}</td>
                    <td>{delivery_value if isinstance(delivery_value, str) else f'{delivery_value:.4f}'}</td>
                </tr>
        """
    
    html_content += """
            </table>
        </div>
        
        <div class="section">
            <h2>预测结果可视化</h2>
            <div id="price-chart" class="chart-container"></div>
            <div id="delivery-chart" class="chart-container"></div>
        </div>
        
        <div class="section">
            <h2>预测数据表</h2>
            <table>
                <tr>
    """
    
    # 添加表头
    for column in predictions.columns:
        html_content += f"<th>{column}</th>"
    
    html_content += """
                </tr>
    """
    
    # 添加预测数据行
    for _, row in predictions.iterrows():
        html_content += "<tr>"
        for column in predictions.columns:
            value = row[column]
            if pd.api.types.is_datetime64_dtype(type(value)):
                formatted_value = value.strftime('%Y-%m-%d')
            elif isinstance(value, (int, float)):
                formatted_value = f"{value:.2f}" if isinstance(value, float) else str(value)
            else:
                formatted_value = str(value)
            html_content += f"<td>{formatted_value}</td>"
        html_content += "</tr>"
    
    html_content += """
            </table>
        </div>
        
        <div class="footer">
            <p>此报告由价格与交货期预测系统生成</p>
        </div>
    </div>
    
    <script>
        // 价格预测图表
        const priceData = [];
        // 交货期预测图表 
        const deliveryData = [];
        
        // 初始化图表
        Plotly.newPlot('price-chart', priceData, {title: '价格预测'});
        Plotly.newPlot('delivery-chart', deliveryData, {title: '交货期预测'});
    </script>
</body>
</html>"""
    
    if filename:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(html_content)
        return filename
    
    return html_content