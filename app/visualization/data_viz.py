#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
数据可视化模块

提供各种数据可视化功能，包括时间序列、相关性分析等。
使用Plotly绘制交互式图表。
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import logging

# 获取日志记录器
logger = logging.getLogger(__name__)


def plot_time_series(data, date_col=None, value_cols=None, title=None):
    """
    绘制时间序列图
    
    参数:
        data: pandas.DataFrame, 包含时间序列数据
        date_col: str, 日期列名，如果为None则自动查找
        value_cols: list, 要绘制的数值列名列表，如果为None则使用"价格"和"交货期"
        title: str, 图表标题，如果为None则自动生成
        
    返回:
        plotly.graph_objs.Figure: Plotly图表对象
    """
    try:
        # 检查数据是否为空
        if data is None or data.empty:
            logger.warning("数据为空，无法绘制时间序列图")
            # 返回空的图表
            fig = go.Figure()
            fig.update_layout(title="无数据可供显示")
            return fig
        
        # 如果未指定日期列，查找可能的日期列
        if date_col is None:
            date_cols = [col for col in data.columns if '日期' in col or 'date' in col.lower() or 'time' in col.lower()]
            if date_cols:
                date_col = date_cols[0]
            else:
                # 如果没有找到日期列，尝试使用索引
                if isinstance(data.index, pd.DatetimeIndex):
                    data = data.reset_index()
                    date_col = 'index'
                else:
                    logger.warning("未找到日期列，无法绘制时间序列图")
                    # 返回空的图表
                    fig = go.Figure()
                    fig.update_layout(title="未找到日期列，请指定日期列")
                    return fig
        
        # 确保日期列是日期时间类型
        if date_col in data.columns and not pd.api.types.is_datetime64_dtype(data[date_col]):
            try:
                data[date_col] = pd.to_datetime(data[date_col])
            except Exception as e:
                logger.error(f"日期列转换失败: {str(e)}")
                # 返回空的图表
                fig = go.Figure()
                fig.update_layout(title="日期列格式无效，请检查数据")
                return fig
        
        # 如果未指定值列，使用"价格"和"交货期"
        if value_cols is None:
            value_cols = []
            for col in ['价格', '交货期', 'price', 'delivery_time', 'delivery']:
                if col in data.columns:
                    value_cols.append(col)
            
            # 如果仍然没有找到，使用所有数值列
            if not value_cols:
                value_cols = data.select_dtypes(include=np.number).columns.tolist()
                # 排除日期列和ID列
                value_cols = [col for col in value_cols if col != date_col and not ('id' in col.lower() or 'date' in col.lower())]
                # 限制最多显示5列
                value_cols = value_cols[:5]
        
        # 如果仍然没有值列，无法绘图
        if not value_cols:
            logger.warning("未找到合适的值列，无法绘制时间序列图")
            # 返回空的图表
            fig = go.Figure()
            fig.update_layout(title="未找到合适的值列，请指定要绘制的列")
            return fig
        
        # 检查是否需要多个Y轴
        if len(value_cols) > 1:
            # 创建子图，共用X轴，但每个序列有自己的Y轴
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            
            # 添加第一个序列到主Y轴
            fig.add_trace(
                go.Scatter(
                    x=data[date_col],
                    y=data[value_cols[0]],
                    name=value_cols[0],
                    line=dict(color="blue")
                ),
                secondary_y=False
            )
            
            # 添加第二个序列到次Y轴
            if len(value_cols) > 1:
                fig.add_trace(
                    go.Scatter(
                        x=data[date_col],
                        y=data[value_cols[1]],
                        name=value_cols[1],
                        line=dict(color="red")
                    ),
                    secondary_y=True
                )
            
            # 添加其他序列（如果有）到主Y轴或次Y轴
            for i, col in enumerate(value_cols[2:], 2):
                fig.add_trace(
                    go.Scatter(
                        x=data[date_col],
                        y=data[col],
                        name=col,
                        line=dict(color=px.colors.qualitative.Plotly[i % len(px.colors.qualitative.Plotly)])
                    ),
                    secondary_y=(i % 2 == 1)  # 奇数索引使用次Y轴，偶数使用主Y轴
                )
            
            # 设置坐标轴标题
            fig.update_xaxes(title_text="日期")
            fig.update_yaxes(title_text=value_cols[0], secondary_y=False)
            if len(value_cols) > 1:
                fig.update_yaxes(title_text=value_cols[1], secondary_y=True)
        
        else:
            # 单个序列，直接使用plotly express
            fig = px.line(
                data,
                x=date_col,
                y=value_cols[0],
                title=title or f"{value_cols[0]}随时间的变化趋势"
            )
        
        # 设置图表布局
        fig.update_layout(
            title=title or "时间序列趋势图",
            xaxis_title="日期",
            legend_title="变量",
            hovermode="x unified",
            template="plotly_white"
        )
        
        # 添加网格线
        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
        
        return fig
        
    except Exception as e:
        logger.exception(f"绘制时间序列图出错: {str(e)}")
        # 返回错误信息图表
        fig = go.Figure()
        fig.update_layout(title=f"图表生成出错: {str(e)}")
        return fig


def plot_correlation(data, columns=None, method='pearson', title=None):
    """
    绘制相关性热图
    
    参数:
        data: pandas.DataFrame, 包含要分析的数据
        columns: list, 要分析的列名列表，如果为None则使用所有数值列
        method: str, 相关系数计算方法，'pearson', 'kendall'或'spearman'
        title: str, 图表标题，如果为None则自动生成
        
    返回:
        plotly.graph_objs.Figure: Plotly图表对象
    """
    try:
        # 检查数据是否为空
        if data is None or data.empty:
            logger.warning("数据为空，无法绘制相关性热图")
            # 返回空的图表
            fig = go.Figure()
            fig.update_layout(title="无数据可供显示")
            return fig
        
        # 如果未指定列，使用所有数值列
        if columns is None:
            columns = data.select_dtypes(include=np.number).columns.tolist()
            # 排除ID列
            columns = [col for col in columns if not ('id' in col.lower())]
        
        # 检查指定的列是否都在数据中
        invalid_cols = [col for col in columns if col not in data.columns]
        if invalid_cols:
            logger.warning(f"以下列不在数据中: {invalid_cols}")
            columns = [col for col in columns if col in data.columns]
        
        # 如果没有有效的列，无法绘图
        if not columns:
            logger.warning("没有有效的列，无法绘制相关性热图")
            # 返回空的图表
            fig = go.Figure()
            fig.update_layout(title="未找到有效的数值列，请检查数据")
            return fig
        
        # 计算相关矩阵
        corr_matrix = data[columns].corr(method=method)
        
        # 绘制热图
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale='RdBu_r',  # 红蓝色标，负相关为蓝色，正相关为红色
            zmid=0,  # 将色标中点设为0
            text=np.round(corr_matrix.values, 2),  # 显示相关系数值
            texttemplate='%{text:.2f}',
            hoverongaps=False
        ))
        
        # 设置图表布局
        fig.update_layout(
            title=title or f"特征相关性热图 (方法: {method})",
            xaxis_title="特征",
            yaxis_title="特征",
            xaxis={'side': 'top'},  # x轴标签放在顶部
            template="plotly_white"
        )
        
        return fig
        
    except Exception as e:
        logger.exception(f"绘制相关性热图出错: {str(e)}")
        # 返回错误信息图表
        fig = go.Figure()
        fig.update_layout(title=f"图表生成出错: {str(e)}")
        return fig


def plot_distribution(data, column, bins=30, title=None):
    """
    绘制单变量分布图（直方图和核密度估计）
    
    参数:
        data: pandas.DataFrame, 包含要分析的数据
        column: str, 要分析的列名
        bins: int, 直方图的箱数
        title: str, 图表标题，如果为None则自动生成
        
    返回:
        plotly.graph_objs.Figure: Plotly图表对象
    """
    try:
        # 检查数据和列是否有效
        if data is None or data.empty or column not in data.columns:
            logger.warning(f"数据无效或列 '{column}' 不存在")
            # 返回空的图表
            fig = go.Figure()
            fig.update_layout(title="数据无效或指定的列不存在")
            return fig
        
        # 检查列是否为数值型
        if not pd.api.types.is_numeric_dtype(data[column]):
            logger.warning(f"列 '{column}' 不是数值型，无法绘制分布图")
            # 返回空的图表
            fig = go.Figure()
            fig.update_layout(title=f"列 '{column}' 不是数值型，请选择数值列")
            return fig
        
        # 创建图表
        fig = go.Figure()
        
        # 添加直方图
        fig.add_trace(go.Histogram(
            x=data[column],
            name='直方图',
            nbinsx=bins,
            histnorm='probability density',  # 归一化为概率密度
            opacity=0.6
        ))
        
        # 计算核密度估计（KDE）
        try:
            from scipy import stats
            
            # 去除NA值
            kde_data = data[column].dropna()
            
            # 只有在数据足够的情况下才绘制KDE
            if len(kde_data) > 5:
                kde = stats.gaussian_kde(kde_data)
                x_range = np.linspace(kde_data.min(), kde_data.max(), 1000)
                y_values = kde(x_range)
                
                # 添加KDE曲线
                fig.add_trace(go.Scatter(
                    x=x_range,
                    y=y_values,
                    mode='lines',
                    name='核密度估计',
                    line=dict(color='red', width=2)
                ))
        except Exception as e:
            logger.warning(f"绘制核密度估计曲线出错: {str(e)}")
            # 继续绘制直方图，不添加KDE
        
        # 添加均值线
        mean_val = data[column].mean()
        median_val = data[column].median()
        
        fig.add_vline(
            x=mean_val, 
            line_dash="dash",
            line_color="green",
            annotation_text=f"均值: {mean_val:.2f}",
            annotation_position="top right"
        )
        
        fig.add_vline(
            x=median_val, 
            line_dash="dash",
            line_color="blue",
            annotation_text=f"中位数: {median_val:.2f}",
            annotation_position="top left"
        )
        
        # 设置图表布局
        fig.update_layout(
            title=title or f"{column} 分布图",
            xaxis_title=column,
            yaxis_title="密度",
            bargap=0.01,  # 柱状图间隙
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        return fig
        
    except Exception as e:
        logger.exception(f"绘制分布图出错: {str(e)}")
        # 返回错误信息图表
        fig = go.Figure()
        fig.update_layout(title=f"图表生成出错: {str(e)}")
        return fig


def plot_scatter_matrix(data, columns=None, color=None, size=None, title=None):
    """
    绘制散点矩阵图
    
    参数:
        data: pandas.DataFrame, 包含要分析的数据
        columns: list, 要分析的列名列表，如果为None则使用所有数值列（最多5个）
        color: str, 用于着色的列名
        size: str, 用于调整点大小的列名
        title: str, 图表标题，如果为None则自动生成
        
    返回:
        plotly.graph_objs.Figure: Plotly图表对象
    """
    try:
        # 检查数据是否为空
        if data is None or data.empty:
            logger.warning("数据为空，无法绘制散点矩阵图")
            # 返回空的图表
            fig = go.Figure()
            fig.update_layout(title="无数据可供显示")
            return fig
        
        # 如果未指定列，使用所有数值列（最多5个）
        if columns is None:
            columns = data.select_dtypes(include=np.number).columns.tolist()
            # 排除ID列
            columns = [col for col in columns if not ('id' in col.lower())]
            # 限制最多显示5列
            columns = columns[:5]
        
        # 检查指定的列是否都在数据中
        invalid_cols = [col for col in columns if col not in data.columns]
        if invalid_cols:
            logger.warning(f"以下列不在数据中: {invalid_cols}")
            columns = [col for col in columns if col in data.columns]
        
        # 如果没有有效的列，无法绘图
        if not columns or len(columns) < 2:
            logger.warning("没有足够的有效列，无法绘制散点矩阵图")
            # 返回空的图表
            fig = go.Figure()
            fig.update_layout(title="没有足够的有效数值列，请检查数据")
            return fig
        
        # 检查color和size列
        if color is not None and color not in data.columns:
            logger.warning(f"颜色列 '{color}' 不存在，不使用颜色映射")
            color = None
        
        if size is not None and size not in data.columns:
            logger.warning(f"大小列 '{size}' 不存在，不调整点大小")
            size = None
        
        # 绘制散点矩阵图
        fig = px.scatter_matrix(
            data,
            dimensions=columns,
            color=color,
            size=size,
            title=title or "特征散点矩阵图",
            opacity=0.7
        )
        
        # 设置图表布局
        fig.update_layout(
            template="plotly_white",
            dragmode='select',
            width=800,
            height=800
        )
        
        # 调整图表外观
        fig.update_traces(
            diagonal_visible=False,  # 不显示对角线
            showupperhalf=True,  # 显示上半部分（默认）
            marker=dict(size=5)  # 默认点大小
        )
        
        return fig
        
    except Exception as e:
        logger.exception(f"绘制散点矩阵图出错: {str(e)}")
        # 返回错误信息图表
        fig = go.Figure()
        fig.update_layout(title=f"图表生成出错: {str(e)}")
        return fig


def plot_boxplot(data, columns=None, group_by=None, title=None):
    """
    绘制箱线图
    
    参数:
        data: pandas.DataFrame, 包含要分析的数据
        columns: list, 要分析的列名列表，如果为None则使用所有数值列
        group_by: str, 用于分组的列名
        title: str, 图表标题，如果为None则自动生成
        
    返回:
        plotly.graph_objs.Figure: Plotly图表对象
    """
    try:
        # 检查数据是否为空
        if data is None or data.empty:
            logger.warning("数据为空，无法绘制箱线图")
            # 返回空的图表
            fig = go.Figure()
            fig.update_layout(title="无数据可供显示")
            return fig
        
        # 如果未指定列，使用所有数值列
        if columns is None:
            columns = data.select_dtypes(include=np.number).columns.tolist()
            # 排除ID列和分组列
            columns = [col for col in columns if not ('id' in col.lower()) and col != group_by]
        
        # 检查指定的列是否都在数据中
        invalid_cols = [col for col in columns if col not in data.columns]
        if invalid_cols:
            logger.warning(f"以下列不在数据中: {invalid_cols}")
            columns = [col for col in columns if col in data.columns]
        
        # 如果没有有效的列，无法绘图
        if not columns:
            logger.warning("没有有效的列，无法绘制箱线图")
            # 返回空的图表
            fig = go.Figure()
            fig.update_layout(title="未找到有效的数值列，请检查数据")
            return fig
        
        # 检查分组列
        if group_by is not None and group_by not in data.columns:
            logger.warning(f"分组列 '{group_by}' 不存在，不使用分组")
            group_by = None
        
        # 绘制箱线图
        if group_by is None:
            # 不分组，直接绘制每个列的箱线图
            fig = go.Figure()
            
            for column in columns:
                fig.add_trace(go.Box(
                    y=data[column],
                    name=column,
                    boxmean=True,  # 显示均值
                    boxpoints='suspectedoutliers'  # 只显示离群点
                ))
            
            # 设置图表布局
            fig.update_layout(
                title=title or "特征箱线图",
                yaxis_title="值",
                template="plotly_white"
            )
        
        else:
            # 使用分组绘制箱线图
            fig = go.Figure()
            
            # 获取分组唯一值
            groups = data[group_by].unique()
            
            for column in columns:
                for group in groups:
                    group_data = data[data[group_by] == group]
                    
                    fig.add_trace(go.Box(
                        y=group_data[column],
                        name=f"{column} - {group}",
                        boxmean=True,  # 显示均值
                        boxpoints='suspectedoutliers'  # 只显示离群点
                    ))
            
            # 设置图表布局
            fig.update_layout(
                title=title or f"特征箱线图 (按 {group_by} 分组)",
                yaxis_title="值",
                template="plotly_white"
            )
        
        return fig
        
    except Exception as e:
        logger.exception(f"绘制箱线图出错: {str(e)}")
        # 返回错误信息图表
        fig = go.Figure()
        fig.update_layout(title=f"图表生成出错: {str(e)}")
        return fig


def plot_seasonal_decomposition(data, date_col=None, value_col=None, period=None, title=None):
    """
    绘制时间序列季节性分解图
    
    参数:
        data: pandas.DataFrame, 包含时间序列数据
        date_col: str, 日期列名，如果为None则自动查找
        value_col: str, 值列名，如果为None则使用"价格"
        period: int, 季节性周期，如果为None则自动检测
        title: str, 图表标题，如果为None则自动生成
        
    返回:
        plotly.graph_objs.Figure: Plotly图表对象
    """
    try:
        # 检查数据是否为空
        if data is None or data.empty:
            logger.warning("数据为空，无法绘制季节性分解图")
            # 返回空的图表
            fig = go.Figure()
            fig.update_layout(title="无数据可供显示")
            return fig
        
        # 如果未指定日期列，查找可能的日期列
        if date_col is None:
            date_cols = [col for col in data.columns if '日期' in col or 'date' in col.lower() or 'time' in col.lower()]
            if date_cols:
                date_col = date_cols[0]
            else:
                # 如果没有找到日期列，尝试使用索引
                if isinstance(data.index, pd.DatetimeIndex):
                    data = data.reset_index()
                    date_col = 'index'
                else:
                    logger.warning("未找到日期列，无法绘制季节性分解图")
                    # 返回空的图表
                    fig = go.Figure()
                    fig.update_layout(title="未找到日期列，请指定日期列")
                    return fig
        
        # 确保日期列是日期时间类型
        if date_col in data.columns and not pd.api.types.is_datetime64_dtype(data[date_col]):
            try:
                data[date_col] = pd.to_datetime(data[date_col])
            except Exception as e:
                logger.error(f"日期列转换失败: {str(e)}")
                # 返回空的图表
                fig = go.Figure()
                fig.update_layout(title="日期列格式无效，请检查数据")
                return fig
        
        # 如果未指定值列，使用"价格"
        if value_col is None:
            for col in ['价格', 'price', 'value']:
                if col in data.columns:
                    value_col = col
                    break
            
            # 如果仍然没有找到，使用第一个数值列
            if value_col is None:
                num_cols = data.select_dtypes(include=np.number).columns.tolist()
                if num_cols:
                    value_col = num_cols[0]
                else:
                    logger.warning("未找到合适的值列，无法绘制季节性分解图")
                    # 返回空的图表
                    fig = go.Figure()
                    fig.update_layout(title="未找到合适的值列，请指定要分析的列")
                    return fig
        
        # 检查值列是否在数据中且为数值型
        if value_col not in data.columns:
            logger.warning(f"值列 '{value_col}' 不存在")
            # 返回空的图表
            fig = go.Figure()
            fig.update_layout(title=f"列 '{value_col}' 不存在，请检查数据")
            return fig
        
        if not pd.api.types.is_numeric_dtype(data[value_col]):
            logger.warning(f"值列 '{value_col}' 不是数值型")
            # 返回空的图表
            fig = go.Figure()
            fig.update_layout(title=f"列 '{value_col}' 不是数值型，请选择数值列")
            return fig
        
        # 排序数据
        data = data.sort_values(by=date_col)
        
        # 设置索引为日期
        ts_data = data.set_index(date_col)[value_col]
        
        # 如果未指定周期，尝试检测
        if period is None:
            # 尝试推断周期
            # 对于每日数据常见周期: 7(周)、30或31(月)、365或366(年)
            # 对于月度数据常见周期: 12(年)
            # 对于季度数据常见周期: 4(年)
            
            # 检测数据频率
            if len(ts_data) >= 2:
                try:
                    # 计算数据频率
                    diff = ts_data.index[1] - ts_data.index[0]
                    if diff.days == 1:  # 日级数据
                        if len(ts_data) >= 365:
                            period = 365  # 年度周期
                        elif len(ts_data) >= 30:
                            period = 30  # 月度周期
                        else:
                            period = 7  # 周度周期
                    elif diff.days >= 28 and diff.days <= 31:  # 月级数据
                        period = 12  # 年度周期
                    elif diff.days >= 90 and diff.days <= 92:  # 季级数据
                        period = 4  # 年度周期
                    else:
                        period = min(len(ts_data) // 4, 52)  # 默认周期
                except Exception:
                    period = min(len(ts_data) // 4, 52)  # 默认周期
            else:
                period = 2  # 默认最小周期
        
        # 确保周期有效
        period = max(2, min(period, len(ts_data) // 2))
        
        # 计算移动平均作为趋势
        trend = ts_data.rolling(window=period, center=True).mean()
        
        # 去除趋势
        detrended = ts_data - trend
        
        # 计算季节性成分
        # 将数据按周期分组，然后计算每个组内的平均值
        grouped = detrended.dropna().reset_index()
        grouped['season_index'] = (grouped.index % period)
        
        seasonal_means = grouped.groupby('season_index')[value_col].mean()
        seasonal = pd.Series(index=grouped.index)
        for i, idx in enumerate(grouped.index):
            season_idx = i % period
            if season_idx in seasonal_means.index:
                seasonal.loc[idx] = seasonal_means.loc[season_idx]
            else:
                seasonal.loc[idx] = 0
                
        seasonal.index = grouped[date_col]
        
        # 计算残差
        residual = ts_data - trend - seasonal
        
        # 创建子图
        fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.02,
                            subplot_titles=["原始数据", "趋势成分", "季节性成分", "残差成分"])
        
        # 添加原始数据
        fig.add_trace(
            go.Scatter(x=ts_data.index, y=ts_data.values, mode='lines', name='原始数据'),
            row=1, col=1
        )
        
        # 添加趋势成分
        fig.add_trace(
            go.Scatter(x=trend.index, y=trend.values, mode='lines', name='趋势成分', line=dict(color='red')),
            row=2, col=1
        )
        
        # 添加季节性成分
        fig.add_trace(
            go.Scatter(x=seasonal.index, y=seasonal.values, mode='lines', name='季节性成分', line=dict(color='green')),
            row=3, col=1
        )
        
        # 添加残差成分
        fig.add_trace(
            go.Scatter(x=residual.index, y=residual.values, mode='lines', name='残差成分', line=dict(color='purple')),
            row=4, col=1
        )
        
        # 设置图表布局
        fig.update_layout(
            title=title or f"{value_col} 季节性分解 (周期: {period})",
            height=800,
            showlegend=False,
            template="plotly_white"
        )
        
        # 添加日期范围选择器
        fig.update_layout(
            xaxis4=dict(
                rangeslider=dict(visible=True),
                type="date"
            )
        )
        
        return fig
        
    except Exception as e:
        logger.exception(f"绘制季节性分解图出错: {str(e)}")
        # 返回错误信息图表
        fig = go.Figure()
        fig.update_layout(title=f"图表生成出错: {str(e)}")
        return fig


if __name__ == "__main__":
    # 测试函数
    import pandas as pd
    import numpy as np
    
    # 设置日志格式
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 生成测试数据
    np.random.seed(42)
    
    # 创建日期范围
    date_range = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
    
    # 创建价格和交货期数据
    base_price = 100
    price_trend = np.linspace(0, 30, len(date_range))  # 上升趋势
    price_seasonality = 10 * np.sin(2 * np.pi * np.arange(len(date_range)) / 365)  # 年度季节性
    price_weekly = 5 * np.sin(2 * np.pi * np.arange(len(date_range)) / 7)  # 每周季节性
    price_noise = np.random.normal(0, 3, len(date_range))  # 随机噪声
    
    base_delivery = 30
    delivery_trend = np.linspace(-5, 5, len(date_range))  # 轻微变化趋势
    delivery_seasonality = 5 * np.sin(2 * np.pi * np.arange(len(date_range)) / 180)  # 半年季节性
    delivery_noise = np.random.normal(0, 2, len(date_range))  # 随机噪声
    
    # 创建测试数据
    test_data = pd.DataFrame({
        '日期': date_range,
        '价格': base_price + price_trend + price_seasonality + price_weekly + price_noise,
        '交货期': base_delivery + delivery_trend + delivery_seasonality + delivery_noise,
        '类别': np.random.choice(['A', 'B', 'C', 'D'], len(date_range)),
        '数量': np.random.randint(50, 200, len(date_range))
    })
    
    # 测试时间序列图
    print("测试时间序列图...")
    fig1 = plot_time_series(test_data)
    
    # 测试相关性热图
    print("测试相关性热图...")
    fig2 = plot_correlation(test_data)
    
    # 测试分布图
    print("测试分布图...")
    fig3 = plot_distribution(test_data, '价格')
    
    # 测试散点矩阵图
    print("测试散点矩阵图...")
    fig4 = plot_scatter_matrix(test_data, columns=['价格', '交货期', '数量'], color='类别')
    
    # 测试箱线图
    print("测试箱线图...")
    fig5 = plot_boxplot(test_data, columns=['价格', '交货期'], group_by='类别')
    
    # 测试季节性分解图
    print("测试季节性分解图...")
    fig6 = plot_seasonal_decomposition(test_data, value_col='价格', period=30)
    
    # 如果在Jupyter环境中，可以显示图表
    # fig1.show()
    # fig2.show()
    # fig3.show()
    # fig4.show()
    # fig5.show()
    # fig6.show()
    
    print("测试完成!")