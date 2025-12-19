#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
数据和可视化导出模块

提供各种导出功能，包括数据导出到CSV/Excel、图表导出为图像、生成PDF报告等。
"""

import os
import pandas as pd
import numpy as np
import base64
import json
from datetime import datetime
import io
import plotly
from PIL import Image
import logging
import markdown
import pdfkit
from jinja2 import Template


# 获取日志记录器
logger = logging.getLogger(__name__)


def export_data_to_csv(data, filepath=None, encoding='utf-8-sig'):
    """
    将数据导出为CSV文件
    
    参数:
        data: pandas.DataFrame, 要导出的数据
        filepath: str, 导出文件路径，如果为None则返回文件内容字符串
        encoding: str, 文件编码，默认为'utf-8-sig'以支持Excel中的中文显示
        
    返回:
        如果filepath为None，返回CSV文件内容字符串；否则返回None
    """
    try:
        if data is None or not isinstance(data, pd.DataFrame) or data.empty:
            logger.warning("无效的数据，无法导出为CSV")
            return None
        
        # 将数据转换为CSV
        csv_data = data.to_csv(index=False, encoding=encoding)
        
        # 如果指定了文件路径，保存到文件
        if filepath:
            # 确保目录存在
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
            
            with open(filepath, 'w', encoding=encoding) as f:
                f.write(csv_data)
            
            logger.info(f"数据已成功导出至: {filepath}")
            return filepath
        
        # 否则返回CSV内容
        return csv_data
        
    except Exception as e:
        logger.exception(f"导出CSV出错: {str(e)}")
        return None


def export_data_to_excel(data, filepath=None, sheet_name='Sheet1'):
    """
    将数据导出为Excel文件
    
    参数:
        data: pandas.DataFrame或dict, 要导出的数据，如果是dict则键为sheet名，值为DataFrame
        filepath: str, 导出文件路径，如果为None则返回Excel文件的字节流
        sheet_name: str, 工作表名，仅在data为DataFrame时使用
        
    返回:
        如果filepath为None，返回Excel文件的字节流；否则返回None
    """
    try:
        # 检查数据有效性
        if data is None:
            logger.warning("无效的数据，无法导出为Excel")
            return None
        
        # 创建BytesIO对象来存储Excel内容
        output = io.BytesIO()
        
        # 如果data是DataFrame，直接导出
        if isinstance(data, pd.DataFrame):
            if data.empty:
                logger.warning("数据为空，无法导出为Excel")
                return None
            
            # 创建ExcelWriter对象
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                data.to_excel(writer, sheet_name=sheet_name, index=False)
        
        # 如果data是字典，导出多个工作表
        elif isinstance(data, dict):
            if not data:
                logger.warning("数据字典为空，无法导出为Excel")
                return None
            
            # 检查每个工作表的数据
            empty_sheets = []
            for sheet, df in data.items():
                if not isinstance(df, pd.DataFrame) or df.empty:
                    empty_sheets.append(sheet)
            
            # 如果有空工作表，移除它们
            for sheet in empty_sheets:
                logger.warning(f"工作表 '{sheet}' 数据为空，将被忽略")
                del data[sheet]
            
            if not data:
                logger.warning("所有工作表都为空，无法导出为Excel")
                return None
            
            # 创建ExcelWriter对象
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                for sheet, df in data.items():
                    df.to_excel(writer, sheet_name=sheet, index=False)
        
        else:
            logger.warning("数据类型无效，必须是DataFrame或字典")
            return None
        
        # 获取输出的字节
        excel_data = output.getvalue()
        
        # 如果指定了文件路径，保存到文件
        if filepath:
            # 确保目录存在
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
            
            with open(filepath, 'wb') as f:
                f.write(excel_data)
            
            logger.info(f"数据已成功导出至: {filepath}")
            return filepath
        
        # 否则返回Excel内容
        return excel_data
        
    except Exception as e:
        logger.exception(f"导出Excel出错: {str(e)}")
        return None


def export_figure_to_image(fig, filepath=None, format='png', width=None, height=None, scale=2):
    """
    将Plotly图表导出为图像文件
    
    参数:
        fig: plotly.graph_objects.Figure, 要导出的Plotly图表
        filepath: str, 导出文件路径，如果为None则返回图像字节流
        format: str, 图像格式，'png', 'jpeg', 'webp', 'svg', 'pdf'
        width: int, 图像宽度，默认为None（使用图表默认宽度）
        height: int, 图像高度，默认为None（使用图表默认高度）
        scale: int, 图像缩放比例，默认为2（提高分辨率）
        
    返回:
        如果filepath为None，返回图像的字节流；否则返回None
    """
    try:
        # 检查图表有效性
        if fig is None:
            logger.warning("无效的图表，无法导出为图像")
            return None
        
        # 确保格式有效
        format = format.lower()
        if format not in ['png', 'jpeg', 'jpg', 'webp', 'svg', 'pdf']:
            logger.warning(f"不支持的图像格式 '{format}'，已改为使用 'png'")
            format = 'png'
        
        # 处理jpg/jpeg格式一致性
        if format == 'jpg':
            format = 'jpeg'
        
        # 导出图像
        img_bytes = fig.to_image(
            format=format,
            width=width,
            height=height,
            scale=scale
        )
        
        # 如果指定了文件路径，保存到文件
        if filepath:
            # 确保目录存在
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
            
            with open(filepath, 'wb') as f:
                f.write(img_bytes)
            
            logger.info(f"图表已成功导出至: {filepath}")
            return filepath
        
        # 否则返回图像字节流
        return img_bytes
        
    except Exception as e:
        logger.exception(f"导出图表为图像出错: {str(e)}")
        return None


def get_download_link(data, filename, mime_type, text=None):
    """
    创建文件下载链接（用于Streamlit）
    
    参数:
        data: bytes或str, 文件内容
        filename: str, 下载时的文件名
        mime_type: str, 文件MIME类型
        text: str, 链接显示文本，如果为None则使用filename
        
    返回:
        str: HTML下载链接
    """
    try:
        # 检查数据有效性
        if data is None:
            logger.warning("无效的数据，无法创建下载链接")
            return None
        
        # 如果是字符串类型，转换为字节
        if isinstance(data, str):
            data = data.encode('utf-8')
        
        # 编码数据为base64
        b64 = base64.b64encode(data).decode()
        
        # 设置链接文本
        if text is None:
            text = filename
        
        # 创建HTML链接
        href = f'<a href="data:{mime_type};base64,{b64}" download="{filename}">{text}</a>'
        
        return href
        
    except Exception as e:
        logger.exception(f"创建下载链接出错: {str(e)}")
        return None


def export_all_figures(figures, directory, prefix='figure', format='png'):
    """
    将多个图表导出为图像文件
    
    参数:
        figures: dict, 图表字典，键为图表名称，值为plotly.graph_objects.Figure对象
        directory: str, 导出目录路径
        prefix: str, 文件名前缀
        format: str, 图像格式，'png', 'jpeg', 'webp', 'svg', 'pdf'
        
    返回:
        dict: 导出的文件路径字典，键为图表名称，值为文件路径
    """
    try:
        # 检查图表字典有效性
        if not figures or not isinstance(figures, dict):
            logger.warning("无效的图表字典，无法导出图像")
            return {}
        
        # 确保目录存在
        os.makedirs(directory, exist_ok=True)
        
        # 存储导出文件路径
        exported_files = {}
        
        # 遍历图表并导出
        for name, fig in figures.items():
            if fig is not None:
                # 创建文件名
                safe_name = "".join([c if c.isalnum() else "_" for c in name])
                filepath = os.path.join(directory, f"{prefix}_{safe_name}.{format}")
                
                # 导出图表
                export_figure_to_image(fig, filepath, format)
                
                # 记录导出的文件路径
                exported_files[name] = filepath
            else:
                logger.warning(f"图表 '{name}' 无效，已跳过")
        
        logger.info(f"已成功导出 {len(exported_files)} 个图表到 {directory}")
        return exported_files
        
    except Exception as e:
        logger.exception(f"批量导出图表出错: {str(e)}")
        return {}


def generate_analysis_report(data, predictions, figures, model_results, filepath=None, report_type='html'):
    """
    生成分析报告
    
    参数:
        data: pandas.DataFrame, 原始数据
        predictions: pandas.DataFrame, 预测结果
        figures: dict, 图表字典，键为图表名称，值为plotly.graph_objects.Figure对象
        model_results: dict, 模型评估结果
        filepath: str, 导出文件路径，如果为None则返回报告内容
        report_type: str, 报告类型，'html'或'pdf'
        
    返回:
        如果filepath为None，返回报告内容；否则返回None
    """
    try:
        # 检查数据有效性
        if data is None or predictions is None:
            logger.warning("无效的数据或预测结果，无法生成报告")
            return None
        
        # 创建报告目录
        if filepath:
            report_dir = os.path.dirname(os.path.abspath(filepath))
            os.makedirs(report_dir, exist_ok=True)
            
            # 为图片创建子目录
            images_dir = os.path.join(report_dir, "images")
            os.makedirs(images_dir, exist_ok=True)
        else:
            # 创建临时目录
            import tempfile
            report_dir = tempfile.mkdtemp()
            images_dir = os.path.join(report_dir, "images")
            os.makedirs(images_dir, exist_ok=True)
        
        # 导出图表为图像
        image_files = {}
        if figures:
            for name, fig in figures.items():
                if fig is not None:
                    # 创建文件名
                    safe_name = "".join([c if c.isalnum() else "_" for c in name])
                    img_path = os.path.join(images_dir, f"{safe_name}.png")
                    
                    # 将图表保存为图像
                    export_figure_to_image(fig, img_path, format='png')
                    
                    # 记录图像文件相对路径
                    image_files[name] = os.path.relpath(img_path, report_dir)
        
        # 获取当前时间
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # 创建HTML报告内容
        html_template = """
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>价格与交货期预测分析报告</title>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    line-height: 1.6;
                    margin: 20px;
                    max-width: 1200px;
                    margin: 0 auto;
                    padding: 20px;
                }
                h1, h2, h3, h4 {
                    color: #2c3e50;
                }
                table {
                    border-collapse: collapse;
                    width: 100%;
                    margin-bottom: 20px;
                }
                th, td {
                    border: 1px solid #ddd;
                    padding: 8px;
                    text-align: left;
                }
                th {
                    background-color: #f2f2f2;
                }
                .figure {
                    margin: 20px 0;
                    text-align: center;
                }
                .figure img {
                    max-width: 100%;
                    height: auto;
                }
                .figure-caption {
                    font-style: italic;
                    margin-top: 10px;
                    color: #666;
                }
                .metrics {
                    display: flex;
                    flex-wrap: wrap;
                    justify-content: space-between;
                    margin: 20px 0;
                }
                .metric-card {
                    background-color: #f9f9f9;
                    border-radius: 5px;
                    padding: 15px;
                    margin: 10px 0;
                    width: 45%;
                    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
                }
                .summary {
                    background-color: #f0f7ff;
                    padding: 15px;
                    border-left: 5px solid #3498db;
                    margin-bottom: 20px;
                }
                .footer {
                    margin-top: 40px;
                    border-top: 1px solid #eee;
                    padding-top: 10px;
                    font-size: 0.9em;
                    color: #777;
                }
                @media print {
                    body {
                        margin: 0;
                        padding: 10px;
                    }
                    .no-print {
                        display: none;
                    }
                }
            </style>
        </head>
        <body>
            <h1>价格与交货期预测分析报告</h1>
            <p>生成时间: {{ timestamp }}</p>
            
            <div class="summary">
                <h2>分析摘要</h2>
                <p>该报告基于历史数据分析了价格和交货期的趋势与预测结果。分析使用了机器学习模型进行预测，并提供了多种可视化图表以帮助理解数据特征和模型表现。</p>
            </div>
            
            <h2>数据概览</h2>
            <p>数据记录数: {{ data_rows }} 行，{{ data_cols }} 列</p>
            
            <h3>数据样例</h3>
            <div style="max-width: 100%; overflow-x: auto;">
                {{ data_sample_html }}
            </div>
            
            <h2>预测结果概览</h2>
            <p>预测记录数: {{ pred_rows }} 行，{{ pred_cols }} 列</p>
            
            <h3>预测样例</h3>
            <div style="max-width: 100%; overflow-x: auto;">
                {{ pred_sample_html }}
            </div>
            
            <h2>模型评估指标</h2>
            <div class="metrics">
                {% for model_name, metrics in model_results.items() %}
                <div class="metric-card">
                    <h3>{{ model_name }}</h3>
                    <ul>
                        {% for metric_name, value in metrics.items() %}
                        <li><strong>{{ metric_name }}:</strong> {{ value }}</li>
                        {% endfor %}
                    </ul>
                </div>
                {% endfor %}
            </div>
            
            <h2>数据可视化</h2>
            {% for image_name, image_path in image_files.items() %}
            <div class="figure">
                <img src="{{ image_path }}" alt="{{ image_name }}">
                <div class="figure-caption">{{ image_name }}</div>
            </div>
            {% endfor %}
            
            <div class="footer">
                <p>此报告由价格与交货期预测系统自动生成。</p>
            </div>
        </body>
        </html>
        """
        
        # 填充模板
        template = Template(html_template)
        html_content = template.render(
            timestamp=now,
            data_rows=len(data),
            data_cols=len(data.columns),
            data_sample_html=data.head(5).to_html(index=False, classes='table table-striped'),
            pred_rows=len(predictions),
            pred_cols=len(predictions.columns),
            pred_sample_html=predictions.head(5).to_html(index=False, classes='table table-striped'),
            model_results=model_results or {},
            image_files=image_files
        )
        
        # 如果是PDF报告
        if report_type == 'pdf':
            try:
                if filepath is None:
                    filepath = os.path.join(report_dir, "report.pdf")
                    
                # 将HTML转换为PDF
                pdfkit.from_string(html_content, filepath)
                
                # 如果未指定输出路径，读取PDF内容并返回
                if filepath == os.path.join(report_dir, "report.pdf"):
                    with open(filepath, 'rb') as f:
                        pdf_content = f.read()
                    
                    import shutil
                    # 清理临时目录
                    shutil.rmtree(report_dir)
                    
                    return pdf_content
                
                logger.info(f"PDF报告已成功生成: {filepath}")
                return filepath
                
            except Exception as e:
                logger.exception(f"生成PDF报告出错: {str(e)}")
                logger.info("尝试生成HTML报告作为备选")
                report_type = 'html'
        
        # HTML报告
        if report_type == 'html':
            if filepath:
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(html_content)
                
                logger.info(f"HTML报告已成功生成: {filepath}")
                return filepath
            else:
                # 清理临时目录
                import shutil
                shutil.rmtree(report_dir)
                
                return html_content
        
    except Exception as e:
        logger.exception(f"生成分析报告出错: {str(e)}")
        return None


def export_model_config(model_config, filepath=None, format='json'):
    """
    导出模型配置
    
    参数:
        model_config: dict, 模型配置信息
        filepath: str, 导出文件路径，如果为None则返回配置内容
        format: str, 文件格式，'json'或'yaml'
        
    返回:
        如果filepath为None，返回配置内容；否则返回None
    """
    try:
        # 检查配置有效性
        if model_config is None or not isinstance(model_config, dict):
            logger.warning("无效的模型配置，无法导出")
            return None
        
        # 导出为JSON
        if format.lower() == 'json':
            config_content = json.dumps(model_config, indent=2, ensure_ascii=False)
            
            # 如果指定了文件路径，保存到文件
            if filepath:
                # 确保目录存在
                os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
                
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(config_content)
                
                logger.info(f"模型配置已成功导出至: {filepath}")
                return filepath
            
            # 否则返回配置内容
            return config_content
        
        # 导出为YAML
        elif format.lower() == 'yaml':
            try:
                import yaml
                config_content = yaml.dump(model_config, sort_keys=False, allow_unicode=True)
                
                # 如果指定了文件路径，保存到文件
                if filepath:
                    # 确保目录存在
                    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
                    
                    with open(filepath, 'w', encoding='utf-8') as f:
                        f.write(config_content)
                    
                    logger.info(f"模型配置已成功导出至: {filepath}")
                    return filepath
                
                # 否则返回配置内容
                return config_content
            
            except ImportError:
                logger.warning("未安装PyYAML库，无法导出为YAML格式。改为使用JSON格式。")
                return export_model_config(model_config, filepath, 'json')
        
        else:
            logger.warning(f"不支持的格式 '{format}'，已改为使用JSON格式")
            return export_model_config(model_config, filepath, 'json')
        
    except Exception as e:
        logger.exception(f"导出模型配置出错: {str(e)}")
        return None


if __name__ == "__main__":
    # 测试函数
    import numpy as np
    import plotly.graph_objects as go
    
    # 设置日志格式
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 生成测试数据
    np.random.seed(42)
    
    # 创建日期范围
    dates = pd.date_range(start='2023-01-01', end='2023-01-31', freq='D')
    
    # 创建测试数据框
    data = pd.DataFrame({
        '日期': dates,
        '价格': np.random.normal(100, 10, len(dates)),
        '交货期': np.random.normal(30, 5, len(dates))
    })
    
    # 创建预测数据
    forecast = pd.DataFrame({
        '日期': pd.date_range(start='2023-02-01', end='2023-02-15', freq='D'),
        '价格': np.random.normal(105, 12, 15),
        '交货期': np.random.normal(28, 4, 15)
    })
    
    # 创建测试图表
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=data['日期'], y=data['价格'], mode='lines', name='价格'))
    fig1.update_layout(title='价格时间序列')
    
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=data['日期'], y=data['交货期'], mode='lines', name='交货期'))
    fig2.update_layout(title='交货期时间序列')
    
    # 创建图表字典
    figures = {
        '价格时间序列': fig1,
        '交货期时间序列': fig2
    }
    
    # 创建模型结果
    model_results = {
        '价格预测模型': {
            'RMSE': 8.42,
            'MAE': 6.75,
            'R²': 0.82
        },
        '交货期预测模型': {
            'RMSE': 3.24,
            'MAE': 2.56,
            'R²': 0.78
        }
    }
    
    # 测试CSV导出
    print("测试CSV导出...")
    csv_result = export_data_to_csv(data, 'test_export.csv')
    
    # 测试Excel导出
    print("测试Excel导出...")
    excel_result = export_data_to_excel({
        '原始数据': data, 
        '预测结果': forecast
    }, 'test_export.xlsx')
    
    # 测试图像导出
    print("测试图像导出...")
    img_result = export_figure_to_image(fig1, 'test_figure.png')
    
    # 测试批量图像导出
    print("测试批量图像导出...")
    export_all_figures(figures, '.', 'test')
    
    # 测试报告生成
    print("测试HTML报告生成...")
    report_result = generate_analysis_report(
        data, forecast, figures, model_results, 'test_report.html'
    )
    
    print("测试完成!")