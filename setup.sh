#!/bin/bash

echo "价格与交货期预测系统 - 安装脚本"
echo "==========================================="
echo ""

# 检查Python是否已安装
echo "检查Python安装..."
if ! command -v python3 &> /dev/null; then
    echo "[错误] Python未安装，请先安装Python 3.8或更高版本。"
    echo "您可以从 https://www.python.org/downloads/ 下载Python。"
    exit 1
fi

# 显示Python版本
python3 --version
echo ""

# 检查pip是否可用
echo "检查pip..."
if ! command -v pip3 &> /dev/null; then
    echo "[错误] pip未找到，请检查Python安装。"
    exit 1
fi

# 确保目录结构存在
echo "创建目录结构..."
mkdir -p data/raw
mkdir -p data/processed
mkdir -p data/sample
mkdir -p models
mkdir -p reports
mkdir -p logs
mkdir -p exports

# 提示用户是否创建虚拟环境
echo ""
echo "是否创建虚拟环境? [y/n]"
echo "推荐创建虚拟环境以避免依赖冲突。"
read create_venv

# 处理用户选择
if [[ $create_venv == "y" || $create_venv == "Y" ]]; then
    # 检查venv模块
    if ! python3 -m venv --help &> /dev/null; then
        echo "[警告] Python venv模块不可用，尝试使用pip安装virtualenv..."
        pip3 install virtualenv
        if [ $? -ne 0 ]; then
            echo "[错误] 无法安装virtualenv，将直接安装依赖包。"
        else
            echo "已安装virtualenv，创建虚拟环境..."
            python3 -m virtualenv venv
            if [ $? -ne 0 ]; then
                echo "[错误] 创建虚拟环境失败，将直接安装依赖包。"
            else
                echo "激活虚拟环境..."
                source venv/bin/activate
            fi
        fi
    else
        echo "创建虚拟环境..."
        python3 -m venv venv
        if [ $? -ne 0 ]; then
            echo "[错误] 创建虚拟环境失败，将直接安装依赖包。"
        else
            echo "激活虚拟环境..."
            source venv/bin/activate
        fi
    fi
fi

# 安装依赖包
echo ""
echo "正在安装依赖包，这可能需要几分钟时间..."
pip3 install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "[错误] 安装依赖包失败，请检查网络连接并重试。"
    echo "或尝试手动运行: pip3 install -r requirements.txt"
    exit 1
fi

# 检查Streamlit是否成功安装
if ! python3 -c "import streamlit" &> /dev/null; then
    echo "[警告] Streamlit安装可能不完整，尝试单独安装..."
    pip3 install streamlit
fi

# 创建示例数据（如果不存在）
if [ ! -f "data/sample/sample_data.csv" ]; then
    echo "生成示例数据..."
    python3 -c "
import pandas as pd
import numpy as np

# 创建日期范围
dates = pd.date_range(start='2022-01-01', end='2023-12-31', freq='D')

# 创建价格序列（带趋势、季节性和噪声）
prices = 100 + np.cumsum(np.random.normal(0, 1, len(dates)))*0.5 + 15*np.sin(2*np.pi*np.arange(len(dates))/365)

# 创建交货期序列（带下降趋势和随机波动）
delivery = np.maximum(5, 30 + np.random.normal(0, 3, len(dates)) - np.linspace(0, 10, len(dates)))

# 创建分类变量
suppliers = np.random.choice(['A', 'B', 'C'], size=len(dates))
product_types = np.random.choice(['标准', '定制', '高端'], size=len(dates))
quantities = np.random.randint(50, 500, size=len(dates))

# 创建数据框并保存
df = pd.DataFrame({
    '日期': dates,
    '价格': prices,
    '交货期': delivery,
    '供应商': suppliers,
    '产品类型': product_types,
    '数量': quantities
})
df.to_csv('data/sample/sample_data.csv', index=False, encoding='utf-8')
" 2>/dev/null

    if [ $? -ne 0 ]; then
        echo "[警告] 无法生成示例数据，但这不影响系统运行。"
    fi
fi

# 设置脚本权限
chmod +x run.sh

# 安装完成提示
echo ""
echo "==========================================="
echo "安装完成！"
echo ""
echo "您可以通过运行 ./run.sh 来启动应用程序。"
echo "或者直接运行命令: streamlit run app/app.py"
echo ""
echo "感谢使用价格与交货期预测系统！"
echo "==========================================="
echo ""