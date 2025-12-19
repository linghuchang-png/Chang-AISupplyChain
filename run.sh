#!/bin/bash

echo "正在启动价格与交货期预测系统..."

# 检查Python是否已安装
if ! command -v python3 &> /dev/null; then
    echo "Python未安装，请先安装Python 3.8或更高版本。"
    echo "您可以从 https://www.python.org/downloads/ 下载Python。"
    exit 1
fi

# 检查依赖包是否已安装
echo "检查依赖包..."
if ! pip3 list | grep -q "streamlit"; then
    echo "未找到必要的依赖包，正在运行安装脚本..."
    
    # 如果存在setup.sh就执行，否则尝试使用pip安装
    if [ -f "setup.sh" ]; then
        chmod +x setup.sh
        ./setup.sh
        if [ $? -ne 0 ]; then
            echo "依赖包安装失败，请检查网络连接或手动运行 'pip install -r requirements.txt'"
            exit 1
        fi
    else
        echo "未找到setup.sh，尝试直接安装依赖..."
        pip3 install -r requirements.txt
        if [ $? -ne 0 ]; then
            echo "依赖包安装失败，请检查网络连接"
            exit 1
        fi
    fi
fi

# 启动应用
echo "依赖包已就绪，启动应用程序..."
echo ""
echo "应用将在浏览器中自动打开，请稍候..."
echo ""
echo "提示：按Ctrl+C可以关闭应用程序"
echo ""

# 设置Python优化级别和缓冲
export PYTHONOPTIMIZE=2
export PYTHONUNBUFFERED=1

# 启动Streamlit应用
streamlit run app/app.py

# 脚本结束
echo "应用程序已关闭。"