@echo off
echo 价格与交货期预测系统 - 安装脚本
echo ===========================================
echo.

:: 检查Python是否已安装
echo 检查Python安装...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] Python未安装，请先安装Python 3.8或更高版本。
    echo 您可以从 https://www.python.org/downloads/ 下载Python。
    pause
    exit /b 1
)

:: 显示Python版本
python --version
echo.

:: 检查pip是否可用
echo 检查pip...
pip --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] pip未找到，请检查Python安装。
    pause
    exit /b 1
)

:: 确保目录结构存在
echo 创建目录结构...
if not exist "data" mkdir data
if not exist "data\raw" mkdir data\raw
if not exist "data\processed" mkdir data\processed
if not exist "data\sample" mkdir data\sample
if not exist "models" mkdir models
if not exist "reports" mkdir reports
if not exist "logs" mkdir logs
if not exist "exports" mkdir exports

:: 提示用户是否创建虚拟环境
echo.
echo 是否创建虚拟环境? [Y/N]
echo 推荐创建虚拟环境以避免依赖冲突。
set /p create_venv=

:: 处理用户选择
if /i "%create_venv%"=="Y" (
    :: 检查venv模块
    python -m venv --help >nul 2>&1
    if %errorlevel% neq 0 (
        echo [警告] Python venv模块不可用，尝试使用pip安装virtualenv...
        pip install virtualenv
        if %errorlevel% neq 0 (
            echo [错误] 无法安装virtualenv，将直接安装依赖包。
        ) else (
            echo 已安装virtualenv，创建虚拟环境...
            python -m virtualenv venv
            if %errorlevel% neq 0 (
                echo [错误] 创建虚拟环境失败，将直接安装依赖包。
            ) else (
                echo 激活虚拟环境...
                call venv\Scripts\activate
            )
        )
    ) else (
        echo 创建虚拟环境...
        python -m venv venv
        if %errorlevel% neq 0 (
            echo [错误] 创建虚拟环境失败，将直接安装依赖包。
        ) else (
            echo 激活虚拟环境...
            call venv\Scripts\activate
        )
    )
)

:: 安装依赖包
echo.
echo 正在安装依赖包，这可能需要几分钟时间...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [错误] 安装依赖包失败，请检查网络连接并重试。
    echo 或尝试手动运行: pip install -r requirements.txt
    pause
    exit /b 1
)

:: 检查Streamlit是否成功安装
python -c "import streamlit" >nul 2>&1
if %errorlevel% neq 0 (
    echo [警告] Streamlit安装可能不完整，尝试单独安装...
    pip install streamlit
)

:: 创建示例数据（如果不存在）
if not exist "data\sample\sample_data.csv" (
    echo 生成示例数据...
    python -c "import pandas as pd; import numpy as np; dates = pd.date_range(start='2022-01-01', end='2023-12-31', freq='D'); prices = 100 + np.cumsum(np.random.normal(0, 1, len(dates)))*0.5 + 15*np.sin(2*np.pi*np.arange(len(dates))/365); delivery = np.maximum(5, 30 + np.random.normal(0, 3, len(dates)) - np.linspace(0, 10, len(dates))); suppliers = np.random.choice(['A', 'B', 'C'], size=len(dates)); product_types = np.random.choice(['标准', '定制', '高端'], size=len(dates)); quantities = np.random.randint(50, 500, len(dates)); df = pd.DataFrame({'日期': dates, '价格': prices, '交货期': delivery, '供应商': suppliers, '产品类型': product_types, '数量': quantities}); df.to_csv('data/sample/sample_data.csv', index=False, encoding='utf-8')" 2>nul
    if %errorlevel% neq 0 (
        echo [警告] 无法生成示例数据，但这不影响系统运行。
    )
)

:: 安装完成提示
echo.
echo ===========================================
echo 安装完成！
echo.
echo 您可以通过运行 run.bat 来启动应用程序。
echo 或者直接运行命令: streamlit run app\app.py
echo.
echo 感谢使用价格与交货期预测系统！
echo ===========================================
echo.

pause