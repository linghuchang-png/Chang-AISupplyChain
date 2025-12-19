@echo off
echo 价格与交货期预测系统 - 依赖安装脚本
echo ===========================================
echo.
echo 此脚本解决"pip未找到"问题，并安装所有必要依赖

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

:: 创建日志目录
if not exist "logs" mkdir logs
set LOG_FILE=logs\install_%date:~0,4%%date:~5,2%%date:~8,2%_%time:~0,2%%time:~3,2%%time:~6,2%.log
set LOG_FILE=%LOG_FILE: =0%

:: 使用python -m pip（即使pip不在PATH中也可以工作）
echo 使用python -m pip安装依赖...
echo 这可能需要几分钟，请耐心等待。

:: 检查Python版本
python -c "import sys; print('Python', sys.version_info[0], sys.version_info[1])" > temp_version.txt
set /p PY_VERSION=<temp_version.txt
del temp_version.txt

echo 检测到Python版本: %PY_VERSION%
echo 日志将保存到: %LOG_FILE%
echo.

:: 安装核心依赖
echo 第1步: 安装核心依赖...
python -m pip install streamlit pandas numpy plotly scikit-learn > %LOG_FILE% 2>&1
if %errorlevel% neq 0 (
    echo [错误] 核心依赖安装失败。请查看日志: %LOG_FILE%
    pause
    exit /b 1
)

:: 安装可视化依赖
echo 第2步: 安装可视化依赖...
python -m pip install matplotlib >> %LOG_FILE% 2>&1

:: 安装机器学习依赖
echo 第3步: 安装机器学习依赖...
python -m pip install xgboost scipy >> %LOG_FILE% 2>&1

:: 安装其他依赖
echo 第4步: 安装其他必要依赖...
python -m pip install openpyxl python-dateutil Jinja2 >> %LOG_FILE% 2>&1

:: 安装完毕
echo.
echo 依赖安装完成!
echo.
echo 如果想安装全部依赖，请运行:
echo python -m pip install -r requirements_py314.txt
echo.
echo 现在您可以运行以下命令启动应用:
echo python launcher.py
echo.
echo 如遇问题，请参考TROUBLESHOOTING.md文件。
echo.
pause