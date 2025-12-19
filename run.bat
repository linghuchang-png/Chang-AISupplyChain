@echo off
echo 正在启动价格与交货期预测系统...
echo 日志将保存到 logs\startup.log

:: 创建日志目录
if not exist logs mkdir logs

:: 重定向输出到日志文件
(
:: 显示系统信息
echo ====== 系统信息 ======
echo 时间: %date% %time%
echo 计算机名: %computername%
echo 用户名: %username%

:: 检查Python版本
echo.
echo 检查Python版本...
python --version 2>&1
if %errorlevel% neq 0 (
    echo [错误] Python未安装或未添加到PATH环境变量中。
    echo 请确保Python已安装并添加到PATH环境变量中。
    goto :error
)

:: 检查Python版本兼容性
for /f "tokens=2" %%V in ('python --version 2^>^&1') do (
    echo 检测到Python版本: %%V
    
    :: 提取主版本号和次版本号
    for /f "tokens=1,2 delims=." %%a in ("%%V") do (
        set major=%%a
        set minor=%%b
    )
)

:: 检查版本兼容性
if %major% gtr 3 (
    echo [警告] 检测到Python主版本号大于3，可能存在兼容性问题。
)

if %major% equ 3 (
    if %minor% geq 12 (
        echo [警告] 检测到Python 3.12+。某些依赖可能不兼容最新Python版本。
    )
)

:: 显示pip版本
echo.
echo 检查pip版本...
python -m pip --version 2>&1
if %errorlevel% neq 0 (
    echo [错误] pip未安装或无法访问。
    echo 请确保pip已正确安装。
    goto :error
)

:: 检查依赖包是否已安装
echo.
echo 检查依赖包...
python -c "import streamlit" 2>nul
if %errorlevel% neq 0 (
    echo [错误] Streamlit未安装。
    echo 正在运行安装脚本...
    call setup.bat
    if %errorlevel% neq 0 (
        echo [错误] 依赖包安装失败。
        echo 请检查网络连接或手动运行 'pip install -r requirements.txt'
        goto :error
    )
)

echo.
echo 检查其他关键依赖包...
python -c "import pandas, numpy, plotly, sklearn" 2>nul
if %errorlevel% neq 0 (
    echo [警告] 部分关键包未安装。
    echo 尝试重新安装依赖...
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo [错误] 依赖安装失败。
        goto :error
    )
)

:: 检查应用程序文件是否存在
echo.
echo 检查应用程序文件...
if not exist app\app.py (
    echo [错误] 找不到主程序文件 app\app.py
    echo 请确保在正确的目录中运行此脚本。
    goto :error
)

:: 启动应用
echo.
echo 依赖包和文件检查完成，启动应用程序...
echo.
echo 应用将在浏览器中自动打开，请稍候...
echo.
echo 提示：按Ctrl+C可以关闭应用程序
echo.

:: 设置Python优化级别和缓冲
set PYTHONOPTIMIZE=2
set PYTHONUNBUFFERED=1

:: 启动Streamlit应用
streamlit run app\app.py

:: 检查启动结果
if %errorlevel% neq 0 (
    echo [错误] 应用程序启动失败，错误代码: %errorlevel%
    goto :error
)

:: 脚本结束
echo 应用程序已关闭。
goto :end

:error
echo.
echo ====== 错误信息 ======
echo 应用程序启动失败。详细错误信息请查看上方日志。
echo.
echo 常见问题排查：
echo 1. 确保安装了Python 3.8-3.11（最兼容）
echo 2. 确保所有依赖包已正确安装
echo 3. 检查是否有杀毒软件阻止程序运行
echo 4. 尝试使用管理员权限运行cmd，然后执行本脚本
echo.
echo 如需帮助，请联系技术支持并提供logs目录下的日志文件。
echo logs\startup.log

:end
) >> logs\startup.log 2>&1

:: 显示日志最后几行
echo.
echo 启动过程已完成，如遇问题，请查看完整日志: logs\startup.log
echo.
echo 以下是最近的日志内容:
type logs\startup.log | findstr /v "^$" | tail -20

pause