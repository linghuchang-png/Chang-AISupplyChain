@echo on
:: 简化版启动脚本 - 适用于Python 3.14和更高版本
echo 正在启动价格与交货期预测系统 (简化版)...

:: 创建日志目录
if not exist logs mkdir logs
set LOG_FILE=logs\startup_simple_%date:~0,4%%date:~5,2%%date:~8,2%_%time:~0,2%%time:~3,2%%time:~6,2%.log
set LOG_FILE=%LOG_FILE: =0%

echo 启动时间: %date% %time% > %LOG_FILE%
echo Python版本信息: >> %LOG_FILE%
python --version >> %LOG_FILE% 2>&1

:: 检查Python是否存在
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 找不到Python。请确保Python已安装且在PATH环境变量中。
    echo [错误] 找不到Python。请确保Python已安装且在PATH环境变量中。 >> %LOG_FILE%
    goto :error
)

:: 检查streamlit是否已安装
echo 检查Streamlit... >> %LOG_FILE%
python -c "import streamlit" >nul 2>&1
if %errorlevel% neq 0 (
    echo [信息] Streamlit未安装，正在安装必要的依赖包...
    echo [信息] Streamlit未安装，正在安装必要的依赖包... >> %LOG_FILE%
    
    :: 针对Python 3.14的特殊处理
    python -c "import sys; print(sys.version_info[0], sys.version_info[1])" > temp_version.txt
    set /p PY_VERSION=<temp_version.txt
    del temp_version.txt
    
    echo 检测到Python版本: %PY_VERSION% >> %LOG_FILE%
    
    if "%PY_VERSION%"=="3 14" (
        echo [信息] 检测到Python 3.14 - 使用兼容性安装方式
        echo [信息] 检测到Python 3.14 - 使用兼容性安装方式 >> %LOG_FILE%
        
        echo 安装基础依赖... >> %LOG_FILE%
        pip install streamlit pandas numpy plotly scikit-learn >> %LOG_FILE% 2>&1
        if %errorlevel% neq 0 (
            echo [错误] 基础依赖安装失败
            echo [错误] 基础依赖安装失败 >> %LOG_FILE%
            goto :error
        )
        
        echo 安装其他必要依赖... >> %LOG_FILE%
        pip install matplotlib xgboost scipy statsmodels >> %LOG_FILE% 2>&1
    ) else (
        echo 使用requirements.txt安装依赖... >> %LOG_FILE%
        pip install -r requirements.txt >> %LOG_FILE% 2>&1
        if %errorlevel% neq 0 (
            echo [错误] 依赖包安装失败。请查看日志: %LOG_FILE%
            goto :error
        )
    )
)

:: 直接检查主程序文件
if not exist app\app.py (
    echo [错误] 找不到主程序文件 app\app.py
    echo 当前目录: %CD%
    echo [错误] 找不到主程序文件 app\app.py >> %LOG_FILE%
    echo 当前目录: %CD% >> %LOG_FILE%
    goto :error
)

:: 显示启动信息
echo.
echo [信息] 正在启动应用...
echo [信息] 正在启动应用... >> %LOG_FILE%
echo 如果应用没有自动打开，请手动访问: http://localhost:8501
echo 应用启动后，此窗口将保持打开状态，关闭此窗口将关闭应用。

:: 使用直接命令启动
echo streamlit run app\app.py >> %LOG_FILE%
streamlit run app\app.py >> %LOG_FILE% 2>&1

if %errorlevel% neq 0 (
    echo [错误] 应用程序启动失败，错误代码: %errorlevel%
    echo [错误] 应用程序启动失败，错误代码: %errorlevel% >> %LOG_FILE%
    goto :error
)

goto :end

:error
echo.
echo ====== 故障排除 ======
echo 1. Python版本问题: 当前系统支持Python 3.8-3.11，但也应兼容Python 3.14
echo    - 如果您使用Python 3.14，某些依赖可能存在兼容性问题
echo 2. 依赖安装问题: 
echo    - 尝试手动运行: pip install streamlit pandas numpy plotly scikit-learn
echo 3. 路径问题:
echo    - 确保当前目录是项目根目录，包含app文件夹
echo    - 当前目录: %CD%
echo 4. 错误日志:
echo    - 查看日志文件以获取详细错误信息: %LOG_FILE%
echo.
echo 如问题持续存在，请尝试使用Python 3.11版本，或联系支持团队。
echo.
pause
exit /b 1

:end
echo 应用程序已关闭。
pause