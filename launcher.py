#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
价格与交货期预测系统 - 启动器

此脚本提供了一种直接的方法来启动应用程序，
避免了批处理脚本可能遇到的问题。
特别针对 Python 3.14 和更高版本进行了优化。
"""

import os
import sys
import time
import subprocess
import importlib
import logging
import platform
from pathlib import Path
from datetime import datetime

# 设置日志目录和文件
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)
log_file = log_dir / f"python_launcher_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger("launcher")

def check_python_version():
    """检查Python版本"""
    version_info = sys.version_info
    version_str = f"{version_info.major}.{version_info.minor}.{version_info.micro}"
    
    logger.info(f"Python版本: {version_str}")
    logger.info(f"系统类型: {platform.system()} {platform.version()}")
    
    # 检查兼容性
    if version_info.major != 3:
        logger.warning(f"警告: 推荐使用Python 3.x，当前版本为 {version_str}")
    
    if version_info.major == 3 and version_info.minor >= 12:
        logger.warning(f"警告: 当前使用Python {version_str}，某些依赖可能不完全兼容")
        logger.info("将使用较宽松的依赖要求...")
        return "recent"
    else:
        return "standard"

def check_dependencies(dependency_type="standard"):
    """检查并安装依赖"""
    required_packages = [
        "streamlit",
        "pandas",
        "numpy",
        "plotly",
        "scikit-learn"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            logger.info(f"已安装: {package}")
        except ImportError:
            logger.warning(f"未安装: {package}")
            missing_packages.append(package)
    
    if missing_packages:
        logger.info("正在安装缺失的依赖...")
        try:
            # 根据Python版本选择合适的依赖文件
            if dependency_type == "recent" and os.path.exists("requirements_py314.txt"):
                subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements_py314.txt"],
                               check=True)
                logger.info("已使用Python 3.14兼容的依赖文件")
            else:
                # 安装最基本的依赖
                subprocess.run([sys.executable, "-m", "pip", "install"] + missing_packages,
                               check=True)
                logger.info("已安装基本依赖")
                
                # 尝试安装完整依赖
                try:
                    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
                                  check=True)
                    logger.info("已安装完整依赖")
                except subprocess.CalledProcessError:
                    logger.warning("无法安装所有依赖，但基本依赖已安装")
        except subprocess.CalledProcessError as e:
            logger.error(f"依赖安装失败: {e}")
            return False
    
    return True

def check_application_files():
    """检查应用程序文件是否存在"""
    app_path = Path("app") / "app.py"
    
    if not app_path.exists():
        logger.error(f"找不到主应用程序文件: {app_path}")
        logger.info(f"当前工作目录: {os.getcwd()}")
        logger.info("请确保在正确的目录中运行此脚本")
        return False
    
    logger.info(f"找到应用程序文件: {app_path}")
    return True

def launch_application():
    """启动应用程序"""
    logger.info("正在启动应用程序...")
    
    try:
        # 设置环境变量
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
        
        # 启动应用
        process = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "app/app.py"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        
        # 显示一些有用信息
        print("\n" + "="*60)
        print("  价格与交货期预测系统正在启动...")
        print("  应用将在浏览器中自动打开")
        print("  如果浏览器未自动打开，请访问: http://localhost:8501")
        print("  按Ctrl+C停止应用")
        print("="*60 + "\n")
        
        # 从进程输出流中实时读取并打印输出
        for line in process.stdout:
            line = line.strip()
            if line:
                print(line)
                logger.info(f"APP: {line}")
                
                # 检测常见错误模式并提供帮助
                if "ModuleNotFoundError" in line:
                    module = line.split("'")[1] if "'" in line else "未知模块"
                    print(f"\n提示: 缺少模块 '{module}'，尝试运行: pip install {module}\n")
        
        # 等待进程结束
        process.wait()
        
        if process.returncode != 0:
            logger.error(f"应用异常退出，返回码: {process.returncode}")
            return False
        
        logger.info("应用程序正常关闭")
        return True
        
    except KeyboardInterrupt:
        logger.info("用户中断，应用程序关闭")
        return True
    except Exception as e:
        logger.error(f"启动应用程序时出错: {e}")
        return False

def main():
    """主函数"""
    print(f"价格与交货期预测系统 - Python启动器")
    print(f"日志文件: {log_file}\n")
    
    try:
        # 检查Python版本
        dependency_type = check_python_version()
        
        # 检查依赖
        if not check_dependencies(dependency_type):
            print("\n依赖检查失败，请查看日志文件获取更多信息。")
            return False
        
        # 检查应用文件
        if not check_application_files():
            print("\n应用程序文件检查失败，请查看日志文件获取更多信息。")
            return False
        
        # 启动应用
        return launch_application()
        
    except Exception as e:
        logger.exception(f"启动过程中发生错误: {e}")
        print(f"\n启动过程中发生错误: {e}")
        print(f"详细信息请查看日志文件: {log_file}")
        return False

if __name__ == "__main__":
    success = main()
    
    if not success:
        print("\n" + "="*60)
        print("应用程序启动失败，请参考以下建议:")
        print("1. 查看日志文件获取详细错误信息")
        print("2. 确保已安装所有必要依赖")
        print("3. 尝试使用Python 3.10或3.11版本")
        print("4. 查看TROUBLESHOOTING.md文件获取更多帮助")
        print("="*60 + "\n")
        
    input("按Enter键退出...")
    sys.exit(0 if success else 1)