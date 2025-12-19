"""
价格与交货期预测系统 - 直接启动脚本

此脚本是一个简单的一步式解决方案，解决以下问题:
1. pip不在PATH中
2. 依赖安装失败
3. 启动脚本闪退
4. Python 3.14兼容性

使用方法：直接运行 python start.py
"""

import os
import sys
import subprocess
import time
from datetime import datetime
from pathlib import Path

def print_section(title):
    """打印带分隔符的节标题"""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)

def run_command(cmd, desc=None):
    """运行命令并显示输出"""
    if desc:
        print(f"\n> {desc}")
    
    print(f"执行: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.stdout.strip():
        print("\n输出:")
        print(result.stdout)
    
    if result.stderr.strip():
        print("\n错误:")
        print(result.stderr)
    
    return result.returncode

# 创建日志目录
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)

# 显示系统信息
print_section("系统信息")
print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Python: {sys.version}")
print(f"工作目录: {os.getcwd()}")

# 检查目录结构
print_section("目录结构检查")
app_path = Path("app") / "app.py"
if not app_path.exists():
    print(f"[错误] 找不到主程序文件: {app_path}")
    print("请确保您在正确的目录中运行此脚本 (C:\\downloads\\price_delivery_prediction)")
    input("\n按Enter键退出...")
    sys.exit(1)
else:
    print(f"[成功] 找到主程序文件: {app_path}")

# 安装依赖
print_section("安装关键依赖")
try:
    import streamlit
    print("[成功] Streamlit已安装")
except ImportError:
    print("[提示] 需要安装Streamlit和其他依赖...")
    
    packages = [
        "streamlit",
        "pandas",
        "numpy",
        "plotly",
        "scikit-learn",
        "matplotlib"
    ]
    
    for pkg in packages:
        print(f"\n正在安装 {pkg}...")
        result = run_command([sys.executable, "-m", "pip", "install", pkg])
        if result != 0:
            print(f"[警告] {pkg}安装可能不完整，但将继续尝试...")
    
    print("\n依赖安装完成。如有错误，请参考上方输出。")

# 启动应用程序
print_section("启动应用程序")
print("正在启动Streamlit应用...")
print("如果应用无法自动打开浏览器，请手动访问: http://localhost:8501")
print("\n如需停止应用，请按Ctrl+C或关闭此窗口\n")

try:
    # 尝试启动应用
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app/app.py"], check=True)
except KeyboardInterrupt:
    print("\n用户中断，应用已停止")
except Exception as e:
    print(f"\n[错误] 启动应用时发生错误: {str(e)}")
    
    # 深度排障信息
    print_section("排障信息")
    print("1. 尝试从命令行运行:")
    print("   python -m streamlit hello")
    print("   如果上述命令失败，表示Streamlit安装有问题")
    
    print("\n2. 检查Python版本兼容性:")
    print("   系统最适用于Python 3.8-3.11")
    print("   当前使用版本:", sys.version.split()[0])
    
    print("\n3. 检查各模块路径:")
    paths = [
        ("app", "app"),
        ("app/processing", "处理模块"),
        ("app/models", "模型模块"),
        ("app/visualization", "可视化模块"),
        ("app/utils", "工具模块")
    ]
    
    for path, desc in paths:
        if os.path.exists(path):
            print(f"   ✓ 找到{desc}: {path}")
        else:
            print(f"   ✗ 未找到{desc}: {path}")
    
    print("\n详细信息请参考 TROUBLESHOOTING.md 文件")

print("\n应用程序已关闭")
input("\n按Enter键退出...")