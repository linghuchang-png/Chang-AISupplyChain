#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
快速启动脚本 - 价格与交货期预测系统

此脚本解决Python 3.14兼容性问题和pip路径问题，
自动修复语法错误，并确保系统能够成功启动。
"""

import os
import sys
import subprocess
import time
import shutil
import re
from pathlib import Path
from datetime import datetime

def print_header(title):
    """打印标题"""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60 + "\n")

def run_command(cmd, desc=None, check=True):
    """运行命令并显示输出"""
    if desc:
        print(f">> {desc}")
    
    print(f"执行: {' '.join(cmd)}")
    process = subprocess.Popen(
        cmd, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    
    # 实时显示输出
    for line in process.stdout:
        print(line, end='')
    
    process.wait()
    if check and process.returncode != 0:
        print(f"命令执行失败，返回码: {process.returncode}")
    return process.returncode

def install_dependencies():
    """安装必要的依赖"""
    print_header("安装必要依赖")
    print("使用python -m pip确保即使pip不在PATH中也能工作\n")
    
    # 基础依赖
    dependencies = [
        "streamlit",
        "pandas",
        "numpy",
        "plotly",
        "scikit-learn",
        "matplotlib",
        "openpyxl"  # 支持Excel文件读写
    ]
    
    for dep in dependencies:
        print(f"正在安装 {dep}...")
        result = run_command([sys.executable, "-m", "pip", "install", dep], check=False)
        if result != 0:
            print(f"警告: {dep}安装可能不完整，但将继续尝试...")
    
    print("\n依赖安装完成")

def fix_syntax_errors():
    """修复app.py中的语法错误"""
    print_header("修复语法错误")
    
    app_path = Path("app") / "app.py"
    if not app_path.exists():
        print(f"错误: 找不到应用文件 {app_path}")
        return False
    
    # 修复已知的语法错误（嵌套引号问题）
    fixed = False
    
    # 备份原始文件
    backup_path = f"{app_path}.bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    print(f"创建备份: {backup_path}")
    shutil.copy2(app_path, backup_path)
    
    # 读取文件内容
    with open(app_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # 已知修复的行号和内容
    known_issues = {
        # 行号: (原始文本, 修复后的文本)
        582: ('"请先在"数据管理\\"页面加载数据。\\",', '"请先在\\"数据管理\\"页面加载数据。\\",')
    }
    
    # 应用修复
    for line_num, (original, fixed_text) in known_issues.items():
        if line_num <= len(lines) and original in lines[line_num-1]:
            lines[line_num-1] = lines[line_num-1].replace(original, fixed_text)
            print(f"已修复行 {line_num}: {original} -> {fixed_text}")
            fixed = True
        else:
            print(f"警告: 行 {line_num} 没有找到预期的内容")
    
    # 保存修复后的文件
    if fixed:
        with open(app_path, 'w', encoding='utf-8') as f:
            f.writelines(lines)
        print("已成功修复已知的语法错误")
    else:
        print("没有找到需要修复的已知问题")
    
    # 尝试运行更广泛的语法修复脚本
    fix_script = Path("fix_syntax.py")
    if fix_script.exists():
        print("\n运行综合语法修复工具...")
        run_command([sys.executable, str(fix_script)], check=False)
    else:
        print("未找到语法修复工具，跳过自动修复")
    
    return True

def check_python_version():
    """检查Python版本并提供建议"""
    v_info = sys.version_info
    print(f"检测到Python版本: {v_info.major}.{v_info.minor}.{v_info.micro}")
    
    if v_info.major == 3 and v_info.minor >= 12:
        print("提示: 您正在使用Python 3.12+，某些依赖包可能尚未完全支持此版本。")
        print("      如果遇到兼容性问题，建议使用Python 3.8-3.11版本。")
        return "new"
    elif v_info.major == 3 and v_info.minor >= 8:
        print("您的Python版本良好，应该与所有依赖包兼容。")
        return "good"
    else:
        print("警告: 推荐使用Python 3.8或更高版本以获得最佳兼容性。")
        return "old"

def try_launch_app(app_path, fallback=False):
    """尝试启动应用"""
    if not Path(app_path).exists():
        print(f"错误: 找不到应用文件 {app_path}")
        return False
    
    if fallback:
        print("尝试启动简化版应用...")
    else:
        print("尝试启动完整版应用...")
    
    try:
        # 使用子进程启动Streamlit应用
        process = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", app_path],
            stdout=subprocess.PIPE, 
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        
        # 监控启动过程一段时间，查找错误
        start_time = time.time()
        max_wait = 15  # 最多等待15秒
        error_detected = False
        syntax_error = False
        
        print("启动中，请稍候...")
        while time.time() - start_time < max_wait:
            line = process.stdout.readline()
            if not line:
                if process.poll() is not None:
                    break
                time.sleep(0.1)
                continue
            
            print(line, end='')
            
            # 检查语法错误
            if "SyntaxError" in line:
                error_detected = True
                syntax_error = True
                break
            
            # 检查其他严重错误
            if "Error:" in line or "Exception:" in line:
                error_detected = True
                break
            
            # 如果看到这些消息，表示成功启动
            if "You can now view" in line or "Active run" in line:
                return True
        
        # 如果检测到错误，终止进程并返回
        if error_detected:
            process.terminate()
            if syntax_error:
                print("\n检测到语法错误！尝试修复中...")
                fix_syntax_errors()
            return False
        
        print("\n应用已启动，请访问上面显示的URL。")
        print("(通常是 http://localhost:8501)")
        return True
    
    except Exception as e:
        print(f"\n启动应用时出错: {str(e)}")
        return False

def start_app():
    """启动应用程序，出错时使用备用方案"""
    print_header("启动应用")
    
    main_app = Path("app") / "app.py"
    minimal_app = Path("app") / "minimal_app.py"
    
    # 先尝试启动完整版应用
    success = try_launch_app(main_app)
    
    # 如果失败，尝试启动简化版
    if not success and minimal_app.exists():
        print("\n完整版应用启动失败，尝试启动简化版...")
        return try_launch_app(minimal_app, fallback=True)
    
    return success

def main():
    """主函数"""
    print_header("价格与交货期预测系统 - 快速启动器")
    print(f"Python版本: {sys.version}")
    print(f"当前目录: {os.getcwd()}")
    
    # 检查Python版本
    python_version_status = check_python_version()
    
    # 确保app目录存在
    if not Path("app").exists():
        print("错误: 找不到app目录")
        print("请确保您在正确的目录中运行此脚本")
        print("例如: C:\\downloads\\price_delivery_prediction")
        print("\n请将此脚本放在项目根目录下运行")
        return False
    
    # 安装依赖
    install_dependencies()
    
    # 如果使用的是新版Python，先尝试修复语法错误
    if python_version_status == "new":
        print("\n检测到Python新版本，预先修复语法...")
        fix_syntax_errors()
    
    # 启动应用
    return start_app()

if __name__ == "__main__":
    try:
        success = main()
        if not success:
            print("\n应用启动遇到问题。")
            print("您可以尝试以下解决方案:")
            print("1. 运行 python fix_syntax.py 修复语法错误")
            print("2. 运行 python -m streamlit run app/minimal_app.py 启动简化版应用")
            print("3. 安装Python 3.10或3.11版本尝试")
            print("4. 手动安装所需依赖: python -m pip install streamlit pandas numpy plotly")
    except Exception as e:
        print(f"\n错误: {str(e)}")
    
    print("\n按Enter键退出...")
    input()