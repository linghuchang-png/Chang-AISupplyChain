#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
测试导入模块的脚本
这个脚本测试app.py中使用的导入是否正常工作
"""

import os
import sys

# 添加项目根目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# 测试导入
try:
    print("Testing imports...")
    
    # 尝试导入处理模块
    from app.processing.data_loader import DataLoader
    print("✓ Successfully imported app.processing.data_loader")
    
    # 尝试使用新的相对导入方式
    sys.path.append(os.path.join(current_dir, 'app'))
    from processing.data_loader import DataLoader as DataLoader2
    print("✓ Successfully imported processing.data_loader")
    
    print("All imports successful!")
    sys.exit(0)
except Exception as e:
    print(f"Import error: {e}")
    sys.exit(1)