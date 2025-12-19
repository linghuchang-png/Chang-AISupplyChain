# 价格与交货期预测系统 - 故障排除指南

本文档提供常见问题的解决方案，特别是针对 Python 3.14 环境下的兼容性问题。

## 目录
1. [常见错误](#常见错误)
2. [Python环境问题](#Python环境问题)
3. [依赖安装问题](#依赖安装问题)
4. [语法错误](#语法错误)
5. [应用启动问题](#应用启动问题)
6. [数据加载问题](#数据加载问题)

## 常见错误

### 语法错误: SyntaxError: invalid syntax
```
File "C:\downloads\price_delivery_prediction\app\app.py", line 582
              "请先在"数据管理"页面加载数据。",
                   ^
SyntaxError: invalid syntax. Is this intended to be part of the string?
```

**原因**: Python 3.14中对嵌套引号的解析更加严格。当中文引号嵌套在Python字符串里时会导致语法错误。

**解决方案**:
1. 运行我们提供的语法修复工具:
   ```
   python fix_syntax.py
   ```
2. 或者使用简化版应用:
   ```
   python -m streamlit run app/minimal_app.py
   ```
3. 或者直接使用自动修复的快速启动脚本:
   ```
   python quick_start.py
   ```

### pip命令未找到

**错误消息**: 'pip' 不是内部或外部命令，也不是可运行的程序或批处理文件。

**原因**: Python的Scripts目录未添加到系统PATH环境变量中。

**解决方案**:
1. 使用绝对路径调用pip:
   ```
   C:\Path\To\Python\python.exe -m pip install streamlit
   ```
2. 或者使用我们的脚本，它使用python -m pip形式:
   ```
   python quick_start.py
   ```
3. 或者将Python的Scripts目录添加到PATH:
   - 找到Python安装目录，例如 `C:\Python314`
   - 添加 `C:\Python314\Scripts` 到系统PATH环境变量

## Python环境问题

### 版本兼容性

我们的应用在以下Python版本上测试过:
- **最佳兼容性**: Python 3.8 - 3.11
- **可用但可能有问题**: Python 3.12 - 3.14
- **不支持**: Python 3.7及更早版本

如果您使用Python 3.14遇到问题，建议:
1. 尝试使用我们的兼容性解决方案(`quick_start.py`或`minimal_app.py`)
2. 或者考虑安装Python 3.10，这是目前兼容性最好的版本

### 虚拟环境推荐

为避免依赖冲突，建议使用虚拟环境:

```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# Linux/Mac:
# source venv/bin/activate

# 安装依赖
python -m pip install -r requirements_py314.txt

# 运行应用
python quick_start.py
```

## 依赖安装问题

如果安装依赖时遇到问题:

1. 确保使用`python -m pip`而非直接调用`pip`
2. 尝试我们的安装脚本:
   ```
   python install_deps.bat
   ```
3. 如果某些包安装失败，可以尝试手动安装核心依赖:
   ```
   python -m pip install streamlit pandas numpy plotly
   ```
4. 对于Python 3.14，使用兼容性版本的依赖列表:
   ```
   python -m pip install -r requirements_py314.txt
   ```

## 语法错误

Python 3.14对语法的检查更加严格，在以下情况可能出现问题:

1. 嵌套引号问题(最常见):
   ```python
   # 错误
   message = "请点击"确认"按钮继续"
   
   # 正确
   message = "请点击\"确认\"按钮继续"
   ```

2. 未闭合的括号或引号
3. f-string中的表达式语法

我们提供了一个自动修复工具:
```
python fix_syntax.py
```

## 应用启动问题

如果应用无法启动:

1. 检查是否能够成功启动Streamlit:
   ```
   python -m streamlit hello
   ```

2. 尝试启动简化版应用:
   ```
   python -m streamlit run app/minimal_app.py
   ```

3. 检查日志文件(`logs/app.log`)获取更多错误信息

4. 如果浏览器没有自动打开，手动访问:
   ```
   http://localhost:8501
   ```

## 数据加载问题

如果数据加载失败:

1. 检查CSV文件编码(建议使用UTF-8)
2. 确认分隔符是否正确(逗号、分号等)
3. 检查数据格式是否符合应用要求
4. 尝试使用示例数据功能验证应用是否工作正常

---

如果以上方法都无法解决问题，请提交详细的错误信息和环境信息以获取进一步支持。