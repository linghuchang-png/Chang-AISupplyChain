#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Syntax Fix Tool

Automatically detects and fixes common syntax errors in Python files:
1. Nested quotation problems (especially Chinese quotation marks)
2. Improper escape sequences
3. Incorrect quote formatting in menu items and options
"""

import os
import re
import sys
import shutil
from datetime import datetime
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_backup(filepath):
    """Create a file backup"""
    backup_path = f"{filepath}.bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    shutil.copy2(filepath, backup_path)
    logger.info(f"Created backup: {backup_path}")
    return backup_path

def fix_nested_quotes(content):
    """Fix nested Chinese quotation marks"""
    # Fix pattern: \\"..."..."..." -> "...\"...\"...\\"
    pattern = r'(\\"[^"\\]*?)("[^"\\]*?")([^"\\]*?")'
    
    def replacement(match):
        prefix, quoted, suffix = match.groups()
        # Replace Chinese quotes with escaped double quotes
        escaped = quoted.replace('"', '\\"').replace('"', '\\"')
        return f'{prefix}{escaped}{suffix}'
    
    fixed_content = re.sub(pattern, replacement, content)
    return fixed_content

def fix_improper_escapes(content):
    """Fix improper escape sequences"""
    # Fix pattern: "...\", "\"...\\" -> \\"...", "..."
    # This pattern matches incorrect escape sequences like \\ followed by " or \\"
    
    # First fix simple incorrect escapes
    fixed_content = content.replace('\", "\"', '", "')
    
    # Fix more complex incorrect escapes
    fixed_content = re.sub(r'\\"', '"', fixed_content)
    fixed_content = re.sub(r'\\\"', '"', fixed_content)
    
    # Fix multiple escape sequences within lines
    lines = fixed_content.split('\n')
    for i, line in enumerate(lines):
        if '["' in line or '", "' in line:
            # Fix incorrect escapes in array definitions
            if '[' in line and ']' in line and ('"' in line or '\\"' in line):
                # Try to extract the array definition
                array_match = re.search(r'\[(.*?)\]', line)
                if array_match:
                    array_content = array_match.group(1)
                    # Clean up incorrect escapes
                    cleaned_array = array_content.replace('\", "\"', '", "').replace('\\"', '"')
                    # Reassemble the line
                    lines[i] = line.replace(array_match.group(0), f'[{cleaned_array}]')
    
    fixed_content = '\n'.join(lines)
    return fixed_content

def fix_menu_items(content):
    """Fix incorrect formatting in menu items and option lists"""
    # Look for patterns like: ["Option1\", "Option2", ...] 
    lines = content.split('\n')
    
    for i, line in enumerate(lines):
        # Detect lines that might contain list definitions
        if '[' in line and ']' in line and ('"' in line):
            # Try to extract the list definition
            list_match = re.search(r'\[(.*?)\]', line)
            if list_match:
                list_content = list_match.group(1)
                # Remove incorrect escapes and fix formatting
                # 1. Replace \\ and \"
                cleaned_list = list_content.replace('\", "\"', '", "')
                cleaned_list = cleaned_list.replace('\\"', '"')
                # 2. Fix special cases
                cleaned_list = re.sub(r'"\s*,\s*\\"', '", "', cleaned_list)
                # 3. Reassemble the line
                lines[i] = line.replace(list_match.group(0), f'[{cleaned_list}]')
    
    return '\n'.join(lines)

def fix_specific_line(content, line_num, original, fixed):
    """Fix known issues in specific lines"""
    lines = content.split('\n')
    if 0 <= line_num - 1 < len(lines) and original in lines[line_num - 1]:
        lines[line_num - 1] = lines[line_num - 1].replace(original, fixed)
        logger.info(f"Fixed line {line_num}: {original} -> {fixed}")
        return True, '\n'.join(lines)
    return False, content

def fix_file(filepath):
    """Fix syntax errors in a file"""
    logger.info(f"Processing file: {filepath}")
    
    # Create a backup
    backup_path = create_backup(filepath)
    
    try:
        # The try block requires an except clause
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Calculate original checksum for comparison
        original_content = content
        
        # Specific line fixes
        known_issues = {
            # line_number: (original_content, fixed_content)
            97: ('["数据管理\", \\"数据预处理\\", "数据可视化\", \\"模型训练\\", "预测分析\", \\"决策优化\\", "结果导出\", \\"系统设置\\"]',
                 '["数据管理", \\"数据预处理\\", "数据可视化", \\"模型训练\\", "预测分析", \\"决策优化\\", "结果导出", \\"系统设置\\"]'),
            582: ('"请先在"数据管理\\"页面加载数据。\\",',
                  '"请先在\\"数据管理\\"页面加载数据。\\",')
        }
        
        # Apply specific line fixes
        for line_num, (original, fixed) in known_issues.items():
            changed, content = fix_specific_line(content, line_num, original, fixed)
          
        # Apply general fixes
        content = fix_menu_items(content)
        content = fix_improper_escapes(content)
        content = fix_nested_quotes(content)
        
        # Check if there were changes
        if content != original_content:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            logger.info(f"Successfully fixed file: {filepath}")
            return True
        else:
            logger.info(f"No issues found to fix in file: {filepath}")
            return False
    
    except Exception as e:
        logger.error(f"Error fixing file: {str(e)}")
        return False

def scan_directory(directory='.'):
    """Scan all Python files in a directory and fix syntax issues"""
    fixed_files = 0
    checked_files = 0
    
    logger.info(f"Scanning directory: {directory}")
    
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith('.py'):
                filepath = os.path.join(root, file)
                checked_files += 1
                
                # Fix the file
                if fix_file(filepath):
                    fixed_files += 1
    
    logger.info(f"Scan complete: Checked {checked_files} Python files, fixed {fixed_files} files")
    return fixed_files, checked_files

def fix_app_file():
    """Fix syntax errors in the app.py file"""
    # Use the full path to app.py in the downloads directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    app_path = os.path.join(script_dir, 'app', 'app.py')
    
    if not os.path.exists(app_path):
        logger.error(f"Error: File not found {app_path}")
        return False
    
    # Fix the app.py file
    if fix_file(app_path):
        logger.info("Successfully fixed app.py file")
    
    return True

def main():
    """Main function"""
    print("\n===== Syntax Fix Tool =====")
    print("This tool automatically fixes common syntax errors in Python files\n")
    
    if len(sys.argv) > 1:
        if sys.argv[1] == '--scan-all':
            # Get the script directory
            script_dir = os.path.dirname(os.path.abspath(__file__))
            # Scan all Python files
            print(f"Scanning all Python files in {script_dir}...")
            fixed_files, checked_files = scan_directory(script_dir)
            print(f"Total: Checked {checked_files} files, fixed {fixed_files} files")
        elif os.path.isfile(sys.argv[1]) and sys.argv[1].endswith('.py'):
            # Fix a specific file
            file_path = sys.argv[1]
            print(f"Fixing file: {file_path}")
            if fix_file(file_path):
                print(f"Successfully fixed file: {file_path}")
            else:
                print(f"File needs no fixes or fix failed: {file_path}")
    else:
        # Default: fix app.py
        print("Fixing app.py...")
        fix_app_file()
    
    print("\nProcessing complete!")

if __name__ == "__main__":
    main()