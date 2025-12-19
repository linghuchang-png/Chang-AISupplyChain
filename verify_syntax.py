#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Syntax verification script

This script checks the syntax of Python files in the project without executing them
or importing dependencies, to verify that all syntax errors have been fixed.
"""

import os
import py_compile
import traceback

def check_file_syntax(file_path):
    """Check if a file has valid Python syntax without executing it"""
    try:
        py_compile.compile(file_path, doraise=True)
        return True, None
    except Exception as e:
        return False, str(e)

def collect_python_files(directory):
    """Recursively collect all Python files in a directory"""
    python_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith('.py'):
                python_files.append(os.path.join(root, file))
    return python_files

def main():
    """Main function to check syntax of all Python files"""
    print("Syntax Verification Report")
    print("=========================")
    print()
    
    # Starting with core files that were previously problematic
    critical_files = [
        'app/app.py',
        'app/utils/optimization.py',
        'app/models/price_models.py',
        'app/models/delivery_models.py',
        'app/processing/data_loader.py',
        'app/processing/feature_engineering.py',
        'app/visualization/data_viz.py',
        'app/minimal_app.py',
        'launcher.py'
    ]
    
    print("Checking critical files:")
    for rel_file in critical_files:
        file_path = os.path.join(os.path.dirname(__file__), rel_file)
        if os.path.exists(file_path):
            success, error = check_file_syntax(file_path)
            status = "PASS" if success else "FAIL"
            print(f"{status} - {rel_file}")
            if not success:
                print(f"    Error: {error}")
        else:
            print(f"SKIP - {rel_file} (file not found)")
    
    print("\nChecking all Python files:")
    all_files = collect_python_files(os.path.dirname(__file__))
    
    # Skip files already checked and non-Python files
    remaining_files = [f for f in all_files if not any(f.endswith(cf) for cf in critical_files)]
    
    success_count = 0
    failure_count = 0
    
    for file_path in remaining_files:
        rel_path = os.path.relpath(file_path, os.path.dirname(__file__))
        success, error = check_file_syntax(file_path)
        if success:
            success_count += 1
        else:
            failure_count += 1
            print(f"FAIL - {rel_path}")
            print(f"    Error: {error}")
    
    print(f"\nSummary: {success_count} additional files passed, {failure_count} files failed")
    print("\nVerification complete!")

if __name__ == "__main__":
    main()