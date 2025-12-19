#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Testing imports without special characters
"""

import os
import sys

# Add project root to the path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Test imports
try:
    print("Testing imports...")
    
    # Try the relative import approach
    sys.path.append(os.path.join(current_dir, 'app'))
    from processing.data_loader import load_data, validate_data, generate_sample_data
    print("SUCCESS: Imported functions from processing.data_loader")
    
    print("All imports successful!")
    sys.exit(0)
except Exception as e:
    print(f"Import error: {e}")
    sys.exit(1)