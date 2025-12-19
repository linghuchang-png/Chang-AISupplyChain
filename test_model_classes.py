#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Test script to verify ModelTrainer and ModelEvaluator classes
"""

import os
import sys

# Add project root directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Add app directory to path
app_dir = os.path.join(current_dir, 'app')
sys.path.append(app_dir)

def test_model_classes():
    """Test the ModelTrainer and ModelEvaluator classes"""
    try:
        print("Testing model classes import...")
        
        # Import the classes
        from models.model_utils import ModelTrainer, ModelEvaluator
        
        print("Classes imported successfully!")
        
        # Create instances to verify they work
        trainer = ModelTrainer()
        evaluator = ModelEvaluator()
        
        print("Successfully created instances of both classes.")
        print("Import and initialization tests passed!")
        
        return True
    except Exception as e:
        print(f"Error during test: {e}")
        return False

if __name__ == "__main__":
    success = test_model_classes()
    sys.exit(0 if success else 1)