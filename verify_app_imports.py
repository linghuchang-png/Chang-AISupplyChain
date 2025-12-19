#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Import verification script

This script attempts to import all modules used in app.py to verify
that the import errors have been fixed.
"""

import os
import sys
import importlib

# Add project root directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Add app directory to path
app_dir = os.path.join(current_dir, 'app')
sys.path.append(app_dir)

def test_imports():
    """Test all imports used in the application"""
    imports_to_test = [
        # Processing modules
        "from processing.data_loader import load_data, validate_data, generate_sample_data",
        "from processing.data_cleaner import clean_data",
        "from processing.feature_engineering import create_features",
        
        # Model modules
        "from models.model_utils import train_model, evaluate_model",
        "from models.price_models import build_price_model",
        "from models.delivery_models import build_delivery_model",
        
        # Visualization modules
        "from visualization.data_viz import plot_time_series, plot_correlation, plot_distribution",
        "from visualization.prediction_viz import plot_predictions, plot_forecast, plot_feature_importance",
        
        # Utils modules
        "from utils.export import export_data_to_csv, export_data_to_excel",
        "from utils.config import AppConfig",
        "from utils.logging_utils import logging_manager",
        "from utils.optimization import find_optimal_purchase_time, optimize_purchase_schedule"
    ]
    
    successful_imports = 0
    failed_imports = []
    
    print("Testing imports...")
    
    for import_statement in imports_to_test:
        try:
            # Execute the import statement
            exec(import_statement)
            print(f"[OK] {import_statement}")
            successful_imports += 1
        except Exception as e:
            print(f"[FAIL] {import_statement}")
            print(f"  Error: {e}")
            failed_imports.append((import_statement, str(e)))
    
    # Print summary
    print("\nImport Test Summary:")
    print(f"Successful imports: {successful_imports}/{len(imports_to_test)}")
    
    if failed_imports:
        print(f"Failed imports: {len(failed_imports)}")
        for statement, error in failed_imports:
            print(f"  - {statement}")
            print(f"    Error: {error}")
        return False
    else:
        print("All imports successful! The import errors have been fixed.")
        return True

if __name__ == "__main__":
    success = test_imports()
    sys.exit(0 if success else 1)