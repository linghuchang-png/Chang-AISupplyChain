#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Specific import verification script

This script attempts to import only the fixed modules we've updated in app.py
"""

import os
import sys

# Add project root directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Add app directory to path
app_dir = os.path.join(current_dir, 'app')
sys.path.append(app_dir)

def test_data_processing_modules():
    """Test only the data processing modules that we fixed"""
    imports_to_test = [
        # Processing modules - These should work after our fixes
        "from processing.data_loader import load_data, validate_data, generate_sample_data",
        "from processing.data_cleaner import handle_missing_values, detect_outliers",
        "from processing.feature_engineering import create_time_features, create_lag_features, normalize_features"
    ]
    
    successful_imports = 0
    failed_imports = []
    
    print("Testing data processing module imports...")
    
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
        print("All fixed data processing modules import successfully!")
        return True

if __name__ == "__main__":
    success = test_data_processing_modules()
    sys.exit(0 if success else 1)