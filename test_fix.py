#!/usr/bin/env python
"""Test script to verify the IsolationForest feature names warning fix."""

import sys
import warnings

# Test 1: Verify the fix works with pandas DataFrame
print("Test 1: IsolationForest with pandas DataFrame and contamination=0.05")
try:
    import pandas as pd
    from sklearn.ensemble import IsolationForest
    
    X = pd.DataFrame({"a": [-1.1, 0.3, 0.5, 100]})
    
    # Capture warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        clf = IsolationForest(random_state=0, contamination=0.05).fit(X)
        
        # Check if any UserWarning about feature names was raised
        feature_name_warnings = [
            warning for warning in w 
            if issubclass(warning.category, UserWarning) 
            and "feature names" in str(warning.message)
        ]
        
        if feature_name_warnings:
            print(f"FAILED: Got unexpected warning: {feature_name_warnings[0].message}")
            sys.exit(1)
        else:
            print("PASSED: No feature names warning raised")
    
    # Verify predictions work
    predictions = clf.predict(X)
    print(f"Predictions: {predictions}")
    print()
    
except ImportError:
    print("SKIPPED: pandas not available")
    print()

# Test 2: Verify it still works with contamination="auto"
print("Test 2: IsolationForest with pandas DataFrame and contamination='auto'")
try:
    import pandas as pd
    from sklearn.ensemble import IsolationForest
    
    X = pd.DataFrame({"a": [-1.1, 0.3, 0.5, 100]})
    
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        clf = IsolationForest(random_state=0, contamination="auto").fit(X)
        
        feature_name_warnings = [
            warning for warning in w 
            if issubclass(warning.category, UserWarning) 
            and "feature names" in str(warning.message)
        ]
        
        if feature_name_warnings:
            print(f"FAILED: Got unexpected warning: {feature_name_warnings[0].message}")
            sys.exit(1)
        else:
            print("PASSED: No feature names warning raised")
    
    predictions = clf.predict(X)
    print(f"Predictions: {predictions}")
    print()
    
except ImportError:
    print("SKIPPED: pandas not available")
    print()

# Test 3: Verify it works with numpy arrays
print("Test 3: IsolationForest with numpy array and contamination=0.05")
import numpy as np
from sklearn.ensemble import IsolationForest

X = np.array([[-1.1], [0.3], [0.5], [100]])

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    clf = IsolationForest(random_state=0, contamination=0.05).fit(X)
    
    feature_name_warnings = [
        warning for warning in w 
        if issubclass(warning.category, UserWarning) 
        and "feature names" in str(warning.message)
    ]
    
    if feature_name_warnings:
        print(f"FAILED: Got unexpected warning: {feature_name_warnings[0].message}")
        sys.exit(1)
    else:
        print("PASSED: No feature names warning raised")

predictions = clf.predict(X)
print(f"Predictions: {predictions}")
print()

print("All tests passed!")
