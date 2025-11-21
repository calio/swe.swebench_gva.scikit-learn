#!/usr/bin/env python3
"""Test script to verify the fix for cross_val_predict with MultiOutputClassifier"""

import sys
import numpy as np

# Test the fix
def test_cross_val_predict_multioutput_predict_proba():
    from sklearn.datasets import make_multilabel_classification
    from sklearn.multioutput import MultiOutputClassifier
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.model_selection import cross_val_predict
    
    X, Y = make_multilabel_classification(n_samples=50, n_features=10, 
                                          n_classes=3, n_labels=2, random_state=42)
    
    mo_lda = MultiOutputClassifier(LinearDiscriminantAnalysis())
    
    print("Testing cross_val_predict with method='predict'...")
    try:
        pred = cross_val_predict(mo_lda, X, Y, cv=5)
        print(f"✓ Works fine. Shape: {pred.shape}")
    except Exception as e:
        print(f"✗ Error: {e}")
        return False
    
    print("\nTesting cross_val_predict with method='predict_proba'...")
    try:
        pred_proba = cross_val_predict(mo_lda, X, Y, cv=5, method='predict_proba')
        print(f"✓ Works fine. Type: {type(pred_proba)}, Length: {len(pred_proba)}")
        if isinstance(pred_proba, list):
            for i, p in enumerate(pred_proba):
                print(f"  Output {i}: shape {p.shape}")
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = test_cross_val_predict_multioutput_predict_proba()
    sys.exit(0 if success else 1)
