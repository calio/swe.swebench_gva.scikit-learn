#!/usr/bin/env python
"""Test script to verify __repr__ fix for RepeatedKFold and RepeatedStratifiedKFold"""

import sys
import os

# Disable the check_build module
os.environ['SKLEARN_SKIP_NETWORK_TESTS'] = '1'

# Patch the check_build module before importing sklearn
import sklearn
sklearn.__check_build = None

# Now try to import
try:
    from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold
    
    print("Testing RepeatedKFold():")
    rkf = RepeatedKFold()
    print(f"  repr: {repr(rkf)}")
    print(f"  Expected: RepeatedKFold(n_splits=5, n_repeats=10, random_state=None)")
    print()
    
    print("Testing RepeatedStratifiedKFold():")
    rskf = RepeatedStratifiedKFold()
    print(f"  repr: {repr(rskf)}")
    print(f"  Expected: RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=None)")
    print()
    
    print("Testing RepeatedKFold with custom params:")
    rkf_custom = RepeatedKFold(n_splits=3, n_repeats=5, random_state=42)
    print(f"  repr: {repr(rkf_custom)}")
    print(f"  Expected: RepeatedKFold(n_splits=3, n_repeats=5, random_state=42)")
    print()
    
    print("Testing RepeatedStratifiedKFold with custom params:")
    rskf_custom = RepeatedStratifiedKFold(n_splits=3, n_repeats=5, random_state=42)
    print(f"  repr: {repr(rskf_custom)}")
    print(f"  Expected: RepeatedStratifiedKFold(n_splits=3, n_repeats=5, random_state=42)")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
