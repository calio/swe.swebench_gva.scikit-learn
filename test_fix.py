#!/usr/bin/env python
"""
Test script to verify that transform_max_iter parameter is properly exposed
in SparseCoder, DictionaryLearning, and MiniBatchDictionaryLearning.
"""

import sys
import inspect

# Test 1: Check that SparseCodingMixin has transform_max_iter parameter
print("=" * 70)
print("Test 1: Checking SparseCodingMixin._set_sparse_coding_params")
print("=" * 70)

from sklearn.decomposition.dict_learning import SparseCodingMixin

sig = inspect.signature(SparseCodingMixin._set_sparse_coding_params)
params = list(sig.parameters.keys())
print(f"Parameters: {params}")

if 'transform_max_iter' in params:
    print("✓ transform_max_iter parameter found")
    default = sig.parameters['transform_max_iter'].default
    print(f"  Default value: {default}")
    if default == 1000:
        print("✓ Default value is 1000")
    else:
        print(f"✗ Expected default 1000, got {default}")
        sys.exit(1)
else:
    print("✗ transform_max_iter parameter NOT found")
    sys.exit(1)

# Test 2: Check SparseCoder.__init__
print("\n" + "=" * 70)
print("Test 2: Checking SparseCoder.__init__")
print("=" * 70)

from sklearn.decomposition import SparseCoder
import numpy as np

sig = inspect.signature(SparseCoder.__init__)
params = list(sig.parameters.keys())
print(f"Parameters: {params}")

if 'transform_max_iter' in params:
    print("✓ transform_max_iter parameter found")
    default = sig.parameters['transform_max_iter'].default
    print(f"  Default value: {default}")
    if default == 1000:
        print("✓ Default value is 1000")
    else:
        print(f"✗ Expected default 1000, got {default}")
        sys.exit(1)
else:
    print("✗ transform_max_iter parameter NOT found")
    sys.exit(1)

# Test 3: Check DictionaryLearning.__init__
print("\n" + "=" * 70)
print("Test 3: Checking DictionaryLearning.__init__")
print("=" * 70)

from sklearn.decomposition import DictionaryLearning

sig = inspect.signature(DictionaryLearning.__init__)
params = list(sig.parameters.keys())
print(f"Parameters: {params}")

if 'transform_max_iter' in params:
    print("✓ transform_max_iter parameter found")
    default = sig.parameters['transform_max_iter'].default
    print(f"  Default value: {default}")
    if default == 1000:
        print("✓ Default value is 1000")
    else:
        print(f"✗ Expected default 1000, got {default}")
        sys.exit(1)
else:
    print("✗ transform_max_iter parameter NOT found")
    sys.exit(1)

# Test 4: Check MiniBatchDictionaryLearning.__init__
print("\n" + "=" * 70)
print("Test 4: Checking MiniBatchDictionaryLearning.__init__")
print("=" * 70)

from sklearn.decomposition import MiniBatchDictionaryLearning

sig = inspect.signature(MiniBatchDictionaryLearning.__init__)
params = list(sig.parameters.keys())
print(f"Parameters: {params}")

if 'transform_max_iter' in params:
    print("✓ transform_max_iter parameter found")
    default = sig.parameters['transform_max_iter'].default
    print(f"  Default value: {default}")
    if default == 1000:
        print("✓ Default value is 1000")
    else:
        print(f"✗ Expected default 1000, got {default}")
        sys.exit(1)
else:
    print("✗ transform_max_iter parameter NOT found")
    sys.exit(1)

# Test 5: Check that transform_max_iter is stored as an attribute
print("\n" + "=" * 70)
print("Test 5: Checking that transform_max_iter is stored as attribute")
print("=" * 70)

rng = np.random.RandomState(0)
n_components = 5
n_features = 8
dictionary = rng.randn(n_components, n_features)
dictionary /= np.sum(dictionary ** 2, axis=1)[:, np.newaxis]

sc = SparseCoder(dictionary=dictionary, transform_max_iter=500)
if hasattr(sc, 'transform_max_iter'):
    print(f"✓ SparseCoder has transform_max_iter attribute: {sc.transform_max_iter}")
    if sc.transform_max_iter == 500:
        print("✓ Value is correctly set to 500")
    else:
        print(f"✗ Expected 500, got {sc.transform_max_iter}")
        sys.exit(1)
else:
    print("✗ SparseCoder does NOT have transform_max_iter attribute")
    sys.exit(1)

# Test 6: Check that transform_max_iter is passed to sparse_encode
print("\n" + "=" * 70)
print("Test 6: Checking that transform_max_iter is passed to sparse_encode")
print("=" * 70)

# Create test data
X = rng.randn(10, n_features)

# Test with lasso_cd algorithm (which uses max_iter)
sc = SparseCoder(dictionary=dictionary, transform_algorithm='lasso_cd',
                 transform_alpha=0.001, transform_max_iter=100)

# This should work without errors
try:
    code = sc.transform(X)
    print(f"✓ SparseCoder.transform() works with transform_max_iter=100")
    print(f"  Output shape: {code.shape}")
except Exception as e:
    print(f"✗ SparseCoder.transform() failed: {e}")
    sys.exit(1)

print("\n" + "=" * 70)
print("All tests passed!")
print("=" * 70)
