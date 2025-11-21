#!/usr/bin/env python3
"""Test script to validate StratifiedKFold shuffle fix"""

import numpy as np
import sys
sys.path.insert(0, '/Users/calio/swebench_gva/scikit-learn__scikit-learn-13124')

from sklearn.model_selection._split import StratifiedKFold

RANDOM_SEED = 1

samples_per_class = 10
X = np.linspace(0, samples_per_class*2-1, samples_per_class * 2)
y = np.concatenate((np.ones(samples_per_class), np.zeros(samples_per_class)), axis=0)

print("X:", X)
print("y:", y)
print()

# Test 1: shuffle=False should always produce the same splits
print("=" * 60)
print("Test 1: shuffle=False (should be deterministic)")
print("=" * 60)

k_fold = StratifiedKFold(n_splits=10, shuffle=False, random_state=RANDOM_SEED)
splits_no_shuffle = list(k_fold.split(X, y))

print("First 3 folds with shuffle=False:")
for fold_n, (train_idx, test_idx) in enumerate(splits_no_shuffle[:3]):
    print(f"Fold {fold_n}: train={train_idx}, test={test_idx}")

print()

# Test 2: shuffle=True with same random_state should produce same splits
print("=" * 60)
print("Test 2: shuffle=True with random_state=1 (should be reproducible)")
print("=" * 60)

k_fold1 = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)
splits_shuffle_1a = list(k_fold1.split(X, y))

k_fold2 = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)
splits_shuffle_1b = list(k_fold2.split(X, y))

print("First 3 folds with shuffle=True, random_state=1 (first call):")
for fold_n, (train_idx, test_idx) in enumerate(splits_shuffle_1a[:3]):
    print(f"Fold {fold_n}: train={train_idx}, test={test_idx}")

print("\nFirst 3 folds with shuffle=True, random_state=1 (second call):")
for fold_n, (train_idx, test_idx) in enumerate(splits_shuffle_1b[:3]):
    print(f"Fold {fold_n}: train={train_idx}, test={test_idx}")

# Check if they're the same
if splits_shuffle_1a == splits_shuffle_1b:
    print("\n✓ PASS: Same random_state produces same splits (reproducible)")
else:
    print("\n✗ FAIL: Same random_state produces different splits")

print()

# Test 3: shuffle=True with different random_state should produce different splits
print("=" * 60)
print("Test 3: shuffle=True with different random_states (should differ)")
print("=" * 60)

k_fold3 = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)
splits_shuffle_1 = list(k_fold3.split(X, y))

k_fold4 = StratifiedKFold(n_splits=10, shuffle=True, random_state=2)
splits_shuffle_2 = list(k_fold4.split(X, y))

print("First 3 folds with shuffle=True, random_state=1:")
for fold_n, (train_idx, test_idx) in enumerate(splits_shuffle_1[:3]):
    print(f"Fold {fold_n}: train={train_idx}, test={test_idx}")

print("\nFirst 3 folds with shuffle=True, random_state=2:")
for fold_n, (train_idx, test_idx) in enumerate(splits_shuffle_2[:3]):
    print(f"Fold {fold_n}: train={train_idx}, test={test_idx}")

# Check if they're different
if splits_shuffle_1 != splits_shuffle_2:
    print("\n✓ PASS: Different random_states produce different splits")
else:
    print("\n✗ FAIL: Different random_states produce same splits")

print()

# Test 4: Check that samples within each class are shuffled differently
print("=" * 60)
print("Test 4: Verify samples within each class are shuffled")
print("=" * 60)

k_fold5 = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)
splits_shuffle = list(k_fold5.split(X, y))

print("Checking if class 0 and class 1 samples are shuffled differently...")
print("\nFold 0:")
train_idx, test_idx = splits_shuffle[0]
print(f"  train_idx: {train_idx}")
print(f"  test_idx: {test_idx}")

# Extract indices for each class
class_0_indices = np.where(y == 1)[0]  # class 1 has indices 0-9
class_1_indices = np.where(y == 0)[0]  # class 0 has indices 10-19

print(f"\nClass 0 indices (y==1): {class_0_indices}")
print(f"Class 1 indices (y==0): {class_1_indices}")

# Check if the test indices contain one from each class
test_class_0 = test_idx[test_idx < 10]
test_class_1 = test_idx[test_idx >= 10]

print(f"\nTest indices from class 0: {test_class_0}")
print(f"Test indices from class 1: {test_class_1}")

# The key test: check that different folds have different samples from each class
print("\nChecking that different folds have different samples from each class:")
all_test_indices_class_0 = []
all_test_indices_class_1 = []

for fold_n, (train_idx, test_idx) in enumerate(splits_shuffle):
    test_class_0 = test_idx[test_idx < 10]
    test_class_1 = test_idx[test_idx >= 10]
    all_test_indices_class_0.append(test_class_0)
    all_test_indices_class_1.append(test_class_1)
    if fold_n < 3:
        print(f"Fold {fold_n}: class_0={test_class_0}, class_1={test_class_1}")

# Check if all folds have different samples from class 0
unique_class_0_folds = len(set(tuple(sorted(x)) for x in all_test_indices_class_0))
unique_class_1_folds = len(set(tuple(sorted(x)) for x in all_test_indices_class_1))

print(f"\nUnique fold patterns for class 0: {unique_class_0_folds} out of 10")
print(f"Unique fold patterns for class 1: {unique_class_1_folds} out of 10")

if unique_class_0_folds > 1 and unique_class_1_folds > 1:
    print("\n✓ PASS: Different folds have different samples from each class")
else:
    print("\n✗ FAIL: Folds have same samples from each class")

print()
print("=" * 60)
print("All tests completed!")
print("=" * 60)
