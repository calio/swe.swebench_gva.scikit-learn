#!/usr/bin/env python3
"""
Test to demonstrate the fix logic for StratifiedKFold shuffle issue.
This test doesn't require sklearn to be built, just demonstrates the logic.
"""

import numpy as np

def check_random_state(seed):
    """Simplified version of check_random_state"""
    if seed is None:
        return np.random.mtrand._rand
    if isinstance(seed, (int, np.integer)):
        return np.random.RandomState(seed)
    if isinstance(seed, np.random.RandomState):
        return seed
    raise ValueError(f'{seed!r} cannot be used to seed a numpy.random.RandomState')

print("=" * 70)
print("Demonstrating the fix for StratifiedKFold shuffle issue")
print("=" * 70)

print("\n1. BEFORE FIX: Each KFold gets the same seed independently")
print("-" * 70)

# Simulate the old behavior
random_state = 1
print(f"random_state = {random_state}")
print("\nSimulating 3 classes, each creating a KFold with the same seed:")

for class_idx in range(3):
    # Old behavior: pass seed directly
    rng = random_state
    # Each KFold calls check_random_state independently
    kfold_rng = check_random_state(rng)
    
    # Shuffle some indices
    indices = np.arange(10)
    kfold_rng.shuffle(indices)
    print(f"  Class {class_idx}: shuffled indices = {indices}")

print("\nProblem: All classes get the same shuffle pattern!")

print("\n2. AFTER FIX: All KFolds share the same RandomState object")
print("-" * 70)

# Simulate the new behavior
random_state = 1
print(f"random_state = {random_state}")
print("\nConverting to RandomState once, then sharing it:")

# New behavior: convert to RandomState once
rng = check_random_state(random_state)
print(f"rng = {rng} (type: {type(rng).__name__})")

print("\nSimulating 3 classes, each using the same RandomState object:")

for class_idx in range(3):
    # Each KFold receives the same RandomState object
    kfold_rng = check_random_state(rng)  # Returns the same object
    
    # Shuffle some indices
    indices = np.arange(10)
    kfold_rng.shuffle(indices)
    print(f"  Class {class_idx}: shuffled indices = {indices}")

print("\nSuccess: Each class gets a different shuffle pattern!")

print("\n3. REPRODUCIBILITY: Same random_state produces same results")
print("-" * 70)

print("\nFirst run with random_state=1:")
rng1 = check_random_state(1)
results1 = []
for class_idx in range(3):
    indices = np.arange(10)
    rng1.shuffle(indices)
    results1.append(indices.copy())
    print(f"  Class {class_idx}: {indices}")

print("\nSecond run with random_state=1:")
rng2 = check_random_state(1)
results2 = []
for class_idx in range(3):
    indices = np.arange(10)
    rng2.shuffle(indices)
    results2.append(indices.copy())
    print(f"  Class {class_idx}: {indices}")

if all(np.array_equal(r1, r2) for r1, r2 in zip(results1, results2)):
    print("\n✓ PASS: Same random_state produces identical results (reproducible)")
else:
    print("\n✗ FAIL: Same random_state produces different results")

print("\n4. DIFFERENT SEEDS: Different random_states produce different results")
print("-" * 70)

print("\nRun with random_state=1:")
rng1 = check_random_state(1)
results1 = []
for class_idx in range(3):
    indices = np.arange(10)
    rng1.shuffle(indices)
    results1.append(indices.copy())
    if class_idx == 0:
        print(f"  Class {class_idx}: {indices}")

print("\nRun with random_state=2:")
rng2 = check_random_state(2)
results2 = []
for class_idx in range(3):
    indices = np.arange(10)
    rng2.shuffle(indices)
    results2.append(indices.copy())
    if class_idx == 0:
        print(f"  Class {class_idx}: {indices}")

if not all(np.array_equal(r1, r2) for r1, r2 in zip(results1, results2)):
    print("\n✓ PASS: Different random_states produce different results")
else:
    print("\n✗ FAIL: Different random_states produce same results")

print("\n" + "=" * 70)
print("Fix verification complete!")
print("=" * 70)
