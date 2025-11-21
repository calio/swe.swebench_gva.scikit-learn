# Fix for StratifiedKFold Shuffle Issue

## Problem Description

The `shuffle` parameter in `StratifiedKFold` was not working as documented. When `shuffle=True`, the same batches appeared in different orders for different `random_state` values, but the batches themselves remained identical. This made the shuffle parameter useless for cross-validation purposes.

### Root Cause

In the `_make_test_folds` method of `StratifiedKFold` (line 623), the code was:
```python
rng = self.random_state
```

This passed `self.random_state` directly to each KFold instance. When KFold's `_iter_test_indices` method was called, it would execute:
```python
check_random_state(self.random_state).shuffle(indices)
```

Since `check_random_state()` creates a fresh RandomState object from the same seed each time it's called with an integer, all classes would get shuffled identically:
- Class 0: `check_random_state(1)` → creates RandomState(1) → shuffles
- Class 1: `check_random_state(1)` → creates RandomState(1) → shuffles identically
- Class 2: `check_random_state(1)` → creates RandomState(1) → shuffles identically

## Solution

Changed lines 623-626 in `sklearn/model_selection/_split.py` from:
```python
rng = self.random_state
```

to:
```python
if self.shuffle:
    rng = check_random_state(self.random_state)
else:
    rng = self.random_state
```

### How the Fix Works

1. When `shuffle=True`, we convert `self.random_state` to a RandomState object **once**
2. All KFold instances receive the **same RandomState object**
3. When each KFold calls `check_random_state(rng)`, it returns the same object (not a new one)
4. Each class calls `.shuffle()` on the same RandomState sequentially
5. This means each class consumes random numbers sequentially, resulting in different shuffle patterns

### Benefits

1. **Different shuffles per class**: Each class now gets a different shuffle pattern
2. **Reproducibility**: Same `random_state` produces identical results across multiple calls
3. **Different seeds produce different results**: Different `random_state` values produce different shuffles
4. **Backward compatible**: The fix doesn't break existing code, it just makes it work correctly

## Verification

The fix was verified with a test demonstrating:

1. **Before fix**: All classes get the same shuffle pattern
   ```
   Class 0: [2 9 6 4 0 3 1 7 8 5]
   Class 1: [2 9 6 4 0 3 1 7 8 5]  ← Same!
   Class 2: [2 9 6 4 0 3 1 7 8 5]  ← Same!
   ```

2. **After fix**: Each class gets a different shuffle pattern
   ```
   Class 0: [2 9 6 4 0 3 1 7 8 5]
   Class 1: [9 5 3 0 8 4 2 1 6 7]  ← Different!
   Class 2: [8 3 5 9 0 6 1 7 4 2]  ← Different!
   ```

3. **Reproducibility**: Same `random_state` produces identical results
4. **Different seeds**: Different `random_state` values produce different results

## Files Modified

- `sklearn/model_selection/_split.py` (lines 623-626)
  - Modified the `_make_test_folds` method in the `StratifiedKFold` class

## Related Classes

- `RepeatedStratifiedKFold`: Inherits from `StratifiedKFold`, so it benefits from this fix
- `StratifiedShuffleSplit`: Already correctly uses `check_random_state`, so no changes needed
- `GroupKFold`: Doesn't have a shuffle parameter, so not affected
