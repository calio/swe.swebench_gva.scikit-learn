"""Test script to validate the fix for GaussianMixture fit_predict vs predict issue"""
import sys
import numpy as np

# Read the base.py file to verify the fix is in place
with open('sklearn/mixture/base.py', 'r') as f:
    content = f.read()
    
# Check that the final e-step is after _set_parameters
lines = content.split('\n')
set_params_line = None
e_step_line = None

for i, line in enumerate(lines):
    if 'self._set_parameters(best_params)' in line:
        set_params_line = i
    if '_, log_resp = self._e_step(X)' in line:
        # Check if this is the final e-step (should have comment above it)
        if i > 2 and 'Always do a final e-step' in lines[i-3]:
            e_step_line = i

if set_params_line is not None and e_step_line is not None:
    if e_step_line > set_params_line:
        print("✓ Fix is correctly applied: final e-step is AFTER _set_parameters")
        print(f"  _set_parameters at line {set_params_line + 1}")
        print(f"  final e-step at line {e_step_line + 1}")
    else:
        print("✗ Fix is NOT correctly applied: final e-step is BEFORE _set_parameters")
        sys.exit(1)
else:
    print("✗ Could not find the expected code patterns")
    print(f"  set_params_line: {set_params_line}")
    print(f"  e_step_line: {e_step_line}")
    sys.exit(1)

# Check that the test files have been updated
with open('sklearn/mixture/tests/test_gaussian_mixture.py', 'r') as f:
    gm_test_content = f.read()
    if 'test_gaussian_mixture_fit_predict_with_n_init' in gm_test_content:
        print("✓ Test for GaussianMixture with n_init > 1 has been added")
    else:
        print("✗ Test for GaussianMixture with n_init > 1 is missing")
        sys.exit(1)

with open('sklearn/mixture/tests/test_bayesian_mixture.py', 'r') as f:
    bm_test_content = f.read()
    if 'test_bayesian_mixture_fit_predict_with_n_init' in bm_test_content:
        print("✓ Test for BayesianGaussianMixture with n_init > 1 has been added")
    else:
        print("✗ Test for BayesianGaussianMixture with n_init > 1 is missing")
        sys.exit(1)

print("\n✓ All validations passed!")
