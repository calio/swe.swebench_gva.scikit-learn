"""Test to reproduce the clone issue with class parameters"""
import sys
sys.path.insert(0, '.')

from sklearn.base import BaseEstimator, clone

class MyEstimator(BaseEstimator):
    def __init__(self, estimator_class=None):
        self.estimator_class = estimator_class

# Test 1: Clone with a class parameter (not an instance)
try:
    est = MyEstimator(estimator_class=MyEstimator)
    print("Original estimator created:", est)
    print("Original params:", est.get_params())
    
    cloned = clone(est)
    print("Cloned successfully!")
except Exception as e:
    print(f"Error during clone: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
