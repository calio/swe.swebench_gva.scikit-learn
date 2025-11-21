"""
Test script to verify the KMeans n_jobs fix.
This script tests if the inertia is the same for n_jobs=1 and n_jobs>1.
"""

import numpy as np
from sklearn.datasets import make_blobs

# We'll test the fix by checking the pairwise_distances function directly
# since that's where the fix is applied

def test_pairwise_distances_consistency():
    """Test that pairwise_distances gives consistent results for n_jobs=1 and n_jobs>1"""
    from sklearn.metrics.pairwise import pairwise_distances
    
    # Create test data
    X = np.random.RandomState(42).randn(100, 10)
    Y = np.random.RandomState(43).randn(50, 10)
    
    # Compute distances with n_jobs=1
    D1 = pairwise_distances(X, Y, metric='euclidean', n_jobs=1)
    
    # Compute distances with n_jobs=2
    D2 = pairwise_distances(X, Y, metric='euclidean', n_jobs=2)
    
    # Check if they're equal
    if np.allclose(D1, D2, rtol=1e-10, atol=1e-10):
        print("✓ pairwise_distances is consistent for n_jobs=1 and n_jobs=2")
        return True
    else:
        print("✗ pairwise_distances differs for n_jobs=1 and n_jobs=2")
        print(f"  Max difference: {np.max(np.abs(D1 - D2))}")
        print(f"  Mean difference: {np.mean(np.abs(D1 - D2))}")
        return False

def test_kmeans_consistency():
    """Test that KMeans gives consistent results for n_jobs=1 and n_jobs>1"""
    from sklearn.cluster import KMeans
    
    # Generate some data
    X, y = make_blobs(n_samples=1000, centers=10, n_features=2, random_state=2)
    
    # Run KMeans with n_jobs=1
    kmeans1 = KMeans(n_clusters=10, random_state=2, n_jobs=1, n_init=1)
    kmeans1.fit(X)
    inertia1 = kmeans1.inertia_
    
    # Run KMeans with n_jobs=2
    kmeans2 = KMeans(n_clusters=10, random_state=2, n_jobs=2, n_init=1)
    kmeans2.fit(X)
    inertia2 = kmeans2.inertia_
    
    # Check if they're equal
    if np.allclose(inertia1, inertia2, rtol=1e-10, atol=1e-10):
        print("✓ KMeans inertia is consistent for n_jobs=1 and n_jobs=2")
        print(f"  Inertia (n_jobs=1): {inertia1}")
        print(f"  Inertia (n_jobs=2): {inertia2}")
        return True
    else:
        print("✗ KMeans inertia differs for n_jobs=1 and n_jobs=2")
        print(f"  Inertia (n_jobs=1): {inertia1}")
        print(f"  Inertia (n_jobs=2): {inertia2}")
        print(f"  Difference: {abs(inertia1 - inertia2)}")
        return False

if __name__ == '__main__':
    print("Testing KMeans n_jobs fix...")
    print()
    
    try:
        test_pairwise_distances_consistency()
    except Exception as e:
        print(f"✗ pairwise_distances test failed: {e}")
    
    print()
    
    try:
        test_kmeans_consistency()
    except Exception as e:
        print(f"✗ KMeans test failed: {e}")
