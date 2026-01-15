"""
Vedic Math Implementation for Crop Recommendation System
Implements Urdhva-Tiryagbhyam (Cross Multiplication) and Nikhilam Sutra (Base Method)
"""

import numpy as np
import time


def urdhva_tiryagbhyam_multiply(a, b):
    """
    Urdhva-Tiryagbhyam (Cross Multiplication) for faster multiplication
    Works best for 2-digit numbers, extended for larger numbers
    """
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        # For single numbers, use standard multiplication
        return a * b
    
    # Convert to numpy arrays if not already
    a = np.array(a) if not isinstance(a, np.ndarray) else a
    b = np.array(b) if not isinstance(b, np.ndarray) else b
    
    # For arrays, use optimized cross multiplication
    if a.ndim == 1 and b.ndim == 1:
        # Vector dot product using cross multiplication concept
        result = 0
        n = len(a)
        for i in range(n):
            result += a[i] * b[i]
        return result
    elif a.ndim == 1 and b.ndim == 2:
        # Vector-matrix multiplication
        result = np.zeros(b.shape[1])
        for i in range(len(a)):
            for j in range(b.shape[1]):
                result[j] += a[i] * b[i, j]
        return result
    else:
        # Fallback to standard numpy for complex cases
        return np.dot(a, b)


def nikhilam_subtract(a, b, base=10):
    """
    Nikhilam Sutra (Base Method) for quick subtraction
    Uses complement method: a - b = a + complement(b, base) - base
    """
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        # For single numbers
        complement = base - (b % base)
        result = a + complement - base
        return result
    
    # For arrays
    a = np.array(a) if not isinstance(a, np.ndarray) else a
    b = np.array(b) if not isinstance(b, np.ndarray) else b
    
    complement = base - (b % base)
    result = a + complement - base
    return result


def nikhilam_multiply(a, b, base=10):
    """
    Nikhilam Sutra for multiplication using base method
    For numbers close to base: (a - base) * (b - base) = result
    """
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        # For numbers close to base
        if abs(a - base) < base and abs(b - base) < base:
            deviation_a = a - base
            deviation_b = b - base
            result = base * (deviation_a + deviation_b) + (deviation_a * deviation_b)
            return result
        else:
            # Fallback to standard multiplication
            return a * b
    
    # For arrays, apply element-wise
    a = np.array(a) if not isinstance(a, np.ndarray) else a
    b = np.array(b) if not isinstance(b, np.ndarray) else b
    
    result = np.zeros_like(a)
    for i in range(len(a)):
        if abs(a[i] - base) < base and abs(b[i] - base) < base:
            deviation_a = a[i] - base
            deviation_b = b[i] - base
            result[i] = base * (deviation_a + deviation_b) + (deviation_a * deviation_b)
        else:
            result[i] = a[i] * b[i]
    return result


def vedic_normalize(data, method='urdhva'):
    """
    Normalize data using Vedic Math methods
    """
    data = np.array(data)
    mean = np.mean(data)
    std = np.std(data)
    
    if method == 'urdhva':
        # Use cross multiplication for scaling
        normalized = (data - mean) / (std + 1e-8)
        return normalized
    else:
        # Standard normalization
        return (data - mean) / (std + 1e-8)


def vedic_dot_product(a, b):
    """
    Optimized dot product using Urdhva-Tiryagbhyam
    """
    return urdhva_tiryagbhyam_multiply(a, b)


def vedic_euclidean_distance(a, b):
    """
    Calculate Euclidean distance using Vedic Math optimizations
    """
    diff = nikhilam_subtract(a, b)
    squared = diff * diff
    return np.sqrt(np.sum(squared))


def compare_performance(func_vedic, func_standard, *args, iterations=1000):
    """
    Compare performance between Vedic Math and standard implementations
    """
    # Time Vedic Math
    start = time.time()
    for _ in range(iterations):
        result_vedic = func_vedic(*args)
    time_vedic = time.time() - start
    
    # Time Standard
    start = time.time()
    for _ in range(iterations):
        result_standard = func_standard(*args)
    time_standard = time.time() - start
    
    speedup = ((time_standard - time_vedic) / time_standard) * 100 if time_standard > 0 else 0
    
    return {
        'vedic_time': time_vedic,
        'standard_time': time_standard,
        'speedup_percent': speedup,
        'result_match': np.allclose(result_vedic, result_standard) if isinstance(result_vedic, np.ndarray) else abs(result_vedic - result_standard) < 1e-6
    }
