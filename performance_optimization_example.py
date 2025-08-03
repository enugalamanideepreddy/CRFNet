"""
Performance Optimization Example for CRFNet

This example shows how to use the optimized filters to significantly improve
the performance of bilateral and Gaussian filtering operations.
"""

import numpy as np
import time
from src.crfnet.fast_filters import FastBilateralFilter, FastGaussianFilter, benchmark_filters
from src.crfnet.fast_core import FastCRFNet
from src.crfnet.core import CRFNet


def compare_filter_performance():
    """Compare the performance of different filter implementations."""
    print("=== Filter Performance Comparison ===")
    
    # Create test data
    height, width = 256, 256
    image = np.random.rand(height, width, 3)
    values = np.random.rand(height, width, 21)  # 21 classes
    
    print(f"Test image size: {height}x{width}")
    print(f"Values shape: {values.shape}")
    
    # Benchmark different implementations
    results = benchmark_filters(image, values, sigma_spatial=80.0, sigma_color=13.0)
    
    print("\nPerformance Results:")
    for method, result in results.items():
        if 'error' in result:
            print(f"  {method}: ERROR - {result['error']}")
        else:
            print(f"  {method}: {result['time']:.3f} seconds")
    
    return results


def compare_crf_performance():
    """Compare the performance of original vs optimized CRFNet."""
    print("\n=== CRFNet Performance Comparison ===")
    
    # Create test data
    height, width = 256, 256
    image = np.random.rand(height, width, 3)
    logits = np.random.randn(height, width, 21)
    
    print(f"Test image size: {height}x{width}")
    print(f"Logits shape: {logits.shape}")
    
    # Test original CRFNet
    try:
        print("\nTesting original CRFNet...")
        original_crf = CRFNet(num_iterations=5)  # Reduce iterations for faster testing
        
        start_time = time.time()
        original_result = original_crf.refine_segmentation(image, logits)
        original_time = time.time() - start_time
        print(f"  Original CRFNet: {original_time:.3f} seconds")
        
    except Exception as e:
        print(f"  Original CRFNet: ERROR - {e}")
        original_result = None
        original_time = float('inf')
    
    # Test fast CRFNet
    try:
        print("\nTesting fast CRFNet...")
        fast_crf = FastCRFNet(num_iterations=5, use_fast_filters=True)
        
        start_time = time.time()
        fast_result = fast_crf.refine_segmentation(image, logits)
        fast_time = time.time() - start_time
        print(f"  Fast CRFNet: {fast_time:.3f} seconds")
        
        # Compare results if both succeeded
        if original_result is not None:
            diff = np.mean(np.abs(original_result - fast_result))
            print(f"  Mean difference: {diff:.6f}")
            
            if original_time != float('inf'):
                speedup = original_time / fast_time
                print(f"  Speedup: {speedup:.2f}x faster")
        
    except Exception as e:
        print(f"  Fast CRFNet: ERROR - {e}")
    
    return {
        'original_time': original_time,
        'fast_time': fast_time if 'fast_time' in locals() else float('inf')
    }


def demonstrate_usage():
    """Demonstrate how to use the optimized filters in practice."""
    print("\n=== Usage Demonstration ===")
    
    # Create sample data
    image = np.random.rand(128, 128, 3)
    values = np.random.rand(128, 128, 21)
    
    print("1. Using FastBilateralFilter directly:")
    bilateral_filter = FastBilateralFilter(sigma_spatial=80.0, sigma_color=13.0)
    
    start_time = time.time()
    filtered_values = bilateral_filter(image, values)
    filter_time = time.time() - start_time
    
    print(f"   Bilateral filtering took: {filter_time:.3f} seconds")
    print(f"   Output shape: {filtered_values.shape}")
    
    print("\n2. Using FastGaussianFilter directly:")
    gaussian_filter = FastGaussianFilter(sigma_spatial=80.0)
    
    start_time = time.time()
    gaussian_values = gaussian_filter(image, values)
    gaussian_time = time.time() - start_time
    
    print(f"   Gaussian filtering took: {gaussian_time:.3f} seconds")
    print(f"   Output shape: {gaussian_values.shape}")
    
    print("\n3. Using FastCRFNet for complete processing:")
    fast_crf = FastCRFNet(use_fast_filters=True, num_iterations=3)
    
    start_time = time.time()
    refined_probs = fast_crf.refine_segmentation(image, values)
    crf_time = time.time() - start_time
    
    print(f"   Complete CRF processing took: {crf_time:.3f} seconds")
    print(f"   Refined probabilities shape: {refined_probs.shape}")


def show_performance_tips():
    """Show tips for optimizing performance."""
    print("\n=== Performance Optimization Tips ===")
    
    tips = [
        "1. Use FastCRFNet instead of CRFNet for better performance",
        "2. Reduce num_iterations for faster processing (trade-off with quality)",
        "3. Use smaller sigma values for faster filtering",
        "4. Process smaller image patches if memory is limited",
        "5. Use use_fast_filters=True for maximum speed",
        "6. Consider using approximate filters for very large images",
        "7. Cache filter instances when processing multiple images",
        "8. Use GPU acceleration if available (requires additional setup)"
    ]
    
    for tip in tips:
        print(f"   {tip}")


def main():
    """Main function to run all performance comparisons."""
    print("CRFNet Performance Optimization Demo")
    print("=" * 50)
    
    # Run performance comparisons
    filter_results = compare_filter_performance()
    compare_crf_performance()
    
    # Demonstrate usage
    demonstrate_usage()
    
    # Show optimization tips
    show_performance_tips()
    
    print("\n" + "=" * 50)
    print("Performance optimization demo completed!")
    
    # Summary
    if 'fast' in filter_results and 'error' not in filter_results['fast']:
        print(f"\nSummary: Fast filters are {filter_results['original']['time'] / filter_results['fast']['time']:.1f}x faster than original implementation")


if __name__ == "__main__":
    main() 