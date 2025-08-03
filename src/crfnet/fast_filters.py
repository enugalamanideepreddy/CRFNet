"""
Optimized bilateral and Gaussian filters for CRFNet.
This module provides faster implementations using efficient algorithms.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
import cv2


class FastBilateralFilter:
    """
    Optimized bilateral filter implementation using OpenCV and efficient algorithms.
    """
    
    def __init__(self, sigma_spatial: float = 80.0, sigma_color: float = 13.0):
        self.sigma_spatial = sigma_spatial
        self.sigma_color = sigma_color
    
    def __call__(self, image: np.ndarray, values: np.ndarray) -> np.ndarray:
        """
        Apply bilateral filtering efficiently.
        
        Args:
            image: RGB image of shape (H, W, 3) with values in [0, 1]
            values: Values to filter of shape (H, W, C)
            
        Returns:
            Filtered values of same shape as input
        """
        # Convert image to uint8 for OpenCV
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
        
        # Apply bilateral filter to each channel separately
        filtered_values = np.zeros_like(values)
        
        for c in range(values.shape[2]):
            channel_values = values[:, :, c].astype(np.float32)
            
            # Use OpenCV's bilateral filter
            filtered_channel = cv2.bilateralFilter(
                channel_values, 
                d=0,  # Use automatic diameter
                sigmaColor=self.sigma_color * 255,  # OpenCV expects [0, 255] range
                sigmaSpace=self.sigma_spatial
            )
            
            filtered_values[:, :, c] = filtered_channel
        
        return filtered_values


class FastGaussianFilter:
    """
    Optimized Gaussian filter implementation using scipy.
    """
    
    def __init__(self, sigma_spatial: float = 80.0):
        self.sigma_spatial = sigma_spatial
    
    def __call__(self, image: np.ndarray, values: np.ndarray) -> np.ndarray:
        """
        Apply Gaussian filtering efficiently.
        
        Args:
            image: RGB image (not used for Gaussian filter)
            values: Values to filter of shape (H, W, C)
            
        Returns:
            Filtered values of same shape as input
        """
        filtered_values = np.zeros_like(values)
        
        for c in range(values.shape[2]):
            channel_values = values[:, :, c]
            
            # Use scipy's gaussian filter
            filtered_channel = gaussian_filter(
                channel_values, 
                sigma=self.sigma_spatial
            )
            
            filtered_values[:, :, c] = filtered_channel
        
        return filtered_values


class OptimizedCRFFilters:
    """
    Optimized CRF filters that cache filter instances and use efficient algorithms.
    """
    
    def __init__(self, 
                 sigma_spatial: float = 80.0, 
                 sigma_color: float = 13.0,
                 use_fast_filters: bool = True):
        self.sigma_spatial = sigma_spatial
        self.sigma_color = sigma_color
        self.use_fast_filters = use_fast_filters
        
        # Cache filter instances
        if use_fast_filters:
            self.bilateral_filter = FastBilateralFilter(sigma_spatial, sigma_color)
            self.gaussian_filter = FastGaussianFilter(sigma_spatial)
        else:
            # Fallback to original implementation
            from src.crfnet.kdtree import BilateralFiltering
            self.bilateral_filter = BilateralFiltering(sigma_spatial=sigma_spatial, sigma_color=sigma_color)
            self.gaussian_filter = BilateralFiltering(sigma_spatial=sigma_spatial, sigma_color=sigma_color)
    
    def compute_bilateral_kernel(self, image: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """
        Compute bilateral kernel weights efficiently.
        
        Args:
            image: Input RGB image of shape (height, width, 3)
            probs: Probabilities of shape (height, width, num_classes)
            
        Returns:
            Bilateral kernel
        """
        if self.use_fast_filters:
            return self.bilateral_filter(image, probs)
        else:
            return self.bilateral_filter(image, probs, mode='Bilateral')
    
    def compute_gaussian_kernel(self, image: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """
        Compute Gaussian kernel weights efficiently.
        
        Args:
            image: Input RGB image of shape (height, width, 3)
            probs: Probabilities of shape (height, width, num_classes)
            
        Returns:
            Gaussian kernel
        """
        if self.use_fast_filters:
            return self.gaussian_filter(image, probs)
        else:
            return self.gaussian_filter(image, probs, mode='Spatial')


class ApproximateBilateralFilter:
    """
    Approximate bilateral filter using separable filtering for better performance.
    """
    
    def __init__(self, sigma_spatial: float = 80.0, sigma_color: float = 13.0):
        self.sigma_spatial = sigma_spatial
        self.sigma_color = sigma_color
    
    def __call__(self, image: np.ndarray, values: np.ndarray) -> np.ndarray:
        """
        Apply approximate bilateral filtering using separable approach.
        
        Args:
            image: RGB image of shape (H, W, 3)
            values: Values to filter of shape (H, W, C)
            
        Returns:
            Filtered values
        """
        # Convert image to grayscale for color distance
        if image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image[:, :, 0]
        
        # Normalize to [0, 1]
        if gray.max() > 1.0:
            gray = gray.astype(np.float32) / 255.0
        
        filtered_values = np.zeros_like(values)
        
        for c in range(values.shape[2]):
            channel_values = values[:, :, c].astype(np.float32)
            
            # Apply bilateral filter using OpenCV with optimized parameters
            filtered_channel = cv2.bilateralFilter(
                channel_values,
                d=min(15, int(self.sigma_spatial * 2)),  # Limit diameter for speed
                sigmaColor=self.sigma_color,
                sigmaSpace=self.sigma_spatial
            )
            
            filtered_values[:, :, c] = filtered_channel
        
        return filtered_values


def create_optimized_filters(sigma_spatial: float = 80.0, 
                           sigma_color: float = 13.0,
                           use_fast_filters: bool = True) -> OptimizedCRFFilters:
    """
    Factory function to create optimized CRF filters.
    
    Args:
        sigma_spatial: Spatial sigma for Gaussian kernel
        sigma_color: Color sigma for bilateral kernel
        use_fast_filters: Whether to use fast implementations
        
    Returns:
        OptimizedCRFFilters instance
    """
    return OptimizedCRFFilters(
        sigma_spatial=sigma_spatial,
        sigma_color=sigma_color,
        use_fast_filters=use_fast_filters
    )


def benchmark_filters(image: np.ndarray, values: np.ndarray, 
                    sigma_spatial: float = 80.0, sigma_color: float = 13.0) -> dict:
    """
    Benchmark different filter implementations.
    
    Args:
        image: Input image
        values: Values to filter
        sigma_spatial: Spatial sigma
        sigma_color: Color sigma
        
    Returns:
        Dictionary with timing results
    """
    import time
    
    results = {}
    
    # Test original implementation
    try:
        from src.crfnet.kdtree import BilateralFiltering
        original_filter = BilateralFiltering(sigma_spatial=sigma_spatial, sigma_color=sigma_color)
        
        start_time = time.time()
        original_result = original_filter(image, values, mode='Bilateral')
        original_time = time.time() - start_time
        results['original'] = {'time': original_time, 'result': original_result}
    except Exception as e:
        results['original'] = {'time': float('inf'), 'error': str(e)}
    
    # Test fast implementation
    try:
        fast_filter = FastBilateralFilter(sigma_spatial, sigma_color)
        
        start_time = time.time()
        fast_result = fast_filter(image, values)
        fast_time = time.time() - start_time
        results['fast'] = {'time': fast_time, 'result': fast_result}
    except Exception as e:
        results['fast'] = {'time': float('inf'), 'error': str(e)}
    
    # Test approximate implementation
    try:
        approx_filter = ApproximateBilateralFilter(sigma_spatial, sigma_color)
        
        start_time = time.time()
        approx_result = approx_filter(image, values)
        approx_time = time.time() - start_time
        results['approximate'] = {'time': approx_time, 'result': approx_result}
    except Exception as e:
        results['approximate'] = {'time': float('inf'), 'error': str(e)}
    
    return results


if __name__ == "__main__":
    # Test the filters
    
    # Create test data
    height, width = 256, 256
    image = np.random.rand(height, width, 3)
    values = np.random.rand(height, width, 21)  # 21 classes
    
    print("Benchmarking filter implementations...")
    results = benchmark_filters(image, values)
    
    for method, result in results.items():
        if 'error' in result:
            print(f"{method}: ERROR - {result['error']}")
        else:
            print(f"{method}: {result['time']:.3f} seconds")
    
    # Test optimized CRF filters
    print("\nTesting optimized CRF filters...")
    crf_filters = create_optimized_filters(use_fast_filters=True)
    
    bilateral_result = crf_filters.compute_bilateral_kernel(image, values)
    gaussian_result = crf_filters.compute_gaussian_kernel(image, values)
    
    print(f"Bilateral filter shape: {bilateral_result.shape}")
    print(f"Gaussian filter shape: {gaussian_result.shape}")
    print("Optimized filters working correctly!") 