"""
Optimized CRFNet implementation with fast bilateral and Gaussian filters.
This version caches filter instances and uses efficient algorithms.
"""

from typing import Any, Dict, List
import numpy as np
from src.crfnet.fast_filters import OptimizedCRFFilters
from skopt import gp_minimize
from skopt.space import Real


class FastCRFNet:
    """
    Optimized CRFNet - Conditional Random Field enhancement for segmentation models.
    
    This version uses cached filter instances and fast implementations for better performance.
    """
    
    def __init__(self,
                 sigma_spatial: float = 80.0,
                 sigma_color: float = 13.0,
                 gaussian_sigma: float = 3.0,
                 compatibility_weight: float = 10.0,
                 num_iterations: int = 10,
                 use_fast_filters: bool = True) -> None:
        """
        Initialize the optimized CRFNet model.
        
        Args:
            sigma_spatial: Standard deviation for spatial component
            sigma_color: Standard deviation for color component
            gaussian_sigma: Standard deviation for Gaussian smoothness kernel
            compatibility_weight: Weight for label compatibility function
            num_iterations: Number of mean-field inference iterations
            use_fast_filters: Whether to use fast filter implementations
        """
        self.sigma_spatial = sigma_spatial
        self.sigma_color = sigma_color
        self.gaussian_sigma = gaussian_sigma
        self.compatibility_weight = compatibility_weight
        self.num_iterations = num_iterations
        self.use_fast_filters = use_fast_filters
        self._is_fitted = False
        
        # Cache filter instances to avoid recreating them
        self._filters = None
        self._initialize_filters()
    
    def _initialize_filters(self):
        """Initialize and cache filter instances."""
        self._filters = OptimizedCRFFilters(
            sigma_spatial=self.sigma_spatial,
            sigma_color=self.sigma_color,
            use_fast_filters=self.use_fast_filters
        )
    
    def _compute_bilateral_kernel(self, image: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """
        Compute bilateral kernel weights using cached filter instance.
        
        Args:
            image: Input RGB image of shape (height, width, 3)
            probs: Probabilities of shape (height, width, num_classes)
            
        Returns:
            Bilateral kernel
        """
        return self._filters.compute_bilateral_kernel(image, probs)
    
    def _compute_gaussian_kernel(self, image: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """
        Compute Gaussian smoothness kernel using cached filter instance.
        
        Args:
            image: Input RGB image of shape (height, width, 3)
            probs: Probabilities of shape (height, width, num_classes)
            
        Returns:
            Gaussian kernel
        """
        return self._filters.compute_gaussian_kernel(image, probs)
    
    def _compute_compatibility_kernel(self, probs: np.ndarray) -> np.ndarray:
        """
        Compute compatibility kernel based on label compatibility function.
        """
        preds = np.argsort(probs, axis=-1)[:, :, :-1]
        kernel = np.zeros_like(probs)
        kernel[preds] = self.compatibility_weight
        return kernel
    
    def _mean_field_iteration(self, image: np.ndarray, unary_probs: np.ndarray, 
                            kernel_weights: np.ndarray) -> np.ndarray:
        """
        Perform one iteration of mean-field inference with optimized filters.
        
        Args:
            image: Input RGB image
            unary_probs: Unary probabilities of shape (height, width, num_classes)
            kernel_weights: Weights for bilateral and Gaussian kernels
            
        Returns:
            Updated probabilities after one mean-field iteration
        """
        # Message passing using cached filters
        bilateral_msg = self._compute_bilateral_kernel(image, unary_probs) - unary_probs
        gaussian_msg = self._compute_gaussian_kernel(image, unary_probs) - unary_probs
        
        # Combine messages with compatibility function (Potts model)
        total_msg = kernel_weights[0] * bilateral_msg + kernel_weights[1] * gaussian_msg
        
        # Apply compatibility (subtract own class to implement Potts model)
        total_energy = -unary_probs - self._compute_compatibility_kernel(unary_probs) * total_msg
        
        # Convert back to probabilities with softmax
        exp_energy = np.exp(total_energy)
        updated_probs = exp_energy / (np.sum(exp_energy, axis=-1, keepdims=True) + 1e-8)
        
        return updated_probs
    
    def refine_segmentation(self, image: np.ndarray, segmentation_logits: np.ndarray, 
                          kernel_weights: np.ndarray = np.array([1.0, 1.0])) -> np.ndarray:
        """
        Refine segmentation using optimized CRF post-processing.
        
        Args:
            image: Input RGB image of shape (height, width, 3) with values in [0, 255]
            segmentation_logits: Raw segmentation logits of shape (height, width, num_classes)
            kernel_weights: Weights for bilateral and Gaussian kernels
            
        Returns:
            Refined segmentation probabilities of shape (height, width, num_classes)
        """
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected RGB image of shape (H, W, 3), got {image.shape}")
        
        if len(segmentation_logits.shape) != 3:
            raise ValueError(f"Expected logits of shape (H, W, C), got {segmentation_logits.shape}")
        
        # Normalize image to [0, 1] if needed
        if image.max() > 1.0:
            image = image.astype(np.float32) / 255.0
        
        # Convert logits to probabilities
        exp_logits = np.exp(segmentation_logits - np.max(segmentation_logits, axis=2, keepdims=True))
        unary_probs = exp_logits / (np.sum(exp_logits, axis=2, keepdims=True) + 1e-8)
        
        # Perform mean-field inference with optimized filters
        current_probs = unary_probs.copy()
        
        for _ in range(self.num_iterations):
            current_probs = self._mean_field_iteration(
                image,
                current_probs,
                kernel_weights
            )
        
        return current_probs
    
    def predict_segmentation(self, image: np.ndarray, segmentation_logits: np.ndarray) -> np.ndarray:
        """
        Generate refined segmentation mask.
        
        Args:
            image: Input RGB image of shape (height, width, 3)
            segmentation_logits: Raw segmentation logits of shape (height, width, num_classes)
            
        Returns:
            Refined segmentation mask of shape (height, width) with class indices
        """
        refined_probs = self.refine_segmentation(image, segmentation_logits)
        return np.argmax(refined_probs, axis=2)
    
    def fit(self, images: List[np.ndarray], initial_segmentations: List[np.ndarray],
            ground_truth_masks: List[np.ndarray], optimize_params: bool = True) -> Dict[str, Any]:
        """
        Fit CRF parameters using provided segmentation examples.
        
        Args:
            images: List of RGB images, each of shape (height, width, 3)
            initial_segmentations: List of initial segmentation logits
            ground_truth_masks: List of ground truth segmentation masks
            optimize_params: Whether to optimize CRF parameters
            
        Returns:
            Dictionary containing fitting results and optimized parameters
        """
        if len(images) != len(initial_segmentations) or len(images) != len(ground_truth_masks):
            raise ValueError("Number of images, segmentations, and ground truth masks must match")
        
        best_score = None
        if optimize_params:
            
            def objective(params):
                self.sigma_spatial, self.sigma_color, self.gaussian_sigma, self.compatibility_weight = params
                # Reinitialize filters with new parameters
                self._initialize_filters()
                
                total_score = 0.0
                for img, seg_logits, gt_mask in zip(images, initial_segmentations, ground_truth_masks):
                    refined_mask = self.predict_segmentation(img, seg_logits)
                    score = self._compute_iou(refined_mask, gt_mask)
                    total_score += score
                return -(total_score / len(images))  # Minimize negative IoU
            
            search_space = [
                Real(0.0, 0.05, name='sigma_spatial'),
                Real(0.0, 1.0, name='sigma_color'),
                Real(0.0, 1.0, name='gaussian_sigma'),
                Real(1.0, 20.0, name='compatibility_weight')
            ]
            
            result = gp_minimize(objective, search_space, n_calls=20, random_state=42)
            best_params = result.x
            self.sigma_spatial, self.sigma_color, self.gaussian_sigma, self.compatibility_weight = best_params
            self._initialize_filters()  # Reinitialize with optimized parameters
            best_score = -result.fun
        
        self._is_fitted = True
        
        return {
            'best_score': best_score if optimize_params else None,
            'best_params': {
                'sigma_spatial': self.sigma_spatial,
                'sigma_color': self.sigma_color,
                'gaussian_sigma': self.gaussian_sigma,
                'compatibility_weight': self.compatibility_weight
            },
            'num_samples': len(images)
        }
    
    def _compute_iou(self, pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
        """Compute Intersection over Union (IoU) score."""
        intersection = np.logical_and(pred_mask == gt_mask, gt_mask != 0).sum()
        union = np.logical_or(pred_mask != 0, gt_mask != 0).sum()
        
        if union == 0:
            return 1.0  # Both masks are empty
        
        return intersection / union
    
    def predict(self, image: np.ndarray, segmentation_logits: np.ndarray) -> np.ndarray:
        """
        Generate refined segmentation mask (alias for predict_segmentation).
        
        Args:
            image: Input RGB image of shape (height, width, 3)
            segmentation_logits: Raw segmentation logits of shape (height, width, num_classes)
            
        Returns:
            Refined segmentation mask of shape (height, width) with class indices
        """
        if not self._is_fitted:
            print("Warning: CRF has not been fitted yet. Using default parameters.")
        
        return self.predict_segmentation(image, segmentation_logits)
    
    def predict_proba(self, image: np.ndarray, segmentation_logits: np.ndarray) -> np.ndarray:
        """
        Generate refined segmentation probabilities.
        
        Args:
            image: Input RGB image of shape (height, width, 3)
            segmentation_logits: Raw segmentation logits of shape (height, width, num_classes)
            
        Returns:
            Refined segmentation probabilities of shape (height, width, num_classes)
        """
        if not self._is_fitted:
            print("Warning: CRF has not been fitted yet. Using default parameters.")
        
        return self.refine_segmentation(image, segmentation_logits)
    
    def process(self, image: np.ndarray, segmentation_logits: np.ndarray,
                return_probabilities: bool = True) -> Dict[str, Any]:
        """
        Process segmentation data and return comprehensive results.
        
        Args:
            image: Input RGB image of shape (height, width, 3)
            segmentation_logits: Raw segmentation logits of shape (height, width, num_classes)
            return_probabilities: Whether to include probability maps in output
            
        Returns:
            Dictionary containing processing results
        """
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected RGB image of shape (H, W, 3), got {image.shape}")
        
        if len(segmentation_logits.shape) != 3:
            raise ValueError(f"Expected logits of shape (H, W, C), got {segmentation_logits.shape}")
        
        # Get refined segmentation
        refined_mask = self.predict_segmentation(image, segmentation_logits)
        
        # Compute initial segmentation for comparison
        initial_probs = np.exp(segmentation_logits - np.max(segmentation_logits, axis=2, keepdims=True))
        initial_probs = initial_probs / (np.sum(initial_probs, axis=2, keepdims=True) + 1e-8)
        initial_mask = np.argmax(initial_probs, axis=2)
        
        # Build result dictionary
        results = {
            'refined_mask': refined_mask.tolist(),
            'initial_mask': initial_mask.tolist(),
            'image_shape': image.shape,
            'num_classes': segmentation_logits.shape[2],
            'crf_params': {
                'sigma_spatial': self.sigma_spatial,
                'sigma_color': self.sigma_color,
                'gaussian_sigma': self.gaussian_sigma,
                'compatibility_weight': self.compatibility_weight
            },
            'is_fitted': self._is_fitted,
            'use_fast_filters': self.use_fast_filters
        }
        
        if return_probabilities:
            refined_probs = self.refine_segmentation(image, segmentation_logits)
            results['refined_probabilities'] = refined_probs.tolist()
            results['initial_probabilities'] = initial_probs.tolist()
        
        # Compute some statistics
        num_changed_pixels = np.sum(refined_mask != initial_mask)
        total_pixels = refined_mask.size
        change_percentage = 100.0 * num_changed_pixels / total_pixels
        
        results['refinement_stats'] = {
            'pixels_changed': int(num_changed_pixels),
            'total_pixels': int(total_pixels),
            'change_percentage': float(change_percentage)
        }
        
        return results


def benchmark_crf_performance():
    """Benchmark the performance difference between original and fast CRFNet."""
    import time
    
    # Create test data
    height, width = 256, 256
    image = np.random.rand(height, width, 3)
    logits = np.random.randn(height, width, 21)
    
    print("Benchmarking CRFNet implementations...")
    
    # Test original implementation
    try:
        from src.crfnet.core import CRFNet
        original_crf = CRFNet()
        
        start_time = time.time()
        original_result = original_crf.refine_segmentation(image, logits)
        original_time = time.time() - start_time
        print(f"Original CRFNet: {original_time:.3f} seconds")
    except Exception as e:
        print(f"Original CRFNet: ERROR - {e}")
    
    # Test fast implementation
    try:
        fast_crf = FastCRFNet(use_fast_filters=True)
        
        start_time = time.time()
        fast_result = fast_crf.refine_segmentation(image, logits)
        fast_time = time.time() - start_time
        print(f"Fast CRFNet: {fast_time:.3f} seconds")
        
        # Check if results are similar
        if 'original_result' in locals():
            diff = np.mean(np.abs(original_result - fast_result))
            print(f"Mean difference between implementations: {diff:.6f}")
        
    except Exception as e:
        print(f"Fast CRFNet: ERROR - {e}")


if __name__ == "__main__":
    benchmark_crf_performance() 