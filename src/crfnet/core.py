"""Core functionality for CRFNet."""

from typing import Any, Dict, List
import numpy as np
from src.crfnet.kdtree import Filtering
from skopt import gp_minimize
from skopt.space import Real


class CRFNet:
    """
    CRFNet - Conditional Random Field enhancement for segmentation models.

    Applies CRF post-processing to improve segmentation boundaries and spatial consistency.
    Uses dense CRF formulation for pixel-level refinement of segmentation masks.
    """
    def __init__(self,
                 sigma_spatial: float = 0.1,
                 sigma_color: float = 0.01,
                 gaussian_sigma: float = 0.01,
                 compatibility_weight: float = 10.0,
                 num_iterations: int = 10) -> None:
        """
        Initialize the CRFNet model for segmentation enhancement.

        Args:
            sigma_spatial: Standard deviation for spatial component of bilateral kernel
            sigma_color: Standard deviation for color component of bilateral kernel
            gaussian_sigma: Standard deviation for Gaussian smoothness kernel
            compatibility_weight: Weight for label compatibility function
            num_iterations: Number of mean-field inference iterations
        """
        self.sigma_spatial = sigma_spatial
        self.sigma_color = sigma_color
        self.gaussian_sigma = gaussian_sigma
        self.compatibility_weight = compatibility_weight
        self.num_iterations = num_iterations
        self._is_fitted = False

    def _compute_bilateral_kernel(self, image: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """
        Compute bilateral kernel weights based on spatial and color similarity.

        Args:
            image: Input RGB image of shape (height, width, 3)
            probs: Probabilities of shape (height, width, num_classes)

        Returns:
            Bilateral kernel
        """
        # Create coordinate grids
        filter = Filtering(sigma_spatial=self.sigma_spatial, sigma_color=self.sigma_color)
        return filter(image, probs, mode='Bilateral')

    def _compute_gaussian_kernel(self, image: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """
        Compute Gaussian smoothness kernel based on spatial proximity.

        Args:
            image: Input RGB image of shape (height, width, 3)
            probs: Probabilities of shape (height, width, num_classes)

        Returns:
            Gaussian kernel
        """
        filter = Filtering(sigma_spatial=self.sigma_spatial, sigma_color=self.sigma_color)
        return filter(image, probs, mode='Spatial')

    def _compute_compatibility_kernel(self, probs: np.ndarray) -> np.ndarray:
        """
        Compute compatibility kernel based on label compatibility function.
        """
        preds = np.argsort(probs, axis=-1)[:, :, :-1]
        kernel = np.zeros_like(probs)
        kernel[preds] = self.compatibility_weight
        return kernel

    def _mean_field_iteration(self, image: np.ndarray, unary_probs: np.ndarray, kernel_weights: np.ndarray) -> np.ndarray:
        """
        Perform one iteration of mean-field inference.

        Args:
            unary_probs: Unary probabilities of shape (num_pixels, num_classes)
            bilateral_weights: Bilateral kernel weights
            gaussian_weights: Gaussian kernel weights

        Returns:
            Updated probabilities after one mean-field iteration
        """
        # Message passing
        bilateral_msg = self._compute_bilateral_kernel(image, unary_probs) - unary_probs
        gaussian_msg = self._compute_gaussian_kernel(image, unary_probs) - unary_probs

        # Combine messages with compatibility function (Potts model)
        total_msg = kernel_weights[0] * bilateral_msg + kernel_weights[1] * gaussian_msg

        # Apply compatibility (subtract own class to implement Potts model)
        total_energy = -unary_probs - self._compute_compatibility_kernel(unary_probs)*total_msg

        # Convert back to probabilities with softmax
        exp_energy = np.exp(total_energy)
        updated_probs = exp_energy / (np.sum(exp_energy, axis=-1, keepdims=True) + 1e-8)

        return updated_probs

    def refine_segmentation(self, image: np.ndarray, segmentation_logits: np.ndarray, kernel_weights: np.ndarray = np.array([1.0, 1.0])) -> np.ndarray:
        """
        Refine segmentation using CRF post-processing.

        Args:
            image: Input RGB image of shape (height, width, 3) with values in [0, 255]
            segmentation_logits: Raw segmentation logits of shape (height, width, num_classes)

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

        # Perform mean-field inference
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
                total_score = 0.0
                for img, seg_logits, gt_mask in zip(images, initial_segmentations, ground_truth_masks):
                    refined_mask = self.predict_segmentation(img, seg_logits)
                    score = self._compute_iou(refined_mask, gt_mask)
                    total_score += score
                return - (total_score / len(images))  # Minimize negative IoU

            search_space = [
                Real(0.0, 0.05, name='sigma_spatial'),
                Real(0.0, 1.0, name='sigma_color'),
                Real(0.0, 1.0, name='gaussian_sigma'),
                Real(1.0, 20.0, name='compatibility_weight')
            ]

            result = gp_minimize(objective, search_space, n_calls=20, random_state=42)
            best_params = result.x
            self.sigma_spatial, self.sigma_color, self.gaussian_sigma, self.compatibility_weight = best_params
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
        Generate refined segmentation mask (alias for predict_segmentation)-.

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
                'compatibility_weight': self.compatibility_weight,
                'num_iterations': self.num_iterations
            },
            'is_fitted': self._is_fitted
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

    def save_model(self, filepath: str) -> None:
        """
        Save CRF parameters to file.

        Args:
            filepath: Path to save the model
        """
        import pickle

        model_data = {
            'crf_params': {
                'sigma_spatial': self.sigma_spatial,
                'sigma_color': self.sigma_color,
                'gaussian_sigma': self.gaussian_sigma,
                'compatibility_weight': self.compatibility_weight,
                'num_iterations': self.num_iterations
            },
            'is_fitted': self._is_fitted,
            'version': '1.0.0'
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"CRF model saved to {filepath}")

    def load_model(self, filepath: str) -> None:
        """
        Load CRF parameters from file.

        Args:
            filepath: Path to load the model from
        """
        import pickle

        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        params = model_data['crf_params']
        self.sigma_spatial = params['sigma_spatial']
        self.sigma_color = params['sigma_color']
        self.gaussian_sigma = params['gaussian_sigma']
        self.compatibility_weight = params['compatibility_weight']
        self.num_iterations = params['num_iterations']
        self._is_fitted = model_data['is_fitted']

        print(f"CRF model loaded from {filepath}")
