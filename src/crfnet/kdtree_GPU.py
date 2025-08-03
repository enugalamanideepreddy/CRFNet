import cupy as cp  # type: ignore
import numpy as np
# from functools import lru_cache  # type: ignore
from math import erf, sqrt, floor
from tqdm import tqdm  # type: ignore
import typing


# GPU versions of helpers
def cdf_approx_gpu(x: float) -> float:
    return 0.5 * (1 + erf(x / cp.sqrt(2)))


def urand_gpu() -> float:
    return float(cp.random.rand().item())


class GaussianKDTreeNodeGPU:
    def __init__(self, indices: np.ndarray, depth: int, feature_vectors: cp.ndarray, values: cp.ndarray, leaf_size: int = 10, node_index: int = 1):
        self.indices = cp.array(indices)
        self.depth = depth
        self.left = None
        self.right = None
        self.is_leaf = False
        self.position = None
        self.mean_value = None
        self.d = None
        self.min = None
        self.max = None
        self.cut = None

        if len(indices) <= leaf_size:
            self.is_leaf = True
            self.position = cp.mean(feature_vectors[self.indices], axis=0)
            self.mean_value = cp.mean(values[self.indices], axis=0)
        else:
            self.d = depth % feature_vectors.shape[1]
            sorted_idx = self.indices[cp.argsort(feature_vectors[self.indices, self.d])]
            mid = len(sorted_idx) // 2
            self.cut = feature_vectors[sorted_idx[mid], self.d]
            self.min = feature_vectors[sorted_idx[0], self.d]
            self.max = feature_vectors[sorted_idx[-1], self.d]
            self.left = GaussianKDTreeNodeGPU(sorted_idx[:mid].get(), depth+1, feature_vectors, values, leaf_size, node_index + 1)
            self.right = GaussianKDTreeNodeGPU(sorted_idx[mid:].get(), depth+1, feature_vectors, values, leaf_size, node_index + 2)

    def query(self, q: cp.ndarray, sigma: float, samples: int, p: float = 1.0, min_samples: int = 4) -> list:
        results = []

        if self.is_leaf:
            distance = cp.linalg.norm(q - self.position)
            correct_p = cp.exp(-distance**2 / (2 * sigma**2))
            results.append(Result(self, samples * correct_p / p))
            return results

        cdf_min = cdf_approx_gpu((self.min - q[self.d]) / sigma)
        cdf_max = cdf_approx_gpu((self.max - q[self.d]) / sigma)
        cdf_cut = cdf_approx_gpu((self.cut - q[self.d]) / sigma)
        p_left = (cdf_cut - cdf_min) / (cdf_max - cdf_min + 1e-12)
        expected_left = p_left * samples
        samples_left = int(floor(expected_left))
        samples_right = int(floor(samples - expected_left))
        if samples_left + samples_right < samples:
            if urand_gpu() < expected_left - samples_left:
                samples_left += 1
            else:
                samples_right += 1

        total_allocated = samples_left + samples_right
        if total_allocated < min_samples:
            extra = min_samples - total_allocated
            for _ in range(extra):
                if urand_gpu() < p_left:
                    samples_left += 1
                else:
                    samples_right += 1

        if samples_left > 0:
            if self.left is None:
                raise ValueError("Left child is None but samples_left > 0")
            results.extend(self.left.query(q, sigma, samples_left, p * p_left, min_samples))
        if samples_right > 0:
            if self.right is None:
                raise ValueError("Right child is None but samples_right > 0")
            results.extend(self.right.query(q, sigma, samples_right, p * (1 - p_left), min_samples))

        return results


class Result:
    def __init__(self, node: GaussianKDTreeNodeGPU, weight: float):
        self.node = node
        self.weight = weight


class BilateralFilteringGPU:
    def __init__(self,
                 sigma_spatial : float = 1.0,
                 sigma_color : float = 0.1,
                 sigma_b : float = 0.0,
                 samples : int = 32,
                 leaf_size : int = 10,
                 fallback_mode : str = 'nearest',
                 min_samples: int = 4):
        self.sigma_spatial = sigma_spatial
        self.sigma_color = sigma_color
        self.sigma_b = sigma_b
        self.sigma_s = sqrt(1 - sigma_b**2)/2
        self.samples = samples
        self.leaf_size = leaf_size
        self.use_fallback = fallback_mode
        self.min_samples = min_samples

    def preprocess(self, image : np.ndarray, mode : str) -> cp.ndarray:
        image_gpu = cp.array(image)
        if len(image.shape) != 3:
            raise ValueError("Image must be a 3D array (H, W, C)")
        H, W, C = image.shape
        x, y = cp.meshgrid(cp.arange(W), cp.arange(H))
        if mode == 'Bilateral':
            position_vectors = cp.zeros((H, W, C+2))
            position_vectors[..., 0] = x / self.sigma_spatial
            position_vectors[..., 1] = y / self.sigma_spatial
            position_vectors[..., 2:] = image_gpu / self.sigma_color
            return position_vectors.reshape(-1, C+2)
        elif mode == 'Spatial':
            position_vectors = cp.zeros((H, W, 2))
            position_vectors[..., 0] = x / self.sigma_spatial
            position_vectors[..., 1] = y / self.sigma_spatial
            return position_vectors.reshape(-1, 2)
        else:
            raise ValueError(f"Unknown mode '{mode}'.")

    def build_gaussian_kdtree(self, feature_vectors: cp.ndarray, values: cp.ndarray, leaf_size: int = 10) -> GaussianKDTreeNodeGPU:
        indices = np.arange(feature_vectors.shape[0])
        return GaussianKDTreeNodeGPU(indices, 0, feature_vectors, values, leaf_size)

    def splat(self, query: cp.ndarray, tree: GaussianKDTreeNodeGPU, sigma: float, samples: int = 32) -> typing.Tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        results = tree.query(query, sigma, samples, min_samples=self.min_samples)
        if not results:
            return cp.empty((0, query.size)), cp.empty((0, self.mean_value.size)), cp.empty(0)
        node_positions = cp.array([res.node.position for res in results])
        node_mean_values = cp.array([res.node.mean_value for res in results])
        node_weights = cp.array([res.weight for res in results])
        total_weight = cp.sum(node_weights)
        if total_weight > 0:
            node_weights /= total_weight
        node_values = node_weights[:, None] * node_mean_values
        return node_positions, node_values, node_weights

    def blur(self, node_positions: cp.ndarray, node_values: cp.ndarray, node_weights: cp.ndarray, sigma: float) -> typing.Tuple[cp.ndarray, cp.ndarray]:
        if len(node_positions) == 0:
            return cp.empty_like(node_values), cp.empty_like(node_weights)
        distances = cp.linalg.norm(node_positions[:, None, :] - node_positions[None, :, :], axis=2)
        blur_weights = cp.exp(-distances**2 / (2 * sigma**2))
        blurred_values = blur_weights @ node_values
        blurred_weights = blur_weights @ node_weights
        blurred_weights = cp.maximum(blurred_weights, 1e-8)
        normalized_values = blurred_values / blurred_weights[:, None]
        return normalized_values, blurred_weights

    def slice(self, query: cp.ndarray, blurred_values: cp.ndarray, blurred_weights: cp.ndarray, node_positions: cp.ndarray, sigma: float, original_value: cp.ndarray) -> cp.ndarray:
        if len(node_positions) == 0:
            return original_value if self.use_fallback == 'original' else cp.zeros_like(original_value)
        distances = cp.linalg.norm(query[None, :] - node_positions, axis=1)
        weights = cp.exp(-distances**2 / (2 * sigma**2))
        sliced_value = cp.sum((weights * blurred_weights)[:, None] * blurred_values, axis=0)
        sliced_weight = cp.sum(weights * blurred_weights)
        if sliced_weight > 1e-4:
            return sliced_value / sliced_weight
        else:
            if self.use_fallback == 'nearest':
                nearest_idx = cp.argmin(distances)
                return blurred_values[nearest_idx]
            elif self.use_fallback == 'original':
                return original_value
            else:
                return cp.zeros_like(original_value)

    def __call__(self, image: np.ndarray, values: np.ndarray, mode : typing.Literal["Spatial", "Bilateral"]) -> np.ndarray:
        self.feature_vectors = self.preprocess(image, mode)
        self.values = cp.array(values.reshape(-1, values.shape[-1]))
        self.root = self.build_gaussian_kdtree(self.feature_vectors, self.values, self.leaf_size)
        filtered_values = cp.zeros_like(self.values)

        # Batch process all feature vectors at once
        # For each feature vector, perform splat, blur, and slice in a vectorized way
        # Note: This assumes splat, blur, and slice can be vectorized. If not, this is a template for further optimization.
        for i in tqdm(range(self.feature_vectors.shape[0])):
            fv = self.feature_vectors[i]
            original_v = self.values[i]
            node_positions, node_values, node_weights = self.splat(fv, self.root, self.sigma_s, self.samples)
            blurred_values, blurred_weights = self.blur(node_positions, node_values, node_weights, self.sigma_b)
            filtered_values[i] = self.slice(fv, blurred_values, blurred_weights, node_positions, self.sigma_s, original_v)

        filtered_image = filtered_values.reshape(values.shape).get()
        return filtered_image
