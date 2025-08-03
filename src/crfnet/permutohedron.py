import numpy as np
from functools import lru_cache

# class BilateralFiltering():
#     def __init__(self, sigma_spatial=1.0, sigma_color=0.1):
#         self.sigma_spatial = sigma_spatial
#         self.sigma_color = sigma_color

#     def preprocess(self, image):
#         C, H, W = image.shape
#         x = np.stack([np.arange(H)]*W, axis=1)
#         y = np.stack([np.arange(W)]*H, axis=0)
#         spatial_channels = np.stack((x, y), axis=0)
#         color_channels = image
#         position_vectors = np.concatenate((spatial_channels/self.sigma_spatial, color_channels/self.sigma_color), axis=0)
#         #lift the position vectors to d + 1 dimension
#         extra_channel = -1*np.sum(position_vectors, axis=0)
#         lifted_position_vectors = np.concatenate((position_vectors, extra_channel), axis=0)
#         return lifted_position_vectors.reshape((C+3, H * W))

#     def project(self, position_vector):
#         d = position_vector.shape[0]

#         @lru_cache(maxsize=None)
#         def compute(i):
#             alpha = np.sqrt((i + 1)/(i + 2))
#             if i == d - 1:
#                 return -alpha * position_vector[d - 1]
#             elif i == 0:
#                 return position_vector[0] / alpha + compute(1)
#             else:
#                 return -alpha * position_vector[i - 1] + position_vector[i] / alpha + compute(i + 1)

#         # Build the output vector
#         z = np.array([compute(i) for i in range(d)])*np.sqrt(2*(d + 1)/3)
#         return z
    
#     def splat(self, image):
#         lifted_position_vectors = self.preprocess(image)
#         lattice = np.array([self.project(lifted_position_vectors[:, i]) for i in range(lifted_position_vectors.shape[1])])

#         def compute_barycentric_weights(lattice_point):
#             d = lattice.shape[0] 
#             baryocentric_weights = []
#             baryocentric_weights.append(0)
#             for i in range(1,d + 1):
#                 baryocentric_weights.append((lattice_point[d - i] - lattice_point[d - i + 1])/(d + 1))
#             baryocentric_weights[0] = 1 - sum(baryocentric_weights)
#             return baryocentric_weights
        
#         def compute_barycentric_coords(lattice_point):
#             d = lattice.shape[0] - 1
#             baryocentric_coords = np.zeros((d + 1, d + 1))
#             l0 = np.max((lattice_point//(d + 1))**(d + 1))
#             baryocentric_coords[0,:] = l0
#             for i in range(1, d + 1):
#                 l = lattice_point % (d + 1)
#                 baryocentric_coords[i, :] = l
#                 lattice_point = l0


            
#             pass
        
#         return lattice
    
#     def blur(self):
#         pass

#     def slice(self):
#         pass

#     def apply(self, image):
#         # Placeholder for bilateral filtering logic
#         # This should implement the actual bilateral filtering algorithm
#         pass

import numpy as np
from functools import lru_cache
from scipy.spatial import cKDTree
from math import erf, sqrt, exp, floor

def cdf_approx(x):
    # Approximate the CDF of a standard normal distribution
    return 0.5 * (1 + erf(x / sqrt(2)))

def urand():
    return np.random.rand()

class Result:
    def __init__(self, node, guas_weight, weight):
        self.node = node
        self.guas_weight = guas_weight
        self.weight = weight

class GaussianKDTreeNode:
    def __init__(self, indices, depth, feature_vectors, leaf_size=10):
        self.indices = indices
        self.depth = depth
        self.left = None
        self.right = None
        self.is_leaf = False
        self.position = None
        self.d = None
        self.min = None
        self.max = None
        self.cut = None

        if len(indices) <= leaf_size:
            self.is_leaf = True
            self.position = np.mean(feature_vectors[indices], axis=0)
        else:
            self.d = depth % feature_vectors.shape[1]
            sorted_idx = indices[np.argsort(feature_vectors[indices, self.d])]
            mid = len(sorted_idx) // 2
            self.cut = feature_vectors[sorted_idx[mid], self.d]
            self.min = feature_vectors[sorted_idx[0], self.d]
            self.max = feature_vectors[sorted_idx[-1], self.d]
            self.left = GaussianKDTreeNode(sorted_idx[:mid], depth+1, feature_vectors, leaf_size)
            self.right = GaussianKDTreeNode(sorted_idx[mid:], depth+1, feature_vectors, leaf_size)

    def query(self, q, sigma, samples, results, p=1.0):
        if self.is_leaf:
            distance = np.linalg.norm(q - self.position)
            correct_p = exp(-distance**2 / (2 * sigma**2))
            results.append(Result(self, correct_p, samples * correct_p / p))
            return

        cdf_min = cdf_approx((self.min - q[self.d]) / sigma)
        cdf_max = cdf_approx((self.max - q[self.d]) / sigma)
        cdf_cut = cdf_approx((self.cut - q[self.d]) / sigma)
        p_left = (cdf_cut - cdf_min) / (cdf_max - cdf_min + 1e-12)
        expected_left = p_left * samples
        samples_left = int(floor(expected_left))
        samples_right = int(floor(samples - expected_left))
        if samples_left + samples_right < samples:
            if urand() < expected_left - samples_left:
                samples_left += 1
            else:
                samples_right += 1
        if samples_left > 0:
            self.left.query(q, sigma, samples_left, results, p * p_left)
        if samples_right > 0:
            self.right.query(q, sigma, samples_right, results, p * (1 - p_left))

# Example usage in BilateralFiltering:
class BilateralFiltering():
    def __init__(self, sigma_spatial=1.0, sigma_color=0.1):
        self.sigma_spatial = sigma_spatial
        self.sigma_color = sigma_color
        self.feature_vectors = self.preprocess(image)
        self.root = self.build_gaussian_kdtree(self.feature_vectors)

    def preprocess(self, image):
        C, H, W = image.shape
        x = np.stack([np.arange(H)]*W, axis=1)
        y = np.stack([np.arange(W)]*H, axis=0)
        spatial_channels = np.stack((x, y), axis=0)
        color_channels = image
        position_vectors = np.concatenate((spatial_channels/self.sigma_spatial, color_channels/self.sigma_color), axis=0)
        return position_vectors.reshape(-1,C+2)

    def build_gaussian_kdtree(self, feature_vectors,leaf_size=10):
        indices = np.arange(feature_vectors.shape[0])
        return GaussianKDTreeNode(indices, 0, feature_vectors, leaf_size)

    def splat(self, query_idx, sigma, samples):
        """ Splat (accumulate) pixel values onto the KD-tree lattice points.
        Args:
            image: Input image (C, H, W)
            query_idx: Index of the pixel to query
            sigma: Standard deviation for Gaussian kernel
            samples: Number of samples to take
        Returns:
            List of Result objects containing node and weight  
        """
        q = feature_vectors[query_idx]
        results = []
        self.root.query(q, sigma, samples, results)
        return results
    
    def blur(self, weights):
        """
        Apply the blur operation using the accumulated weights.
        Args:
            weights: List of Result objects containing node and weight
        Returns:
            Blurred weights
        """
        blurred_weights = weights.copy()
        for i in range(len(weights)):
            node = weights[i].node
            weight = weights[i].weight
            for j in range(len(weights)):
                other_node = weights[j].node
                if i != j:
                    blurred_weights[i].weight = 0
                    blurred_weights[i].weight += weight * exp(-(np.linalg.norm(node.position - other_node.position))**2 / (2 * sigma**2))
        return blurred_weights
                    
    def slice(self, query_idx, sigma, samples):
        """
        Slice the image at a specific pixel index and apply bilateral filtering.
        Args:
            image: Input image (C, H, W)
            query_idx: Index of the pixel to slice
            sigma: Standard deviation for Gaussian kernel
            samples: Number of samples to take
        Returns:
            Blurred pixel value at the query index
        """
        weights = self.splat(query_idx, sigma, samples)
        blurred_weights = self.blur(weights)
        final_values = np.zeros_like((1, image.shape[1] + 2))
        for result in blurred_weights:
            final_values += result.node.position * result.weight
        return final_values


# class BilateralFiltering():
#     def __init__(self, sigma_spatial=1.0, sigma_color=0.1):
#         self.sigma_spatial = sigma_spatial
#         self.sigma_color = sigma_color

#     def build_gaussian_kdtree(self,image):
#         H, W, C = image.shape
#         x, y = np.meshgrid(np.arange(W), np.arange(H))
#         features = np.concatenate([
#             (x[..., None] / sigma_spatial),
#             (y[..., None] / sigma_spatial),
#             (image / sigma_color)
#         ], axis=2)
#         feature_vectors = features.reshape(-1, 2 + C)
#         tree = cKDTree(feature_vectors)
#         return tree, feature_vectors 
    
#     def splat(self, image, values=None):
#         """
#         Splat (accumulate) pixel values onto the KD-tree lattice points.
#         Args:
#             image: Input image (H, W, C)
#             values: Optional, values to splat (H, W, ...) (default: image itself)
#         Returns:
#             lattice_values: dict mapping lattice point index to accumulated value
#             lattice_weights: dict mapping lattice point index to count/weight
#         """
#         tree, feature_vectors = self.build_gaussian_kdtree(image)
#         N = feature_vectors.shape[0]
#         if values is None:
#             values = image.reshape(-1, image.shape[2])  # (N, C)
#         else:
#             values = values.reshape(N, -1)

#         # Find the nearest lattice point for each pixel
#         _, idxs = tree.query(feature_vectors, k=1)
#         lattice_values = {}
#         lattice_weights = {}

#         for i, idx in enumerate(idxs):
#             idx = int(idx)
#             if idx not in lattice_values:
#                 lattice_values[idx] = np.zeros_like(values[i])
#                 lattice_weights[idx] = 0
#             lattice_values[idx] += values[i]
#             lattice_weights[idx] += 1

#         return lattice_values, lattice_weights
    
#     def blur(self):
#         pass

#     def slice(self):
#         pass

#     def apply(self, image):
#         # Placeholder for bilateral filtering logic
#         # This should implement the actual bilateral filtering algorithm
#         pass

import numpy as np
# from functools import lru_cache
from math import erf, sqrt, exp, floor
from tqdm import tqdm
import typing
from concurrent.futures import ThreadPoolExecutor


def cdf_approx(x : float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def urand() -> float:
    return np.random.rand()


class GaussianKDTreeNode:
    def __init__(self, indices : np.ndarray, depth : int, feature_vectors : np.ndarray, leaf_size : int = 10, node_index : int = 1):
        self.indices = indices
        self.depth = depth
        self.left = None
        self.right = None
        self.is_leaf = False
        self.position = None
        self.d = None
        self.min = None
        self.max = None
        self.cut = None
        self.idx = node_index

        if len(indices) <= leaf_size:
            self.is_leaf = True
            self.position = np.mean(feature_vectors[indices], axis=0)
        else:
            self.d = depth % feature_vectors.shape[1]
            sorted_idx = indices[np.argsort(feature_vectors[indices, self.d])]
            mid = len(sorted_idx) // 2
            self.cut = feature_vectors[sorted_idx[mid], self.d]
            self.min = feature_vectors[sorted_idx[0], self.d]
            self.max = feature_vectors[sorted_idx[-1], self.d]
            self.left = GaussianKDTreeNode(sorted_idx[:mid], depth+1, feature_vectors, leaf_size, node_index + 1)
            self.right = GaussianKDTreeNode(sorted_idx[mid:], depth+1, feature_vectors, leaf_size, node_index + 2)

    def query(self, q : np.ndarray, sigma : float, samples : int, p : float = 1.0) -> list:
        results = []

        if self.is_leaf:
            distance = np.linalg.norm(q - self.position)
            correct_p = np.exp(-distance**2 / (2 * sigma**2))
            results.append(Result(self, self.idx, samples * correct_p / p))
            return results

        cdf_min = cdf_approx((self.min - q[self.d]) / sigma)
        cdf_max = cdf_approx((self.max - q[self.d]) / sigma)
        cdf_cut = cdf_approx((self.cut - q[self.d]) / sigma)
        p_left = (cdf_cut - cdf_min) / (cdf_max - cdf_min + 1e-12)
        expected_left = p_left * samples
        samples_left = int(floor(expected_left))
        samples_right = int(floor(samples - expected_left))
        if samples_left + samples_right < samples:
            if urand() < expected_left - samples_left:
                samples_left += 1
            else:
                samples_right += 1
        if samples_left > 0:
            if self.left is None:
                raise ValueError("Left child is None but samples_left > 0")
            results.extend(self.left.query(q, sigma, samples_left, p * p_left))
        if samples_right > 0:
            if self.right is None:
                raise ValueError("Right child is None but samples_right > 0")
            results.extend(self.right.query(q, sigma, samples_right, p * (1 - p_left)))

        return results

    # def query(self, q: np.ndarray, sigma: float) -> list:
    #     """
    #     Query the KD-tree to compute Gaussian-weighted contributions for all leaf nodes.

    #     Args:
    #         q (np.ndarray): Query point in feature space.
    #         sigma (float): Standard deviation for Gaussian kernel.

    #     Returns:
    #         list: List of Result objects containing leaf nodes and their Gaussian weights.
    #     """
    #     results = []

    #     if self.is_leaf:
    #         # Compute Gaussian weight for the leaf node
    #         distance = np.linalg.norm(q - self.position)
    #         gaussian_weight = np.exp(-distance**2 / (2 * sigma**2))
    #         results.append(Result(self, self.idx, gaussian_weight))
    #         return results

    #     # Recursively query left and right subtrees
    #     if self.left is not None:
    #         results.extend(self.left.query(q, sigma))
    #     if self.right is not None:
    #         results.extend(self.right.query(q, sigma))

    #     return results

    # def query(self, q : np.ndarray, sigma : float, samples : int, p : float = 1.0) -> list:
    #     if self.is_leaf:
    #         distance = np.linalg.norm(q - self.position)
    #         weighted_value = exp(-distance**2 / (2 * sigma**2))*q
    #         self.value += weighted_value

    #     if q[self.d] < self.cut:
    #         if self.left is None:
    #             raise ValueError("Left child is None but samples_left > 0")
    #         return self.left.query(q, sigma, samples, p)
    #     else:
    #         if self.right is None:
    #             raise ValueError("Right child is None but samples_right > 0")
    #         return self.right.query(q, sigma, samples, p)


class Result:
    def __init__(self, node : GaussianKDTreeNode, idx : int , weight : float):
        self.idx = idx
        self.node = node
        self.weight = weight


# Example usage in BilateralFiltering:
class BilateralFiltering:
    def __init__(self,
                 sigma_spatial : float = 1.0,
                 sigma_color : float = 0.1,
                 sigma_s : float = sqrt(1/11),
                 sigma_b : float = sqrt(3/11),
                 samples : int = 32,
                 leaf_size : int = 10):
        """ Initialize the Bilateral Filtering with spatial and color sigmas."""
        self.sigma_spatial = sigma_spatial
        self.sigma_color = sigma_color
        self.sigma_s = sigma_s
        self.sigma_b = sigma_b
        self.samples = samples
        self.leaf_size = leaf_size

    def preprocess(self, image : np.ndarray) -> np.ndarray:
        """ Preprocess the image to create feature vectors."""
        if len(image.shape) != 3:
            raise ValueError("Image must be a 3D array (C, H, W)")
        H, W, C = image.shape
        x, y = np.meshgrid(np.arange(W), np.arange(H))
        position_vectors = np.zeros((H, W, 5))
        position_vectors[..., 0] = x / self.sigma_spatial
        position_vectors[..., 1] = y / self.sigma_spatial
        position_vectors[..., 2:] = image / self.sigma_color
        return position_vectors.reshape(-1 , C+2)

    def build_gaussian_kdtree(self, feature_vectors : np.ndarray, leaf_size : int = 100) -> GaussianKDTreeNode:
        indices = np.arange(feature_vectors.shape[0])
        return GaussianKDTreeNode(indices, 0, feature_vectors, leaf_size)

    def splat(self, query: np.ndarray, tree: GaussianKDTreeNode, sigma : float, samples : float = 32) -> typing.Tuple[np.ndarray, np.ndarray]:
        """
        Splat a single query point onto the tree nodes.
        Returns:
            node_positions: positions of the leaf nodes
            node_values: accumulated values per node
        """
        results = tree.query(query, self.sigma_s, self.samples)
        node_positions = np.array([leaf.node.position for leaf in results])
        node_weights = np.array([result.weight for result in results])
        node_values = node_weights[:, None] * query[None, :]
        return node_positions, node_values

    # def splat(self, feature_vectors: np.ndarray, tree: GaussianKDTreeNode, sigma : float) -> typing.Tuple[np.ndarray, np.ndarray]:
    #     """
    #     Splat all pixel values onto the tree nodes.
    #     Returns:
    #         node_values: accumulated values per node
    #         node_weights: accumulated weights per node
    #     """
    #     # Sample
    #     results = tree.query(feature_vectors[0], sigma)
    #     node_values = np.zeros((len(results), 5))
    #     for i, fv in tqdm(enumerate(feature_vectors)):
    #         results = tree.query(fv, sigma)
    #         indices = [result.idx for result in results]
    #         results = [results[i] for i in np.argsort(indices)]
    #         weights = np.array([result.weight for result in results])
    #         node_values += np.sum(fv[:, None] * weights[None, :], axis=-1)
    #     node_positions = np.array([leaf.node.position for leaf in results])
    #     return node_positions, node_values

    # def get_leaf_nodes(self, tree: GaussianKDTreeNode) -> list:
    #     """
    #     Get all leaf nodes from the KD-Tree.
    #     Args:
    #         tree (GaussianKDTreeNode): The root of the KD-Tree.
    #     Returns:
    #         list: List of leaf nodes.
    #     """
    #     if tree.is_leaf:
    #         return [tree]
    #     leaves = []
    #     if tree.left is not None:
    #         leaves.extend(self.get_leaf_nodes(tree.left))
    #     if tree.right is not None:
    #         leaves.extend(self.get_leaf_nodes(tree.right))
    #     return leaves

    def blur(self, node_positions: np.ndarray, node_values: np.ndarray, sigma: float) -> np.ndarray:
        """
        Apply Gaussian blur to the values in the leaf nodes.

        Args:
            node_positions (np.ndarray): Positions of the leaf nodes (num_nodes, feature_dim).
            node_values (np.ndarray): Values accumulated at the leaf nodes (num_nodes, value_dim).
            sigma (float): Standard deviation for the Gaussian kernel.

        Returns:
            np.ndarray: Blurred values at the leaf nodes (num_nodes, value_dim).
        """
        num_nodes = node_positions.shape[0]
        blurred_values = np.zeros_like(node_values)

        # Compute Gaussian blur for each node
        for i in range(num_nodes):
            # Compute the Gaussian weight based on the distance between nodes
            distances = np.linalg.norm(node_positions[i] - node_positions, axis=1)
            weights = np.exp(-distances**2 / (2 * sigma**2))
            # Accumulate the weighted values
            blurred_values[i] = weights[None, :] @ node_values

        return blurred_values

    def slice(self, query: np.ndarray, blurred_values: np.ndarray, node_positions: np.ndarray, sigma: float) -> np.ndarray:
        """
        Slice the image at a specific query point and interpolate the blurred values.

        Args:
            query (np.ndarray): Query point in feature space (1D array).
            blurred_values (np.ndarray): Blurred values at the leaf nodes (num_nodes, value_dim).
            node_positions (np.ndarray): Positions of the leaf nodes (num_nodes, feature_dim).
            sigma (float): Standard deviation for Gaussian kernel.

        Returns:
            np.ndarray: Interpolated pixel value at the query point.
        """
        interpolated_value = np.zeros_like(blurred_values[0])

        # Compute Gaussian weights for the query point relative to all node positions
        distances = np.linalg.norm(node_positions - query, axis=1)
        weights = np.exp(-distances**2 / (2 * sigma**2))

        # Normalize weights
        weights /= np.sum(weights)

        # Compute the interpolated value as the weighted sum of blurred values
        interpolated_value = np.sum(weights[:, None] * blurred_values, axis=0)

        return np.asarray(interpolated_value)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        Call the BilateralFiltering instance to apply filtering.

        Args:
            image (np.ndarray): Input image.

        Returns:
            np.ndarray: Filtered image.
        """
        self.feature_vectors = self.preprocess(image)
        self.root = self.build_gaussian_kdtree(self.feature_vectors)
        filtered_values = np.zeros_like(self.feature_vectors, dtype=self.feature_vectors.dtype)

        def process_feature_vector(i : int, fv : np.ndarray) -> typing.Tuple[int, np.ndarray]:
            node_positions, node_values = self.splat(fv, self.root, self.sigma_s, self.samples)
            blurred_values = self.blur(node_positions, node_values, self.sigma_b)
            return i, self.slice(fv, blurred_values, node_positions, self.sigma_s)

        with ThreadPoolExecutor() as executor:
            futures = [executor.submit(process_feature_vector, i, fv) for i, fv in enumerate(self.feature_vectors)]
            for future in tqdm(futures, desc="Filtering", total=len(futures)):
                i, result = future.result()
                filtered_values[i] = result

        filtered_image = filtered_values[:, 2:].reshape(image.shape)
        return filtered_image.astype(image.dtype)
