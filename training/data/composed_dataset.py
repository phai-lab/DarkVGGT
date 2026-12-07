# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from abc import ABC

from hydra.utils import instantiate
import torch
import random
import numpy as np
from torch.utils.data import Dataset
from torch.utils.data import ConcatDataset
import bisect
from .augmentation import get_image_augmentation


class ComposedDataset(Dataset, ABC):
    """
    Composes multiple base datasets and applies common configurations.

    This dataset provides a flexible way to combine multiple base datasets while
    applying shared augmentations, track generation, and other processing steps.
    It handles image normalization, tensor conversion, and other preparations
    needed for training computer vision models with sequences of images.
    """
    def __init__(self, dataset_configs: dict, common_config: dict, dataset_weights=None, **kwargs):
        """
        Initializes the ComposedDataset.

        Args:
            dataset_configs (dict): List of Hydra configurations for base datasets.
            common_config (dict): Shared configurations (augs, tracks, mode, etc.).
            **kwargs: Additional arguments (unused).
        """
        # dataset_weights: sampling weight of each base dataset (see HomogeneousBatchSampler); a dataset with
        # weight 0 is not instantiated and keeps its slot as an empty placeholder
        if dataset_weights is None:
            dataset_weights = [1.0] * len(dataset_configs)
        if len(dataset_weights) != len(dataset_configs):
            raise ValueError(
                f"dataset_weights ({len(dataset_weights)}) must match dataset_configs ({len(dataset_configs)})"
            )
        self.dataset_weights = [float(weight) for weight in dataset_weights]

        base_dataset_list = []

        # Instantiate each base dataset with common configuration
        for baseset_dict, weight in zip(dataset_configs, self.dataset_weights):
            if weight > 0:
                baseset = instantiate(baseset_dict, common_conf=common_config)
            else:
                baseset = EmptyDataset()
            base_dataset_list.append(baseset)

        # Use custom concatenation class that supports tuple indexing
        self.base_dataset = TupleConcatDataset(base_dataset_list, common_config)
        self.sub_dataset_lengths = [len(dataset) for dataset in base_dataset_list]

        # --- Augmentation Settings ---
        # Controls whether to apply identical color jittering across all frames in a sequence
        self.cojitter = common_config.augs.cojitter
        # Probability of using shared jitter vs. frame-specific jitter
        self.cojitter_ratio = common_config.augs.cojitter_ratio
        # Initialize image augmentations (color jitter, grayscale, gaussian blur)
        self.image_aug = get_image_augmentation(
            color_jitter=common_config.augs.color_jitter,
            gray_scale=common_config.augs.gray_scale,
            gau_blur=common_config.augs.gau_blur,
        )

        self.common_config = common_config

        self.total_samples = len(self.base_dataset)

    def __len__(self):
        """Returns the total number of sequences in the dataset."""
        return self.total_samples

    @staticmethod
    def _apply_thermal_aug(thermal_images):
        """Random gain/offset (p=0.5) and gamma (p=0.5) jitter of thermal images [S, 3, H, W] in [0, 1]."""
        if random.random() < 0.5:
            a = random.uniform(0.7, 1.3)
            b = random.uniform(-0.1, 0.1)
            thermal_images = (thermal_images * a + b).clamp_(0.0, 1.0)

        if random.random() < 0.5:
            gamma = random.uniform(1.0 / 1.5, 1.5)
            thermal_images = thermal_images.clamp_(min=1e-6, max=1.0).pow_(gamma)
        return thermal_images

    def __getitem__(self, idx_tuple):
        """
        Retrieves a data sample (sequence) from the dataset.

        Loads raw data, converts to PyTorch tensors, applies augmentations,
        and prepares tracks if enabled.

        Args:
            idx_tuple (tuple): a tuple of (seq_idx, num_images, aspect_ratio)

        Returns:
            dict: A dictionary containing the sequence data (images, poses, tracks, etc.).
        """
        # Retrieve the raw data batch from the appropriate base dataset
        batch = self.base_dataset[idx_tuple]
        seq_name = batch["seq_name"]

        # --- Data Conversion and Preparation ---
        # Convert numpy arrays to tensors
        images = torch.from_numpy(np.stack(batch["images"]).astype(np.float32)).contiguous()
        # Normalize images from [0, 255] to [0, 1]
        images = images.permute(0,3,1,2).to(torch.get_default_dtype()).div(255)

        # Convert other data to tensors with appropriate types
        depths = torch.from_numpy(np.stack(batch["depths"]).astype(np.float32))
        extrinsics = torch.from_numpy(np.stack(batch["extrinsics"]).astype(np.float32))
        intrinsics = torch.from_numpy(np.stack(batch["intrinsics"]).astype(np.float32))
        cam_points = torch.from_numpy(np.stack(batch["cam_points"]).astype(np.float32))
        world_points = torch.from_numpy(np.stack(batch["world_points"]).astype(np.float32))
        point_masks = torch.from_numpy(np.stack(batch["point_masks"])) # Mask indicating valid depths / world points / cam points per frame
        ids = torch.from_numpy(batch["ids"])    # Frame indices sampled from the original sequence


        # --- Apply Color Augmentation (training mode only) ---
        if self.image_aug is not None:
            if self.cojitter and random.random() > self.cojitter_ratio:
                # Apply the same color jittering transformation to all frames
                images = self.image_aug(images)
            else:
                # Apply different color jittering to each frame individually
                for aug_img_idx in range(len(images)):
                    images[aug_img_idx] = self.image_aug(images[aug_img_idx])


        # --- Prepare Final Sample Dictionary ---
        sample = {
            "seq_name": seq_name,
            "ids": ids,
            "images": images,
            "depths": depths,
            "extrinsics": extrinsics,
            "intrinsics": intrinsics,
            "cam_points": cam_points,
            "world_points": world_points,
            "point_masks": point_masks,
        }

        # --- Thermal Data ---
        # Colorized thermal model input [S, 3, H, W] and single-band thermal image [S, 1, H, W] for L_edge
        thermal_images = torch.from_numpy(np.stack(batch["thermal_images"]).astype(np.float32)).contiguous()
        thermal_images = thermal_images.permute(0, 3, 1, 2).to(torch.get_default_dtype()).div(255)
        sample["thermal_images"] = self._apply_thermal_aug(thermal_images)

        thermal_raw = torch.from_numpy(np.stack(batch["thermal_raw"]).astype(np.float32)).contiguous()
        sample["thermal_raw"] = thermal_raw[:, None].to(torch.get_default_dtype()).div(255)

        for key in ("thermal_depths", "thermal_extrinsics", "thermal_intrinsics"):
            sample[key] = torch.from_numpy(np.stack(batch[key]).astype(np.float32))
        sample["Tr_T2RGB"] = torch.from_numpy(np.asarray(batch["Tr_T2RGB"], dtype=np.float32).copy())
        for key in ("thermal_cam_points", "thermal_world_points"):
            sample[key] = torch.from_numpy(np.stack(batch[key]).astype(np.float32))
        sample["thermal_point_masks"] = torch.from_numpy(np.stack(batch["thermal_point_masks"]))
        if "raw_point_masks" in batch:
            sample["raw_point_masks"] = torch.from_numpy(np.stack(batch["raw_point_masks"]))

        return sample


class EmptyDataset(Dataset):
    """Placeholder for a base dataset with sampling weight 0."""

    def __len__(self):
        return 0


class TupleConcatDataset(ConcatDataset):
    """
    A custom ConcatDataset that supports indexing with a tuple.

    Standard PyTorch ConcatDataset only accepts an integer index. This class extends
    that functionality to allow passing a tuple like (sample_idx, num_images, aspect_ratio),
    where the first element is used to determine which sample to fetch, and the full
    tuple is passed down to the selected dataset's __getitem__ method.

    It also supports an option to randomly sample across all datasets, ignoring the
    provided index. This is useful during training when shuffling the entire dataset
    might cause memory issues due to duplicating dictionaries. If doing this, you can
    set pytorch's dataloader shuffle to False.
    """
    def __init__(self, datasets, common_config):
        """
        Initialize the TupleConcatDataset.

        Args:
            datasets (iterable): An iterable of PyTorch Dataset objects to concatenate.
            common_config (dict): Common configuration dict, used to check for random sampling.
        """
        super().__init__(datasets)
        # If True, ignores the input index and samples randomly across all datasets
        # This provides an alternative to dataloader shuffling for large datasets
        self.inside_random = common_config.inside_random

    def __getitem__(self, idx):
        """
        Retrieves an item using either an integer index or a tuple index.

        Args:
            idx (int or tuple): The index. If tuple, the first element is the sequence
                               index across the concatenated datasets, and the rest are
                               passed down. If int, it's treated as the sequence index.

        Returns:
            The item returned by the underlying dataset's __getitem__ method.

        Raises:
            ValueError: If the index is out of range or the tuple doesn't have exactly 3 elements.
        """
        idx_tuple = None
        if isinstance(idx, tuple):
            idx_tuple = idx
            idx = idx_tuple[0]  # Extract the sequence index

        # Override index with random value if inside_random is enabled
        if self.inside_random:
            total_len = self.cumulative_sizes[-1]
            idx = random.randint(0, total_len - 1)

        # Handle negative indices
        if idx < 0:
            if -idx > len(self):
                raise ValueError(
                    "absolute value of index should not exceed dataset length"
                )
            idx = len(self) + idx

        # Find which dataset the index belongs to
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]

        # Create the tuple to pass to the underlying dataset
        if len(idx_tuple) == 3:
            idx_tuple = (sample_idx,) + idx_tuple[1:]
        else:
            raise ValueError("Tuple index must have exactly three elements")

        # Pass the modified tuple to the appropriate dataset
        return self.datasets[dataset_idx][idx_tuple]
