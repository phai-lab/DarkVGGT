# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Callable, Optional

from hydra.utils import instantiate
import logging
import numpy as np
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler
from abc import ABC

from .worker_fn import get_worker_init_fn

LOGGER = logging.getLogger(__name__)


class DynamicTorchDataset(ABC):
    def __init__(
        self,
        dataset: dict,
        common_config: dict,
        num_workers: int,
        shuffle: bool,
        pin_memory: bool,
        drop_last: bool = True,
        collate_fn: Optional[Callable] = None,
        worker_init_fn: Optional[Callable] = None,
        persistent_workers: bool = False,
        seed: int = 42,
        max_img_per_gpu: int = 48,
    ) -> None:
        self.dataset_config = dataset
        self.common_config = common_config
        self.num_workers = num_workers
        self.shuffle = shuffle
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self.worker_init_fn = worker_init_fn
        self.persistent_workers = persistent_workers
        self.seed = seed
        self.max_img_per_gpu = max_img_per_gpu

        # Instantiate the dataset
        self.dataset = instantiate(dataset, common_config=common_config, _recursive_=False)

        # Extract aspect ratio and image number ranges from the configuration
        self.aspect_ratio_range = common_config.augs.aspects  # e.g., [0.5, 1.0]
        self.image_num_range = common_config.img_nums    # e.g., [2, 24]

        # Validate the aspect ratio and image number ranges
        if len(self.aspect_ratio_range) != 2 or self.aspect_ratio_range[0] > self.aspect_ratio_range[1]:
            raise ValueError(f"aspect_ratio_range must be [min, max] with min <= max, got {self.aspect_ratio_range}")
        image_nums = list(self.image_num_range)
        if len(image_nums) < 2 or any(not isinstance(n, int) or n < 1 for n in image_nums) or (
            len(image_nums) == 2 and image_nums[0] > image_nums[1]
        ):
            raise ValueError(
                "image_num_range must be [min, max] with 1 <= min <= max, or a list of more than two "
                f"positive image numbers, got {image_nums}"
            )

        if dist.is_available() and dist.is_initialized():
            rank, world_size = dist.get_rank(), dist.get_world_size()
        else:
            rank, world_size = 0, 1

        self.batch_sampler = HomogeneousBatchSampler(
            sub_dataset_lengths=self.dataset.sub_dataset_lengths,
            dataset_weights=self.dataset.dataset_weights,
            aspect_ratio_range=self.aspect_ratio_range,
            image_num_range=self.image_num_range,
            num_replicas=world_size,
            rank=rank,
            seed=seed,
            max_img_per_gpu=max_img_per_gpu,
            sampling_mode=common_config.get("homogeneous_sampling_mode", "multinomial"),
            batches_per_epoch=common_config.get("homogeneous_batches_per_epoch", None),
        )

    def get_loader(self, epoch):
        print("Building dynamic dataloader with epoch:", epoch)

        # Set the epoch for the sampler
        self.batch_sampler.set_epoch(epoch)

        # Create and return the dataloader
        return DataLoader(
            self.dataset,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            batch_sampler=self.batch_sampler,
            collate_fn=self.collate_fn,
            persistent_workers=self.persistent_workers,
            worker_init_fn=get_worker_init_fn(
                seed=self.seed,
                num_workers=self.num_workers,
                epoch=epoch,
                worker_init_fn=self.worker_init_fn,
            ),
        )


class HomogeneousBatchSampler(Sampler):
    """
    A custom batch sampler that dynamically adjusts batch size, aspect ratio, and image number
    for each batch. All samples of a batch come from one base dataset and share the same aspect ratio
    and image number.

    The base dataset of each batch is drawn in proportion to ``dataset_weights`` ("multinomial") or follows a
    deterministic weighted quota over ``batches_per_epoch`` batches ("weighted_quota"). These draws use a seed
    shared by all ranks, so every rank uses the same base dataset, image number and aspect ratio at each step,
    while the sequence indices of each base dataset are split across ranks.
    """
    def __init__(
        self,
        sub_dataset_lengths,
        dataset_weights,
        aspect_ratio_range,
        image_num_range,
        num_replicas,
        rank,
        seed=42,
        max_img_per_gpu=24,
        epoch=0,
        sampling_mode="multinomial",
        batches_per_epoch=None,
    ):
        """
        Initializes the homogeneous batch sampler.

        Args:
            sub_dataset_lengths: Length of each base dataset in the composed dataset.
            dataset_weights: Sampling weight of each base dataset.
            aspect_ratio_range: List containing [min_aspect_ratio, max_aspect_ratio].
            image_num_range: [min_images, max_images] per sample, or a list of more than two allowed image numbers.
            num_replicas: Number of distributed ranks.
            rank: Rank of this process.
            seed: Random seed for reproducibility.
            max_img_per_gpu: Maximum number of images to fit in GPU memory.
            epoch: Current epoch number.
            sampling_mode: "multinomial" or "weighted_quota".
            batches_per_epoch: Number of batches per epoch, required by "weighted_quota".
        """
        self.sub_lengths = list(sub_dataset_lengths)
        weights = np.asarray(dataset_weights, dtype=np.float64)
        if weights.sum() <= 0:
            raise ValueError(f"dataset_weights must have a positive sum, got {dataset_weights}")
        self.dataset_weights = weights / weights.sum()
        if len(self.sub_lengths) != len(self.dataset_weights):
            raise ValueError(
                f"sub_dataset_lengths ({len(self.sub_lengths)}) must match "
                f"dataset_weights ({len(self.dataset_weights)})"
            )
        cumulative = np.cumsum(self.sub_lengths)
        self.offsets = np.concatenate([[0], cumulative[:-1]]).astype(int).tolist()

        self.aspect_ratio_range = aspect_ratio_range
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.seed = int(seed)
        self.max_img_per_gpu = int(max_img_per_gpu)
        self.epoch = int(epoch)

        self.sampling_mode = str(sampling_mode).lower()
        if self.sampling_mode not in ("multinomial", "weighted_quota"):
            raise ValueError(f"sampling_mode must be 'multinomial' or 'weighted_quota', got {sampling_mode!r}")
        self.batches_per_epoch = None if batches_per_epoch is None else int(batches_per_epoch)
        if self.sampling_mode == "weighted_quota" and not (self.batches_per_epoch or 0) > 0:
            raise ValueError("weighted_quota sampling requires a positive batches_per_epoch")

        if len(image_num_range) > 2:
            image_nums = [int(n) for n in image_num_range]
        else:
            image_nums = range(image_num_range[0], image_num_range[1] + 1)
        self.possible_nums = np.array(sorted(set(image_nums)))
        self.normalized_weights = np.full(len(self.possible_nums), 1.0 / len(self.possible_nums))

        self._pools = None
        self._pointers = None

    def set_epoch(self, epoch):
        """
        Sets the epoch for this sampler, affecting the random sequence.

        Args:
            epoch: The epoch number.
        """
        self.epoch = int(epoch)
        self._pools = None

    def _build_pools(self):
        """Shuffle the global indices of every base dataset and keep this rank's share."""
        pools, pointers = [], []
        base_seed = self.seed + self.epoch * 1000
        for sub_idx, sub_len in enumerate(self.sub_lengths):
            global_indices = np.arange(sub_len, dtype=np.int64) + self.offsets[sub_idx]
            np.random.default_rng(base_seed + sub_idx).shuffle(global_indices)
            pools.append(global_indices[self.rank::self.num_replicas].tolist())
            pointers.append(0)
        return pools, pointers

    def _refill_pool(self, sub_idx):
        rng = np.random.default_rng(self.seed + self.epoch * 1000 + sub_idx + 9999 + self._pointers[sub_idx])
        pool = np.array(self._pools[sub_idx], dtype=np.int64)
        rng.shuffle(pool)
        self._pools[sub_idx] = pool.tolist()
        self._pointers[sub_idx] = 0

    def _weighted_quota_source_schedule(self):
        """
        Base dataset of every batch of the current epoch under "weighted_quota".

        Each global batch adds every dataset weight to its credit and picks the dataset with the largest credit,
        which then pays 1, so every dataset receives its weighted share of batches. The epoch's slice of this
        schedule is shuffled.
        """
        start = self.epoch * self.batches_per_epoch
        stop = start + self.batches_per_epoch
        credit = np.zeros_like(self.dataset_weights)

        tie_order = np.random.default_rng(self.seed + 7919).permutation(len(self.dataset_weights))
        tie_priority = np.empty_like(tie_order)
        tie_priority[tie_order] = np.arange(len(tie_order))

        schedule = []
        for global_batch in range(stop):
            credit += self.dataset_weights
            candidates = np.flatnonzero(np.isclose(credit, float(credit.max()), rtol=0.0, atol=1e-12))
            sub_idx = int(candidates[np.argmin(tie_priority[candidates])])
            credit[sub_idx] -= 1.0
            if global_batch >= start:
                schedule.append(sub_idx)

        schedule = np.asarray(schedule, dtype=np.int64)
        np.random.default_rng(self.seed + self.epoch * 31337 + 104729).shuffle(schedule)
        return schedule

    def __iter__(self):
        """
        Yields batches of (index, image_num, aspect_ratio) tuples with synchronized dynamic parameters.
        """
        if self._pools is None:
            self._pools, self._pointers = self._build_pools()

        sync_rng = np.random.default_rng(self.seed + self.epoch * 31337)
        source_schedule = None
        if self.sampling_mode == "weighted_quota":
            source_schedule = self._weighted_quota_source_schedule()
            if self.rank == 0:
                LOGGER.info(
                    "Weighted-quota epoch %d source counts: %s",
                    self.epoch,
                    np.bincount(source_schedule, minlength=len(self.dataset_weights)).tolist(),
                )

        schedule_index = 0
        while source_schedule is None or schedule_index < len(source_schedule):
            if source_schedule is None:
                sub_idx = int(sync_rng.choice(len(self.dataset_weights), p=self.dataset_weights))
            else:
                sub_idx = int(source_schedule[schedule_index])
                schedule_index += 1
            num_images = int(sync_rng.choice(self.possible_nums, p=self.normalized_weights))
            aspect_ratio = round(float(sync_rng.uniform(self.aspect_ratio_range[0], self.aspect_ratio_range[1])), 2)
            batch_size = max(1, self.max_img_per_gpu // num_images)

            if self._pointers[sub_idx] + batch_size > len(self._pools[sub_idx]):
                self._refill_pool(sub_idx)

            pointer = self._pointers[sub_idx]
            self._pointers[sub_idx] += batch_size
            yield [(int(idx), num_images, aspect_ratio) for idx in self._pools[sub_idx][pointer:pointer + batch_size]]

    def __len__(self):
        if self.sampling_mode == "weighted_quota":
            return self.batches_per_epoch
        # Return a large dummy length
        return 1000000
