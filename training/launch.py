# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import os.path as osp
import sys

_REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hydra import initialize, compose
from omegaconf import DictConfig, OmegaConf, open_dict
from trainer import Trainer

TRAIN_DIR_LIST_KEYS = ("VIVID_DIRS", "STHEREO_DIRS", "DARK3R_DIRS")
TRAIN_FILE_KEYS = ("VIVID_DIRS_FILE",)
# --dataset names (as in eval/evaluate.py) and the paths.* entry of each
DATASET_PATH_KEYS = {
    "vivid": "vivid_dir",
    "sthereo": "sthereo_dir",
    "obv_handheld": "obv_dir",
    "dark3r": "dark3r_dir",
}
# Evaluation benchmarks that read another dataset's data
BENCHMARK_DATASET = {"dark3r_zero_shot": "dark3r"}
# Configs whose training sources a run may take over for a dataset its own config does not train on
RELEASE_CONFIGS = ("darkvggt_v1.0", "darkvggt_v1.1")


def _is_set(value) -> bool:
    return value is not None and str(value).strip().lower() not in ("", "null", "none", "~")


def _resolve_repo_path(value):
    """Expand ``~`` and environment variables and make a relative path absolute against the repository root."""
    if not _is_set(value):
        return value
    path = osp.expanduser(osp.expandvars(str(value)))
    if not osp.isabs(path):
        path = osp.join(_REPO_ROOT, path)
    return osp.abspath(path)


def _train_dataset_configs(cfg, active_only: bool = False) -> list:
    """Training dataset configs; with ``active_only``, only those with a positive dataset weight."""
    dataset = cfg["data"]["train"]["dataset"]
    configs = list(dataset.get("dataset_configs") or [])
    weights = dataset.get("dataset_weights")
    if not active_only or weights is None:
        return configs
    return [config for config, weight in zip(configs, weights) if float(weight) > 0]


def _resolve_release_paths(cfg: DictConfig) -> None:
    """Make the data, checkpoint and base-model paths of the config absolute, in place."""
    entries = cfg.get("paths")
    if entries:
        for key, value in entries.items():
            entries[key] = _resolve_repo_path(value)

    checkpoint = cfg.get("checkpoint")
    if checkpoint and "resume_checkpoint_path" in checkpoint:
        checkpoint.resume_checkpoint_path = _resolve_repo_path(checkpoint.resume_checkpoint_path)

    distillation = cfg.get("distillation")
    if distillation and "base_distill_ckpt" in distillation:
        distillation.base_distill_ckpt = _resolve_repo_path(distillation.base_distill_ckpt)

    for dataset_cfg in _train_dataset_configs(cfg):
        for key in TRAIN_DIR_LIST_KEYS:
            if dataset_cfg.get(key) is not None:
                dataset_cfg[key] = [_resolve_repo_path(path) for path in dataset_cfg[key]]
        for key in TRAIN_FILE_KEYS:
            if dataset_cfg.get(key) is not None:
                dataset_cfg[key] = _resolve_repo_path(dataset_cfg[key])


def _training_sources(cfg: DictConfig) -> list:
    """(dataset name, unresolved source config, sampling weight) of every training source of ``cfg``."""
    dataset = cfg.data.train.dataset
    configs = OmegaConf.to_container(dataset.dataset_configs, resolve=False)
    weights = list(dataset.dataset_weights) if dataset.get("dataset_weights") is not None else [1.0] * len(configs)
    names = [next(n for n, key in DATASET_PATH_KEYS.items() if "${paths." + key + "}" in str(c)) for c in configs]
    return list(zip(names, configs, weights))


def _select_datasets(cfg: DictConfig, names: list, config_name: str, compose_config) -> None:
    """
    Train and evaluate on the datasets in ``names`` only.

    The sources of the config's own datasets keep their weights. A dataset the config does not train on takes the
    sources of the release config that does, scaled to the weight each dataset has in this config.
    """
    sources = _training_sources(cfg)
    totals = {}
    for name, _, weight in sources:
        totals[name] = totals.get(name, 0.0) + weight
    share = sum(totals.values()) / len(totals)
    selected = [source for source in sources if source[0] in names]

    added = [name for name in names if name not in totals]
    for name in added:
        for donor_name in RELEASE_CONFIGS:
            donor = compose_config(donor_name)
            borrowed = [source for source in _training_sources(donor) if source[0] == name]
            if borrowed:
                break
        key = DATASET_PATH_KEYS[name]
        with open_dict(cfg):
            cfg.paths[key] = donor.paths[key]
        total = sum(weight for _, _, weight in borrowed)
        selected += [(n, c, weight * share / total) for n, c, weight in borrowed]

    dataset = cfg.data.train.dataset
    dataset.dataset_configs = [config for _, config, _ in selected]
    dataset.dataset_weights = [weight for _, _, weight in selected]
    if cfg.get("evaluation"):
        benchmarks = [b for b in cfg.evaluation.benchmarks if BENCHMARK_DATASET.get(b, b) in names]
        with open_dict(cfg):
            for name in added:
                cfg.evaluation.roots[name] = "${paths." + DATASET_PATH_KEYS[name] + "}"
        cfg.evaluation.benchmarks = benchmarks + added
        if not cfg.evaluation.benchmarks:
            cfg.eval_at_epochs = []


def _check_dataset_paths(cfg: DictConfig) -> None:
    """Raise if a configured checkpoint, active training scene or evaluation data root does not exist."""
    cfg = OmegaConf.to_container(cfg, resolve=True)
    missing = []

    evaluation = cfg.get("evaluation") or {}
    if cfg.get("eval_at_epochs") and evaluation:
        roots = evaluation.get("roots") or {}
        for benchmark in evaluation.get("benchmarks") or []:
            path = roots.get(benchmark)
            if not _is_set(path) or not osp.isdir(path):
                missing.append(f"evaluation.roots.{benchmark}: {path}")

    for name, path in (
        ("checkpoint.resume_checkpoint_path", (cfg.get("checkpoint") or {}).get("resume_checkpoint_path")),
        ("distillation.base_distill_ckpt", (cfg.get("distillation") or {}).get("base_distill_ckpt")),
    ):
        if _is_set(path) and not osp.isfile(path):
            missing.append(f"{name}: {path}")

    for index, dataset_cfg in enumerate(_train_dataset_configs(cfg, active_only=True)):
        target = dataset_cfg.get("_target_", "?")
        for key in TRAIN_DIR_LIST_KEYS:
            for path in dataset_cfg.get(key) or []:
                if _is_set(path) and not osp.isdir(path):
                    missing.append(f"active train dataset {index} ({target}) {key}: {path}")
        for key in TRAIN_FILE_KEYS:
            path = dataset_cfg.get(key)
            if _is_set(path) and not osp.isfile(path):
                missing.append(f"active train dataset {index} ({target}) {key}: {path}")

    if missing:
        raise FileNotFoundError(
            "These configured paths do not exist. Create them or set the yaml field to null:\n  "
            + "\n  ".join(missing)
        )


def main():
    parser = argparse.ArgumentParser(description="Train model with configurable YAML file")
    parser.add_argument(
        "--config",
        type=str,
        default="darkvggt_v1.1",
        help="Name of the config file (without .yaml extension, default: darkvggt_v1.1)"
    )
    parser.add_argument(
        "--dataset", nargs="+", choices=list(DATASET_PATH_KEYS),
        help="train and evaluate on these datasets, read from dataset/<name> (default: the config's datasets)",
    )
    # Remaining arguments are Hydra overrides, e.g. max_epochs=5
    args, overrides = parser.parse_known_args()

    with initialize(version_base=None, config_path="config"):
        cfg = compose(config_name=args.config, overrides=overrides)
        if args.dataset:
            _select_datasets(cfg, args.dataset, args.config, lambda name: compose(config_name=name))

    _resolve_release_paths(cfg)
    _check_dataset_paths(cfg)

    trainer = Trainer(**cfg)
    trainer.run()


if __name__ == "__main__":
    main()
