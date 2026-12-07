import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from inference import VERSIONS, build_model as build_release_model  # noqa: E402

MODELS = ("vggt-1b",) + tuple(VERSIONS)


def build_model(version, checkpoint=None, vggt_checkpoint=None, device="cuda"):
    """
    Build an evaluation model with the same loader as ``inference.py``.

    Args:
        version: "vggt-1b", "v1.0", "v1.1" or "v1.1-calib".
        checkpoint: Release checkpoint (not needed for "vggt-1b").
        vggt_checkpoint: VGGT-1B weights.
        device: Device of the returned model.

    Returns:
        The model in eval mode, without the point head.
    """
    if version not in MODELS:
        raise ValueError(f"Unknown model {version!r}; expected one of {list(MODELS)}")
    if not vggt_checkpoint:
        raise ValueError("vggt_checkpoint (the VGGT-1B weights) is required")
    if version == "vggt-1b":
        return build_release_model(vggt_checkpoint, None, device, enable_point=False)
    if not checkpoint:
        raise ValueError(f"{version} needs its release checkpoint")
    return build_release_model(vggt_checkpoint, checkpoint, device, version=version, enable_point=False)
