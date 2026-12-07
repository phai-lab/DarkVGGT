from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

from common import load_split

SOURCE = "https://github.com/andrewyguo/Dark3R"
LINKS_URL = "https://raw.githubusercontent.com/andrewyguo/Dark3R/master/download/dataset_links.yaml"
RESOLUTION = "downsampled_016"
IMAGE_SUBDIR = "images_jpg_undistorted"
OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])

SCENES: dict[str, tuple[str, str, str, str]] = {
    "chapel": ("bc040_chapel", "bc040_trinity_chapel_main", "iso102400_s1_00080", "iso102400_s1_03200"),
    "quad": ("bc060_statue", "bc060_trinity_quad", "iso102400_s1_00025", "iso102400_s1_01000"),
    "university_college": ("bc053_arch", "bc053_university_college", "iso102400_s1_00025", "iso102400_s1_01000"),
    "fireplace": ("bc061_fireplace", "bc061_trinity_fireplace", "iso102400_s1_00008", "iso102400_s1_00320"),
    "kitchen": ("bc083_kitchen", "bc083_dgp_kitchen", "iso102400_s1_00025", "iso102400_s1_01000"),
}


def release_scenes() -> dict[str, tuple[str, str, str]]:
    scenes = {}
    for base, (scene_id, depth_id, clean, dark) in SCENES.items():
        scenes[f"clean_{base}"] = (scene_id, depth_id, clean)
        scenes[f"dark_{base}"] = (scene_id, depth_id, dark)
    return scenes


def safe_extract(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            parts = Path(member.filename).parts
            if member.filename.startswith("/") or ".." in parts:
                raise SystemExit(f"refusing unsafe archive member {member.filename!r}")
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise SystemExit(f"refusing archive symlink {member.filename!r}")
        bad = handle.testzip()
        if bad:
            raise SystemExit(f"{archive}: CRC failure in {bad}")
        handle.extractall(destination)


def fetch(raw_root: Path, exposures: list[tuple[str, str]], keep: bool) -> None:
    import yaml

    raw_root.mkdir(parents=True, exist_ok=True)
    links_path = raw_root / "dataset_links.yaml"
    if not links_path.exists():
        urllib.request.urlretrieve(LINKS_URL, links_path)
    links = yaml.safe_load(links_path.read_text())

    def grab(url: str, archive: Path, extracted: Path) -> None:
        if extracted.exists():
            print(f"[dark3r] exists: {extracted}")
            return
        print(f"[dark3r] downloading {archive.name} -> {extracted}")
        archive.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, archive)
        staging = extracted.with_name(f".{extracted.name}.partial")
        if staging.exists():
            shutil.rmtree(staging)
        safe_extract(archive, staging)
        staging.rename(extracted)
        if not keep:
            archive.unlink(missing_ok=True)

    grab(links["canonical_depth"], raw_root / "canonical_depth.zip", raw_root / "canonical_depth")
    for scene_id, exposure in exposures:
        grab(links[scene_id][exposure][RESOLUTION], raw_root / scene_id / f"{exposure}.zip", raw_root / scene_id / exposure)


def find_canon(raw_root: Path, depth_id: str) -> Path:
    for candidate in sorted(raw_root.rglob(f"{depth_id}/*/canon")):
        if (candidate / "transforms.json").is_file() and (candidate / "depth").is_dir():
            return candidate
    raise SystemExit(f"{depth_id}: no canonical depth under {raw_root}; run --fetch")


def read_canon(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    data = json.loads(path.read_text())
    intrinsics = np.array([[data["fl_x"], 0.0, data["cx"]], [0.0, data["fl_y"], data["cy"]], [0.0, 0.0, 1.0]])
    poses = {
        Path(frame.get("imagename") or frame["file_path"]).stem: np.asarray(frame["transform_matrix"], dtype=np.float64)
        @ OPENGL_TO_OPENCV
        for frame in data["frames"]
    }
    return intrinsics, poses


def convert_scene(name: str, raw_root: Path, thermal_root: Path | None, output_root: Path, overwrite: bool) -> int:
    scene_id, depth_id, exposure = release_scenes()[name]
    image_dir = raw_root / scene_id / exposure / RESOLUTION / IMAGE_SUBDIR
    if not image_dir.is_dir():
        raise SystemExit(f"{name}: no images at {image_dir}; run --fetch")
    canon = find_canon(raw_root, depth_id)
    intrinsics, poses = read_canon(canon / "transforms.json")

    out = output_root / name
    if out.exists() and not overwrite:
        print(f"[dark3r] {name}: exists, skipping")
        return 0
    staging = output_root / f".{name}.partial"
    if staging.exists():
        shutil.rmtree(staging)
    for sub in ("RGB", "Thermal", "Depth"):
        (staging / sub).mkdir(parents=True, exist_ok=True)

    written: list[np.ndarray] = []
    missing_thermal = 0
    for stem in sorted(poses):
        rgb = cv2.imread(str(image_dir / f"{stem}.jpg"), cv2.IMREAD_COLOR)
        depth_path = canon / "depth" / f"{stem}.npy"
        if rgb is None or not depth_path.is_file():
            continue
        cv2.imwrite(str(staging / "RGB" / f"{stem}.png"), rgb)
        np.save(staging / "Depth" / f"{stem}.npy", np.load(depth_path).astype(np.float32))
        thermal = None
        if thermal_root is not None:
            thermal = cv2.imread(str(thermal_root / scene_id / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        if thermal is not None:
            if thermal.ndim == 3:
                thermal = cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY)
            cv2.imwrite(str(staging / "Thermal" / f"{stem}.png"), thermal)
        else:
            missing_thermal += 1
        written.append(poses[stem])

    if not written:
        raise SystemExit(f"{name}: no frame had both an image and a depth map")

    np.savetxt(staging / "cam_RGB.txt", intrinsics, fmt="%.10g")
    np.savetxt(staging / "cam_T.txt", intrinsics, fmt="%.10g")
    np.savetxt(staging / "Tr_T2RGB.txt", np.eye(4), fmt="%.10g")
    rows = np.stack([pose[:3, :].reshape(-1) for pose in written])
    np.savetxt(staging / "poses_RGB.txt", rows, fmt="%.10g")
    np.savetxt(staging / "poses_T.txt", rows, fmt="%.10g")

    if out.exists():
        shutil.rmtree(out)
    staging.rename(out)
    note = f", {missing_thermal} frames without Thermal/" if missing_thermal else ""
    print(f"[dark3r] {name}: {len(written)} frames from {scene_id}/{exposure}{note}")
    return len(written)


def main() -> None:
    split = load_split("dark3r")
    parser = argparse.ArgumentParser(
        description=f"Download Dark3R real captures ({SOURCE}) and convert them into the DarkVGGT scene layout."
    )
    parser.add_argument("--data-dir", dest="raw_root", metavar="DATA_DIR", required=True, help="official release (filled by --fetch)")
    parser.add_argument("--output-root", default="dataset/dark3r")
    parser.add_argument("--thermal-root", help="pseudo-thermal frames laid out as <scene_id>/<stem>.png")
    parser.add_argument(
        "--scenes", nargs="*", default=split["train"] + split["test"], help="default: the train and test scenes"
    )
    parser.add_argument("--fetch", action="store_true", help="download the release archives first")
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    raw_root, output_root = Path(args.raw_root), Path(args.output_root)
    if args.fetch:
        scenes = release_scenes()
        fetch(raw_root, list(dict.fromkeys((scenes[name][0], scenes[name][2]) for name in args.scenes)), args.keep_archives)
    output_root.mkdir(parents=True, exist_ok=True)
    thermal_root = Path(args.thermal_root) if args.thermal_root else None
    for name in args.scenes:
        convert_scene(name, raw_root, thermal_root, output_root, args.overwrite)


if __name__ == "__main__":
    main()
