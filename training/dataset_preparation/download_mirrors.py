from __future__ import annotations

import argparse
import io
import shutil
import tarfile
from pathlib import Path, PurePosixPath

from common import load_split, repair_vivid

MIRRORS = {
    "vivid": {
        "kind": "per_scene",
        "repos": {
            "mskweon/vivid_indoor": [
                "indoor_aggresive_dark", "indoor_aggresive_global", "indoor_aggresive_local",
                "indoor_robust_dark", "indoor_robust_global", "indoor_robust_local", "indoor_robust_varying",
                "indoor_unstable_dark", "indoor_unstable_global", "indoor_unstable_local",
            ],
            "mskweon/vivid_outdoor": [
                "outdoor_robust_day1", "outdoor_robust_day2", "outdoor_robust_night1", "outdoor_robust_night2",
            ],
        },
        "prefix": "",
    },
    "sthereo": {
        "kind": "split_tar",
        "repo": "mskweon/Sthereo_tar",
        "parts": [f"parts/Sthereo_dataset.tar.part-{index:03d}" for index in range(16)],
        "prefix": "Sthereo_dataset/",
    },
    "dark3r": {
        "kind": "split_tar",
        "repo": "mskweon/Dark3R_processed_tar",
        "parts": [f"parts/Dark3R_processed.tar.part-{index:03d}" for index in range(2)],
        "prefix": "Dark3R_processed/",
    },
}


def default_scenes(name: str) -> list[str]:
    split = load_split(name)
    return split["train"] + split["test"]


class ChainedParts(io.RawIOBase):
    def __init__(self, paths: list[Path]):
        self.paths = list(paths)
        self.handle = None

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while True:
            if self.handle is None:
                if not self.paths:
                    return 0
                self.handle = self.paths.pop(0).open("rb")
            count = self.handle.readinto(buffer)
            if count:
                return count
            self.handle.close()
            self.handle = None

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
        super().close()


def fetch(repo: str, filename: str, cache_dir: Path, offline: bool) -> Path:
    local = cache_dir / repo.replace("/", "__") / filename
    if offline:
        if not local.is_file():
            raise SystemExit(f"--offline: {local} is not present")
        return local
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise SystemExit("pip install huggingface_hub") from error
    print(f"[download] {repo}/{filename}", flush=True)
    return Path(hf_hub_download(repo, filename, repo_type="dataset", local_dir=str(cache_dir / repo.replace("/", "__"))))


def member_target(name: str, prefix: str, scenes: set[str]) -> PurePosixPath | None:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise SystemExit(f"refusing unsafe archive member {name!r}")
    text = str(path)
    if prefix:
        if not text.startswith(prefix):
            return None
        text = text[len(prefix):]
    relative = PurePosixPath(text)
    if not relative.parts or relative.parts[0] not in scenes:
        return None
    return relative


def extract(stream, mode: str, prefix: str, scenes: set[str], output_root: Path) -> set[str]:
    output_root.mkdir(parents=True, exist_ok=True)
    started: set[str] = set()
    with tarfile.open(fileobj=stream, mode=mode) as archive:
        for member in archive:
            relative = member_target(member.name, prefix, scenes)
            if relative is None or not (member.isfile() or member.isdir()):
                continue
            scene = relative.parts[0]
            staging = output_root / f".{scene}.partial"
            if scene not in started:
                if staging.exists():
                    shutil.rmtree(staging)
                staging.mkdir(parents=True)
                started.add(scene)
            target = staging.joinpath(*relative.parts[1:])
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            with target.open("wb") as handle:
                shutil.copyfileobj(source, handle, length=4 << 20)
    for scene in sorted(started):
        final = output_root / scene
        if final.exists():
            shutil.rmtree(final)
        (output_root / f".{scene}.partial").rename(final)
        print(f"[extract] {final}", flush=True)
    return started


def download(name: str, args: argparse.Namespace) -> None:
    mirror = MIRRORS[name]
    scenes = set(args.scenes or default_scenes(name))
    pending = {scene for scene in scenes if not (args.output_root / scene).is_dir() or args.overwrite}
    if not pending:
        print(f"[{name}] all {len(scenes)} scenes already present in {args.output_root}")
        return
    cache_dir = args.cache_dir
    if mirror["kind"] == "per_scene":
        for repo, repo_scenes in mirror["repos"].items():
            for scene in sorted(pending & set(repo_scenes)):
                archive = fetch(repo, f"{scene}.tar.gz", cache_dir, args.offline)
                with archive.open("rb") as handle:
                    extract(handle, "r|gz", mirror["prefix"], {scene}, args.output_root)
                if args.delete_archives:
                    archive.unlink()
    else:
        parts = [fetch(mirror["repo"], part, cache_dir, args.offline) for part in mirror["parts"]]
        with ChainedParts(parts) as stream:
            extract(io.BufferedReader(stream, 8 << 20), "r|", mirror["prefix"], pending, args.output_root)
        if args.delete_archives:
            for part in parts:
                part.unlink()
    absent = sorted(scene for scene in scenes if not (args.output_root / scene).is_dir())
    if absent:
        raise SystemExit(f"[{name}] scenes not found in the mirror: {absent}")


def list_mirrors() -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    for name, mirror in MIRRORS.items():
        repos = list(mirror["repos"]) if mirror["kind"] == "per_scene" else [mirror["repo"]]
        for repo in repos:
            try:
                files = api.list_repo_files(repo, repo_type="dataset")
                print(f"{name:8s} {repo}: {len(files)} files")
            except Exception as error:
                print(f"{name:8s} {repo}: not accessible ({type(error).__name__})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and extract the DarkVGGT authors' processed mirrors into the on-disk layout "
        "the training loaders read."
    )
    parser.add_argument("dataset", choices=[*MIRRORS, "list"])
    parser.add_argument("--output-root", type=Path, help="default: dataset/<dataset>")
    parser.add_argument("--scenes", nargs="*", help="default: every train and test scene of the split file")
    parser.add_argument("--cache-dir", type=Path, default=Path("downloads/mirrors"))
    parser.add_argument("--offline", action="store_true", help="use archives already in --cache-dir")
    parser.add_argument("--delete-archives", action="store_true", help="remove archives after extraction")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.dataset == "list":
        list_mirrors()
        return
    if args.output_root is None:
        args.output_root = Path("dataset") / args.dataset
    download(args.dataset, args)
    if args.dataset == "vivid":
        repair_vivid(args.output_root, args.scenes or ())


if __name__ == "__main__":
    main()
