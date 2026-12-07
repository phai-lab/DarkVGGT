from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from common import CALIB_DIR, TimedTransform, TransformGraph, TransformInterpolator, load_split, open_bag, unique_sorted
from preprocess_obv import DEPTH_CHAIN, INFO_DEPTH, INFO_RGB, RGB_TAIL, TOPIC_DEPTH, TOPIC_LOAM, TOPIC_RGB


def decode(message) -> np.ndarray:
    buffer = np.frombuffer(message.data, np.uint8)
    if message.encoding in ("16UC1", "mono16"):
        return buffer.view(np.uint16).reshape(message.height, message.width)
    if message.encoding == "mono8":
        return buffer.reshape(message.height, message.width)
    return buffer.reshape(message.height, message.width, 3)


def load_trajectory(gt_bag: Path) -> list[TimedTransform]:
    items: list[TimedTransform] = []
    with open_bag([gt_bag]) as reader:
        connections = [connection for connection in reader.connections if connection.topic == TOPIC_LOAM]
        if not connections:
            raise ValueError(f"{gt_bag} has no {TOPIC_LOAM}")
        for connection, _, raw in reader.messages(connections=connections):
            message = reader.deserialize(raw, connection.msgtype)
            pose = message.pose.pose
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat(
                [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
            ).as_matrix()
            matrix[:3, 3] = (pose.position.x, pose.position.y, pose.position.z)
            stamp = message.header.stamp
            items.append(TimedTransform(stamp.sec * 10**9 + stamp.nanosec, matrix))
    return unique_sorted(items)


def load_frames(bag: Path, count: int, stride: int) -> dict:
    with open_bag([bag]) as reader:
        graph = TransformGraph()
        for connection in [connection for connection in reader.connections if connection.topic == "/tf_static"]:
            for _, _, raw in reader.messages(connections=[connection]):
                graph.add_tf_message(reader.deserialize(raw, connection.msgtype))
        info = {}
        for name, topic in (("rgb", INFO_RGB), ("depth", INFO_DEPTH)):
            for connection in reader.connections:
                if connection.topic == topic:
                    for _, _, raw in reader.messages(connections=[connection]):
                        info[name] = np.asarray(reader.deserialize(raw, connection.msgtype).K).reshape(3, 3)
                        break
                    break
        rgb_from_depth = np.linalg.inv(graph.chain(RGB_TAIL)) @ graph.chain(DEPTH_CHAIN)

        topic_of = {TOPIC_RGB: "rgb", TOPIC_DEPTH: "depth"}
        connections = [connection for connection in reader.connections if connection.topic in topic_of]
        times: dict[str, list[int]] = {"rgb": [], "depth": []}
        for connection, timestamp, _ in reader.messages(connections=connections):
            times[topic_of[connection.topic]].append(timestamp)

        depth_times = np.array(times["depth"])
        chosen, want_rgb, want_depth = [], set(), set()
        for index in range(0, len(times["rgb"]), stride):
            if len(chosen) >= count or not len(depth_times):
                break
            stamp = times["rgb"][index]
            k = int(np.argmin(np.abs(depth_times - stamp)))
            if abs(depth_times[k] - stamp) > 40e6:
                continue
            chosen.append((index, k, stamp))
            want_rgb.add(index)
            want_depth.add(k)

        images = {"rgb": {}, "depth": {}}
        seen = {"rgb": 0, "depth": 0}
        for connection, _, raw in reader.messages(connections=connections):
            name = topic_of[connection.topic]
            position = seen[name]
            seen[name] += 1
            if name == "rgb" and position in want_rgb:
                images["rgb"][position] = decode(reader.deserialize(raw, connection.msgtype))
            elif name == "depth" and position in want_depth:
                images["depth"][position] = decode(reader.deserialize(raw, connection.msgtype))

    frames = []
    for index, k, stamp in chosen:
        if index not in images["rgb"] or k not in images["depth"]:
            continue
        depth = images["depth"][k].astype(np.float32) / 1000.0
        depth[(depth < 0.3) | (depth > 8.0)] = 0.0
        frames.append({"time_ns": stamp, "rgb": images["rgb"][index], "depth": depth})
    return {"frames": frames, "k_rgb": info["rgb"], "k_depth": info["depth"], "rgb_from_depth": rgb_from_depth}


def odometry(gray_i, gray_j, depth_i, k_rgb, k_depth, rgb_from_depth, min_inliers) -> dict | None:
    cv2.setNumThreads(1)
    sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.01)
    keypoints_i, descriptors_i = sift.detectAndCompute(gray_i, None)
    keypoints_j, descriptors_j = sift.detectAndCompute(gray_j, None)
    if descriptors_i is None or descriptors_j is None or len(keypoints_i) < 30 or len(keypoints_j) < 30:
        return None
    v, u = np.nonzero(depth_i > 0)
    if len(u) < 1000:
        return None
    z = depth_i[v, u].astype(np.float64)
    points = (np.column_stack([u, v, np.ones_like(u)]) @ np.linalg.inv(k_depth).T) * z[:, None]
    points = points @ rgb_from_depth[:3, :3].T + rgb_from_depth[:3, 3]
    projected = points @ k_rgb.T
    columns = np.rint(projected[:, 0] / projected[:, 2]).astype(np.int64)
    rows = np.rint(projected[:, 1] / projected[:, 2]).astype(np.int64)
    height, width = gray_i.shape
    inside = (projected[:, 2] > 0) & (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
    colour_depth = np.zeros((height, width), np.float32)
    colour_depth[rows[inside], columns[inside]] = points[inside, 2]

    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(descriptors_i, descriptors_j, k=2)
    fx, fy, cx, cy = k_rgb[0, 0], k_rgb[1, 1], k_rgb[0, 2], k_rgb[1, 2]
    object_points, image_points = [], []
    for pair in matches:
        if len(pair) < 2 or pair[0].distance > 0.75 * pair[1].distance:
            continue
        x, y = keypoints_i[pair[0].queryIdx].pt
        column, row = int(round(x)), int(round(y))
        if not (0 <= column < width and 0 <= row < height):
            continue
        depth_value = float(colour_depth[row, column])
        if not (0.3 < depth_value < 8.0):
            continue
        object_points.append([(x - cx) / fx * depth_value, (y - cy) / fy * depth_value, depth_value])
        image_points.append(keypoints_j[pair[0].trainIdx].pt)
    if len(object_points) < min_inliers:
        return None
    object_points = np.asarray(object_points, np.float64)
    image_points = np.asarray(image_points, np.float64)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        object_points,
        image_points,
        k_rgb,
        None,
        iterationsCount=2000,
        reprojectionError=2.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < min_inliers:
        return None
    inliers = inliers[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(object_points[inliers], image_points[inliers], k_rgb, None, rvec, tvec)
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(rvec)[0]
    transform[:3, 3] = tvec[:, 0]
    return {"B": transform, "inliers": int(len(inliers))}


def prepare_gray(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lut = np.clip(((np.arange(256) / 255.0) ** 0.4) * 255.0, 0, 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(cv2.LUT(gray, lut))


def collect(sequence: Path, gt: Path, steps, count, stride, min_inliers) -> list[dict]:
    data = load_frames(sequence, count, stride)
    frames = data["frames"]
    trajectory = load_trajectory(gt)
    if len(frames) < 4 or len(trajectory) < 4:
        return []
    interpolator = TransformInterpolator(trajectory, int(0.25e9))
    grays = [prepare_gray(frame["rgb"]) for frame in frames]
    results = []
    for step in steps:
        for i in range(0, len(frames) - step):
            out = odometry(
                grays[i], grays[i + step], frames[i]["depth"], data["k_rgb"], data["k_depth"], data["rgb_from_depth"],
                min_inliers,
            )
            if out is not None:
                results.append(
                    {"t_a": frames[i]["time_ns"], "t_b": frames[i + step]["time_ns"], "step": step, **out}
                )
    return [{"interp": interpolator, "scene": sequence.stem, **row} for row in results]


def build_pairs(rows: list[dict], offset_ns: int) -> list[dict]:
    pairs = []
    for row in rows:
        try:
            world_i = row["interp"](row["t_a"] + offset_ns)
            world_j = row["interp"](row["t_b"] + offset_ns)
        except ValueError:
            continue
        pairs.append({"A": np.linalg.inv(world_j) @ world_i, "B": row["B"], "scene": row["scene"], "inliers": row["inliers"]})
    return pairs


def solve_handeye(pairs: list[dict]) -> np.ndarray:
    alpha = np.stack([Rotation.from_matrix(pair["A"][:3, :3]).as_rotvec() for pair in pairs])
    beta = np.stack([Rotation.from_matrix(pair["B"][:3, :3]).as_rotvec() for pair in pairs])
    u, _, vt = np.linalg.svd(beta.T @ alpha)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ correction @ u.T
    x = np.eye(4)
    x[:3, :3] = rotation
    lhs = np.concatenate([pair["A"][:3, :3] - np.eye(3) for pair in pairs])
    rhs = np.concatenate([rotation @ pair["B"][:3, 3] - pair["A"][:3, 3] for pair in pairs])
    x[:3, 3], *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
    return x


def pair_errors(pairs: list[dict], x: np.ndarray) -> dict:
    x_inverse = np.linalg.inv(x)
    rotation_error, direction_error, scale_ratio = [], [], []
    for pair in pairs:
        predicted = x_inverse @ pair["A"] @ x
        observed = pair["B"]
        rotation_error.append(np.degrees(Rotation.from_matrix(observed[:3, :3].T @ predicted[:3, :3]).magnitude()))
        t_predicted, t_observed = predicted[:3, 3], observed[:3, 3]
        if np.linalg.norm(t_predicted) > 0.02 and np.linalg.norm(t_observed) > 0.02:
            cosine = np.dot(t_predicted, t_observed) / (np.linalg.norm(t_predicted) * np.linalg.norm(t_observed))
            direction_error.append(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
            scale_ratio.append(np.linalg.norm(t_observed) / np.linalg.norm(t_predicted))
    return {
        "num_pairs": len(pairs),
        "rotation_error_deg_median": float(np.median(rotation_error)) if rotation_error else None,
        "rotation_error_deg_p90": float(np.percentile(rotation_error, 90)) if rotation_error else None,
        "translation_direction_error_deg_median": float(np.median(direction_error)) if direction_error else None,
        "translation_direction_error_deg_p90": float(np.percentile(direction_error, 90)) if direction_error else None,
        "translation_scale_ratio_median": float(np.median(scale_ratio)) if scale_ratio else None,
        "num_translation_pairs": len(direction_error),
    }


def robust_handeye(pairs: list[dict], iterations: int = 4) -> tuple[np.ndarray, list[dict]]:
    kept = list(pairs)
    x = solve_handeye(kept)
    for _ in range(iterations):
        x_inverse = np.linalg.inv(x)
        errors = np.asarray(
            [
                np.degrees(Rotation.from_matrix(pair["B"][:3, :3].T @ (x_inverse @ pair["A"] @ x)[:3, :3]).magnitude())
                for pair in kept
            ]
        )
        threshold = max(3.0 * np.median(errors), 1.0)
        survivors = [pair for pair, error in zip(kept, errors) if error <= threshold]
        if len(survivors) < 8 or len(survivors) == len(kept):
            kept = survivors if len(survivors) >= 8 else kept
            break
        kept = survivors
        x = solve_handeye(kept)
    return x, kept


def main() -> None:
    released = json.loads((CALIB_DIR / "odombeyondvision.json").read_text())["Handheld"]
    parser = argparse.ArgumentParser(
        description="Estimate the OdomBeyondVision Handheld LOAM-body to colour-camera transform (A X = X B)."
    )
    parser.add_argument("--data-dir", dest="raw_root", metavar="DATA_DIR", type=Path, required=True)
    parser.add_argument(
        "--sequences",
        nargs="*",
        default=released["body_from_rgb_provenance"]["sequences"],
        help="default: the sequences behind the released calibration",
    )
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--min-inliers", type=int, default=30)
    parser.add_argument("--offset-ms", type=float, nargs="+", default=[-120, -90, -60, -30, 0, 30, 60])
    parser.add_argument("--output", type=Path, default=Path("odombeyondvision_handeye.json"))
    args = parser.parse_args()

    sheet_index = {row["sequence"]: row["sheet_index"] for row in load_split("obv_handheld")["sequences"]}
    rows = []
    for sequence in args.sequences:
        bag = args.raw_root / f"{sequence}.bag"
        gt = args.raw_root / f"gt_{sheet_index[sequence]}.bag"
        if not bag.is_file() or not gt.is_file():
            print(f"  {sequence}: {bag.name} or {gt.name} missing, skipped")
            continue
        found = collect(bag, gt, args.steps, args.frames, args.stride, args.min_inliers)
        print(f"  {bag.name} <- {gt.name}: {len(found)} pairs", flush=True)
        rows.extend(found)
    if len(rows) < 20:
        raise SystemExit(f"Only {len(rows)} odometry pairs; need at least 20")

    best = None
    for offset_ms in args.offset_ms:
        pairs = build_pairs(rows, int(offset_ms * 1e6))
        if len(pairs) < 20:
            print(f"  offset {offset_ms:+7.1f} ms: too few pairs ({len(pairs)})")
            continue
        x, kept = robust_handeye(pairs)
        errors = pair_errors(kept, x)
        score = errors["rotation_error_deg_median"]
        print(
            f"  offset {offset_ms:+7.1f} ms: {len(kept):4d} pairs, rotation error median {score:6.3f} deg, "
            f"translation direction {errors['translation_direction_error_deg_median']:6.2f} deg, "
            f"scale ratio {errors['translation_scale_ratio_median']:.3f}"
        )
        if best is None or score < best[0]:
            best = (score, offset_ms, x, kept)
    if best is None:
        raise SystemExit("No offset produced enough pairs")
    _, offset_ms, x, kept = best

    payload = {"Handheld": dict(released)}
    payload["Handheld"]["body_from_rgb"] = x.tolist()
    payload["Handheld"]["body_from_rgb_provenance"] = {
        "method": "Park & Martin hand-eye, A from the gt LOAM trajectory, B from SIFT+RGB-D PnP",
        "time_offset_ms": offset_ms,
        "pairs_used": len(kept),
        "sequences": sorted({pair["scene"] for pair in kept}),
        "pooled_identity": pair_errors(kept, np.eye(4)),
        "pooled_handeye": pair_errors(kept, x),
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"offset {offset_ms:+.1f} ms, |t| {np.linalg.norm(x[:3, 3]):.4f} m -> {args.output}")


if __name__ == "__main__":
    main()
