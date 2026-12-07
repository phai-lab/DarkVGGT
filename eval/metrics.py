import cv2
import numpy as np


DEPTH_KEYS = ("abs_rel", "delta1", "rmse", "rmse_log")
METRIC_KEYS = (
    "abs_rel", "delta1", "rmse_log", "w_abs_rel", "w_rmse",
    "rpe_t", "rpe_r", "ate",
    "AUC@30",
    "RRA@5", "RRA@15", "RRA@30",
    "RTA@5", "RTA@15", "RTA@30",
)
AUC_THRESHOLDS = (5.0, 15.0, 30.0)


def depth_metrics(pred, gt, min_d=0.1, max_d=80.0):
    """
    Depth metrics of one frame after median scaling.

    Ground-truth pixels in (min_d, max_d) with a finite positive prediction are used; the prediction is scaled by
    median(gt) / median(pred) and clipped to [min_d, max_d].

    Args:
        pred: Predicted depth [H, W], at the ground-truth resolution.
        gt: Ground-truth depth [H, W] in meters.
        min_d, max_d: Valid depth range in meters.

    Returns:
        Dict with abs_rel, delta1 (fraction with max(p / g, g / p) < 1.25), rmse, rmse_log and, if any 5 m
        ground-truth depth bin has at least 10 pixels, w_abs_rel / w_rmse (means over those bins). None if fewer
        than 100 pixels are valid.
    """
    valid = (gt > min_d) & (gt < max_d) & (pred > 1e-6) & np.isfinite(pred)
    if valid.sum() < 100:
        return None
    p, g = pred[valid], gt[valid]
    s = np.median(g) / (np.median(p) + 1e-8)
    p = np.clip(p * s, min_d, max_d)

    abs_rel = float(np.mean(np.abs(p - g) / g))
    delta1 = float(np.mean(np.maximum(p / g, g / p) < 1.25))
    rmse = float(np.sqrt(np.mean((p - g) ** 2)))
    rmse_log = float(np.sqrt(np.mean((np.log(p) - np.log(g)) ** 2)))

    bin_size = 5.0
    bin_edges = np.arange(min_d, max_d + bin_size, bin_size)
    bin_abs_rel, bin_rmse = [], []
    for b_lo, b_hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (g >= b_lo) & (g < b_hi)
        if mask.sum() < 10:
            continue
        pb, gb = p[mask], g[mask]
        bin_abs_rel.append(float(np.mean(np.abs(pb - gb) / gb)))
        bin_rmse.append(float(np.sqrt(np.mean((pb - gb) ** 2))))

    result = {"abs_rel": abs_rel, "delta1": delta1, "rmse": rmse, "rmse_log": rmse_log}
    if bin_abs_rel:
        result["w_abs_rel"] = float(np.mean(bin_abs_rel))
        result["w_rmse"] = float(np.mean(bin_rmse))
    return result


def sim3_align(pred_poses, gt_poses):
    """
    Sim(3) Umeyama alignment of the predicted to the ground-truth camera positions.

    Args:
        pred_poses, gt_poses: Camera-to-world poses [S, 4, 4].

    Returns:
        Aligned predicted poses (list of [4, 4]), or None if the predicted positions coincide.
    """
    S = min(len(pred_poses), len(gt_poses))
    pt = np.array([p[:3, 3] for p in pred_poses[:S]])
    gt_t = np.array([p[:3, 3] for p in gt_poses[:S]])
    pm, gm = pt.mean(0), gt_t.mean(0)
    pc, gc = pt - pm, gt_t - gm
    ps = np.sqrt(np.sum(pc ** 2))
    if ps < 1e-8:
        return None
    scale = np.sqrt(np.sum(gc ** 2)) / ps
    H = (pc * scale).T @ gc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R_align = Vt.T @ np.diag([1, 1, 1 if d > 0 else -1]) @ U.T
    t_align = gm - R_align @ (pm * scale)

    aligned = []
    for i in range(S):
        p = np.eye(4, dtype=np.float64)
        p[:3, :3] = R_align @ pred_poses[i][:3, :3]
        p[:3, 3] = R_align @ (pred_poses[i][:3, 3] * scale) + t_align
        aligned.append(p)
    return aligned


def ate(pred_poses_aligned, gt_poses):
    """Absolute trajectory error: RMSE of the aligned camera positions (None for fewer than 2 frames)."""
    S = min(len(pred_poses_aligned), len(gt_poses))
    if S < 2:
        return None
    pt = np.array([p[:3, 3] for p in pred_poses_aligned[:S]])
    gt_t = np.array([p[:3, 3] for p in gt_poses[:S]])
    return float(np.sqrt(np.mean(np.linalg.norm(pt - gt_t, axis=1) ** 2)))


def rpe(pred_poses_aligned, gt_poses):
    """
    Relative pose error between consecutive frames of the aligned trajectory.

    Returns:
        Tuple (RMSE of the relative translation error, mean relative rotation error in degrees).
    """
    S = min(len(pred_poses_aligned), len(gt_poses))
    if S < 2:
        return None, None
    trans_errs, rot_errs = [], []
    for i in range(S - 1):
        gt_rel = np.linalg.inv(gt_poses[i]) @ gt_poses[i + 1]
        pr_rel = np.linalg.inv(pred_poses_aligned[i]) @ pred_poses_aligned[i + 1]
        trans_errs.append(float(np.linalg.norm(pr_rel[:3, 3] - gt_rel[:3, 3])))
        R_err = gt_rel[:3, :3].T @ pr_rel[:3, :3]
        cos_a = np.clip((np.trace(R_err) - 1) / 2, -1, 1)
        rot_errs.append(float(np.degrees(np.arccos(cos_a))))
    return float(np.sqrt(np.mean(np.array(trans_errs) ** 2))), float(np.mean(rot_errs))


def pairwise_pose_errors(pred_poses, gt_poses):
    """
    Relative pose errors of every frame pair (i < j); no alignment is needed.

    Args:
        pred_poses, gt_poses: Camera-to-world poses [S, 4, 4].

    Returns:
        List of (rotation error, translation-direction error) in degrees. Pairs with a zero predicted or
        ground-truth relative translation are skipped.
    """
    S = min(len(pred_poses), len(gt_poses))
    if S < 2:
        return []
    errs = []
    for i in range(S):
        Pi_inv = np.linalg.inv(pred_poses[i])
        Gi_inv = np.linalg.inv(gt_poses[i])
        for j in range(i + 1, S):
            Tp = Pi_inv @ pred_poses[j]
            Tg = Gi_inv @ gt_poses[j]
            Rerr = Tp[:3, :3].T @ Tg[:3, :3]
            cos_r = np.clip((np.trace(Rerr) - 1) / 2, -1, 1)
            rot_err = float(np.degrees(np.arccos(cos_r)))
            tp, tg = Tp[:3, 3], Tg[:3, 3]
            np_norm = float(np.linalg.norm(tp))
            ng_norm = float(np.linalg.norm(tg))
            if np_norm < 1e-8 or ng_norm < 1e-8:
                continue
            cos_t = np.clip(np.dot(tp, tg) / (np_norm * ng_norm), -1, 1)
            trans_err = float(np.degrees(np.arccos(cos_t)))
            errs.append((rot_err, trans_err))
    return errs


def pose_auc(errs, thresholds=AUC_THRESHOLDS):
    """
    Pose accuracy over frame pairs.

    AUC@30 is the mean of the accuracies of max(rotation error, translation error) at the thresholds
    5, 15 and 30 degrees. RRA@t and RTA@t are the fractions of pairs whose rotation and translation-direction
    errors are below t degrees.

    Args:
        errs: (rotation error, translation error) pairs in degrees, see pairwise_pose_errors.
        thresholds: Accuracy thresholds in degrees; the last one names the AUC.

    Returns:
        Dict of the metrics, or None without pairs.
    """
    if not errs:
        return None
    arr = np.asarray(errs, dtype=np.float64)
    rot = arr[:, 0]
    trans = arr[:, 1]
    max_err = np.maximum(rot, trans)
    auc_max = float(thresholds[-1])
    accs = [float((max_err < t).mean()) for t in thresholds]
    out = {f"AUC@{int(auc_max)}": float(np.mean(accs))}
    for t in (5, 15, 30):
        if t > auc_max:
            continue
        out[f"RRA@{t}"] = float((rot < float(t)).mean())
        out[f"RTA@{t}"] = float((trans < float(t)).mean())
    return out


def window_metrics(pred_depths, gt_depths, pred_poses, gt_poses):
    """
    Metrics of one window.

    Depth metrics are averaged over the frames (predictions are resized to the ground truth). ATE and RPE use
    the Sim(3)-aligned trajectory; the pairwise pose errors are returned as ``pose_pair_errors`` for the
    scene-level AUC.

    Args:
        pred_depths, gt_depths: Per-frame depth maps (ground truth may be None).
        pred_poses, gt_poses: Camera-to-world poses [S, 4, 4], or None.

    Returns:
        Dict of metrics.
    """
    result = {}
    per_frame = []
    for pred, gt in zip(pred_depths, gt_depths):
        if gt is None:
            continue
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))
        m = depth_metrics(pred, gt)
        if m:
            per_frame.append(m)
    if per_frame:
        for key in DEPTH_KEYS:
            result[key] = np.mean([m[key] for m in per_frame])
        for key in ("w_abs_rel", "w_rmse"):
            values = [m[key] for m in per_frame if key in m]
            if values:
                result[key] = np.mean(values)

    if pred_poses is not None and gt_poses is not None:
        result["pose_pair_errors"] = pairwise_pose_errors(pred_poses, np.asarray(gt_poses))
        aligned = sim3_align(pred_poses, gt_poses)
        if aligned is not None:
            result["ate"] = ate(aligned, gt_poses)
            result["rpe_t"], result["rpe_r"] = rpe(aligned, gt_poses)
    return result


def scene_metrics(window_results):
    """Mean of each metric over the windows; AUC@30, RRA@t and RTA@t use the frame pairs of all windows."""
    out = {}
    for key in METRIC_KEYS:
        values = [w[key] for w in window_results if key in w]
        if values:
            out[key] = float(np.mean(values))
    pair_errors = [e for w in window_results for e in w.get("pose_pair_errors", [])]
    auc = pose_auc(pair_errors)
    if auc is not None:
        out.update(auc)
    return out


def mean_metrics(metric_dicts):
    """Mean of each metric over the dicts that report it."""
    out = {}
    for key in METRIC_KEYS:
        values = [m[key] for m in metric_dicts if m.get(key) is not None]
        if values:
            out[key] = float(np.mean(values))
    return out
