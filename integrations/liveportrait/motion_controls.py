"""Optional controls for JoyVASA motion in the absolute-motion renderer."""

import copy
import numpy as np

EYE_POINTS = (11, 13, 15, 16, 18)
LIP_POINTS = (6, 12, 14, 17, 19, 20)


def control_motion(sequence, source_info, source_rotation, *, eye_lock=False,
                   lip_gain=1.0, pose_weight=1.0):
    """Preserve source eyes, scale lip variation, and blend head rotation.

    The renderer must use absolute motion. Lip gain is centered on the mean
    expression of this segment, so it changes the variation around that mean.
    """
    if not 0 <= lip_gain <= 3 or not 0 <= pose_weight <= 1:
        raise ValueError("lip_gain must be in [0, 3] and pose_weight in [0, 1]")
    result = copy.deepcopy(sequence)
    frames = result["motion"]
    if not frames:
        return result
    mean_exp = np.mean(np.stack([frame["exp"] for frame in frames]), axis=0)
    for frame in frames:
        exp = frame["exp"]
        if lip_gain != 1:
            exp[:, LIP_POINTS, :] = (mean_exp[:, LIP_POINTS, :] + lip_gain *
                                      (exp[:, LIP_POINTS, :] - mean_exp[:, LIP_POINTS, :]))
        if eye_lock:
            exp[:, EYE_POINTS, :] = source_info["exp"][:, EYE_POINTS, :]
        if pose_weight != 1:
            mixed = (1 - pose_weight) * source_rotation + pose_weight * frame["R"]
            u, _, vh = np.linalg.svd(mixed)
            correction = np.eye(3, dtype=mixed.dtype)[None].repeat(len(mixed), axis=0)
            correction[:, 2, 2] = np.linalg.det(u @ vh)
            frame["R"] = (u @ correction @ vh).astype(np.float32)
    return result
