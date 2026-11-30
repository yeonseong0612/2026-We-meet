"""
Camera-valid decision from already-measured projection metrics (clipped
bbox pixel size, image_fraction, visible_fraction, visible_area_px).

Shared by AnnotationWriter._compute_camera_validity (src/data/annotation.py,
live) and scripts/tools/recompute_annotation_validity.py (offline re-judging
of stored labels/object_3d JSON). No carla import, so the offline tool runs
without the CARLA PythonAPI.

Early-exit reasons decided before these metrics exist (projection_invalid,
outside_fov, too_truncated = zero-pixel clipped box) are NOT handled here.
"""

# Reasons decided before visible_fraction / visible_area_px are measured
# (their stored metrics are placeholders); never re-judged offline.
PRE_MEASUREMENT_REJECT_REASONS = ("projection_invalid", "outside_fov", "too_truncated")

# Reasons this module can produce (None = camera_valid).
BBOX_TOO_SMALL = "bbox_too_small"            # Rule A
BBOX_TRUNCATED_SMALL = "bbox_truncated_small"  # Rule B
TOO_OCCLUDED = "too_occluded"
TOO_SMALL = "too_small"


def classify_camera_validity(bbox_width_px, bbox_height_px, image_fraction,
                             visible_fraction, visible_area_px, annotation_cfg):
    """
    Returns (camera_valid, invalid_reason). Precedence (first match wins):

      Rule A  min_dim < MIN_BBOX_DIM_PX                          -> bbox_too_small
      Rule B  image_fraction < TRUNCATED_MIN_IMAGE_FRACTION
              AND min_dim < TRUNCATED_MIN_BBOX_DIM_PX            -> bbox_truncated_small
              visible_fraction < MIN_VISIBLE_FRACTION            -> too_occluded
              visible_area_px < MIN_VISIBLE_AREA_PX              -> too_small

    min_dim = min(bbox_width_px, bbox_height_px). All thresholds are strict
    less-than (exactly the threshold is kept).
    """

    min_dim = min(bbox_width_px, bbox_height_px)

    if min_dim < annotation_cfg.MIN_BBOX_DIM_PX:
        return False, BBOX_TOO_SMALL

    if (
        image_fraction < annotation_cfg.TRUNCATED_MIN_IMAGE_FRACTION
        and min_dim < annotation_cfg.TRUNCATED_MIN_BBOX_DIM_PX
    ):
        return False, BBOX_TRUNCATED_SMALL

    if visible_fraction < annotation_cfg.MIN_VISIBLE_FRACTION:
        return False, TOO_OCCLUDED

    if visible_area_px < annotation_cfg.MIN_VISIBLE_AREA_PX:
        return False, TOO_SMALL

    return True, None
