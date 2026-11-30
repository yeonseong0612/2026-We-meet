"""Planar ego collision prediction without CARLA or NumPy dependencies.

Translation is swept continuously over one update interval, so an obstacle
between the start and end poses cannot be skipped. Angular motion is covered
by a conservative rotation envelope. Prediction assumes the measured linear
and angular velocities stay constant over that interval.
"""

import math


def swept_obb_overlap(moving, stationary, displacement=(0.0, 0.0),
                      margin=0.0, yaw_change_deg=0.0, rotation_radius=None):
    """Whether two footprints can touch during a linear sweep.

    OBBs are (center_x, center_y, yaw_degrees, half_length, half_width).
    Both footprints receive ``margin`` per side. The moving footprint is
    additionally inflated to enclose its rotation throughout the interval.
    Touching counts as collision. This is a conservative 2D prediction,
    not a CARLA physics collision query or an indefinite route-clearance test.
    """
    values = tuple(moving) + tuple(stationary) + tuple(displacement)
    if not all(math.isfinite(float(v)) for v in values + (margin, yaw_change_deg)):
        raise ValueError("Collision geometry must be finite")
    if margin < 0 or min(moving[3:5] + stationary[3:5]) < 0:
        raise ValueError("Collision extents and margin must be non-negative")

    radius = math.hypot(moving[3], moving[4]) if rotation_radius is None else float(rotation_radius)
    if not math.isfinite(radius) or radius < math.hypot(moving[3], moving[4]):
        raise ValueError("Rotation radius must cover the moving footprint")
    angle = min(abs(math.radians(yaw_change_deg)), math.pi)
    rotation_pad = 2.0 * radius * math.sin(angle * 0.5)

    def axes(box):
        yaw = math.radians(box[2])
        return ((math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw)))

    moving_axes, stationary_axes = axes(moving), axes(stationary)

    def dot(a, b):
        return a[0] * b[0] + a[1] * b[1]

    def projected_radius(box, box_axes, axis, pad):
        return ((box[3] + pad) * abs(dot(box_axes[0], axis))
                + (box[4] + pad) * abs(dot(box_axes[1], axis)))

    enter, leave = 0.0, 1.0
    separation = (stationary[0] - moving[0], stationary[1] - moving[1])
    for axis in moving_axes + stationary_axes:
        radius_sum = (projected_radius(moving, moving_axes, axis, margin + rotation_pad)
                      + projected_radius(stationary, stationary_axes, axis, margin))
        center = dot(separation, axis)
        speed = dot(displacement, axis)
        if abs(speed) < 1e-12:
            if abs(center) > radius_sum:
                return False
            continue
        a, b = (center - radius_sum) / speed, (center + radius_sum) / speed
        enter, leave = max(enter, min(a, b)), min(leave, max(a, b))
        if enter > leave:
            return False
    return True
