"""
collector.py

Synchronized sensor collection and dataset writing for CARLA.

Responsibilities
----------------
1. Wait for the required sensors to produce the requested CARLA frame.
2. Convert raw CARLA sensor data to NumPy arrays where necessary.
3. Save synchronized sensor data to disk.

Canonical run: full rig -> stereo RGB to the condition directory, every GT
modality to geometry/. Weather replay: RGB-only rig, condition_root only, so
nothing but rgb_left / rgb_right can be written.

Output layout
-------------
Paired route-centric layout (see src/data/layout.py):

    geometry_root/            (shared by every weather condition)
    +- disparity/ (uint16 PNG, px * 256, from the depth sensor) optical_flow/ semantic/
    +- lidar/ (float32 (N,4)) lidar_channel/ (uint8 (N,), row-aligned)
    +- radar/ (float32 (N,4) ego frame, all 3 radars) radar_sensor_id/ (uint8 (N,), row-aligned)

    condition_root/           (weather-specific)
    +- rgb_left/
    +- rgb_right/

Legacy flat mode (sequence_root=...) writes everything into one directory.

Example:
dataset/Town01/route_0/geometry/
dataset/Town01/route_0/conditions/day_clear/
"""

import os
import queue
import time

import numpy as np

from src.data.disparity_io import (
    CARLA_DEPTH_FAR_M,
    DISPARITY_EXTENSION,
    depth_to_disparity,
    disparity_calibration,
    save_disparity_png,
)
from src.data.layout import geometry_modalities_for_sensors
from src.data.lidar_io import (
    apply_lidar_mask,
    lidar_measurement_channel_ids,
    save_lidar_frame,
)
from src.data.radar_io import (
    RADAR_SENSOR_ORDER,
    save_radar_frame,
    unify_radar_frame,
)
from src.sensors.lidar import create_lidar_transform
from src.sensors.radar import create_radar_transform
from src.sensors.sensor_rig import RADAR_RIG_SPECS

# ============================================================
# Synchronization
# ============================================================

def wait_for_frame(
    sensor_queue,
    target_frame,
    timeout=10.0,
    sensor_name="unknown",
    stats=None,
):
    """
    Wait until a sensor produces exactly target_frame.

    Older frames are discarded.

    If the sensor jumps past target_frame, collection fails
    because strict frame synchronization has been violated.

    Parameters
    ----------
    sensor_queue:
        queue.Queue receiving CARLA sensor data.

    target_frame:
        Required CARLA frame number.

    timeout:
        Maximum total waiting time in seconds.

    sensor_name:
        Sensor identifier used in error messages.

    stats:
        Optional dict counting "stale_discarded" / "timeouts" /
        "skipped_frames" (diagnostics only).

    Returns
    -------
    CARLA sensor data corresponding exactly to target_frame.
    """

    deadline = time.monotonic() + timeout

    def count(key):
        if stats is not None:
            stats[key] = stats.get(key, 0) + 1

    while True:

        remaining = deadline - time.monotonic()

        if remaining <= 0.0:
            count("timeouts")
            raise RuntimeError(
                f"Timeout waiting for sensor "
                f"'{sensor_name}' at CARLA frame "
                f"{target_frame}."
            )

        try:
            data = sensor_queue.get(
                timeout=remaining
            )

        except queue.Empty as exc:
            count("timeouts")
            raise RuntimeError(
                f"Timeout waiting for sensor "
                f"'{sensor_name}' at CARLA frame "
                f"{target_frame}."
            ) from exc

        # Discard stale frames.
        if data.frame < target_frame:
            count("stale_discarded")
            continue

        # Exact synchronization.
        if data.frame == target_frame:
            return data

        # Sensor skipped the requested frame.
        count("skipped_frames")
        raise RuntimeError(
            f"Sensor '{sensor_name}' skipped "
            f"CARLA frame {target_frame}. "
            f"Received frame {data.frame}."
        )


# ============================================================
# Sensor conversion
# ============================================================

def depth_to_numpy(data):
    """
    Convert CARLA raw depth image into depth in meters.

    CARLA encodes normalized depth into 24 bits:

        normalized =
            (R + G * 256 + B * 256^2)
            / (256^3 - 1)

        depth_m = normalized * 1000

    Sky / no-hit (all-ones code) decodes to exactly CARLA_DEPTH_FAR_M.
    """

    image = np.frombuffer(
        data.raw_data,
        dtype=np.uint8,
    ).reshape(
        (
            data.height,
            data.width,
            4,
        )
    )

    # CARLA raw buffer is BGRA.
    b = image[:, :, 0].astype(
        np.float32
    )

    g = image[:, :, 1].astype(
        np.float32
    )

    r = image[:, :, 2].astype(
        np.float32
    )

    normalized = (
        r
        + g * 256.0
        + b * 65536.0
    ) / 16777215.0

    depth = normalized * CARLA_DEPTH_FAR_M

    return depth.astype(
        np.float32,
        copy=False,
    )


def optical_flow_to_numpy(data):
    """
    Convert CARLA optical flow measurement into
    an H x W x 2 float32 array.
    """

    flow = np.frombuffer(
        data.raw_data,
        dtype=np.float32,
    ).reshape(
        (
            data.height,
            data.width,
            2,
        )
    )

    return flow.copy()


def semantic_to_numpy(data):
    """
    Convert CARLA raw semantic segmentation image
    into an H x W uint8 class-ID map.

    CARLA raw semantic segmentation stores the
    semantic tag in the red channel of the BGRA image.
    """

    image = np.frombuffer(
        data.raw_data,
        dtype=np.uint8,
    ).reshape(
        (
            data.height,
            data.width,
            4,
        )
    )

    # BGRA buffer:
    # channel 2 = R = semantic class/tag ID
    semantic = image[:, :, 2]

    return semantic.copy()


def lidar_to_numpy(data):
    """
    Convert CARLA LiDAR measurement into N x 4:

        [x, y, z, intensity]
    """

    points = np.frombuffer(
        data.raw_data,
        dtype=np.float32,
    ).reshape(
        (-1, 4)
    )

    return points.copy()


def lidar_channel_to_numpy(data, num_points, expected_channels=None):
    """
    CARLA-native channel id of every point of lidar_to_numpy(data), uint8
    (num_points,), row-aligned with it (0 = upper_fov beam, C-1 = lower_fov
    beam). Built from data.get_point_count(c): the raw buffer is
    channel-major. Raises ValueError when the counts do not add up to
    num_points. See src/data/lidar_io.py.
    """

    return lidar_measurement_channel_ids(
        data,
        num_points,
        expected_channels=expected_channels,
    )


def lidar_roi_mask(
    points,
    T_ego_from_lidar,
    cfg,
):
    """
    Boolean (N,) mask of the LiDAR points inside the ego-frame rectangular
    ROI (see filter_lidar_roi). Apply it to every array row-aligned with
    points (lidar_channel).
    """

    if len(points) == 0:
        return np.zeros(0, dtype=bool)

    # --------------------------------------------------------
    # LiDAR local -> Ego
    # --------------------------------------------------------

    xyz_lidar = points[:, :3].astype(
        np.float64,
        copy=False,
    )

    ones = np.ones(
        (len(points), 1),
        dtype=np.float64,
    )

    xyz1_lidar = np.concatenate(
        [xyz_lidar, ones],
        axis=1,
    )

    xyz1_ego = (
        T_ego_from_lidar
        @ xyz1_lidar.T
    ).T

    xyz_ego = xyz1_ego[:, :3]

    # --------------------------------------------------------
    # Rectangular ROI in ego frame
    # --------------------------------------------------------

    x_ego = xyz_ego[:, 0]
    y_ego = xyz_ego[:, 1]

    return (
        (x_ego >= cfg.SENSOR.LIDAR.ROI_FRONT_MIN)
        & (x_ego <= cfg.SENSOR.LIDAR.ROI_FRONT_MAX)
        & (np.abs(y_ego) <= cfg.SENSOR.LIDAR.ROI_SIDE)
    )


def filter_lidar_roi(
    points,
    T_ego_from_lidar,
    cfg,
):
    """
    Filter LiDAR points using an ego-frame rectangular ROI.

    ROI:
        x_ego: [ROI_FRONT_MIN, ROI_FRONT_MAX]
        y_ego: [-ROI_SIDE, +ROI_SIDE]

    Notes
    -----
    - Input/output points remain in the LiDAR sensor frame:
        [x_lidar, y_lidar, z_lidar, intensity]

    - Ego coordinates are used only for ROI selection.
    """

    if len(points) == 0:
        return points

    # Keep original LiDAR-frame coordinates.
    return points[lidar_roi_mask(points, T_ego_from_lidar, cfg)]


def radar_to_numpy(data):
    """
    Convert CARLA radar detections into N x 4:

        [x, y, z, radial_velocity]

    in that radar's own sensor frame. Radar azimuth and altitude are
    expressed in radians. save_frame() then moves x/y/z to the ego frame
    and merges the three radars (src/data/radar_io.py).
    """

    points = []

    for detection in data:

        depth = detection.depth
        azimuth = detection.azimuth
        altitude = detection.altitude
        velocity = detection.velocity

        x = (
            depth
            * np.cos(altitude)
            * np.cos(azimuth)
        )

        y = (
            depth
            * np.cos(altitude)
            * np.sin(azimuth)
        )

        z = (
            depth
            * np.sin(altitude)
        )

        points.append(
            [
                x,
                y,
                z,
                velocity,
            ]
        )

    return np.asarray(
        points,
        dtype=np.float32,
    ).reshape(
        -1,
        4,
    )


# ============================================================
# Collector
# ============================================================

class Collector:
    """
    Synchronized CARLA sensor collector.

    Parameters
    ----------
    rig:
        SensorRig instance.

        Expected queue names:

            rgb_left
            rgb_right
            depth
            optical_flow
            semantic
            lidar
            radar
            radar_front_left
            radar_front_right

    sequence_root:
        Legacy flat mode: one directory receiving every modality.

    geometry_root:
        Directory receiving weather-independent modalities (depth,
        optical flow, semantic, LiDAR, radar). None disables saving them.

    condition_root:
        Directory receiving weather-specific modalities (rgb_left,
        rgb_right). None disables saving them.

    required_sensors:
        Sensors that must produce every frame. Defaults to the full rig
        (canonical run); weather replay passes only rgb_left / rgb_right and
        no geometry_root, so it can only ever write stereo RGB. The
        detection profile passes the full rig minus optical_flow: only
        optical_flow may be omitted from the geometry modalities (no
        optical_flow/ directory is created or written then).

    timeout:
        Maximum waiting time for each synchronized frame.

    disparity:
        calibration.json "disparity" block (src/data/disparity_io.py
        disparity_calibration) whose fx_px / baseline_m convert the depth
        sensor's metric depth into the stored disparity. None -> derived
        from cfg alone (no live calibration cross-check). Must be
        rectified.
    """

    RADAR_SENSORS = RADAR_SENSOR_ORDER

    RGB_SENSORS = (
        "rgb_left",
        "rgb_right",
    )

    GEOMETRY_SENSORS = (
        "depth",
        "optical_flow",
        "semantic",
        "lidar",
    ) + RADAR_SENSORS

    REQUIRED_SENSORS = RGB_SENSORS + GEOMETRY_SENSORS

    def __init__(
        self,
        rig,
        sequence_root=None,
        cfg=None,
        timeout=10.0,
        geometry_root=None,
        condition_root=None,
        required_sensors=None,
        disparity=None,
    ):
        self.rig = rig
        self.cfg = cfg

        if sequence_root is not None:
            if geometry_root is not None or condition_root is not None:
                raise ValueError(
                    "Pass either sequence_root (flat) or "
                    "geometry_root/condition_root, not both."
                )

            geometry_root = sequence_root
            condition_root = sequence_root

        self.geometry_root = (
            os.path.abspath(geometry_root) if geometry_root is not None else None
        )
        self.condition_root = (
            os.path.abspath(condition_root) if condition_root is not None else None
        )

        self.required_sensors = tuple(
            required_sensors if required_sensors is not None else self.REQUIRED_SENSORS
        )

        # Geometry modalities written under geometry_root. Identical to
        # GEOMETRY_SENSORS for the canonical (default) rig; only
        # optical_flow is optional (detection profile).
        self.geometry_sensors = tuple(
            name for name in self.GEOMETRY_SENSORS
            if name in self.required_sensors or name != "optical_flow"
        )
        self.save_optical_flow = "optical_flow" in self.geometry_sensors

        self.timeout = float(
            timeout
        )

        lidar_transform = create_lidar_transform(
            cfg
        )

        self.T_ego_from_lidar = np.array(
            lidar_transform.get_matrix(),
            dtype=np.float64,
        )

        # Same attach transforms SensorRig spawns the radars with
        # (RADAR_RIG_SPECS cfg attributes).
        self.T_ego_from_radar = {
            name: np.array(
                create_radar_transform(getattr(cfg.SENSOR, cfg_attr)).get_matrix(),
                dtype=np.float64,
            )
            for name, cfg_attr in RADAR_RIG_SPECS
        }

        self.disparity = (
            disparity
            if disparity is not None or self.geometry_root is None
            else disparity_calibration({}, cfg)
        )

        if disparity is not None and not disparity["rectified"]:
            raise ValueError(
                "Stereo rig is not a rectified horizontal pair; refusing to "
                "store d = fx * B / Z disparity: "
                f"{disparity['rectification_errors']}"
            )

        self.dirs = {}
        self.sync_stats = {}

        self._validate_rig()
        self._prepare_output()


    # ========================================================
    # Initialization
    # ========================================================

    def _validate_rig(self):
        """
        Verify that all required sensor queues exist.
        """

        missing = [
            name
            for name in self.required_sensors
            if name not in self.rig.queues
        ]

        if self.geometry_root is not None:
            missing += [
                name
                for name in self.geometry_sensors
                if name not in self.required_sensors and name not in missing
            ]

        if missing:
            raise ValueError(
                "SensorRig is missing required "
                f"sensor queues: {missing}"
            )


    def _prepare_output(self):
        """
        Create output directories.

        RGB goes to condition_root, everything else to geometry_root.
        """

        for root, names in (
            (self.condition_root, self.RGB_SENSORS),
            (self.geometry_root, self.geometry_sensors),
        ):

            if root is None:
                continue

            # lidar -> lidar/ + lidar_channel/ (written by the LiDAR path).
            for name in geometry_modalities_for_sensors(names):

                path = os.path.join(
                    root,
                    name,
                )

                os.makedirs(
                    path,
                    exist_ok=True,
                )

                self.dirs[name] = path


    # ========================================================
    # Collection
    # ========================================================

    def collect_frame(
        self,
        carla_frame,
    ):
        """
        Collect exactly one synchronized packet.

        All required sensors must produce the same
        CARLA frame.
        """

        packet = {}

        for name in self.required_sensors:

            sensor_queue = (
                self.rig.queues[name]
            )

            packet[name] = (
                wait_for_frame(
                    sensor_queue=sensor_queue,
                    target_frame=carla_frame,
                    timeout=self.timeout,
                    sensor_name=name,
                    stats=self.sync_stats,
                )
            )

        # ----------------------------------------------------
        # Defensive synchronization verification
        # ----------------------------------------------------

        frames = {
            name: data.frame
            for name, data in packet.items()
        }

        unique_frames = set(
            frames.values()
        )

        if len(unique_frames) != 1:

            raise RuntimeError(
                "Sensor frame mismatch detected: "
                f"{frames}"
            )

        actual_frame = next(
            iter(unique_frames)
        )

        if actual_frame != carla_frame:

            raise RuntimeError(
                f"Expected CARLA frame "
                f"{carla_frame}, "
                f"but synchronized packet is "
                f"frame {actual_frame}."
            )

        return packet


    # ========================================================
    # Saving
    # ========================================================

    def save_frame(
        self,
        local_frame_id,
        packet,
    ):
        """
        Save one synchronized sensor packet.

        RGB is written when condition_root is set; the geometry
        modalities are written when geometry_root is set (the packet must
        then contain every geometry sensor).
        """

        frame_name = (
            f"{int(local_frame_id):06d}"
        )

        summary = {
            "frame_id": int(
                local_frame_id
            ),

            "carla_frame": int(
                packet["rgb_left"].frame
            ),

            "timestamp": float(
                packet["rgb_left"].timestamp
            ),
        }

        # ----------------------------------------------------
        # RGB (weather-specific)
        # ----------------------------------------------------

        if self.condition_root is not None:

            for name in self.RGB_SENSORS:

                packet[name].save_to_disk(
                    os.path.join(
                        self.dirs[name],
                        f"{frame_name}.png",
                    )
                )

        if self.geometry_root is None:
            return summary

        # ----------------------------------------------------
        # Geometry / GT conversion (shared across weather)
        # ----------------------------------------------------

        depth = depth_to_numpy(
            packet["depth"]
        )

        flow = (
            optical_flow_to_numpy(packet["optical_flow"])
            if self.save_optical_flow
            else None
        )

        semantic = semantic_to_numpy(
            packet["semantic"]
        )

        lidar_raw = lidar_to_numpy(
            packet["lidar"]
        )

        # Channel ids are built from the raw (pre-ROI) packet ordering, then
        # the same ROI mask selects the same rows of both arrays.
        lidar_channel_raw = lidar_channel_to_numpy(
            packet["lidar"],
            len(lidar_raw),
            expected_channels=self.cfg.SENSOR.LIDAR.CHANNELS,
        )

        lidar, lidar_channel = apply_lidar_mask(
            lidar_raw,
            lidar_channel_raw,
            lidar_roi_mask(
                lidar_raw,
                self.T_ego_from_lidar,
                self.cfg,
            ),
        )

        # 3 radars -> one ego-frame point set + row-aligned sensor ids.
        radar_arrays = {
            name: radar_to_numpy(packet[name])
            for name in self.RADAR_SENSORS
        }

        radar, radar_sensor_id = unify_radar_frame(
            radar_arrays,
            self.T_ego_from_radar,
        )

        # ----------------------------------------------------
        # Save arrays
        # ----------------------------------------------------

        # Metric depth is stored only as disparity (left camera reference).
        disparity_u16 = save_disparity_png(
            os.path.join(
                self.dirs["disparity"],
                f"{frame_name}{DISPARITY_EXTENSION}",
            ),
            depth_to_disparity(
                depth,
                self.disparity["fx_px"],
                self.disparity["baseline_m"],
            ),
        )

        save_lidar_frame(
            os.path.join(
                self.dirs["lidar"],
                f"{frame_name}.npy",
            ),
            os.path.join(
                self.dirs["lidar_channel"],
                f"{frame_name}.npy",
            ),
            lidar,
            lidar_channel,
            num_channels=self.cfg.SENSOR.LIDAR.CHANNELS,
        )

        for name, array in (
            ("optical_flow", flow),
            ("semantic", semantic),
        ):
            if array is None:
                continue

            np.save(
                os.path.join(
                    self.dirs[name],
                    f"{frame_name}.npy",
                ),
                array,
            )

        save_radar_frame(
            os.path.join(
                self.dirs["radar"],
                f"{frame_name}.npy",
            ),
            os.path.join(
                self.dirs["radar_sensor_id"],
                f"{frame_name}.npy",
            ),
            radar,
            radar_sensor_id,
        )

        # ----------------------------------------------------
        # Result summary
        # ----------------------------------------------------

        summary.update({
            "depth_shape": tuple(
                depth.shape
            ),

            "disparity_valid_ratio": float(
                np.mean(disparity_u16 > 0)
            ),

            "flow_shape": (
                tuple(flow.shape) if flow is not None else None
            ),

            "semantic_shape": tuple(
                semantic.shape
            ),

            "lidar_points_raw": int(
                len(lidar_raw)
            ),

            "lidar_points": int(
                len(lidar)
            ),

            "lidar_channel_points": int(
                len(lidar_channel)
            ),

            # Unified radar/ rows (all 3 radars) and the per-radar split.
            "radar_points": int(
                len(radar)
            ),

            "radar_points_by_sensor": {
                name: int(len(array))
                for name, array in radar_arrays.items()
            },
        })

        return summary


    def collect_and_save(
        self,
        local_frame_id,
        carla_frame,
    ):
        """
        Collect and immediately save one synchronized frame.
        """

        packet = self.collect_frame(
            carla_frame
        )

        return self.save_frame(
            local_frame_id,
            packet,
        )


    # ========================================================
    # Flush / Close
    # ========================================================

    def flush(self):
        """
        Flush CSV streams to disk.

        No-op: Collector currently writes only image/array frames,
        which are saved synchronously in save_frame(). Kept for
        interface symmetry with MetadataWriter.
        """

    def close(self):
        """
        Flush and close open resources.

        No-op: Collector currently holds no open file handles.
        Kept for interface symmetry with MetadataWriter.
        """


    # ========================================================
    # Context manager
    # ========================================================

    def __enter__(self):
        return self


    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.close()