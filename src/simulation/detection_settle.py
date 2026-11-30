"""
detection_settle.py

Hidden render-settle ticks for the detection PER_FRAME_RANDOMIZATION policy.

Cameras only render on ticks where their sensor_tick (cfg.RECORDING.
SAMPLE_INTERVAL_SECONDS = 0.1 s) has elapsed (CARLA ASensor::Tick ->
ReadyToTick -> PostPhysTick -> CaptureScene), i.e. every second 20 Hz tick:
the ordinary non-record tick between two record ticks never renders. With a
full respawn per frame, the capture's temporal history (TAA,
bAlwaysPersistRenderingState) therefore comes from the previous frame's
completely different object set.

run_settle_ticks() runs N extra world ticks right after reconfigure(). Objects
are static (physics off), so every sensor render inside them (one per stride,
N / stride renders) sees the exact configuration the next record tick
captures. The ego keeps physics ON (set_simulate_physics(True) recreates the
PhysX drivetrain -- verified: the ego then never pulls away): before each
settle tick it is placed one tick of motion behind its record pose R with its
own velocity, so the tick's render happens at ~R -- the same camera pose /
motion-blur displacement the next capture would see without settle ticks --
and afterwards R, velocity and control are restored exactly. N must be a
multiple of the record stride: sensors fire on simulated time, so any other N
shifts the sensor phase off the record ticks (verified on CARLA 0.9.15 --
N=3 makes the cameras fire on the non-record tick instead). The tick length
is not changed: world.apply_settings() in synchronous mode advances the
server by extra frames. Settle-tick sensor data is never saved (the next
collect_frame() discards older frames); the frame index and the recording
loop's simulation_tick_idx do not advance, and the caller subtracts
sim_seconds from recorded timestamps.
"""

import time

import carla


def validate_settle_ticks(num_ticks, record_stride):
    num_ticks = int(num_ticks)

    if num_ticks < 0 or num_ticks % int(record_stride) != 0:
        raise ValueError(
            f"PER_FRAME_SETTLE_TICKS={num_ticks} must be a non-negative multiple "
            f"of the record stride ({record_stride}): sensors fire every "
            f"stride ticks, any other count moves their capture off the "
            f"record ticks."
        )

    return num_ticks


def rewound_transform(transform, velocity, angular_velocity, delta_seconds):
    """transform moved back by one tick of the given (linear, yaw) motion."""

    dt = float(delta_seconds)
    location = transform.location
    rotation = transform.rotation
    return carla.Transform(
        carla.Location(
            x=location.x - velocity.x * dt,
            y=location.y - velocity.y * dt,
            z=location.z - velocity.z * dt,
        ),
        carla.Rotation(
            pitch=rotation.pitch,
            yaw=rotation.yaw - angular_velocity.z * dt,
            roll=rotation.roll,
        ),
    )


def run_settle_ticks(world, ego, num_ticks, delta_seconds):
    """
    Returns {"ticks", "sim_seconds", "wall_seconds", "carla_frames"}.
    num_ticks <= 0 is a no-op (production default).
    """

    num_ticks = int(num_ticks)

    if num_ticks <= 0:
        return {"ticks": 0, "sim_seconds": 0.0, "wall_seconds": 0.0, "carla_frames": []}

    start = time.perf_counter()

    transform = ego.get_transform()
    velocity = ego.get_velocity()
    angular_velocity = ego.get_angular_velocity()
    control = ego.get_control()
    rewind = rewound_transform(transform, velocity, angular_velocity, delta_seconds)

    carla_frames = []

    try:
        for _ in range(num_ticks):
            ego.set_transform(rewind)
            ego.set_target_velocity(velocity)
            ego.set_target_angular_velocity(angular_velocity)
            ego.apply_control(control)
            carla_frames.append(int(world.tick()))
    finally:
        ego.set_transform(transform)
        ego.set_target_velocity(velocity)
        ego.set_target_angular_velocity(angular_velocity)
        ego.apply_control(control)

    return {
        "ticks": num_ticks,
        "sim_seconds": num_ticks * float(delta_seconds),
        "wall_seconds": time.perf_counter() - start,
        "carla_frames": carla_frames,
    }
