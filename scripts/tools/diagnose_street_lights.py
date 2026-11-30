"""
diagnose_street_lights.py

Separates "the street lights are OFF" from "they are ON but look dark", on a
live CARLA server, for one recorded frame of an existing route.

Runs (each in a freshly loaded world, same world state / ego pose / rig /
settle ticks):

    A           day_clear -> night_clear -> night_rain -> night_fog
    B           night_fog -> night_rain -> night_clear -> day_clear
    standalone  night_clear only

Per condition it records the runtime weather, the Street light state read
through a NEW client (a client's own LightManager cache also shows its own
buffered changes, so only a fresh client reports the server's state) before
and after world.set_weather(), after 1 / 5 ticks and at capture, and the
captured RGB. For night conditions it then forces the lights off and on at
the same pose: if the state changes and the image does not, the lights are
out of view or not what renders.

--policies map measures CARLA's own behaviour (the bug), --policies explicit
the fix. The route is only read; everything goes to a NEW --output-dir.

This reloads the map: it must run on a dedicated server. It refuses a server
in synchronous mode or with vehicles / sensors alive.
"""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


SEQUENCES = {
    "A": ["day_clear", "night_clear", "night_rain", "night_fog"],
    "B": ["night_fog", "night_rain", "night_clear", "day_clear"],
    "standalone": ["night_clear"],
}
WARMUP_TICKS = 20
LAMP_VIEW_RADIUS_M = 80.0

# Mean abs 0-255 RGB change from toggling the lights that counts as visible.
TOGGLE_VISIBLE_DIFFERENCE = 0.05
# Mean luminance below which a frame counts as dark.
DARK_MEAN_LUMINANCE = 15.0


# ------------------------------------------------------------------
# Interpretation (pure)
# ------------------------------------------------------------------

def light_state_label(probe):
    """ON / OFF / MIXED / NONE from one light-state probe."""

    if not probe or not probe.get("total"):
        return "NONE"
    if probe["on"] == probe["total"]:
        return "ON"
    if probe["on"] == 0:
        return "OFF"

    return "MIXED"


def interpret(runs):
    """
    runs: {sequence: {condition: record}} measured with policy "map". Each
    hypothesis is True / False, or None when the runs cannot decide it.
    """

    def state(sequence, condition, probe="before_capture"):
        record = runs.get(sequence, {}).get(condition)
        return None if record is None else light_state_label(record["probes"].get(probe))

    night_clear = {name: state(name, "night_clear") for name in SEQUENCES}
    known = {value for value in night_clear.values() if value is not None}
    records = [runs[name]["night_clear"] for name in SEQUENCES if "night_clear" in runs.get(name, {})]
    other_night_on = all(
        state(sequence, condition) == "ON"
        for sequence in ("A", "B")
        for condition in ("night_rain", "night_fog")
    )

    toggled = [r["toggle"] for r in records if r.get("toggle")]
    state_on = bool(known) and known == {"ON"}
    in_view = any(r["probes"]["before_capture"].get("in_view", 0) > 0 for r in records)
    visible = any(t["mean_abs_difference"] >= TOGGLE_VISIBLE_DIFFERENCE for t in toggled)
    dark = bool(records) and all(r["image"]["mean_luminance"] < DARK_MEAN_LUMINANCE for r in records)

    return {
        "night_clear_light_state": night_clear,
        "night_clear_weather_itself": (
            night_clear["standalone"] in ("OFF", "MIXED") and other_night_on
            if night_clear["standalone"] is not None else None
        ),
        "previous_condition_state_leaks": len(known) > 1 if len(known) else None,
        "late_update_after_weather_change": any(
            light_state_label(r["probes"].get("tick_1")) != "ON"
            and light_state_label(r["probes"].get("before_capture")) == "ON"
            for r in records
        ) if records else None,
        "light_manager_vs_rendered_mismatch": (
            state_on and in_view and not visible if toggled else None
        ),
        "on_but_dark_exposure": state_on and visible and dark if toggled else None,
    }


# ------------------------------------------------------------------
# Live measurement
# ------------------------------------------------------------------

def read_lights(carla, args, ego_location=None):
    """Street light state as the server reports it, through a new client."""

    from src.simulation.street_lights import light_counts

    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)
    lights = client.get_world().get_lightmanager().get_all_lights(carla.LightGroup.Street)
    counts = light_counts(lights)
    intensities = [float(light.intensity) for light in lights]
    counts["intensity_min"] = min(intensities) if intensities else None
    counts["intensity_max"] = max(intensities) if intensities else None

    if ego_location is not None:
        near = [light for light in lights if light.location.distance(ego_location) <= LAMP_VIEW_RADIUS_M]
        counts["in_view"] = len(near)
        counts["in_view_on"] = sum(1 for light in near if light.is_on)

    return counts


def image_array(data):
    import numpy as np

    raw = np.frombuffer(data.raw_data, dtype=np.uint8).reshape((data.height, data.width, 4))

    return raw[:, :, :3].astype(np.float32)


def image_metrics(array):
    import numpy as np

    luminance = 0.114 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.299 * array[:, :, 2]

    return {
        "mean_luminance": float(luminance.mean()),
        "p99_luminance": float(np.percentile(luminance, 99)),
        "bright_pixel_ratio": float((luminance > 200).mean()),
    }


def ensure_dedicated_server(world):
    if world.get_settings().synchronous_mode:
        raise SystemExit("Refusing: server is in synchronous mode (another run may own it).")

    busy = len(world.get_actors().filter("vehicle.*")) + len(world.get_actors().filter("sensor.*"))

    if busy:
        raise SystemExit(f"Refusing: {busy} vehicle/sensor actor(s) alive (another run may own this server).")


def render_condition(carla, world, client, reader, frame_state, condition, policy, stride, stem, args):
    from CFG.config import cfg
    from src.data.collector import wait_for_frame
    from src.sensors.sensor_rig import SensorRig
    from src.simulation.replay import WorldStateReplayer, is_night_condition, weather_to_dict
    from src.simulation.street_lights import STREET_LIGHT_POLICY_EXPLICIT, StreetLightController
    from src.simulation.weather import apply_weather

    with open(os.path.join(reader.geometry_root, "sequence.json"), encoding="utf-8") as f:
        detection_mode = json.load(f).get("collection_mode", "canonical") != "canonical"

    ego = frame_state["ego"]["transform"]
    ego_location = carla.Location(x=ego["x"], y=ego["y"], z=ego["z"])
    night = is_night_condition(condition)
    probes = {"before_set_weather": read_lights(carla, args, ego_location)}

    apply_weather(world, condition)
    probes["after_set_weather_no_tick"] = read_lights(carla, args, ego_location)

    replayer = WorldStateReplayer(
        world, client, reader, "vehicle.tesla.model3",
        night_vehicle_lights=night, detection_mode=detection_mode,
    )
    rig = None
    controller = None

    def capture():
        frame = world.tick()
        return {
            name: wait_for_frame(rig.queues[name], frame, timeout=args.timeout, sensor_name=name)
            for name in ("rgb_left", "rgb_right")
        }

    def hold(ticks):
        for _ in range(ticks):
            replayer.apply_frame(frame_state)
            world.tick()

    try:
        replayer.start(frame_state)
        rig = SensorRig(world, replayer.ego, cfg).spawn(profile="replay")

        if policy == STREET_LIGHT_POLICY_EXPLICIT:
            controller = StreetLightController(world, night, carla.LightGroup.Street)
            controller.activate()

        # Same tick parity as replay_condition(): 1 resolve + WARMUP ticks,
        # then the capture tick; extra holds stay a multiple of the stride.
        hold(1)
        probes["tick_1"] = read_lights(carla, args, ego_location)
        hold(4)
        probes["tick_5"] = read_lights(carla, args, ego_location)
        hold(WARMUP_TICKS - 4)
        hold(args.extra_settle_ticks)
        rig.clear_queues()
        replayer.apply_frame(frame_state)
        packet = capture()
        probes["before_capture"] = read_lights(carla, args, ego_location)

        packet["rgb_left"].save_to_disk(f"{stem}_left.png")
        array = image_array(packet["rgb_left"])
        record = {
            "weather": weather_to_dict(world.get_weather()),
            "probes": probes,
            "image": image_metrics(array),
            "controller": controller.summary() if controller is not None else None,
        }

        if night:
            manager = world.get_lightmanager()
            lights = manager.get_all_lights(carla.LightGroup.Street)
            was_on = [light for light in lights if light.is_on]
            manager.set_day_night_cycle(False)
            settle = max(stride, args.toggle_settle_ticks // stride * stride)
            images = {}

            for label, switch in (("off", manager.turn_off), ("on", manager.turn_on)):
                switch(lights)
                hold(settle - 1)
                rig.clear_queues()
                replayer.apply_frame(frame_state)
                packet = capture()
                images[label] = image_array(packet["rgb_left"])
                packet["rgb_left"].save_to_disk(f"{stem}_toggle_{label}_left.png")

            manager.turn_off(lights)
            manager.turn_on(was_on)
            manager.set_day_night_cycle(True)
            record["toggle"] = {
                "mean_abs_difference": float(abs(images["on"] - images["off"]).mean()),
                "max_abs_difference": float(abs(images["on"] - images["off"]).max()),
            }

        return record

    finally:
        if controller is not None:
            controller.restore()
        if rig is not None:
            rig.destroy()
        replayer.destroy_all()
        world.tick()


def run_sequence(carla, client, reader, frame_state, map_name, sequence, conditions, policy, args):
    from CFG.config import cfg
    from src.simulation.environment import disable_static_traffic_objects
    from src.simulation.timing import record_stride_ticks

    world = client.load_world(map_name)
    settings = world.get_settings()
    original = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = cfg.SIMULATION.FIXED_DELTA_SECONDS
    world.apply_settings(settings)
    results = {}

    try:
        disable_static_traffic_objects(world)
        directory = os.path.join(args.output_dir, policy, sequence)
        os.makedirs(directory, exist_ok=True)

        for index, condition in enumerate(conditions):
            print(f"[StreetLightDiag] {policy}/{sequence}: {condition}")
            results[condition] = render_condition(
                carla, world, client, reader, frame_state, condition, policy,
                record_stride_ticks(cfg), os.path.join(directory, f"{index}_{condition}"), args,
            )
            print(f"    {results[condition]['probes']['before_capture']} {results[condition]['image']}")

        return results

    finally:
        world.apply_settings(original)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--route-path", required=True, help="Existing route directory (read only).")
    parser.add_argument("--town", required=True, help="CARLA map name of that route.")
    parser.add_argument("--output-dir", required=True, help="New directory, outside the route.")
    parser.add_argument("--frame-id", type=int, default=0)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=7000)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--policies", nargs="+", default=["map", "explicit"], choices=["map", "explicit"])
    parser.add_argument("--extra-settle-ticks", type=int, default=40, help="Even number of extra ticks before capture.")
    parser.add_argument("--toggle-settle-ticks", type=int, default=20)
    parser.add_argument("--confirm-dedicated-server", action="store_true", required=True,
                        help="Required: this tool reloads the map on --port.")
    args = parser.parse_args()

    if args.extra_settle_ticks % 2:
        raise SystemExit("--extra-settle-ticks must be even (keeps the 10 Hz capture phase).")

    route = os.path.realpath(args.route_path)
    output = os.path.realpath(args.output_dir)

    if os.path.exists(output):
        raise SystemExit(f"--output-dir already exists: {output}")
    if os.path.commonpath([route, output]) == route:
        raise SystemExit("--output-dir must be outside --route-path.")

    import carla

    from src.data.layout import geometry_dir
    from src.data.world_state import WorldStateReader

    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)
    ensure_dedicated_server(client.get_world())

    reader = WorldStateReader(geometry_dir(route))
    frame_state = reader.load_frame(args.frame_id)
    os.makedirs(output)
    report = {"route": route, "town": args.town, "frame_id": args.frame_id, "runs": {}}

    for policy in args.policies:
        report["runs"][policy] = {
            sequence: run_sequence(carla, client, reader, frame_state, args.town, sequence, conditions, policy, args)
            for sequence, conditions in SEQUENCES.items()
        }

    if "map" in report["runs"]:
        report["interpretation_map_policy"] = interpret(report["runs"]["map"])
        print(json.dumps(report["interpretation_map_policy"], indent=2))

    with open(os.path.join(output, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Report: {os.path.join(output, 'report.json')}")


if __name__ == "__main__":
    main()
