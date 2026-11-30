"""
street_lights.py

Explicit street-light state for night weather replay.

Without this module the project never touches scene lights: they follow
CARLA's day-night cycle, which is decided inside the BP_Weather blueprint
when RefreshWeather runs (world.set_weather() and every sensor spawn). The
controller makes the night result independent of that history:

    day_* / other conditions   no LightManager call at all
    night_* conditions         carla.LightGroup.Street only: cycle disabled,
                               every street light on, re-asserted during the
                               replay (large maps register tile lights late)
    end of the condition       lights this controller switched on go back
                               off and the cycle is re-enabled, so the next
                               condition (or next route's canonical run in
                               the same world) starts from map behaviour

Only on/off is changed: intensity and colour stay the map's, and vehicle
lights / traffic lights are not scene lights of this group.

LightManager calls are buffered client-side and sent on the next world tick,
and is_on reports that client cache. Server truth needs a fresh client, see
scripts/tools/diagnose_street_lights.py.
"""


STREET_LIGHT_POLICY_EXPLICIT = "explicit"
STREET_LIGHT_POLICY_MAP = "map"
STREET_LIGHT_POLICIES = (STREET_LIGHT_POLICY_EXPLICIT, STREET_LIGHT_POLICY_MAP)

# Saved frames between re-assertions (large maps stream lights in with tiles).
MAINTAIN_INTERVAL_FRAMES = 10

_API_ERRORS = (AttributeError, RuntimeError)


def light_counts(lights):
    """{total, on, off, inaccessible} of carla.Light objects."""

    counts = {"total": len(lights), "on": 0, "off": 0, "inaccessible": 0}

    for light in lights:
        try:
            counts["on" if light.is_on else "off"] += 1
        except _API_ERRORS:
            counts["inaccessible"] += 1

    return counts


class StreetLightController:
    """One condition's street-light control; see the module docstring."""

    def __init__(self, world, enabled, light_group, maintain_interval=MAINTAIN_INTERVAL_FRAMES):
        self.world = world
        self.enabled = bool(enabled)
        self.light_group = light_group
        self.maintain_interval = int(maintain_interval)

        self.manager = None
        self.status = "active" if self.enabled else "not_applicable"
        self.error = None
        self.cycle_disabled = False
        self.initial_counts = None
        self.after_warmup_counts = None
        self.final_counts = None
        self.failed_light_ids = set()
        self.inaccessible_seen = 0
        self.max_total = 0
        self._switched_on = set()

    def activate(self):
        if not self.enabled:
            return

        try:
            self.manager = self.world.get_lightmanager()
            lights = self.manager.get_all_lights(self.light_group)
        except _API_ERRORS as exc:
            self.manager = None
            self.status = "unavailable"
            self.error = str(exc)
            print(f"[StreetLights] WARNING LightManager unavailable, map lights kept: {exc}")
            return

        self.initial_counts = light_counts(lights)

        if not lights:
            self.status = "no_street_lights"

        try:
            self.manager.set_day_night_cycle(False)
            self.cycle_disabled = True
        except _API_ERRORS as exc:
            self.error = str(exc)
            print(f"[StreetLights] WARNING could not disable day-night cycle: {exc}")

        self._switch_on(lights)

        print(
            f"[StreetLights] night policy: before={self.initial_counts} "
            f"switched_on={len(self._switched_on)} failed={len(self.failed_light_ids)}"
        )

    def _switch_on(self, lights):
        off = []

        for light in lights:
            try:
                if not light.is_on:
                    off.append(light)
            except _API_ERRORS:
                self.inaccessible_seen += 1

        self.max_total = max(self.max_total, len(lights))

        if not off:
            return

        try:
            self.manager.turn_on(off)
            self._switched_on.update(light.id for light in off)
            return
        except _API_ERRORS as exc:
            self.error = str(exc)

        # One bad light must not leave the rest of the batch dark.
        for light in off:
            try:
                light.turn_on()
                self._switched_on.add(light.id)
            except _API_ERRORS:
                self.failed_light_ids.add(getattr(light, "id", None))

    def _current_lights(self):
        try:
            return self.manager.get_all_lights(self.light_group)
        except _API_ERRORS as exc:
            self.error = str(exc)
            return None

    def maintain(self, frame_id):
        """Re-assert night state every maintain_interval saved frames (before the tick)."""

        if self.manager is None or int(frame_id) % self.maintain_interval != 0:
            return

        lights = self._current_lights()

        if lights is None:
            return

        if lights and self.status == "no_street_lights":
            self.status = "active"

        self._switch_on(lights)

    def note_after_warmup(self):
        if self.manager is not None:
            lights = self._current_lights()
            self.after_warmup_counts = None if lights is None else light_counts(lights)

    def restore(self):
        """Never raises: runs in replay_condition()'s cleanup."""

        if self.manager is None:
            return

        lights = self._current_lights()

        if lights is not None:
            self.final_counts = light_counts(lights)
            switched = [light for light in lights if light.id in self._switched_on]

            try:
                if switched:
                    self.manager.turn_off(switched)
            except _API_ERRORS as exc:
                self.error = str(exc)
                print(f"[StreetLights] WARNING could not restore lights: {exc}")

        if self.cycle_disabled:
            try:
                self.manager.set_day_night_cycle(True)
                self.cycle_disabled = False
            except _API_ERRORS as exc:
                self.error = str(exc)
                print(f"[StreetLights] WARNING could not re-enable day-night cycle: {exc}")

    def summary(self):
        return {
            "policy": STREET_LIGHT_POLICY_EXPLICIT,
            "status": self.status,
            "initial": self.initial_counts,
            "after_warmup": self.after_warmup_counts,
            "switched_on": len(self._switched_on),
            "failed": len(self.failed_light_ids),
            "inaccessible_seen": self.inaccessible_seen,
            "max_total": self.max_total,
            "error": self.error,
        }
