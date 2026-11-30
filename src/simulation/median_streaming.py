"""
Center-median props streamed along the ego route (production copy of the
logic validated in scripts/tools/preview_town13_routes_with_medians.py).

    straight -> static.prop.flexpost   (black)
    curve    -> static.prop.flexpost2  (orange)

All placements are precomputed from the dense route; only those inside
[ego_s - behind, ego_s + ahead] exist as CARLA actors, the window is
re-evaluated every cfg.MEDIAN.UPDATE_INTERVAL_TICKS ticks, props left behind
are destroyed. Curve = heading change of the median axis over a
cfg.MEDIAN.CURVE_LOOKAHEAD_M window >= cfg.MEDIAN.CURVE_YAW_THRESHOLD_DEG,
min-run / gap filtered. Median geometry (center axis, blueprints, spacing,
orientation) comes unchanged from the existing helper
test_center_median_auto.py (cfg.MEDIAN.HELPER_DIR), imported lazily so towns
without medians never touch it.

Only enabled for cfg.MEDIAN.TOWNS (Town13); everything here is a no-op
elsewhere.
"""

import bisect
import sys

import carla


_MED = None


def median_enabled(cfg, town):
    m = cfg.get("MEDIAN")
    return bool(m and m.ENABLED and town in m.TOWNS)


def _helper(cfg):
    global _MED
    if _MED is None:
        if cfg.MEDIAN.HELPER_DIR not in sys.path:
            sys.path.insert(0, cfg.MEDIAN.HELPER_DIR)
        import test_center_median_auto as med  # existing median geometry
        med.REQUIRE_DOUBLE_SOLID = True
        _MED = med
    return _MED


def is_rpc_timeout(exc):
    return isinstance(exc, RuntimeError) and "time-out" in str(exc).lower()


# ---------------------------------------------------------------------------
# Placements + curve classification
# ---------------------------------------------------------------------------
def _runs(kinds):
    """[(kind, i_start, i_end_inclusive), ...] of consecutive equal kinds."""
    out, start = [], 0
    for i in range(1, len(kinds) + 1):
        if i == len(kinds) or kinds[i] != kinds[start]:
            out.append((kinds[start], start, i - 1))
            start = i
    return out


def classify_curves(med, seg, lookahead_m, thresh_deg, min_run_m, min_gap_m):
    """Overwrite seg[i]['kind'] (set by med.compute_yaws) from the heading
    change over a window of lookahead_m centred on each sample (clamped to
    the segment), then fill black gaps < min_gap_m between orange runs and
    drop orange runs < min_run_m. Junctions already split segments."""
    n = len(seg)
    cum = [0.0]
    for a, b in zip(seg, seg[1:]):
        cum.append(cum[-1] + a["mid"].distance(b["mid"]))
    kinds = []
    for i in range(n):
        i0 = max(0, bisect.bisect_left(cum, cum[i] - lookahead_m / 2.0))
        i1 = min(n - 1, bisect.bisect_right(cum, cum[i] + lookahead_m / 2.0) - 1)
        change = abs(med.yaw_delta(seg[i0]["yaw"], seg[i1]["yaw"]))
        seg[i]["heading_change"] = change
        kinds.append("curve" if change >= thresh_deg else "straight")

    def length(i0, i1):
        lo = cum[i0] - (cum[i0] - cum[i0 - 1]) / 2.0 if i0 > 0 else cum[i0]
        hi = cum[i1] + (cum[i1 + 1] - cum[i1]) / 2.0 if i1 < n - 1 else cum[i1]
        return hi - lo

    runs = _runs(kinds)
    for k, (kind, a, b) in enumerate(runs):
        if kind == "straight" and 0 < k < len(runs) - 1 and length(a, b) < min_gap_m:
            kinds[a:b + 1] = ["curve"] * (b - a + 1)
    for kind, a, b in _runs(kinds):
        if kind == "curve" and length(a, b) < min_run_m:
            kinds[a:b + 1] = ["straight"] * (b - a + 1)
    for s, kind in zip(seg, kinds):
        s["kind"] = kind


def route_median_placements(med, carla_map, dense_route, cfg):
    """Median samples from the dense route waypoints (route corridor only);
    each placement gets 'route_s' = arc length along the dense route."""
    route_s = [0.0]
    for (a, _), (b, _) in zip(dense_route, dense_route[1:]):
        route_s.append(route_s[-1] + a.transform.location.distance(b.transform.location))

    segments, cur, skip = [], [], {}
    for (wp, _opt), s in zip(dense_route, route_s):
        info, reason = med.median_sample(carla_map, wp)
        if info is not None and cur:
            d = info["mid"].distance(cur[-1]["mid"])
            if d < 0.5:
                continue
            if d > 3.0 * med.SPACING_M:
                segments.append(cur)
                cur = []
        if info is None:
            key = reason.split(" (")[0]
            skip[key] = skip.get(key, 0) + 1
            if cur:
                segments.append(cur)
                cur = []
            continue
        info["route_s"] = s
        cur.append(info)
    if cur:
        segments.append(cur)

    m = cfg.MEDIAN
    placements = []
    for seg in segments:
        if len(seg) < 2:
            continue
        med.compute_yaws(seg)
        classify_curves(med, seg, m.CURVE_LOOKAHEAD_M, m.CURVE_YAW_THRESHOLD_DEG,
                        m.CURVE_MIN_RUN_M, m.STRAIGHT_MIN_GAP_M)
        for p in med.build_placements(seg):
            p["route_s"] = seg[0]["route_s"] + p["s"]
            placements.append(p)
    placements.sort(key=lambda p: p["route_s"])
    return placements, route_s, skip


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------
class PropStreamer:
    """Only placements inside [ego_s - behind, ego_s + ahead] exist as CARLA
    actors (bisect on route_s). Never spawns the whole route at once."""

    def __init__(self, world, client, bps, placements, route_s, behind_m, ahead_m,
                 interval_ticks, bp_straight, bp_curve):
        self.world, self.client, self.bps = world, client, bps
        self.placements = placements
        self.keys = [p["route_s"] for p in placements]
        self.route_s = route_s                # dense-route arc length table
        self.behind_m, self.ahead_m = behind_m, ahead_m
        self.interval = max(1, int(interval_ticks))
        self.active = {}
        self.failed_ids = set()
        self.spawned = {bp_straight: 0, bp_curve: 0}
        self.destroyed_total = 0
        self.max_live = 0
        self._proj_hint = None

    @property
    def spawned_total(self):
        return sum(self.spawned.values())

    def update(self, ego_s):
        i0 = bisect.bisect_left(self.keys, ego_s - self.behind_m)
        i1 = bisect.bisect_right(self.keys, ego_s + self.ahead_m)
        desired = set(range(i0, i1))
        for i in sorted(set(self.active) - desired):   # destroy first
            self.active.pop(i).destroy()
            self.destroyed_total += 1
        for i in sorted(desired - set(self.active) - self.failed_ids):
            p = self.placements[i]
            tf = carla.Transform(p["loc"], carla.Rotation(yaw=p["yaw"]))
            a = self.world.try_spawn_actor(self.bps[p["bp"]], tf)
            if a is None:
                self.failed_ids.add(i)
            else:
                self.active[i] = a
                self.spawned[p["bp"]] += 1
        self.max_live = max(self.max_live, len(self.active))

    def maybe_update(self, tick, ego_s):
        if tick % self.interval == 0:
            self.update(ego_s)

    def route_s_of_location(self, dense_route, x, y):
        """Arc length of the dense-route point nearest (x, y); forward-biased
        windowed search after the first call (replay: no route controller)."""
        n = len(dense_route)
        if self._proj_hint is None:
            lo, hi = 0, n
        else:
            lo, hi = max(0, self._proj_hint - 20), min(n, self._proj_hint + 200)
        best, best_d = lo, float("inf")
        for i in range(lo, hi):
            loc = dense_route[i][0].transform.location
            d = (loc.x - x) ** 2 + (loc.y - y) ** 2
            if d < best_d:
                best, best_d = i, d
        self._proj_hint = best
        return self.route_s[best]

    def destroy_all_async(self):
        """Best-effort, non-blocking destroy of the currently active props
        only (client.apply_batch, never apply_batch_sync)."""
        ids = [a.id for a in self.active.values()]
        self.active = {}
        if ids:
            self.client.apply_batch([carla.command.DestroyActor(x) for x in ids])
        self.destroyed_total += len(ids)
        return len(ids)

    def summary(self):
        return {"placements": len(self.placements),
                "spawned": dict(self.spawned), "spawned_total": self.spawned_total,
                "destroyed_total": self.destroyed_total, "max_live": self.max_live,
                "spawn_failed": len(self.failed_ids)}


def create_median_streamer(world, client, dense_route, cfg, town, label=""):
    """PropStreamer for this route, or None when medians are disabled for
    the town / unavailable. Does not spawn anything yet."""
    if not median_enabled(cfg, town):
        return None
    med = _helper(cfg)
    lib = world.get_blueprint_library()
    bps = {}
    for b in (med.BP_STRAIGHT, med.BP_CURVE):
        found = [x for x in lib.filter(b) if x.id == b]
        if not found:
            print(f"[Median] blueprint not found: {b} -> medians disabled")
            return None
        bps[b] = found[0]
    placements, route_s, skip = route_median_placements(med, world.get_map(), dense_route, cfg)
    n_orange = sum(1 for p in placements if p["bp"] == med.BP_CURVE)
    print(f"[Median]{label} placements={len(placements)} black={len(placements) - n_orange} "
          f"orange={n_orange} orange_ratio={100.0 * n_orange / max(1, len(placements)):.1f}% "
          f"skip={skip} window=[-{cfg.MEDIAN.STREAM_BEHIND_M:.0f}, +{cfg.MEDIAN.STREAM_AHEAD_M:.0f}] m "
          f"every {cfg.MEDIAN.UPDATE_INTERVAL_TICKS} ticks")
    return PropStreamer(world, client, bps, placements, route_s,
                        cfg.MEDIAN.STREAM_BEHIND_M, cfg.MEDIAN.STREAM_AHEAD_M,
                        cfg.MEDIAN.UPDATE_INTERVAL_TICKS, med.BP_STRAIGHT, med.BP_CURVE)


def cleanup_median_streamer(streamer, label=""):
    if streamer is None:
        return
    try:
        n = streamer.destroy_all_async()
        print(f"[Median]{label} cleanup: async destroy of {n} active props; {streamer.summary()}")
    except Exception as exc:
        print(f"[Median]{label} cleanup failed (best-effort): {exc}")


def cleanup_stale_actors(client, world, cfg, timeout_s):
    """Once per town load, before this run spawns anything: async destroy of
    leftover hero vehicles / RGB cameras / flexpost(2) props. Never raises."""
    try:
        client.set_timeout(timeout_s)          # full get_actors() on Town13 is slow
        stale = [a.id for a in world.get_actors()
                 if a.type_id.startswith("sensor.camera.rgb")
                 or a.type_id.startswith("static.prop.flexpost")
                 or (a.type_id.startswith("vehicle.")
                     and a.attributes.get("role_name") == "hero")]
        if stale:
            client.apply_batch([carla.command.DestroyActor(x) for x in stale])
        print(f"[Median] stale actor cleanup: {len(stale)} actors (async best-effort)")
    except Exception as exc:
        print(f"[Median] stale actor cleanup skipped: {exc}")
    finally:
        try:
            client.set_timeout(cfg.CARLA.TIMEOUT)
        except Exception:
            pass
