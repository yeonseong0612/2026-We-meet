"""
generation_benchmark.py

Wall-clock timing of the canonical generation loop (pure Python, no CARLA).
Sections are accumulated with perf_counter; report() gives per-frame averages
and format_report() the [Benchmark] log block.
"""

import time
from collections import OrderedDict
from contextlib import contextmanager


class GenerationBenchmark:
    def __init__(self):
        self.section_s = OrderedDict()
        self.section_calls = OrderedDict()
        self.loop_start = None
        self.loop_end = None

    def start_loop(self):
        self.loop_start = time.perf_counter()

    def stop_loop(self):
        self.loop_end = time.perf_counter()

    @contextmanager
    def section(self, name):
        start = time.perf_counter()

        try:
            yield
        finally:
            self.add(name, time.perf_counter() - start)

    def add(self, name, seconds):
        self.section_s[name] = self.section_s.get(name, 0.0) + float(seconds)
        self.section_calls[name] = self.section_calls.get(name, 0) + 1

    def report(self, frames, total_elapsed_s=None, extra=None):
        end = self.loop_end if self.loop_end is not None else time.perf_counter()
        loop_s = (end - self.loop_start) if self.loop_start is not None else 0.0
        frames = int(frames)

        result = {
            "frames": frames,
            "loop_elapsed_s": loop_s,
            "total_elapsed_s": total_elapsed_s,
            "sec_per_frame": loop_s / frames if frames else None,
            "fps": frames / loop_s if loop_s > 0 else None,
            "sections_s": dict(self.section_s),
            "sections_calls": dict(self.section_calls),
            "sections_per_frame_s": {
                name: (seconds / frames if frames else None)
                for name, seconds in self.section_s.items()
            },
        }

        if extra:
            result.update(extra)

        return result


def format_report(report, label=""):
    lines = [f"[Benchmark]{(' ' + label) if label else ''}"]
    lines.append(f"Frames              : {report['frames']}")
    lines.append(f"Elapsed (loop)      : {report['loop_elapsed_s']:.1f} s")

    if report.get("total_elapsed_s") is not None:
        lines.append(f"Elapsed (total)     : {report['total_elapsed_s']:.1f} s")

    if report["sec_per_frame"] is not None:
        lines.append(f"Average             : {report['sec_per_frame']:.3f} s/frame")

    if report["fps"] is not None:
        lines.append(f"Generation FPS      : {report['fps']:.2f}")

    for name, value in report["sections_per_frame_s"].items():
        if value is not None:
            lines.append(f"{(name + ' avg'):<20}: {value:.4f} s/frame")

    return "\n".join(lines)
