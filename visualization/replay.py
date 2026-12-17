"""Create a self-contained HTML replay from an S or GP development prediction."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import sys
import zipfile

from shapely.affinity import affine_transform
from shapely.geometry import Polygon, shape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from devkit import evaluate


def pose(q):
    return [q["x"], q["y"], q["theta_deg"]]


def make_scene(scene, answer):
    """Preserve the evaluator's unwrapped angular interpolation and frame times."""
    bodies = evaluate.cm.bodies(scene)
    parts = [{"name": b["id"], "vertices": b["vertices"], "goal": pose(b["goal"])}
             for b in bodies]
    if scene["kind"] == "static":
        path = [pose(q) for q in answer["poses"]]
        radius = max(math.hypot(*v) for v in parts[0]["vertices"])
        times = [0.0]
        for a, b in zip(path, path[1:]):
            sweep = math.dist(a[:2], b[:2]) + radius * abs(math.radians(a[2] - b[2]))
            times.append(times[-1] + max(1e-5, sweep))
        frames = [[q] for q in path]
    else:
        times = [f["t"] for f in answer["frames"]]
        frames = [[pose(f["poses"][p["name"]]) for p in parts] for f in answer["frames"]]
    if any(start >= end for start, end in zip(times, times[1:])):
        raise ValueError("Frame times must increase for playback")
    return dict(parts=parts, frames=frames, times=times, timed=scene["kind"] == "dynamic",
                free=scene["free"], gates=scene.get("gates", []), size=scene.get("world_size", 30))


def sample_overlap(scene, limit=600):
    """Find a visible overlap for inspection. Sampling never changes an official verdict."""
    free = shape(scene["free"])
    if not free.is_valid or free.is_empty:
        raise ValueError("Cannot display invalid free-space geometry")
    gates = [(shape(g["polygon"]), g["open_intervals"]) for g in scene["gates"]]
    base = [Polygon(part["vertices"]) for part in scene["parts"]]
    times = scene["times"]
    # Include submitted poses, gate events and a bounded sweep of the timeline.
    ticks = {times[0] + (times[-1] - times[0]) * i / limit for i in range(limit + 1)}
    ticks.update(times)
    for _, intervals in gates:
        for start, end in intervals:
            ticks.update(t for t in (start, end) if times[0] < t < times[-1])
    idx = 0
    first = None
    for t in sorted(ticks):
        while idx < len(times) - 2 and t > times[idx + 1]:
            idx += 1
        u = (t - times[idx]) / (times[idx + 1] - times[idx])
        placed = []
        for j, poly in enumerate(base):
            a, b = scene["frames"][idx][j], scene["frames"][idx + 1][j]
            x, y, degrees = (v + (w-v)*u for v, w in zip(a, b))
            c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
            placed.append(affine_transform(poly, [c, -s, s, c, x, y]))
        checks = []
        for j, obj in enumerate(placed):
            if not free.covers(obj):
                checks.append(("Wall overlap", j, obj.difference(free)))
            for gate, intervals in gates:
                if not any(l <= t <= r for l, r in intervals) and gate.intersects(obj):
                    checks.append(("Closed gate", j, obj.intersection(gate)))
        for (j, obj), (_, other) in combinations(enumerate(placed), 2):
            if obj.intersects(other):
                checks.append(("Body overlap", j, obj.intersection(other)))
        for label, j, overlap in checks:
            if overlap.area > 1e-9:
                point = overlap.representative_point()
                hit = dict(time=t, xy=[point.x, point.y], label=label, segment=idx + 1)
                first = first or hit
                if overlap.area >= .045 * base[j].area:
                    return hit
    return first


def record(task_id, view, title, scene, answer, status, message):
    item = make_scene(scene, answer)
    item.update(id=task_id, view=view, title=title, status=status, message=message)
    item["hit"] = None if status == "valid" else sample_overlap(item)
    return item


def render(items, output):
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    # Never interpolate a prediction into executable code or HTML markup.
    data = json.dumps(items, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    path = Path(output)
    if path.suffix.lower() != ".html":
        raise ValueError("Choose an .html output file")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("<!--SCENES-->", data), encoding="utf-8")
    print(path.resolve().as_uri())


def development_item(path, view, task_id):
    spec = evaluate.specs(view).get(task_id)
    if not spec:
        raise ValueError("Unknown development ID")
    if path.is_file() and path.suffix.lower() in (".json", ".txt"):
        if path.stat().st_size > evaluate.MAX_BYTES:
            raise ValueError("Prediction exceeds 2 MB")
        raw = path.read_bytes()
    else:
        raw = evaluate.files(path, view).get((view, task_id))
        if raw is None:
            raise ValueError(f"Missing {view}/{task_id}")
    row = evaluate.run_one((view, task_id, raw, 300))
    if row["status"] in ("format_error", "evaluator_error", "format_or_contract_error"):
        raise ValueError(f"{row['status']}: {row.get('reason', 'Check the prediction schema')}")
    answer = evaluate.parse(raw)
    if view == "S":
        scene = spec["scene"]
    else:
        scene = {**spec["fixed"], **answer["layout"]}
        answer = answer["answer"]
    message = " · ".join(f"{k} {row[k]:.2f}" for k in evaluate.METRICS[view])
    status = "pending" if row.get("pending") else row["status"]
    if row.get("reason"):
        message += " · " + str(row["reason"]).replace("_", " ")
    return record(task_id, view, "Development prediction", scene, answer, status, message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path, help="Prediction JSON, text file, ZIP or directory")
    parser.add_argument("--view", choices=("S", "GP"), required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--output", type=Path, default=Path("replay.html"))
    args = parser.parse_args()
    try:
        if args.prediction.resolve() in args.output.resolve().parents:
            raise ValueError("Keep replays outside the predictions folder")
        item = development_item(args.prediction, args.view, args.id)
        print(item["status"], item["message"])
        render([item], args.output)
    except (ValueError, TypeError, KeyError, OSError, zipfile.BadZipFile) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
