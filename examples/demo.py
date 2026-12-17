"""Verify two public practice scenes and build an offline, interactive comparison."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from examples import verify
from visualization.replay import record, render


def examples():
    specs = json.loads((HERE / "practice_specs.json").read_bytes())
    for task_id, spec in specs.items():
        submitted = json.loads((HERE / "solutions" / f"{task_id}.json").read_bytes())
        view = spec["task"]
        joint = view == "GP"
        layout = submitted["layout"] if joint else spec["layout"]
        answer = submitted["answer"] if joint else submitted
        scene = dict(kind="static", body_vertices=spec["vertices"], start=spec["start"],
                     goal=spec["goal"], **layout)
        for direct in (False, True):
            route = {"poses": [spec["start"], spec["goal"]]} if direct else answer
            result = verify.check(spec, dict(layout=layout, answer=route) if joint else route)
            expected = "FAIL" if direct else "PASS"
            if not result.startswith(expected):
                raise RuntimeError(f"Unexpected result for {task_id}: {result}")
            print(view, task_id, "Direct" if direct else "Reference", result)
            title = "Direct interpolation" if direct else "Worked solution"
            entry = record(task_id, view, title, scene, route,
                           "violated" if direct else "valid", result.split(" | ")[1])
            if direct and not entry["hit"]:
                raise RuntimeError("Expected a visible collision on the shortcut")
            yield entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/demo.html"))
    args = parser.parse_args()
    render(list(examples()), args.output)
