"""Read one train split without extracting files or mixing task views."""
import csv
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "training" / "configs"
TRAIN = ROOT / "train"
CHALLENGE = ("S", "GP")
VIEWS = ("S", "R", "G", "GP")
GROUP_SHA = "a041fd7643840968948e4a40d8122a8e211015fdca4b44a8939ffce1bd32f31b"


def config(view):
    if view not in VIEWS:
        raise ValueError(f"Choose one of {VIEWS}")
    base = yaml.safe_load((CONFIGS / "qwen35_9b.yaml").read_text("utf-8"))
    task = yaml.safe_load((CONFIGS / f"{view.lower()}.yaml").read_text("utf-8"))
    if task["view"] != view:
        raise ValueError("Task configuration mismatch")
    return {**base, **task}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def schedule(cfg, eligible_ids):
    """Shuffle the shared scene roster first, then filter to this archive's examples."""
    # Read CSV in text mode so a Git checkout with CRLF is equivalent.
    text = (CONFIGS / "layout_groups.csv").read_text("utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != GROUP_SHA:
        raise ValueError("The training group manifest has changed")
    rows = list(csv.DictReader(text.splitlines()))
    order = sorted(row["scene_id"] for row in rows)
    random.Random(cfg["seed"]).shuffle(order)
    groups = {r["scene_id"]: r["group"] for r in rows if r["scene_id"] in eligible_ids}
    if len(set(order)) != len(rows) or len(groups) != cfg["examples"] or len(groups) != len(eligible_ids):
        raise ValueError("Training IDs or eligibility counts differ from this release")
    sizes = Counter(groups.values())
    scale = len(groups) / len(sizes)
    return {i: (groups[i], scale / sizes[groups[i]]) for i in order if i in groups}


@dataclass(frozen=True)
class Example:
    scene_id: str
    prompt: str
    png: bytes
    target: str
    group: str
    weight: float

    def image(self):
        with Image.open(BytesIO(self.png)) as im:
            return im.convert("RGB")


def check_answer(view, answer):
    if view == "GP" and set(answer) != {"layout", "answer"}:
        raise ValueError("Expected exactly one layout and one motion")
    if view in ("S", "GP"):
        motion = answer["answer"] if view == "GP" else answer
        path = motion.get("poses", motion.get("frames"))
        if len(motion) != 1 or not isinstance(path, list) or not path:
            raise ValueError("Expected a nonempty trajectory")
    if view in ("R", "G", "GP"):
        layout = answer["layout"] if view == "GP" else answer
        if set(layout) != {"free", "gates"} or layout["free"]["type"] not in ("Polygon", "MultiPolygon"):
            raise ValueError("Expected a layout with free space and gates")


def load_examples(cfg, train_dir=TRAIN):
    view = cfg["view"]
    archive = train_dir / cfg["archive"]
    if not archive.is_file():
        hint = ("Run python scripts/download.py train." if view in CHALLENGE
                else f"{view} is a benchmark configuration. The public challenge provides S and GP. "
                     "Use python -m training.prepare_data to check both.")
        raise FileNotFoundError(f"Missing {archive}. {hint}")
    if sha256(archive) != cfg["sha256"]:
        raise ValueError(f"Unexpected SHA-256 for {archive.name}")
    image_name = "scene.png" if view in ("S", "R") else "design-input.png"
    examples = []
    with ZipFile(archive) as z:
        names = z.namelist()
        eligible_ids = {n.split("/")[1] for n in names if n.startswith("train/") and n.endswith("/task.json")}
        plan = schedule(cfg, eligible_ids)
        expected = {f"train/{i}/{f}" for i in plan
                    for f in ("task.json", image_name, "reference_answer.json")}
        if len(set(names)) != len(names) or set(names) - {"README.txt"} != expected:
            raise ValueError(f"Unexpected train files or scene IDs in {archive.name}")
        for i, (group, weight) in plan.items():
            prefix = f"train/{i}/"
            task = json.loads(z.read(prefix + "task.json"))
            if (set(task) != {"id", "image", "prompt"} or task["id"] != i
                    or task["image"] != image_name or not task["prompt"].strip()):
                raise ValueError(f"Invalid input for {i}")
            png = z.read(prefix + image_name)
            with Image.open(BytesIO(png)) as img:
                if img.format != "PNG":
                    raise ValueError(f"Expected a PNG for {i}")
                img.verify()
            answer = json.loads(z.read(prefix + "reference_answer.json"))
            check_answer(view, answer)
            target = json.dumps(answer, sort_keys=True, ensure_ascii=False,
                                separators=(",", ":"), allow_nan=False)
            examples.append(Example(i, task["prompt"], png, target, group, weight))
    return examples
