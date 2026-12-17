# SPDX-License-Identifier: Apache-2.0
"""Iterate over the three public fields needed to run a model. Standard library only."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import json
import re


def iter_inputs(archive):
    """Yield (scene_id, prompt_text, image_bytes) without extracting any labels."""
    with ZipFile(archive) as z:
        tasks = sorted(n for n in z.namelist()
                       if re.fullmatch(r'(train|dev/(S|GP))/[A-Za-z0-9-]+/task\.json', n))
        if not tasks:
            raise ValueError("Pass one training or development input archive")
        for name in tasks:
            root, scene_id, _ = name.rsplit('/', 2)
            task = json.loads(z.read(name))
            if (set(task) != {'id', 'prompt', 'image'} or task['id'] != scene_id
                    or task['image'] not in ('scene.png', 'design-input.png')):
                raise ValueError("Unexpected input schema in " + name)
            yield scene_id, task['prompt'], z.read(f"{root}/{scene_id}/{task['image']}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive', type=Path)
    ap.add_argument('--id', help='Print a selected task instead of the first one')
    args = ap.parse_args()
    for scene_id, prompt, png in iter_inputs(args.archive):
        if args.id and scene_id != args.id:
            continue
        print(scene_id, len(png), 'PNG bytes')
        print(prompt)
        break
    else:
        ap.error("ID not found")

