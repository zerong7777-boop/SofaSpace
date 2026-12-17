"""Check a training archive and optionally validate every supervised token span."""
import argparse
import json
from pathlib import Path
from statistics import fmean

from .data import CHALLENGE, TRAIN, VIEWS, config, load_examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", default="challenge", choices=("challenge", *VIEWS, "all"),
                        help="Default: S and GP. 'all' requires archives for all four views.")
    parser.add_argument("--train-dir", type=Path, default=TRAIN)
    parser.add_argument("--manifest", type=Path, help="Write a new JSONL with order, weights and counts")
    parser.add_argument("--check-tokens", action="store_true", help="Also load the processor on CPU")
    parser.add_argument("--model-dir", type=Path, help="Local copy of the pinned processor and config")
    args = parser.parse_args()
    views = {"challenge": CHALLENGE, "all": VIEWS}.get(args.view, (args.view,))
    if args.manifest and args.manifest.exists():
        parser.error("Choose a new --manifest path")
    if args.check_tokens:
        from transformers import AutoConfig, AutoProcessor
        from .supervision import encode

        cfg = config(views[0])
        source = args.model_dir or cfg["model"]
        kwargs = {"local_files_only": True} if args.model_dir else {"revision": cfg["revision"]}
        processor = AutoProcessor.from_pretrained(source, **kwargs)
        context = AutoConfig.from_pretrained(source, **kwargs).text_config.max_position_embeddings
    manifest = []
    for view in views:
        cfg = config(view)
        try:
            examples = load_examples(cfg, args.train_dir)
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        for idx, ex in enumerate(examples):
            item = dict(view=view, index=idx, scene_id=ex.scene_id, group=ex.group, weight=ex.weight)
            if args.check_tokens:
                data, labels = encode(processor, cfg["system"], ex, context)
                item.update(total_tokens=labels.numel(), supervised_tokens=int((labels != -100).sum()),
                            image_grid_thw=data["image_grid_thw"][0].tolist())
            manifest.append(item)
        print(json.dumps(dict(view=view, examples=len(examples), groups=len({e.group for e in examples}),
                              mean_weight=fmean(e.weight for e in examples),
                              checked_tokens=args.check_tokens)))
    if args.manifest:
        args.manifest.parent.mkdir(exist_ok=True, parents=True)
        with args.manifest.open("x", encoding="utf-8") as f:
            for row in manifest:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
