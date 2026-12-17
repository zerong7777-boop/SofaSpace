"""CPU checks. Downloaded archives enable additional integration checks."""
import csv
import hashlib
import json
import math
import unittest
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import torch

from training import inference
from training.data import CONFIGS, ROOT, TRAIN, config, schedule, check_answer, load_examples
from training.inference import development_input, final_text
from training.train_sft import answer_loss


class RecipeTests(unittest.TestCase):
    def test_order_and_group_weights(self):
        with (CONFIGS / "layout_groups.csv").open(encoding="utf-8") as f:
            roster = {r["scene_id"] for r in csv.DictReader(f)}
        common = "75cf83ac8730104a2d816e956f6125061ee0cc2969917146cdddd71e3b148497"
        expected = {
            "S": (2600, 1428, 325, common),
            "R": (2600, 1428, 325, common),
            "G": (2564, 1392, 321, "8c942b526735b9b8eba05f9c1525ce056cb5e2a833f096823dbbb0d1e03ff5ff"),
            "GP": (2599, 1427, 325, "3b170013331a0f5edbdd1f05b990e9016a15e5aaaec07f1537cc2b06ebfe6a14"),
        }
        for view, (n, groups, steps, digest) in expected.items():
            cfg = config(view)
            archive = TRAIN / cfg["archive"]
            if archive.is_file():
                with ZipFile(archive) as z:
                    eligible = {p.split("/")[1] for p in z.namelist() if p.endswith("/task.json")}
            elif n == len(roster):
                eligible = roster
            else:
                # The public distribution does not include every view's data.
                continue
            plan = schedule(cfg, eligible)
            self.assertEqual(len(plan), n)
            self.assertEqual(math.ceil(n / cfg["gradient_accumulation"]), steps)
            self.assertEqual(hashlib.sha256("\n".join(plan).encode()).hexdigest(), digest)
            totals = defaultdict(float)
            for group, weight in plan.values():
                totals[group] += weight
            self.assertEqual(len(totals), groups)
            for val in totals.values():
                self.assertAlmostEqual(val, n / groups)

    def test_subset_reweights_and_preserves_order(self):
        with (CONFIGS / "layout_groups.csv").open(encoding="utf-8") as f:
            roster = {r["scene_id"] for r in csv.DictReader(f)}
        full = schedule(config("S"), roster)
        counts = defaultdict(list)
        for i, (group, _) in full.items():
            counts[group].append(i)
        pair = next(ids for ids in counts.values() if len(ids) >= 2)
        other = next(ids[0] for ids in counts.values() if len(ids) == 1)
        subset = {pair[0], pair[1], other}
        cfg = {**config("GP"), "examples": len(subset)}
        plan = schedule(cfg, subset)
        self.assertEqual(list(plan), [i for i in full if i in subset])
        self.assertEqual(plan[pair[0]][1], 0.75)
        self.assertEqual(plan[other][1], 1.5)
        with self.assertRaises(ValueError):
            schedule(cfg, {pair[0], other, "unknown"})

    def test_unavailable_views(self):
        with TemporaryDirectory() as tmp:
            for v in ("R", "G"):
                with self.assertRaisesRegex(FileNotFoundError, "public challenge"):
                    load_examples(config(v), Path(tmp))
                with self.assertRaisesRegex(ValueError, "S and GP"):
                    development_input(v, "example", Path(tmp))

    def test_wrong_archive(self):
        cfg = config("G")
        with TemporaryDirectory() as tmp:
            (Path(tmp) / cfg["archive"]).write_bytes(b"wrong data")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_examples(cfg, Path(tmp))

    @unittest.skipUnless(all((ROOT / "dev" / f"SofaSpace_{v}_Dev100.zip").is_file()
                             for v in ("S", "GP")), "Run python scripts/download.py dev first")
    def test_prediction_uses_adapter_view(self):
        scene_id = "SS3K-DV0001"
        prompts = []
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for view in ("S", "GP"):
                (path / "sofaspace.json").write_text(json.dumps({"config": config(view)}), encoding="utf-8")
                args = ["inference", "--adapter", tmp, "--dev-id", scene_id]
                with patch("sys.argv", args), patch.object(inference, "ROOT", path), \
                        patch.object(inference, "predict", return_value="raw\n") as call:
                    inference.main()
                    with self.assertRaises(SystemExit), patch("sys.stderr"):
                        inference.main()
                call.assert_called_once()
                prompt, image = call.call_args.args[3:5]
                self.assertNotIn(scene_id, prompt)
                self.assertEqual(image.mode, "RGB")
                self.assertEqual((path / "predictions" / view / (scene_id + ".txt")).read_bytes(), b"raw\n")
                prompts.append(prompt)
        self.assertNotEqual(*prompts)

    def test_target_shapes(self):
        layout = {"free": {"type": "Polygon"}, "gates": []}
        for field in ("poses", "frames"):
            motion = {field: [{}]}
            check_answer("S", motion)
            check_answer("GP", {"answer": motion, "layout": layout})
            with self.assertRaises(ValueError):
                check_answer("S", {field: []})
        for view in ("G", "R"):
            check_answer(view, layout)
            with self.assertRaises(ValueError):
                check_answer(view, {"layout": layout, "answer": motion})
        with self.assertRaises(ValueError):
            check_answer("GP", {"layout": layout})

    def test_causal_loss_and_gradients(self):
        torch.manual_seed(123)
        x = torch.randn(1, 12, 5, requires_grad=True)
        labels = torch.tensor([-100] * 4 + [1, 2, 3, 4, 3, 1, 6] + [-100])
        head = torch.nn.Linear(5, 7, bias=False)
        base = SimpleNamespace(model=lambda **kw: SimpleNamespace(last_hidden_state=x), lm_head=head)
        expected = torch.nn.functional.cross_entropy(head(x[0, :-1]), labels[1:])
        got = answer_loss(base, {}, labels, chunk_size=3)
        torch.testing.assert_close(expected, got)
        torch.testing.assert_close(torch.autograd.grad(expected, x)[0], torch.autograd.grad(got, x)[0])

    def test_final_channel(self):
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: 99,
                                    decode=lambda *args, **kwargs: "thinking</think>\nraw text")
        self.assertEqual(final_text(tokenizer, [3, 99], True), "\nraw text")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            final_text(tokenizer, [3, 20], False)


if __name__ == "__main__":
    unittest.main()
