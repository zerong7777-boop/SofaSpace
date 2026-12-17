import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.demo import examples
from scripts import download, predict
from visualization import replay

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "dev/SofaSpace_Dev_References.zip"


class Workflow(unittest.TestCase):
    def test_full_paths_and_shortcuts(self):
        items = list(examples())
        self.assertEqual([i["status"] for i in items], ["valid", "violated"] * 2)
        for reference, shortcut in (items[:2], items[2:]):
            self.assertEqual(reference["frames"][::len(reference["frames"])-1], shortcut["frames"])
            self.assertIsNone(reference["hit"])
            self.assertEqual(shortcut["hit"]["segment"], 1)
            self.assertEqual(shortcut["hit"]["label"], "Wall overlap")
            self.assertTrue(0 < shortcut["hit"]["time"] < shortcut["times"][-1])

    def test_embedded_text_is_data(self):
        with TemporaryDirectory() as d:
            output = Path(d) / "view.html"
            replay.render([{"title": "</script><img>"}], output)
            html = output.read_text("utf-8")
            self.assertNotIn("</script><img>", html)
            self.assertIn(r"\u003c/script\u003e", html)

    def test_downloader_preserves_local_changes(self):
        with TemporaryDirectory() as d:
            target = Path(d) / "edited.zip"
            target.write_bytes(b"local changes")
            with self.assertRaises(ValueError):
                download.fetch(target.name, "invalid", Path(d))
            self.assertEqual(target.read_bytes(), b"local changes")

    def test_timed_overlap(self):
        def box(x):
            return {"type": "Polygon", "coordinates": [[[x,0],[x+1,0],[x+1,1],[x,1],[x,0]]]}
        obj = {"vertices": [[0,0],[.2,0],[.2,.2],[0,.2]]}
        scene = dict(parts=[obj], times=[0, 1], frames=[[[.2,.2,0]],[[.5,.2,0]]],
                     free=box(0), gates=[{"polygon": box(0), "open_intervals": [[0,1]]}])
        self.assertIsNone(replay.sample_overlap(scene, 10))
        scene["gates"][0]["open_intervals"] = [[0,.6]]
        self.assertEqual(replay.sample_overlap(scene, 10)["label"], "Closed gate")
        scene.update(parts=[obj, obj], gates=[], frames=[[[.1,.1,0],[.6,.1,0]],[[.6,.1,0],[.1,.1,0]]])
        self.assertEqual(replay.sample_overlap(scene, 10)["label"], "Body overlap")

    @unittest.skipUnless(REFERENCE.is_file(), "Run scripts/download.py dev first")
    def test_development_replays(self):
        for task in ("S", "GP"):
            for idx in ("SS3K-DV0001", "SS3K-DV0076"):
                item = replay.development_item(REFERENCE, task, idx)
                self.assertEqual(item["status"], "valid")
                self.assertEqual(item["timed"], idx.endswith("76"))
                self.assertEqual(len(item["times"]), len(item["frames"]))

    @unittest.skipUnless(REFERENCE.is_file(), "Run scripts/download.py dev first")
    def test_inference_interface_without_a_model(self):
        with TemporaryDirectory() as d, patch.object(predict, "complete", return_value="raw\n") as call:
            args = ["predict", "--view", "S", "--id", "SS3K-DV0001", "--out", d]
            with patch("sys.argv", args):
                predict.main()
                predict.main()
            call.assert_called_once()
            payload, _ = call.call_args.args
            image, text = payload["messages"][0]["content"]
            self.assertTrue(image["image_url"]["url"].startswith("data:image/png;base64,iVBOR"))
            self.assertEqual(text["type"], "text")
            self.assertNotIn("SS3K-DV0001", json.dumps(payload))
            self.assertEqual((Path(d)/"S/SS3K-DV0001.txt").read_bytes(), b"raw\n")


if __name__ == "__main__":
    unittest.main()
