# Inspect a motion

The local viewer writes one standalone HTML file. Open it in a browser without a server. All geometry and poses needed for playback are embedded, so share the file only when the predictions and the underlying scene can be shared.

## Worked examples

```bash
python examples/demo.py
```

Open `outputs/demo.html`. Switch between S and GP, choose Solution or Shortcut, and inspect the pose readout. The GP shortcut uses the same generated room as the valid answer. The two training examples use the teaching checker from the practice kit. They do not earn development or challenge points.

## Development predictions

After `python scripts/download.py dev`, try the timed case first.

```bash
python visualization/replay.py dev/SofaSpace_Dev_References.zip --view S --id SS3K-DV0076 --output outputs/timed.html
```

The first argument may also be a predictions folder, a submission ZIP or one JSON or TXT answer file. Supply the exact view and development ID. The viewer calls the same single-item check as `devkit/evaluate.py` at the default GP search budget. Keep the HTML outside the predictions folder.

- Teal marks the first body, purple marks additional bodies, and blue outlines show goals.
- The dashed route follows the reference point of each body. Its position alone cannot establish that the full body fits.
- Coordinates and unwrapped angles interpolate linearly. The slider in a static scene uses distance and rotation to space out the poses. Timed scenes follow the timestamps in the answer. The speed selector changes playback speed only.
- A solid amber gate is closed. A dashed amber outline indicates an open gate.

The checker supplies the verdict. Separately, the viewer looks for positive-area overlaps at submitted poses, gate boundaries and a grid of intermediate times. Playback pauses at a sampled witness when available. The marker need not be the first instant of contact. A motion can fail a clearance, timing, endpoint or functional requirement without any visible overlap. A malformed answer may have no motion to display. Use the [full evaluator report](../devkit/README.md) for diagnosis.
