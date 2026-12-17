# SofaSpace development kit · v1.0.0

This CPU evaluator scores the 100 S and 100 GP development records. It reads local files and runs offline once Python, NumPy, SciPy and Shapely are installed. The code and specifications in this folder are sufficient to evaluate your own predictions. Keep this directory outside the model's input folder.

## Run a check

Use Python 3.10 or later in a virtual environment. From the parent of `devkit/` run the following commands. The examples assume the original repository directory structure.

```bash
python -m pip install -r devkit/requirements.txt
python devkit/inputs.py dev/SofaSpace_S_Dev100.zip --id SS3K-DV0001
python devkit/evaluate.py dev/SofaSpace_Dev_References.zip --ids SS3K-DV0001 SS3K-DV0076 --output check.json
python devkit/evaluate.py dev/SofaSpace_Dev_References.zip --workers 3 --output reference_scores.json
```

The S and GP task folders are separate inside the reference ZIP. The short check covers a static and a timed scene in each task. The full check should produce 100 valid records in each task and 100 points for each metric. These are authored examples. Use your predictions for reporting model performance.

## Prepare predictions

Place files directly in a directory or at the root of a ZIP using this structure. Replace each example with the corresponding JSON object. UTF-8 `.txt` and `.json` files are supported.

```text
predictions/
  S/
    SS3K-DV0001.txt
    ...
    SS3K-DV0100.txt
  GP/
    SS3K-DV0001.txt
    ...
    SS3K-DV0100.txt
```

```bash
python devkit/evaluate.py predictions --output scores.json
python devkit/evaluate.py predictions --view GP --output gp.json
python devkit/evaluate.py predictions/S --view S --ids SS3K-DV0001 --output inspect.json
```

- A combined run expects the two folders. Flat filenames work with `--view S` or `--view GP`. Use the same structure for ZIP entries and omit any enclosing folder. Save reports outside the submission.
- A full run divides by 100 for each selected task. Missing predictions score zero. A single-task run reports just that task. With `--ids` the denominator is the selected ID count and the overall score is omitted.
- Supply one JSON object without surrounding text. Duplicate IDs, unfamiliar archive paths, missing all selected files and files above 2,000,000 bytes stop the run. Duplicate JSON keys and nonfinite values invalidate the individual prediction.
- Run `python devkit/evaluate.py --version` to check the installed version. The default is one CPU process. Use `--workers 3` for parallel checks when memory permits. The soft search budget is 300 seconds per GP instance. `--budget` changes this diagnostic setting. A geometric check in progress may continue past the budget.

## Output conventions

All positions use world coordinates. Positive x points right and positive y points up. A pose is an object with finite numeric `x`, `y` and `theta_deg` fields. Rotation is counterclockwise. Between samples the evaluator interpolates the supplied angles directly. A change from 350 to 370 degrees rotates by 20 degrees. A change from 350 to 10 rotates by −340 degrees.

| Task | Top-level fields | Requirements |
| --- | --- | --- |
| S, static | `poses` | An array of poses. Include the start and goal. |
| S, dynamic | `frames` | Each frame has `t` and a `poses` map from every body ID to a pose. Time starts at zero and increases strictly. |
| GP | `layout`, `answer` | `layout.free` is a GeoJSON Polygon or MultiPolygon. `layout.gates` lists polygons and their `open_intervals`. Use an empty list for a static scene. `answer` contains the entire motion in the corresponding static or dynamic format. |

For S, use 2–64 poses or frames, the specified start and a final pose within 0.10 position units and 2 degrees of each goal. Clearance must be at least 0.01. For GP, keep the specified endpoints and obey the clearance and functional conditions in the prompt. Use exactly the keys in the task schema. Each GeoJSON geometry has just `type` and `coordinates`. Close all polygon rings. Fixed obstacles occupy the complement of the proposed free region inside the world. Each gate has a `polygon` and `open_intervals`. Gate windows include both endpoints. The kit accepts 2–5,000 GP poses or frames, up to 12 gates and a compact layout of at most 500,000 characters. The numeric guards on pose coordinates and angles are ±250 units and ±1,440 degrees. The world and task constraints still apply.

## Read the report

Each row in `results` identifies its view and scene. Start with `status` and `reason`. GP also reports the layout and route status and individual condition checks when reached.

| Status | Interpretation |
| --- | --- |
| `valid` | The verifier certified the required checks. |
| `violated` | A check found a violation, such as a collision or an excessive speed. |
| `unknown` | The verifier could not certify a required condition. Uncertified S motions score zero. When an unresolved GP check could change the score, the evaluator withholds the aggregate and reports the affected item. |
| `missing` or `format_error` | The file is absent or its contents fail the input contract. |
| `evaluator_error` | Inspect the failing row. The program withholds aggregate scores and exits with an error. |

All component scores are averages on a 0–100 scale. The development weights are

```text
S       = 0.85 SSR + 0.10 SFS + 0.05 ME
GP      = 0.90 JSR + 0.10 FLSR
Overall = 0.75 S   + 0.25 GP
```

**Strict success rate (SSR).** A continuously verified S motion earns 100. All other motions earn zero.

**Soft feasibility score (SFS).** Verified S motions earn 100. For eligible geometric failures the kit estimates contact severity by adaptive sampling. At each contact it takes the larger of overlap fraction and a local correction distance scaled by 10% of the relevant body width, capped at one. The peak over contacts is H. W sums the area under each contact pair's sliding maximum over one width of motion. On timed segments the progression uses the larger of travel and elapsed time times the speed limit, normalized by width. The score is `min(99, 100 × (1 − H) × exp(−max(0, W − H)))`. Duration and repeated contacts can both reduce the score. The proxy estimates contact severity. Only the continuous verifier determines strict success. Format, endpoint, clock, deadline or speed failures and unresolved S motions earn zero.

**Motion efficiency (ME).** For a verified motion, sum translation distance plus rotation in absolute radians times the farthest vertex radius, over every body and segment. ME is `100 × min(1, reference cost / submitted cost)`. Failed motions receive zero.

**Joint success rate (JSR) and functional layout success rate (FLSR).** To qualify for any GP credit, submit a correctly structured layout and a complete route with the specified endpoints. For dynamic tasks include all bodies in every frame and strictly increasing timestamps from zero. A missing, empty, malformed or endpoint-inconsistent route earns zero. FLSR requires certified feasibility and all functional checks on the proposed layout. The submitted motion can establish feasibility. If it fails, the verifier can also seek a different motion. JSR additionally requires the submitted motion itself to pass in the proposed layout. A functional layout with a failed submitted motion earns 10 GP points if feasibility is independently certified. A fully valid pair earns 100.

### Reading GP results

The evaluator checks each listed condition separately, including multiple sections with the same condition name. For a heading exclusion, a local placement that fits even with boundary contact is a counterexample, regardless of its reachability. For a required notch, the original endpoint must fit and the added material after filling the specified box must overlap solid space by more than 1e-9 square units. If the question requires a new goal post distinct from the initial pair, that overlap must occur on one separate interior obstacle containing neither initial post center.

The development examples and the competition use different task sets. Use the conditions and any additional verification rules in the individual prompt. An unresolved GP check that could change the score sets `pending` and leaves `scores` null. A failed condition can settle a layout as invalid even if a different check is inconclusive.

## Keep inference separate

`inputs.py` reads only the identifier, prompt and named PNG. Use the identifier for bookkeeping. Generate each view independently, then run the verifier. `specs/S.json` contains exact development geometry and reference costs. This can reveal a possible GP layout. `specs/GP.json` contains the fixed context and conditions from the public GP prompts. Neither file contains reference trajectories. Do not give the model access to scoring files, the companion view, references or verification feedback during a reported inference run.


## Licensing

The Python code and dependency specification use Apache 2.0. The data, specifications and documentation use CC BY 4.0. See `LICENSE.md` for attribution and license texts.
