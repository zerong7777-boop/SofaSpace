# Run a model on the development set

Use separate directories for inputs, predictions and reports. The input loader yields only the ID, prompt and PNG for the selected view. Keep the ID for saving the answer. A model should see just the prompt and image, even when a second view has the same ID.

## Inspect the first task

From the repository root, run the following commands.

```bash
python scripts/download.py dev
python devkit/inputs.py dev/SofaSpace_S_Dev100.zip --id SS3K-DV0001
```

For a custom runner, import the loader directly.

```python
from devkit.inputs import iter_inputs

for task_id, prompt, png in iter_inputs("dev/SofaSpace_S_Dev100.zip"):
    print(task_id, len(png), prompt[:100])
    break
```

For training, run `python scripts/download.py train`. The archives include worked answers in `train/<id>/reference_answer.json`. The input loader skips those files. See the [dataset card](https://huggingface.co/datasets/ZeRong7777/SofaSpace) for archive structure and licensing. If you trained an adapter here, [run it directly on a development task](../training/README.md#score-a-development-prediction).

## Optional local VLM example

If you already serve an open-weight vision-language model on your machine with an OpenAI-compatible chat completions endpoint, try one development input. The script sends one PNG and one prompt per request to `127.0.0.1` on port 8000. Override the served model name or port as needed. It does not install weights or start a server.

```bash
python scripts/predict.py --view S --id SS3K-DV0001 --model Qwen/Qwen3.5-9B
python devkit/evaluate.py predictions --view S --ids SS3K-DV0001 --output outputs/one.json
python visualization/replay.py predictions --view S --id SS3K-DV0001 --output outputs/one.html
```

The example requests temperature 0 and 32,768 output tokens. It saves the returned message content verbatim. Configure the server to put reasoning in a separate field if needed. No JSON extraction, automatic retries or revision steps are applied. This is a development example. The paper's model configurations and evaluation protocol are described in Appendix C.

## Score both views

Use `--all` to run all 100 development cases in a view. These commands can take substantial GPU time. Existing outputs are skipped. Choose a new `--out` directory for each model or decoding setting.

```bash
python scripts/predict.py --view S --all --out predictions/run1
python scripts/predict.py --view GP --all --out predictions/run1
python devkit/evaluate.py predictions/run1 --workers 3 --output outputs/run1.json
```

Each answer must be a single JSON object without Markdown or explanatory text. Save the files using this structure.

```text
predictions/run1/
  S/SS3K-DV0001.txt
  GP/SS3K-DV0001.txt
  ...
```

The [evaluation guide](../devkit/README.md) gives the schema, missing-answer policy and exact formulas. Reference answers, evaluator specifications and paired views belong outside the inference environment. See the [competition rules](https://www.codabench.org/competitions/18929/#/pages-tab) before preparing a challenge submission.
