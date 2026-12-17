# Fine-tune Qwen3.5-9B on SofaSpace

The [SofaSpace Challenge](https://www.codabench.org/competitions/18929/#/pages-tab) has two tasks. In **S**, a model plans a motion through a given scene. In **GP**, it designs a layout and supplies a motion that works in that layout. Train one LoRA adapter per task.

| Task | Supervised output | Training examples | Development examples |
|---|---|---:|---:|
| [S](configs/s.yaml) · Motion planning | A sequence of poses or timed frames | 2,600 | 100 |
| [GP](configs/gp.yaml) · Joint layout and motion generation | A layout and a trajectory | 2,599 | 100 |

Both training archives come from the [public dataset](https://huggingface.co/datasets/ZeRong7777/SofaSpace). The examples below use these two archives and run from the repository root.

## Prepare the data

Use Python 3.10 or later in a fresh environment. For GPU training, install CUDA builds of PyTorch 2.10 and torchvision 0.25 that support BF16. The original runs used a single A100 80 GB. For the CPU checks, CPU builds of these packages suffice.

```bash
python -m pip install -r requirements.txt -r training/requirements.txt
python scripts/download.py train
python -m training.prepare_data
```

The last command checks S and GP. It validates the ZIP checksums, scene IDs, PNGs and answer structure. Leave the ZIPs in `train/` or pass `--train-dir` to both preparation and training.

To inspect just one task, use `--view S` or `--view GP`. The optional token check verifies that every supervised answer survives tokenization intact. The manifest records the training order, weights and token counts.

```bash
python -m training.prepare_data --view S --check-tokens --manifest outputs/s_order.jsonl
```

## Check the installation on CPU

```bash
python -m unittest discover -s training/tests -v
python -m training.smoke_test
```

The unit tests run offline. Downloading the development split enables an additional prediction test. The smoke test downloads the processor and architecture configuration, then initializes a tiny random model. It checks a training step, adapter export, reloading and generation on synthetic inputs. It requires no 9B weights. For an offline run, pass `--model-dir` with the processor files and the original `config.json`.

## Train an adapter

Choose either command or run both in sequence. Each run starts from the same pinned [base model](https://huggingface.co/Qwen/Qwen3.5-9B) and writes to a new directory.

```bash
python -m training.train_sft --view S  --output outputs/sft/S
python -m training.train_sft --view GP --output outputs/sft/GP
```

For a one-step GPU check, add `--max-updates 1` and use a separate output directory. The shell shortcut `bash training/scripts/train.sh S` uses the same defaults as the first command. Use `--model-dir` for a local copy of the base model and processor.

Each full run takes 325 optimizer steps. The trainer writes `training.jsonl` and exports adapters every 25 updates and at the end. Each step directory includes the adapter weights, PEFT configuration and `sofaspace.json`. Check `complete_epoch` before choosing an adapter. Exports omit optimizer state.

## Score a development prediction

Download the public development split and give the adapter a scene ID. The runner reads the adapter's task view and opens the matching input archive. It sends the PNG and prompt to the model. The evaluator uses the reference geometry separately.

```bash
python scripts/download.py dev
python -m training.inference --adapter outputs/sft/S/step0325 --dev-id SS3K-DV0001
python devkit/evaluate.py predictions --view S --ids SS3K-DV0001 --output outputs/s_check.json
python visualization/replay.py predictions --view S --id SS3K-DV0001 --output outputs/s_replay.html
```

For GP, use its own adapter and select GP in the evaluator.

```bash
python -m training.inference --adapter outputs/sft/GP/step0325 --dev-id SS3K-DV0076
python devkit/evaluate.py predictions --view GP --ids SS3K-DV0076 --output outputs/gp_check.json
```

Predictions go to `predictions/<view>/<id>.txt`. The runner preserves existing files. Specify `--output` for another location. To use a standalone example, replace `--dev-id` with `--prompt`, `--image` and `--output`.

```bash
python -m training.inference --adapter outputs/sft/S/step0325 --prompt examples/inputs/SS3-TR1021/prompt.txt --image examples/inputs/SS3-TR1021/input.png --output outputs/SS3-TR1021.txt
```

The runner uses greedy decoding with thinking off by default. Add `--thinking` to enable reasoning. It preserves the final response text and rejects truncated generations. The paper used sampled decoding with thinking enabled. For the full evaluation protocol, see Appendix C of the [paper](https://arxiv.org/abs/2611.32285).

## Training recipe

- **Sampling.** Shuffle the 2,600 training scene IDs once with seed 20261024. Keep the examples present in the selected archive, in that order. Each appears once.
- **Weighting.** For N examples in K [layout groups](configs/layout_groups.csv), each example from a group of size n receives weight N / (K × n). All groups contribute the same total weight. The groups capture repeated layouts. The dataset's `input_groups.csv` serves a separate purpose, identifying identical prompts and PNGs when making splits.
- **Supervision.** Use the original PNG, the public prompt and the default image processor. Disable thinking during training. Compute the mean next-token loss over the compact JSON answer and its end token. Mask the image, prompt, empty reasoning prefix and trailing newline.
- **Model.** Freeze the vision encoder and base weights. Attach rank-8 LoRA adapters to every linear layer in the language transformer blocks, with alpha 16 and dropout 0.05. This gives 248 adapted projections and 21,639,168 trainable parameters.
- **Optimization.** Use BF16, AdamW, a constant learning rate of 2e-5, zero weight decay and a gradient norm limit of 1. Accumulate eight single-example gradients and average over the actual batch size. The last GP batch contains seven examples.

See the [shared configuration](configs/qwen35_9b.yaml). The original GPU environment also included `flash-linear-attention==0.5.2` and `causal-conv1d==1.7.0` for faster linear attention.

## Benchmark configurations

The paper studies four views. **S and GP are the only challenge tasks.** The [R](configs/r.yaml) and [G](configs/g.yaml) configurations document the reconstruction and layout design experiments. Their training archives are outside the public v1.0.0 release.

| View | Training target | Layout groups | Optimizer steps |
|---|---|---:|---:|
| [S](configs/s.yaml) | Motion | 1,428 | 325 |
| [GP](configs/gp.yaml) | Layout and motion | 1,427 | 325 |
| [R](configs/r.yaml) | Reconstructed layout | 1,428 | 325 |
| [G](configs/g.yaml) | Layout meeting the design requirements | 1,392 | 321 |

[Development evaluator](../devkit/README.md) · [Prediction format](../docs/inference.md) · [Licenses](../LICENSE.md)
