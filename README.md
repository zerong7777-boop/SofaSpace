<div align="center">

<h1>SofaSpace</h1>

<strong>A Benchmark for Executable Visual Spatial Reasoning<br>in Continuous Motion and Environment Construction</strong>

<p>Ze Rong &nbsp; · &nbsp; Kun Shi &nbsp; · &nbsp; Zhedong Zheng<br>University of Macau</p>

<a href="https://arxiv.org/abs/2611.32285"><img src="assets/paper.svg" alt="Paper"></a>
<a href="https://sofaspace-project.github.io/"><img src="assets/project.svg" alt="Project page"></a>
<a href="https://huggingface.co/datasets/ZeRong7777/SofaSpace"><img src="assets/dataset.svg" alt="Dataset"></a>
<a href="devkit/README.md"><img src="assets/evaluation.svg" alt="Evaluation guide"></a>
<a href="https://www.codabench.org/competitions/18929/#/pages-tab"><img src="assets/challenge.svg" alt="Challenge"></a>

</div>

<p align="center"><img alt="Left, a rigid body turns through two bends and returns to its starting orientation. Right, a designed room forces a concave body to turn and clear posts." src="assets/teaser.gif" width="100%"></p>

**Can a sofa fit at both ends of a hallway and still get stuck halfway?** On the left, the body starts and finishes at −45°, yet the route turns through +45° between the bends. On the right, the task is to design a room and plan a route that lets a concave body disengage from the posts.

SofaSpace checks the entire rigid body throughout the motion. The benchmark covers **3,000 scenes** with four task views and a separate **534-task SofaSpace-Hard** stress set. The public **v1.0.0** release includes training and development data for planning (S) and joint layout and motion generation (GP), a CPU evaluator and an offline replay tool.

## Try two examples

With Python 3.10+ in a fresh environment, run the following commands. The examples use the CPU and come with the repository.

```bash
git clone https://github.com/SofaSpace-Project/SofaSpace.git
cd SofaSpace
python -m pip install -r requirements.txt
python examples/demo.py
```

Open **`outputs/demo.html`** in a browser. Switch from **Solution** to **Shortcut** in either scene. Both endpoints stay fixed. The shortcut collides between them. Select **Wall overlap** to inspect the contact, or drag the slider through the turn.

| Example | Model input | Worked answer |
|---|---|---|
| S · Double bend | [Image](examples/inputs/SS3-TR1021/input.png) · [Prompt](examples/inputs/SS3-TR1021/prompt.txt) | [Motion](examples/solutions/SS3-TR1021.json) |
| GP · Block the shortcut | [Image](examples/inputs/FT0068/input.png) · [Prompt](examples/inputs/FT0068/prompt.txt) | [Layout and motion](examples/solutions/FT0068.json) |

## Four ways to ask about a scene

| Task | Given | Produce |
|---|---|---|
| **S** · Continuous motion planning | Scene image and motion rules | A complete trajectory |
| **R** · Layout reconstruction | Scene image and specifications | The scene geometry |
| **G** · Layout design | Bodies, endpoints and functional requirements | A layout satisfying the requirements |
| **GP** · Layout and motion generation | The same type of design brief as G | A layout and a valid trajectory through it |

### Seven motion mechanisms

<p align="center"><img src="assets/mechanisms.gif" alt="Seven verified maneuvers showing preparatory rotation, route choice, retreat, continuous turning, concavity, moving other bodies and timing gates" width="100%"></p>

- **Geometric compatibility** covers continuous reorientation (C03) and concavity-aware maneuvering (C04).
- **Nonlocal maneuver planning** covers preparatory reorientation (C01), route selection (C02) and retreat and reconfiguration (C05).
- **Interactive and temporal coordination** covers multi-object rearrangement (C06) and spatiotemporal coordination (C07).

A scene can combine several mechanisms. [Explore the motions one at a time](https://sofaspace-project.github.io/#mechanisms) or [compare eight models on the same scene](https://sofaspace-project.github.io/#replay).

## Data and evaluation

[Hugging Face · v1.0.0](https://huggingface.co/datasets/ZeRong7777/SofaSpace) hosts the archives. The download script verifies SHA-256 checksums against the pinned release. Choose `dev` for the evaluation walkthrough or `train` for training data.

| View | Training tasks | Development tasks | Local evaluator |
|---|---:|---:|---|
| S | 2,600 | 100 | Continuous full-body checks |
| GP | 2,599 | 100 | Functional layout checks and route verification |

```bash
python scripts/download.py dev
python devkit/evaluate.py dev/SofaSpace_Dev_References.zip --ids SS3K-DV0001 SS3K-DV0076 --output outputs/check.json
python visualization/replay.py dev/SofaSpace_Dev_References.zip --view GP --id SS3K-DV0076 --output outputs/gates.html
```

The check covers one static and one timed scene in each view. Expect four valid results. Open `outputs/gates.html` to inspect the two bodies and gate schedules. Replace the reference ZIP with a directory of your predictions to inspect your own model.

**Keep inference separate from scoring.** Give the model the prompt and PNG for one view. The evaluator has exact development geometry, and a companion view may reveal a solution.

[Run your own model](docs/inference.md) · [Understand the scores](devkit/README.md) · [Replay predictions](docs/replay.md)

## Results from the paper

[Table 3](https://arxiv.org/abs/2611.32285) reports zero-shot success rates (%) on 300 test scenes per view and 534 Hard tasks. Hard includes planning and two kinds of judgment. The [challenge](#sofaspace-challenge) uses a separate selection and scoring rule.

| Model | Reasoning | S | R | G | GP | Hard |
|---|---|---:|---:|---:|---:|---:|
| GPT-6 Astra | xhigh | **99.00** | **26.67** | **60.33** | **58.33** | **90.64** |
| Claude Fable 5.1 | adaptive, max | 68.00 | 0.00 | 3.67 | 2.33 | 47.19 |
| DeepSeek V4.1 Flash | max | 47.67 | 0.00 | 24.33 | 6.67 | 7.87 |
| Gemini 4 Argon | high | 12.00 | 9.33 | 46.00 | 28.33 | 14.04 |
| GLM-5.3-Flash | max | 31.67 | 0.00 | 10.00 | 8.33 | 5.81 |
| Grok 4.7 | xhigh | 49.33 | 0.00 | 51.00 | 39.33 | 7.30 |
| Kimi K3 | max | 47.67 | 0.00 | 0.33 | 0.00 | 5.43 |
| Qwen3.5-9B | enabled | 4.33 | 0.00 | 3.67 | 2.33 | 2.06 |

### What changed after fine-tuning?

After one epoch on 2,600 S training scenes, Qwen3.5-9B passed **23/300 (7.67%)** under strict evaluation, up from **13/300 (4.33%)**. We froze the vision encoder and trained rank-8 LoRA adapters on the language model. Appendix D.1 gives the training settings.

<p align="center"><img src="assets/adaptation.gif" width="100%" alt="Qwen3.5-9B passes TE0004 after adaptation but collides on TE0003. The red rings mark overlaps with the obstacle."></p>

In the two examples from Figure D1, a small change in lateral clearance changes the verdict. The left pair shows a gain and the right pair a regression. Failed motions pause at a verified collision.

## SofaSpace Challenge

[Programmatic Spatial Reasoning · Track 2](https://www.codabench.org/competitions/18929/#/pages-tab) combines **225 S tasks** and **75 GP tasks** on one leaderboard. Planning contributes 75% of the overall score and joint design contributes 25%. The development kit implements the same weighting on the public development split. Visit CodaBench for participation rules, dates and submission access.

## Citation

```bibtex
@misc{rong2026sofaspace,
  title = {{SofaSpace}: A Benchmark for Executable Visual Spatial Reasoning in Continuous Motion and Environment Construction},
  author = {Rong, Ze and Shi, Kun and Zheng, Zhedong},
  year = {2026},
  eprint = {2611.32285},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2611.32285}
}
```

## License

[Apache 2.0](LICENSE) covers code. [CC BY 4.0](LICENSES/CC-BY-4.0.txt) covers data, documentation and figures. See [attribution and scope](LICENSE.md).
