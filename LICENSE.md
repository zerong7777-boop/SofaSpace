# SofaSpace licenses

## Data and documentation

The SofaSpace dataset and its documentation are licensed under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/). The [full legal text](LICENSES/CC-BY-4.0.txt) is included in this repository.

This covers prompts, images, task metadata, solutions, input groups, diagrams, documentation, practice submissions and the JSON specifications used for local evaluation. When sharing this material, give appropriate credit, provide a link to the license and indicate any changes. Please retain any supplied attribution notices.

Suggested attribution

> SofaSpace v1.0.0 by Ze Rong, Kun Shi and Zhedong Zheng (2026). https://sofaspace-project.github.io/ · CC BY 4.0, https://creativecommons.org/licenses/by/4.0/

## Code

The Python and JavaScript source code, including the development evaluator, input loader and practice checker, and the dependency specification in the kits are licensed under the [Apache License, Version 2.0](LICENSES/Apache-2.0.txt). The license text is also included in the root LICENSE file. The data and documentation in those archives retain their CC BY 4.0 license. Dependencies installed separately, including NumPy and Shapely, retain their own licenses.

## Research reference

Ze Rong, Kun Shi and Zhedong Zheng. [SofaSpace: A Benchmark for Executable Visual Spatial Reasoning in Continuous Motion and Environment Construction](https://arxiv.org/abs/2611.32285), 2026.


## Adaptations in this repository

The worked solutions are formatted as JSON files. The practice checker exposes the same geometric checks through a Python function. The diagrams replay previously published motions, with new labels and playback timing. Code in the devkit directory is distributed as in the v1.0.0 development kit.
