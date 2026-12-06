<h1 align="center">GeoSym127K</h1>
<p align="center"><strong>Scalable Symbolically-verifiable Synthesis for Multimodal Geometric Reasoning</strong><br><strong>NeurIPS 2026</strong> · Evaluations and Datasets (ED) Track · <img src="assets/oral-badge.svg" alt="Oral" width="47" height="20"></p>

<p align="center"><a href="https://arxiv.org/abs/2605.16371">Paper</a> · <a href="https://huggingface.co/datasets/Tomie0506/GeoSym127K">Dataset</a> · <a href="#run-the-synthesis-engine">Quick start</a></p>

GeoSym127K pairs **51K geometry diagrams** with **127K questions** whose answers are computed symbolically. This repository contains the engine that generates the figures, renders their shaded regions, and derives exact answers from the same geometric construction.

<details>
<summary>Authors</summary>

Jinhao Jing, Zheng Ma, Jinwei Liang, Qiannian Zhao, Shuang Chen, Jing Yang, Prayag Tiwari, Jingjing Bai, Por L Yee, Benyou Wang, Zhan Su, and Lewei Lu

</details>

[![Overview of GeoSym, from geometric reasoning challenges through data synthesis to supervised fine-tuning and reinforcement learning.](assets/geosym_overview.png)](assets/geosym_overview.pdf)

## News

- **2026.09.24** · GeoSym127K was selected for an ![oral presentation](assets/oral-presentation.svg) at NeurIPS 2026 in the **Evaluations and Datasets (ED) Track**.
- **2026.05.06** · The GeoSym127K preprint is available on [arXiv](https://arxiv.org/abs/2605.16371).

## Highlights

- **Exact answers for shaded regions.** GeoSym matches a rendered region to the lines and arcs that bound it. The ![SymGT](assets/symgt.svg) solver uses those boundaries to compute its area symbolically.
- **Answer-verified reasoning data.** GeoSym-Instruct contains ![55,577](assets/verified-count.svg) chain-of-thought examples whose final answers were checked against the solver. The same symbolic comparison provides a reward for reinforcement learning.
- **Diagram-dependent reasoning.** On MathVerse Vision-Only, fine-tuning Qwen3-VL-8B-Instruct on Entry examples raised accuracy from 38.32% to ![60.53%](assets/mathverse-accuracy.svg).

## Synthesis pipeline

[![GeoSym synthesis pipeline showing the symbolic construction, builder, diagram renderer, ground-truth solver, and question and reasoning generator.](assets/pipeline.png)](assets/pipeline.pdf)

The builder records each construction step so the renderer and solver can use the same points, coordinates, and dependencies. The generator pairs the rendered diagram with a question and checks the proposed final answer against the solver’s result.

## Generated examples

![Sixteen GeoSym diagrams in a four-by-four grid, showing incircles, nested polygons, intersecting lines, and shaded regions.](assets/geosym-examples.png)

**Try the top-left diagram.** Triangle ABC has a right angle at C and legs of length 5. Its incircle touches BC at E. **How long is EC?**

<details>
<summary>Show the symbolic answer</summary>

**EC = 5 − 5√2/2.** The incircle touches the hypotenuse AB at its midpoint. Since the two tangents from B have equal lengths, BE = AB/2 = 5√2/2. Subtracting BE from BC gives EC.

</details>

## Data and benchmark

| Resource | Size | Use |
| --- | ---: | --- |
| GeoSym-Caption | 51,480 high-resolution diagrams with captions | Visual alignment |
| GeoSym127K | 127,364 questions with symbolic answers | Geometry questions across Entry, Hard, and Expert difficulty levels |
| GeoSym-Instruct | 55,577 answer-verified chain-of-thought examples | Supervised fine-tuning |
| GeoSym-Bench | 511 expert-curated problems | In-domain evaluation on complex diagrams |

[Browse the dataset files](https://huggingface.co/datasets/Tomie0506/GeoSym127K/tree/main)

## Selected results

Supervised fine-tuning improved Qwen3-VL-8B-Instruct on tasks that depend on reading the diagram or combining multiple reasoning steps. The two reported gains below come from different training settings.

| Evaluation | Baseline | GeoSym training setting | After fine-tuning | Gain |
| --- | ---: | --- | ---: | ---: |
| MathVerse Vision-Only | 38.32% | Entry SFT | 60.53% | **+22.21** percentage points |
| WeMath | 55.33% | Hard SFT | 61.52% | **+6.19** percentage points |

On Qwen2.5-VL-7B, GRPO on Entry examples reached an overall score of 44.99 with a Hard SFT checkpoint, compared with 42.60 when initialized from the base model. [Paper, Tables 5 and 6](https://arxiv.org/abs/2605.16371)

## Run the synthesis engine

This repository contains the core synthesis engine. The current command-line driver calls the ground-truth stage before it has a shaded input file. The example below runs a small batch from scratch by passing the builder output directly to the renderer, then running the solver and question generator.

<details>
<summary>Generate diagrams and question–answer pairs with Python 3.12</summary>

From the repository root, install the dependencies in a virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 opencv-python-headless==4.12.0.88 Pillow==12.2.0 sympy==1.14.0 timeout-decorator==0.5.0
```

Run the following from the same directory. Each invocation uses a fresh output directory and prints its location.

```bash
PYTHONPATH="$PWD/scripts" python - <<'PY'
import json
import os
from pathlib import Path
import tempfile

config = json.loads(Path("scripts/config_test.json").read_text())
output = Path(tempfile.mkdtemp(prefix="geosym-", dir=Path.cwd()))
os.chdir(output)

from main_mt_v1_test import MathGeoPipeline
from tools.shader import EnhancedDrawer

config["global"]["thread_num"] = 1
config["template"]["n"] = 3
config["template"]["derivation"]["round_range"] = [1, 1]
config["builder"]["rounds_distribution"] = {"0": 1, "1": 1}
Path("config.json").write_text(json.dumps(config))

pipeline = MathGeoPipeline("config.json")
pipeline.run_template()
pipeline.run_builder()
drawer = EnhancedDrawer(pipeline.config)
drawer.set_enhanced_data(pipeline.enhanced_jsons)
drawer.process()
pipeline.shaded_jsonl_path = drawer.shaded_jsonl_path
pipeline.run_gt()
pipeline.run_qa()
print("Images:", output / config["global"]["output_root"] / "images")
print("QA files:", output / config["qa"]["output_dir"])
PY
```

</details>

To customize the batch, adjust `template.n` for the number of base shapes, `template.derivation.round_range` for construction depth, or `shader.n_regions` for the number of shaded regions. [Example configuration](scripts/config_test.json)
