<h1 align="center">Object-Specific Spatial Biases in Diffusion Noise</h1>

<p align="center">
  Song Yan<sup>1</sup> · Wei Zhai<sup>1,†</sup> · Zixun Fang<sup>1,2</sup> · Yawen Shao<sup>1,2</sup><br>
  Chenfeng Wang<sup>1,3</sup> · Tao Zhang<sup>4</sup> · Min Li<sup>5,†</sup> · Zheng-Jun Zha<sup>1</sup>
</p>
<p align="center">
  <sup>1</sup> University of Science and Technology of China · <sup>2</sup> Tongyi Lab, Alibaba Group<br>
  <sup>3</sup> Li Auto Inc. · <sup>4</sup> Huazhong University of Science and Technology<br>
  <sup>5</sup> Xi’an High-tech Research Institute<br>
  <em>† Corresponding authors</em>
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.47593"><img alt="arXiv 2612.47593" src="https://img.shields.io/badge/arXiv-2612.47593-B33A40?logo=arxiv&amp;logoColor=white"></a>
  <a href="https://arxiv.org/pdf/2612.47593"><img alt="Paper PDF" src="https://img.shields.io/badge/Paper-PDF-36715E"></a>
  <a href="prompts.jsonl"><img alt="1,600 text prompts" src="https://img.shields.io/badge/Prompts-1%2C600-536EA2"></a>
  <a href="#citation"><img alt="BibTeX citation" src="https://img.shields.io/badge/BibTeX-705783?logo=latex&amp;logoColor=white"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-596472"></a>
</p>

## 📢 News

- **2026-12-31** · We released the experimental code and [1,600 prompts](prompts.jsonl) for 1,024 object pairs.
- **2026-12-30** · We submitted the [paper](https://arxiv.org/abs/2612.47593) to arXiv.

## Abstract

A text prompt can specify both objects and their locations, yet changing the random seed can reverse their order. **Does the initial noise favor a particular arrangement even when the prompt asks for the opposite?**

We use attention at the first denoising step to estimate each noun’s sensitivity to the 16 noise channels. We combine the difference between two nouns’ sensitivities with a spatial gradient to define an edit for a new pairing. When we change one coefficient along this direction, the objects shift toward the same relative order on average, even as the prompt reverses.

[![Four object pairs under opposite prompts. Increasing one noise coefficient shifts each pair toward the same relative order in both rows.](https://arxiv.org/html/2612.47593v1/fig1_assignment.png)](https://arxiv.org/html/2612.47593v1#S1.F1)

*In panel (a), the toothbrush ends up left of the orange in both rows. Only the top prompt asks for that order. Panels (a–d) show all four pairs that fully reversed order under both prompts. Panels (e–f) summarize all 256 held-out pairs.*

### One edit, two opposite instructions

We raise the coefficient along the learned direction from −2 to +2, averaging over two settings of an orthogonal control. The spatial margin measures relative displacement along the **same physical axis** in both rows. Success is scored against **each prompt’s own instruction**, with changes reported in percentage points (pp).

| SD3.5-Medium · 256 pairs | Margin shift | Success change | Success change with control edit |
| :--- | ---: | ---: | ---: |
| Original instruction | **+0.193** | **+13.48 pp** | +0.98 pp |
| Reversed instruction | **+0.247** | **−17.97 pp** | −2.34 pp |

The same edit helps one instruction and hurts its reverse. Measuring only the success rate averaged across prompts would hide this bias. On 32 pairs with two fresh samples each, FLUX.1-dev shows a smaller shift in the same direction. See [Table 6](https://arxiv.org/html/2612.47593v1#S4.T6) for confidence intervals and [Table 11](https://arxiv.org/html/2612.47593v1#A3.T11) for the replication.

## Quick start

### Rebuild an input from Figure 3 on CPU

Use Python 3.12. The input check needs no model weights. For GPU sampling, choose a [PyTorch build](https://pytorch.org/get-started/locally/) that matches your CUDA setup.

```bash
git clone https://github.com/Shawn-CodeDev/NoiseSpatialBias.git
cd NoiseSpatialBias
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.0 numpy==2.4.6 scipy==1.17.1
```

[![Two draws of a truck and a giraffe, reciprocal patch-mean exchanges, and a checkerboard control. The truck follows the exchanged means in this example.](https://arxiv.org/html/2612.47593v1/fig2_exchange.png)](https://arxiv.org/html/2612.47593v1#S4.F3)

*All five images use “a photo of a truck left of a giraffe.” Read left to right as `AA`, `BB`, `BA`, `AB`, and `C`. Of 64 pairs, only this one showed a full reversal after each mean exchange while still satisfying the prompt after the checkerboard edit.*

To construct the middle panel, take the mean of each 8 × 8 patch from draw B and the within-patch residual from draw A.

```bash
python run.py --pair-id sp188 --seed 210804686618432296 \
  --donor-seed 785390312688829092 --arm BA --output runs/input
python -c 'import json; print(json.load(open("runs/input/input.json"))["input_sha256"])'
```

The expected SHA-256 is `8bbab20ecbde7c967c4107c2241487b9526e255e6383f55612cd6a646ca0b4ac`. It covers the raw float32 tensor bytes in `latent.npy`, excluding the NumPy file header. Use a fresh output path for each run.

### Generate images and capture spatial scores

Sampling uses one CUDA device with bfloat16 support. Accept the model terms for [SD3.5-Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) or [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev), then download the Diffusers checkpoint. The local directory must contain `model_index.json`.

```bash
python -m pip install torchvision==0.27.0 diffusers==0.38.0 transformers==5.10.2 \
  accelerate==1.13.0 sentencepiece protobuf safetensors pillow
hf auth login
export MODEL=sd35m
export MODEL_DIR="$HOME/models/sd35m"
hf download stabilityai/stable-diffusion-3.5-medium --local-dir "$MODEL_DIR" --max-workers 1
```

Generate all five conditions for two pairs, the minimum for a paired interval. The first uses the inputs shown in Figure 3.

```bash
run_exchange() {
  for arm in AA BB BA AB C; do
    python run.py --model "$MODEL" --model-dir "$MODEL_DIR" \
      --pair-id "$1" --seed "$2" --donor-seed "$3" --arm "$arm" \
      --output "runs/exchange/$1-$arm" || return 1
  done
}

run_exchange sp188 210804686618432296 785390312688829092
run_exchange sp128 792456028726798479 285940375971964382
python effects.py exchange runs/exchange/* --metric score > runs/exchange.json
```

[sampling.py](sampling.py) adds `final.png` and `trace.npz` to the input files. The trace contains the noise schedule, a per-step 8 × 8 grid of attention contrasts between the two nouns, and a score measuring how closely the contrast follows the requested direction. In `exchange.json`, compare `mean_change` and `checker_change` to see how strongly the score responds to each edit over time.

For FLUX.1-dev, set `MODEL=fluxdev`, point `MODEL_DIR` at a local `black-forest-labs/FLUX.1-dev` checkpoint, and use a separate run directory. Both models generate 1024 × 1024 images with 28 steps by default. Use `--steps 14` for the short schedule.

## Test the same noise edit under opposite prompts

Render **the same edited tensor twice**, changing only the direction word. This walkthrough uses four fitting pairs and two new combinations from Figure 1 (8 fitting runs and 16 test runs). The main experiment in the paper uses four draws for each of 192 fitting pairs and tests the edit on 256 other pairs.

### 1. Fit one vector per noun

Use unedited `base` runs from a single model. Each training pair needs the same number of distinct seeds, with at least two per pair. [fit.py](fit.py) uses only the first grid in each trace to estimate the noun vectors. Both test nouns must appear in the fit, each with a different partner.

```bash
for pair in sp053 sp058 sp059 sp092; do
  for seed in 17 29; do
    python run.py --model "$MODEL" --model-dir "$MODEL_DIR" \
      --pair-id "$pair" --seed "$seed" --arm native \
      --output "runs/fit/$pair-$seed"
  done
done
python fit.py runs/fit/* --output runs/nouns.npz
```

### 2. Change one coefficient at a time

[noise.py](noise.py) combines the difference between the two noun vectors with a spatial gradient along the original request. The control uses the same gradient with an orthogonal channel direction. In `pp`, `pm`, `mp`, and `mm`, the first letter sets the noun coefficient and the second sets the control (`p` = +2, `m` = −2). The other components of the initial noise stay fixed.

```bash
for pair in sp296 sp341; do
  for wording in base direction; do
    for arm in pp pm mp mm; do
      python run.py --model "$MODEL" --model-dir "$MODEL_DIR" \
        --pair-id "$pair" --seed 37 --wording "$wording" --arm "$arm" \
        --dictionary runs/nouns.npz --output "runs/reversal/$pair-$wording-$arm"
    done
  done
done
python effects.py reversal runs/reversal/* --metric score > runs/reversal.json
```

Compare `original_noun.mean` and `reverse_noun.mean` inside `effects`. Both curves use the original axis. Their average, `common_noun.mean`, measures the response shared by opposite instructions. Half their difference, `modulation.mean`, measures how much the response changes with the instruction.

### 3. Measure final placement

For image metrics, first evaluate each `final.png` with [GenEval](https://github.com/djghosh13/geneval). Save its per-image result under the key `official_detail` in `eval_geneval.json` beside the image. The reader expects the exact `prompt`, a boolean `correct`, and `details` as a JSON-encoded string mapping object names to lists of `[x1, y1, x2, y2, confidence]` boxes.

```bash
python effects.py reversal runs/reversal/* --metric margin > runs/margin.json
python effects.py reversal runs/reversal/* --metric success > runs/success.json
```

`margin` measures relative position on the original axis. `success` follows the active prompt and reports changes in proportions. Multiply by 100 for percentage points. [effects.py](effects.py) averages seeds within each pair and resamples whole pairs 10,000 times for 95% intervals.

<details>
<summary><strong>Prompt variants and available experiments</strong></summary>

Each record in [prompts.jsonl](prompts.jsonl) includes the full text, two object names, the direction, and a wording label. The table illustrates the four variants for `sp188`.

| Wording | Requested relation | Available pairs |
| :--- | :--- | ---: |
| `base` | truck left of giraffe | 1,024 |
| `direction` | truck right of giraffe | 320 |
| `order` | giraffe left of truck | 64 |
| `inverse` | giraffe right of truck | 192 |

The `direction` and `order` variants reverse the requested arrangement. The `inverse` variant preserves it by reversing both noun order and direction.

For the main intervention, the paper fits on `sp000`–`sp127` and `sp192`–`sp255`, uses `sp128`–`sp191` for the pilot, and tests on `sp256`–`sp511`.

| `effects.py` experiment | Wordings per pair and seed | Arms per wording |
| :--- | :--- | :--- |
| `exchange` | One | `AA BB BA AB C` |
| `wordings` | All four | `AA BA C` |
| `fixed` | One | `pp pm mp mm` |
| `reversal` | `base direction` | `pp pm mp mm` |
| `reflection` | One | `native noun ortho` |

Supply a distinct `--donor-seed` for patch exchanges and a model-specific `--dictionary` for fixed edits and reflections. Each analysis needs at least two pairs, complete sets of runs, and a common model, schedule, and dose.

Use [effects.py](effects.py) for new runs. [panel.py](panel.py) expects the study’s full 13-group measurement archive, which is outside this code and prompt release.

</details>

## Citation

```bibtex
@article{yan2026objectspecificspatialbiasesdiffusion,
  title={Object-Specific Spatial Biases in Diffusion Noise},
  author={Song Yan and Wei Zhai and Zixun Fang and Yawen Shao and Chenfeng Wang and Tao Zhang and Min Li and Zheng-Jun Zha},
  journal={arXiv preprint arXiv:2612.47593},
  year={2026},
  eprint={2612.47593},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.47593}
}
```

## License

The [MIT License](LICENSE) covers the experimental code. The model weights have separate terms.
