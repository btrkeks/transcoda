# Transcoda V2.1

**Full-page optical music recognition: score image in, Humdrum `**kern` out.**

[![Paper: NeurIPS 2026](https://img.shields.io/badge/paper-NeurIPS%202026-6f42c1)](#citation)
[![Model: btrkeks/transcoda-v2.1](https://img.shields.io/badge/%F0%9F%A4%97%20model-btrkeks%2Ftranscoda--v2.1-ffd21e)](https://huggingface.co/btrkeks/transcoda-v2.1)
[![Dataset: btrkeks/transcoda-synthetic-test](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-btrkeks%2Ftranscoda--synthetic--test-ffd21e)](https://huggingface.co/datasets/btrkeks/transcoda-synthetic-test)
[![Code license: AGPL-3.0](https://img.shields.io/badge/code-AGPL--3.0-blue)](LICENSE)
[![Weights license: CC BY-NC 4.0](https://img.shields.io/badge/weights-CC%20BY--NC%204.0-lightgrey)](NOTICE.md)

Presenting at **NeurIPS 2026 (Atlanta)**: Hall C1 #A224, Fri Dec 11, 4:30-7:30 PM.

<p align="center">
  <img src="docs/figures/teaser.png" width="100%" alt="Left: the first bars of a public-domain IMSLP scan of Liszt's Hungarian Rhapsody No. 2 and the first lines of Transcoda's **kern output. Right: bar chart of mean OMR-NED, lower is better. Synthetic test: SMT++ 94.97, Legato 18.61, Transcoda beam 1.56, Transcoda with constrained decoding 1.25. IMSLP-Real: SMT++ 97.41, Legato 53.20, Transcoda beam 28.50, Transcoda with constrained decoding 22.59.">
</p>
<p align="center"><sub>Scan: Liszt, Hungarian Rhapsody No. 2, <a href="https://imslp.org/wiki/File:PMLP12453-Liszt_Klavierwerke_Peters_Sauer_Band_1_02_Ungarische_Rhapsodie_No_2_scan.pdf">IMSLP file 300584</a>, public domain. Scores: mean OMR-NED from <code>evaluation/</code>.</sub></p>

Transcoda is a 108M-parameter full-page OMR model trained exclusively on synthetic sheet music.
It pairs a ConvNeXt-V2 encoder and a 10-layer Transformer decoder with grammar-constrained decoding that enforces valid `**kern` syntax and spine structure.

## Results

Paper results in OMR-NED (%, lower is better) with 95% document-cluster bootstrap intervals:

| Decoding | Synthetic test (2,500) | IMSLP-Real (202) | IMSLP-Real renderability |
| --- | ---: | ---: | ---: |
| Beam search | 1.56 | 28.50 [23.71, 34.14] | 89.1% |
| Constrained greedy (default) | 1.25 | 22.59 [18.87, 27.21] | 100.0% |

See the [model card](docs/model-card.md) for intended use and limitations.

## Quickstart

Want to try it without local setup? Transcoda also powers [Clef (playclef.com)](https://playclef.com).

### Install

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), Rust, CMake, a C++ compiler,
and libvips, Cairo, and Pango. On Debian or Ubuntu:

```sh
sudo apt-get install build-essential cmake pkg-config libvips-dev libcairo2-dev libpango1.0-dev poppler-utils parallel
uv sync --frozen --all-extras
cargo build --locked --release
make -C vendor/musicxml2hum release -j 2
bash scripts/setup_verosim.sh
```

`--all-extras` installs CPU PyTorch. For CUDA, omit the `cpu` extra and install the PyTorch
wheel for your CUDA version:

```sh
uv sync --frozen --extra train --extra data --extra eval --extra constraints
```

### Read a page

```sh
uv run --no-sync python scripts/infer.py --image score.png --out score.krn
```

This downloads and verifies the released checkpoint on first run.
Pass `--device cuda` for GPU inference, `--checkpoint path.ckpt` for a local checkpoint,
or `--mode beam` for unconstrained beam search.
Input images are resized to width 1050 and padded or cropped to height 1485.

## How it works

<p align="center">
  <img src="docs/figures/architecture.png" width="100%" alt="Architecture: a fixed 1485 by 1050 pixel score image goes through a ConvNeXt-V2 encoder and a projector MLP, gets 2D sinusoidal positional encodings, and feeds the cross-attention of a 10-layer Transformer decoder. Constrained decoding masks the decoder's output before each **kern token is emitted.">
</p>

The ConvNeXt-V2 encoder maps a 1485x1050 page image to a feature grid with 2D sinusoidal positional encodings.
The Transformer decoder generates `**kern` tokens autoregressively, while constrained decoding masks tokens that would break `**kern` syntax or spine structure and pads short voices with invisible rests.

<p align="center">
  <img src="docs/figures/synthetic-data.png" width="100%" alt="Four synthetic pages rendered from GrandStaff test pieces. A clean render, the same page after scan degradation with ink blots, and two other degraded pages with stripes, a shadow and a grey background.">
</p>
<p align="center"><sub>Pages rendered from GrandStaff test pieces (MIT) with the released generator, seed 7.</sub></p>

All training data is synthetic. The generator renders public `**kern` scores with Verovio in dense,
varied layouts, injects performance markings excluded from the target, and applies scan degradations
(ink bleed, shadows, scanner noise, dirty rollers). See the [generation guide](docs/data-generation.md) for details.

<p align="center">
  <img src="docs/figures/qualitative.png" width="100%" alt="Top: two systems of a public-domain IMSLP scan of Liszt's Hungarian Rhapsody No. 2, marked Più mosso, with octave lines and clef changes. Bottom: the same two systems rendered from Transcoda's constrained-decoding output, which matches the scan closely.">
</p>
<p align="center"><sub>Liszt, Hungarian Rhapsody No. 2, IMSLP file 300584 (public domain), printed page 26, systems 4-5. This page scores 1.28% OMR-NED (IMSLP-Real mean: 22.59%).</sub></p>

## Reproduce the reported scores

Predictions, references, and frozen scores are included in `evaluation/`, so rescoring requires
no images or model weights. Build the parser and VeroSim first, then run with a fresh `--out` directory per cohort:

```sh
uv run --no-sync python scripts/verify_tools.py --cohort public --mode constrained --out outputs/public-cd
uv run --no-sync python scripts/verify_tools.py --cohort public --mode beam --out outputs/public-beam
uv run --no-sync python scripts/verify_tools.py --cohort synthetic --mode constrained --out outputs/synthetic-cd
uv run --no-sync python scripts/verify_tools.py --cohort synthetic --mode beam --out outputs/synthetic-beam
uv run --no-sync python scripts/verify_paper.py
```

These scripts check per-page scores, bootstrap intervals, renderability, and baseline comparisons.
See [docs/evaluation.md](docs/evaluation.md) for scoring rules and details.

## Regenerate predictions

```sh
uv run --no-sync python scripts/download_assets.py synthetic-test
uv run --no-sync python scripts/predict.py --dataset data/synthetic-test --mode constrained --out outputs/synthetic-cd.jsonl
uv run --no-sync python scripts/predict.py --dataset data/synthetic-test --mode beam --out outputs/synthetic-beam.jsonl
uv run --no-sync python scripts/predict.py --release evaluation/imslp-real-public.json --images data/imslp-public-images --mode constrained --out outputs/public-cd.jsonl
```

Use `--mode beam` for IMSLP-Real beam predictions. Both modes run in fp32 with a 2048-token limit,
repetition penalty 1.1, and length penalty 1.0 (beam width 3 for beam search; greedy with the timeline
rule for constrained decoding). Follow [docs/evaluation.md](docs/evaluation.md) to score new predictions.

## Obtain IMSLP-Real scans

This repository includes the IMSLP-Real references and metadata ([dataset card](docs/imslp-real-card.md)),
while the scans themselves remain on IMSLP. Review each file's terms in
[evaluation/imslp-file-licenses.tsv](evaluation/imslp-file-licenses.tsv), then use the helper script to list
the 79 IMSLP links and extract the 202 benchmark pages:

```sh
uv run --no-sync python scripts/download_imslp.py
# Save each permitted PDF as data/imslp-pdfs/<file_id>.pdf.
uv run --no-sync python scripts/download_imslp.py --pdf-dir data/imslp-pdfs --out data/imslp-public-images
```

You can also pass direct PDF URLs you have reviewed:

```sh
# urls.tsv columns: imslp_file_id and url
uv run --no-sync python scripts/download_imslp.py --download-urls urls.tsv --pdf-dir data/imslp-pdfs --download-only
```

Rasterization or crop differences relative to the original scans can slightly change predictions.

## Generate data and train

The [generation guide](docs/data-generation.md) covers source acquisition, conversion, label fixes,
continuation pages, rendering, and degradation. Fetch PDMX, GrandStaff, and KernScores yourself
under their respective licenses; we do not redistribute KernScores files or the training snapshot.
The released synthetic test split contains 1,500 PDMX and 1,000 GrandStaff pages.

After generating training data and preparing a validation split:

```sh
WANDB_MODE=offline uv run --no-sync python train.py config/camera-ready-v2.1.json --fresh_run=True
```

Training uses batch size 12, gradient accumulation 11, seed 42, bf16, and 10,695 updates
(2,000 warmup updates with cosine decay); the released checkpoint is from step 8,715.
The original 134-page real validation set is not public, so retraining requires your own validation split.

## Licenses

- Code, training configs, and generation scripts: [AGPL-3.0](LICENSE)
- `vendor/kern_parser`: PolyForm Noncommercial 1.0.0 (applies to that directory only)
- Model weights: CC BY-NC 4.0
- Original tokenizer, transcriptions, corrections, and dataset metadata: CC BY 4.0
- Source-derived assets keep their upstream terms (PDMX: CC BY 4.0; GrandStaff: MIT; IMSLP-Real disclosures in the [dataset card](docs/imslp-real-card.md))

See [NOTICE.md](NOTICE.md) for third-party notices and encoder weight terms.

## Citation

```bibtex
@inproceedings{transcoda2026,
  title = {Transcoda: End-to-End Zero-Shot Optical Music Recognition via Data-Centric Synthetic Training},
  author = {Dratschuk, Daniel and Swoboda, Paul},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2026}
}
```
