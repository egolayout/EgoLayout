# EgoLayout

Code for the paper *EgoLayout: Towards a Structured Human-Understandable Scene Representation from Egocentric Views*. The repository supports scene annotation, EgoLayout-Bench construction and model evaluation, and the four-condition human study.

## Layout

| Path | Purpose |
|---|---|
| `egolayout/annotation/` | RGB video reconstruction and object annotation, plus the ScanNet++ mesh-annotation branch |
| `egolayout/benchmark/` | View selection and review, description preparation, and fixed evaluation queries |
| `egolayout/evaluation/` | Shared prompt and scoring for six open-weight and four API models |
| `egolayout/study/` | Participant and researcher interfaces, Gaussian asset preparation, and statistical analysis |

## Run

Use Python 3.10 or later. Install the code from the repository root.

```sh
python -m pip install -e .
```

- [Build EgoLayout-Bench](docs/benchmark.md) from authorized ScanNet++ and Ego4D/EgoTracks inputs.
- [Evaluate models](docs/evaluation.md) using the reviewed benchmark and a local checkpoint or an API endpoint.
- [Run and analyze the human study](docs/study.md) with reviewed scene materials and local session storage.

Keep datasets, weights, credentials, and generated artifacts in a local workspace such as `work/`. The paper's exact benchmark and study require the corresponding reviewed material bundles. See the bundled notices for the browser libraries and fonts.

## Citation

```bibtex
@misc{wang2026egolayoutstructuredhumanunderstandablescene,
  title = {EgoLayout: Towards a Structured Human-Understandable Scene Representation from Egocentric Views},
  author = {Yue Wang and Yu Zhao and Meishan Zhang and Guohong Fu and Min Zhang},
  year = {2026},
  eprint = {2612.08858},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.08858},
}
```
