# Evaluate models on EgoLayout-Bench

Use the manifest and ground-truth directory produced in [benchmark construction](benchmark.md). Every model uses the same ordered RGB views, fixed target IDs, [prompt](../egolayout/evaluation/prompt.md), JSON parser, and scorer.

## Open-weight models

Use [the registry](../egolayout/evaluation/open_weights/model_registry.json) for model IDs, exact snapshot revisions, and the official repositories required by the spatial models. Download the selected snapshot (for example, with `hf download ID --revision REVISION --local-dir PATH`). Use a separate environment for each dependency group below. Select the PyTorch and torchvision builds for your CUDA runtime. The original environments used PyTorch 2.5.1 and torchvision 0.20.1.

| Model key | Runtime requirements |
|---|---|
| `qwen3_vl_8b`, `internvl35_8b`, `gemma4_12b` | `requirements/hf_general.txt` |
| `sensenova_si_8b` | `requirements/sensenova_inference.txt` and the official backend |
| `spatialstack_4b` | `requirements/spatialstack_inference.txt`, the official backend, and VGGT-1B |
| `cambrian_s_7b` | `requirements/cambrian_s_inference.txt` and the official backend |

```sh
python -m pip install -e .
python -m pip install -r requirements/hf_general.txt
python -m egolayout.evaluation.open_weights.evaluate \
  --model qwen3_vl_8b --model-path checkpoints/qwen3_vl_8b \
  --manifest work/benchmark.json --ground-truth-dir work/queries \
  --run-dir work/runs/qwen3_vl_8b
```

For spatial models, use `--repo-path` with the official checkout at the registry revision. For SpatialStack, also supply `--geometry-path` to the `facebook/VGGT-1B` checkpoint. Local decoding uses up to 1,024 new tokens. Gemma uses top-k 64 and top-p 0.95 sampling. The other models use greedy decoding.

## API models

The benchmark API identifiers are `claude-sonnet-5`, `gemini-3.1-pro-preview`, `gpt-5.6-sol`, and `qwen3.7-plus`. Set `OPENAI_API_KEY` (or pass the name of a different key variable with `--api-key-env`) and pass the base URL of an endpoint authorized for your benchmark images. The default protocol is Anthropic Messages for Claude and OpenAI Chat Completions for the other models. Claude uses a 4,096-token limit. The other models use endpoint decoding defaults.

```sh
python -m egolayout.evaluation run --model "$MODEL" --base-url "$BASE_URL" \
  --manifest work/benchmark.json --ground-truth-dir work/queries \
  --run-dir "work/runs/$MODEL"
```

## Score

```sh
python -m egolayout.evaluation score \
  --manifest work/benchmark.json --ground-truth-dir work/queries \
  --run-dir "work/runs/$MODEL"
```

Read `paper_scores` in `metrics.json` for the six benchmark measures. Scores are micro-averaged within each source and the overall result is weighted by scene counts (868 ScanNet++ and 716 Ego4D for the paper split). Use separate run directories for changes to the input manifest, prompt, model, or decoding settings.
