# Four-condition user study

The study compares Images, Text, 3D Layout, and 3D Gaussian Splatting. Each of 16 participants completes four practice trials and four blocks of four timed trials, with a fixed reference object and three movable targets per scene.

## Prepare study materials

Use the reviewed benchmark's ScanNet++ scenes, ground-truth queries, and accepted descriptions from [benchmark construction](benchmark.md). The local study specification contains a `practice` array of four scene entries and a `formal` array of four arrays with four entries each. Each entry has `scene_id` and `target_ids` (four ordered object IDs from the scene's `all_target.objects`). It may also include a `title` and a `target_aliases` object. Select scenes with three views and trainable 3D GS inputs. Review the fixed reference and movable targets before running the study.

```sh
python -m pip install -e '.[study]'
python -m egolayout.study.prepare build --spec work/study-spec.json \
  --manifest work/benchmark.json --ground-truth work/queries \
  --descriptions work/descriptions --data-dir work/study
```

For the 3D GS condition, use [ScanNet++ 3DGS-demo](https://github.com/scannetpp/3DGS-demo) (revision `4997e9fd1630c4ff387805f4b3ab66adb8c7eb30`) with its CUDA dependencies and authorized undistorted DSLR images, transforms, and COLMAP inputs. The trainer creates a 30,000-iteration PLY per scene. If those PLYs already exist, start at conversion. Conversion needs Node.js and produces View-1-aligned WebGL browser assets.

```sh
python -m egolayout.study.gaussians train --data-dir work/study \
  --trainer third_party/3DGS-demo --scannetpp-root "$SCANNET_RAW" \
  --training-root work/gs-training
python -m egolayout.study.gaussians convert --data-dir work/study \
  --training-root work/gs-training
python -m egolayout.study.prepare enable-collection --data-dir work/study
```

To reuse the paper's existing materials, point `--data-dir` at a private workspace with the imported `scenes/` snapshots. Set `--materials-root` to the original material bundle with `study_plan.json`, `gaussian/assets/`, and its optional review, localization, and highlight files. Preserve those files and their revision hashes together.

## Run and analyze the study

```sh
python -m egolayout.study.server --data-dir work/study
python -m egolayout.study.analysis --data-dir work/study --out work/study-analysis
```

Open the private researcher link printed by the server. Use the review preview to check all four conditions and open the participant tutorial. Assign an unused slot and share its participant link. The researcher interface supports session exports. Use a desktop browser with WebGL2.

Analyze a complete set of 16 formal sessions. The script excludes practice runs and produces participant-level summaries, Friedman permutation tests, Holm-adjusted pairwise signed-rank tests, and bootstrap intervals for the paper's 12 measures. The output includes individual-level statistics and belongs in the private workspace.
