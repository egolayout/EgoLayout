# Scene annotation and benchmark construction

Use authorized local copies of ScanNet++ and Ego4D with EgoTracks. Place generated files under `work/`. Geometry and orientation inference require GPU model environments. The review and query tools run on CPU.

## Annotation

Install `python -m pip install -e '.[annotation]'` and the runtime dependencies of the upstream repositories below. Use the upstream CUDA installation instructions and the corresponding model files. The default checkout and checkpoint paths can be overridden on `python -m egolayout.annotation --help`.

| Component | Upstream checkout | Default checkpoint |
|---|---|---|
| G3T-Long | [g3t](https://github.com/g3t-paper/g3t), `193ce19574b73f0778a475ee54aadeb848e86b88` | `checkpoints/g3t` from `thatbrguy/g3t` |
| RAM++ | [recognize-anything](https://github.com/xinyu1205/recognize-anything), `7cb804a8609e9f4b1a50b7f31436d2df40bb9481` | `checkpoints/RAM++/ram_plus_swin_large_14m.pth` |
| SAM 3.1 | [sam3](https://github.com/facebookresearch/sam3), `8e451d5eb43c817b64ae7577fb7b9ae223db88a9` | `checkpoints/SAM3.1/sam3.1_multiplex.pt` |
| Orient-Anything V2 | [Orient-Anything-V2](https://github.com/SpatialVision/Orient-Anything-V2), `73b11c9dc83e84daeb563d0c766831f2c66b0a18` | `checkpoints/Orient-Anything-V2/rotmod_realrotaug_best.pt` |

Use `third_party/<checkout>` for the default checkout locations. For G3T-Long, provision the official SALAD and DINO loop weights in `third_party/g3t/vggt_long/weights`. Apply the SAM patch before installing SAM 3.1 from the checkout.

```sh
git -C third_party/sam3 apply --unidiff-zero ../../patches/sam3-local-changes.patch
python -m egolayout.annotation --video-path clip.mp4 --output-dir work/clip
```

The video path samples frames, reconstructs with overlapping G3T-Long windows, selects View 1 and two additional views, predicts categories with RAM++, tracks each category with SAM 3.1, consolidates fragments, and estimates boxes and horizontal headings. Supply reviewed tagger frames with `--tagger-images` when available.

For ScanNet++, run the following for each licensed scene. It uses the official mesh and instance annotations, then estimates headings from iPhone frame crops. Supply the official `metadata/instance_classes.txt`.

```sh
python -m egolayout.annotation --scannetpp-scene-dir "$SCANNET_RAW/$SCENE" \
  --scannetpp-instance-classes "$SCANNET_CLASSES" \
  --output-dir "work/scannet-annotations/$SCENE"
```

For Ego4D, the batch runner reads `ego4d.json`, `v2/egotracks/egotracks_{train,val}.json`, and videos in `v2/full_scale/`. It uses `ffmpeg` to extract candidate clips and can use configured AWS access to fetch missing licensed files. Use `--plan-only` to inspect the job list and `--max-scenes 1` to check the runtime before processing the corpus.

```sh
python -m egolayout.benchmark.ego4d --ego4d-root "$EGO4D_RAW" \
  --processed-root work/ego4d-annotations --all-scenes
```

## View review and fixed queries

1. Generate ScanNet++ iPhone candidates, then export a reviewer package.

   ```sh
   python -m egolayout.benchmark.scannetpp_candidates --raw-root "$SCANNET_RAW" \
     --processed-root work/scannet-annotations --output-root work/scannet-candidates
   python -m egolayout.benchmark.scannetpp_manual_selection \
     --candidate-root work/scannet-candidates --output-root work/scannet-review
   ```

   Serve the generated reviewer package with `python -m http.server --directory PATH`. Select one or two supplementary views per retained scene and export the reviewer JSON files into `work/scannet-audit/`. Build the audited scene tree:

   ```sh
   python -m egolayout.benchmark.scannetpp_audited_builder \
     --audit-root work/scannet-audit --source-root work/scannet-annotations \
     --candidate-root work/scannet-candidates/scenes --output-root work/scannet-audited
   ```

2. Review the selected Ego4D views for shared content, viewpoint variation, and quality. Serve the review directory and export decisions to `work/ego4d-audit.json`.

   ```sh
   python -m egolayout.benchmark.review prepare \
     --ego4d-root work/ego4d-annotations --out work/ego4d-review
   ```

3. Freeze the reviewed inputs, then compile visible-view labels and fixed 3D queries. The manifest records selected images and annotation hashes. Use the published split if available to recover the paper’s exact scene identities.

   ```sh
   python -m egolayout.evaluation build-manifest \
     --scannet-root work/scannet-audited/pipeline_processed \
     --ego4d-root work/ego4d-annotations --ego4d-audit work/ego4d-audit.json \
     --output work/benchmark.json
   python -m egolayout.evaluation prepare \
     --manifest work/benchmark.json --output-dir work/queries
   ```

## Scene descriptions

Set `GEMINI_API_KEY` for Gemini 2.5 Pro. Repeat `--scene SOURCE/SCENE_ID` for selected scenes. Review the drafts against the ordered images, edit unsupported claims, and export the accepted descriptions. For a second review pass, use the first pass's accepted description directory as `--drafts`.

```sh
python -m egolayout.benchmark.descriptions --manifest work/benchmark.json \
  --scene "scannetpp/$SCENE" --out work/description-drafts
python -m egolayout.benchmark.review prepare --manifest work/benchmark.json \
  --drafts work/description-drafts --out work/description-review
python -m egolayout.benchmark.review apply-descriptions \
  --audit work/descriptions-audit.json --out work/descriptions
```
