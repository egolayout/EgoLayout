"""Create a browser review for selected views or generated scene descriptions."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from .manifest import discover_scenes, load_manifest


def candidate_path(drafts, source, scene_id):
    directory = drafts / source / scene_id
    generated = directory / "candidate.md"
    return generated if generated.is_file() else directory / "scene_description.md"


def prepare(output, scenes, drafts=None):
    if not scenes:
        raise ValueError("The review has no scenes.")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for scene in scenes:
        identifier = scene["scene_id"]
        scene_name = f'{scene["source"]}/{identifier}'
        images = []
        for index, image in enumerate(scene["images"], 1):
            source = Path(image["path"])
            relative = f"images/{scene_name}/view-{index}{source.suffix.lower()}"
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            images.append(relative)
        record = {"scene_id": identifier, "source": scene["source"], "images": images}
        if drafts is not None:
            proposal = candidate_path(drafts, scene["source"], identifier)
            candidate = proposal.read_text(encoding="utf-8").strip()
            original = Path(scene["scene_dir"]) / "scene_description.md"
            record["original"] = original.read_text(encoding="utf-8").strip() if original.is_file() else candidate
            record["candidate"] = candidate
        records.append(record)
    mode = "descriptions" if drafts else "views"
    encoded = json.dumps(records, ensure_ascii=True)
    identifier = hashlib.sha256(encoded.encode()).hexdigest()
    (output / "review-data.js").write_text(
        f"window.review = {{id: '{identifier}', mode: '{mode}', scenes: {encoded}}};\n", encoding="utf-8"
    )
    shutil.copy2(Path(__file__).with_name("review.html"), output / "index.html")


def apply_descriptions(audit, output):
    value = json.loads(audit.read_text(encoding="utf-8"))
    if value.get("mode") != "descriptions":
        raise ValueError("Choose a description review export.")
    accepted = []
    for row in value["scenes"]:
        identifier, source, status = row["scene_id"], row["source"], row["status"]
        if (source not in {"scannetpp", "ego4d"} or not identifier or Path(identifier).name != identifier
                or identifier in {".", ".."} or status not in {"accepted", "rejected"}):
            raise ValueError(f"Invalid or incomplete decision for {source}/{identifier}.")
        if status == "accepted":
            description = row.get("description", "").strip()
            if not description:
                raise ValueError(f"Accepted description is empty: {source}/{identifier}")
            accepted.append((output / source / identifier / "scene_description.md", description))
    for target, description in accepted:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(description + "\n", encoding="utf-8")
        temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("prepare")
    input_source = build.add_mutually_exclusive_group(required=True)
    input_source.add_argument("--manifest", type=Path)
    input_source.add_argument("--ego4d-root", type=Path, help="Review candidate scene directories before filtering")
    build.add_argument("--drafts", type=Path, help="Directory containing generated descriptions")
    build.add_argument("--out", type=Path, required=True)
    apply = sub.add_parser("apply-descriptions")
    apply.add_argument("--audit", type=Path, required=True)
    apply.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "apply-descriptions":
        apply_descriptions(args.audit, args.out)
    else:
        if args.manifest:
            rows = load_manifest(args.manifest)["scenes"]
            if args.drafts:
                rows = [row for row in rows if candidate_path(args.drafts, row["source"], row["scene_id"]).is_file()]
        else:
            rows = discover_scenes(args.ego4d_root, "ego4d")
        prepare(args.out, rows, args.drafts)


if __name__ == "__main__":
    main()
