"""Draft View 1 scene descriptions with Gemini 2.5 Pro."""

import argparse
import base64
import json
import mimetypes
import os
import re
from pathlib import Path
from urllib.request import Request, urlopen

from .manifest import load_manifest

MODEL = "gemini-2.5-pro"
SYSTEM = """You are an expert multimodal scene analyst. Your task: given multiple images of the
same scene taken from different viewpoints, produce a careful scene analysis and structured
annotation that is centered on the first image (index 0), which is the MAIN viewpoint. All textual
descriptions and relative-position judgments must be made with respect to that MAIN viewpoint unless
explicitly noted otherwise. The other images are only auxiliary: use them to resolve occlusions and
ambiguities in the MAIN view."""
PROMPT = """You are given multiple images of the same scene.
• Image 0 is the MAIN viewpoint, and all descriptions must be based on this view.
• Images 1…N are AUXILIARY viewpoints used only to resolve occlusions or ambiguities.
First, use all provided images to carefully analyze the entire scene, and then progressively complete
the following tasks.
1. Scene Type. Provide a concise label describing the type of scene (e.g., “indoor restaurant”,
“outdoor soccer field”, “kitchen”, “street intersection”).
2. Self Location (Main Viewpoint). Describe the location of the photographer in the MAIN viewpoint
using surrounding reference objects. Use short, clear phrases such as “standing near…”,
“in front of…”, “slightly to the left of…”.
3. Relative Spatial Relations (Main Viewpoint). Select several salient and scene-relevant objects
visible in the entire scene. Describe their relative positions using phrases such as “to the left
of”, “in front of”, “behind”, “slightly right of”, “near”, etc.
Combine the above three parts into a single coherent paragraph that serves as the final annotation
of the scene.
Output format:
<Annotation>
The agent is in {Scene Type}. Currently positioned {Self Location}. {Relative Spatial Relations}.
</Annotation>
Do not include any explanation, steps, lists, or reasoning. Output only the final annotation paragraph."""


def draft_description(images, endpoint, key):
    parts = [{"text": PROMPT}]
    for image in images:
        path = Path(image["path"])
        parts.append({"inlineData": {
            "mimeType": mimetypes.guess_type(path.name)[0] or "image/jpeg",
            "data": base64.b64encode(path.read_bytes()).decode("ascii"),
        }})
    body = {"systemInstruction": {"parts": [{"text": SYSTEM}]}, "contents": [{"parts": parts}]}
    request = Request(endpoint, data=json.dumps(body).encode(), method="POST", headers={
        "Content-Type": "application/json", "x-goog-api-key": key,
    })
    with urlopen(request, timeout=180) as response:
        value = json.load(response)
    for candidate in value.get("candidates", []):
        text = "".join(part.get("text", "") for part in candidate.get("content", {}).get("parts", [])
                       if not part.get("thought")).strip()
        text = re.sub(r"^<Annotation\s*>|</Annotation\s*>$", "", text, flags=re.IGNORECASE).strip()
        if text:
            return text
    raise RuntimeError("The endpoint returned no scene description.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scene", action="append", required=True, metavar="SOURCE/SCENE_ID")
    parser.add_argument("--endpoint", default=f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent")
    args = parser.parse_args()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        parser.error("Set GEMINI_API_KEY in the environment.")
    scenes = {f'{row["source"]}/{row["scene_id"]}': row for row in load_manifest(args.manifest)["scenes"]}
    if unknown := set(args.scene) - scenes.keys():
        parser.error(f"Unknown scene(s): {', '.join(sorted(unknown))}")
    for name in dict.fromkeys(args.scene):
        destination = args.out / name / "candidate.md"
        if destination.exists():
            continue
        text = draft_description(scenes[name]["images"], args.endpoint, key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        temporary.replace(destination)
        print(name, flush=True)


if __name__ == "__main__":
    main()
