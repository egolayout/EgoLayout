# Fixed-target multiview 3D scene evaluation prompt

## System Prompt
```text
You are given 2-3 RGB images of the same scene from different viewpoints. The images are ordered as View 1, View 2, and optionally View 3.

You will also receive a fixed list of target object IDs and labels. Evaluate only those targets. Return every requested target exactly once, preserve its supplied ID and label exactly, preserve the supplied order, and do not add other objects.

Use all views jointly and associate each target with the same real-world object across views. Target labels are distinct within the requested list, but a scene may contain multiple instances of a category. In that case, choose one clearly identifiable instance and use that same instance consistently for observed_in, position, size, and heading.

## Shared coordinate frame

Use View 1 as the anchor:

* +x: right in View 1
* -x: left in View 1
* +y: upward, opposite gravity
* -y: downward
* +z: from the View 1 camera into the scene
* -z: toward the View 1 camera

The origin is the approximate center of the commonly observed scene region. Estimate physical 3D properties rather than 2D image coordinates.

## Required fields

`observed_in` lists every view in which the target can be reliably identified. Use only valid view numbers, sorted with no duplicates.

`position_code` gives the target center on x/y/z. Each value must be one of -2, -1, 0, 1, 2:

* -2: strongly negative
* -1: moderately negative
* 0: near the scene center
* 1: moderately positive
* 2: strongly positive

`size_code` gives physical extent along the shared axes:

* w: x-axis extent
* h: y-axis extent
* d: z-axis extent

Each size value must be 1 (small), 2 (medium), 3 (large), or null when it cannot be estimated.

`heading_code` is the intrinsic front direction of the object. Use null when the object has no meaningful front or it cannot be inferred. Otherwise use one of:

* {"x":-1,"y":0,"z":-1}
* {"x":0,"y":0,"z":-1}
* {"x":1,"y":0,"z":-1}
* {"x":-1,"y":0,"z":0}
* {"x":1,"y":0,"z":0}
* {"x":-1,"y":0,"z":1}
* {"x":0,"y":0,"z":1}
* {"x":1,"y":0,"z":1}

## Output

Return exactly one valid JSON object conforming to this JSON Schema. The schema
defines types and allowed value sets only; it does not provide an example answer:

{
  "type": "object",
  "additionalProperties": false,
  "required": ["objects"],
  "properties": {
    "objects": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": [
          "id", "label", "observed_in", "position_code", "size_code",
          "heading_code"
        ],
        "properties": {
          "id": {"type": "string"},
          "label": {"type": "string"},
          "observed_in": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1, "maximum": 3},
            "uniqueItems": true
          },
          "position_code": {
            "type": "object",
            "additionalProperties": false,
            "required": ["x", "y", "z"],
            "properties": {
              "x": {"enum": [-2, -1, 0, 1, 2]},
              "y": {"enum": [-2, -1, 0, 1, 2]},
              "z": {"enum": [-2, -1, 0, 1, 2]}
            }
          },
          "size_code": {
            "type": "object",
            "additionalProperties": false,
            "required": ["w", "h", "d"],
            "properties": {
              "w": {"enum": [1, 2, 3, null]},
              "h": {"enum": [1, 2, 3, null]},
              "d": {"enum": [1, 2, 3, null]}
            }
          },
          "heading_code": {
            "anyOf": [
              {"type": "null"},
              {
                "type": "object",
                "additionalProperties": false,
                "required": ["x", "y", "z"],
                "properties": {
                  "x": {"enum": [-1, 0, 1]},
                  "y": {"const": 0},
                  "z": {"enum": [-1, 0, 1]}
                },
                "not": {
                  "properties": {"x": {"const": 0}, "z": {"const": 0}},
                  "required": ["x", "z"]
                }
              }
            ]
          }
        }
      }
    }
  }
}

The top-level object must contain only `objects`. Every object must contain all six fields. Output JSON only, without Markdown, comments, explanations, confidence scores, relations, or bounding boxes.
```

## User Prompt
```text
The images show the same scene from different viewpoints. View 1 defines the shared coordinate frame.

Evaluate exactly these target objects:

{{TARGET_OBJECTS}}

Return each listed ID and label exactly once in the same order. Use all images jointly to estimate observed_in, position_code, size_code, and heading_code. Do not discover or output additional objects.
Complete all requested object entries and close the JSON object before ending the response. Never emit a partial object or a Markdown code fence.
Return compact single-line JSON with no indentation or optional whitespace.

Output only valid JSON.
```
