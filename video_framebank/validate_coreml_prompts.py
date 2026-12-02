"""Check that a traced box decoder responds correctly to different prompts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from coreml_components import Decoder, load_reference
from validate_coreml import CoreMLRunner, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", required=True)
    ap.add_argument("--packages", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    data = np.load(Path(args.golden) / "decoder_000.npz")
    reference = Decoder(load_reference(), True).eval()
    package = CoreMLRunner(Path(args.packages) / "BoxDecoder.mlpackage")
    results = []
    # A second visible car and an empty-looking sky region, in the source's 1280x720 coordinates.
    for name, box in [("other_car", [80, 335, 510, 535]), ("sky", [350, 15, 750, 110])]:
        coords = np.array(box, np.float32).reshape(1, 2, 2) * np.array(
            [1024 / 1280, 1024 / 720], np.float32
        )
        inputs = {k: data[k] for k in ["pixel", "high0", "high1"]}
        inputs["coords"] = coords
        with torch.inference_mode():
            expected = reference(
                *(
                    torch.from_numpy(inputs[k])
                    for k in ["pixel", "high0", "high1", "coords"]
                )
            )
        prediction = package.predict(inputs)
        errors = {}
        for key, value in zip(["masks", "high_masks", "ptr", "score"], expected):
            errors[key] = metrics(prediction[key], value.numpy())
            np.testing.assert_allclose(
                prediction[key], value.numpy(), atol=5e-3, rtol=5e-3
            )
        delta = float(np.max(np.abs(prediction["masks"] - data["masks"])))
        assert delta > 1, "Changed prompt did not change the mask logits"
        results.append(
            {
                "case": name,
                "source_box": box,
                "errors": errors,
                "max_logit_change_from_original_prompt": delta,
            }
        )
        print(name, "passed", flush=True)
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
