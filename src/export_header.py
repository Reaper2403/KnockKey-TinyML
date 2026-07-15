#!/usr/bin/env python3
"""Export the trained INT8 sequence model as Arduino-friendly constants."""

from pathlib import Path
import json
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models/int8/knockkey_int8.npz"
TARGET = ROOT / "firmware/runtime/knockkey_game_model.h"
INPUT_SCALE = 1.0 / 64.0


def floats(name, values):
    def literal(value):
        text = f"{float(value):.9g}"
        if "." not in text and "e" not in text and "E" not in text:
            text += ".0"
        return text + "f"
    return f"const float {name}[{len(values)}] = {{" + ", ".join(literal(v) for v in values) + "};"


def main():
    model = np.load(SOURCE)
    weights = model["weights_int8"].astype(np.int8)
    weight_scale = float(model["weight_scale"])
    bias_int32 = model["bias_int32"].astype(np.int32)
    labels = model["labels"].tolist()
    lines = [
        "#ifndef KNOCKKEY_GAME_MODEL_H_",
        "#define KNOCKKEY_GAME_MODEL_H_",
        "",
        "#include <stdint.h>",
        "",
        "constexpr int kGameFeatureCount = 24;",
        "constexpr int kGameClassCount = 5;",
        f"const char* const kGameLabels[kGameClassCount] = {{{', '.join(json.dumps(x) for x in labels)}}};",
        f"constexpr float kGameInputScale = {INPUT_SCALE:.9g}f;",
        f"constexpr float kGameWeightScale = {weight_scale:.9g}f;",
        floats("kGameFeatureMean", model["mean"]),
        floats("kGameFeatureStd", model["std"]),
        "const int32_t kGameBiasInt32[kGameClassCount] = {" + ", ".join(str(int(v)) for v in bias_int32) + "};",
        "const int8_t kGameWeights[kGameFeatureCount][kGameClassCount] = {",
    ]
    for row in weights:
        lines.append("  {" + ", ".join(str(int(value)) for value in row) + "},")
    lines += ["};", "", "#endif", ""]
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text("\n".join(lines))
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
