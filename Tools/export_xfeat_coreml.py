#!/usr/bin/env python3
"""Export the official XFeat dense network to a fixed-shape Core ML package.

Requires PyTorch and coremltools in a macOS Python environment. The Swift
runtime expects image [1,1,416,512] and outputs features [1,64,52,64],
keypoint_logits [1,65,52,64], and reliability [1,1,52,64].
"""

import argparse
import torch
import coremltools as ct
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="Artifacts/XFeat.mlpackage")
    args = parser.parse_args()

    xfeat = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True)
    network = xfeat.net.eval().cpu()
    example = torch.rand(1, 1, 416, 512, dtype=torch.float32)
    traced = torch.jit.trace(network, example, strict=False).eval()

    model = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="image", shape=example.shape, dtype=np.float32)],
        outputs=[
            ct.TensorType(name="features"),
            ct.TensorType(name="keypoint_logits"),
            ct.TensorType(name="reliability"),
        ],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS14,
    )
    model.author = "XFeat authors; conversion wrapper for LiveMap"
    model.short_description = "XFeat dense local feature maps for RGB-D relocalization"
    model.save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
