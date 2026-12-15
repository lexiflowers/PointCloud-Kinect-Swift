Use Xbox Kinect V2 with Swift and `libfreenect2` to generate point clouds (and frames of point clouds over multiple frames/seconds).

Clone, build, and install `libfreenect2` first:

```
brew install cmake pkg-config libusb glfw jpeg-turbo

git clone https://github.com/OpenKinect/libfreenect2.git
cd libfreenect2
mkdir build && cd build

CC=/usr/bin/clang \
CXX=/usr/bin/clang++ \
cmake .. \
  -DCMAKE_INSTALL_PREFIX=$HOME/.local/libfreenect2 \
  -DBUILD_EXAMPLES=OFF \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  ..

cmake --build .
cmake --install .
```

> Those instructions differ from the actual `libfreenect2` instructions as 1) the official instructions don't work for me on macOS and 2) want it installed as a library to `~/.local/libfreenect2`

Use its `PKG_CONFIG` doodahs to build and run with Swift:

```
export PKG_CONFIG_PATH="$HOME/.local/libfreenect2/lib/pkgconfig:$PKG_CONFIG_PATH"
swift build
```

LiveMap supports organised Kinect RGB-D recording and deterministic replay:

```text
swift run -c release LiveMap --record ~/captures/run-001
swift run -c release LiveMap --rgbd-replay ~/captures/run-001 --fps 15
```

Each recording contains `intrinsics.json`, `frames.csv`, and paired lossless PNGs
(`uint16` depth in millimetres, zero invalid; registered RGBA colour). The recorder
uses a bounded asynchronous queue; any frames it cannot record are reported in
the HUD rather than delaying tracking. Existing point-cloud replay remains
available with `--replay <directory>`.

LiveMap fuses accepted depth frames into a bounded sparse TSDF on the Metal GPU.
The first implementation uses CPU-managed 8³ voxel blocks (1 cm voxels, 4 cm
truncation, capped integration weights), fuses registered RGB into near-surface
voxels, and periodically extracts a coloured triangle surface with a Metal
marching-tetrahedra pass. The renderer displays triangles when available and
retains the point surface as a startup/debug fallback. The original accumulated
point cloud is the default view; press `T` to switch to the TSDF mesh/texture
view. In texture mode, `M` toggles the legacy append-only point map overlay.
Press `S` to save a UV-mapped OBJ, MTL, and
PNG atlas; each triangle gets its own atlas tile populated from fused TSDF RGB.
This is a first vertex-colour-derived atlas, not view-selected source-image
texturing. Mesh output is capped at 1,048,576 triangles, refreshed every eight
accepted integrations, and exports larger atlases as multiple PNG pages. The HUD
marks mesh output as `TRUNCATED` if the cap is reached. Block allocation and tracking remain CPU-side, and GPU
integration currently waits synchronously for each frame.

Do-not-ghost filtering is enabled by default for organised RGB-D. It compares
depth against an eight-accepted-frame-old, pose-aligned view, excludes pixels
whose surface moved, and warms up for eight frames before adding to the visible
map. Press `G` to toggle it; enabling it resets the accumulated map so previously
fused moving-object trails are cleared. Run `--validate-ghost-filter` for the
synthetic foreground-motion check.

Run the headless Metal smoke test to compile the kernels, fuse a synthetic plane,
and assert colored mesh triangles are generated (requires a Metal-capable Mac):

```text
swift run -c release LiveMap --validate-tsdf
```

## Phase 4 visual recovery

XFeat keyframe features are extracted asynchronously with Core ML using
`.cpuAndNeuralEngine`; matching is mutual-nearest-neighbour, and matched pixels
are lifted through depth and checked with 3D RANSAC before they can seed ICP.
Keyframes follow the existing 0.3 m / 15° spacing. The model is not checked in;
export the official XFeat weights to the fixed-shape model expected by LiveMap:

```text
python3 -m pip install torch coremltools
python3 Tools/export_xfeat_coreml.py --output Artifacts/XFeat.mlpackage
swift run -c release LiveMap --xfeat-model Artifacts/XFeat.mlpackage
```

Use `--vision-flow` to enable the optional low-accuracy Vision optical-flow
worker. It allows one asynchronous request at a time; verified flow/depth
correspondences can seed ICP, and late results are discarded. `--validate-vision-flow`
runs a synthetic translated-image smoke test. `--validate-tsdf` remains available
for the Metal fusion check. Core ML's `.cpuAndNeuralEngine` setting requests ANE
use but does not guarantee every layer runs there; profile the exported model on
the target Mac before treating it as an accelerator.

Example use in `.vscode/launch.json`.
