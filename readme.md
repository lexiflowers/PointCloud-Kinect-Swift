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

LiveMap supports organized Kinect RGB-D recording and deterministic replay:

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
voxels, and renders the extracted colored zero-band surface as points. `M`
toggles the legacy append-only point map for comparison. The colored TSDF surface
is written by the normal map-save action. This is a point-surface preview, not a
triangle mesh; block allocation and tracking remain CPU-side, and GPU integration
currently waits synchronously for each frame.

Run the headless Metal smoke test to compile the kernels and fuse a synthetic
plane (requires a Metal-capable Mac):

```text
swift run -c release LiveMap --validate-tsdf
```

Example use in `.vscode/launch.json`.
