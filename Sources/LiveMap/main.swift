// main.swift - LiveMap: realtime Kinect v2 mapping demo (AppKit + Metal).
//
//   swift run -c release LiveMap                     # live Kinect
//   swift run -c release LiveMap --replay ~/captures # replay frame_*.ply at 15 fps
//   swift run -c release LiveMap --record ~/rgbd-run # record organized RGB-D PNGs
//   swift run -c release LiveMap --rgbd-replay ~/rgbd-run
//   swift run -c release LiveMap --xfeat-model Artifacts/XFeat.mlpackage --vision-flow
//
// Controls: drag = orbit · right-drag = pan · scroll/pinch = zoom
//           F = follow · G = do-not-ghost · T = textured mesh · M = legacy overlay · V = live cloud · R = reset · S = save
import AppKit
import MetalKit

struct Options {
    var replay: URL?
    var rgbdReplay: URL?
    var record: URL?
    var validateTSDF = false
    var validateVisionFlow = false
    var validateGhostFilter = false
    var xfeatModel: URL?
    var visionFlow = false
    var fps: Double = 15
    var displayVoxel: Float = 0.015

    static func parse() -> Options {
        var o = Options()
        let a = Array(CommandLine.arguments.dropFirst())
        var i = 0
        while i < a.count {
            switch a[i] {
            case "--validate-tsdf":
                o.validateTSDF = true
            case "--validate-vision-flow":
                o.validateVisionFlow = true
            case "--validate-ghost-filter":
                o.validateGhostFilter = true
            case "--xfeat-model" where i + 1 < a.count:
                i += 1
                o.xfeatModel = URL(fileURLWithPath: (a[i] as NSString).expandingTildeInPath)
            case "--vision-flow":
                o.visionFlow = true
            case "--replay" where i + 1 < a.count:
                i += 1
                o.replay = URL(fileURLWithPath: (a[i] as NSString).expandingTildeInPath)
            case "--rgbd-replay" where i + 1 < a.count:
                i += 1
                o.rgbdReplay = URL(fileURLWithPath: (a[i] as NSString).expandingTildeInPath)
            case "--record" where i + 1 < a.count:
                i += 1
                o.record = URL(fileURLWithPath: (a[i] as NSString).expandingTildeInPath)
            case "--fps" where i + 1 < a.count:
                i += 1
                o.fps = Double(a[i]) ?? o.fps
            case "--voxel" where i + 1 < a.count:
                i += 1
                o.displayVoxel = Float(a[i]) ?? o.displayVoxel
            default:
                print("ignoring argument \(a[i])")
            }
            i += 1
        }
        return o
    }
}

final class MapView: MTKView {
    weak var renderer: Renderer?
    var onKey: ((String) -> Void)?

    override var acceptsFirstResponder: Bool { true }

    override func mouseDragged(with e: NSEvent) {
        guard let c = renderer?.camera else { return }
        c.yaw -= Float(e.deltaX) * 0.008
        c.pitch = min(1.5, max(-1.5, c.pitch + Float(e.deltaY) * 0.008))
    }

    override func rightMouseDragged(with e: NSEvent) {
        renderer?.camera.pan(dx: Float(e.deltaX), dy: Float(e.deltaY))
    }

    override func scrollWheel(with e: NSEvent) {
        guard let c = renderer?.camera else { return }
        let k: Float = e.hasPreciseScrollingDeltas ? 0.01 : 0.1
        c.distance = min(100, max(0.2, c.distance * exp(-Float(e.scrollingDeltaY) * k)))
    }

    override func magnify(with e: NSEvent) {
        guard let c = renderer?.camera else { return }
        c.distance = min(100, max(0.2, c.distance * (1 - Float(e.magnification))))
    }

    override func keyDown(with e: NSEvent) {
        onKey?(e.charactersIgnoringModifiers?.lowercased() ?? "")
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private var window: NSWindow!
    private var renderer: Renderer!
    private var pipeline: MappingPipeline!
    private var label: NSTextField!
    private var timer: Timer?

    func applicationDidFinishLaunching(_ notification: Notification) {
        guard let device = MTLCreateSystemDefaultDevice() else {
            fail("Metal is not available on this Mac.")
        }
        let opts = Options.parse()
        if opts.validateGhostFilter {
            let width = 64
            let height = 48
            let intrinsics = CameraIntrinsics(fx: 60, fy: 60, cx: 31.5, cy: 23.5)
            let referenceDepth = [Float](repeating: 1, count: width * height)
            var currentDepth = referenceDepth
            for y in 14..<32 {
                for x in 24..<40 { currentDepth[y * width + x] = 0.7 }
            }
            let current = FeatureDepthView(
                width: width, height: height, fx: intrinsics.fx, fy: intrinsics.fy,
                cx: intrinsics.cx, cy: intrinsics.cy, depth: currentDepth)
            let reference = GhostDepthReference(
                depth: FeatureDepthView(
                    width: width, height: height, fx: intrinsics.fx, fy: intrinsics.fy,
                    cx: intrinsics.cx, cy: intrinsics.cy, depth: referenceDepth),
                pose: .identity)
            let result = staticSceneMask(
                current: current, currentPose: .identity, reference: reference)
            let staticSample = 5 * width + 5
            let movingSample = 22 * width + 32
            guard result.keep[staticSample], !result.keep[movingSample], result.rejected >= 200
            else {
                fputs(
                    "Do-not-ghost validation failed to reject the synthetic moving object.\n",
                    stderr)
                exit(1)
            }
            print(
                "Do-not-ghost validation passed: \(result.rejected) moving pixels rejected; static background retained."
            )
            exit(0)
        }
        if opts.validateVisionFlow {
            let width = 512
            let height = 424
            var previousRGBA = [UInt8](repeating: 255, count: width * height * 4)
            var currentRGBA = [UInt8](repeating: 255, count: width * height * 4)
            for y in 0..<height {
                for x in 0..<width {
                    let tile = ((x / 8) &* 73) ^ ((y / 8) &* 151) ^ ((x / 32) &* (y / 24))
                    let value = UInt8(truncatingIfNeeded: tile &* 37)
                    let source = (y * width + x) * 4
                    previousRGBA[source] = value
                    previousRGBA[source + 1] = value
                    previousRGBA[source + 2] = value
                    let targetX = x + 4
                    let targetY = y + 2
                    if targetX < width, targetY < height {
                        let target = (targetY * width + targetX) * 4
                        currentRGBA[target] = value
                        currentRGBA[target + 1] = value
                        currentRGBA[target + 2] = value
                    }
                }
            }
            let depth = [Float](repeating: 1, count: width * height)
            let intrinsics = CameraIntrinsics(fx: 365, fy: 365, cx: 255.5, cy: 211.5)
            let previous = OrganizedRGBDFrame(
                width: width, height: height, depthMeters: depth, rgba: previousRGBA,
                intrinsics: intrinsics, timestamp: 0, sequence: 0)
            let current = OrganizedRGBDFrame(
                width: width, height: height, depthMeters: depth, rgba: currentRGBA,
                intrinsics: intrinsics, timestamp: 1, sequence: 1)
            do {
                let samples = try VisionFlowWorker.calculate(previous: previous, current: current)
                let depthView = FeatureDepthView(
                    width: width, height: height, fx: intrinsics.fx, fy: intrinsics.fy,
                    cx: intrinsics.cx, cy: intrinsics.cy, depth: depth)
                guard samples.count >= 100,
                    let estimate = estimateVisionFlowPose(
                        samples: samples, currentDepth: depthView, referenceDepth: depthView),
                    estimate.inliers >= 10
                else {
                    fputs(
                        "Vision optical-flow validation could not recover the synthetic translation.\n",
                        stderr)
                    exit(1)
                }
                let featureCount = 16
                var currentKeypoints: [SIMD2<Float>] = []
                var referenceKeypoints: [SIMD2<Float>] = []
                var descriptors = [Float](repeating: 0, count: featureCount * 64)
                for index in 0..<featureCount {
                    let point = SIMD2<Float>(
                        Float(80 + (index % 4) * 80), Float(70 + (index / 4) * 70))
                    currentKeypoints.append(point)
                    referenceKeypoints.append(point + SIMD2(7.3, 0))
                    descriptors[index * 64 + index] = 1
                }
                let currentFeatures = XFeatFeatures(
                    keypoints: currentKeypoints, scores: [Float](repeating: 1, count: featureCount),
                    descriptors: descriptors)
                let referenceFeatures = XFeatFeatures(
                    keypoints: referenceKeypoints,
                    scores: [Float](repeating: 1, count: featureCount),
                    descriptors: descriptors)
                guard
                    let featureEstimate = estimateFeaturePose(
                        current: currentFeatures, currentDepth: depthView,
                        reference: referenceFeatures, referenceDepth: depthView),
                    featureEstimate.inliers >= 10,
                    abs(featureEstimate.currentCameraToReferenceCamera.translation3.x - 0.019)
                        < 0.005
                else {
                    fputs("XFeat descriptor/depth RANSAC validation failed.\n", stderr)
                    exit(1)
                }
                print(
                    "Vision flow passed: \(samples.count) samples, \(estimate.inliers) 3D inliers; XFeat RANSAC passed: \(featureEstimate.inliers) inliers."
                )
                exit(0)
            } catch {
                fputs(
                    "Vision optical-flow validation failed: \(error.localizedDescription)\n", stderr
                )
                exit(1)
            }
        }
        if opts.validateTSDF {
            guard let tsdf = MetalTSDF(device: device) else {
                fputs("Metal TSDF pipeline initialization failed.\n", stderr)
                exit(1)
            }
            let width = 512
            let height = 424
            let depth = [Float](repeating: 1, count: width * height)
            var rgba = [UInt8](repeating: 0, count: width * height * 4)
            for pixel in 0..<(width * height) {
                rgba[pixel * 4] = 240
                rgba[pixel * 4 + 1] = 40
                rgba[pixel * 4 + 2] = 20
                rgba[pixel * 4 + 3] = 255
            }
            let intrinsics = CameraIntrinsics(fx: 365, fy: 365, cx: 255.5, cy: 211.5)
            guard
                tsdf.integrate(
                    depth: depth, rgba: rgba, width: width, height: height,
                    intrinsics: intrinsics, cameraToWorld: .identity),
                tsdf.surfacePointCount > 0,
                tsdf.meshVertexCount > 0,
                tsdf.meshVertexCount % 3 == 0,
                let color = tsdf.firstSurfaceColor(),
                (color & 0xFF) >= 200,
                ((color >> 8) & 0xFF) <= 80,
                ((color >> 16) & 0xFF) <= 60
            else {
                fputs("Metal TSDF synthetic colored-plane integration failed.\n", stderr)
                exit(1)
            }
            let meshVertices = tsdf.copyMeshVertices()
            var consistentWinding = true
            for index in stride(from: 0, to: meshVertices.count, by: 3) {
                let a = meshVertices[index].position
                let b = meshVertices[index + 1].position
                let c = meshVertices[index + 2].position
                let normal = simd_cross(b - a, c - a)
                if simd_length_squared(normal) < 1e-10 || normal.z >= 0 {
                    consistentWinding = false
                    break
                }
            }
            guard consistentWinding else {
                fputs("Metal TSDF mesh winding validation failed.\n", stderr)
                exit(1)
            }
            let exportDirectory = FileManager.default.temporaryDirectory
                .appendingPathComponent("LiveMapMeshValidation-\(UUID().uuidString)")
            let objURL = exportDirectory.appendingPathComponent("plane.obj")
            let materialURL = exportDirectory.appendingPathComponent("plane.mtl")
            let textureURL = exportDirectory.appendingPathComponent("plane.png")
            do {
                try FileManager.default.createDirectory(
                    at: exportDirectory, withIntermediateDirectories: true)
                try MeshExporter.write(
                    vertices: meshVertices, objURL: objURL,
                    materialURL: materialURL, textureURL: textureURL)
                let obj = try String(contentsOf: objURL, encoding: .utf8)
                let pngHeader = try Data(contentsOf: textureURL).prefix(8)
                guard obj.contains("\nf "), obj.contains("\nvn "),
                    pngHeader == Data([137, 80, 78, 71, 13, 10, 26, 10]),
                    FileManager.default.fileExists(atPath: materialURL.path)
                else {
                    throw CocoaError(.fileReadCorruptFile)
                }
                try FileManager.default.removeItem(at: exportDirectory)
            } catch {
                try? FileManager.default.removeItem(at: exportDirectory)
                fputs(
                    "OBJ/texture atlas export validation failed: \(error.localizedDescription)\n",
                    stderr)
                exit(1)
            }
            print(
                "Metal TSDF validation passed: \(tsdf.blockCount) blocks, \(tsdf.surfacePointCount) colored surface points, \(tsdf.meshVertexCount / 3) consistently wound colored mesh triangles, OBJ/PNG atlas export passed."
            )
            exit(0)
        }

        let source: FrameSource
        if let dir = opts.rgbdReplay {
            guard let s = RGBDReplaySource(directory: dir, fps: opts.fps) else {
                fail("No valid RGB-D recording found in \(dir.path)")
            }
            source = s
        } else if let dir = opts.replay {
            guard let s = ReplaySource(directory: dir, fps: opts.fps) else {
                fail("No .ply frames found in \(dir.path)")
            }
            source = s
        } else {
            guard let s = KinectSource() else {
                fail(
                    "Could not open/start the Kinect v2. Check the USB 3 connection and power, or use --replay <dir>."
                )
            }
            source = s
        }

        let recorder: RGBDRecorder?
        if let directory = opts.record {
            guard opts.rgbdReplay == nil, opts.replay == nil else {
                fail("--record can only be used with the live Kinect source.")
            }
            do {
                recorder = try RGBDRecorder(directory: directory)
            } catch {
                fail("Could not start RGB-D recording: \(error.localizedDescription)")
            }
        } else {
            recorder = nil
        }

        guard let tsdf = MetalTSDF(device: device) else {
            fail("Could not initialize the Metal TSDF pipeline.")
        }
        let xfeatWorker: XFeatWorker?
        if let modelURL = opts.xfeatModel {
            do {
                xfeatWorker = try XFeatWorker(modelURL: modelURL)
            } catch {
                fail("Could not load XFeat Core ML model: \(error.localizedDescription)")
            }
        } else {
            xfeatWorker = nil
        }
        let visionFlowWorker = opts.visionFlow ? VisionFlowWorker() : nil
        guard let map = DisplayMap(device: device, capacity: 6_000_000, voxel: opts.displayVoxel),
            let traj = TrajectoryBuffer(device: device, capacity: 500_000)
        else {
            fail("Could not allocate GPU buffers.")
        }
        pipeline = MappingPipeline(
            source: source, map: map, trajectory: traj, recorder: recorder, tsdf: tsdf,
            xfeatWorker: xfeatWorker, visionFlowWorker: visionFlowWorker)

        let rect = NSRect(x: 0, y: 0, width: 1280, height: 800)
        window = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered, defer: false)
        window.title = "LiveMap - Kinect v2"
        window.center()

        let container = NSView(frame: rect)
        container.wantsLayer = true

        let view = MapView(frame: rect, device: device)
        view.autoresizingMask = [.width, .height]
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = MTLClearColor(red: 0.05, green: 0.055, blue: 0.07, alpha: 1)
        view.preferredFramesPerSecond = 60
        do {
            renderer = try Renderer(view: view, pipeline: pipeline)
        } catch {
            fail("Metal setup failed: \(error)")
        }
        view.delegate = renderer
        view.renderer = renderer
        view.onKey = { [weak self] key in self?.handleKey(key) }
        container.addSubview(view)

        label = NSTextField(labelWithString: "")
        label.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
        label.textColor = .white
        label.drawsBackground = true
        label.backgroundColor = NSColor(white: 0, alpha: 0.5)
        label.maximumNumberOfLines = 0
        label.frame = NSRect(x: 12, y: rect.height - 202, width: 1060, height: 190)
        label.autoresizingMask = [.minYMargin]
        container.addSubview(label)

        window.contentView = container
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(view)

        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in self?.updateLabel() }
        }
        pipeline.start()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ notification: Notification) {
        pipeline?.recorder?.finish()
    }

    private func handleKey(_ key: String) {
        switch key {
        case "r": pipeline.requestReset()
        case "s": pipeline.requestSave()
        case "f": renderer.camera.follow.toggle()
        case "g": _ = pipeline.toggleGhostFilter()
        case "t": renderer.showTexturedMesh.toggle()
        case "m": renderer.showLegacyMap.toggle()
        case "v": renderer.showLiveFrame.toggle()
        default: break
        }
    }

    private func updateLabel() {
        let s = pipeline.snapshot()
        let st = s.stats
        label.stringValue = """
             \(pipeline.source.name)  ·  \(st.state)  ·  render: \(renderer.showTexturedMesh ? "textured mesh" : "point cloud")\(s.note.isEmpty ? "" : "  ·  \(s.note)")
               \(String(format: "%4.1f fps   %5.1f ms/frame   inliers %3.0f%%   map %d pts   model %d voxels",
                   st.fps, st.processMs, st.inlierRatio * 100, st.mapPoints, st.modelVoxels))
             ICP RMS: \(String(format: "%5.1f mm", st.residualRMS * 1000))   Hessian λmin/λmax: \(String(format: "%.3g", st.hessianConditionRatio))   fusion: \(st.fusionAllowed ? "on" : "gated")
             TSDF: \(st.tsdfBlocks) blocks · \(st.tsdfSurfacePoints) surface pts · \((pipeline.tsdf?.meshVertexCount ?? 0) / 3) mesh tris\(pipeline.tsdf?.meshWasTruncated == true ? " (TRUNCATED)" : "") · \(st.tsdfBlockOverflows) block overflows
             do-not-ghost: \(st.ghostFilterEnabled ? "on" : "off") · rejected \(st.dynamicPixels) moving pixels · G toggles (enable resets map)
             visual assist: \(st.visualAssist) · RANSAC inliers: \(st.visualInliers)
             sensor sequence: \(st.sequence)   skipped: \(st.droppedFrames)   recording drops: \(st.recordingDrops)
                         KEY BINDINGS
                             F  Follow camera (\(renderer.camera.follow ? "on" : "off")) · G  Toggle do-not-ghost (re-enable resets map) · T  Toggle textured-mesh/point-cloud view
                             M  Toggle legacy-map overlay · V  Toggle live-cloud diagnostic · R  Reset map/replay · S  Save mesh + texture
                         MOUSE  Drag orbit · right-drag pan · scroll/pinch zoom
            """
    }

    private func fail(_ message: String) -> Never {
        let alert = NSAlert()
        alert.messageText = "LiveMap"
        alert.informativeText = message
        alert.runModal()
        exit(1)
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.activate()
app.run()
