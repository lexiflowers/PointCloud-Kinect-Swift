// main.swift - LiveMap: realtime Kinect v2 mapping demo (AppKit + Metal).
//
//   swift run -c release LiveMap                     # live Kinect
//   swift run -c release LiveMap --replay ~/captures # replay frame_*.ply at 15 fps
//   swift run -c release LiveMap --record ~/rgbd-run # record organized RGB-D PNGs
//   swift run -c release LiveMap --rgbd-replay ~/rgbd-run
//
// Controls: drag = orbit · right-drag = pan · scroll/pinch = zoom
//           F = follow camera · R = reset map · S = save map as PLY
import AppKit
import MetalKit

struct Options {
    var replay: URL?
    var rgbdReplay: URL?
    var record: URL?
    var fps: Double = 15
    var displayVoxel: Float = 0.015

    static func parse() -> Options {
        var o = Options()
        let a = Array(CommandLine.arguments.dropFirst())
        var i = 0
        while i < a.count {
            switch a[i] {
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

        guard let map = DisplayMap(device: device, capacity: 6_000_000, voxel: opts.displayVoxel),
            let traj = TrajectoryBuffer(device: device, capacity: 500_000)
        else {
            fail("Could not allocate GPU buffers.")
        }
        pipeline = MappingPipeline(
            source: source, map: map, trajectory: traj, recorder: recorder)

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
        label.frame = NSRect(x: 12, y: rect.height - 86, width: 820, height: 74)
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
        default: break
        }
    }

    private func updateLabel() {
        let s = pipeline.snapshot()
        let st = s.stats
        label.stringValue = """
             \(pipeline.source.name)  ·  \(st.state)\(s.note.isEmpty ? "" : "  ·  \(s.note)")
               \(String(format: "%4.1f fps   %5.1f ms/frame   inliers %3.0f%%   map %d pts   model %d voxels",
                   st.fps, st.processMs, st.inlierRatio * 100, st.mapPoints, st.modelVoxels))
             ICP RMS: \(String(format: "%5.1f mm", st.residualRMS * 1000))   Hessian λmin/λmax: \(String(format: "%.3g", st.hessianConditionRatio))   fusion: \(st.fusionAllowed ? "on" : "gated")
             sensor sequence: \(st.sequence)   skipped: \(st.droppedFrames)   recording drops: \(st.recordingDrops)
             follow: \(renderer.camera.follow ? "on" : "off")
             drag orbit · right-drag pan · scroll/pinch zoom · F follow · R reset · S save PLY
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
