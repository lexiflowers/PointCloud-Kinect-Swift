// Renderer.swift - Metal renderer: growing map, live frame, trajectory, camera frustum.
import MetalKit
import simd

private let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct MapVertex { packed_float3 pos; uchar4 color; };

    struct Uniforms {
        float4x4 viewProj;
        float4x4 model;
        float4   tint;
        float    pointSize;
        float    tintMix;
        float    pad0;
        float    pad1;
    };

    struct PointOut {
        float4 position [[position]];
        float4 color;
        float  size [[point_size]];
    };

    struct PointIn {
        float4 position [[position]];
        float4 color;
    };

    struct MeshOut { float4 position [[position]]; float4 color; };

    vertex MeshOut meshVertex(uint vid [[vertex_id]],
                              const device MapVertex* verts [[buffer(0)]],
                              constant Uniforms& u [[buffer(1)]]) {
        MapVertex v = verts[vid];
        MeshOut o;
        o.position = u.viewProj * (u.model * float4(float3(v.pos), 1.0));
        float3 c = float3(v.color.rgb) / 255.0;
        o.color = float4(mix(c, u.tint.rgb, u.tintMix), 1.0);
        return o;
    }

    fragment float4 meshFragment(MeshOut in [[stage_in]]) { return in.color; }

    vertex PointOut pointVertex(uint vid [[vertex_id]],
                                const device MapVertex* verts [[buffer(0)]],
                                constant Uniforms& u [[buffer(1)]]) {
        MapVertex v = verts[vid];
        PointOut o;
        o.position = u.viewProj * (u.model * float4(float3(v.pos), 1.0));
        float4 c = float4(v.color) / 255.0;
        o.color = float4(mix(c.rgb, u.tint.rgb, u.tintMix), 1.0);
        o.size = clamp(u.pointSize / max(o.position.w, 0.05), 1.0, 14.0);
        return o;
    }

    fragment float4 pointFragment(PointIn in [[stage_in]],
                                  float2 pc [[point_coord]]) {
        if (length(pc - float2(0.5)) > 0.5) discard_fragment();
        return in.color;
    }

    struct LineOut { float4 position [[position]]; };

    vertex LineOut lineVertex(uint vid [[vertex_id]],
                              const device packed_float3* p [[buffer(0)]],
                              constant Uniforms& u [[buffer(1)]]) {
        LineOut o;
        o.position = u.viewProj * (u.model * float4(float3(p[vid]), 1.0));
        return o;
    }

    fragment float4 lineFragment(LineOut in [[stage_in]],
                                 constant Uniforms& u [[buffer(1)]]) {
        return u.tint;
    }
    """

/// Must match `Uniforms` in the shader (160 bytes).
struct Uniforms {
    var viewProj: Mat4
    var model: Mat4
    var tint: SIMD4<Float>
    var pointSize: Float
    var tintMix: Float
    var pad0: Float = 0
    var pad1: Float = 0
}

final class OrbitCamera {
    var target = SIMD3<Float>(0, 0, -2)
    var yaw: Float = 0
    var pitch: Float = 0.35
    var distance: Float = 4
    var follow = true

    var eye: SIMD3<Float> {
        target + distance * SIMD3<Float>(cos(pitch) * sin(yaw), sin(pitch), cos(pitch) * cos(yaw))
    }

    func pan(dx: Float, dy: Float) {
        let f = simd_normalize(target - eye)
        let r = simd_normalize(simd_cross(f, SIMD3<Float>(0, 1, 0)))
        let u = simd_cross(r, f)
        target += (-dx * r + dy * u) * distance * 0.002
        follow = false
    }
}

final class Renderer: NSObject, MTKViewDelegate {
    let camera = OrbitCamera()

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pointPipeline: MTLRenderPipelineState
    private let meshPipeline: MTLRenderPipelineState
    private let linePipeline: MTLRenderPipelineState
    private let depthState: MTLDepthStencilState
    private let pipeline: MappingPipeline
    private var liveBuffers: [MTLBuffer]
    private var tsdfSurfaceBuffers: [MTLBuffer]
    private var tsdfMeshBuffers: [MTLBuffer]
    private var frameIndex = 0
    private let inflight = DispatchSemaphore(value: 3)
    private let liveCapacity = 512 * 424
    var showTexturedMesh = false
    var showLegacyMap = false
    var showLiveFrame = false

    /// Camera frame is x-right, y-down, z-forward. Rotating 180° about X shows it y-up.
    private let display = Mat4(
        columns: (
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, -1, 0, 0),
            SIMD4<Float>(0, 0, -1, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))

    struct SetupError: Error { let message: String }

    init(view: MTKView, pipeline: MappingPipeline) throws {
        guard let device = view.device, let queue = device.makeCommandQueue() else {
            throw SetupError(message: "no Metal device/queue")
        }
        self.device = device
        self.queue = queue
        self.pipeline = pipeline

        let library = try device.makeLibrary(source: shaderSource, options: nil)
        func make(_ v: String, _ f: String) throws -> MTLRenderPipelineState {
            let d = MTLRenderPipelineDescriptor()
            d.vertexFunction = library.makeFunction(name: v)
            d.fragmentFunction = library.makeFunction(name: f)
            d.colorAttachments[0].pixelFormat = view.colorPixelFormat
            d.depthAttachmentPixelFormat = view.depthStencilPixelFormat
            return try device.makeRenderPipelineState(descriptor: d)
        }
        pointPipeline = try make("pointVertex", "pointFragment")
        meshPipeline = try make("meshVertex", "meshFragment")
        linePipeline = try make("lineVertex", "lineFragment")

        let ds = MTLDepthStencilDescriptor()
        ds.depthCompareFunction = .less
        ds.isDepthWriteEnabled = true
        guard let depth = device.makeDepthStencilState(descriptor: ds) else {
            throw SetupError(message: "depth state")
        }
        depthState = depth

        let bytes = liveCapacity * MemoryLayout<MapVertex>.stride
        liveBuffers = (0..<3).compactMap { _ in
            device.makeBuffer(length: bytes, options: .storageModeShared)
        }
        guard liveBuffers.count == 3 else { throw SetupError(message: "live buffers") }
        tsdfSurfaceBuffers = (0..<3).compactMap { _ in
            device.makeBuffer(
                length: MetalTSDF.maxSurfacePoints * MemoryLayout<MapVertex>.stride,
                options: .storageModeShared)
        }
        guard tsdfSurfaceBuffers.count == 3 else {
            throw SetupError(message: "TSDF surface buffers")
        }
        tsdfMeshBuffers = (0..<3).compactMap { _ in
            device.makeBuffer(
                length: MetalTSDF.maxMeshVertices * MemoryLayout<MapVertex>.stride,
                options: .storageModeShared)
        }
        guard tsdfMeshBuffers.count == 3 else { throw SetupError(message: "TSDF mesh buffers") }
        super.init()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        inflight.wait()
        guard let pass = view.currentRenderPassDescriptor,
            let drawable = view.currentDrawable,
            let cmd = queue.makeCommandBuffer(),
            let enc = cmd.makeRenderCommandEncoder(descriptor: pass)
        else {
            inflight.signal()
            return
        }

        // Latest live frame → this frame's private buffer.
        let snap = pipeline.snapshot()
        let ringIndex = frameIndex
        let liveBuf = liveBuffers[ringIndex]
        frameIndex = (frameIndex + 1) % liveBuffers.count
        let tsdfSurfaceBuffer = tsdfSurfaceBuffers[ringIndex]
        let tsdfSurfaceCount =
            pipeline.tsdf?.copySurface(
                to: tsdfSurfaceBuffer, capacity: MetalTSDF.maxSurfacePoints) ?? 0
        let tsdfMeshBuffer = tsdfMeshBuffers[ringIndex]
        let tsdfMeshCount =
            pipeline.tsdf?.copyMesh(
                to: tsdfMeshBuffer, capacity: MetalTSDF.maxMeshVertices) ?? 0
        let liveCount = min(snap.live.count, liveCapacity)
        if liveCount > 0 {
            snap.live.withUnsafeBytes { src in
                liveBuf.contents().copyMemory(
                    from: src.baseAddress!,
                    byteCount: liveCount * MemoryLayout<MapVertex>.stride)
            }
        }

        if camera.follow { camera.target = display.apply(snap.pose.translation3) }
        let size = view.drawableSize
        let aspect = Float(size.width / max(size.height, 1))
        let vp =
            perspective(fovy: 60 * .pi / 180, aspect: aspect, near: 0.02, far: 200)
            * lookAt(eye: camera.eye, center: camera.target, up: SIMD3<Float>(0, 1, 0))
        let scale = Float(view.window?.backingScaleFactor ?? 2)
        let cameraModel = display * snap.pose

        enc.setDepthStencilState(depthState)

        // Default to the original accumulated point cloud. T switches to the
        // fused TSDF mesh; its point surface remains a startup fallback.
        let mapCount = pipeline.map.publishedCount
        if showTexturedMesh, tsdfMeshCount > 0 {
            enc.setRenderPipelineState(meshPipeline)
            var u = Uniforms(viewProj: vp, model: display, tint: .zero, pointSize: 0, tintMix: 0)
            enc.setVertexBuffer(tsdfMeshBuffer, offset: 0, index: 0)
            enc.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: tsdfMeshCount)
        } else if showTexturedMesh, tsdfSurfaceCount > 0 {
            enc.setRenderPipelineState(pointPipeline)
            var u = Uniforms(
                viewProj: vp, model: display, tint: .zero,
                pointSize: 5 * scale, tintMix: 0)
            enc.setVertexBuffer(tsdfSurfaceBuffer, offset: 0, index: 0)
            enc.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
            enc.drawPrimitives(type: .point, vertexStart: 0, vertexCount: tsdfSurfaceCount)
        }
        if (!showTexturedMesh || (tsdfMeshCount == 0 && tsdfSurfaceCount == 0)
            || (showTexturedMesh && showLegacyMap)) && mapCount > 0
        {
            enc.setRenderPipelineState(pointPipeline)
            var u = Uniforms(
                viewProj: vp, model: display, tint: .zero,
                pointSize: 5 * scale, tintMix: 0)
            enc.setVertexBuffer(pipeline.map.buffer, offset: 0, index: 0)
            enc.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
            enc.drawPrimitives(type: .point, vertexStart: 0, vertexCount: mapCount)
        }

        // The dense live cloud otherwise becomes a screen-aligned opaque square
        // over the accumulated mesh. Keep it as an opt-in tracking diagnostic.
        if showLiveFrame, liveCount > 0 {
            let tint: SIMD4<Float> = snap.lost ? SIMD4(1, 0.2, 0.2, 1) : SIMD4(0.2, 0.9, 1, 1)
            var u = Uniforms(
                viewProj: vp, model: cameraModel, tint: tint,
                pointSize: 1.25 * scale, tintMix: 0.2)
            enc.setVertexBuffer(liveBuf, offset: 0, index: 0)
            enc.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
            enc.drawPrimitives(type: .point, vertexStart: 0, vertexCount: liveCount)
        }

        // Trajectory.
        enc.setRenderPipelineState(linePipeline)
        let trajCount = pipeline.trajectory.publishedCount
        if trajCount >= 2 {
            var u = Uniforms(
                viewProj: vp, model: display, tint: SIMD4(1, 0.85, 0.2, 1),
                pointSize: 0, tintMix: 0)
            enc.setVertexBuffer(pipeline.trajectory.buffer, offset: 0, index: 0)
            enc.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
            enc.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
            enc.drawPrimitives(type: .lineStrip, vertexStart: 0, vertexCount: trajCount)
        }

        // Camera frustum.
        let frustum = Renderer.frustumLines
        var fu = Uniforms(
            viewProj: vp, model: cameraModel,
            tint: snap.lost ? SIMD4(1, 0.3, 0.3, 1) : SIMD4(1, 1, 1, 1),
            pointSize: 0, tintMix: 0)
        frustum.withUnsafeBytes { enc.setVertexBytes($0.baseAddress!, length: $0.count, index: 0) }
        enc.setVertexBytes(&fu, length: MemoryLayout<Uniforms>.stride, index: 1)
        enc.setFragmentBytes(&fu, length: MemoryLayout<Uniforms>.stride, index: 1)
        enc.drawPrimitives(type: .line, vertexStart: 0, vertexCount: frustum.count / 3)

        enc.endEncoding()
        cmd.present(drawable)
        cmd.addCompletedHandler { [inflight] _ in inflight.signal() }
        cmd.commit()
    }

    /// 8 line segments approximating the Kinect v2 depth FOV (70.6° × 60°), 25 cm deep.
    private static let frustumLines: [Float] = {
        let z: Float = 0.25
        let hx = z * tan(35.3 * .pi / 180)
        let hy = z * tan(30 * .pi / 180)
        let o = SIMD3<Float>(0, 0, 0)
        let c = [
            SIMD3<Float>(-hx, -hy, z), SIMD3<Float>(hx, -hy, z),
            SIMD3<Float>(hx, hy, z), SIMD3<Float>(-hx, hy, z),
        ]
        let segs: [(SIMD3<Float>, SIMD3<Float>)] = [
            (o, c[0]), (o, c[1]), (o, c[2]), (o, c[3]),
            (c[0], c[1]), (c[1], c[2]), (c[2], c[3]), (c[3], c[0]),
        ]
        return segs.flatMap { [$0.0.x, $0.0.y, $0.0.z, $0.1.x, $0.1.y, $0.1.z] }
    }()
}
