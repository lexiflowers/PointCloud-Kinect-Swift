import Foundation
import Metal
import simd

private struct TSDFBlockKey: Hashable {
    var x: Int32
    var y: Int32
    var z: Int32
}

/// Matches the Metal `TSDFVoxel` layout (two 16-byte float4 records).
private struct TSDFVoxel {
    var sdfWeight: SIMD4<Float>
    var colorWeight: SIMD4<Float>
}

/// Bounded sparse TSDF with CPU block allocation and Metal voxel integration.
/// The tracking model remains CPU-owned; this store is the fused display model.
final class MetalTSDF: @unchecked Sendable {
    private static let blockSide = 8
    private static let voxelsPerBlock = blockSide * blockSide * blockSide
    private static let voxelSize: Float = 0.01
    private static let truncation: Float = 0.04
    private static let maxWeight: Float = 64
    static let maxSurfacePoints = 300_000

    private struct FusionParams {
        var counts: SIMD4<UInt32>  // width, height, active block count, allocated block count
        var camera: SIMD4<Float>  // fx, fy, cx, cy
        var volume: SIMD4<Float>  // voxel size, truncation, max weight, padding
        var worldToCamera: Mat4
    }

    private struct ExtractionParams {
        var counts: SIMD4<UInt32>  // allocated blocks, max output points, voxels per block, padding
        var volume: SIMD4<Float>  // voxel size, surface band, padding, padding
    }

    let buffer: MTLBuffer
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let fusionPipeline: MTLComputePipelineState
    private let extractionPipeline: MTLComputePipelineState
    private let coordinateBuffer: MTLBuffer
    private let activeSlotBuffer: MTLBuffer
    private let depthBuffer: MTLBuffer
    private let colorBuffer: MTLBuffer
    private let surfaceCounter: MTLBuffer
    private let surfaceBuffer: MTLBuffer
    private let maxBlocks: Int
    private let maxDepthPixels: Int
    private let lock = NSLock()
    private var slots: [TSDFBlockKey: Int32] = [:]
    private var allocatedCount = 0
    private var publishedSurfaceCount = 0
    private var blockOverflows: UInt64 = 0
    private var integrationFrames: UInt64 = 0

    var blockCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return allocatedCount
    }

    var surfacePointCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return publishedSurfaceCount
    }

    func firstSurfaceColor() -> UInt32? {
        lock.lock()
        defer { lock.unlock() }
        guard publishedSurfaceCount > 0 else { return nil }
        return surfaceBuffer.contents().bindMemory(to: MapVertex.self, capacity: 1)[0].color
    }

    var droppedBlockCount: UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return blockOverflows
    }

    init?(device: MTLDevice, maxBlocks: Int = 16_384, maxDepthPixels: Int = 512 * 424) {
        self.device = device
        self.maxBlocks = maxBlocks
        self.maxDepthPixels = maxDepthPixels
        guard let queue = device.makeCommandQueue(),
            let tsdf = device.makeBuffer(
                length: maxBlocks * Self.voxelsPerBlock * MemoryLayout<TSDFVoxel>.stride,
                options: .storageModeShared),
            let coordinates = device.makeBuffer(
                length: maxBlocks * MemoryLayout<SIMD4<Int32>>.stride,
                options: .storageModeShared),
            let activeSlots = device.makeBuffer(
                length: maxBlocks * MemoryLayout<Int32>.stride,
                options: .storageModeShared),
            let depth = device.makeBuffer(
                length: maxDepthPixels * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let colors = device.makeBuffer(
                length: maxDepthPixels * MemoryLayout<SIMD4<UInt8>>.stride,
                options: .storageModeShared),
            let counter = device.makeBuffer(length: 4, options: .storageModeShared),
            let surface = device.makeBuffer(
                length: Self.maxSurfacePoints * MemoryLayout<MapVertex>.stride,
                options: .storageModeShared),
            let library = try? device.makeLibrary(source: Self.shaderSource, options: nil),
            let fuseFunction = library.makeFunction(name: "fuseTSDF"),
            let extractFunction = library.makeFunction(name: "extractSurface"),
            let fusePipeline = try? device.makeComputePipelineState(function: fuseFunction),
            let extractPipeline = try? device.makeComputePipelineState(function: extractFunction)
        else { return nil }

        self.queue = queue
        buffer = tsdf
        coordinateBuffer = coordinates
        activeSlotBuffer = activeSlots
        depthBuffer = depth
        colorBuffer = colors
        surfaceCounter = counter
        surfaceBuffer = surface
        fusionPipeline = fusePipeline
        extractionPipeline = extractPipeline
        tsdf.contents().initializeMemory(
            as: UInt8.self, repeating: 0,
            count: maxBlocks * Self.voxelsPerBlock * MemoryLayout<TSDFVoxel>.stride)
    }

    /// Integrate one accepted organized depth frame and refresh the zero-band
    /// point preview. Returns false if GPU encoding/execution fails.
    func integrate(
        depth: [Float], rgba: [UInt8], width: Int, height: Int,
        intrinsics: CameraIntrinsics, cameraToWorld: Mat4
    ) -> Bool {
        guard width > 0, height > 0, depth.count == width * height,
            rgba.count == width * height * 4,
            depth.count <= maxDepthPixels,
            intrinsics.fx > 0, intrinsics.fy > 0
        else { return false }

        lock.lock()
        defer { lock.unlock() }
        let active = allocateBlocks(
            depth: depth, width: width, height: height,
            intrinsics: intrinsics, cameraToWorld: cameraToWorld)
        depth.withUnsafeBytes { source in
            depthBuffer.contents().copyMemory(from: source.baseAddress!, byteCount: source.count)
        }
        rgba.withUnsafeBytes { source in
            colorBuffer.contents().copyMemory(from: source.baseAddress!, byteCount: source.count)
        }
        let activePointer = activeSlotBuffer.contents().bindMemory(
            to: Int32.self, capacity: maxBlocks)
        for (i, slot) in active.enumerated() { activePointer[i] = slot }
        surfaceCounter.contents().storeBytes(of: UInt32(0), as: UInt32.self)

        guard let command = queue.makeCommandBuffer() else { return false }
        if !active.isEmpty {
            guard let encoder = command.makeComputeCommandEncoder() else { return false }
            encoder.setComputePipelineState(fusionPipeline)
            encoder.setBuffer(buffer, offset: 0, index: 0)
            encoder.setBuffer(coordinateBuffer, offset: 0, index: 1)
            encoder.setBuffer(activeSlotBuffer, offset: 0, index: 2)
            encoder.setBuffer(depthBuffer, offset: 0, index: 3)
            encoder.setBuffer(colorBuffer, offset: 0, index: 4)
            var params = FusionParams(
                counts: SIMD4(
                    UInt32(width), UInt32(height), UInt32(active.count), UInt32(allocatedCount)),
                camera: SIMD4(intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy),
                volume: SIMD4(Self.voxelSize, Self.truncation, Self.maxWeight, 0),
                worldToCamera: simd_inverse(cameraToWorld))
            encoder.setBytes(&params, length: MemoryLayout<FusionParams>.stride, index: 5)
            dispatch(encoder, pipeline: fusionPipeline, count: active.count * Self.voxelsPerBlock)
            encoder.endEncoding()
        }

        guard let extract = command.makeComputeCommandEncoder() else { return false }
        extract.setComputePipelineState(extractionPipeline)
        extract.setBuffer(buffer, offset: 0, index: 0)
        extract.setBuffer(coordinateBuffer, offset: 0, index: 1)
        extract.setBuffer(surfaceBuffer, offset: 0, index: 2)
        extract.setBuffer(surfaceCounter, offset: 0, index: 3)
        var extraction = ExtractionParams(
            counts: SIMD4(
                UInt32(allocatedCount), UInt32(Self.maxSurfacePoints),
                UInt32(Self.voxelsPerBlock), 0),
            volume: SIMD4(Self.voxelSize, 0.18, 0, 0))
        extract.setBytes(&extraction, length: MemoryLayout<ExtractionParams>.stride, index: 4)
        dispatch(
            extract, pipeline: extractionPipeline,
            count: allocatedCount * Self.voxelsPerBlock)
        extract.endEncoding()

        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else { return false }
        publishedSurfaceCount = min(
            Int(surfaceCounter.contents().load(as: UInt32.self)), Self.maxSurfacePoints)
        integrationFrames &+= 1
        return true
    }

    /// Copy the most recently extracted surface into a renderer-owned buffer.
    /// The lock prevents the next compute pass from overwriting the source mid-copy.
    func copySurface(to destination: MTLBuffer, capacity: Int) -> Int {
        lock.lock()
        defer { lock.unlock() }
        let count = min(publishedSurfaceCount, capacity)
        guard count > 0 else { return 0 }
        destination.contents().copyMemory(
            from: surfaceBuffer.contents(),
            byteCount: count * MemoryLayout<MapVertex>.stride)
        return count
    }

    func saveSurface(to url: URL) throws {
        lock.lock()
        defer { lock.unlock() }
        let count = publishedSurfaceCount
        let header = """
            ply
            format binary_little_endian 1.0
            element vertex \(count)
            property float x
            property float y
            property float z
            property uchar red
            property uchar green
            property uchar blue
            end_header

            """
        var body = [UInt8](repeating: 0, count: count * 15)
        let vertices = surfaceBuffer.contents().bindMemory(to: MapVertex.self, capacity: count)
        body.withUnsafeMutableBytes { bytes in
            for index in 0..<count {
                let vertex = vertices[index]
                let offset = index * 15
                bytes.storeBytes(of: vertex.x, toByteOffset: offset, as: Float.self)
                bytes.storeBytes(of: vertex.y, toByteOffset: offset + 4, as: Float.self)
                bytes.storeBytes(of: vertex.z, toByteOffset: offset + 8, as: Float.self)
                bytes[offset + 12] = UInt8(vertex.color & 0xFF)
                bytes[offset + 13] = UInt8((vertex.color >> 8) & 0xFF)
                bytes[offset + 14] = UInt8((vertex.color >> 16) & 0xFF)
            }
        }
        var data = Data(header.utf8)
        data.append(contentsOf: body)
        try data.write(to: url, options: .atomic)
    }

    func reset() {
        lock.lock()
        defer { lock.unlock() }
        guard let command = queue.makeCommandBuffer(),
            let blit = command.makeBlitCommandEncoder()
        else { return }
        blit.fill(buffer: buffer, range: 0..<buffer.length, value: 0)
        blit.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        slots.removeAll(keepingCapacity: true)
        allocatedCount = 0
        publishedSurfaceCount = 0
        blockOverflows = 0
        integrationFrames = 0
    }

    private func allocateBlocks(
        depth: [Float], width: Int, height: Int,
        intrinsics: CameraIntrinsics, cameraToWorld: Mat4
    ) -> [Int32] {
        var active = Set<Int32>()
        var overflowedThisFrame = Set<TSDFBlockKey>()
        let blockWorld = Float(Self.blockSide) * Self.voxelSize
        let range = Int(Self.truncation / 0.02)
        let cameraRotation = cameraToWorld.rotation3
        let coordinates = coordinateBuffer.contents().bindMemory(
            to: SIMD4<Int32>.self, capacity: maxBlocks)

        var row = 2
        while row < height - 2 {
            var column = 2
            while column < width - 2 {
                var columnStep = 4
                let index = row * width + column
                let z = depth[index]
                if z.isFinite, z >= 0.5, z <= 4.0 {
                    let pixelStep = max(
                        1, min(32, Int((blockWorld * intrinsics.fx / z * 0.6).rounded(.down))))
                    columnStep = max(4, pixelStep)
                    let p = SIMD3<Float>(
                        (Float(column) - intrinsics.cx) * z / intrinsics.fx,
                        (Float(row) - intrinsics.cy) * z / intrinsics.fy,
                        z)
                    for step in -range...range {
                        let cameraPoint = p + SIMD3<Float>(0, 0, Float(step) * 0.02)
                        let worldPoint = cameraToWorld.translation3 + cameraRotation * cameraPoint
                        let key = TSDFBlockKey(
                            x: Int32(floor(worldPoint.x / blockWorld)),
                            y: Int32(floor(worldPoint.y / blockWorld)),
                            z: Int32(floor(worldPoint.z / blockWorld)))
                        let slot: Int32
                        if let existing = slots[key] {
                            slot = existing
                        } else if allocatedCount < maxBlocks {
                            slot = Int32(allocatedCount)
                            slots[key] = slot
                            coordinates[Int(slot)] = SIMD4(key.x, key.y, key.z, 0)
                            allocatedCount += 1
                        } else {
                            if overflowedThisFrame.insert(key).inserted { blockOverflows &+= 1 }
                            continue
                        }
                        active.insert(slot)
                    }
                }
                column += columnStep
            }
            row += 4
        }
        return active.sorted()
    }

    private func dispatch(
        _ encoder: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState, count: Int
    ) {
        guard count > 0 else { return }
        let width = min(pipeline.threadExecutionWidth, count)
        let threads = MTLSize(width: width, height: 1, depth: 1)
        let grid = MTLSize(width: count, height: 1, depth: 1)
        encoder.dispatchThreads(grid, threadsPerThreadgroup: threads)
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        struct FusionParams {
            uint4 counts;
            float4 camera;
            float4 volume;
            float4x4 worldToCamera;
        };
        struct ExtractionParams { uint4 counts; float4 volume; };
        struct TSDFVoxel { float4 sdfWeight; float4 colorWeight; };
        struct SurfaceVertex { packed_float3 position; uchar4 color; };

        kernel void fuseTSDF(
            device TSDFVoxel* tsdf [[buffer(0)]],
            const device int4* blockCoordinates [[buffer(1)]],
            const device int* activeSlots [[buffer(2)]],
            const device float* depth [[buffer(3)]],
            const device uchar4* colors [[buffer(4)]],
            constant FusionParams& p [[buffer(5)]],
            uint tid [[thread_position_in_grid]]) {
            const uint voxelsPerBlock = 512;
            const uint total = p.counts.z * voxelsPerBlock;
            if (tid >= total) return;
            const uint activeIndex = tid / voxelsPerBlock;
            const uint localIndex = tid % voxelsPerBlock;
            const int slot = activeSlots[activeIndex];
            const int4 block = blockCoordinates[slot];
            const int3 local = int3(localIndex & 7, (localIndex >> 3) & 7, (localIndex >> 6) & 7);
            const int3 voxel = block.xyz * 8 + local;
            const float3 world = (float3(voxel) + 0.5) * p.volume.x;
            const float4 camera = p.worldToCamera * float4(world, 1.0);
            if (camera.z <= 0.1) return;
            const int2 pixel = int2(round(float2(
                p.camera.x * camera.x / camera.z + p.camera.z,
                p.camera.y * camera.y / camera.z + p.camera.w)));
            if (pixel.x < 0 || pixel.y < 0 || pixel.x >= int(p.counts.x) || pixel.y >= int(p.counts.y)) return;
            const float measured = depth[pixel.y * int(p.counts.x) + pixel.x];
            if (!isfinite(measured) || measured < 0.5 || measured > 4.0) return;
            const float sdf = measured - camera.z;
            if (sdf < -p.volume.y || sdf > p.volume.y) return;
            const uint voxelAddress = uint(slot) * voxelsPerBlock + localIndex;
            TSDFVoxel voxelValue = tsdf[voxelAddress];
            const float weight = min(voxelValue.sdfWeight.y, p.volume.z - 1.0);
            const float nextWeight = weight + 1.0;
            const float observation = clamp(sdf / p.volume.y, -1.0, 1.0);
            voxelValue.sdfWeight = float4(
                (voxelValue.sdfWeight.x * weight + observation) / nextWeight,
                nextWeight, 0.0, 0.0);
            if (sdf >= -p.volume.x * 1.5) {
                const uchar4 sample = colors[pixel.y * int(p.counts.x) + pixel.x];
                const float colorWeight = min(voxelValue.colorWeight.w, p.volume.z - 1.0);
                const float nextColorWeight = colorWeight + 1.0;
                voxelValue.colorWeight = float4(
                    (voxelValue.colorWeight.xyz * colorWeight + float3(sample.r, sample.g, sample.b))
                        / nextColorWeight,
                    nextColorWeight);
            }
            tsdf[voxelAddress] = voxelValue;
        }

        kernel void extractSurface(
            const device TSDFVoxel* tsdf [[buffer(0)]],
            const device int4* blockCoordinates [[buffer(1)]],
            device SurfaceVertex* vertices [[buffer(2)]],
            device atomic_uint* outputCount [[buffer(3)]],
            constant ExtractionParams& p [[buffer(4)]],
            uint tid [[thread_position_in_grid]]) {
            const uint voxelsPerBlock = p.counts.z;
            const uint total = p.counts.x * voxelsPerBlock;
            if (tid >= total) return;
            const uint slot = tid / voxelsPerBlock;
            const uint localIndex = tid % voxelsPerBlock;
            const int4 block = blockCoordinates[slot];
            const int3 local = int3(localIndex & 7, (localIndex >> 3) & 7, (localIndex >> 6) & 7);
            const int3 voxel = block.xyz * 8 + local;
            const TSDFVoxel value = tsdf[tid];
            if (value.sdfWeight.y < 1.0 || abs(value.sdfWeight.x) > p.volume.y) return;
            const uint outputIndex = atomic_fetch_add_explicit(outputCount, 1, memory_order_relaxed);
            if (outputIndex >= p.counts.y) return;
            vertices[outputIndex].position = packed_float3((float3(voxel) + 0.5) * p.volume.x);
            const uchar3 color = value.colorWeight.w > 0.0
                ? uchar3(clamp(round(value.colorWeight.xyz), float3(0.0), float3(255.0)))
                : uchar3(185, 205, 220);
            vertices[outputIndex].color = uchar4(color, 255);
        }
        """
}
