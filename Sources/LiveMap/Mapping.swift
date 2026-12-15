// Mapping.swift - frame preprocessing, frame-to-model ICP tracking, and the
// growing map. Everything here runs on the dedicated "mapping" thread.
import Foundation
import Metal
import simd

// MARK: - Shared types

/// 16 bytes, matches `MapVertex` in the Metal shader (packed_float3 + uchar4).
struct MapVertex {
    var x: Float, y: Float, z: Float
    var color: UInt32  // r | g<<8 | b<<16 | a<<24

    init(_ p: SIMD3<Float>, _ c: UInt32) {
        x = p.x
        y = p.y
        z = p.z
        color = c
    }
    var position: SIMD3<Float> { SIMD3<Float>(x, y, z) }
}

@inline(__always) func packRGB(_ r: UInt8, _ g: UInt8, _ b: UInt8) -> UInt32 {
    UInt32(r) | (UInt32(g) << 8) | (UInt32(b) << 16) | 0xFF00_0000
}

@inline(__always) func voxelCoord(_ p: SIMD3<Float>, _ inv: Float) -> SIMD3<Int32> {
    SIMD3<Int32>(
        Int32((p.x * inv).rounded(.down)),
        Int32((p.y * inv).rounded(.down)),
        Int32((p.z * inv).rounded(.down)))
}

/// Packs 21 bits per axis into one Int64 (±1M voxels per axis before wrap).
@inline(__always) func voxelKey(_ c: SIMD3<Int32>) -> Int64 {
    (Int64(c.x) & 0x1F_FFFF) | ((Int64(c.y) & 0x1F_FFFF) << 21) | ((Int64(c.z) & 0x1F_FFFF) << 42)
}

// MARK: - Frame preprocessing

struct ProcessedFrame {
    var trackPoints: [SIMD3<Float>]  // voxel centroids, camera frame
    var trackNormals: [SIMD3<Float>]  // unit normals, facing the camera
    var live: [MapVertex]  // decimated coloured points, camera frame
}

enum FrameProcessor {
    static func process(
        _ f: Frame,
        voxel: Float = 0.025,
        minZ: Float = 0.4,
        maxZ: Float = 4.0,
        sampleStride: Int = 2
    ) -> ProcessedFrame {
        let inv = 1 / voxel
        var index = [Int64: Int32](minimumCapacity: 16_384)
        var coords: [SIMD3<Int32>] = []
        var sums: [SIMD3<Float>] = []
        var counts: [Int32] = []
        var live: [MapVertex] = []
        live.reserveCapacity(f.points.count / sampleStride + 1)

        // 1. Range filter, decimate, voxel-downsample.
        var i = 0
        while i < f.points.count {
            let p = f.points[i]
            if p.z > minZ, p.z < maxZ, p.x.isFinite, p.y.isFinite, abs(p.x) < 10, abs(p.y) < 10 {
                live.append(MapVertex(p, f.colors[i]))
                let c = voxelCoord(p, inv)
                let k = voxelKey(c)
                if let j = index[k] {
                    sums[Int(j)] += p
                    counts[Int(j)] += 1
                } else {
                    index[k] = Int32(coords.count)
                    coords.append(c)
                    sums.append(p)
                    counts.append(1)
                }
            }
            i += sampleStride
        }

        let centroids = (0..<coords.count).map { sums[$0] / Float(counts[$0]) }

        // 2. Normals by PCA over the 3×3×3 voxel neighbourhood; keep flat patches only.
        var tp: [SIMD3<Float>] = []
        var tn: [SIMD3<Float>] = []
        tp.reserveCapacity(coords.count)
        tn.reserveCapacity(coords.count)

        for j in 0..<coords.count where counts[j] >= 2 {
            let c = coords[j]
            var s = SIMD3<Double>.zero
            var sxx = 0.0
            var sxy = 0.0
            var sxz = 0.0
            var syy = 0.0
            var syz = 0.0
            var szz = 0.0
            var m = 0
            for dz in Int32(-1)...1 {
                for dy in Int32(-1)...1 {
                    for dx in Int32(-1)...1 {
                        guard let nb = index[voxelKey(c &+ SIMD3<Int32>(dx, dy, dz))] else {
                            continue
                        }
                        let q = centroids[Int(nb)]
                        let d = SIMD3<Double>(Double(q.x), Double(q.y), Double(q.z))
                        s += d
                        sxx += d.x * d.x
                        sxy += d.x * d.y
                        sxz += d.x * d.z
                        syy += d.y * d.y
                        syz += d.y * d.z
                        szz += d.z * d.z
                        m += 1
                    }
                }
            }
            guard m >= 5 else { continue }
            let invM = 1 / Double(m)
            let mu = s * invM
            guard
                let fit = planeFit(
                    xx: sxx * invM - mu.x * mu.x,
                    xy: sxy * invM - mu.x * mu.y,
                    xz: sxz * invM - mu.x * mu.z,
                    yy: syy * invM - mu.y * mu.y,
                    yz: syz * invM - mu.y * mu.z,
                    zz: szz * invM - mu.z * mu.z),
                fit.variation < 0.08
            else { continue }
            var n = fit.normal
            if simd_dot(n, -centroids[j]) < 0 { n = -n }  // face the camera
            tp.append(centroids[j])
            tn.append(n)
        }
        return ProcessedFrame(trackPoints: tp, trackNormals: tn, live: live)
    }
}

// MARK: - Tracking model (surfel-like voxel map used as the ICP target)

final class TrackModel {
    private let inv: Float
    private var index: [Int64: Int32] = [:]
    private var pos: [SIMD3<Float>] = []  // weighted position sum
    private var nrm: [SIMD3<Float>] = []  // weighted normal sum
    private var w: [Float] = []
    private let maxWeight: Float = 20

    private static let faceOffsets: [SIMD3<Int32>] = [
        SIMD3(1, 0, 0), SIMD3(-1, 0, 0), SIMD3(0, 1, 0),
        SIMD3(0, -1, 0), SIMD3(0, 0, 1), SIMD3(0, 0, -1),
    ]

    init(voxel: Float) { inv = 1 / voxel }

    var isEmpty: Bool { pos.isEmpty }
    var count: Int { pos.count }

    func reset() {
        index.removeAll(keepingCapacity: true)
        pos.removeAll(keepingCapacity: true)
        nrm.removeAll(keepingCapacity: true)
        w.removeAll(keepingCapacity: true)
    }

    func integrate(points: [SIMD3<Float>], normals: [SIMD3<Float>], pose: Mat4) {
        let r = pose.rotation3
        for i in points.indices {
            let p = pose.apply(points[i])
            var n = r * normals[i]
            let k = voxelKey(voxelCoord(p, inv))
            if let jj = index[k] {
                let j = Int(jj)
                if w[j] >= maxWeight {  // running average: let the map adapt slowly
                    let f = (maxWeight - 1) / maxWeight
                    pos[j] *= f
                    nrm[j] *= f
                    w[j] = maxWeight - 1
                }
                if simd_dot(nrm[j], n) < 0 { n = -n }
                pos[j] += p
                nrm[j] += n
                w[j] += 1
            } else {
                index[k] = Int32(pos.count)
                pos.append(p)
                nrm.append(n)
                w.append(1)
            }
        }
    }

    /// Nearest model surfel to `p`: its own voxel first, then the 6 face neighbours.
    @inline(__always)
    func lookup(_ p: SIMD3<Float>) -> (q: SIMD3<Float>, n: SIMD3<Float>)? {
        let c = voxelCoord(p, inv)
        if let j = index[voxelKey(c)] { return entry(Int(j)) }
        var best = -1
        var bestD = Float.greatestFiniteMagnitude
        for o in TrackModel.faceOffsets {
            if let jj = index[voxelKey(c &+ o)] {
                let j = Int(jj)
                let d = simd_distance_squared(pos[j] / w[j], p)
                if d < bestD {
                    bestD = d
                    best = j
                }
            }
        }
        return best >= 0 ? entry(best) : nil
    }

    @inline(__always)
    private func entry(_ j: Int) -> (q: SIMD3<Float>, n: SIMD3<Float>)? {
        let n = nrm[j]
        let len = simd_length(n)
        guard len > 1e-3 else { return nil }
        return (pos[j] / w[j], n / len)
    }
}

// MARK: - Point-to-plane ICP (Gauss–Newton, Huber-weighted)

enum Tracker {
    struct Result {
        var pose: Mat4
        var inlierRatio: Float
        var rmse: Float
        var ok: Bool
    }

    static func align(
        points: [SIMD3<Float>], normals: [SIMD3<Float>],
        model: TrackModel, initial: Mat4,
        maxPoints: Int = 4000, iterations: Int = 15
    ) -> Result {
        let step = max(1, points.count / maxPoints)
        var t = initial
        var inliers = 0
        var used = 0
        var sq = 0.0
        var h = [Double](repeating: 0, count: 36)
        var g = [Double](repeating: 0, count: 6)
        var jac = [Double](repeating: 0, count: 6)
        let huber = 0.01

        for it in 0..<iterations {
            let a = Float(it) / Float(max(iterations - 1, 1))
            let maxDist: Float = 0.10 * (1 - a) + 0.03 * a  // coarse → fine
            for k in 0..<36 { h[k] = 0 }
            for k in 0..<6 { g[k] = 0 }
            inliers = 0
            used = 0
            sq = 0
            let r = t.rotation3

            var i = 0
            while i < points.count {
                defer { i += step }
                used += 1
                let pw = t.apply(points[i])
                let nw = r * normals[i]
                guard let m = model.lookup(pw) else { continue }
                let d = pw - m.q
                if simd_length_squared(d) > maxDist * maxDist { continue }
                if abs(simd_dot(nw, m.n)) < 0.7 { continue }

                let res = Double(simd_dot(m.n, d))
                let c = simd_cross(pw, m.n)
                jac[0] = Double(c.x)
                jac[1] = Double(c.y)
                jac[2] = Double(c.z)
                jac[3] = Double(m.n.x)
                jac[4] = Double(m.n.y)
                jac[5] = Double(m.n.z)
                let ar = abs(res)
                let wgt = ar < huber ? 1.0 : huber / ar
                for x in 0..<6 {
                    let jx = jac[x] * wgt
                    g[x] += jx * res
                    for y in x..<6 { h[x * 6 + y] += jx * jac[y] }
                }
                inliers += 1
                sq += res * res
            }

            guard inliers >= 100 else {
                return Result(
                    pose: initial, inlierRatio: Float(inliers) / Float(max(used, 1)),
                    rmse: 0, ok: false)
            }
            for x in 0..<6 {
                for y in 0..<x { h[x * 6 + y] = h[y * 6 + x] }
                h[x * 6 + x] += 1e-6
            }
            guard let xi = solve6(h, g.map { -$0 }) else {
                return Result(pose: initial, inlierRatio: 0, rmse: 0, ok: false)
            }
            let w = SIMD3<Float>(Float(xi[0]), Float(xi[1]), Float(xi[2]))
            let v = SIMD3<Float>(Float(xi[3]), Float(xi[4]), Float(xi[5]))
            let dR = expSO3(w)
            t = Mat4(
                rotation: orthonormalize(dR * t.rotation3),
                translation: dR * t.translation3 + v)
            if simd_length(w) < 1e-4 && simd_length(v) < 1e-4 { break }
        }

        let ratio = Float(inliers) / Float(max(used, 1))
        let rmse = Float((sq / Double(max(inliers, 1))).squareRoot())
        let jump = simd_length(t.translation3 - initial.translation3)
        let finite =
            t.translation3.x.isFinite && t.translation3.y.isFinite && t.translation3.z.isFinite
        let ok = finite && ratio > 0.2 && jump < 0.3
        return Result(pose: ok ? t : initial, inlierRatio: ratio, rmse: rmse, ok: ok)
    }
}

// MARK: - Display map (append-only GPU buffer, one coloured point per voxel)

final class DisplayMap {
    let buffer: MTLBuffer
    let capacity: Int
    private let ptr: UnsafeMutablePointer<MapVertex>
    private let inv: Float
    private var occupied = Set<Int64>()
    private var count = 0  // mapping thread only
    private var published = 0  // read by the renderer
    private let lock = NSLock()
    private let maxDisplayDepth: Float = 3.5  // Kinect noise grows with range

    init?(device: MTLDevice, capacity: Int, voxel: Float) {
        guard
            let b = device.makeBuffer(
                length: capacity * MemoryLayout<MapVertex>.stride,
                options: .storageModeShared)
        else { return nil }
        buffer = b
        self.capacity = capacity
        ptr = b.contents().bindMemory(to: MapVertex.self, capacity: capacity)
        inv = 1 / voxel
    }

    var publishedCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return published
    }

    func insert(_ verts: [MapVertex], pose: Mat4) {
        for v in verts where v.z < maxDisplayDepth {
            guard count < capacity else { break }
            let p = pose.apply(v.position)
            if occupied.insert(voxelKey(voxelCoord(p, inv))).inserted {
                ptr[count] = MapVertex(p, v.color)
                count += 1
            }
        }
        lock.lock()
        published = count
        lock.unlock()
    }

    func reset() {
        occupied.removeAll(keepingCapacity: true)
        count = 0
        lock.lock()
        published = 0
        lock.unlock()
    }

    /// Binary little-endian PLY in the same 15-byte layout as your capture tool.
    func save(to url: URL) throws {
        let n = count
        let header = """
            ply
            format binary_little_endian 1.0
            element vertex \(n)
            property float x
            property float y
            property float z
            property uchar red
            property uchar green
            property uchar blue
            end_header

            """
        var body = [UInt8](repeating: 0, count: n * 15)
        body.withUnsafeMutableBytes { b in
            for i in 0..<n {
                let v = ptr[i]
                let o = i * 15
                b.storeBytes(of: v.x, toByteOffset: o, as: Float.self)
                b.storeBytes(of: v.y, toByteOffset: o + 4, as: Float.self)
                b.storeBytes(of: v.z, toByteOffset: o + 8, as: Float.self)
                b[o + 12] = UInt8(v.color & 0xFF)
                b[o + 13] = UInt8((v.color >> 8) & 0xFF)
                b[o + 14] = UInt8((v.color >> 16) & 0xFF)
            }
        }
        var data = Data(header.utf8)
        data.append(contentsOf: body)
        try data.write(to: url, options: .atomic)
    }
}

// MARK: - Camera trajectory (append-only packed float3 buffer)

final class TrajectoryBuffer {
    let buffer: MTLBuffer
    private let capacity: Int
    private let ptr: UnsafeMutablePointer<Float>
    private var count = 0
    private var last: SIMD3<Float>?
    private var published = 0
    private let lock = NSLock()

    init?(device: MTLDevice, capacity: Int) {
        guard let b = device.makeBuffer(length: capacity * 12, options: .storageModeShared) else {
            return nil
        }
        buffer = b
        self.capacity = capacity
        ptr = b.contents().bindMemory(to: Float.self, capacity: capacity * 3)
    }

    var publishedCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return published
    }

    func append(_ p: SIMD3<Float>) {
        if let l = last, simd_distance(l, p) < 0.01 { return }
        guard count < capacity else { return }
        ptr[count * 3] = p.x
        ptr[count * 3 + 1] = p.y
        ptr[count * 3 + 2] = p.z
        count += 1
        last = p
        lock.lock()
        published = count
        lock.unlock()
    }

    func reset() {
        count = 0
        last = nil
        lock.lock()
        published = 0
        lock.unlock()
    }
}

// MARK: - Pipeline thread

struct LiveSnapshot {
    var pose: Mat4
    var live: [MapVertex]
    var lost: Bool
    var stats: MappingPipeline.Stats
    var note: String
}

final class MappingPipeline {
    struct Stats {
        var fps: Double = 0
        var processMs: Double = 0
        var inlierRatio: Float = 0
        var mapPoints = 0
        var modelVoxels = 0
        var state = "starting…"
    }

    let source: FrameSource
    let map: DisplayMap
    let trajectory: TrajectoryBuffer
    private let model = TrackModel(voxel: 0.025)

    private let lock = NSLock()
    private var snap = LiveSnapshot(
        pose: .identity, live: [], lost: false, stats: Stats(), note: "")
    private var wantReset = false
    private var wantSave = false

    init(source: FrameSource, map: DisplayMap, trajectory: TrajectoryBuffer) {
        self.source = source
        self.map = map
        self.trajectory = trajectory
    }

    func start() {
        let t = Thread { [self] in run() }
        t.name = "mapping"
        t.qualityOfService = .userInteractive
        t.start()
    }

    func requestReset() {
        lock.lock()
        wantReset = true
        lock.unlock()
    }
    func requestSave() {
        lock.lock()
        wantSave = true
        lock.unlock()
    }

    func snapshot() -> LiveSnapshot {
        lock.lock()
        defer { lock.unlock() }
        return snap
    }

    private func setState(_ s: String) {
        lock.lock()
        snap.stats.state = s
        lock.unlock()
    }

    private func run() {
        var pose = Mat4.identity
        var lostFrames = 0
        var lastFrame: UInt64 = 0
        var fps = 0.0

        while true {
            lock.lock()
            let doReset = wantReset
            let doSave = wantSave
            wantReset = false
            wantSave = false
            lock.unlock()

            if doReset {
                model.reset()
                map.reset()
                trajectory.reset()
                source.restart()
                pose = .identity
                lostFrames = 0
                lock.lock()
                snap.note = "map reset"
                lock.unlock()
            }
            if doSave { saveMap() }

            guard let frame = source.nextFrame() else {
                if source.isFinished {
                    setState("replay finished - press R to replay")
                    Thread.sleep(forTimeInterval: 0.05)
                } else {
                    setState("waiting for frames…")
                }
                continue
            }

            let t0 = DispatchTime.now().uptimeNanoseconds
            if lastFrame != 0 {
                let dt = Double(t0 - lastFrame) / 1e9
                if dt > 0 { fps = fps == 0 ? 1 / dt : fps * 0.9 + 0.1 / dt }
            }
            lastFrame = t0

            let proc = FrameProcessor.process(frame)
            var state = "tracking"
            var lost = false
            var inlier: Float = 1

            if proc.trackPoints.count < 150 {
                state = "too few usable points (closer than 0.4 m or featureless?)"
                lost = true
            } else if model.isEmpty {
                model.integrate(points: proc.trackPoints, normals: proc.trackNormals, pose: pose)
            } else {
                let r = Tracker.align(
                    points: proc.trackPoints, normals: proc.trackNormals,
                    model: model, initial: pose)
                inlier = r.inlierRatio
                if r.ok {
                    pose = r.pose
                    model.integrate(
                        points: proc.trackPoints, normals: proc.trackNormals, pose: pose)
                    lostFrames = 0
                } else {
                    lostFrames += 1
                    lost = true
                    state =
                        lostFrames > 15
                        ? "LOST - point back at a mapped area, or press R"
                        : "tracking weak…"
                }
            }

            if !lost {
                map.insert(proc.live, pose: pose)
                trajectory.append(pose.translation3)
            }

            let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
            lock.lock()
            snap.pose = pose
            snap.live = proc.live
            snap.lost = lost
            snap.stats = Stats(
                fps: fps, processMs: ms, inlierRatio: inlier,
                mapPoints: map.publishedCount, modelVoxels: model.count, state: state)
            lock.unlock()
        }
    }

    private func saveMap() {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss"
        let url = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("live_map_\(f.string(from: Date())).ply")
        let msg: String
        do {
            try map.save(to: url)
            msg = "saved \(url.lastPathComponent)"
        } catch {
            msg = "save failed: \(error.localizedDescription)"
        }
        print(msg)
        lock.lock()
        snap.note = msg
        lock.unlock()
    }
}
