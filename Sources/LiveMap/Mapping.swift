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
    var livePixelIndices: [Int]  // source pixels for the organized live samples
    var rgbdPyramid: [RGBDPyramidLevel]
}

struct RGBDPyramidLevel {
    var width: Int
    var height: Int
    var fx: Float
    var fy: Float
    var cx: Float
    var cy: Float
    var depthMeters: [Float]
    var vertices: [SIMD3<Float>]
    var normals: [SIMD3<Float>]
    var intensity: [Float]
    var gradientX: [Float]
    var gradientY: [Float]
}

struct GhostDepthReference {
    var depth: FeatureDepthView
    var pose: Mat4
}

/// Compares the current depth surface with an older, pose-aligned depth view.
/// Pixels whose 3D surface moved by more than sensor/pose tolerance are marked
/// dynamic; unknown or newly visible pixels remain usable.
func staticSceneMask(
    current: FeatureDepthView, currentPose: Mat4,
    reference: GhostDepthReference
) -> (keep: [Bool], rejected: Int) {
    let count = current.width * current.height
    guard current.depth.count == count,
        reference.depth.depth.count == reference.depth.width * reference.depth.height,
        current.fx > 0, current.fy > 0,
        reference.depth.fx > 0, reference.depth.fy > 0
    else {
        return ([Bool](repeating: true, count: count), 0)
    }

    var keep = [Bool](repeating: true, count: count)
    let worldToReference = simd_inverse(reference.pose)
    for index in 0..<count {
        let z = current.depth[index]
        guard z.isFinite, z >= 0.5, z <= 4 else { continue }
        let x = index % current.width
        let y = index / current.width
        let currentPoint = SIMD3<Float>(
            (Float(x) - current.cx) * z / current.fx,
            (Float(y) - current.cy) * z / current.fy,
            z)
        let referencePoint = worldToReference.apply(currentPose.apply(currentPoint))
        guard referencePoint.z > 0.1 else { continue }
        let referenceX = Int(
            (reference.depth.fx * referencePoint.x / referencePoint.z
                + reference.depth.cx).rounded())
        let referenceY = Int(
            (reference.depth.fy * referencePoint.y / referencePoint.z
                + reference.depth.cy).rounded())
        guard referenceX >= 0, referenceY >= 0,
            referenceX < reference.depth.width, referenceY < reference.depth.height
        else { continue }
        let previousZ = reference.depth.depth[referenceY * reference.depth.width + referenceX]
        guard previousZ.isFinite, previousZ >= 0.5, previousZ <= 4 else { continue }
        let tolerance = max(0.05, referencePoint.z * 0.02)
        if abs(referencePoint.z - previousZ) > tolerance { keep[index] = false }
    }

    // Expand by one pixel to suppress edge/flying-pixel fringes around movers.
    let raw = keep
    for y in 1..<(current.height - 1) {
        for x in 1..<(current.width - 1) where !raw[y * current.width + x] {
            for dy in -1...1 {
                for dx in -1...1 { keep[(y + dy) * current.width + x + dx] = false }
            }
        }
    }
    return (keep, keep.reduce(into: 0) { if !$1 { $0 += 1 } })
}

enum FrameProcessor {
    static func process(
        _ f: Frame,
        voxel: Float = 0.025,
        minZ: Float = 0.4,
        maxZ: Float = 4.0,
        sampleStride: Int = 2
    ) -> ProcessedFrame {
        if let organized = f.organized,
            organized.width > 0, organized.height > 0,
            organized.depthMeters.count == organized.width * organized.height,
            organized.rgba.count == organized.width * organized.height * 4,
            organized.intrinsics.fx > 0, organized.intrinsics.fy > 0
        {
            let depth = cleanDepth(organized)
            let pyramid = buildPyramid(organized, cleanedDepth: depth)
            guard let finest = pyramid.first else {
                return ProcessedFrame(
                    trackPoints: [], trackNormals: [], live: [], livePixelIndices: [],
                    rgbdPyramid: [])
            }
            var points: [SIMD3<Float>] = []
            var normals: [SIMD3<Float>] = []
            var live: [MapVertex] = []
            var livePixelIndices: [Int] = []
            points.reserveCapacity(finest.depthMeters.count / sampleStride)
            normals.reserveCapacity(points.capacity)
            live.reserveCapacity(finest.depthMeters.count / sampleStride)
            var i = 0
            while i < finest.depthMeters.count {
                let z = finest.depthMeters[i]
                if z.isFinite, z > minZ, z < maxZ {
                    let p = finest.vertices[i]
                    if abs(p.x) < 10, abs(p.y) < 10 {
                        let c = i * 4
                        live.append(
                            MapVertex(
                                p,
                                packRGB(
                                    organized.rgba[c], organized.rgba[c + 1], organized.rgba[c + 2])
                            ))
                        livePixelIndices.append(i)
                        let n = finest.normals[i]
                        if simd_length_squared(n) > 0.5 {
                            points.append(p)
                            normals.append(n)
                        }
                    }
                }
                i += sampleStride
            }
            return ProcessedFrame(
                trackPoints: points, trackNormals: normals, live: live,
                livePixelIndices: livePixelIndices,
                rgbdPyramid: pyramid)
        }

        let inputPoints = f.points
        let inputColors = f.colors
        let inv = 1 / voxel
        var index = [Int64: Int32](minimumCapacity: 16_384)
        var coords: [SIMD3<Int32>] = []
        var sums: [SIMD3<Float>] = []
        var counts: [Int32] = []
        var live: [MapVertex] = []
        live.reserveCapacity(inputPoints.count / sampleStride + 1)

        // 1. Range filter, decimate, voxel-downsample.
        var i = 0
        while i < inputPoints.count {
            let p = inputPoints[i]
            if p.z > minZ, p.z < maxZ, p.x.isFinite, p.y.isFinite, abs(p.x) < 10, abs(p.y) < 10 {
                live.append(MapVertex(p, inputColors[i]))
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
        return ProcessedFrame(
            trackPoints: tp, trackNormals: tn, live: live, livePixelIndices: [],
            rgbdPyramid: [])
    }

    private static func buildPyramid(
        _ frame: OrganizedRGBDFrame, cleanedDepth: [Float]
    ) -> [RGBDPyramidLevel] {
        var levels: [RGBDPyramidLevel] = []
        var width = frame.width
        var height = frame.height
        var depth = cleanedDepth
        var intensity = [Float](repeating: 0, count: depth.count)
        for i in depth.indices {
            let c = i * 4
            intensity[i] =
                (0.299 * Float(frame.rgba[c])
                    + 0.587 * Float(frame.rgba[c + 1])
                    + 0.114 * Float(frame.rgba[c + 2])) / 255
        }
        intensity = blur(intensity, width: width, height: height)

        for levelIndex in 0..<3 {
            let scale = Float(1 << levelIndex)
            let fx = frame.intrinsics.fx / scale
            let fy = frame.intrinsics.fy / scale
            let centerOffset = (scale - 1) * 0.5
            let cx = (frame.intrinsics.cx - centerOffset) / scale
            let cy = (frame.intrinsics.cy - centerOffset) / scale
            var vertices = [SIMD3<Float>](repeating: .zero, count: depth.count)
            for i in depth.indices where depth[i].isFinite {
                let z = depth[i]
                let row = i / width
                let column = i % width
                vertices[i] = SIMD3<Float>(
                    (Float(column) - cx) * z / fx,
                    (Float(row) - cy) * z / fy,
                    z)
            }
            var normals = [SIMD3<Float>](repeating: .zero, count: depth.count)
            if width > 1, height > 1 {
                for row in 0..<(height - 1) {
                    for column in 0..<(width - 1) {
                        let i = row * width + column
                        let right = i + 1
                        let down = i + width
                        guard depth[i].isFinite, depth[right].isFinite, depth[down].isFinite else {
                            continue
                        }
                        var n = simd_cross(
                            vertices[right] - vertices[i], vertices[down] - vertices[i])
                        let length = simd_length(n)
                        guard length > 1e-6 else { continue }
                        n /= length
                        if simd_dot(n, -vertices[i]) < 0 { n = -n }
                        normals[i] = n
                    }
                }
            }
            var gx = [Float](repeating: 0, count: intensity.count)
            var gy = [Float](repeating: 0, count: intensity.count)
            if width > 2, height > 2 {
                for row in 1..<(height - 1) {
                    for column in 1..<(width - 1) {
                        let i = row * width + column
                        gx[i] = (intensity[i + 1] - intensity[i - 1]) * 0.5
                        gy[i] = (intensity[i + width] - intensity[i - width]) * 0.5
                    }
                }
            }
            levels.append(
                RGBDPyramidLevel(
                    width: width, height: height, fx: fx, fy: fy, cx: cx, cy: cy,
                    depthMeters: depth,
                    vertices: vertices, normals: normals, intensity: intensity,
                    gradientX: gx, gradientY: gy))
            guard levelIndex < 2 else { break }
            (depth, intensity) = downsample(
                depth: depth, intensity: intensity, width: width, height: height)
            width /= 2
            height /= 2
            intensity = blur(intensity, width: width, height: height)
        }
        return levels
    }

    private static func blur(_ image: [Float], width: Int, height: Int) -> [Float] {
        var horizontal = image
        var output = image
        guard width > 2, height > 2 else { return image }
        for y in 0..<height {
            for x in 1..<(width - 1) {
                let i = y * width + x
                horizontal[i] = (image[i - 1] + 2 * image[i] + image[i + 1]) * 0.25
            }
        }
        for y in 1..<(height - 1) {
            for x in 0..<width {
                let i = y * width + x
                output[i] =
                    (horizontal[i - width] + 2 * horizontal[i]
                        + horizontal[i + width]) * 0.25
            }
        }
        return output
    }

    private static func downsample(
        depth: [Float], intensity: [Float], width: Int, height: Int
    ) -> ([Float], [Float]) {
        let outWidth = width / 2
        let outHeight = height / 2
        var outDepth = [Float](repeating: .nan, count: outWidth * outHeight)
        var outIntensity = [Float](repeating: 0, count: outDepth.count)
        for y in 0..<outHeight {
            for x in 0..<outWidth {
                let centerIndex = (y * 2) * width + x * 2
                let center = depth[centerIndex]
                guard center.isFinite else { continue }
                var depthSum: Float = 0
                var intensitySum: Float = 0
                var count: Float = 0
                for dy in 0...1 {
                    for dx in 0...1 {
                        let source = (y * 2 + dy) * width + x * 2 + dx
                        let z = depth[source]
                        guard z.isFinite, abs(z - center) <= 0.03 else { continue }
                        depthSum += z
                        intensitySum += intensity[source]
                        count += 1
                    }
                }
                let target = y * outWidth + x
                if count > 0 {
                    outDepth[target] = depthSum / count
                    outIntensity[target] = intensitySum / count
                }
            }
        }
        return (outDepth, outIntensity)
    }

    /// Range gate, reject 4-neighbour depth discontinuities, then erode the
    /// invalid mask by one pixel. Input is never mutated, keeping recordings raw.
    static func cleanDepth(
        _ frame: OrganizedRGBDFrame,
        minZ: Float = 0.5,
        maxZ: Float = 4.0,
        discontinuityFraction: Float = 0.03
    ) -> [Float] {
        let width = frame.width
        let height = frame.height
        guard width >= 3, height >= 3, frame.depthMeters.count == width * height else {
            return Array(repeating: .nan, count: max(0, width * height))
        }

        var ranged = frame.depthMeters.map { z in
            z.isFinite && z >= minZ && z <= maxZ ? z : Float.nan
        }
        var filtered = ranged
        for row in 1..<(height - 1) {
            for column in 1..<(width - 1) {
                let i = row * width + column
                let z = ranged[i]
                guard z.isFinite else { continue }
                let neighbours = [i - 1, i + 1, i - width, i + width]
                if neighbours.contains(where: { j in
                    let neighbour = ranged[j]
                    return !neighbour.isFinite
                        || abs(neighbour - z) > discontinuityFraction * z
                }) {
                    filtered[i] = .nan
                }
            }
        }

        ranged = filtered
        filtered = ranged
        for row in 1..<(height - 1) {
            for column in 1..<(width - 1) {
                let i = row * width + column
                guard ranged[i].isFinite else { continue }
                var touchesInvalid = false
                for dy in -1...1 where !touchesInvalid {
                    for dx in -1...1 where dx != 0 || dy != 0 {
                        if !ranged[(row + dy) * width + column + dx].isFinite {
                            touchesInvalid = true
                            break
                        }
                    }
                }
                if touchesInvalid { filtered[i] = .nan }
            }
        }
        // The image border has no complete neighbourhood and is conservatively invalid.
        for column in 0..<width {
            filtered[column] = .nan
            filtered[(height - 1) * width + column] = .nan
        }
        for row in 0..<height {
            filtered[row * width] = .nan
            filtered[row * width + width - 1] = .nan
        }
        return filtered
    }
}

// MARK: - Tracking model (surfel-like voxel map used as the ICP target)

struct ModelView {
    var vertices: [SIMD3<Float>]
    var normals: [SIMD3<Float>]
    var depth: [Float]
}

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

    /// Project the world-space surfel map into a predicted camera view. A small
    /// depth-dependent splat fills holes caused by the coarse voxel model.
    func render(
        cameraToWorld: Mat4, width: Int, height: Int,
        fx: Float, fy: Float, cx: Float, cy: Float
    ) -> ModelView {
        let count = width * height
        var view = ModelView(
            vertices: [SIMD3<Float>](repeating: .zero, count: count),
            normals: [SIMD3<Float>](repeating: .zero, count: count),
            depth: [Float](repeating: .infinity, count: count))
        let worldToCamera = simd_inverse(cameraToWorld)
        let normalToCamera = worldToCamera.rotation3
        for i in pos.indices {
            let nWorld = nrm[i]
            let normalLength = simd_length(nWorld)
            guard normalLength > 1e-3 else { continue }
            let pCamera = worldToCamera.apply(pos[i] / w[i])
            guard pCamera.z > 0.25, pCamera.z < 6 else { continue }
            let u = Int((fx * pCamera.x / pCamera.z + cx).rounded())
            let v = Int((fy * pCamera.y / pCamera.z + cy).rounded())
            guard u >= 0, u < width, v >= 0, v < height else { continue }
            let normal = simd_normalize(normalToCamera * nWorld)
            let radius = min(3, max(1, Int((fx * (0.0125 / pCamera.z)).rounded(.up))))
            for dy in -radius...radius {
                for dx in -radius...radius where dx * dx + dy * dy <= radius * radius {
                    let x = u + dx
                    let y = v + dy
                    guard x >= 0, x < width, y >= 0, y < height else { continue }
                    let index = y * width + x
                    if pCamera.z < view.depth[index] {
                        view.depth[index] = pCamera.z
                        view.vertices[index] = pCamera
                        view.normals[index] = normal
                    }
                }
            }
        }
        return view
    }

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
        var fusionAllowed: Bool = false
        var smallestEigenvalue: Float = 0
        var predictionTranslationError: Float = 0
        var predictionRotationError: Float = 0
        var hessianConditionRatio: Float = 0
        var covariance: [Double]? = nil
    }

    private struct Linearization {
        var h = [Double](repeating: 0, count: 36)
        var g = [Double](repeating: 0, count: 6)
        var inliers = 0
        var used = 0
        var squaredResidual = 0.0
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

    /// Projective coarse-to-fine RGB-D tracking against a rendered surfel model.
    /// `previous` supplies the photometric keyframe term; `initial` is the
    /// constant-velocity pose prediction and also fixes the model render view.
    static func alignProjective(
        current: [RGBDPyramidLevel], previous: [RGBDPyramidLevel]?,
        previousPose: Mat4, model: TrackModel, initial: Mat4, gate: Float
    ) -> Result {
        guard current.count >= 3 else {
            return Result(pose: initial, inlierRatio: 0, rmse: 0, ok: false)
        }
        let renderPose = initial
        let iterations = [4, 5, 10]  // full, half, quarter resolution
        var t = initial
        let exposure =
            previous.flatMap { levels -> (gain: Float, offset: Float)? in
                guard let finest = levels.count > 2 ? levels[0] : nil,
                    let coarse = levels.count > 2 ? levels[2] : levels.first
                else { return nil }
                return estimateExposure(
                    current: levels.count > 2 ? current[0] : current[2],
                    previous: levels.count > 2 ? finest : coarse,
                    previousPose: previousPose, pose: initial)
            } ?? (gain: 1, offset: 0)
        if let previousCoarse = previous.flatMap({ $0.count > 2 ? $0[2] : $0.first }) {
            t = rotationPrealign(
                current: current[2], previous: previousCoarse,
                previousPose: previousPose, pose: t,
                gain: exposure.gain, offset: exposure.offset)
        }
        var finalLinearization = Linearization()
        var finalLevel = current[0]
        var finalGate = gate

        for levelIndex in stride(from: 2, through: 0, by: -1) {
            let level = current[levelIndex]
            let view = model.render(
                cameraToWorld: renderPose, width: level.width, height: level.height,
                fx: level.fx, fy: level.fy, cx: level.cx, cy: level.cy)
            let refLevel = previous.flatMap {
                $0.count > levelIndex ? $0[levelIndex] : (levelIndex == 2 ? $0.first : nil)
            }
            let gradientThreshold = refLevel.map(strongGradientThreshold) ?? .infinity
            let levelGate = gate * (levelIndex == 2 ? 2 : (levelIndex == 1 ? 1.5 : 1))
            let maxGate: Float = levelIndex == 2 ? 0.20 : 0.15
            let activeGate = min(levelGate, maxGate)

            for _ in 0..<iterations[levelIndex] {
                let linearization = linearize(
                    current: level, previous: refLevel, previousPose: previousPose,
                    gradientThreshold: gradientThreshold, view: view,
                    renderPose: renderPose, pose: t, gate: activeGate,
                    exposureGain: exposure.gain, exposureOffset: exposure.offset)
                let minimum = levelIndex == 2 ? 30 : (levelIndex == 1 ? 60 : 100)
                guard linearization.inliers >= minimum else {
                    return Result(
                        pose: initial,
                        inlierRatio: Float(linearization.inliers)
                            / Float(max(linearization.used, 1)),
                        rmse: 0, ok: false)
                }
                var damped = linearization.h
                for d in 0..<6 { damped[d * 6 + d] += 1e-7 }
                guard let delta = solve6LDLT(damped, linearization.g.map { -$0 }) else {
                    return Result(pose: initial, inlierRatio: 0, rmse: 0, ok: false)
                }
                guard delta.allSatisfy(\.isFinite) else {
                    return Result(pose: initial, inlierRatio: 0, rmse: 0, ok: false)
                }
                var omega = SIMD3<Float>(Float(delta[0]), Float(delta[1]), Float(delta[2]))
                var translation = SIMD3<Float>(Float(delta[3]), Float(delta[4]), Float(delta[5]))
                let angle = simd_length(omega)
                if angle > 0.30 { omega *= 0.30 / angle }
                let shift = simd_length(translation)
                if shift > 0.15 { translation *= 0.15 / shift }
                let increment = expSE3(rotation: omega, translation: translation)
                t = t * increment
                t = Mat4(rotation: orthonormalize(t.rotation3), translation: t.translation3)
                finalLinearization = linearization
                finalLevel = level
                finalGate = activeGate
                if simd_length(omega) < 1e-4 && simd_length(translation) < 1e-4 { break }
            }
        }

        let finalView = model.render(
            cameraToWorld: renderPose, width: finalLevel.width, height: finalLevel.height,
            fx: finalLevel.fx, fy: finalLevel.fy, cx: finalLevel.cx, cy: finalLevel.cy)
        let finalReference = previous.flatMap { $0.count > 2 ? $0[0] : nil }
        let threshold = finalReference.map(strongGradientThreshold) ?? .infinity
        finalLinearization = linearize(
            current: current[0], previous: finalReference, previousPose: previousPose,
            gradientThreshold: threshold, view: finalView, renderPose: renderPose,
            pose: t, gate: finalGate,
            exposureGain: exposure.gain, exposureOffset: exposure.offset)

        let ratio = Float(finalLinearization.inliers) / Float(max(finalLinearization.used, 1))
        let rmse = Float(
            (finalLinearization.squaredResidual / Double(max(finalLinearization.inliers, 1)))
                .squareRoot())
        let hessianScale = 1 / Double(max(finalLinearization.used, 1))
        let eigenvalues = symmetricEigenvalues6(finalLinearization.h.map { $0 * hessianScale })
        let smallest = Float(eigenvalues.first ?? 0)
        let largest = Float(eigenvalues.last ?? 0)
        let conditionRatio = largest > 0 ? smallest / largest : 0
        let covariance = inverseSymmetric6(finalLinearization.h)
        let correction = logSE3(simd_inverse(initial) * t)
        let translationError = Float(
            (correction[3] * correction[3] + correction[4] * correction[4]
                + correction[5] * correction[5]).squareRoot())
        let rotationError = Float(
            (correction[0] * correction[0] + correction[1] * correction[1]
                + correction[2] * correction[2]).squareRoot())
        let finite = translationError.isFinite && rotationError.isFinite && rmse.isFinite
        // A weak Hessian direction blocks fusion, not pose display: planar
        // scenes can still yield a useful constrained update. Keep pose
        // acceptance compatible with the legacy 20% inlier threshold.
        let bounded = translationError < max(0.25, 3 * gate) && rotationError < 0.5
        let ok =
            finite && bounded && finalLinearization.inliers >= 100
            && ratio > 0.2 && rmse < 0.03
        // Use the fitted eigenvalues/covariance as diagnostics until a stable
        // sensor-specific degeneracy floor is calibrated on replay data. The
        // previous guessed floor and covariance-invertibility check rejected
        // many otherwise usable scans.
        let fusionAllowed =
            ok && ratio > 0.35 && rmse < 0.02
            && translationError <= max(0.05, 3 * gate)
            && rotationError <= max(0.03, 3 * gate / 1.5)
        return Result(
            pose: ok ? t : initial, inlierRatio: ratio, rmse: rmse, ok: ok,
            fusionAllowed: fusionAllowed, smallestEigenvalue: smallest,
            predictionTranslationError: translationError,
            predictionRotationError: rotationError, hessianConditionRatio: conditionRatio,
            covariance: covariance)
    }

    static func integrationSamples(
        from level: RGBDPyramidLevel, stride: Int = 2
    ) -> (points: [SIMD3<Float>], normals: [SIMD3<Float>]) {
        var points: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        points.reserveCapacity(level.width * level.height / (stride * stride))
        normals.reserveCapacity(points.capacity)
        for row in Swift.stride(from: 1, to: level.height - 1, by: stride) {
            for column in Swift.stride(from: 1, to: level.width - 1, by: stride) {
                let i = row * level.width + column
                let n = level.normals[i]
                guard level.depthMeters[i].isFinite, simd_length_squared(n) > 0.5 else { continue }
                points.append(level.vertices[i])
                normals.append(n)
            }
        }
        return (points, normals)
    }

    /// Fast coarse-level overlap score for trying stored camera poses after loss.
    static func projectiveScore(
        current: RGBDPyramidLevel, model: TrackModel, candidate: Mat4
    ) -> Float {
        let view = model.render(
            cameraToWorld: candidate, width: current.width, height: current.height,
            fx: current.fx, fy: current.fy, cx: current.cx, cy: current.cy)
        var tested = 0
        var matches = 0
        for row in Swift.stride(from: 1, to: current.height - 1, by: 2) {
            for column in Swift.stride(from: 1, to: current.width - 1, by: 2) {
                let i = row * current.width + column
                guard current.depthMeters[i].isFinite,
                    simd_length_squared(current.normals[i]) > 0.5
                else { continue }
                tested += 1
                let p = current.vertices[i]
                let x = Int((current.fx * p.x / p.z + current.cx).rounded())
                let y = Int((current.fy * p.y / p.z + current.cy).rounded())
                guard x >= 0, x < current.width, y >= 0, y < current.height else { continue }
                let j = y * current.width + x
                guard view.depth[j].isFinite, abs(view.depth[j] - p.z) < 0.15,
                    simd_dot(current.normals[i], view.normals[j]) > 0.7
                else { continue }
                matches += 1
            }
        }
        return Float(matches) / Float(max(tested, 1))
    }

    private static func linearize(
        current: RGBDPyramidLevel, previous: RGBDPyramidLevel?, previousPose: Mat4,
        gradientThreshold: Float, view: ModelView, renderPose: Mat4, pose: Mat4,
        gate: Float, exposureGain: Float, exposureOffset: Float
    ) -> Linearization {
        var out = Linearization()
        let worldToRender = simd_inverse(renderPose)
        let renderToWorld = renderPose.rotation3
        let previousWorldToCamera = simd_inverse(previousPose)
        let worldToCurrent = simd_inverse(pose)
        let poseRotation = pose.rotation3
        var jacobian = [Double](repeating: 0, count: 6)
        let geometryHuber: Double = 0.01
        let photoHuber: Double = 0.05
        let photoWeight: Double = 0.01
        let normalCosine: Float = 0.8660254
        let axes = [SIMD3<Float>(1, 0, 0), SIMD3<Float>(0, 1, 0), SIMD3<Float>(0, 0, 1)]

        for i in current.depthMeters.indices where current.depthMeters[i].isFinite {
            let p = current.vertices[i]
            let worldPoint = pose.apply(p)
            let renderPoint = worldToRender.apply(worldPoint)
            guard renderPoint.z > 0.1 else { continue }
            let u = Int((current.fx * renderPoint.x / renderPoint.z + current.cx).rounded())
            let v = Int((current.fy * renderPoint.y / renderPoint.z + current.cy).rounded())
            let sourceNormal = current.normals[i]
            if simd_length_squared(sourceNormal) > 0.5 {
                out.used += 1
                if u >= 0, u < current.width, v >= 0, v < current.height {
                    let targetIndex = v * current.width + u
                    let targetDepth = view.depth[targetIndex]
                    if targetDepth.isFinite {
                        let targetNormalWorld = renderToWorld * view.normals[targetIndex]
                        let targetPointWorld = renderPose.apply(view.vertices[targetIndex])
                        let targetPointCurrent = worldToCurrent.apply(targetPointWorld)
                        let targetNormalCurrent = simd_transpose(poseRotation) * targetNormalWorld
                        let difference = p - targetPointCurrent
                        if simd_length_squared(difference) <= gate * gate,
                            simd_dot(sourceNormal, targetNormalCurrent) >= normalCosine
                        {
                            let residual = Double(simd_dot(targetNormalCurrent, difference))
                            let rotationJacobian = simd_cross(p, targetNormalCurrent)
                            jacobian[0] = Double(rotationJacobian.x)
                            jacobian[1] = Double(rotationJacobian.y)
                            jacobian[2] = Double(rotationJacobian.z)
                            jacobian[3] = Double(targetNormalCurrent.x)
                            jacobian[4] = Double(targetNormalCurrent.y)
                            jacobian[5] = Double(targetNormalCurrent.z)
                            accumulate(
                                residual: residual, jacobian: jacobian,
                                huber: geometryHuber, scale: 1, into: &out)
                            out.inliers += 1
                            out.squaredResidual += residual * residual
                        }
                    }
                }
            }

            guard let previous, gradientThreshold.isFinite else { continue }
            let previousPoint = previousWorldToCamera.apply(worldPoint)
            guard previousPoint.z > 0.1 else { continue }
            let x = previous.fx * previousPoint.x / previousPoint.z + previous.cx
            let y = previous.fy * previousPoint.y / previousPoint.z + previous.cy
            guard x >= 0, y >= 0, x < Float(previous.width - 1), y < Float(previous.height - 1),
                let previousDepth = bilinear(
                    previous.depthMeters, width: previous.width, x: x, y: y),
                let referenceIntensity = bilinear(
                    previous.intensity, width: previous.width, x: x, y: y),
                let gx = bilinear(previous.gradientX, width: previous.width, x: x, y: y),
                let gy = bilinear(previous.gradientY, width: previous.width, x: x, y: y),
                abs(previousDepth - previousPoint.z) <= max(0.03, gate),
                hypot(gx, gy) >= gradientThreshold
            else { continue }
            let residual = Double(
                current.intensity[i] - (exposureGain * referenceIntensity + exposureOffset))
            let iz = 1 / previousPoint.z
            let du = SIMD3<Float>(
                previous.fx * iz, 0,
                -previous.fx * previousPoint.x * iz * iz)
            let dv = SIMD3<Float>(
                0, previous.fy * iz,
                -previous.fy * previousPoint.y * iz * iz)
            for column in 0..<6 {
                let deltaWorld: SIMD3<Float>
                if column < 3 {
                    deltaWorld = poseRotation * simd_cross(axes[column], p)
                } else {
                    deltaWorld = poseRotation * axes[column - 3]
                }
                let deltaPrevious = previousWorldToCamera.rotation3 * deltaWorld
                jacobian[column] = -Double(
                    exposureGain
                        * (gx * simd_dot(du, deltaPrevious)
                            + gy * simd_dot(dv, deltaPrevious)))
            }
            accumulate(
                residual: residual, jacobian: jacobian,
                huber: photoHuber, scale: photoWeight, into: &out)
        }
        for row in 0..<6 {
            for column in 0..<row { out.h[row * 6 + column] = out.h[column * 6 + row] }
        }
        return out
    }

    private static func accumulate(
        residual: Double, jacobian: [Double], huber: Double, scale: Double,
        into out: inout Linearization
    ) {
        let magnitude = abs(residual)
        let weight = scale * (magnitude <= huber ? 1 : huber / magnitude)
        for row in 0..<6 {
            let jr = jacobian[row]
            out.g[row] += weight * jr * residual
            for column in row..<6 {
                out.h[row * 6 + column] += weight * jr * jacobian[column]
            }
        }
    }

    private static func strongGradientThreshold(_ level: RGBDPyramidLevel) -> Float {
        var magnitudes: [Float] = []
        for i in level.depthMeters.indices where level.depthMeters[i].isFinite {
            magnitudes.append(hypot(level.gradientX[i], level.gradientY[i]))
        }
        guard !magnitudes.isEmpty else { return .infinity }
        magnitudes.sort()
        return magnitudes[Int(Double(magnitudes.count - 1) * 0.70)]
    }

    /// Estimate a robustly bounded affine exposure correction (current ≈
    /// gain × reference + offset) from coarse projected RGB-D overlap.
    private static func estimateExposure(
        current: RGBDPyramidLevel, previous: RGBDPyramidLevel,
        previousPose: Mat4, pose: Mat4
    ) -> (gain: Float, offset: Float) {
        let previousWorldToCamera = simd_inverse(previousPose)
        var count = 0.0
        var sumX = 0.0
        var sumY = 0.0
        var sumXX = 0.0
        var sumXY = 0.0
        for row in Swift.stride(from: 2, to: current.height - 2, by: 8) {
            for column in Swift.stride(from: 2, to: current.width - 2, by: 8) {
                let i = row * current.width + column
                guard current.depthMeters[i].isFinite else { continue }
                let p = previousWorldToCamera.apply(pose.apply(current.vertices[i]))
                guard p.z > 0.1 else { continue }
                let x = previous.fx * p.x / p.z + previous.cx
                let y = previous.fy * p.y / p.z + previous.cy
                guard x >= 0, y >= 0, x < Float(previous.width - 1),
                    y < Float(previous.height - 1),
                    let reference = bilinear(previous.intensity, width: previous.width, x: x, y: y)
                else { continue }
                let target = Double(current.intensity[i])
                let source = Double(reference)
                count += 1
                sumX += source
                sumY += target
                sumXX += source * source
                sumXY += source * target
            }
        }
        let denominator = count * sumXX - sumX * sumX
        guard count >= 32, denominator > 1e-8 else { return (1, 0) }
        let gain = max(0.5, min(2, (count * sumXY - sumX * sumY) / denominator))
        let offset = max(-0.25, min(0.25, (sumY - gain * sumX) / count))
        return (Float(gain), Float(offset))
    }

    private static func rotationPrealign(
        current: RGBDPyramidLevel, previous: RGBDPyramidLevel,
        previousPose: Mat4, pose initialPose: Mat4,
        gain: Float, offset: Float
    ) -> Mat4 {
        let previousWorldToCamera = simd_inverse(previousPose)
        let gradientThreshold = strongGradientThreshold(previous)
        guard gradientThreshold.isFinite else { return initialPose }
        var pose = initialPose
        let axes = [SIMD3<Float>(1, 0, 0), SIMD3<Float>(0, 1, 0), SIMD3<Float>(0, 0, 1)]
        for _ in 0..<4 {
            var h = [Double](repeating: 0, count: 9)
            var g = [Double](repeating: 0, count: 3)
            var samples = 0
            for row in Swift.stride(from: 2, to: current.height - 2, by: 2) {
                for column in Swift.stride(from: 2, to: current.width - 2, by: 2) {
                    let i = row * current.width + column
                    guard current.depthMeters[i].isFinite else { continue }
                    let p = current.vertices[i]
                    let previousPoint = previousWorldToCamera.apply(pose.apply(p))
                    guard previousPoint.z > 0.1 else { continue }
                    let x = previous.fx * previousPoint.x / previousPoint.z + previous.cx
                    let y = previous.fy * previousPoint.y / previousPoint.z + previous.cy
                    guard x >= 0, y >= 0, x < Float(previous.width - 1),
                        y < Float(previous.height - 1),
                        let previousDepth = bilinear(
                            previous.depthMeters, width: previous.width, x: x, y: y),
                        abs(previousDepth - previousPoint.z) <= 0.10,
                        let reference = bilinear(
                            previous.intensity, width: previous.width, x: x, y: y),
                        let gx = bilinear(previous.gradientX, width: previous.width, x: x, y: y),
                        let gy = bilinear(previous.gradientY, width: previous.width, x: x, y: y),
                        hypot(gx, gy) >= gradientThreshold
                    else { continue }

                    let iz = 1 / previousPoint.z
                    let du = SIMD3<Float>(
                        previous.fx * iz, 0,
                        -previous.fx * previousPoint.x * iz * iz)
                    let dv = SIMD3<Float>(
                        0, previous.fy * iz,
                        -previous.fy * previousPoint.y * iz * iz)
                    var jacobian = [Double](repeating: 0, count: 3)
                    for j in 0..<3 {
                        let deltaWorld = pose.rotation3 * simd_cross(axes[j], p)
                        let deltaPrevious = previousWorldToCamera.rotation3 * deltaWorld
                        jacobian[j] = -Double(
                            gain
                                * (gx * simd_dot(du, deltaPrevious)
                                    + gy * simd_dot(dv, deltaPrevious)))
                    }
                    let residual = Double(current.intensity[i] - (gain * reference + offset))
                    let weight = abs(residual) <= 0.05 ? 1.0 : 0.05 / abs(residual)
                    for a in 0..<3 {
                        g[a] += weight * jacobian[a] * residual
                        for b in a..<3 { h[a * 3 + b] += weight * jacobian[a] * jacobian[b] }
                    }
                    samples += 1
                }
            }
            guard samples >= 50 else { break }
            for row in 0..<3 {
                for column in 0..<row { h[row * 3 + column] = h[column * 3 + row] }
                h[row * 3 + row] += 1e-6
            }
            guard let delta = solve3(h, g.map { -$0 }), delta.allSatisfy(\.isFinite) else { break }
            var omega = SIMD3<Float>(Float(delta[0]), Float(delta[1]), Float(delta[2]))
            let angle = simd_length(omega)
            if angle > 0.15 { omega *= 0.15 / angle }
            pose = pose * expSE3(rotation: omega, translation: .zero)
            pose = Mat4(rotation: orthonormalize(pose.rotation3), translation: pose.translation3)
            if simd_length(omega) < 1e-4 { break }
        }
        return pose
    }

    private static func solve3(_ matrix: [Double], _ rhs: [Double]) -> [Double]? {
        guard matrix.count == 9, rhs.count == 3 else { return nil }
        var a = matrix
        var b = rhs
        for column in 0..<3 {
            var pivot = column
            for row in (column + 1)..<3 where abs(a[row * 3 + column]) > abs(a[pivot * 3 + column])
            {
                pivot = row
            }
            guard abs(a[pivot * 3 + column]) > 1e-12 else { return nil }
            if pivot != column {
                for j in column..<3 { a.swapAt(column * 3 + j, pivot * 3 + j) }
                b.swapAt(column, pivot)
            }
            for row in (column + 1)..<3 {
                let factor = a[row * 3 + column] / a[column * 3 + column]
                for j in column..<3 { a[row * 3 + j] -= factor * a[column * 3 + j] }
                b[row] -= factor * b[column]
            }
        }
        var x = [Double](repeating: 0, count: 3)
        for row in stride(from: 2, through: 0, by: -1) {
            var value = b[row]
            for column in (row + 1)..<3 { value -= a[row * 3 + column] * x[column] }
            x[row] = value / a[row * 3 + row]
        }
        return x
    }

    private static func bilinear(
        _ image: [Float], width: Int, x: Float, y: Float
    ) -> Float? {
        let x0 = Int(x)
        let y0 = Int(y)
        let dx = x - Float(x0)
        let dy = y - Float(y0)
        let i = y0 * width + x0
        let a = image[i]
        let b = image[i + 1]
        let c = image[i + width]
        let d = image[i + width + 1]
        guard a.isFinite, b.isFinite, c.isFinite, d.isFinite else { return nil }
        return (a * (1 - dx) + b * dx) * (1 - dy)
            + (c * (1 - dx) + d * dx) * dy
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

private struct RelocalizationKeyframe {
    var id: Int
    var pose: Mat4
    var coarse: RGBDPyramidLevel
    var depth: FeatureDepthView
    var features: XFeatFeatures?
}

private struct FeatureProbeFrame {
    var pyramid: [RGBDPyramidLevel]
    var depth: FeatureDepthView
}

private struct FlowProbeFrame {
    var pyramid: [RGBDPyramidLevel]
    var previousDepth: FeatureDepthView
    var currentDepth: FeatureDepthView
    var previousPose: Mat4
}

final class MappingPipeline: @unchecked Sendable {
    struct Stats {
        var fps: Double = 0
        var processMs: Double = 0
        var inlierRatio: Float = 0
        var residualRMS: Float = 0
        var minimumEigenvalue: Float = 0
        var hessianConditionRatio: Float = 0
        var fusionAllowed = false
        var poseCovariance: [Double]?
        var sequence: UInt32 = 0
        var droppedFrames: UInt64 = 0
        var recordingDrops: UInt64 = 0
        var mapPoints = 0
        var tsdfBlocks = 0
        var tsdfSurfacePoints = 0
        var tsdfBlockOverflows: UInt64 = 0
        var ghostFilterEnabled = true
        var dynamicPixels = 0
        var visualInliers = 0
        var visualAssist = "off"
        var modelVoxels = 0
        var state = "starting…"
    }

    let source: FrameSource
    let map: DisplayMap
    let trajectory: TrajectoryBuffer
    let recorder: RGBDRecorder?
    let tsdf: MetalTSDF?
    let xfeatWorker: XFeatWorker?
    let visionFlowWorker: VisionFlowWorker?
    private let model = TrackModel(voxel: 0.025)

    private let lock = NSLock()
    private var snap = LiveSnapshot(
        pose: .identity, live: [], lost: false, stats: Stats(), note: "")
    private var wantReset = false
    private var wantSave = false
    private var ghostFilterEnabledValue = true

    init(
        source: FrameSource, map: DisplayMap, trajectory: TrajectoryBuffer,
        recorder: RGBDRecorder? = nil, tsdf: MetalTSDF? = nil,
        xfeatWorker: XFeatWorker? = nil, visionFlowWorker: VisionFlowWorker? = nil
    ) {
        self.source = source
        self.map = map
        self.trajectory = trajectory
        self.recorder = recorder
        self.tsdf = tsdf
        self.xfeatWorker = xfeatWorker
        self.visionFlowWorker = visionFlowWorker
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

    var ghostFilterEnabled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return ghostFilterEnabledValue
    }

    @discardableResult
    func toggleGhostFilter() -> Bool {
        lock.lock()
        ghostFilterEnabledValue.toggle()
        if ghostFilterEnabledValue { wantReset = true }
        let enabled = ghostFilterEnabledValue
        lock.unlock()
        return enabled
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

    private func appendRelocalizationKeyframe(
        pose: Mat4, pyramid: [RGBDPyramidLevel],
        frame: OrganizedRGBDFrame?, nextID: inout Int,
        worker: XFeatWorker?,
        to keyframes: inout [RelocalizationKeyframe]
    ) {
        guard let coarse = pyramid.last, let full = pyramid.first else { return }
        if let last = keyframes.last {
            let delta = logSE3(simd_inverse(last.pose) * pose)
            let rotation =
                (delta[0] * delta[0] + delta[1] * delta[1]
                + delta[2] * delta[2]).squareRoot()
            let translation =
                (delta[3] * delta[3] + delta[4] * delta[4]
                + delta[5] * delta[5]).squareRoot()
            guard translation >= 0.30 || rotation >= 15 * Double.pi / 180 else { return }
        }
        let id = nextID
        nextID += 1
        keyframes.append(
            RelocalizationKeyframe(
                id: id, pose: pose, coarse: coarse,
                depth: FeatureDepthView(full), features: nil))
        if let frame {
            _ = worker?.submit(
                rgba: frame.rgba, width: frame.width, height: frame.height,
                tag: .keyframe(id))
        }
        if keyframes.count > 24 { keyframes.remove(at: 1) }  // preserve the origin view
    }

    private func run() {
        var pose = Mat4.identity
        var lostFrames = 0
        var lastFrame: UInt64 = 0
        var lastSequence: UInt32?
        var droppedFrames: UInt64 = 0
        var motionFrameOrdinal: UInt64 = 0
        var previousMotionPose: Mat4?
        var previousMotionTime: UInt64?
        var lastMotionTime: UInt64?
        var previousRGBD: [RGBDPyramidLevel]?
        var previousRGBDPose = Mat4.identity
        var relocalizationKeyframes: [RelocalizationKeyframe] = []
        var nextKeyframeID = 0
        var visualFrameID: UInt64 = 0
        var featureProbeFrames: [UInt64: FeatureProbeFrame] = [:]
        var flowProbeFrames: [UInt64: FlowProbeFrame] = [:]
        var previousFlowFrame: OrganizedRGBDFrame?
        var previousFlowDepth: FeatureDepthView?
        var previousFlowPose = Mat4.identity
        var ghostHistory: [GhostDepthReference] = []
        var lastGhostFilterEnabled = true
        var recoveryFramesRemaining = 0
        var predictionSigma: Float = 0.03
        var fps = 0.0
        var lastVisualAssist = "off"
        var lastVisualInliers = 0

        while true {
            lock.lock()
            let doReset = wantReset
            let doSave = wantSave
            let ghostEnabled = ghostFilterEnabledValue
            wantReset = false
            wantSave = false
            lock.unlock()

            if ghostEnabled != lastGhostFilterEnabled {
                ghostHistory.removeAll(keepingCapacity: true)
                lastGhostFilterEnabled = ghostEnabled
            }

            if doReset {
                model.reset()
                map.reset()
                trajectory.reset()
                tsdf?.reset()
                source.restart()
                pose = .identity
                lostFrames = 0
                lastSequence = nil
                droppedFrames = 0
                motionFrameOrdinal = 0
                previousMotionPose = nil
                previousMotionTime = nil
                lastMotionTime = nil
                previousRGBD = nil
                previousRGBDPose = .identity
                relocalizationKeyframes.removeAll(keepingCapacity: true)
                featureProbeFrames.removeAll(keepingCapacity: true)
                flowProbeFrames.removeAll(keepingCapacity: true)
                previousFlowFrame = nil
                previousFlowDepth = nil
                previousFlowPose = .identity
                ghostHistory.removeAll(keepingCapacity: true)
                recoveryFramesRemaining = 0
                predictionSigma = 0.03
                lastVisualAssist = "off"
                lastVisualInliers = 0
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
            if let organized = frame.organized { recorder?.enqueue(organized) }
            if lastFrame != 0 {
                let dt = Double(t0 - lastFrame) / 1e9
                if dt > 0 { fps = fps == 0 ? 1 / dt : fps * 0.9 + 0.1 / dt }
            }
            lastFrame = t0

            let proc = FrameProcessor.process(frame)
            visualFrameID &+= 1
            var visualSeed: Mat4?
            var visualInliers = lastVisualInliers
            var visualAssist = lastVisualAssist

            for completion in xfeatWorker?.takeCompletions() ?? [] {
                switch completion.tag {
                case .keyframe(let id):
                    guard let features = completion.features else { continue }
                    if let index = relocalizationKeyframes.firstIndex(where: { $0.id == id }) {
                        relocalizationKeyframes[index].features = features
                    }
                case .probe(let id):
                    guard let probe = featureProbeFrames.removeValue(forKey: id) else { continue }
                    guard let features = completion.features,
                        lostFrames >= 10,
                        visualFrameID >= id,
                        visualFrameID - id <= 3
                    else { continue }
                    var best: (keyframe: RelocalizationKeyframe, estimate: FeaturePoseEstimate)?
                    for keyframe in relocalizationKeyframes.reversed() {
                        guard let keyframeFeatures = keyframe.features,
                            let estimate = estimateFeaturePose(
                                current: features, currentDepth: probe.depth,
                                reference: keyframeFeatures, referenceDepth: keyframe.depth)
                        else { continue }
                        if best == nil || estimate.inliers > best!.estimate.inliers {
                            best = (keyframe, estimate)
                        }
                    }
                    if let best {
                        let recoveredPose =
                            best.keyframe.pose
                            * best.estimate.currentCameraToReferenceCamera
                        if visualSeed == nil || best.estimate.inliers > visualInliers {
                            visualSeed = recoveredPose
                            visualInliers = best.estimate.inliers
                            visualAssist = "XFeat"
                            pose = recoveredPose
                            previousRGBD = probe.pyramid
                            previousRGBDPose = recoveredPose
                            recoveryFramesRemaining = 2
                            lostFrames = 0
                            previousMotionPose = nil
                            previousMotionTime = nil
                            lastMotionTime = nil
                        }
                    }
                }
            }

            for completion in visionFlowWorker?.takeCompletions() ?? [] {
                guard let probe = flowProbeFrames.removeValue(forKey: completion.frameID) else {
                    continue
                }
                guard let samples = completion.samples,
                    visualFrameID >= completion.frameID,
                    visualFrameID - completion.frameID <= 1,
                    let estimate = estimateVisionFlowPose(
                        samples: samples, currentDepth: probe.currentDepth,
                        referenceDepth: probe.previousDepth)
                else { continue }
                let flowPose = probe.previousPose * estimate.currentCameraToReferenceCamera
                if visualSeed == nil || estimate.inliers > visualInliers {
                    visualSeed = flowPose
                    visualInliers = estimate.inliers
                    visualAssist = "Vision flow"
                    pose = flowPose
                    previousRGBD = probe.pyramid
                    previousRGBDPose = flowPose
                    recoveryFramesRemaining = 2
                    lostFrames = 0
                    previousMotionPose = nil
                    previousMotionTime = nil
                    lastMotionTime = nil
                }
            }

            if let organized = frame.organized,
                let full = proc.rgbdPyramid.first,
                let previousFrame = previousFlowFrame,
                let previousDepth = previousFlowDepth,
                let visionFlowWorker,
                visionFlowWorker.submit(
                    previous: previousFrame, current: organized, frameID: visualFrameID)
            {
                flowProbeFrames[visualFrameID] = FlowProbeFrame(
                    pyramid: proc.rgbdPyramid, previousDepth: previousDepth,
                    currentDepth: FeatureDepthView(full), previousPose: previousFlowPose)
            }

            if lostFrames >= 10, let organized = frame.organized,
                let full = proc.rgbdPyramid.first,
                let xfeatWorker,
                xfeatWorker.submit(
                    rgba: organized.rgba, width: organized.width, height: organized.height,
                    tag: .probe(visualFrameID))
            {
                featureProbeFrames[visualFrameID] = FeatureProbeFrame(
                    pyramid: proc.rgbdPyramid, depth: FeatureDepthView(full))
            }

            let sequence = frame.organized?.sequence ?? 0
            if let current = frame.organized?.sequence, let previous = lastSequence {
                let gap = current &- previous &- 1
                if gap < 0x8000_0000 { droppedFrames &+= UInt64(gap) }
            }
            if frame.organized != nil { lastSequence = sequence }

            motionFrameOrdinal &+= 1
            let currentMotionTime =
                frame.organized.map { $0.timestamp }
                ?? motionFrameOrdinal
            var predictedPose = pose
            if let olderPose = previousMotionPose,
                let olderTime = previousMotionTime,
                let lastTimeForPose = lastMotionTime,
                currentMotionTime > lastTimeForPose,
                lastTimeForPose > olderTime
            {
                let delta = simd_inverse(olderPose) * pose
                let intervalRatio =
                    Double(currentMotionTime - lastTimeForPose)
                    / Double(lastTimeForPose - olderTime)
                predictedPose = pose * powerSE3(delta, min(intervalRatio, 3))
            }
            if let visualSeed { predictedPose = visualSeed }
            let adaptiveGate = min(0.15, max(0.025, 3 * predictionSigma))
            let poseBeforeFrame = pose
            let organizedSamples = proc.rgbdPyramid.first.map { _ in
                (points: proc.trackPoints, normals: proc.trackNormals)
            }
            let usableCount = organizedSamples?.points.count ?? proc.trackPoints.count
            var state = "tracking"
            var lost = false
            var inlier: Float = 1
            var residualRMS: Float = 0
            var minimumEigenvalue: Float = 0
            var hessianConditionRatio: Float = 0
            var poseCovariance: [Double]?
            var fusionAllowed = false
            var poseEstimateValid = false
            var didRelocalizeCurrentFrame = false

            if usableCount < 150 {
                lostFrames += 1
                state = "too few usable points (outside 0.5–4.0 m or featureless?)"
                lost = true
            } else if model.isEmpty {
                if let organizedSamples {
                    model.integrate(
                        points: organizedSamples.points, normals: organizedSamples.normals,
                        pose: pose)
                    previousRGBD = proc.rgbdPyramid
                    previousRGBDPose = pose
                    appendRelocalizationKeyframe(
                        pose: pose, pyramid: proc.rgbdPyramid, frame: frame.organized,
                        nextID: &nextKeyframeID, worker: xfeatWorker,
                        to: &relocalizationKeyframes)
                } else {
                    model.integrate(
                        points: proc.trackPoints, normals: proc.trackNormals, pose: pose)
                }
                fusionAllowed = true
                poseEstimateValid = true
            } else if proc.rgbdPyramid.count >= 3 {
                var r = Tracker.alignProjective(
                    current: proc.rgbdPyramid, previous: previousRGBD,
                    previousPose: previousRGBDPose, model: model,
                    initial: predictedPose, gate: adaptiveGate)
                if !r.ok {
                    let stableRetry = Tracker.alignProjective(
                        current: proc.rgbdPyramid, previous: previousRGBD,
                        previousPose: previousRGBDPose, model: model,
                        initial: pose, gate: 0.15)
                    if stableRetry.ok { r = stableRetry }
                }
                if !r.ok, lostFrames >= 2, lostFrames % 4 == 2,
                    let coarse = proc.rgbdPyramid.last
                {
                    let ranked = relocalizationKeyframes.map { keyframe in
                        (
                            keyframe,
                            Tracker.projectiveScore(
                                current: coarse, model: model, candidate: keyframe.pose)
                        )
                    }.sorted { $0.1 > $1.1 }
                    for (keyframe, score) in ranked.prefix(2) where score >= 0.05 {
                        let candidate = Tracker.alignProjective(
                            current: proc.rgbdPyramid, previous: [keyframe.coarse],
                            previousPose: keyframe.pose, model: model,
                            initial: keyframe.pose, gate: 0.15)
                        if candidate.ok {
                            r = candidate
                            didRelocalizeCurrentFrame = true
                            break
                        }
                    }
                }
                var usedVoxelFallback = false
                if !r.ok {
                    let fallback = Tracker.align(
                        points: proc.trackPoints, normals: proc.trackNormals,
                        model: model, initial: pose, maxPoints: 2500)
                    if fallback.ok {
                        let relative = simd_inverse(pose) * fallback.pose
                        let correction = logSE3(relative)
                        let translation = Float(
                            (correction[3] * correction[3] + correction[4] * correction[4]
                                + correction[5] * correction[5]).squareRoot())
                        r = Tracker.Result(
                            pose: fallback.pose, inlierRatio: fallback.inlierRatio,
                            rmse: fallback.rmse, ok: true,
                            fusionAllowed: fallback.inlierRatio > 0.5
                                && fallback.rmse < 0.015 && translation < 0.10)
                        usedVoxelFallback = true
                    }
                }
                inlier = r.inlierRatio
                residualRMS = r.rmse
                minimumEigenvalue = r.smallestEigenvalue
                hessianConditionRatio = r.hessianConditionRatio
                poseCovariance = r.covariance
                if r.ok {
                    pose = r.pose
                    poseEstimateValid = true
                    if didRelocalizeCurrentFrame {
                        recoveryFramesRemaining = 2
                    } else if recoveryFramesRemaining > 0 {
                        recoveryFramesRemaining -= 1
                    }
                    fusionAllowed = r.fusionAllowed && recoveryFramesRemaining == 0
                    lostFrames = 0
                    if fusionAllowed {
                        if let organizedSamples {
                            model.integrate(
                                points: organizedSamples.points, normals: organizedSamples.normals,
                                pose: pose)
                        }
                    } else {
                        state =
                            didRelocalizeCurrentFrame
                            ? "relocalized; display saved, model validation 1/3"
                            : (recoveryFramesRemaining > 0
                                ? "display saved; model validation \(3 - recoveryFramesRemaining)/3"
                                : (usedVoxelFallback
                                    ? "voxel fallback; display saved, model gated"
                                    : "display saved; model fusion gated"))
                    }
                    previousRGBD = proc.rgbdPyramid
                    previousRGBDPose = pose
                    if !didRelocalizeCurrentFrame {
                        predictionSigma = min(
                            0.10,
                            max(
                                0.005,
                                0.9 * predictionSigma
                                    + 0.1 * r.predictionTranslationError))
                    }
                    if fusionAllowed {
                        appendRelocalizationKeyframe(
                            pose: pose, pyramid: proc.rgbdPyramid, frame: frame.organized,
                            nextID: &nextKeyframeID, worker: xfeatWorker,
                            to: &relocalizationKeyframes)
                    }
                } else {
                    lostFrames += 1
                    lost = true
                    state =
                        lostFrames > 15
                        ? "LOST - searching mapped keyframes; point back at a mapped area"
                        : "tracking weak…"
                }
            } else {
                let r = Tracker.align(
                    points: proc.trackPoints, normals: proc.trackNormals,
                    model: model, initial: predictedPose)
                inlier = r.inlierRatio
                if r.ok {
                    pose = r.pose
                    poseEstimateValid = true
                    fusionAllowed = true
                    model.integrate(
                        points: proc.trackPoints, normals: proc.trackNormals, pose: pose)
                    lostFrames = 0
                } else {
                    lostFrames += 1
                    lost = true
                    state =
                        lostFrames > 15
                        ? "LOST - searching mapped keyframes; point back at a mapped area"
                        : "tracking weak…"
                }
            }

            if poseEstimateValid {
                if didRelocalizeCurrentFrame {
                    previousMotionPose = nil
                    previousMotionTime = nil
                    lastMotionTime = currentMotionTime
                } else {
                    previousMotionPose = poseBeforeFrame
                    previousMotionTime = lastMotionTime
                    lastMotionTime = currentMotionTime
                }
                if let organized = frame.organized, let full = proc.rgbdPyramid.first {
                    previousFlowFrame = organized
                    previousFlowDepth = FeatureDepthView(full)
                    previousFlowPose = pose
                }
            }

            var ghostKeepMask: [Bool]?
            var dynamicPixelCount = 0
            var ghostWarmup = false
            if ghostEnabled, !lost, poseEstimateValid,
                let finest = proc.rgbdPyramid.first
            {
                if ghostHistory.count >= 8, let reference = ghostHistory.first {
                    let result = staticSceneMask(
                        current: FeatureDepthView(finest), currentPose: pose,
                        reference: reference)
                    ghostKeepMask = result.keep
                    dynamicPixelCount = result.rejected
                } else {
                    ghostWarmup = true
                }
            }

            if !lost, fusionAllowed, let tsdf, let organized = frame.organized,
                let finest = proc.rgbdPyramid.first
            {
                if ghostWarmup {
                    state = "ghost filter warming up \(ghostHistory.count)/8"
                } else {
                    var fusionDepth = finest.depthMeters
                    if let ghostKeepMask {
                        for index in fusionDepth.indices where !ghostKeepMask[index] {
                            fusionDepth[index] = .nan
                        }
                    }
                    if !tsdf.integrate(
                        depth: fusionDepth, rgba: organized.rgba,
                        width: finest.width, height: finest.height,
                        intrinsics: organized.intrinsics, cameraToWorld: pose)
                    {
                        state = "tracking; TSDF GPU update failed"
                    }
                }
            }

            var displayPoints = proc.live
            if ghostEnabled, let ghostKeepMask {
                displayPoints = []
                displayPoints.reserveCapacity(proc.live.count)
                for (vertex, pixelIndex) in zip(proc.live, proc.livePixelIndices) {
                    if ghostKeepMask[pixelIndex] { displayPoints.append(vertex) }
                }
            } else if ghostWarmup {
                displayPoints = []
            }
            if !lost && poseEstimateValid {
                map.insert(displayPoints, pose: pose)
            }
            if ghostEnabled, !lost, poseEstimateValid, let finest = proc.rgbdPyramid.first {
                ghostHistory.append(
                    GhostDepthReference(depth: FeatureDepthView(finest), pose: pose))
                if ghostHistory.count > 8 { ghostHistory.removeFirst() }
            }
            if ghostWarmup { state = "ghost filter warming up \(ghostHistory.count)/8" }
            if !lost {
                trajectory.append(pose.translation3)
            }

            let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
            lastVisualAssist = visualAssist
            lastVisualInliers = visualInliers
            lock.lock()
            snap.pose = pose
            snap.live = proc.live
            snap.lost = lost
            snap.stats = Stats(
                fps: fps, processMs: ms, inlierRatio: inlier,
                residualRMS: residualRMS, minimumEigenvalue: minimumEigenvalue,
                hessianConditionRatio: hessianConditionRatio,
                fusionAllowed: fusionAllowed, poseCovariance: poseCovariance,
                sequence: sequence, droppedFrames: droppedFrames,
                recordingDrops: recorder?.droppedFrames ?? 0,
                mapPoints: map.publishedCount,
                tsdfBlocks: tsdf?.blockCount ?? 0,
                tsdfSurfacePoints: tsdf?.surfacePointCount ?? 0,
                tsdfBlockOverflows: tsdf?.droppedBlockCount ?? 0,
                ghostFilterEnabled: ghostEnabled, dynamicPixels: dynamicPixelCount,
                visualInliers: visualInliers, visualAssist: visualAssist,
                modelVoxels: model.count, state: state)
            lock.unlock()
        }
    }

    private func saveMap() {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss"
        let directory = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        let baseName = "live_map_\(f.string(from: Date()))"
        let msg: String
        do {
            if let tsdf {
                let vertices = tsdf.copyMeshVertices()
                if !vertices.isEmpty {
                    try MeshExporter.write(
                        vertices: vertices,
                        objURL: directory.appendingPathComponent("\(baseName).obj"),
                        materialURL: directory.appendingPathComponent("\(baseName).mtl"),
                        textureURL: directory.appendingPathComponent("\(baseName)_texture.png"))
                    msg = "saved \(baseName).obj + texture atlas"
                } else if tsdf.surfacePointCount > 0 {
                    try tsdf.saveSurface(to: directory.appendingPathComponent("\(baseName).ply"))
                    msg = "saved \(baseName).ply"
                } else {
                    try map.save(to: directory.appendingPathComponent("\(baseName).ply"))
                    msg = "saved \(baseName).ply"
                }
            } else {
                try map.save(to: directory.appendingPathComponent("\(baseName).ply"))
                msg = "saved \(baseName).ply"
            }
        } catch {
            msg = "save failed: \(error.localizedDescription)"
        }
        print(msg)
        lock.lock()
        snap.note = msg
        lock.unlock()
    }
}
