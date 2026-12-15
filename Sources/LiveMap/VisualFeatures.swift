import CoreML
import Foundation
import simd

struct XFeatFeatures: Sendable {
    var keypoints: [SIMD2<Float>]
    var scores: [Float]
    /// Row-major [keypoint, 64], L2-normalized per descriptor.
    var descriptors: [Float]

    var count: Int { keypoints.count }
}

enum XFeatTaskTag: Sendable, Hashable {
    case keyframe(Int)
    case probe(UInt64)
}

struct XFeatCompletion: Sendable {
    var tag: XFeatTaskTag
    var features: XFeatFeatures?
    var error: String?
}

/// Serial Core ML inference worker for a fixed-shape XFeat dense-map model.
/// The model is optional because the converted Core ML artifact is supplied by the user.
final class XFeatWorker: @unchecked Sendable {
    static let inputWidth = 512
    static let inputHeight = 416
    static let descriptorDimensions = 64
    static let maxKeypoints = 512

    private let model: MLModel
    private let queue = DispatchQueue(label: "LiveMap.XFeat", qos: .userInitiated)
    private let lock = NSLock()
    private var busy = false
    private var completions: [XFeatCompletion] = []

    init(modelURL: URL) throws {
        let compiledURL: URL
        if modelURL.pathExtension == "mlmodelc" {
            compiledURL = modelURL
        } else {
            compiledURL = try MLModel.compileModel(at: modelURL)
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        model = try MLModel(contentsOf: compiledURL, configuration: configuration)
        let inputs = model.modelDescription.inputDescriptionsByName
        let outputs = model.modelDescription.outputDescriptionsByName
        guard inputs["image"]?.type == .multiArray,
            outputs["features"]?.type == .multiArray,
            outputs["keypoint_logits"]?.type == .multiArray,
            outputs["reliability"]?.type == .multiArray
        else {
            throw XFeatError(
                description:
                    "XFeat model must expose image, features, keypoint_logits, and reliability multi-arrays"
            )
        }
    }

    /// Accept at most one outstanding inference. Callers drop work rather than
    /// accumulating latency in the tracking loop.
    @discardableResult
    func submit(rgba: [UInt8], width: Int, height: Int, tag: XFeatTaskTag) -> Bool {
        guard width > 0, height > 0, rgba.count == width * height * 4 else { return false }
        lock.lock()
        guard !busy else {
            lock.unlock()
            return false
        }
        busy = true
        lock.unlock()

        queue.async { [self] in
            let result: XFeatCompletion
            do {
                result = XFeatCompletion(
                    tag: tag,
                    features: try extract(rgba: rgba, width: width, height: height),
                    error: nil)
            } catch {
                result = XFeatCompletion(tag: tag, features: nil, error: error.localizedDescription)
            }
            lock.lock()
            completions.append(result)
            busy = false
            lock.unlock()
        }
        return true
    }

    func takeCompletions() -> [XFeatCompletion] {
        lock.lock()
        defer { lock.unlock() }
        let result = completions
        completions.removeAll(keepingCapacity: true)
        return result
    }

    private func extract(rgba: [UInt8], width: Int, height: Int) throws -> XFeatFeatures {
        let input = try MLMultiArray(
            shape: [1, 1, NSNumber(value: Self.inputHeight), NSNumber(value: Self.inputWidth)],
            dataType: .float32)
        let inputFloats = input.dataPointer.bindMemory(
            to: Float.self, capacity: Self.inputWidth * Self.inputHeight)
        // XFeat expects grayscale in [0, 1]. Resize to its static, stride-32 shape.
        for y in 0..<Self.inputHeight {
            let sy = (Float(y) + 0.5) * Float(height) / Float(Self.inputHeight) - 0.5
            let y0 = max(0, min(height - 1, Int(floor(sy))))
            let y1 = min(height - 1, y0 + 1)
            let fy = max(0, sy - Float(y0))
            for x in 0..<Self.inputWidth {
                let sx = (Float(x) + 0.5) * Float(width) / Float(Self.inputWidth) - 0.5
                let x0 = max(0, min(width - 1, Int(floor(sx))))
                let x1 = min(width - 1, x0 + 1)
                let fx = max(0, sx - Float(x0))
                let a = luminance(rgba, width: width, x: x0, y: y0)
                let b = luminance(rgba, width: width, x: x1, y: y0)
                let c = luminance(rgba, width: width, x: x0, y: y1)
                let d = luminance(rgba, width: width, x: x1, y: y1)
                let top = a * (1 - fx) + b * fx
                let bottom = c * (1 - fx) + d * fx
                inputFloats[y * Self.inputWidth + x] = (top * (1 - fy) + bottom * fy) / 255
            }
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(multiArray: input)
        ])
        let prediction = try model.prediction(from: provider)
        guard let dense = prediction.featureValue(for: "features")?.multiArrayValue,
            let logits = prediction.featureValue(for: "keypoint_logits")?.multiArrayValue,
            let reliability = prediction.featureValue(for: "reliability")?.multiArrayValue
        else { throw XFeatError(description: "XFeat model omitted a required output") }

        let coarseWidth = Self.inputWidth / 8
        let coarseHeight = Self.inputHeight / 8
        try validate(
            dense, shape: [1, Self.descriptorDimensions, coarseHeight, coarseWidth],
            name: "features")
        try validate(logits, shape: [1, 65, coarseHeight, coarseWidth], name: "keypoint_logits")
        try validate(reliability, shape: [1, 1, coarseHeight, coarseWidth], name: "reliability")

        var keypointHeatmap = [Float](repeating: 0, count: Self.inputWidth * Self.inputHeight)
        for cy in 0..<coarseHeight {
            for cx in 0..<coarseWidth {
                var maximum = -Float.infinity
                for channel in 0..<65 {
                    maximum = max(maximum, value(logits, [0, channel, cy, cx]))
                }
                var denominator: Float = 0
                for channel in 0..<65 {
                    denominator += exp(value(logits, [0, channel, cy, cx]) - maximum)
                }
                guard denominator.isFinite, denominator > 0 else { continue }
                for subY in 0..<8 {
                    for subX in 0..<8 {
                        let channel = subY * 8 + subX
                        let probability =
                            exp(value(logits, [0, channel, cy, cx]) - maximum) / denominator
                        keypointHeatmap[(cy * 8 + subY) * Self.inputWidth + cx * 8 + subX] =
                            probability
                    }
                }
            }
        }

        var candidates: [(point: SIMD2<Float>, score: Float)] = []
        candidates.reserveCapacity(2048)
        for y in 2..<(Self.inputHeight - 2) {
            for x in 2..<(Self.inputWidth - 2) {
                let index = y * Self.inputWidth + x
                let probability = keypointHeatmap[index]
                guard probability > 0.05 else { continue }
                var isMaximum = true
                for dy in -2...2 where isMaximum {
                    for dx in -2...2 where dx != 0 || dy != 0 {
                        let neighbourIndex = (y + dy) * Self.inputWidth + x + dx
                        if keypointHeatmap[neighbourIndex] >= probability {
                            isMaximum = false
                            break
                        }
                    }
                }
                guard isMaximum else { continue }
                let reliabilityValue = bilinear(
                    reliability, x: Float(x) / 8, y: Float(y) / 8,
                    width: coarseWidth, height: coarseHeight)
                let score = probability * reliabilityValue
                if score > 0.05 {
                    candidates.append((SIMD2(Float(x), Float(y)), score))
                }
            }
        }
        candidates.sort { $0.score > $1.score }
        if candidates.count > Self.maxKeypoints {
            candidates.removeLast(candidates.count - Self.maxKeypoints)
        }

        let scaleX = Float(width) / Float(Self.inputWidth)
        let scaleY = Float(height) / Float(Self.inputHeight)
        var points: [SIMD2<Float>] = []
        var scores: [Float] = []
        var descriptors: [Float] = []
        points.reserveCapacity(candidates.count)
        scores.reserveCapacity(candidates.count)
        descriptors.reserveCapacity(candidates.count * Self.descriptorDimensions)
        for candidate in candidates {
            let x = candidate.point.x
            let y = candidate.point.y
            var descriptor = [Float](repeating: 0, count: Self.descriptorDimensions)
            var normSquared: Float = 0
            for channel in 0..<Self.descriptorDimensions {
                let component = bilinear(
                    dense, channel: channel, x: x / 8, y: y / 8,
                    width: coarseWidth, height: coarseHeight)
                descriptor[channel] = component
                normSquared += component * component
            }
            guard normSquared.isFinite, normSquared > 1e-12 else { continue }
            let inverseNorm = 1 / sqrt(normSquared)
            descriptors.append(contentsOf: descriptor.map { $0 * inverseNorm })
            points.append(SIMD2(x * scaleX, y * scaleY))
            scores.append(candidate.score)
        }
        return XFeatFeatures(keypoints: points, scores: scores, descriptors: descriptors)
    }

    private func luminance(_ rgba: [UInt8], width: Int, x: Int, y: Int) -> Float {
        let offset = (y * width + x) * 4
        return 0.299 * Float(rgba[offset])
            + 0.587 * Float(rgba[offset + 1])
            + 0.114 * Float(rgba[offset + 2])
    }

    private func validate(_ array: MLMultiArray, shape: [Int], name: String) throws {
        guard array.shape.map(\.intValue) == shape else {
            throw XFeatError(
                description: "XFeat \(name) output shape \(array.shape) does not match \(shape)")
        }
    }

    private func value(_ array: MLMultiArray, _ indices: [Int]) -> Float {
        let offset = zip(indices, array.strides).reduce(0) { $0 + $1.0 * $1.1.intValue }
        switch array.dataType {
        case .float32:
            return array.dataPointer.bindMemory(to: Float.self, capacity: 1)[offset]
        case .float16:
            return Float(array.dataPointer.bindMemory(to: Float16.self, capacity: 1)[offset])
        case .double:
            return Float(array.dataPointer.bindMemory(to: Double.self, capacity: 1)[offset])
        default:
            return Float(truncating: array[indices.map(NSNumber.init(value:))])
        }
    }

    private func bilinear(
        _ array: MLMultiArray, channel: Int? = nil, x: Float, y: Float,
        width: Int, height: Int
    ) -> Float {
        let clampedX = max(0, min(Float(width - 1), x))
        let clampedY = max(0, min(Float(height - 1), y))
        let x0 = Int(clampedX)
        let y0 = Int(clampedY)
        let x1 = min(width - 1, x0 + 1)
        let y1 = min(height - 1, y0 + 1)
        let fx = clampedX - Float(x0)
        let fy = clampedY - Float(y0)
        func sample(_ px: Int, _ py: Int) -> Float {
            if let channel { return value(array, [0, channel, py, px]) }
            return value(array, [0, 0, py, px])
        }
        let a = sample(x0, y0)
        let b = sample(x1, y0)
        let c = sample(x0, y1)
        let d = sample(x1, y1)
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy
    }
}

struct XFeatError: Error, LocalizedError {
    var description: String
    var errorDescription: String? { description }
}

/// Mutual-nearest-neighbour cosine matching for normalized XFeat descriptors.
func mutualXFeatMatches(_ a: XFeatFeatures, _ b: XFeatFeatures, minimumCosine: Float = 0.82) -> [(
    Int, Int
)] {
    guard a.count > 0, b.count > 0 else { return [] }
    let dimensions = XFeatWorker.descriptorDimensions
    var bestB = [Int](repeating: -1, count: a.count)
    var bestAScore = [Float](repeating: -Float.infinity, count: a.count)
    var bestA = [Int](repeating: -1, count: b.count)
    var bestBScore = [Float](repeating: -Float.infinity, count: b.count)
    for i in 0..<a.count {
        let aStart = i * dimensions
        for j in 0..<b.count {
            let bStart = j * dimensions
            var cosine: Float = 0
            for component in 0..<dimensions {
                cosine += a.descriptors[aStart + component] * b.descriptors[bStart + component]
            }
            if cosine > bestAScore[i] {
                bestAScore[i] = cosine
                bestB[i] = j
            }
            if cosine > bestBScore[j] {
                bestBScore[j] = cosine
                bestA[j] = i
            }
        }
    }
    return (0..<a.count).compactMap { i in
        let j = bestB[i]
        guard j >= 0, bestA[j] == i, bestAScore[i] >= minimumCosine else { return nil }
        return (i, j)
    }
}

struct FeatureDepthView: Sendable {
    var width: Int
    var height: Int
    var fx: Float
    var fy: Float
    var cx: Float
    var cy: Float
    var depth: [Float]

    init(width: Int, height: Int, fx: Float, fy: Float, cx: Float, cy: Float, depth: [Float]) {
        self.width = width
        self.height = height
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.depth = depth
    }

    init(_ level: RGBDPyramidLevel) {
        width = level.width
        height = level.height
        fx = level.fx
        fy = level.fy
        cx = level.cx
        cy = level.cy
        depth = level.depthMeters
    }
}

struct FeaturePoseEstimate {
    var currentCameraToReferenceCamera: Mat4
    var inliers: Int
    var matches: Int
    var rmse: Float
}

/// Estimate a current-camera to reference-camera rigid transform from mutual
/// XFeat matches, depth lifting, and deterministic 3-point RANSAC.
func estimateFeaturePose(
    current: XFeatFeatures, currentDepth: FeatureDepthView,
    reference: XFeatFeatures, referenceDepth: FeatureDepthView,
    minimumCosine: Float = 0.82
) -> FeaturePoseEstimate? {
    let matches = mutualXFeatMatches(current, reference, minimumCosine: minimumCosine)
    guard matches.count >= 12 else { return nil }
    var pairs: [(SIMD3<Float>, SIMD3<Float>)] = []
    pairs.reserveCapacity(matches.count)
    for (currentIndex, referenceIndex) in matches {
        guard let source = lift(current.keypoints[currentIndex], through: currentDepth),
            let target = lift(reference.keypoints[referenceIndex], through: referenceDepth)
        else { continue }
        pairs.append((source, target))
    }
    guard pairs.count >= 10 else { return nil }
    return robustRigidFit(pairs, matchCount: matches.count)
}

func estimateVisionFlowPose(
    samples: [VisionFlowSample], currentDepth: FeatureDepthView,
    referenceDepth: FeatureDepthView
) -> FeaturePoseEstimate? {
    guard samples.count >= 12 else { return nil }
    var best: FeaturePoseEstimate?
    let flowScales = [
        SIMD2<Float>(repeating: 1),
        SIMD2<Float>(Float(currentDepth.width), Float(currentDepth.height)),
    ]
    for scale in flowScales {
        for reverse in [false, true] {
            var pairs: [(SIMD3<Float>, SIMD3<Float>)] = []
            pairs.reserveCapacity(samples.count)
            for sample in samples {
                let displaced = sample.point + sample.vector * scale
                let currentPoint = reverse ? displaced : sample.point
                let referencePoint = reverse ? sample.point : displaced
                guard let source = lift(currentPoint, through: currentDepth),
                    let target = lift(referencePoint, through: referenceDepth)
                else { continue }
                pairs.append((source, target))
            }
            guard pairs.count >= 10, let estimate = robustRigidFit(pairs, matchCount: samples.count)
            else { continue }
            if best == nil || estimate.inliers > best!.inliers
                || (estimate.inliers == best!.inliers && estimate.rmse < best!.rmse)
            {
                best = estimate
            }
        }
    }
    return best
}

private func robustRigidFit(
    _ pairs: [(SIMD3<Float>, SIMD3<Float>)], matchCount: Int
) -> FeaturePoseEstimate? {
    guard pairs.count >= 10 else { return nil }
    var rng = UInt64(pairs.count) &* 0x9E37_79B9_7F4A_7C15
    var bestTransform: Mat4?
    var bestInliers: [Int] = []
    for _ in 0..<192 {
        let i0 = randomIndex(&rng, upperBound: pairs.count)
        var i1 = randomIndex(&rng, upperBound: pairs.count)
        var i2 = randomIndex(&rng, upperBound: pairs.count)
        if i1 == i0 { i1 = (i1 + 1) % pairs.count }
        if i2 == i0 || i2 == i1 { i2 = (i2 + 2) % pairs.count }
        guard i2 != i0, i2 != i1,
            let transform = rigidTransform(from: [pairs[i0], pairs[i1], pairs[i2]])
        else { continue }
        var inliers: [Int] = []
        for index in pairs.indices {
            let error = simd_distance(transform.apply(pairs[index].0), pairs[index].1)
            if error < 0.025 { inliers.append(index) }
        }
        if inliers.count > bestInliers.count {
            bestInliers = inliers
            bestTransform = transform
        }
    }
    guard let transform = bestTransform,
        bestInliers.count >= 10,
        Float(bestInliers.count) / Float(pairs.count) >= 0.30
    else { return nil }
    let squaredError = bestInliers.reduce(Float.zero) { total, index in
        let error = simd_distance(transform.apply(pairs[index].0), pairs[index].1)
        return total + error * error
    }
    let rmse = sqrt(squaredError / Float(bestInliers.count))
    guard rmse.isFinite, rmse < 0.02 else { return nil }
    return FeaturePoseEstimate(
        currentCameraToReferenceCamera: transform,
        inliers: bestInliers.count, matches: matchCount, rmse: rmse)
}

private func lift(_ keypoint: SIMD2<Float>, through view: FeatureDepthView) -> SIMD3<Float>? {
    let x = Int(keypoint.x.rounded())
    let y = Int(keypoint.y.rounded())
    guard x >= 1, y >= 1, x < view.width - 1, y < view.height - 1 else { return nil }
    let index = y * view.width + x
    let z = view.depth[index]
    guard z.isFinite, z >= 0.5, z <= 4 else { return nil }
    let tolerance = max(0.02, z * 0.015)
    for neighbour in [index - 1, index + 1, index - view.width, index + view.width] {
        let adjacent = view.depth[neighbour]
        guard adjacent.isFinite, abs(adjacent - z) <= tolerance else { return nil }
    }
    return SIMD3(
        (Float(x) - view.cx) * z / view.fx,
        (Float(y) - view.cy) * z / view.fy,
        z)
}

private func rigidTransform(from pairs: [(SIMD3<Float>, SIMD3<Float>)]) -> Mat4? {
    guard pairs.count == 3 else { return nil }
    func basis(_ points: [SIMD3<Float>]) -> simd_float3x3? {
        let xAxis = points[1] - points[0]
        let xLength = simd_length(xAxis)
        guard xLength > 0.03 else { return nil }
        let x = xAxis / xLength
        let rawY = points[2] - points[0]
        let yAxis = rawY - simd_dot(rawY, x) * x
        let yLength = simd_length(yAxis)
        guard yLength > 0.015 else { return nil }
        let y = yAxis / yLength
        let z = simd_normalize(simd_cross(x, y))
        return simd_float3x3(columns: (x, y, z))
    }
    let source = pairs.map(\.0)
    let target = pairs.map(\.1)
    guard let sourceBasis = basis(source), let targetBasis = basis(target) else { return nil }
    let rotation = targetBasis * simd_transpose(sourceBasis)
    guard simd_determinant(rotation) > 0 else { return nil }
    let translation = target[0] - rotation * source[0]
    return Mat4(rotation: orthonormalize(rotation), translation: translation)
}

private func randomIndex(_ state: inout UInt64, upperBound: Int) -> Int {
    state ^= state << 13
    state ^= state >> 7
    state ^= state << 17
    return Int(state % UInt64(upperBound))
}
