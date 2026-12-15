import CoreGraphics
import CoreVideo
import Foundation
import Vision

struct VisionFlowSample: Sendable {
    var point: SIMD2<Float>
    var vector: SIMD2<Float>
}

struct VisionFlowCompletion: Sendable {
    var frameID: UInt64
    var samples: [VisionFlowSample]?
    var error: String?
}

/// One-at-a-time Vision optical-flow worker. No Vision request runs on the
/// mapping thread; late results are tagged and can be discarded as stale.
final class VisionFlowWorker: @unchecked Sendable {
    private let queue = DispatchQueue(label: "LiveMap.VisionFlow", qos: .userInitiated)
    private let lock = NSLock()
    private var busy = false
    private var completions: [VisionFlowCompletion] = []

    @discardableResult
    func submit(previous: OrganizedRGBDFrame, current: OrganizedRGBDFrame, frameID: UInt64) -> Bool
    {
        guard previous.width == current.width, previous.height == current.height,
            previous.rgba.count == previous.width * previous.height * 4,
            current.rgba.count == current.width * current.height * 4
        else { return false }
        lock.lock()
        guard !busy else {
            lock.unlock()
            return false
        }
        busy = true
        lock.unlock()
        queue.async { [self] in
            let result: VisionFlowCompletion
            do {
                result = VisionFlowCompletion(
                    frameID: frameID,
                    samples: try Self.calculate(previous: previous, current: current),
                    error: nil)
            } catch {
                result = VisionFlowCompletion(
                    frameID: frameID, samples: nil, error: error.localizedDescription)
            }
            lock.lock()
            completions.append(result)
            busy = false
            lock.unlock()
        }
        return true
    }

    func takeCompletions() -> [VisionFlowCompletion] {
        lock.lock()
        defer { lock.unlock() }
        let result = completions
        completions.removeAll(keepingCapacity: true)
        return result
    }

    static func calculate(previous: OrganizedRGBDFrame, current: OrganizedRGBDFrame) throws
        -> [VisionFlowSample]
    {
        guard let previousImage = makeImage(previous), let currentImage = makeImage(current) else {
            throw VisionFlowError(description: "Could not create CGImages for Vision flow")
        }
        let request = VNGenerateOpticalFlowRequest(targetedCGImage: previousImage)
        request.computationAccuracy = .low
        request.outputPixelFormat = kCVPixelFormatType_TwoComponent32Float
        try VNImageRequestHandler(cgImage: currentImage, options: [:]).perform([request])
        guard let pixelBuffer = request.results?.first?.pixelBuffer else {
            throw VisionFlowError(description: "Vision returned no optical-flow pixel buffer")
        }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw VisionFlowError(description: "Vision flow buffer has no base address")
        }
        let outputWidth = CVPixelBufferGetWidth(pixelBuffer)
        let outputHeight = CVPixelBufferGetHeight(pixelBuffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
        var samples: [VisionFlowSample] = []
        let step = max(4, min(outputWidth, outputHeight) / 32)
        for y in Swift.stride(from: 2, to: outputHeight - 2, by: step) {
            for x in Swift.stride(from: 2, to: outputWidth - 2, by: step) {
                let offset = y * rowBytes + x * 8
                let dx = base.loadUnaligned(fromByteOffset: offset, as: Float.self)
                let dy = base.loadUnaligned(fromByteOffset: offset + 4, as: Float.self)
                guard dx.isFinite, dy.isFinite, hypot(dx, dy) < 2 else { continue }
                let point = SIMD2(
                    (Float(x) + 0.5) * Float(current.width) / Float(outputWidth),
                    (Float(y) + 0.5) * Float(current.height) / Float(outputHeight))
                samples.append(VisionFlowSample(point: point, vector: SIMD2(dx, dy)))
            }
        }
        return samples
    }

    private static func makeImage(_ frame: OrganizedRGBDFrame) -> CGImage? {
        let data = Data(frame.rgba) as CFData
        guard let provider = CGDataProvider(data: data) else { return nil }
        return CGImage(
            width: frame.width, height: frame.height,
            bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: frame.width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}

struct VisionFlowError: Error, LocalizedError {
    var description: String
    var errorDescription: String? { description }
}
