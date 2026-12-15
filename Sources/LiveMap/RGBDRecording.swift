import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

private struct RGBDRecordingMetadata: Codable {
    var width: Int
    var height: Int
    var fx: Float
    var fy: Float
    var cx: Float
    var cy: Float
    var depthEncoding: String = "uint16 millimetres; zero is invalid"
    var colorEncoding: String = "registered RGBA8"
}

/// Bounded asynchronous PNG writer. Saturation is observable rather than
/// blocking frame acquisition or allowing an unbounded queue to grow.
final class RGBDRecorder: @unchecked Sendable {
    private let directory: URL
    private let queue = DispatchQueue(label: "livemap.rgbd-recorder", qos: .utility)
    private let slots = DispatchSemaphore(value: 3)
    private let lock = NSLock()
    private var dropped: UInt64 = 0
    private var finished = false
    private var wroteManifest = false

    init(directory: URL) throws {
        self.directory = directory
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        let manifest = directory.appendingPathComponent("frames.csv")
        guard !FileManager.default.fileExists(atPath: manifest.path) else {
            throw PLYError(description: "recording already exists at \(directory.path)")
        }
    }

    var droppedFrames: UInt64 {
        lock.lock()
        defer { lock.unlock() }
        return dropped
    }

    func enqueue(_ frame: OrganizedRGBDFrame) {
        guard slots.wait(timeout: .now()) == .success else {
            lock.lock()
            dropped &+= 1
            lock.unlock()
            return
        }
        queue.async { [self] in
            defer { slots.signal() }
            do {
                try write(frame)
            } catch {
                lock.lock()
                dropped &+= 1
                lock.unlock()
                print("RGB-D recording failed: \(error.localizedDescription)")
            }
        }
    }

    func finish() {
        queue.sync { finished = true }
    }

    private func write(_ frame: OrganizedRGBDFrame) throws {
        guard !finished,
            frame.width > 0, frame.height > 0,
            frame.depthMeters.count == frame.width * frame.height,
            frame.rgba.count == frame.width * frame.height * 4
        else { return }

        if !wroteManifest {
            let metadata = RGBDRecordingMetadata(
                width: frame.width, height: frame.height,
                fx: frame.intrinsics.fx, fy: frame.intrinsics.fy,
                cx: frame.intrinsics.cx, cy: frame.intrinsics.cy)
            let encoded = try JSONEncoder().encode(metadata)
            try encoded.write(
                to: directory.appendingPathComponent("intrinsics.json"), options: .atomic)
            try "sequence,timestamp,depth,color\n".write(
                to: directory.appendingPathComponent("frames.csv"), atomically: true,
                encoding: .utf8)
            wroteManifest = true
        }

        let stem = String(format: "frame_%010u", frame.sequence)
        let depthName = "depth_\(stem).png"
        let colorName = "color_\(stem).png"
        var depthMillimetres = [UInt16](repeating: 0, count: frame.depthMeters.count)
        for i in frame.depthMeters.indices {
            let z = frame.depthMeters[i]
            if z.isFinite, z > 0, z < 65.535 {
                depthMillimetres[i] = UInt16((z * 1000).rounded())
            }
        }
        try writePNG(
            data: Data(bytes: depthMillimetres, count: depthMillimetres.count * 2),
            width: frame.width, height: frame.height, bitsPerComponent: 16,
            bitsPerPixel: 16, colorSpace: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGBitmapInfo.byteOrder16Little,
            to: directory.appendingPathComponent(depthName))
        try writePNG(
            data: Data(frame.rgba), width: frame.width, height: frame.height,
            bitsPerComponent: 8, bitsPerPixel: 32,
            colorSpace: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue)
                .union(.byteOrder32Big),
            to: directory.appendingPathComponent(colorName))

        let row = "\(frame.sequence),\(frame.timestamp),\(depthName),\(colorName)\n"
        let manifest = directory.appendingPathComponent("frames.csv")
        let handle = try FileHandle(forWritingTo: manifest)
        defer { try? handle.close() }
        try handle.seekToEnd()
        try handle.write(contentsOf: Data(row.utf8))
    }

    private func writePNG(
        data: Data, width: Int, height: Int, bitsPerComponent: Int,
        bitsPerPixel: Int, colorSpace: CGColorSpace, bitmapInfo: CGBitmapInfo,
        to url: URL
    ) throws {
        guard let provider = CGDataProvider(data: data as CFData),
            let image = CGImage(
                width: width, height: height, bitsPerComponent: bitsPerComponent,
                bitsPerPixel: bitsPerPixel,
                bytesPerRow: width * bitsPerPixel / 8, space: colorSpace,
                bitmapInfo: bitmapInfo, provider: provider, decode: nil,
                shouldInterpolate: false, intent: .defaultIntent),
            let destination = CGImageDestinationCreateWithURL(
                url as CFURL, UTType.png.identifier as CFString, 1, nil)
        else {
            throw PLYError(description: "could not encode PNG \(url.lastPathComponent)")
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw PLYError(description: "could not finalize PNG \(url.lastPathComponent)")
        }
    }
}

/// Replays the Phase 1 recording layout while preserving image dimensions,
/// intrinsics, device timestamps, and sequence gaps.
final class RGBDReplaySource: FrameSource {
    let name: String
    private(set) var isFinished = false
    private let directory: URL
    private let metadata: RGBDRecordingMetadata
    private let rows: [(sequence: UInt32, timestamp: UInt64, depth: String, color: String)]
    private let interval: UInt64
    private var index = 0
    private var nextDue: UInt64 = 0

    init?(directory: URL, fps: Double) {
        self.directory = directory
        interval = UInt64(1e9 / max(fps, 1))
        do {
            let data = try Data(contentsOf: directory.appendingPathComponent("intrinsics.json"))
            metadata = try JSONDecoder().decode(RGBDRecordingMetadata.self, from: data)
            let csv = try String(
                contentsOf: directory.appendingPathComponent("frames.csv"), encoding: .utf8)
            rows = csv.split(whereSeparator: \.isNewline).dropFirst().compactMap { line in
                let fields = line.split(separator: ",", omittingEmptySubsequences: false)
                guard fields.count == 4,
                    let sequence = UInt32(fields[0]),
                    let timestamp = UInt64(fields[1])
                else { return nil }
                return (sequence, timestamp, String(fields[2]), String(fields[3]))
            }
        } catch {
            return nil
        }
        guard !rows.isEmpty, metadata.width > 0, metadata.height > 0 else { return nil }
        name = "RGB-D replay: \(directory.lastPathComponent) (\(rows.count) frames)"
    }

    func nextFrame() -> Frame? {
        guard index < rows.count else {
            isFinished = true
            return nil
        }
        let now = DispatchTime.now().uptimeNanoseconds
        if now < nextDue { Thread.sleep(forTimeInterval: Double(nextDue - now) / 1e9) }
        nextDue = max(now, nextDue) + interval

        let row = rows[index]
        index += 1
        do {
            let depthImage = try image(named: row.depth)
            let colorImage = try image(named: row.color)
            guard depthImage.width == metadata.width, depthImage.height == metadata.height,
                colorImage.width == metadata.width, colorImage.height == metadata.height
            else {
                throw PLYError(description: "RGB-D PNG dimensions do not match intrinsics.json")
            }
            let depth = try decodeDepth(depthImage)
            let rgba = try decodeRGBA(colorImage)
            let organized = OrganizedRGBDFrame(
                width: metadata.width, height: metadata.height,
                depthMeters: depth, rgba: rgba,
                intrinsics: CameraIntrinsics(
                    fx: metadata.fx, fy: metadata.fy, cx: metadata.cx, cy: metadata.cy),
                timestamp: row.timestamp, sequence: row.sequence)
            return Frame(points: [], colors: [], organized: organized)
        } catch {
            print("skipping RGB-D frame \(row.sequence): \(error.localizedDescription)")
            return nil
        }
    }

    func restart() {
        index = 0
        isFinished = false
        nextDue = 0
    }

    private func image(named name: String) throws -> CGImage {
        let url = directory.appendingPathComponent(name)
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
            let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
        else {
            throw PLYError(description: "could not read \(name)")
        }
        return image
    }

    private func decodeDepth(_ image: CGImage) throws -> [Float] {
        var millimetres = [UInt16](repeating: 0, count: image.width * image.height)
        let colorSpace = CGColorSpaceCreateDeviceGray()
        let info = CGBitmapInfo.byteOrder16Little.union(
            CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue))
        let rendered = millimetres.withUnsafeMutableBytes { bytes -> Bool in
            guard
                let context = CGContext(
                    data: bytes.baseAddress, width: image.width, height: image.height,
                    bitsPerComponent: 16, bytesPerRow: image.width * 2,
                    space: colorSpace, bitmapInfo: info.rawValue)
            else { return false }
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
            return true
        }
        guard rendered else { throw PLYError(description: "could not decode 16-bit depth PNG") }
        return millimetres.map { $0 == 0 ? .nan : Float($0) * 0.001 }
    }

    private func decodeRGBA(_ image: CGImage) throws -> [UInt8] {
        var rgba = [UInt8](repeating: 0, count: image.width * image.height * 4)
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue).union(.byteOrder32Big)
        let rendered = rgba.withUnsafeMutableBytes { bytes -> Bool in
            guard
                let context = CGContext(
                    data: bytes.baseAddress, width: image.width, height: image.height,
                    bitsPerComponent: 8, bytesPerRow: image.width * 4,
                    space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: info.rawValue)
            else { return false }
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
            return true
        }
        guard rendered else { throw PLYError(description: "could not decode RGBA PNG") }
        return rgba
    }
}
