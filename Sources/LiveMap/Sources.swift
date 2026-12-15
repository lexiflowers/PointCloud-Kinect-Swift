import CKinect2Bridge
// Sources.swift - where frames come from: the live Kinect (via your
// CKinect2Bridge) or a folder of recorded frame_*.ply files.
import Foundation
import simd

struct Frame {
    var points: [SIMD3<Float>]  // metres, camera frame (x right, y down, z forward)
    var colors: [UInt32]  // packRGB(r, g, b)
}

protocol FrameSource: AnyObject {
    var name: String { get }
    var isFinished: Bool { get }
    /// Blocks until the next frame. nil = timeout, bad frame, or end of replay.
    func nextFrame() -> Frame?
    func restart()
}

// MARK: - Live Kinect v2

final class KinectSource: FrameSource {
    let name = "Kinect v2 (live)"
    var isFinished: Bool { false }

    private var buffer: [kinect2_point_t]
    private let waitFrame: () -> Bool
    private let readPoints: (UnsafeMutablePointer<kinect2_point_t>, Int) -> Int
    private let shutdown: () -> Void

    init?() {
        guard let dev = kinect2_open_default() else { return nil }
        guard kinect2_start(dev) == 0 else {
            kinect2_close(dev)
            return nil
        }

        let maxPoints = Int(kinect2_depth_width() * kinect2_depth_height())
        buffer = Array(
            repeating: kinect2_point_t(x: 0, y: 0, z: 0, r: 0, g: 0, b: 0, a: 0),
            count: maxPoints
        )

        waitFrame = { kinect2_wait_frame(dev, 2000) == 0 }

        // Same call as PointCloud.swift's capture loop.
        readPoints = { out, capacity in
            Int(kinect2_get_point_cloud(dev, out, capacity, 0))
        }

        shutdown = {
            kinect2_stop(dev)
            kinect2_close(dev)
        }
    }

    deinit { shutdown() }

    func nextFrame() -> Frame? {
        guard waitFrame() else { return nil }
        let n = buffer.withUnsafeMutableBufferPointer { readPoints($0.baseAddress!, $0.count) }
        let m = max(0, min(n, buffer.count))

        var pts = [SIMD3<Float>]()
        var cols = [UInt32]()
        pts.reserveCapacity(m)
        cols.reserveCapacity(m)
        for i in 0..<m {
            let p = buffer[i]
            guard p.z.isFinite, p.z > 0 else { continue }
            pts.append(SIMD3<Float>(p.x, p.y, p.z))
            cols.append(packRGB(p.r, p.g, p.b))
        }
        return Frame(points: pts, colors: cols)
    }

    func restart() {}
}

// MARK: - Replay recorded frames

final class ReplaySource: FrameSource {
    let name: String
    private(set) var isFinished = false
    private let files: [URL]
    private let interval: UInt64
    private var index = 0
    private var nextDue: UInt64 = 0

    init?(directory: URL, fps: Double) {
        let all =
            (try? FileManager.default.contentsOfDirectory(
                at: directory,
                includingPropertiesForKeys: nil)) ?? []
        files =
            all
            .filter {
                $0.pathExtension.lowercased() == "ply"
                    && !$0.lastPathComponent.hasPrefix("live_map")
            }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !files.isEmpty else { return nil }
        interval = UInt64(1e9 / max(fps, 1))
        name = "replay: \(directory.lastPathComponent) (\(files.count) frames)"
    }

    func nextFrame() -> Frame? {
        guard index < files.count else {
            isFinished = true
            return nil
        }
        let now = DispatchTime.now().uptimeNanoseconds
        if now < nextDue { Thread.sleep(forTimeInterval: Double(nextDue - now) / 1e9) }
        nextDue = max(now, nextDue) + interval

        let url = files[index]
        index += 1
        do {
            return try PLYReader.read(url)
        } catch {
            print("skipping \(url.lastPathComponent): \(error)")
            return nil
        }
    }

    func restart() {
        index = 0
        isFinished = false
        nextDue = 0
    }
}

// MARK: - Reader for your capture tool's binary PLY layout
// (float x, y, z + uchar red, green, blue = 15 bytes per vertex; \n or \r\n header)

struct PLYError: Error, CustomStringConvertible {
    let description: String
}

enum PLYReader {
    static func read(_ url: URL) throws -> Frame {
        let data = try Data(contentsOf: url)
        guard let end = data.range(of: Data("end_header".utf8)),
            let newline = data[end.upperBound...].firstIndex(of: 0x0A)
        else {
            throw PLYError(description: "no end_header")
        }
        let header = String(decoding: data[data.startIndex..<end.lowerBound], as: UTF8.self)
        guard header.contains("binary_little_endian") else {
            throw PLYError(description: "expected binary_little_endian")
        }

        var count = 0
        for line in header.split(whereSeparator: \.isNewline) {
            let parts = line.split(separator: " ")
            if parts.count == 3, parts[0] == "element", parts[1] == "vertex" {
                count = Int(parts[2]) ?? 0
            }
        }

        let bodyStart = newline + 1 - data.startIndex
        let stride = 15
        guard count > 0, data.count - bodyStart >= count * stride else {
            throw PLYError(description: "truncated or empty body")
        }

        var pts = [SIMD3<Float>]()
        var cols = [UInt32]()
        pts.reserveCapacity(count)
        cols.reserveCapacity(count)
        data.withUnsafeBytes { raw in
            for v in 0..<count {
                let o = bodyStart + v * stride
                let x = raw.loadUnaligned(fromByteOffset: o, as: Float.self)
                let y = raw.loadUnaligned(fromByteOffset: o + 4, as: Float.self)
                let z = raw.loadUnaligned(fromByteOffset: o + 8, as: Float.self)
                guard z.isFinite, z > 0 else { continue }
                pts.append(SIMD3<Float>(x, y, z))
                cols.append(packRGB(raw[o + 12], raw[o + 13], raw[o + 14]))
            }
        }
        return Frame(points: pts, colors: cols)
    }
}
