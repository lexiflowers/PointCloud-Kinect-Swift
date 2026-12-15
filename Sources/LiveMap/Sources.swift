import CKinect2Bridge
// Sources.swift - where frames come from: the live Kinect (via your
// CKinect2Bridge) or a folder of recorded frame_*.ply files.
import Foundation
import simd

struct Frame {
    var points: [SIMD3<Float>]  // metres, camera frame (x right, y down, z forward)
    var colors: [UInt32]  // packRGB(r, g, b)
    var organized: OrganizedRGBDFrame? = nil
}

struct CameraIntrinsics: Sendable {
    var fx: Float
    var fy: Float
    var cx: Float
    var cy: Float
}

/// Row-major RGB-D frame. Invalid depth samples are represented by NaN.
struct OrganizedRGBDFrame: Sendable {
    var width: Int
    var height: Int
    var depthMeters: [Float]
    var rgba: [UInt8]
    var intrinsics: CameraIntrinsics
    /// Raw device timestamp; its unit is intentionally not assumed.
    var timestamp: UInt64
    var sequence: UInt32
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

    private var depthBuffer: [Float]
    private var rgbaBuffer: [UInt8]
    private let waitFrame: () -> Bool
    private let readFrame:
        (
            UnsafeMutablePointer<kinect2_frame_t>, UnsafeMutableBufferPointer<Float>,
            UnsafeMutableBufferPointer<UInt8>
        ) -> Bool
    private let intrinsics: CameraIntrinsics
    private let shutdown: () -> Void

    init?() {
        guard let dev = kinect2_open_default() else { return nil }
        guard kinect2_start(dev) == 0 else {
            kinect2_close(dev)
            return nil
        }

        let width = Int(kinect2_depth_width())
        let height = Int(kinect2_depth_height())
        let pixels = width * height
        depthBuffer = Array(repeating: .nan, count: pixels)
        rgbaBuffer = Array(repeating: 0, count: pixels * 4)

        var cIntrinsics = kinect2_intrinsics_t()
        guard kinect2_get_intrinsics(dev, &cIntrinsics) == 0 else {
            kinect2_close(dev)
            return nil
        }
        intrinsics = CameraIntrinsics(
            fx: cIntrinsics.fx, fy: cIntrinsics.fy,
            cx: cIntrinsics.cx, cy: cIntrinsics.cy)

        waitFrame = { kinect2_wait_frame(dev, 2000) == 0 }

        readFrame = { out, depth, rgba in
            out.pointee.depth = depth.baseAddress
            out.pointee.depth_capacity = depth.count
            out.pointee.rgba = rgba.baseAddress
            out.pointee.rgba_capacity = rgba.count
            return kinect2_get_frame(dev, out) == 0
        }

        shutdown = {
            kinect2_stop(dev)
            kinect2_close(dev)
        }
    }

    deinit { shutdown() }

    func nextFrame() -> Frame? {
        guard waitFrame() else { return nil }
        var cFrame = kinect2_frame_t()
        let copied = depthBuffer.withUnsafeMutableBufferPointer { depth in
            rgbaBuffer.withUnsafeMutableBufferPointer { rgba in
                readFrame(&cFrame, depth, rgba)
            }
        }
        guard copied else { return nil }
        let organized = OrganizedRGBDFrame(
            width: Int(cFrame.width), height: Int(cFrame.height),
            depthMeters: depthBuffer, rgba: rgbaBuffer, intrinsics: intrinsics,
            timestamp: cFrame.timestamp, sequence: cFrame.sequence)
        return Frame(points: [], colors: [], organized: organized)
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
