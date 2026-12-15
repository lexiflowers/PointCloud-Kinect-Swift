import CoreGraphics
import Foundation
import ImageIO
import simd

/// Writes an indexed-by-corner OBJ and a compact UV atlas from fused TSDF
/// vertex colors. Each triangle owns one atlas tile, so UV seams are explicit.
enum MeshExporter {
    private static let atlasSize = 4096
    private static let tileSize = 8
    private static let tilesPerAxis = atlasSize / tileSize

    static func write(
        vertices: [MapVertex], objURL: URL, materialURL: URL, textureURL: URL
    ) throws {
        guard !vertices.isEmpty, vertices.count % 3 == 0 else {
            throw MeshExportError.invalidMesh
        }

        let triangleCount = vertices.count / 3
        let trianglesPerPage = tilesPerAxis * tilesPerAxis
        let pageCount = (triangleCount + trianglesPerPage - 1) / trianglesPerPage
        var obj = Data()
        obj.append(contentsOf: "mtllib \(materialURL.lastPathComponent)\n".utf8)
        var materials = ""

        for vertex in vertices {
            obj.append(
                contentsOf: String(
                    format: "v %.6f %.6f %.6f\n",
                    vertex.x, vertex.y, vertex.z
                ).utf8)
        }

        for page in 0..<pageCount {
            let firstTriangle = page * trianglesPerPage
            let endTriangle = min(triangleCount, firstTriangle + trianglesPerPage)
            let texturePageURL = pageTextureURL(page, baseURL: textureURL)
            let materialName = "LiveMapMaterial_\(page)"
            var atlas = [UInt8](repeating: 0, count: atlasSize * atlasSize * 4)
            obj.append(contentsOf: "usemtl \(materialName)\n".utf8)
            materials += """
                newmtl \(materialName)
                Ka 1.0 1.0 1.0
                Kd 1.0 1.0 1.0
                Ks 0.0 0.0 0.0
                d 1.0
                illum 1
                map_Kd \(texturePageURL.lastPathComponent)

                """

            for triangle in firstTriangle..<endTriangle {
                let first = triangle * 3
                let edge1 = vertices[first + 1].position - vertices[first].position
                let edge2 = vertices[first + 2].position - vertices[first].position
                let rawNormal = simd_cross(edge1, edge2)
                let normalLength = simd_length(rawNormal)
                let normal =
                    normalLength > 1e-8
                    ? rawNormal / normalLength
                    : SIMD3<Float>(0, 1, 0)
                obj.append(
                    contentsOf: String(
                        format: "vn %.6f %.6f %.6f\n",
                        normal.x, normal.y, normal.z
                    ).utf8)
                let pageTriangle = triangle - firstTriangle
                let tileX = pageTriangle % tilesPerAxis
                let tileY = pageTriangle / tilesPerAxis
                let uvs = [
                    SIMD2<Float>(1.5, 1.5),
                    SIMD2<Float>(6.5, 1.5),
                    SIMD2<Float>(1.5, 6.5),
                ]
                for corner in 0..<3 {
                    let uv = uvs[corner]
                    let u = (Float(tileX * tileSize) + uv.x) / Float(atlasSize)
                    let v = 1 - (Float(tileY * tileSize) + uv.y) / Float(atlasSize)
                    obj.append(contentsOf: String(format: "vt %.8f %.8f\n", u, v).utf8)
                }
                let firstIndex = first + 1
                let normalIndex = triangle + 1
                obj.append(
                    contentsOf:
                        "f \(firstIndex)/\(firstIndex)/\(normalIndex) \(firstIndex + 1)/\(firstIndex + 1)/\(normalIndex) \(firstIndex + 2)/\(firstIndex + 2)/\(normalIndex)\n"
                        .utf8)
                rasterize(
                    vertices, triangleOffset: first,
                    originX: tileX * tileSize, originY: tileY * tileSize, into: &atlas)
            }
            try writePNG(atlas, to: texturePageURL)
        }

        try Data(materials.utf8).write(to: materialURL, options: .atomic)
        try obj.write(to: objURL, options: .atomic)
    }

    private static func pageTextureURL(_ page: Int, baseURL: URL) -> URL {
        guard page > 0 else { return baseURL }
        let name = "\(baseURL.deletingPathExtension().lastPathComponent)_\(page).png"
        return baseURL.deletingLastPathComponent().appendingPathComponent(name)
    }

    private static func rasterize(
        _ vertices: [MapVertex], triangleOffset: Int,
        originX: Int, originY: Int, into atlas: inout [UInt8]
    ) {
        let colors = (0..<3).map { corner in
            let color = vertices[triangleOffset + corner].color
            return SIMD3<Float>(
                Float(color & 0xFF),
                Float((color >> 8) & 0xFF),
                Float((color >> 16) & 0xFF))
        }
        for y in 0..<tileSize {
            for x in 0..<tileSize {
                // Clamp gutter samples to the tile's triangular domain.
                var b1 = (Float(x) - 1.5) / 5
                var b2 = (Float(y) - 1.5) / 5
                b1 = max(0, b1)
                b2 = max(0, b2)
                if b1 + b2 > 1 {
                    let sum = b1 + b2
                    b1 /= sum
                    b2 /= sum
                }
                let color = colors[0] * (1 - b1 - b2) + colors[1] * b1 + colors[2] * b2
                let offset = ((originY + y) * atlasSize + originX + x) * 4
                atlas[offset] = UInt8(clamping: Int(color.x.rounded()))
                atlas[offset + 1] = UInt8(clamping: Int(color.y.rounded()))
                atlas[offset + 2] = UInt8(clamping: Int(color.z.rounded()))
                atlas[offset + 3] = 255
            }
        }
    }

    private static func writePNG(_ rgba: [UInt8], to url: URL) throws {
        let data = Data(rgba)
        guard let provider = CGDataProvider(data: data as CFData),
            let image = CGImage(
                width: atlasSize, height: atlasSize,
                bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: atlasSize * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true,
                intent: .defaultIntent),
            let destination = CGImageDestinationCreateWithURL(
                url as CFURL, "public.png" as CFString, 1, nil)
        else {
            throw MeshExportError.textureEncodingFailed
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw MeshExportError.textureEncodingFailed
        }
    }
}

private enum MeshExportError: Error {
    case invalidMesh
    case textureEncodingFailed
}
