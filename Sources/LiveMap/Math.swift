// Math.swift - small linear-algebra helpers (simd + a 6×6 solver).
import Foundation
import simd

typealias Mat4 = simd_float4x4

@inline(__always) func v4(_ v: SIMD3<Float>, _ w: Float) -> SIMD4<Float> {
    SIMD4<Float>(v.x, v.y, v.z, w)
}
@inline(__always) func xyz(_ v: SIMD4<Float>) -> SIMD3<Float> {
    SIMD3<Float>(v.x, v.y, v.z)
}

extension simd_float4x4 {
    static var identity: simd_float4x4 { matrix_identity_float4x4 }

    init(rotation r: simd_float3x3, translation t: SIMD3<Float>) {
        self.init(
            columns: (
                v4(r.columns.0, 0), v4(r.columns.1, 0),
                v4(r.columns.2, 0), v4(t, 1)
            ))
    }
    var rotation3: simd_float3x3 {
        simd_float3x3(columns: (xyz(columns.0), xyz(columns.1), xyz(columns.2)))
    }
    var translation3: SIMD3<Float> { xyz(columns.3) }

    @inline(__always) func apply(_ p: SIMD3<Float>) -> SIMD3<Float> {
        xyz(self * v4(p, 1))
    }
}

/// Right-handed perspective projection with Metal's 0…1 depth range.
func perspective(fovy: Float, aspect: Float, near: Float, far: Float) -> Mat4 {
    let ys = 1 / tan(fovy * 0.5)
    let xs = ys / aspect
    let zs = far / (near - far)
    return Mat4(
        columns: (
            SIMD4<Float>(xs, 0, 0, 0),
            SIMD4<Float>(0, ys, 0, 0),
            SIMD4<Float>(0, 0, zs, -1),
            SIMD4<Float>(0, 0, zs * near, 0)
        ))
}

func lookAt(eye: SIMD3<Float>, center: SIMD3<Float>, up: SIMD3<Float>) -> Mat4 {
    let f = simd_normalize(center - eye)
    let s = simd_normalize(simd_cross(f, up))
    let u = simd_cross(s, f)
    return Mat4(
        columns: (
            SIMD4<Float>(s.x, u.x, -f.x, 0),
            SIMD4<Float>(s.y, u.y, -f.y, 0),
            SIMD4<Float>(s.z, u.z, -f.z, 0),
            SIMD4<Float>(-simd_dot(s, eye), -simd_dot(u, eye), simd_dot(f, eye), 1)
        ))
}

/// Rotation matrix from an axis-angle vector (exponential map of SO(3)).
func expSO3(_ w: SIMD3<Float>) -> simd_float3x3 {
    let theta = simd_length(w)
    if theta < 1e-9 { return matrix_identity_float3x3 }
    return simd_float3x3(simd_quatf(angle: theta, axis: w / theta))
}

/// Removes numerical drift so the matrix stays a pure rotation.
func orthonormalize(_ r: simd_float3x3) -> simd_float3x3 {
    simd_float3x3(simd_normalize(simd_quatf(r)))
}

/// Fits a plane to a symmetric 3×3 covariance.
/// Returns the unit normal (eigenvector of the smallest eigenvalue) and the
/// surface variation λmin / (λ1+λ2+λ3): ~0 for flat patches, up to 1/3 for blobs.
func planeFit(
    xx: Double, xy: Double, xz: Double,
    yy: Double, yz: Double, zz: Double
) -> (normal: SIMD3<Float>, variation: Float)? {
    let tr = xx + yy + zz
    guard tr > 1e-12 else { return nil }
    let q = tr / 3
    let p1 = xy * xy + xz * xz + yz * yz
    let p2 = (xx - q) * (xx - q) + (yy - q) * (yy - q) + (zz - q) * (zz - q) + 2 * p1
    let p = (p2 / 6).squareRoot()

    var lmin = q
    if p > 1e-15 {
        let b00 = (xx - q) / p
        let b11 = (yy - q) / p
        let b22 = (zz - q) / p
        let b01 = xy / p
        let b02 = xz / p
        let b12 = yz / p
        let detB =
            b00 * (b11 * b22 - b12 * b12)
            - b01 * (b01 * b22 - b12 * b02)
            + b02 * (b01 * b12 - b11 * b02)
        let r = max(-1, min(1, detB / 2))
        let phi = acos(r) / 3
        lmin = q + 2 * p * cos(phi + 2 * Double.pi / 3)
    }

    // Eigenvector: cross product of two rows of (A − λI), pick the best-conditioned one.
    let r0 = SIMD3<Double>(xx - lmin, xy, xz)
    let r1 = SIMD3<Double>(xy, yy - lmin, yz)
    let r2 = SIMD3<Double>(xz, yz, zz - lmin)
    let c0 = simd_cross(r0, r1)
    let c1 = simd_cross(r0, r2)
    let c2 = simd_cross(r1, r2)
    var best = c0
    var bestLen = simd_length_squared(c0)
    let l1 = simd_length_squared(c1)
    if l1 > bestLen {
        best = c1
        bestLen = l1
    }
    let l2 = simd_length_squared(c2)
    if l2 > bestLen {
        best = c2
        bestLen = l2
    }
    guard bestLen > 1e-30 else { return nil }
    let n = best / bestLen.squareRoot()
    return (SIMD3<Float>(Float(n.x), Float(n.y), Float(n.z)), Float(max(lmin, 0) / tr))
}

/// Solves A x = b for a symmetric positive-definite 6×6 A (row-major) via Cholesky.
func solve6(_ a: [Double], _ b: [Double]) -> [Double]? {
    var l = [Double](repeating: 0, count: 36)
    for i in 0..<6 {
        for j in 0...i {
            var s = a[i * 6 + j]
            for k in 0..<j { s -= l[i * 6 + k] * l[j * 6 + k] }
            if i == j {
                guard s > 1e-12 else { return nil }
                l[i * 6 + i] = s.squareRoot()
            } else {
                l[i * 6 + j] = s / l[j * 6 + j]
            }
        }
    }
    var y = [Double](repeating: 0, count: 6)
    for i in 0..<6 {
        var s = b[i]
        for k in 0..<i { s -= l[i * 6 + k] * y[k] }
        y[i] = s / l[i * 6 + i]
    }
    var x = [Double](repeating: 0, count: 6)
    for i in stride(from: 5, through: 0, by: -1) {
        var s = y[i]
        for k in (i + 1)..<6 { s -= l[k * 6 + i] * x[k] }
        x[i] = s / l[i * 6 + i]
    }
    return x
}
