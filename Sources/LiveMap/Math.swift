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

/// SE(3) exponential for a twist ordered as rotation vector then translation.
func expSE3(rotation w: SIMD3<Float>, translation v: SIMD3<Float>) -> Mat4 {
    let theta = simd_length(w)
    let b: Float
    let c: Float
    if theta < 1e-4 {
        b = 0.5 - theta * theta / 24
        c = 1 / 6 - theta * theta / 120
    } else {
        b = (1 - cos(theta)) / (theta * theta)
        c = (theta - sin(theta)) / (theta * theta * theta)
    }
    let t = v + b * simd_cross(w, v) + c * simd_cross(w, simd_cross(w, v))
    return Mat4(rotation: orthonormalize(expSO3(w)), translation: t)
}

/// SE(3) logarithm ordered as [wx, wy, wz, vx, vy, vz].
func logSE3(_ transform: Mat4) -> [Double] {
    let q = simd_quatf(transform.rotation3)
    var axis = q.imag
    var real = q.real
    if real < 0 {
        axis = -axis
        real = -real
    }
    let sine = simd_length(axis)
    let theta = 2 * atan2(sine, real)
    let w: SIMD3<Float> = sine < 1e-7 ? 2 * axis : axis * (theta / sine)
    let t = transform.translation3
    let a: Float
    if theta < 1e-4 {
        a = 1 / 12 + theta * theta / 720
    } else {
        let half = theta * 0.5
        a = (1 - half * cos(half) / sin(half)) / (theta * theta)
    }
    let v =
        t - 0.5 * simd_cross(w, t)
        + a * simd_cross(w, simd_cross(w, t))
    return [Double(w.x), Double(w.y), Double(w.z), Double(v.x), Double(v.y), Double(v.z)]
}

func powerSE3(_ transform: Mat4, _ exponent: Double) -> Mat4 {
    let xi = logSE3(transform)
    let scaled = xi.map { Float($0 * exponent) }
    return expSE3(
        rotation: SIMD3<Float>(scaled[0], scaled[1], scaled[2]),
        translation: SIMD3<Float>(scaled[3], scaled[4], scaled[5]))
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

/// Symmetric LDLᵀ solve for the damped normal equations used by RGB-D tracking.
func solve6LDLT(_ a: [Double], _ b: [Double]) -> [Double]? {
    guard a.count == 36, b.count == 6 else { return nil }
    var lower = [Double](repeating: 0, count: 36)
    var diagonal = [Double](repeating: 0, count: 6)
    for i in 0..<6 {
        lower[i * 6 + i] = 1
        for j in 0..<i {
            var value = a[i * 6 + j]
            for k in 0..<j {
                value -= lower[i * 6 + k] * diagonal[k] * lower[j * 6 + k]
            }
            guard abs(diagonal[j]) > 1e-15 else { return nil }
            lower[i * 6 + j] = value / diagonal[j]
        }
        var value = a[i * 6 + i]
        for k in 0..<i { value -= lower[i * 6 + k] * lower[i * 6 + k] * diagonal[k] }
        guard value.isFinite, value > 1e-14 else { return nil }
        diagonal[i] = value
    }

    var y = [Double](repeating: 0, count: 6)
    for i in 0..<6 {
        var value = b[i]
        for j in 0..<i { value -= lower[i * 6 + j] * y[j] }
        y[i] = value
    }
    let z = (0..<6).map { y[$0] / diagonal[$0] }
    var x = [Double](repeating: 0, count: 6)
    for i in stride(from: 5, through: 0, by: -1) {
        var value = z[i]
        for j in (i + 1)..<6 { value -= lower[j * 6 + i] * x[j] }
        x[i] = value
    }
    return x
}

/// Jacobi eigenvalue iteration for a symmetric 6×6 matrix, used to reject
/// underconstrained tracking updates before they are fused.
func symmetricEigenvalues6(_ matrix: [Double]) -> [Double] {
    guard matrix.count == 36 else { return Array(repeating: 0, count: 6) }
    var a = matrix
    for _ in 0..<80 {
        var p = 0
        var q = 1
        var largest = 0.0
        for i in 0..<6 {
            for j in (i + 1)..<6 where abs(a[i * 6 + j]) > largest {
                largest = abs(a[i * 6 + j])
                p = i
                q = j
            }
        }
        if largest < 1e-10 { break }
        let app = a[p * 6 + p]
        let aqq = a[q * 6 + q]
        let apq = a[p * 6 + q]
        let angle = 0.5 * atan2(2 * apq, aqq - app)
        let c = cos(angle)
        let s = sin(angle)
        for k in 0..<6 where k != p && k != q {
            let akp = a[k * 6 + p]
            let akq = a[k * 6 + q]
            a[k * 6 + p] = c * akp - s * akq
            a[p * 6 + k] = a[k * 6 + p]
            a[k * 6 + q] = s * akp + c * akq
            a[q * 6 + k] = a[k * 6 + q]
        }
        a[p * 6 + p] = c * c * app - 2 * s * c * apq + s * s * aqq
        a[q * 6 + q] = s * s * app + 2 * s * c * apq + c * c * aqq
        a[p * 6 + q] = 0
        a[q * 6 + p] = 0
    }
    return (0..<6).map { a[$0 * 6 + $0] }.sorted()
}

func inverseSymmetric6(_ matrix: [Double]) -> [Double]? {
    guard matrix.count == 36 else { return nil }
    var inverse = [Double](repeating: 0, count: 36)
    for column in 0..<6 {
        var basis = [Double](repeating: 0, count: 6)
        basis[column] = 1
        guard let solution = solve6LDLT(matrix, basis) else { return nil }
        for row in 0..<6 { inverse[row * 6 + column] = solution[row] }
    }
    return inverse
}
