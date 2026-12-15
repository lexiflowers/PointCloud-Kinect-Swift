
import open3d as o3d, glob, numpy as np
pathname="Tue Dec 15 00:25:00 GMT 2026"
files = sorted(glob.glob(pathname + "/frame_*.ply"))
v = 0.01                                    # 1 cm voxels
def load(f):
    p = o3d.io.read_point_cloud(f).voxel_down_sample(v)
    p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4*v, max_nn=30))
    return p
world, prev, T = o3d.geometry.PointCloud(), load(files[0]), np.eye(4)
world += prev
for f in files[1:]:
    cur = load(f)
    reg = o3d.pipelines.registration.registration_icp(
        cur, prev, 3*v, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPlane())
    T = T @ reg.transformation              # chain frame-to-frame poses
    world += cur.transform(T)               # transform copy in place, then merge
    prev = load(f)                          # reload untransformed for next pair
    world = world.voxel_down_sample(v)
o3d.visualization.draw_geometries([world])