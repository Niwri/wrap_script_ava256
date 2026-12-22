"""Ground truth for point-propagation evaluation: per-frame Ava-256 kinematic_tracking mesh (7306 verts, same topology every frame).
Each propagated point's neutral-frame 3D position -> nearest neutral mesh vertex; that vertex's world position in every frame is the GT."""
import os, sys, json
sys.path.insert(0, "/scratch/niwri/review_renders/scripts"); sys.path.insert(0, "/project/6108553/niwri/wrap_script_ava256")
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
import mesh_utils
TOPO = Path("/project/6108553/niwri/wrap_script_ava256/face_topology.obj")
X = mesh_utils._extract_obj
def world_verts(actor_dir, fid):
    mesh_utils.ensure_extracted(actor_dir, "kinematic_tracking", frame_id=fid); mesh_utils.ensure_extracted(actor_dir, "head_pose", frame_id=fid)
    v = X.load_mesh_vertices(actor_dir, fid); hp = X.load_head_pose(actor_dir, fid)
    return v @ hp[:3, :3].T + hp[:3, 3]
def neutral_vertex_map(actor_dir, nfid, seeds_xyz):
    """seeds_xyz (N,3) world -> (vertex ids (N,), distance (N,))"""
    d, i = cKDTree(world_verts(actor_dir, nfid)).query(np.asarray(seeds_xyz)); return i, d

def gt_faces():
    """(F,3) faces indexing the 7306 kinematic_tracking vertices. NEVER use trimesh.load(TOPO).faces: it renumbers vertices by UV (5779)."""
    f = np.array([[int(t.split("/")[0]) - 1 for t in l.split()[1:4]] for l in open(TOPO) if l.startswith("f ")], dtype=np.int64)
    assert f.max() == 7305
    return f
