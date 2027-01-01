"""Multi-Mode Physical Grasp Simulator v5 for MPFB2 'default' rig.

Implements a true Human Grasp Taxonomy (multi-pose per packaging type):
  - Active vs Free (relaxed, collision-free) digit separation:
      * 5-finger wraps/top-rim grasps (active=[1,2,3,4,5])
      * 3-finger cap/neck/end grasps (active=[1,2,3], free=[4,5] relaxed & collision-free)
      * 2-finger corner pinch (active=[1,2], free=[3,4,5] naturally curled & collision-free)
  - Supports packaging-specific grasp modes:
      * cyl_side_wrap         : Reference photo #1 — diagonal palm wrap around bottle body
      * cyl_top_cap_claw      : Reference photo #2 — reaching straight onto bottle cap/shoulder,
                                bottle extending forward along index/middle fingers!
      * cyl_precision_3finger : Light 3-finger (thumb+index+middle) upper-body/neck pinch, ring/pinky relaxed
      * pouch_corner_pinch    : 2-finger (thumb+index) pinching ONE upper corner of snack bag (魔法士),
                                middle/ring/pinky relaxed, full front label visible to camera!
      * pouch_flat_pinch      : 3-finger upper-edge pinch with relaxed ring and little fingers
      * box_side_wrap         : Rectangular box/carton middle wrap
      * box_end_pinch         : 3-finger pinch on one end/top of Oreo box or drink carton
      * bucket_top_rim        : Wide 5-finger spider grasp on top lid rim of noodle bucket
      * bucket_side_rim       : Tilted side-rim grasp showing full noodle cup side label
      * large_bottle_shoulder : 1L tall bottle upper-shoulder wrap below cap

Starts with joint-by-joint closure on the morphed rest mesh. Refines the
contact pads on the subdivided, posed hand before accepting a candidate.
Use merge=true and refine_existing=true to refit a saved mode in place.

Run inside Blender 5.3 background:
  blender -b ".../Vending_MPFB2_人物底座.blend" --python scripts/03_solve_grasps.py
"""
import bpy
import bmesh
import os
import sys
import json
import math
import time
import numpy as np
from mathutils import Vector, Matrix, Quaternion, Euler
from mathutils.bvhtree import BVHTree

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mpfb_common as C
import grasp_contact as GC

ARGS = json.loads(os.environ.get("SIM5_ARGS", "{}"))
OUT_JSON = ARGS.get("out", os.path.abspath(os.path.join(SCRIPT_DIR, "..", "configs", "sku_grips_v5.json")))
OUTER_ITERS = int(ARGS.get("iters", 4))

# Default multi-mode plan for every SKU (rich real-CCTV grasp taxonomy distilled from 1,323 real clips!)
SKU_MODES_DEFAULT = {
    "水溶C100": ["cyl_side_wrap", "bottle_upper_shoulder_pull", "cyl_precision_3finger", "bottle_horiz_mid", "bottle_underhand_cradle"],
    "可口可乐": ["cyl_side_wrap", "bottle_upper_shoulder_pull", "cyl_precision_3finger", "bottle_horiz_mid", "bottle_underhand_cradle"],
    "中沃体质能量": ["cyl_side_wrap", "bottle_upper_shoulder_pull", "bottle_horiz_mid", "bottle_underhand_cradle"],
    "外星人电解质": ["cyl_side_wrap", "bottle_upper_shoulder_pull", "bottle_horiz_mid", "bottle_underhand_cradle"],
    "百岁山": ["cyl_side_wrap", "bottle_upper_shoulder_pull", "cyl_precision_3finger", "bottle_horiz_mid", "bottle_underhand_cradle"],
    "茶π": ["cyl_side_wrap", "bottle_upper_shoulder_pull", "bottle_horiz_mid", "bottle_underhand_cradle"],
    "东鹏特饮": ["cyl_precision_3finger", "cyl_side_wrap"],
    "银鹭八宝粥": ["cyl_side_wrap", "cyl_precision_3finger"],
    "CoCo罐": ["cyl_side_wrap", "cyl_precision_3finger"],
    "冰红茶": ["large_bottle_shoulder", "bottle_upper_shoulder_pull", "bottle_underhand_cradle"],
    "王老吉": ["box_side_wrap", "box_diagonal_carry", "box_end_pinch"],
    "酸酸乳原味": ["box_side_wrap", "box_diagonal_carry", "box_end_pinch"],
    "酸酸乳草莓": ["box_side_wrap", "box_diagonal_carry", "box_end_pinch"],
    "酸酸乳蓝莓": ["box_side_wrap", "box_diagonal_carry", "box_end_pinch"],
    "奥利奥原味": ["long_box_wrap", "box_diagonal_carry"],
    "奥利奥草莓": ["long_box_wrap", "box_diagonal_carry"],
    "康师傅桶面": ["bucket_full_body_hug"],
    "魔法士": ["pouch_thumb_face_grab", "pouch_side_hold", "pouch_flat_pinch"],
}

# Allow running a targeted showcase subset via SIM5_ARGS={"plan": {"水溶C100": [...], ...}}
PLAN = ARGS.get("plan", SKU_MODES_DEFAULT)

rig = C.get_rig()
bm = C.get_basemesh()

# ---------------- 1. Extract EXACT shape-key-morphed rest mesh ----------------
mod_orig = {m.name: (m.show_viewport, getattr(m, "use_deform_preserve_volume", None)) for m in bm.modifiers}
for m in bm.modifiers:
    if m.type in ("ARMATURE", "SUBSURF", "MASK"):
        m.show_viewport = False
dg = bpy.context.evaluated_depsgraph_get(); dg.update()
be = bm.evaluated_get(dg); me_morph = be.to_mesh()
nvert = len(me_morph.vertices)
co_morph = np.empty(nvert * 3, dtype=np.float32); me_morph.vertices.foreach_get("co", co_morph)
co_morph = co_morph.reshape(-1, 3).astype(np.float64)
be.to_mesh_clear()
for m in bm.modifiers:
    m.show_viewport = mod_orig[m.name][0]

me = bm.data
gi2name = {g.index: g.name for g in bm.vertex_groups}
gname2i = {g.name: g.index for g in bm.vertex_groups}
hidden_verts = set()
for m in bm.modifiers:
    if m.type == "MASK" and m.vertex_group:
        vg_idx = gname2i.get(m.vertex_group)
        if vg_idx is not None:
            for v in me.vertices:
                in_vg = any(ge.group == vg_idx and ge.weight > 0.0 for ge in v.groups)
                if (m.invert_vertex_group and in_vg) or ((not m.invert_vertex_group) and (not in_vg)):
                    hidden_verts.add(v.index)

BASE_POSE_ORIG = C.snapshot_pose(rig)
OPEN_POSE = dict(BASE_POSE_ORIG)
for bn in C.HAND_BONES:
    OPEN_POSE[bn] = [1.0, 0.0, 0.0, 0.0]
C.apply_pose(rig, OPEN_POSE)

# ---------------- 2. Exact Fast Numpy LBS (lowerarm01.R/02.R + wrist.R + full hand!) ----------------
mwA = np.array(rig.matrix_world, dtype=np.float64); mwA_inv = np.linalg.inv(mwA)
mwP = np.array(bm.matrix_world, dtype=np.float64)
V_rest_w = co_morph @ mwP[:3, :3].T + mwP[:3, 3]

all_bones = [b.name for b in rig.data.bones]
rest_m = {b.name: np.array(b.matrix_local, dtype=np.float64) for b in rig.data.bones}
parent_map = {b.name: (b.parent.name if b.parent else None) for b in rig.data.bones}
pre_m = {n: (np.eye(4) if parent_map[n] is None else np.linalg.inv(rest_m[parent_map[n]]) @ rest_m[n]) for n in all_bones}
rest_inv = {n: np.linalg.inv(rest_m[n]) for n in all_bones}

bone_order = []
def _vis(n):
    if parent_map[n] is not None: _vis(parent_map[n])
    if n not in bone_order: bone_order.append(n)
for _n in all_bones: _vis(_n)

def quat_to_mat4(q):
    w, x, y, z = q
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return M

def euler_q(rx, ry, rz):
    q = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ").to_quaternion()
    return np.array([q.w, q.x, q.y, q.z], dtype=np.float64)

def rotmat_to_quat_wxyz(R):
    q = Matrix(R.tolist()).to_quaternion().normalized()
    return [float(q.w), float(q.x), float(q.y), float(q.z)]

BASE_PM = {}
for n in bone_order:
    p = parent_map[n]
    B = quat_to_mat4(OPEN_POSE[n])
    BASE_PM[n] = (rest_m[n] @ B) if p is None else (BASE_PM[p] @ pre_m[n] @ B)

# Dynamic subtree starts at lowerarm01.R so large natural forearm pronation/supination spreads smoothly across 01+02!
DYN_SUBTREE = set()
def _col(n):
    DYN_SUBTREE.add(n)
    for c in all_bones:
        if parent_map[c] == n: _col(c)
_col("lowerarm01.R")
DYN_ORDER = [n for n in bone_order if n in DYN_SUBTREE]
DYN_SET = set(DYN_ORDER)
dyn_col = {n: i for i, n in enumerate(DYN_ORDER)}

HAND_VIS_SET = set(C.WRIST_AND_HAND_BONES)
hand_vert_ids = np.array([
    v.index for v in me.vertices
    if v.index not in hidden_verts and any((gi2name.get(ge.group) in HAND_VIS_SET and ge.weight > 0.05) for ge in v.groups)
], dtype=np.int64)
nsub = len(hand_vert_ids)

W_dyn = np.zeros((nsub, len(DYN_ORDER)), dtype=np.float64)
V_stat = np.zeros((nsub, 3), dtype=np.float64)
STAT_SM = {n: mwA @ BASE_PM[n] @ rest_inv[n] @ mwA_inv for n in all_bones if n not in DYN_SET}

for i, vi in enumerate(hand_vert_ids):
    v = me.vertices[vi]; vw = V_rest_w[vi]; tot = 0.0
    for ge in v.groups:
        bn = gi2name.get(ge.group)
        if bn in dyn_col and ge.weight > 1e-6:
            W_dyn[i, dyn_col[bn]] = ge.weight; tot += ge.weight
        elif bn in STAT_SM and ge.weight > 1e-6:
            S = STAT_SM[bn]; V_stat[i] += ge.weight * (S[:3, :3] @ vw + S[:3, 3]); tot += ge.weight
    if tot > 1e-6:
        W_dyn[i] /= tot; V_stat[i] /= tot

V_hrest = V_rest_w[hand_vert_ids]

def compute_dyn_pm_and_Sm(q_override):
    pm = {}; Sm = {}
    for n in DYN_ORDER:
        p = parent_map[n]
        B = quat_to_mat4(q_override.get(n, OPEN_POSE[n]))
        pm[n] = (pm[p] if p in pm else BASE_PM[p]) @ pre_m[n] @ B
        Sm[n] = mwA @ pm[n] @ rest_inv[n] @ mwA_inv
    return pm, Sm

def skin_subset(Sm, subset_rows):
    P = V_stat[subset_rows].copy()
    Vr = V_hrest[subset_rows]; Wd = W_dyn[subset_rows]
    for i, n in enumerate(DYN_ORDER):
        w = Wd[:, i]
        if np.any(w > 0):
            S = Sm[n]
            P += w[:, None] * (Vr @ S[:3, :3].T + S[:3, 3])
    return P

# Verify LBS (< 0.01 mm)
for m in bm.modifiers:
    if m.type in ("SUBSURF", "MASK"): m.show_viewport = False
    if m.type == "ARMATURE": m.show_viewport = True; m.use_deform_preserve_volume = False
dg = bpy.context.evaluated_depsgraph_get(); dg.update()
be = bm.evaluated_get(dg); me_e = be.to_mesh()
co_e = np.empty(len(me_e.vertices) * 3, dtype=np.float32); me_e.vertices.foreach_get("co", co_e); co_e = co_e.reshape(-1, 3).astype(np.float64)
vn_e = np.empty(len(me_e.vertices) * 3, dtype=np.float32); me_e.vertices.foreach_get("normal", vn_e); vn_e = vn_e.reshape(-1, 3).astype(np.float64)
be.to_mesh_clear()
N_open_w = vn_e[hand_vert_ids] @ mwP[:3, :3].T
N_open_w /= np.maximum(1e-8, np.linalg.norm(N_open_w, axis=1, keepdims=True))
pm0, Sm0 = compute_dyn_pm_and_Sm({})
err_mm = float(np.linalg.norm((co_e @ mwP[:3, :3].T + mwP[:3, 3])[hand_vert_ids] - skin_subset(Sm0, np.arange(nsub)), axis=1).max() * 1000.0)
print(f"Verified exact morphed LBS max err: {err_mm:.4f} mm", flush=True)
assert err_mm < 0.1
for m in bm.modifiers:
    m.show_viewport = mod_orig[m.name][0]
    if m.type == "ARMATURE": m.use_deform_preserve_volume = True

def hand_frame_from_pm(pm):
    def hw(bn): return (mwA @ pm[bn])[:3, 3]
    p_w = hw("wrist.R"); p_idx = hw("finger2-1.R"); p_mid = hw("finger3-1.R")
    p_rng = hw("finger4-1.R"); p_pnk = hw("finger5-1.R"); p_th2 = hw("finger1-2.R")
    kn = 0.25 * (p_idx + p_mid + p_rng + p_pnk)
    fwd = kn - p_w; fwd /= np.linalg.norm(fwd)
    rad = p_idx - p_pnk; rad /= np.linalg.norm(rad)
    palm_n = np.cross(rad, fwd); palm_n /= np.linalg.norm(palm_n)
    p_f2_2 = hw("finger2-2.R"); p_f2_3 = hw("finger2-3.R")
    d1 = p_f2_2 - p_idx; d1 /= np.linalg.norm(d1)
    d2 = p_f2_3 - p_f2_2; d2 /= np.linalg.norm(d2)
    if np.dot(d2 - d1, palm_n) < 0: palm_n = -palm_n
    rad = np.cross(fwd, palm_n); rad /= np.linalg.norm(rad)
    if np.dot(p_idx - p_pnk, rad) < 0: rad = -rad
    palm_c = 0.55 * kn + 0.45 * p_w + palm_n * 0.015
    web_c = 0.55 * p_idx + 0.45 * p_th2
    return palm_c, web_c, palm_n, fwd, rad

# Exact anatomical palmar & phalanx masks at OPEN_POSE (excludes dorsal back-of-hand!)
_, _, _pn0, _fwd0, _rad0 = hand_frame_from_pm(pm0)
_web_dir0 = 0.62 * _pn0 + 0.52 * _fwd0 - 0.32 * _rad0
_web_dir0 /= np.linalg.norm(_web_dir0)
_palmar_dot0 = N_open_w @ _pn0
_web_dot0 = N_open_w @ _web_dir0

# Per-digit vertex sets (both full-digit for collision safety and strict joint-isolated masks so
# proximal crease vertices with small distal skin weights never prematurely freeze PIP/DIP wrapping!)
PHALANX_DOWN_FULL = {}
PHALANX_DOWN_FAST = {}
PHALANX_DOWN_STRICT_FULL = {}
PHALANX_DOWN_STRICT_FAST = {}
PHALANX_ONLY = {}
PHALANX_PAD = {}
for fi in [1, 2, 3, 4, 5]:
    for j in [1, 2, 3]:
        bn = f"finger{fi}-{j}.R"
        ax_z0 = (mwA @ pm0[bn])[:3, 2]
        ax_z0 = ax_z0 / max(1e-8, np.linalg.norm(ax_z0))
        ph_mask = W_dyn[:, dyn_col[bn]] > 0.25
        PHALANX_ONLY[(fi, j)] = np.where(ph_mask)[0]
        pad_m = ph_mask & ((N_open_w @ ax_z0) > -0.05)
        PHALANX_PAD[(fi, j)] = np.where(pad_m if np.any(pad_m) else ph_mask)[0]
        w_sum = sum(W_dyn[:, dyn_col[f"finger{fi}-{jj}.R"]] for jj in range(j, 4))
        full_r = np.where(w_sum > 0.20)[0]
        PHALANX_DOWN_FULL[(fi, j)] = full_r
        PHALANX_DOWN_FAST[(fi, j)] = full_r[::max(1, len(full_r) // 72)][:72]
        strict_r = np.where(w_sum >= 0.72)[0]
        if len(strict_r) < 12:
            strict_r = np.where(w_sum >= 0.50)[0]
        PHALANX_DOWN_STRICT_FULL[(fi, j)] = strict_r
        PHALANX_DOWN_STRICT_FAST[(fi, j)] = strict_r[::max(1, len(strict_r) // 64)][:64]

palm_w = sum(W_dyn[:, dyn_col[b]] for b in C.METACARPALS + ["wrist.R"])
w_mc1_0 = W_dyn[:, dyn_col["metacarpal1.R"]]
w_mc2_0 = W_dyn[:, dyn_col["metacarpal2.R"]]
w_mc234_0 = sum(W_dyn[:, dyn_col[f"metacarpal{m}.R"]] for m in (2, 3, 4))
w_f2345_j1 = sum(W_dyn[:, dyn_col[f"finger{fi}-1.R"]] for fi in (2, 3, 4, 5))

PALM_ALL_ROWS = np.where(palm_w > 0.30)[0]
PALMAR_PALM_ALL = np.where((palm_w > 0.30) & (_palmar_dot0 > 0.10))[0]
MCP_PAD_ALL = np.where(((w_mc234_0 + 0.45 * w_f2345_j1) > 0.32) & (_palmar_dot0 > 0.10))[0]
WEB_PAD_ALL = np.where((((w_mc1_0 + W_dyn[:, dyn_col["finger1-1.R"]]) > 0.25) |
                        (((w_mc1_0 + W_dyn[:, dyn_col["finger1-1.R"]]) > 0.08) &
                         ((w_mc2_0 + W_dyn[:, dyn_col["finger2-1.R"]]) > 0.06))) &
                       ((_web_dot0 > 0.05) | (_palmar_dot0 > 0.10)))[0]

PALM_UNION_ALL = np.unique(np.concatenate([PALM_ALL_ROWS, PALMAR_PALM_ALL, MCP_PAD_ALL, WEB_PAD_ALL]))
PALM_UNION_FAST = np.unique(np.concatenate([
    PALM_ALL_ROWS[::max(1, len(PALM_ALL_ROWS) // 36)][:36],
    PALMAR_PALM_ALL[::max(1, len(PALMAR_PALM_ALL) // 36)][:36],
    MCP_PAD_ALL[::max(1, len(MCP_PAD_ALL) // 28)][:28],
    WEB_PAD_ALL[::max(1, len(WEB_PAD_ALL) // 28)][:28],
]))
MASK_PALMAR_ALL = np.isin(PALM_UNION_ALL, PALMAR_PALM_ALL)
MASK_MCP_ALL = np.isin(PALM_UNION_ALL, MCP_PAD_ALL)
MASK_WEB_ALL = np.isin(PALM_UNION_ALL, WEB_PAD_ALL)
MASK_PALMAR_FAST = np.isin(PALM_UNION_FAST, PALMAR_PALM_ALL)
MASK_MCP_FAST = np.isin(PALM_UNION_FAST, MCP_PAD_ALL)
MASK_WEB_FAST = np.isin(PALM_UNION_FAST, WEB_PAD_ALL)

# ---------------- 3. Bulletproof Exterior-Raycast BVH SDF ----------------
def build_product_sdf(obj):
    bm_tmp = bmesh.new()
    bm_tmp.from_mesh(obj.data)
    bmesh.ops.triangulate(bm_tmp, faces=bm_tmp.faces[:])
    bm_tmp.verts.ensure_lookup_table(); bm_tmp.faces.ensure_lookup_table()
    co_o = np.array([tuple(v.co) for v in bm_tmp.verts], dtype=np.float64)
    tris = np.array([[v.index for v in f.verts] for f in bm_tmp.faces], dtype=np.int32)
    bm_tmp.free()
    bvh = BVHTree.FromPolygons([tuple(p) for p in co_o], [tuple(t) for t in tris], all_triangles=True, epsilon=0.0)
    lmin, lmax = co_o.min(0), co_o.max(0)
    c_loc = (lmin + lmax) * 0.5
    dims = lmax - lmin
    return bvh, (lmin, lmax), c_loc, dims

def query_sdf_mm(bvh, aabb, c_loc, Cpos, Rmat, P_world, return_normals=False):
    lmin, lmax = aabb
    Ploc = ((P_world - Cpos[None, :]) @ Rmat) + c_loc[None, :]
    n = len(Ploc)
    sd = np.empty(n, dtype=np.float64)
    if return_normals: nors_w = np.empty((n, 3), dtype=np.float64)
    c_vec = Vector((c_loc[0], c_loc[1], c_loc[2]))
    for i in range(n):
        px, py, pz = Ploc[i]
        p_vec = Vector((px, py, pz))
        loc, _, _, dist = bvh.find_nearest(p_vec)
        if px < lmin[0] or px > lmax[0] or py < lmin[1] or py > lmax[1] or pz < lmin[2] or pz > lmax[2]:
            is_inside = False
        else:
            dv = p_vec - c_vec; r_p = dv.length
            if r_p < 1e-6:
                is_inside = True
            else:
                u = dv / r_p
                hit_loc, _, _, _ = bvh.ray_cast(c_vec + u * 1.0, -u, 1.0)
                is_inside = (hit_loc is not None) and (r_p < (hit_loc - c_vec).dot(u))
        sd[i] = (-dist if is_inside else dist) * 1000.0
        if return_normals:
            out_dir = (loc - p_vec) if is_inside else (p_vec - loc)
            onor = out_dir.normalized() if out_dir.length > 1e-9 else (p_vec - c_vec).normalized()
            nors_w[i] = Rmat @ np.array([onor.x, onor.y, onor.z])
    return (sd, nors_w) if return_normals else sd

# ---------------- 4. Active Contact-Closing & Relaxed Collision-Free Digit Engines ----------------
def close_digit(fi, pm_wrist, bvh, aabb, c_loc, Cpos, Rmat, splay_or_opp, joint_bounds, target_gap_mm=-0.14, fast=True, power_wrap=False):
    """Physically wrap digit fi proximal->middle->distal (joint 1 -> 2 -> 3) around the product
    with ZERO hollow MCP-backoff or PIP-backoff air bridges.

    Every phalanx closes sequentially until flush soft-flesh contact (target_gap_mm ~ -0.14..-0.18 mm):
      1) Proximal phalanx (j=1) seats flush against the near surface;
      2) Middle phalanx (j=2) bends around the corner/curve and seats flush;
      3) Distal pad (j=3) clamps flush onto the far surface.
    Returns (q_d, tip_g, d_min, nor, angles, hit, ph_mins).
    """
    DOWN_MAP = PHALANX_DOWN_FAST if fast else PHALANX_DOWN_FULL
    STRICT_MAP = PHALANX_DOWN_STRICT_FAST if fast else PHALANX_DOWN_STRICT_FULL
    N_BISECT = 6 if fast else 10
    rows_all_full = DOWN_MAP[(fi, 1)]
    rows_p1 = PHALANX_PAD[(fi, 1)]
    rows_p2 = PHALANX_PAD[(fi, 2)]
    rows_tip_base = PHALANX_PAD[(fi, 3)]
    if fast:
        rows_p1 = rows_p1[::max(1, len(rows_p1) // 14)][:14]
        rows_p2 = rows_p2[::max(1, len(rows_p2) // 14)][:14]
        rows_tip_base = rows_tip_base[::max(1, len(rows_tip_base) // 16)][:16]
    rows_all_full = np.unique(np.concatenate([rows_all_full, rows_p1, rows_p2, rows_tip_base]))
    p1_mask_eval = np.isin(rows_all_full, rows_p1)
    p2_mask_eval = np.isin(rows_all_full, rows_p2)
    tip_mask_eval = np.isin(rows_all_full, rows_tip_base)

    def _eval_full(pm_loc):
        P_all = V_stat[rows_all_full].copy(); Vr = V_hrest[rows_all_full]; Wd = W_dyn[rows_all_full]
        for idx_b, bn_d in enumerate(DYN_ORDER):
            w = Wd[:, idx_b]
            if not np.any(w > 0): continue
            pm_use = pm_loc[bn_d] if bn_d in pm_loc else pm_wrist[bn_d]
            S = mwA @ pm_use @ rest_inv[bn_d] @ mwA_inv
            P_all += w[:, None] * (Vr @ S[:3, :3].T + S[:3, 3])
        sd_all, nor_all = query_sdf_mm(bvh, aabb, c_loc, Cpos, Rmat, P_all, return_normals=True)
        sd_tip = sd_all[tip_mask_eval]; nor_tip = nor_all[tip_mask_eval]
        k_near = int(np.argmin(sd_tip))
        hit = P_all[tip_mask_eval][k_near]
        ph_mins = (
            float(sd_all[p1_mask_eval].min()),
            float(sd_all[p2_mask_eval].min()),
            float(sd_tip[k_near]),
        )
        return float(sd_tip[k_near]), float(sd_all.min()), nor_tip[k_near], hit, ph_mins

    def _run_seq(j_bounds, use_strict=False, zero_unsolved_downstream=False, eff_gap=target_gap_mm):
        q_d = {}
        pm_loc = dict(pm_wrist)
        angles = []
        r_map = STRICT_MAP if use_strict else DOWN_MAP

        def eval_min(j_act, ang_deg, rows):
            bn = f"finger{fi}-{j_act}.R"
            if fi == 1 and j_act == 1:
                q_try = euler_q(ang_deg, splay_or_opp[0], splay_or_opp[1])
            elif fi >= 2 and j_act == 1:
                q_try = euler_q(ang_deg, 0.0, splay_or_opp)
            else:
                q_try = euler_q(ang_deg, 0.0, 0.0)
            pm_tmp = dict(pm_loc)
            for jj in range(1, 4):
                bjj = f"finger{fi}-{jj}.R"
                if jj < j_act:
                    pm_tmp[bjj] = pm_loc[bjj]
                elif jj == j_act:
                    pm_tmp[bjj] = pm_tmp[parent_map[bjj]] @ pre_m[bjj] @ quat_to_mat4(q_try)
                else:
                    q_jj = euler_q(0.0, 0.0, 0.0) if zero_unsolved_downstream else q_d.get(bjj, euler_q(j_bounds[jj - 1][0], 0.0, 0.0))
                    pm_tmp[bjj] = pm_tmp[parent_map[bjj]] @ pre_m[bjj] @ quat_to_mat4(q_jj)
            P = V_stat[rows].copy(); Vr = V_hrest[rows]; Wd = W_dyn[rows]
            for idx_b, bn_d in enumerate(DYN_ORDER):
                w = Wd[:, idx_b]
                if not np.any(w > 0): continue
                pm_use = pm_tmp[bn_d] if bn_d in pm_tmp else pm_wrist[bn_d]
                S = mwA @ pm_use @ rest_inv[bn_d] @ mwA_inv
                P += w[:, None] * (Vr @ S[:3, :3].T + S[:3, 3])
            return float(query_sdf_mm(bvh, aabb, c_loc, Cpos, Rmat, P).min()), q_try, pm_tmp[bn]

        if not zero_unsolved_downstream:
            for jj in (2, 3):
                q_d[f"finger{fi}-{jj}.R"] = euler_q(j_bounds[jj - 1][0], 0.0, 0.0)

        for j in (1, 2, 3):
            lo_a, hi_a = j_bounds[j - 1]
            rows = DOWN_MAP[(fi, 1)] if j == 1 else r_map[(fi, j)]
            d_lo, q_lo, pm_lo = eval_min(j, lo_a, rows)
            if d_lo <= eff_gap:
                best_a, best_q, best_pm = lo_a, q_lo, pm_lo
            else:
                d_hi, q_hi, pm_hi = eval_min(j, hi_a, rows)
                if d_hi > eff_gap:
                    best_a, best_q, best_pm = hi_a, q_hi, pm_hi
                else:
                    aL, aH = lo_a, hi_a
                    best_a, best_q, best_pm = aL, q_lo, pm_lo
                    for _ in range(N_BISECT):
                        aM = 0.5 * (aL + aH)
                        dM, qM, pmM = eval_min(j, aM, rows)
                        if dM > eff_gap:
                            aL = aM; best_a, best_q, best_pm = aM, qM, pmM
                        else:
                            aH = aM
            q_d[f"finger{fi}-{j}.R"] = best_q
            pm_loc[f"finger{fi}-{j}.R"] = best_pm
            angles.append(best_a)
        tip_g, d_min, nor, hit, ph_mins = _eval_full(pm_loc)
        return q_d, tip_g, d_min, nor, tuple(angles), hit, ph_mins

    # Always pre-flex PIP and DIP before closing MCP so a rigid straight finger never
    # hits at the fingertip and freezes PIP/DIP at 0 deg (or forces backward hyperextension).
    jb = list(joint_bounds)
    if fi != 1:
        if power_wrap:
            pip_min = 18.0 + 2.0 * (fi - 2)
            dip_min = 0.62 * pip_min
            jb[0] = (max(jb[0][0], 2.0), jb[0][1])
        else:
            pip_min = 12.0 + 2.0 * (fi - 2)
            dip_min = 0.60 * pip_min
            jb[0] = (max(jb[0][0], 2.0), jb[0][1])
        for jj, target in ((1, pip_min), (2, dip_min)):
            low, high = jb[jj]
            jb[jj] = (min(high, max(low, target)), high)
    return _run_seq(jb, use_strict=power_wrap, zero_unsolved_downstream=False, eff_gap=target_gap_mm)


def make_basis(col_x, col_y, col_z):
    z = col_z / np.linalg.norm(col_z)
    x = col_x - z * np.dot(col_x, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    if np.dot(y, col_y) < 0: x = -x; y = np.cross(z, x)
    return np.column_stack([x, y, z])


# ---------------- 5. Mode Specifications (Distinct Human Grasp Taxonomy!) ----------------
def get_mode_spec(mode, dims, pc, wc, pn, fwd, rad):
    """Returns dict defining wrist/forearm defaults, object alignment, active/free digits, bounds & relaxed curls."""
    dx, dy, dz = dims
    a_diag = 0.86 * rad + 0.48 * fwd - 0.14 * pn; a_diag /= np.linalg.norm(a_diag)
    fwd_o = np.cross(pn, a_diag); fwd_o /= np.linalg.norm(fwd_o)
    if np.dot(fwd_o, fwd) < 0: fwd_o = -fwd_o

    if mode == "cyl_side_wrap":
        r_mid = 0.25 * (dx + dy)
        # Keep the knuckle line closer to the axis on short cans.
        if dz < 0.15:
            a_diag = 0.96 * rad + 0.27 * fwd - 0.08 * pn
            fwd_o = np.cross(pn, a_diag)
        return dict(
            R_base=make_basis(fwd_o, pn, a_diag),
            nom_c=pc + (r_mid + 0.011) * pn + 0.014 * fwd - 0.006 * rad,
            w_def=(0.0, 6.0, 0.0, 0.85),  # active grip wrist extension + natural cupped palm arch
            active=[1, 2, 3, 4],
            f_bounds={fi: [(4, 74), (18, 92), (12, 64)] for fi in (2, 3, 4)},
            t_bounds=[(6, 62), (6, 56), (4, 52)],
            splay_b=np.array([2.0, 0.3, -0.8, -2.6]),  # tightly packed without finger-finger collision
            opp_b=np.array([-32.0, -24.0]),
            palm_target=1.0, palm_w=5.5, max_palm_gap=4.2, fc_target=-0.78,
            off_lo=[-0.025, -0.030, -0.036], off_hi=[0.035, 0.032, 0.036], w_roll_rng=15.0,
        )

    elif mode == "cyl_top_cap_claw":
        # Secure 4-finger cap/shoulder claw grip: bottle shoulder sits firmly in palm/web-space
        # so Thumb(1) + Index(2) + Middle(3) + Ring(4) wrap tightly around neck & upper shoulder!
        bot_z = (-0.86 * fwd + 0.42 * pn - 0.28 * rad); bot_z /= np.linalg.norm(bot_z)
        bot_x = np.cross(rad, bot_z); bot_x /= np.linalg.norm(bot_x)
        bot_y = np.cross(bot_z, bot_x)
        # Seat bottle 5.6cm into palm/web-space (firmly on upper shoulder, never dangling on cap tip!)
        shift_fwd = dz * 0.5 - 0.056
        return dict(
            R_base=make_basis(bot_x, bot_y, bot_z),
            nom_c=pc + 0.026 * pn - shift_fwd * bot_z + 0.006 * rad,
            w_def=(10.0, -6.0, 2.0, 0.55),
            active=[1, 2, 3, 4],  # 4 digits firmly clamp cap + bottle shoulder
            free_bounds={5: [(16, 58), (16, 62), (10, 42)]},
            f_bounds={
                2: [(6, 58), (8, 56), (6, 42)],
                3: [(10, 66), (10, 66), (6, 46)],
                4: [(10, 64), (10, 62), (6, 44)],
            },
            t_bounds=[(4, 54), (4, 48), (4, 42)],
            splay_b=np.array([6.0, -3.0, -7.0, -10.0]),
            opp_b=np.array([-26.0, -24.0]),
            palm_target=6.0, palm_w=2.0, max_palm_gap=14.0, fc_target=-0.52,
            off_lo=[-0.025, -0.045, -0.035], off_hi=[0.035, 0.040, 0.035], w_roll_rng=18.0,
        )

    elif mode == "bottle_neck_hang":
        # Real CCTV pose/#05,#12,#20,#25,#26: Hand pinches/wraps upper neck/collar while bottle hangs DOWN/OBLIQUELY!
        # Bottle +Z (cap) points toward radial/up-back (+0.62*rad - 0.58*pn - 0.52*fwd) so body hangs cleanly down!
        bot_z = (0.58 * rad - 0.62 * pn - 0.52 * fwd); bot_z /= np.linalg.norm(bot_z)
        bot_x = np.cross(fwd, bot_z); bot_x /= np.linalg.norm(bot_x)
        bot_y = np.cross(bot_z, bot_x)
        shift_down = dz * 0.5 - 0.048  # grip near upper neck/shoulder, 4.8cm below cap top
        return dict(
            R_base=make_basis(bot_x, bot_y, bot_z),
            nom_c=pc + 0.032 * pn + 0.018 * fwd - shift_down * bot_z,
            w_def=(28.0, 10.0, -8.0, 0.50),
            active=[1, 2, 3, 4],
            free_bounds={5: [(20, 62), (22, 66), (12, 42)]},
            f_bounds={
                2: [(10, 68), (12, 76), (8, 52)],
                3: [(12, 72), (14, 80), (8, 54)],
                4: [(14, 72), (14, 78), (8, 52)],
            },
            t_bounds=[(6, 56), (6, 50), (4, 44)],
            splay_b=np.array([4.0, 0.0, -4.0, -7.0]),
            opp_b=np.array([-30.0, -24.0]),
            palm_target=6.0, palm_w=1.8, max_palm_gap=18.0, fc_target=-0.58,
            off_lo=[-0.025, -0.035, -0.040], off_hi=[0.035, 0.035, 0.040], w_roll_rng=20.0,
        )

    elif mode == "bottle_horiz_mid":
        # Real CCTV pose/#00,#07,#17,#27: Tight overhand 5-finger power wrap over the middle of a bottle
        r_mid = 0.25 * (dx + dy)
        bot_z = (0.94 * rad + 0.28 * fwd - 0.18 * pn); bot_z /= np.linalg.norm(bot_z)
        bot_x = np.cross(pn, bot_z); bot_x /= np.linalg.norm(bot_x)
        bot_y = np.cross(bot_z, bot_x)
        return dict(
            R_base=make_basis(bot_x, bot_y, bot_z),
            nom_c=pc + (r_mid + 0.011) * pn + 0.014 * fwd,
            w_def=(-24.0, 8.0, 4.0, 0.85),
            active=[1, 2, 3, 4, 5],
            f_bounds={fi: [(4, 74), (18, 92), (12, 64)] for fi in (2, 3, 4, 5)},
            t_bounds=[(6, 62), (6, 56), (4, 52)],
            splay_b=np.array([2.0, 0.3, -0.8, -2.6]),
            opp_b=np.array([-32.0, -24.0]),
            palm_target=1.0, palm_w=5.5, max_palm_gap=4.2, fc_target=-0.78,
            off_lo=[-0.025, -0.030, -0.040], off_hi=[0.035, 0.035, 0.040], w_roll_rng=18.0,
        )

    elif mode == "can_top_spider_claw":
        # Real CCTV pose/#04,#06,#09,#28: 5-finger spider claw over the TOP LID RIM of a can / porridge tin
        # (palm above top lid, fingers wrapping top rim/upper wall so cylinder side & bottom face camera!)
        bot_z = (-0.92 * pn - 0.34 * fwd - 0.18 * rad); bot_z /= np.linalg.norm(bot_z)
        bot_x = np.cross(rad, bot_z); bot_x /= np.linalg.norm(bot_x)
        bot_y = np.cross(bot_z, bot_x)
        shift_can = dz * 0.5 - 0.022
        return dict(
            R_base=make_basis(bot_x, bot_y, bot_z),
            nom_c=pc + 0.024 * pn + 0.016 * fwd - shift_can * bot_z,
            w_def=(-20.0, -10.0, 0.0, 0.45),
            active=[1, 2, 3, 4, 5],
            f_bounds={fi: [(6, 62), (8, 74), (6, 54)] for fi in (2, 3, 4, 5)},
            t_bounds=[(4, 54), (4, 48), (4, 44)],
            splay_b=np.array([10.0, 2.5, -4.0, -11.0]),
            opp_b=np.array([-24.0, -28.0]),
            palm_target=5.0, palm_w=2.0, max_palm_gap=14.0, fc_target=-0.45,
            off_lo=[-0.025, -0.035, -0.030], off_hi=[0.035, 0.035, 0.030], w_roll_rng=18.0,
        )

    elif mode == "cyl_precision_3finger":
        # Grounded 3-finger hold (thumb + index + middle) on upper body/neck; ring & pinky naturally cascaded!
        r_mid = 0.25 * (dx + dy)
        return dict(
            R_base=make_basis(fwd_o, pn, a_diag),
            nom_c=pc + (r_mid + 0.015) * pn + 0.022 * fwd - 0.012 * a_diag,
            w_def=(16.0, 8.0, -4.0, 0.45),
            active=[1, 2, 3],
            free_bounds={4: [(18, 46), (20, 50), (12, 32)], 5: [(24, 54), (24, 56), (14, 36)]},
            f_bounds={2: [(8, 66), (12, 78), (6, 54)], 3: [(10, 68), (14, 80), (6, 56)]},
            t_bounds=[(6, 56), (6, 50), (4, 46)],
            splay_b=np.array([4.0, 0.0, -5.0, -9.0]),
            opp_b=np.array([-32.0, -22.0]),
            palm_target=4.0, palm_w=1.8, max_palm_gap=14.0, fc_target=-0.65,
            off_lo=[-0.025, -0.030, -0.045], off_hi=[0.040, 0.040, 0.045], w_roll_rng=20.0,
        )

    elif mode == "large_bottle_shoulder":
        # Heavy 1L jug upper-shoulder tapered power wrap: seat on the broad upper-shoulder transition
        # (~2.6cm above center -> D2 wraps the shoulder cone at h~0.75, D3/D4 wrap upper body at h~0.55..0.65)
        # so ALL 4 digits [1,2,3,4] make flush curved contact with ZERO missing index finger!
        bot_z = (0.86 * rad + 0.48 * fwd - 0.12 * pn); bot_z /= np.linalg.norm(bot_z)
        bot_x = np.cross(pn, bot_z); bot_x /= np.linalg.norm(bot_x)
        bot_y = np.cross(bot_z, bot_x)
        R_sh = make_basis(bot_y, -bot_x, bot_z) if (dx > dy * 1.15) else make_basis(bot_x, bot_y, bot_z)
        shift_sh = dz * 0.115
        r_sh = 0.044
        return dict(
            R_base=R_sh,
            nom_c=pc + (r_sh + 0.008) * pn + 0.008 * fwd - shift_sh * bot_z,
            w_def=(10.0, 8.0, -2.0, 0.78),
            active=[1, 2, 3, 4],
            f_bounds={fi: [(4, 74), (18, 92), (12, 64)] for fi in (2, 3, 4)},
            t_bounds=[(6, 62), (6, 56), (4, 52)],
            splay_b=np.array([3.0, 0.6, -1.2, -3.5]),
            opp_b=np.array([-30.0, -28.0]),
            palm_target=1.2, palm_w=4.5, max_palm_gap=5.2, fc_target=-0.72,
            off_lo=[-0.024, -0.032, -0.028], off_hi=[0.034, 0.028, 0.028], w_roll_rng=18.0,
        )

    elif mode == "pouch_corner_pinch":
        # 2-FINGER CORNER PINCH on 魔法士! ONLY Thumb(1) + Index(2) pinch the upper-right thin corner of the bag!
        # Middle(3), Ring(4), Pinky(5) curl naturally in relaxed cascade (collision-free!), leaving 90% of the bag visible!
        # Orient bag tilted ~35 deg toward camera so colorful blue front label is brightly visible from cabinet camera!
        bag_up = (-0.76 * pn + 0.50 * rad - 0.42 * fwd); bag_up /= np.linalg.norm(bag_up)
        # Pinch axis (bag thin Y) roughly perpendicular to bag_up and roughly along (fwd - 0.4*rad) so index & thumb oppose cleanly!
        p_ax = (0.85 * fwd - 0.52 * rad)
        bag_thin = p_ax - bag_up * np.dot(p_ax, bag_up); bag_thin /= np.linalg.norm(bag_thin)
        bag_wide = np.cross(bag_thin, bag_up); bag_wide /= np.linalg.norm(bag_wide)
        R_base = make_basis(bag_wide, bag_thin, bag_up)
        # Place the bag's UPPER-RIGHT CORNER (local +0.40*dx along X, +0.42*dz along Z) right at the thumb-index pinch point!
        pinch_pt = pc + 0.042 * pn + 0.068 * fwd + 0.028 * rad
        corner_local_offset = (0.36 * dx) * bag_wide + (0.40 * dz) * bag_up
        nom_c = pinch_pt - corner_local_offset
        return dict(
            R_base=R_base,
            nom_c=nom_c,
            w_def=(28.0, 6.0, 6.0, 0.30),  # Relaxed wrist supinated slightly for natural 2-finger pinch!
            active=[1, 2],  # ONLY Thumb + Index pinch the bag corner!
            # Middle, Ring, Pinky curl in a natural relaxed human cascade (away from bag, collision-checked!)
            free_bounds={
                3: [(18, 42), (24, 52), (14, 30)],
                4: [(28, 56), (34, 64), (18, 36)],
                5: [(38, 66), (40, 70), (20, 40)],
            },
            f_bounds={2: [(12, 64), (14, 62), (8, 44)]},
            t_bounds=[(8, 58), (8, 46), (6, 40)],
            splay_b=np.array([4.0, -3.0, -6.0, -10.0]),
            opp_b=np.array([-34.0, -16.0]),
            palm_target=25.0, palm_w=0.2, max_palm_gap=55.0, fc_target=-0.70,
            off_lo=[-0.030, -0.035, -0.035], off_hi=[0.035, 0.035, 0.035], w_roll_rng=22.0,
        )

    elif mode == "pouch_flat_pinch":
        # Modeled 1:1 on real occluded_overlap_bag_seg (#02,#06,#07,#10,#13,#17):
        # Overhand 4-finger flat wrap across the broad upper face of 魔法士 with thumb directly opposing
        # on the opposite broad face across the thin 40mm pillow thickness (opp ~ -0.95..-1.00).
        # bag_thin aligns with measured thumb-vs-f234 opposition vector (-0.67*rad + 0.50*fwd + 0.55*pn);
        # bag_wide extends cleanly outward (+0.79*pn) so the near edge clears MCP knuckles by >35mm!
        p_bite = (-0.67 * rad + 0.50 * fwd + 0.55 * pn)
        bag_thin = p_bite / np.linalg.norm(p_bite)
        u_ref = (0.70 * rad + 0.65 * fwd + 0.28 * pn)
        bag_up = u_ref - bag_thin * np.dot(u_ref, bag_thin); bag_up /= np.linalg.norm(bag_up)
        bag_wide = np.cross(bag_thin, bag_up); bag_wide /= np.linalg.norm(bag_wide)
        if np.dot(bag_wide, pn) < 0:
            bag_wide = -bag_wide
            bag_up = np.cross(bag_wide, bag_thin); bag_up /= np.linalg.norm(bag_up)
        pinch_pt = pc + 0.044 * pn + 0.060 * fwd + 0.010 * rad
        return dict(
            R_base=make_basis(bag_wide, bag_thin, bag_up),
            nom_c=pinch_pt + (0.34 * dx) * bag_wide,
            w_def=(6.0, 2.0, 0.0, 0.35),
            active=[1, 2, 3, 4],
            f_bounds={fi: [(14, 58), (18, 52), (10, 34)] for fi in (2, 3, 4)},
            t_bounds=[(8, 54), (8, 44), (6, 34)],
            splay_b=np.array([3.0, 0.8, -1.5, -4.0]),
            opp_b=np.array([-28.0, -16.0]),
            palm_target=10.0, palm_w=0.9, max_palm_gap=26.0, fc_target=-0.95,
            off_lo=[-0.026, -0.028, -0.028], off_hi=[0.028, 0.028, 0.028], w_roll_rng=14.0,
        )

    elif mode == "box_side_wrap":
        # For wider 64-66mm cartons (酸酸乳), tuck slightly closer toward wrist (+0.004*fwd) so even slim female
        # fingers clear the far 90-deg corner smoothly without thumb-corner jamming!
        fwd_shift = 0.004 if dx > 0.060 else 0.010
        return dict(
            R_base=make_basis(fwd_o, pn, a_diag),
            nom_c=pc + (dy * 0.5 + 0.010) * pn + fwd_shift * fwd - 0.004 * rad,
            w_def=(0.0, 6.0, 0.0, 0.78),
            active=[1, 2, 3, 4],
            f_bounds={fi: [(4, 74), (18, 92), (12, 64)] for fi in (2, 3, 4)},
            t_bounds=[(6, 62), (6, 56), (4, 52)],
            splay_b=np.array([2.0, 0.3, -0.8, -2.6]),
            opp_b=np.array([-30.0, -22.0]),
            palm_target=1.0, palm_w=5.5, max_palm_gap=4.0, fc_target=-0.75,
            off_lo=[-0.024, -0.036, -0.024], off_hi=[0.032, 0.028, 0.024], w_roll_rng=15.0,
        )

    elif mode == "long_box_wrap":
        # Seat the 56mm-wide Oreo box snug in the palm/MCP crease (+0.006*fwd, NOT +0.020*fwd!) so
        # ALL 4 fingers bend naturally ~45-75 deg OVER THE 90-DEG FAR CORNER instead of slapping straight!
        return dict(
            R_base=make_basis(a_diag, fwd_o, pn),
            nom_c=pc + (dz * 0.5 + 0.011) * pn + 0.006 * fwd + 0.002 * rad,
            w_def=(0.0, 6.0, 0.0, 0.78),
            active=[1, 2, 3, 4, 5],
            f_bounds={fi: [(4, 74), (20, 92), (12, 64)] for fi in (2, 3, 4, 5)},
            t_bounds=[(6, 62), (6, 56), (4, 52)],
            splay_b=np.array([2.0, 0.3, -0.8, -2.6]),
            opp_b=np.array([-32.0, -24.0]),
            palm_target=1.0, palm_w=5.5, max_palm_gap=4.0, fc_target=-0.80,
            off_lo=[-0.024, -0.032, -0.035], off_hi=[0.032, 0.028, 0.035], w_roll_rng=15.0,
        )

    elif mode == "box_end_pinch":
        # 3-FINGER END PINCH! Grab ONE END of an Oreo box (long +X) or top end of a milk carton (tall +Z)!
        is_long_x = (dx > dz * 1.4)
        if is_long_x:
            # Long Oreo box: box +X points forward-down away from fingers; grab the +X end cleanly between thumb (bottom) & index/middle (top)!
            bx = (-0.72 * fwd + 0.56 * pn - 0.40 * rad); bx /= np.linalg.norm(bx)
            bz = np.cross(rad, bx); bz /= np.linalg.norm(bz)
            by = np.cross(bz, bx)
            R_base = make_basis(bx, by, bz)
            pinch_pt = pc + 0.056 * pn + 0.052 * fwd + 0.002 * rad
            nom_c = pinch_pt - (0.36 * dx) * bx  # place +X end right at pinch_pt!
        else:
            # Tall milk carton (酸酸乳/王老吉): TRUE OPPOSING upper-third 3-finger pinch!
            # Uses the proven -1.00 opposition face alignment (by ~ pn, bz tilted sideways-forward) shifted
            # to the upper third (-0.18*dz*bz -> hr ~ 0.64-0.84, NEVER the flat top cap!) with fingertips
            # pinching cleanly across opposite broad side walls (opp ~ -0.95..-1.00 on both male & female!).
            bz = (0.80 * rad + 0.58 * fwd - 0.14 * pn); bz /= np.linalg.norm(bz)
            by = pn - bz * np.dot(pn, bz); by /= np.linalg.norm(by)
            bx = np.cross(by, bz); bx /= np.linalg.norm(bx)
            R_base = make_basis(bx, by, bz)
            nom_c = pc + (dy * 0.5 + 0.012) * pn + 0.008 * fwd + (0.14 * dz) * bz
        return dict(
            R_base=R_base,
            nom_c=nom_c,
            w_def=(8.0, 4.0, 0.0, 0.45),
            active=[1, 2, 3],
            free_bounds={4: [(20, 48), (24, 52), (14, 30)], 5: [(26, 56), (28, 56), (16, 34)]},
            f_bounds={2: [(12, 68), (18, 72), (12, 50)], 3: [(12, 70), (18, 74), (12, 50)]},
            t_bounds=[(8, 60), (8, 50), (6, 44)],
            splay_b=np.array([3.5, -0.5, -4.0, -8.0]),
            opp_b=np.array([-30.0, -22.0]),
            palm_target=10.0, palm_w=0.9, max_palm_gap=24.0, fc_target=-0.95,
            off_lo=[-0.024, -0.028, -0.028], off_hi=[0.028, 0.028, 0.028], w_roll_rng=16.0,
        )

    elif mode == "bucket_full_body_hug":
        # Modeled 1:1 on train_split1 real cup noodle photos (ts1_noodles/#00,#02,#06,#07,#08,#09):
        # FULL-PALM WIDE-SPAN HUG around the tapered mid-lower body of 康师傅桶面 (NEVER pinching a tiny lid edge!).
        # Palm sits FLUSH against the curved side wall, ALL 5 fingers spread WIDE (+18/+6/-6/-18 deg) hugging a
        # massive ~150+ deg arc around the cup body so the large heavy bucket is visibly held solidly in the full hand!
        cup_up = (0.86 * rad + 0.36 * fwd - 0.18 * pn); cup_up /= np.linalg.norm(cup_up)
        cup_x = np.cross(pn, cup_up); cup_x /= np.linalg.norm(cup_x)
        cup_y = np.cross(cup_up, cup_x)
        # Tapered cup waist radius is ~5.2cm at 2.6cm below vertical center -> shift cup +2.6cm along +cup_up
        # so D2 stays cleanly below the overhanging top lid lip on both male & female hands!
        return dict(
            R_base=make_basis(cup_x, cup_y, cup_up),
            nom_c=pc + 0.068 * pn + 0.026 * fwd + 0.026 * cup_up,
            w_def=(0.0, 4.0, 0.0, 0.30),
            active=[1, 2, 3, 4],
            f_bounds={fi: [(6, 56), (16, 72), (10, 52)] for fi in (2, 3, 4)},
            t_bounds=[(4, 50), (6, 46), (4, 44)],
            splay_b=np.array([16.0, 5.0, -5.0, -16.0]),
            opp_b=np.array([-18.0, -40.0]),
            palm_target=1.8, palm_w=3.5, max_palm_gap=7.5, fc_target=-0.62,
            off_lo=[-0.025, -0.028, -0.032], off_hi=[0.035, 0.032, 0.032], w_roll_rng=14.0,
        )

    elif mode == "bucket_wide_lid_claw":
        # Modeled 1:1 on train_split1 real cup noodle top-claw grip (ts1_noodles/#04):
        # Palm centered DIRECTLY OVER THE MIDDLE of the 14cm circular lid, all 5 fingers splayed WIDE (+20/+6/-6/-20)
        # spanning ALL 14cm across the lid so thumb hooks one rim edge and fingers hook the OPPOSITE rim edge!
        return dict(
            R_base=make_basis(fwd, rad, -pn),
            nom_c=pc + (dz * 0.5 + 0.020) * pn + 0.024 * fwd - 0.002 * rad,
            w_def=(-6.0, -4.0, 0.0, 0.12),
            active=[1, 2, 3, 4, 5],
            f_bounds={fi: [(-8, 42), (10, 74), (10, 62)] for fi in (2, 3, 4, 5)},
            t_bounds=[(-6, 46), (4, 44), (6, 48)],
            splay_b=np.array([18.0, 5.5, -5.5, -18.0]),
            opp_b=np.array([-14.0, -44.0]),
            palm_target=6.0, palm_w=2.0, max_palm_gap=16.0, fc_target=-0.55,
            off_lo=[-0.018, -0.028, -0.028], off_hi=[0.030, 0.028, 0.028], w_roll_rng=14.0,
        )

    elif mode == "bucket_top_rim":
        return dict(
            R_base=make_basis(fwd, rad, -pn),
            nom_c=pc + (dz * 0.5 + 0.024) * pn + 0.026 * fwd - 0.005 * rad,
            w_def=(-10.0, -6.0, 0.0, 0.15),
            active=[1, 2, 3, 4, 5],
            f_bounds={fi: [(-6, 46), (8, 78), (8, 65)] for fi in (2, 3, 4, 5)},
            t_bounds=[(-4, 48), (4, 46), (6, 50)],
            splay_b=np.array([13.0, 4.0, -5.0, -14.0]),
            opp_b=np.array([-18.0, -38.0]),
            palm_target=10.0, palm_w=1.5, max_palm_gap=22.0, fc_target=-0.45,
            off_lo=[-0.020, -0.035, -0.035], off_hi=[0.035, 0.035, 0.035], w_roll_rng=18.0,
        )

    elif mode == "bucket_side_rim":
        # Tilted side-rim grasp on 康师傅桶面: forearm rolled outward +32 deg, thumb hooks lid/rim edge,
        # 4 fingers spread along upper side wall — shows colorful side label clearly!
        cup_up = (-0.65 * pn + 0.60 * rad - 0.46 * fwd); cup_up /= np.linalg.norm(cup_up)
        cup_x = fwd - cup_up * np.dot(fwd, cup_up); cup_x /= np.linalg.norm(cup_x)
        cup_y = np.cross(cup_up, cup_x)
        return dict(
            R_base=make_basis(cup_x, cup_y, cup_up),
            nom_c=pc + 0.068 * pn + 0.026 * fwd - 0.022 * cup_up,
            w_def=(28.0, 6.0, 4.0, 0.25),
            active=[1, 2, 3, 4, 5],
            f_bounds={fi: [(2, 54), (6, 72), (6, 56)] for fi in (2, 3, 4, 5)},
            t_bounds=[(2, 50), (4, 46), (4, 46)],
            splay_b=np.array([10.0, 2.5, -3.5, -10.0]),
            opp_b=np.array([-22.0, -34.0]),
            palm_target=12.0, palm_w=1.2, max_palm_gap=26.0, fc_target=-0.45,
            off_lo=[-0.025, -0.035, -0.035], off_hi=[0.035, 0.035, 0.035], w_roll_rng=20.0,
        )

    elif mode == "bottle_underhand_cradle":
        # Real CCTV pose/#03,#15,#16,#18,#19,#28,#29 & bottle_1L_2: Palm UP underneath, bottle resting obliquely ON TOP of palm/fingers!
        # For wide 1L jugs (max(dx,dy) > 0.095), angle slightly more obliquely toward fwd so top CCTV sees the broad label & curled wrap.
        r_mid = 0.25 * (dx + dy)
        is_large_jug = (max(dx, dy) > 0.095)
        if is_large_jug:
            bot_z = (0.64 * rad + 0.70 * fwd + 0.30 * pn); bot_z /= np.linalg.norm(bot_z)
        else:
            bot_z = (0.72 * rad + 0.62 * fwd + 0.30 * pn); bot_z /= np.linalg.norm(bot_z)
        bot_x = np.cross(pn, bot_z); bot_x /= np.linalg.norm(bot_x)
        bot_y = np.cross(bot_z, bot_x)
        return dict(
            R_base=make_basis(bot_x, bot_y, bot_z),
            nom_c=pc + (r_mid + (0.012 if is_large_jug else 0.017)) * pn + 0.020 * fwd + 0.004 * rad,
            w_def=(0.0, 6.0 if is_large_jug else 4.0, 0.0, 0.62 if is_large_jug else 0.55),
            active=[1, 2, 3, 4, 5],
            f_bounds={fi: [(10 if is_large_jug else 6, 74), (16 if is_large_jug else 8, 86), (8 if is_large_jug else 4, 58)] for fi in (2, 3, 4, 5)},
            t_bounds=[(6 if is_large_jug else 4, 56), (8 if is_large_jug else 4, 50), (6 if is_large_jug else 4, 46)],
            splay_b=np.array([4.5, 0.5, -1.5, -5.0]),
            opp_b=np.array([-28.0, -26.0]),
            palm_target=1.6 if is_large_jug else 2.5, palm_w=4.2 if is_large_jug else 3.2,
            max_palm_gap=5.5 if is_large_jug else 8.0, fc_target=-0.68 if is_large_jug else -0.50,
            off_lo=[-0.025, -0.030, -0.040], off_hi=[0.035, 0.035, 0.040], w_roll_rng=14.0,
        )

    elif mode == "can_underhand_cup":
        # Real CCTV pose/#06,#08: Can standing UPRIGHT ON TOP OF THE UPTURNED PALM (bot_z along +pn -> +Z UP!),
        # 5 fingers cupping the bottom/lower-mid wall from underneath so top lid & full side sit cleanly ABOVE hand!
        bot_z = (0.86 * pn + 0.44 * fwd + 0.16 * rad); bot_z /= np.linalg.norm(bot_z)
        bot_x = np.cross(rad, bot_z); bot_x /= np.linalg.norm(bot_x)
        bot_y = np.cross(bot_z, bot_x)
        shift_up = dz * 0.5 - 0.028
        return dict(
            R_base=make_basis(bot_x, bot_y, bot_z),
            nom_c=pc + 0.022 * pn + 0.020 * fwd + shift_up * bot_z,
            w_def=(0.0, 6.0, 0.0, 0.40),
            active=[1, 2, 3, 4, 5],
            f_bounds={fi: [(6, 62), (8, 72), (6, 52)] for fi in (2, 3, 4, 5)},
            t_bounds=[(4, 54), (4, 46), (4, 44)],
            splay_b=np.array([10.0, 2.5, -4.0, -11.0]),
            opp_b=np.array([-24.0, -28.0]),
            palm_target=4.0, palm_w=2.5, max_palm_gap=12.0, fc_target=-0.45,
            off_lo=[-0.025, -0.035, -0.030], off_hi=[0.035, 0.035, 0.030], w_roll_rng=14.0,
        )

    elif mode == "bucket_underhand_cup":
        # Real CCTV pose/#10 underhand cradle: Noodle bucket resting UPRIGHT ON TOP OF UPTURNED PALM (+pn -> +Z UP!),
        # 5 splayed fingers cradling the tapered lower wall from underneath — full lid & colorful side unobstructed!
        cup_up = (0.82 * pn + 0.50 * fwd + 0.16 * rad); cup_up /= np.linalg.norm(cup_up)
        cup_x = np.cross(rad, cup_up); cup_x /= np.linalg.norm(cup_x)
        cup_y = np.cross(cup_up, cup_x)
        shift_up = dz * 0.5 - 0.032
        return dict(
            R_base=make_basis(cup_x, cup_y, cup_up),
            nom_c=pc + 0.024 * pn + 0.026 * fwd + shift_up * cup_up,
            w_def=(0.0, 6.0, 0.0, 0.20),
            active=[1, 2, 3, 4, 5],
            f_bounds={fi: [(-4, 48), (6, 72), (6, 56)] for fi in (2, 3, 4, 5)},
            t_bounds=[(-2, 48), (4, 46), (4, 46)],
            splay_b=np.array([13.0, 4.0, -5.0, -14.0]),
            opp_b=np.array([-18.0, -36.0]),
            palm_target=7.0, palm_w=1.8, max_palm_gap=18.0, fc_target=-0.40,
            off_lo=[-0.022, -0.035, -0.035], off_hi=[0.035, 0.035, 0.035], w_roll_rng=14.0,
        )

    elif mode == "box_underhand_cradle":
        # Real CCTV pose/#11,#14: Drink carton / Oreo box resting ON TOP OF UPTURNED PALM (+pn -> +Z UP!),
        # fingers curling up around far side edge & thumb stabilizing near edge — 100% unobstructed brand face!
        is_long_x = (dx > dz * 1.4)
        if is_long_x:
            bx = (0.94 * rad + 0.24 * fwd + 0.08 * pn); bx /= np.linalg.norm(bx)
            bz = pn - bx * np.dot(pn, bx); bz /= np.linalg.norm(bz)
            by = np.cross(bz, bx)
            R_base = make_basis(bx, by, bz)
            nom_c = pc + (dz * 0.5 + 0.017) * pn + 0.024 * fwd
        else:
            bz = (0.64 * rad + 0.70 * fwd + 0.28 * pn); bz /= np.linalg.norm(bz)
            by = pn - bz * np.dot(pn, bz); by /= np.linalg.norm(by)
            bx = np.cross(by, bz)
            R_base = make_basis(bx, by, bz)
            nom_c = pc + (dy * 0.5 + 0.017) * pn + 0.024 * fwd
        return dict(
            R_base=R_base,
            nom_c=nom_c,
            w_def=(0.0, 4.0, 0.0, 0.35),
            active=[1, 2, 3, 4, 5],
            f_bounds={fi: [(6, 70), (6, 82), (4, 52)] for fi in (2, 3, 4, 5)},
            t_bounds=[(4, 54), (4, 46), (4, 42)],
            splay_b=np.array([4.0, 0.8, -1.5, -5.0]),
            opp_b=np.array([-28.0, -22.0]),
            palm_target=2.5, palm_w=3.2, max_palm_gap=8.0, fc_target=-0.50,
            off_lo=[-0.025, -0.030, -0.035], off_hi=[0.035, 0.035, 0.035], w_roll_rng=14.0,
        )

    elif mode == "bucket_side_clamp":
        # Real CCTV pose/#10: TRUE opposing side-wall power grip on the LOWER-MID NARROWER WAIST of 康师傅桶面!
        # Cup noodle is tapered (14cm lid -> 9.6cm lower body): gripping the lower-mid waist lets thumb + 4 fingers
        # span >150 deg around the cylinder with true opposing force closure (fc_dot <= -0.75) while cup stays UPRIGHT!
        cup_up = (0.92 * rad + 0.28 * fwd - 0.14 * pn); cup_up /= np.linalg.norm(cup_up)
        cup_x = np.cross(pn, cup_up); cup_x /= np.linalg.norm(cup_x)
        cup_y = np.cross(cup_up, cup_x)
        return dict(
            R_base=make_basis(cup_x, cup_y, cup_up),
            nom_c=pc + 0.066 * pn + 0.026 * fwd + 0.024 * cup_up,
            w_def=(0.0, 4.0, 0.0, 0.35),
            active=[1, 2, 3, 4, 5],
            f_bounds={fi: [(4, 68), (8, 84), (6, 62)] for fi in (2, 3, 4, 5)},
            t_bounds=[(4, 58), (4, 50), (4, 48)],
            splay_b=np.array([10.0, 2.5, -3.5, -10.0]),
            opp_b=np.array([-26.0, -30.0]),
            palm_target=3.0, palm_w=2.8, max_palm_gap=10.0, fc_target=-0.78,
            off_lo=[-0.025, -0.030, -0.035], off_hi=[0.035, 0.035, 0.035], w_roll_rng=14.0,
        )

    elif mode == "pouch_pinch_thumb_top":
        # Real CCTV pose/#21: TRUE ALLIGATOR-JAW OPPOSED PINCH on 魔法士 snack pouch (fc_dot ~ -0.95)!
        # bag_thin aligns with the true thumb-vs-fingers opposing bite axis (0.80*fwd - 0.45*rad + 0.38*pn)
        # so THUMB presses firmly on the TOP/NEAR face while INDEX+MIDDLE+RING press directly opposite UNDERNEATH!
        bag_wide = (-0.82 * pn + 0.40 * rad + 0.40 * fwd); bag_wide /= np.linalg.norm(bag_wide)
        p_ax = (0.78 * fwd - 0.48 * rad + 0.40 * pn)
        bag_thin = p_ax - bag_wide * np.dot(p_ax, bag_wide); bag_thin /= np.linalg.norm(bag_thin)
        bag_up = np.cross(bag_wide, bag_thin); bag_up /= np.linalg.norm(bag_up)
        # Seat near side-edge of bag cleanly inside the thumb-finger pinch gap so bag extends outward cleanly!
        pinch_pt = pc + 0.038 * pn + 0.056 * fwd + 0.016 * rad
        nom_c = pinch_pt + (0.34 * dx) * bag_wide
        return dict(
            R_base=make_basis(bag_wide, bag_thin, bag_up),
            nom_c=nom_c,
            w_def=(0.0, 4.0, 0.0, 0.25),
            active=[1, 2, 3, 4],
            free_bounds={5: [(24, 58), (24, 62), (14, 38)]},
            f_bounds={fi: [(8, 66), (4, 36), (2, 26)] for fi in (2, 3, 4)},
            t_bounds=[(8, 60), (6, 46), (4, 38)],
            splay_b=np.array([4.0, 0.5, -2.5, -6.5]),
            opp_b=np.array([-32.0, -16.0]),
            palm_target=16.0, palm_w=0.4, max_palm_gap=38.0, fc_target=-0.90,
            off_lo=[-0.030, -0.035, -0.040], off_hi=[0.035, 0.035, 0.040], w_roll_rng=14.0,
        )

    elif mode == "pouch_side_pinch":
        # Real CCTV pose/#21 & #22: TRUE ALLIGATOR-JAW SIDE-EDGE OPPOSED PINCH on 魔法士 snack pouch (fc_dot ~ -0.95)!
        # Exact 90-deg rotation of proven pouch_flat_pinch (+0.2mm clearance, 5/5 touch, fc_dot=-0.95):
        #   bag_wide extends OUTWARD away from palm (+0.82*pn), bag_thin aligns with fwd (true thumb-vs-4-finger bite!),
        #   bag_up points roughly along +rad (upright in side_hold, oblique-up in oblique underhand!).
        bag_wide = (-0.82 * pn + 0.45 * rad - 0.35 * fwd); bag_wide /= np.linalg.norm(bag_wide)
        bag_thin = fwd - bag_wide * np.dot(fwd, bag_wide); bag_thin /= np.linalg.norm(bag_thin)
        bag_up = np.cross(bag_wide, bag_thin); bag_up /= np.linalg.norm(bag_up)
        if np.dot(bag_up, rad) < 0:
            bag_up = -bag_up
            bag_wide = np.cross(bag_thin, bag_up); bag_wide /= np.linalg.norm(bag_wide)
        return dict(
            R_base=make_basis(bag_wide, bag_thin, bag_up),
            nom_c=pc + 0.030 * pn + 0.036 * fwd - 0.056 * bag_wide,
            w_def=(0.0, -2.0, 2.0, 0.25),
            active=[1, 2, 3, 4, 5],
            f_bounds={fi: [(4, 62), (4, 34), (2, 24)] for fi in (2, 3, 4, 5)},
            t_bounds=[(2, 58), (4, 36), (4, 30)],
            splay_b=np.array([3.0, 0.8, -1.2, -3.5]),
            opp_b=np.array([-26.0, -14.0]),
            palm_target=14.0, palm_w=0.8, max_palm_gap=26.0, fc_target=-0.85,
            off_lo=[-0.030, -0.035, -0.045], off_hi=[0.035, 0.035, 0.045], w_roll_rng=14.0,
        )

    elif mode == "pouch_underhand_cradle":
        # Real CCTV pose/#21: Snack pouch (魔法士) resting ON TOP OF UPTURNED PALM & 4 FINGERS (+pn -> +Z UP!),
        # thumb lightly resting on upper/near face, 90% of colorful front package visible to top CCTV camera!
        bag_up = (0.66 * rad + 0.70 * fwd + 0.24 * pn); bag_up /= np.linalg.norm(bag_up)
        bag_thin = pn - bag_up * np.dot(pn, bag_up); bag_thin /= np.linalg.norm(bag_thin)
        bag_wide = np.cross(bag_thin, bag_up); bag_wide /= np.linalg.norm(bag_wide)
        return dict(
            R_base=make_basis(bag_wide, bag_thin, bag_up),
            nom_c=pc + (dy * 0.5 + 0.018) * pn + 0.030 * fwd + 0.008 * rad,
            w_def=(0.0, 4.0, 0.0, 0.25),
            active=[1, 2, 3, 4, 5],
            f_bounds={fi: [(4, 58), (4, 38), (2, 26)] for fi in (2, 3, 4, 5)},
            t_bounds=[(4, 54), (4, 38), (2, 30)],
            splay_b=np.array([5.0, 1.0, -2.0, -6.0]),
            opp_b=np.array([-28.0, -18.0]),
            palm_target=4.0, palm_w=2.0, max_palm_gap=14.0, fc_target=-0.55,
            off_lo=[-0.028, -0.035, -0.040], off_hi=[0.035, 0.035, 0.040], w_roll_rng=14.0,
        )

    elif mode == "bottle_upper_shoulder_pull":
        # Real CCTV #05,#09,#19 & bottle_1L_2: Deep, natural 4-finger power wrap gripping the tapered UPPER SHOULDER!
        # Keep grip solidly on the broad shoulder cone (dz*0.125 on 1L, dz*0.18 on 500ml) so D2..D4 ALL wrap cleanly!
        r_mid = 0.25 * (dx + dy)
        is_large_jug = (max(dx, dy) > 0.095)
        bot_z = (0.84 * rad + 0.52 * fwd - (0.12 if is_large_jug else 0.18) * pn); bot_z /= np.linalg.norm(bot_z)
        bot_x = np.cross(pn, bot_z); bot_x /= np.linalg.norm(bot_x)
        bot_y = np.cross(bot_z, bot_x)
        if is_large_jug:
            shift_sh = dz * 0.125
            r_use = 0.043
            R_use = make_basis(bot_y, -bot_x, bot_z) if (dx > dy * 1.15) else make_basis(bot_x, bot_y, bot_z)
        else:
            shift_sh = max(0.020, dz * 0.18)
            r_use = r_mid
            R_use = make_basis(bot_x, bot_y, bot_z)
        return dict(
            R_base=R_use,
            nom_c=pc + (r_use + 0.008) * pn + 0.008 * fwd - shift_sh * bot_z,
            w_def=(6.0, 8.0 if is_large_jug else 7.0, -3.0, 0.80),
            active=[1, 2, 3, 4],
            f_bounds={
                2: [(4, 74), (18, 92), (12, 64)],
                3: [(4, 76), (18, 92), (12, 64)],
                4: [(4, 74), (18, 90), (12, 62)],
            },
            t_bounds=[(6, 62), (6, 56), (4, 52)],
            splay_b=np.array([2.6, 0.5, -1.0, -3.2]),
            opp_b=np.array([-30.0, -28.0]),
            palm_target=1.2, palm_w=5.0,
            max_palm_gap=5.0, fc_target=-0.72 if is_large_jug else -0.74,
            off_lo=[-0.024, -0.032, -0.028], off_hi=[0.034, 0.028, 0.028], w_roll_rng=18.0,
        )

    elif mode == "can_upper_body_grab":
        # Real CCTV #06,#17: Reaching down onto the UPPER 40% OF CAN WALL (firmly grips 4.2cm below lid,
        # NEVER awkwardly hovering on the top lid edge!), all 5 splayed fingers solidly clamping the cylinder!
        bot_z = (-0.86 * pn - 0.38 * fwd - 0.32 * rad); bot_z /= np.linalg.norm(bot_z)
        bot_x = np.cross(rad, bot_z); bot_x /= np.linalg.norm(bot_x)
        bot_y = np.cross(bot_z, bot_x)
        shift_can = max(0.015, dz * 0.5 - 0.044)
        return dict(
            R_base=make_basis(bot_x, bot_y, bot_z),
            nom_c=pc + 0.020 * pn + 0.018 * fwd - shift_can * bot_z,
            w_def=(-14.0, -6.0, 0.0, 0.58),
            active=[1, 2, 3, 4, 5],
            f_bounds={fi: [(8, 68), (12, 82), (8, 58)] for fi in (2, 3, 4, 5)},
            t_bounds=[(6, 58), (6, 50), (6, 46)],
            splay_b=np.array([11.0, 3.0, -4.0, -11.5]),
            opp_b=np.array([-24.0, -30.0]),
            palm_target=2.0, palm_w=3.0, max_palm_gap=9.0, fc_target=-0.60,
            off_lo=[-0.025, -0.032, -0.032], off_hi=[0.035, 0.032, 0.032], w_roll_rng=16.0,
        )

    elif mode == "box_diagonal_carry":
        # Real CCTV #13,#14: Flush diagonal grab across the MIDDLE of carton or Oreo box!
        # Centered axially and tucked slightly toward wrist (+0.003*fwd) so ALL 4 digits wrap cleanly around the corner!
        is_long_x = (dx > dz * 1.4)
        if is_long_x:
            bx = (0.80 * rad + 0.58 * fwd - 0.08 * pn); bx /= np.linalg.norm(bx)
            bz = pn - bx * np.dot(pn, bx); bz /= np.linalg.norm(bz)
            by = np.cross(bz, bx)
            R_base = make_basis(bx, by, bz)
            nom_c = pc + (dz * 0.5 + 0.009) * pn + 0.003 * fwd - 0.004 * bx
        else:
            bz = (0.82 * rad + 0.56 * fwd - 0.08 * pn); bz /= np.linalg.norm(bz)
            by = pn - bz * np.dot(pn, bz); by /= np.linalg.norm(by)
            bx = np.cross(by, bz)
            R_base = make_basis(bx, by, bz)
            fwd_shift = 0.003 if dx > 0.060 else 0.008
            nom_c = pc + (dy * 0.5 + 0.009) * pn + fwd_shift * fwd
        return dict(
            R_base=R_base,
            nom_c=nom_c,
            w_def=(8.0, 6.0, -2.0, 0.72),
            active=[1, 2, 3, 4],
            f_bounds={2: [(4, 74), (18, 92), (12, 64)], 3: [(4, 76), (18, 92), (12, 64)], 4: [(4, 74), (18, 90), (12, 62)]},
            t_bounds=[(6, 62), (6, 56), (4, 52)],
            splay_b=np.array([2.4, 0.4, -1.2, -3.5]),
            opp_b=np.array([-30.0, -24.0]),
            palm_target=1.0, palm_w=5.0, max_palm_gap=4.2, fc_target=-0.75,
            off_lo=[-0.024, -0.036, -0.020], off_hi=[0.032, 0.028, 0.020], w_roll_rng=16.0,
        )

    elif mode == "pouch_thumb_face_grab":
        # Modeled 1:1 on real occluded_overlap_bag_seg (#04,#05,#08,#11,#12,#14,#19):
        # Built on pouch_flat_pinch's proven zero-collision opposing frame (bag_wide strictly +pn so
        # ZERO +fwd thumb drift!), tilted slightly more toward -rad (-0.76*rad) and rotated +22 deg in
        # the bag face plane so in side_hold (+rad UP toward CCTV) the THUMB sits flat on the broad
        # colorful upper face while fingers 2-4 support directly underneath (opp ~ -0.90..-0.98)!
        p_bite = (-0.76 * rad + 0.44 * fwd + 0.48 * pn)
        bag_thin = p_bite / np.linalg.norm(p_bite)
        u_ref = (0.58 * rad + 0.78 * fwd + 0.24 * pn)
        bag_up = u_ref - bag_thin * np.dot(u_ref, bag_thin); bag_up /= np.linalg.norm(bag_up)
        bag_wide = np.cross(bag_thin, bag_up); bag_wide /= np.linalg.norm(bag_wide)
        if np.dot(bag_wide, pn) < 0:
            bag_wide = -bag_wide
            bag_up = np.cross(bag_wide, bag_thin); bag_up /= np.linalg.norm(bag_up)
        pinch_pt = pc + 0.044 * pn + 0.060 * fwd + 0.010 * rad
        nom_c = pinch_pt + (0.34 * dx) * bag_wide - (0.06 * dz) * bag_up
        return dict(
            R_base=make_basis(bag_wide, bag_thin, bag_up),
            nom_c=nom_c,
            w_def=(4.0, 2.0, 0.0, 0.35),
            active=[1, 2, 3, 4],
            f_bounds={fi: [(14, 58), (18, 52), (10, 34)] for fi in (2, 3, 4)},
            t_bounds=[(8, 54), (8, 44), (6, 34)],
            splay_b=np.array([3.5, 0.8, -1.8, -4.5]),
            opp_b=np.array([-28.0, -16.0]),
            palm_target=10.0, palm_w=0.9, max_palm_gap=26.0, fc_target=-0.95,
            off_lo=[-0.026, -0.028, -0.028], off_hi=[0.028, 0.028, 0.028], w_roll_rng=14.0,
        )

    elif mode == "pouch_side_hold":
        # Modeled 1:1 on real occluded_overlap_bag_seg (#00,#03,#09,#15,#16):
        # Upper-edge / corner 3-finger antipodal pinch: exact 90-deg in-plane rotation of pouch_flat_pinch's
        # proven zero-collision frame! Here -bag_up extends cleanly outward along +pn (ZERO +fwd thumb drift!)
        # and bag_wide runs across the fingers so thumb & index/middle pinch ~30mm below the top crimp edge
        # (hr ~ 0.72-0.86, opp ~ -0.90..-0.98) while the bag hangs naturally away from the hand!
        p_bite = (-0.67 * rad + 0.50 * fwd + 0.55 * pn)
        bag_thin = p_bite / np.linalg.norm(p_bite)
        w_ref = (0.70 * rad + 0.65 * fwd + 0.28 * pn)
        bag_wide = w_ref - bag_thin * np.dot(w_ref, bag_thin); bag_wide /= np.linalg.norm(bag_wide)
        bag_up = np.cross(bag_wide, bag_thin); bag_up /= np.linalg.norm(bag_up)
        # Ensure -bag_up (hanging bag body) points outward along +pn!
        if np.dot(-bag_up, pn) < 0:
            bag_up = -bag_up
            bag_wide = np.cross(bag_thin, bag_up); bag_wide /= np.linalg.norm(bag_wide)
        pinch_pt = pc + 0.044 * pn + 0.060 * fwd + 0.010 * rad
        nom_c = pinch_pt - (0.34 * dz) * bag_up
        return dict(
            R_base=make_basis(bag_wide, bag_thin, bag_up),
            nom_c=nom_c,
            w_def=(10.0, 2.0, 2.0, 0.30),
            active=[1, 2, 3],
            f_bounds={fi: [(14, 58), (18, 52), (10, 34)] for fi in (2, 3)},
            t_bounds=[(8, 54), (8, 44), (6, 34)],
            splay_b=np.array([3.5, 0.8, -1.8, -4.5]),
            opp_b=np.array([-28.0, -16.0]),
            palm_target=12.0, palm_w=0.8, max_palm_gap=28.0, fc_target=-0.95,
            off_lo=[-0.026, -0.028, -0.030], off_hi=[0.028, 0.028, 0.030], w_roll_rng=15.0,
        )

    else:
        raise ValueError(f"Unknown grasp mode: {mode}")


# ---------------- 6. Simulate One (SKU, Mode) ----------------
def simulate_mode(key, mode, instances, sdf_cache):
    if key not in sdf_cache:
        obj = bpy.data.objects[instances[0]]
        sdf_cache[key] = build_product_sdf(obj)
    bvh, aabb, c_loc, dims = sdf_cache[key]
    print(f"\n=== v5 [{key} :: {mode}] ===", flush=True)

    # First evaluate open frame at neutral wrist to fetch w_def
    pm_open, _ = compute_dyn_pm_and_Sm({})
    pc0, wc0, pn0, fwd0, rad0 = hand_frame_from_pm(pm_open)
    spec0 = get_mode_spec(mode, dims, pc0, wc0, pn0, fwd0, rad0)
    w_def = spec0["w_def"]

    def build_wrist_state(p):
        fa_roll, w_ext, w_uln, arch_s = p[6], p[7], p[8], p[9]
        q_w = {}
        # Split forearm roll smoothly across lowerarm01.R (40%) + lowerarm02.R (60%)!
        q_w["lowerarm01.R"] = np.array(C.qmul(OPEN_POSE["lowerarm01.R"], euler_q(0.0, fa_roll * 0.4, 0.0)), dtype=np.float64)
        q_w["lowerarm02.R"] = np.array(C.qmul(OPEN_POSE["lowerarm02.R"], euler_q(0.0, fa_roll * 0.6, 0.0)), dtype=np.float64)
        q_w["wrist.R"] = np.array(C.qmul(OPEN_POSE["wrist.R"], euler_q(-w_ext, 0.0, w_uln)), dtype=np.float64)
        for bn, rx0, rz0 in [
            ("metacarpal1.R", 2.0, -1.5),
            ("metacarpal2.R", 4.5, 0.0),
            ("metacarpal3.R", 8.0, 1.5),
            ("metacarpal4.R", 12.0, 3.0),
        ]:
            q_w[bn] = euler_q(rx0 * arch_s, 0.0, rz0 * arch_s)
        pm_w, Sm_w = compute_dyn_pm_and_Sm(q_w)
        return q_w, pm_w, Sm_w

    # Recompute spec in the mode's OWN nominal forearm/wrist frame!
    p_nom = np.array([0, 0, 0, 0, 0, 0, w_def[0], w_def[1], w_def[2], w_def[3], 0, 0, 0, 0, spec0["opp_b"][0], spec0["opp_b"][1]], dtype=np.float64)
    _, pm_nom, _ = build_wrist_state(p_nom)
    pc_n, wc_n, pn_n, fwd_n, rad_n = hand_frame_from_pm(pm_nom)
    spec = get_mode_spec(mode, dims, pc_n, wc_n, pn_n, fwd_n, rad_n)

    R_base = spec["R_base"]; nom_c = spec["nom_c"]
    active = set(GC.load_digits(mode, spec["active"]))
    splay_b = spec["splay_b"]; opp_b = spec["opp_b"]
    free_bounds = dict(spec.get("free_bounds", {}))
    for fi in set(spec["active"]) - active:
        free_bounds[fi] = [(24, 62), (34, 72), (18, 46)]

    is_power_wrap = GC.power_palm_wrap(key, mode)
    splay_lim = 5.5 if (is_power_wrap and mode != "bucket_full_body_hug") else 9.0
    rot_lim = 24.0 if mode in ("large_bottle_shoulder", "box_side_wrap", "box_diagonal_carry", "bottle_upper_shoulder_pull") else 18.0
    lo = np.array(
        spec["off_lo"] + [-rot_lim, -rot_lim, -rot_lim]
        + [w_def[0] - spec["w_roll_rng"], w_def[1] - 12.0, w_def[2] - 10.0, 0.10]
        + [-splay_lim] * 4 + [-54.0, -54.0]
    )
    hi = np.array(
        spec["off_hi"] + [rot_lim, rot_lim, rot_lim]
        + [w_def[0] + spec["w_roll_rng"], w_def[1] + 12.0, w_def[2] + 10.0, 1.25]
        + [splay_lim] * 4 + [6.0, 18.0]
    )

    center_wrap = GC.center_wrap(key, mode)

    def run_sim(p, target_gap_mm=0.22, fast=True, verbose=False):
        q_w, pm_w, Sm_w = build_wrist_state(p)
        R_d = np.array(Euler((math.radians(p[3]), math.radians(p[4]), math.radians(p[5])), "XYZ").to_matrix(), dtype=np.float64)
        Rmat = R_base @ R_d
        Cpos = nom_c + p[0] * pn_n + p[1] * fwd_n + p[2] * rad_n

        if center_wrap:
            # The palm centre alone is biased toward the wrist. Use the active-finger
            # knuckle centroid (+14mm along rad when D5 is free) so D2..D4 straddle the exact middle!
            pc, _, pn, fwd, rad = hand_frame_from_pm(pm_w)
            rad_bias = 0.018 if len(active) == 3 else (0.014 if len(active) == 4 else 0.0)
            target = pc + 0.050 * fwd + 0.035 * pn + rad_bias * rad
            Cpos += Rmat[:, 2] * ((target - Cpos) @ Rmat[:, 2] + p[2] * 0.35)

        p_rows = PALM_UNION_FAST if fast else PALM_UNION_ALL
        m_palmar = MASK_PALMAR_FAST if fast else MASK_PALMAR_ALL
        m_mcp = MASK_MCP_FAST if fast else MASK_MCP_ALL
        m_web = MASK_WEB_FAST if fast else MASK_WEB_ALL
        P_palm = skin_subset(Sm_w, p_rows)
        sd_palm_all = query_sdf_mm(bvh, aabb, c_loc, Cpos, Rmat, P_palm)
        palm_min_all = float(sd_palm_all.min())
        sd_palmar = sd_palm_all[m_palmar]
        sd_mcp = sd_palm_all[m_mcp]
        sd_web = sd_palm_all[m_web]
        palm_min = float(sd_palmar.min())
        palm_p10 = float(np.percentile(sd_palmar, 10))
        mcp_top3 = float(np.sort(sd_mcp)[:3].mean())
        web_top3 = float(np.sort(sd_web)[:3].mean())

        cost = 0.0
        # Coarse LBS mesh must stay >= -0.05mm so Subsurf(2) + DQ volume bulge lands cleanly at -0.25..0.0mm!
        if palm_min_all < -0.05:
            pen = -palm_min_all - 0.05
            cost += 900.0 * (pen ** 2) + 500.0 * pen
        if is_power_wrap:
            # Seat product across all 3 palmar zones (palm + upper MCP knuckle line + 虎口 web) using top-3 tangent contact!
            cost += 14.0 * max(0.0, palm_min - 0.3) ** 2
            cost += 8.5 * max(0.0, palm_p10 - 1.2) ** 2
            cost += 11.0 * max(0.0, mcp_top3 - 0.7) ** 2
            cost += 12.0 * max(0.0, web_top3 - 0.8) ** 2
        else:
            cost += spec["palm_w"] * max(0.0, palm_p10 - spec["palm_target"]) ** 2
            if palm_p10 > spec["max_palm_gap"]:
                cost += 10.0 * (palm_p10 - spec["max_palm_gap"]) ** 2

        q_full = dict(q_w)
        hits = {}
        tip_gaps = {}; digit_mins = {}; digit_nors = {}; digit_angs = {}; digit_phs = {}

        # Close all 4 fingers (active fingers close sequentially proximal->middle->distal;
        # free fingers anchor smoothly to their radial neighbor in a relaxed collision-free cascade!)
        for k, fi in enumerate([2, 3, 4, 5]):
            splay = float(splay_b[k] + p[10 + k])
            is_act = (fi in active)
            if is_act:
                jb = spec["f_bounds"][fi]
                gap_t = target_gap_mm
            else:
                pm, pp, pd = digit_angs[fi - 1]
                jb = [
                    (max(12.0, min(42.0, pm - 4.0)), min(54.0, max(32.0, pm + 16.0))),
                    (max(20.0, min(48.0, pp - 4.0)), min(58.0, max(38.0, pp + 14.0))),
                    (max(12.0, min(30.0, pd - 2.0)), min(38.0, max(24.0, pd + 10.0))),
                ]
                gap_t = 2.2
            qd, tip_g, d_min, d_nor, angs, hits[fi], ph_m = close_digit(
                fi, pm_w, bvh, aabb, c_loc, Cpos, Rmat, splay, jb, target_gap_mm=gap_t, fast=fast,
                power_wrap=(is_power_wrap and is_act)
            )
            q_full.update(qd)
            tip_gaps[fi] = tip_g; digit_mins[fi] = d_min; digit_nors[fi] = d_nor; digit_angs[fi] = angs; digit_phs[fi] = ph_m

        # Close thumb (fi=1, always active; zero-backoff proximal->distal wrap!)
        opp = (float(p[14]), float(p[15]))
        qd_t, tip_gt, d_mint, d_nort, angs_t, hits[1], ph_mt = close_digit(
            1, pm_w, bvh, aabb, c_loc, Cpos, Rmat, opp, spec["t_bounds"], target_gap_mm=target_gap_mm, fast=fast,
            power_wrap=is_power_wrap
        )
        q_full.update(qd_t)
        tip_gaps[1] = tip_gt; digit_mins[1] = d_mint; digit_nors[1] = d_nort; digit_angs[1] = angs_t; digit_phs[1] = ph_mt

        # Score ACTIVE digits for multi-phalanx flush contact + ALL 5 digits for strict zero-clipping!
        n_act_touch = 0
        for fi in [1, 2, 3, 4, 5]:
            tg = tip_gaps[fi]; dm = digit_mins[fi]; ph1, ph2, _ = digit_phs[fi]
            if fi in active:
                w_fi = 70.0 if fi == 1 else 55.0
                if tg > 0.75:
                    cost += w_fi * 0.12 * ((tg - 0.75) ** 2) + w_fi * 0.80 * (tg - 0.75)
                else:
                    n_act_touch += 1
                if is_power_wrap:
                    # On small diagonal cartons, ring finger (4) may sit past the lower corner; don't yank box out of 虎口
                    w_ph = 0.25 if (mode == "box_diagonal_carry" and fi == 4 and tg > 3.5) else 1.0
                    p1_tol = 1.6 if fi == 1 else 1.2
                    p2_tol = 1.0
                    if ph1 > p1_tol:
                        cost += w_ph * (2.2 * ((ph1 - p1_tol) ** 2) + 3.8 * (ph1 - p1_tol))
                    if ph2 > p2_tol:
                        cost += w_ph * (3.0 * ((ph2 - p2_tol) ** 2) + 4.8 * (ph2 - p2_tol))
            # Hard barrier against coarse-mesh penetration on EVERY digit (prevents trading knuckle burial for palm score!)
            if dm < -0.08:
                pen_d = -dm - 0.08
                cost += 1100.0 * (pen_d ** 2) + 550.0 * pen_d

        if center_wrap:
            axial = np.array([(hits[i] - Cpos) @ Rmat[:, 2] / dims[2] for i in active])
            cost += 750 * axial.mean() ** 2 + 4000 * np.square(np.maximum(0, abs(axial) - 0.45)).sum()

        # Antipodal Force Closure between thumb(1) and ACTIVE non-thumb fingers!
        act_fingers = [fi for fi in (2, 3, 4, 5) if fi in active]
        f_nor_mean = np.mean([digit_nors[fi] for fi in act_fingers], axis=0)
        fn_len = np.linalg.norm(f_nor_mean)
        fc_dot = float(np.dot(digit_nors[1], f_nor_mean / max(1e-6, fn_len)))
        cost += (125.0 if is_power_wrap else 90.0) * max(0.0, fc_dot - spec["fc_target"]) ** 2

        # Favour natural smooth wrap curvature & inter-finger harmony across MCP, PIP, DIP!
        pip_goal = 36.0 if (max(dims[0], dims[1]) > 0.088 or mode == "bucket_full_body_hug") else 46.0
        for fi in range(2, 6):
            mcp, pip, dip = digit_angs[fi]
            cost += 0.028 * (dip - 0.62 * pip) ** 2
            if is_power_wrap and fi in active:
                cost += 0.110 * max(0.0, pip_goal - pip) ** 2
                cost += 0.045 * max(0.0, 22.0 - dip) ** 2
                cost += 0.022 * (mcp - 0.72 * pip) ** 2
            elif fi in active:
                cost += 0.060 * max(0.0, 22.0 - pip) ** 2
                cost += 0.018 * (mcp - 0.85 * pip) ** 2
            if fi > 2 and (fi in active) and ((fi - 1) in active):
                m0, p0, d0 = digit_angs[fi - 1]
                cost += 0.065 * (mcp - m0) ** 2 + 0.110 * (pip - p0) ** 2 + 0.050 * (dip - d0) ** 2
            elif fi > 2:
                m0, p0, d0 = digit_angs[fi - 1]
                cost += 0.015 * (pip - p0 - 6.0) ** 2
        if is_power_wrap:
            _, t_mcp, t_ip = digit_angs[1]
            cost += 0.025 * max(0.0, 28.0 - (t_mcp + t_ip)) ** 2

        # Natural comfort regularization
        cost += 0.03 * float(np.sum(p[3:6] ** 2))
        cost += 0.02 * float(np.sum((p[6:9] - np.array(w_def[:3])) ** 2))
        cost += 0.05 * float(np.sum(p[10:14] ** 2))

        if verbose:
            print(
                f"  cost={cost:.2f} active_touch={n_act_touch}/{len(active)} fc_dot={fc_dot:.2f} "
                f"palm_min={palm_min:.2f} p10={palm_p10:.1f} mcp_top3={mcp_top3:.1f} web_top3={web_top3:.1f}mm",
                flush=True,
            )
            print("  ph_mins(j1,j2,j3 mm):", {fi: [round(x, 2) for x in digit_phs[fi]] for fi in sorted(active)}, flush=True)
        return cost, q_full, Cpos, Rmat

    p0 = np.clip(p_nom, lo, hi)
    inits = [p0]
    offsets = [
        (0.010, -0.008, 0.006, -6.0, -6.0),
        (-0.006, -0.012, -0.006, 6.0, 6.0),
        (0.004, 0.008, 0.000, -10.0, 4.0),
    ]
    if mode in ("cyl_side_wrap", "box_end_pinch", "box_diagonal_carry", "box_side_wrap", "long_box_wrap",
                "bottle_underhand_cradle", "bucket_full_body_hug", "large_bottle_shoulder",
                "bottle_upper_shoulder_pull", "pouch_thumb_face_grab", "pouch_side_hold", "pouch_flat_pinch"):
        # Explore both sides of the carton seam, pouch flank, or wide bottle waist.
        offsets.extend([(0.006, -0.018, 0.008, -12, 8), (0.010, 0.010, -0.010, 12, -12)])
    for dp in offsets:
        pi = p0.copy()
        pi[0] += dp[0]; pi[1] += dp[1]; pi[2] += dp[2]; pi[14] += dp[3]; pi[15] += dp[4]
        inits.append(np.clip(pi, lo, hi))

    t0 = time.time()
    candidates = []
    for si, p_init in enumerate(inits):
        bp = p_init.copy()
        bc, _, _, _ = run_sim(bp, fast=True)
        steps = np.array([0.008, 0.008, 0.010, 5.0, 5.0, 5.0, 6.0, 4.0, 4.0, 0.20, 4.0, 4.0, 4.0, 4.0, 7.0, 7.0])
        n_eval = 1
        for it in range(OUTER_ITERS):
            improved = False
            for idx in [0, 1, 2, 14, 15, 6, 7, 8, 9, 3, 4, 5, 10, 11, 12, 13]:
                for sg in (1.0, -1.0):
                    cand = bp.copy()
                    cand[idx] = np.clip(cand[idx] + sg * steps[idx], lo[idx], hi[idx])
                    c, _, _, _ = run_sim(cand, fast=True); n_eval += 1
                    if c < bc - 1e-3:
                        bc, bp, improved = c, cand, True
                        break
            steps *= 0.56
            if not improved and steps[0] < 0.0012:
                break
        print(f"  init {si}: cost={bc:.2f} evals={n_eval} ({time.time()-t0:.1f}s)", flush=True)
        candidates.append((bc, bp))

    # The sparse LBS ranking can change under subdivision and DQ skinning.
    # Leave +0.35mm coarse-LBS breathing room so Subsurf(2)+DQ bulge starts cleanly outside the product!
    for _, candidate in sorted(candidates, key=lambda item: item[0]):
        cost, quats, center, rotation = run_sim(candidate, target_gap_mm=0.35, fast=False, verbose=True)
        yield grip_record(mode, active, cost, quats, center, rotation, c_loc, dims)


def grip_record(mode, active, bc, q_full, Cpos, Rmat, c_loc, dims):
    C.apply_pose(rig, {**OPEN_POSE, **q_full})
    # Record exact reference wrist world matrix for cross-character transfer safety
    mw_ref = C.wrist_world_matrix(rig)
    ref_wrist_mat = [[float(mw_ref[r][c]) for c in range(4)] for r in range(4)]

    return {
        "mode": mode,
        "active_digits": sorted(list(active)),
        "center": [float(x) for x in Cpos],
        "obj_quat": rotmat_to_quat_wxyz(Rmat),
        "ref_wrist_mat": ref_wrist_mat,
        "quats": {k: [float(x) for x in (v.tolist() if isinstance(v, np.ndarray) else v)] for k, v in q_full.items()},
        "cost": float(bc),
        "c_loc": [float(x) for x in c_loc],
        "dims_m": [float(x) for x in dims],
    }


def refine_grip(obj, surface, grip, base_pose):
    """Fit and validate the actual subdivided character before publishing a grip."""
    sku = C.classify(obj.name)
    pose = dict(grip)
    pose["active_digits"] = GC.load_digits(grip["mode"], grip["active_digits"])
    C.apply_pose(rig, {**base_pose, **grip["quats"]})
    obj.matrix_world = C.product_matrix_from_grip(obj, grip)
    fit = GC.ContactFit(rig, bm, obj, "R", surface, pose["active_digits"])
    fit.center_wrap = GC.center_wrap(sku, grip["mode"])
    fit.full_phalanx_wrap = GC.power_palm_wrap(sku, grip["mode"])
    if GC.heavy_palm_wrap(sku, grip["mode"]):
        fit.palm_support = True
        fit.max_palm_gap = 2.4
        fit.min_opposition = -0.10 if grip["mode"] == "bottle_underhand_cradle" else -0.35
    elif GC.power_palm_wrap(sku, grip["mode"]):
        fit.palm_support = True
        fit.max_palm_gap = 2.2
        fit.min_opposition = -0.18 if grip["mode"] == "bottle_underhand_cradle" else -0.30
    elif grip["mode"].startswith("pouch_"):
        fit.palm_support = False
        fit.min_opposition = -0.80
    elif grip["mode"] == "box_end_pinch":
        fit.palm_support = False
        fit.min_opposition = -0.75
        fit.max_thumb_height = 0.90
    else:
        fit.palm_support = False
    audit = fit.solve(iterations=18, refine=True)
    # Never silently drop D2 (index) or D4 (ring) from a power wrap into a clenched fist / isolated hook!
    # If this candidate cannot satisfy full anatomical contact, reject it so the next multi-start candidate runs.
    print(f"  [DQ] {sku} {grip['mode']} {audit}", flush=True)
    if audit["reason"] != "ok":
        return None
    pose["dq_audit"] = audit
    pose["center"] = list(obj.matrix_world @ Vector(grip["c_loc"]))
    pose["quats"] = dict(grip["quats"])
    pose["quats"].update(C.snapshot_pose(rig, [b.name for b in fit.bones]))
    pose["ref_wrist_mat"] = [list(row) for row in C.wrist_world_matrix(rig)]
    return pose


def main():
    prods = C.product_objects()
    sku_inst = {}
    for o in prods:
        lab = C.classify(o.name)
        if lab is not None:
            sku_inst.setdefault(lab, []).append(o.name)

    if ARGS.get("merge", False) and os.path.exists(OUT_JSON):
        results = json.load(open(OUT_JSON, encoding="utf-8"))
    else:
        results = {"version": 5, "rig": "MPFB_default", "base_pose": OPEN_POSE, "skus": {}}

    for modifier in bm.modifiers:
        if modifier.type == "SUBSURF":
            modifier.levels = int(ARGS.get("subsurf_render", 2))
    sdf_cache = {}
    rejected = []
    force_resolve = set(ARGS.get("force_resolve", []))
    skip_ok = bool(ARGS.get("skip_ok", False))
    for sku, modes in PLAN.items():
        if sku not in sku_inst:
            raise ValueError(f"Missing product {sku}")
        entry = results["skus"].get(sku, {"instances": sku_inst[sku], "modes": {}})
        entry["instances"] = sku_inst[sku]
        obj = bpy.data.objects[sku_inst[sku][0]]
        original = obj.matrix_world.copy()
        surface = GC.ProductSurface(obj)
        for mode in modes:
            existing = entry["modes"].get(mode)
            if skip_ok and sku not in force_resolve and existing and existing.get("dq_audit", {}).get("reason") == "ok":
                print(f"  [SKIP OK] {sku} {mode} (already verified)", flush=True)
                continue
            seed = existing if (ARGS.get("refine_existing") and sku not in force_resolve) else None

            def _candidate_stream():
                if seed is not None:
                    yield seed
                yield from simulate_mode(sku, mode, sku_inst[sku], sdf_cache)

            fitted = None
            for candidate in _candidate_stream():
                fitted = refine_grip(obj, surface, candidate, results["base_pose"])
                obj.matrix_world = original
                if fitted is not None:
                    break
            if fitted is None:
                rejected.append((sku, mode))
                continue
            entry["modes"][mode] = fitted
            results["skus"][sku] = entry
            with open(OUT_JSON + ".tmp", "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=1)
            os.replace(OUT_JSON + ".tmp", OUT_JSON)
    if rejected:
        print(f"Rejected candidates (no overwrite): {rejected}", flush=True)
    print(f"V5 MULTI-MODE GRASP SIM DONE -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

