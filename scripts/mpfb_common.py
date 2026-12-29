"""Shared helpers for MPFB2 realistic-character vending synthetic data (runs inside Blender 5.3).

Supports MPFB2 'default' rig:
  - Right arm chain: clavicle.R -> shoulder01.R -> upperarm01.R -> upperarm02.R -> lowerarm01.R -> lowerarm02.R -> wrist.R
  - Right hand metacarpals: metacarpal1.R .. metacarpal4.R
  - Right thumb: finger1-1.R, finger1-2.R, finger1-3.R
  - Right four fingers: finger2-1..3.R (index), finger3-1..3.R (middle), finger4-1..3.R (ring), finger5-1..3.R (pinky)
"""
import bpy
import math
import os
import json
import numpy as np
from mathutils import Vector, Matrix, Quaternion, Euler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CYL_PREFIX = [
    "可口可乐", "中沃体质能量", "外星人电解质", "水溶C100",
    "百岁山", "茶π", "东鹏特饮", "银鹭八宝粥", "CoCo罐",
]
OTHER_PREFIX = [
    "冰红茶", "王老吉", "酸酸乳原味", "酸酸乳草莓", "酸酸乳蓝莓",
    "康师傅桶面", "奥利奥原味", "奥利奥草莓", "魔法士",
]
ALL_SKUS = CYL_PREFIX + OTHER_PREFIX

METACARPALS = ["metacarpal1.R", "metacarpal2.R", "metacarpal3.R", "metacarpal4.R"]
THUMB_BONES = ["finger1-1.R", "finger1-2.R", "finger1-3.R"]
FINGER_IDS = [2, 3, 4, 5]  # index, middle, ring, pinky
FOUR_FINGER_BONES = [f"finger{fi}-{j}.R" for fi in FINGER_IDS for j in (1, 2, 3)]
HAND_BONES = METACARPALS + THUMB_BONES + FOUR_FINGER_BONES
WRIST_AND_HAND_BONES = ["wrist.R"] + HAND_BONES
ARM_CHAIN_BONES = ["upperarm01.R", "upperarm02.R", "lowerarm01.R", "lowerarm02.R", "wrist.R"]


def get_rig():
    return bpy.data.objects["MPFB_Rig"]


def get_basemesh():
    return bpy.data.objects["MPFB_Human"]


def person_objects():
    """All visible mesh objects belonging to the MPFB2 character (body, clothes, hair, eyes)."""
    rig = get_rig()
    return [o for o in bpy.data.objects if o.type == "MESH" and o.parent == rig and not o.hide_render]


def classify(name):
    if name[:2] not in ("L1", "L2", "L3", "L4", "L5"):
        return None
    if "_" not in name:
        return None
    rest_ = name.split("_", 1)[1]
    return rest_.split("_")[0]


def product_objects():
    out = []
    for o in bpy.data.objects:
        if o.type == "MESH" and ("横向" not in o.name) and ("纵向" not in o.name):
            lab = classify(o.name)
            if lab is not None:
                out.append(o)
    return sorted(out, key=lambda o: o.name)


def snapshot_pose(rig, bone_names=None):
    """Snapshot local rotation quaternions for specified bones (or all bones)."""
    names = bone_names if bone_names is not None else [pb.name for pb in rig.pose.bones]
    out = {}
    for bn in names:
        pb = rig.pose.bones[bn]
        pb.rotation_mode = "QUATERNION"
        q = pb.rotation_quaternion
        out[bn] = [float(q.w), float(q.x), float(q.y), float(q.z)]
    return out


def apply_pose(rig, quats):
    """Apply local rotation quaternions to pose bones and update view layer."""
    for bn, q in quats.items():
        if bn in rig.pose.bones:
            pb = rig.pose.bones[bn]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((q[0], q[1], q[2], q[3])).normalized()
    bpy.context.view_layer.update()


def wrist_world_matrix(rig, side="R"):
    """Return 4x4 world matrix of wrist.R or wrist.L pose bone."""
    bpy.context.view_layer.update()
    return rig.matrix_world @ rig.pose.bones[f"wrist.{side}"].matrix


def mirror_quat_r_to_l(q):
    """Exact sagittal X-plane mirror of a local MPFB bone quaternion (.R -> .L)."""
    return [float(q[0]), float(q[1]), float(-q[2]), float(-q[3])]


def mirror_hand_quats_r_to_l(quats):
    """Mirror right-arm/hand bone local quaternions (*.R) cleanly onto left-arm/hand (*.L)."""
    out = {}
    for bn, qv in quats.items():
        if bn.endswith(".R"):
            out[bn[:-2] + ".L"] = mirror_quat_r_to_l(qv)
    return out


def product_matrix_from_grip_side(obj, grip, M_wrist_final, M_wrist_ref_R, side="R", twist_deg=0.0):
    """Place product relative to either Right or Left wrist with det=+1 (NEVER mirrors 3D mesh/text!).

    For side='L', reflects the relative wrist->product-center transform via S=diag(-1,1,1,1):
      M_rel_L = S @ M_rel_R @ S  (exact det=+1 -> 100% readable un-mirrored packaging logos!).
    """
    if side == "R":
        delta = M_wrist_final @ M_wrist_ref_R.inverted()
        return product_matrix_from_grip(obj, grip, twist_deg=twist_deg, delta=delta)
    M_obj_R = product_matrix_from_grip(obj, grip, twist_deg=twist_deg, delta=None)
    T_c = Matrix.Translation(Vector(grip["c_loc"]))
    M_rel_R = M_wrist_ref_R.inverted() @ (M_obj_R @ T_c)
    S = Matrix.Diagonal((-1.0, 1.0, 1.0, 1.0))
    M_rel_L = S @ M_rel_R @ S
    return M_wrist_final @ M_rel_L @ T_c.inverted()


def hand_frame_world_side(rig, side="R"):
    """Compute anatomical Right or Left hand world frame from current pose:
    origin = palm center near index/middle MCP midpoint
    palm_normal = unit vector pointing OUT of palm (always anatomically accurate via chirality!)
    hand_fwd = unit vector from wrist toward knuckles
    radial = unit vector from pinky MCP toward index MCP (toward thumb)
    """
    bpy.context.view_layer.update()
    mw = rig.matrix_world
    p_w = mw @ rig.pose.bones[f"wrist.{side}"].head
    p_idx = mw @ rig.pose.bones[f"finger2-1.{side}"].head
    p_mid = mw @ rig.pose.bones[f"finger3-1.{side}"].head
    p_rng = mw @ rig.pose.bones[f"finger4-1.{side}"].head
    p_pnk = mw @ rig.pose.bones[f"finger5-1.{side}"].head
    p_th2 = mw @ rig.pose.bones[f"finger1-2.{side}"].head

    knuckle_mid = (p_idx + p_mid + p_rng + p_pnk) * 0.25
    hand_fwd = (knuckle_mid - p_w).normalized()
    radial_raw = (p_idx - p_pnk).normalized()
    # Exact hand chirality: R palm_n = radial x hand_fwd; L palm_n = hand_fwd x radial
    palm_n = radial_raw.cross(hand_fwd) if side == "R" else hand_fwd.cross(radial_raw)
    palm_n.normalize()
    radial = (hand_fwd.cross(palm_n) if side == "R" else palm_n.cross(hand_fwd)).normalized()

    web_pt = 0.55 * p_idx + 0.45 * p_th2
    palm_center = 0.55 * knuckle_mid + 0.45 * p_w + palm_n * 0.015
    return {
        "wrist": p_w,
        "palm_center": palm_center,
        "web_space": web_pt,
        "palm_normal": palm_n,
        "hand_fwd": hand_fwd,
        "radial": radial,
    }


def hand_frame_world(rig):
    """Compute anatomical right-hand world frame from current pose."""
    return hand_frame_world_side(rig, side="R")


def product_matrix(obj, c_loc, C, axis, twist_deg, delta=None):
    """World matrix placing object's local bbox center c_loc at C with local +Z -> axis (+ twist), optional rigid delta."""
    Mo = obj.matrix_world.copy()
    R3 = Mo.to_3x3()
    cur_axis = (R3 @ Vector((0, 0, 1))).normalized()
    dq = cur_axis.rotation_difference(Vector(axis).normalized())
    R_new = dq.to_matrix() @ R3
    Rt = Matrix.Rotation(math.radians(twist_deg), 3, Vector(axis).normalized())
    M = Matrix.Translation(Vector(C)) @ (Rt @ R_new).to_4x4() @ Matrix.Translation(-Vector(c_loc))
    if delta is not None:
        M = delta @ M
    return M


def product_matrix_from_grip(obj, grip, twist_deg=0.0, delta=None):
    """Universal product placement matrix supporting both cylindrical (axis) and full-3D (obj_quat) grips."""
    if "obj_quat" in grip:
        q = grip["obj_quat"]
        R_new = Quaternion((q[0], q[1], q[2], q[3])).to_matrix()
        # Preserve original object scale if any
        s = obj.matrix_world.to_scale()
        S3 = Matrix.Diagonal((s.x, s.y, s.z))
        M = Matrix.Translation(Vector(grip["center"])) @ (R_new @ S3).to_4x4() @ Matrix.Translation(-Vector(grip["c_loc"]))
        if delta is not None:
            M = delta @ M
        return M
    return product_matrix(obj, grip["c_loc"], grip["center"], grip["axis"], twist_deg, delta=delta)


def qmul(a, b):
    wa, xa, ya, za = a
    wb, xb, yb, zb = b
    return [
        wa * wb - xa * xb - ya * yb - za * zb,
        wa * xb + xa * wb + ya * zb - za * yb,
        wa * yb - xa * zb + ya * wb + za * xb,
        wa * zb + xa * yb - ya * xb + za * wb,
    ]


def build_jittered_pose(
    base_quats, grip_quats, rng,
    finger_jitter_deg=1.8, thumb_jitter_deg=1.0,
    arm_spec_deg=None, side="R",
    load_mass_kg=0.35, active_digits=None,
):
    """Apply physics-aware local jitter on top of solved grip_quats + arm chain (.R or .L).

    Active grasping digits squeeze STRICTLY INWARD (proportional to item weight, zero outward air-gap!),
    so soft-tissue pad compression flattens the fingertip pads flush onto the object with zero floating gaps.
    Free (non-grasping) digits keep natural relaxed bilateral variation.
    """
    q = dict(base_quats)
    q.update(grip_quats)
    w_load = max(0.0, min(1.0, (float(load_mass_kg) - 0.10) / 0.90))
    act_set = set(active_digits) if active_digits is not None else {1, 2, 3, 4, 5}
    rec = {
        "finger_jitter_deg": finger_jitter_deg,
        "thumb_jitter_deg": thumb_jitter_deg,
        "load_mass_kg": round(float(load_mass_kg), 3),
        "side": side,
        "arm": {},
    }

    for fi in FINGER_IDS:
        is_act = (fi in act_set)
        for j in (1, 2, 3):
            bn = f"finger{fi}-{j}.{side}"
            if bn not in q or finger_jitter_deg <= 0:
                continue
            if is_act:
                # Firm inward clamping proportional to object weight (never opens an outward air gap!)
                # Proximal/middle joints drive the pad firmly onto the surface; distal tip presses gently
                j_gain = 1.0 if j == 2 else (0.75 if j == 1 else 0.55)
                deg = float(rng.uniform(0.35, max(0.75, finger_jitter_deg) + 2.2 * w_load)) * j_gain
            else:
                deg = float(rng.uniform(-finger_jitter_deg * 1.4, finger_jitter_deg * 1.4))
            dq = Euler((math.radians(deg), 0.0, 0.0), "XYZ").to_quaternion()
            q[bn] = qmul(q[bn], [dq.w, dq.x, dq.y, dq.z])

    for j, bn in ((1, f"finger1-1.{side}"), (2, f"finger1-2.{side}")):
        if bn in q and thumb_jitter_deg > 0:
            if 1 in act_set:
                deg = float(rng.uniform(0.25, max(0.6, thumb_jitter_deg) + 1.8 * w_load)) * (0.8 if j == 1 else 1.0)
            else:
                deg = float(rng.uniform(-thumb_jitter_deg, thumb_jitter_deg))
            dq = Euler((math.radians(deg), 0.0, 0.0), "XYZ").to_quaternion()
            q[bn] = qmul(q[bn], [dq.w, dq.x, dq.y, dq.z])

    if arm_spec_deg:
        for bn, lim in arm_spec_deg.items():
            if bn in q and lim > 0:
                ax = np.array([rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)])
                ax /= np.linalg.norm(ax)
                deg = float(rng.uniform(-lim, lim))
                h = math.radians(deg) * 0.5
                dq = [math.cos(h), ax[0] * math.sin(h), ax[1] * math.sin(h), ax[2] * math.sin(h)]
                q[bn] = qmul(q[bn], dq)
                rec["arm"][bn] = {"axis": [float(x) for x in ax], "deg": deg}

    return q, rec


def _set_world_bone_rot(rig, bname, R_world_delta):
    pb = rig.pose.bones[bname]
    pb.rotation_mode = "QUATERNION"
    bpy.context.view_layer.update()
    M_cur = (rig.matrix_world @ pb.matrix).to_3x3().normalized()
    R_local_delta = M_cur.transposed() @ R_world_delta @ M_cur
    pb.rotation_quaternion = (pb.rotation_quaternion @ R_local_delta.to_quaternion()).normalized()
    bpy.context.view_layer.update()


def _aim_bone_toward(rig, bname, target_world):
    pb = rig.pose.bones[bname]
    bpy.context.view_layer.update()
    head_w = rig.matrix_world @ pb.head
    tail_w = rig.matrix_world @ pb.tail
    cur_dir = (tail_w - head_w).normalized()
    des_dir = (Vector(target_world) - head_w).normalized()
    dq = cur_dir.rotation_difference(des_dir)
    _set_world_bone_rot(rig, bname, dq.to_matrix())


def solve_arm_ik_to_wrist(
    rig,
    wrist_target_world,
    pole_dir_world=None,
    forearm_roll_delta_deg=0.0,
    wrist_ext_delta_deg=0.0,
    wrist_ulnar_delta_deg=0.0,
    side="R",
    auto_pronate_overhand=True,
    target_palm_world=None,
    hand_orient="overhand",
    load_mass_kg=0.0,
):
    """True 1-DOF anatomical hinge 2-bone IK + 3-orientation natural forearm biomechanics (0.00 deg elbow dislocation!).

    Supports all 3 real-world CCTV hand orientations observed in pose/#00..#29 without bare-arm distortion:
      - 'overhand'  : 手在上/手背朝上 (elbow pole gently outward-down, forearm pronated)
      - 'side_hold' : 手在侧/大拇指朝上 (elbow pole neutral-down, palm facing inward perpendicular to forearm)
      - 'underhand' : 手在下托物/掌心朝上 (elbow pole dropped & gently inward toward waist so shoulder external
                      rotation contributes ~30-35 deg, keeping lowerarm02 supination comfortably within [-86, +86] deg!)

    1) Bisects the EXACT pure +X hinge flexion angle theta on lowerarm01 (ry=0, rz=0 always!) so
       |wrist - shoulder| matches |target - shoulder| to <0.01mm.
    2) Applies ONE rigid 3D rotation to upperarm01 aligning (S->W) to (S->T) and rolling the elbow bend
       direction cleanly to the orientation-matched anatomical pole.
    3) Analytically solves lowerarm02.Y forearm pronation/supination strictly within physiological bounds
       so the bare forearm / sweater sleeve NEVER candy-wraps!
    """
    ua1 = f"upperarm01.{side}"
    ua2 = f"upperarm02.{side}"
    la1 = f"lowerarm01.{side}"
    la2 = f"lowerarm02.{side}"
    wr = f"wrist.{side}"
    clav = f"clavicle.{side}"

    # Save wrist local rotation (fine grasp adjustment); reset lowerarm02 when auto-orienting forearm
    q_la2_saved = rig.pose.bones[la2].rotation_quaternion.copy()
    q_wr_saved = rig.pose.bones[wr].rotation_quaternion.copy()

    rig.pose.bones[ua2].rotation_mode = "QUATERNION"
    rig.pose.bones[ua2].rotation_quaternion = Quaternion()
    rig.pose.bones[la1].rotation_mode = "QUATERNION"
    rig.pose.bones[la2].rotation_mode = "QUATERNION"
    rig.pose.bones[la2].rotation_quaternion = Quaternion() if auto_pronate_overhand else q_la2_saved
    rig.pose.bones[wr].rotation_mode = "QUATERNION"
    rig.pose.bones[wr].rotation_quaternion = q_wr_saved
    bpy.context.view_layer.update()

    # 0) Natural anatomical clavicle protraction & elevation follow-through (verified MPFB2 axes:
    #    +X = forward protraction (-Y) on BOTH .R & .L; +Z = elevation (+Z) on .L, depression (-Z) on .R!)
    pb_cl = rig.pose.bones.get(clav)
    if pb_cl is not None:
        pb_cl.rotation_mode = "QUATERNION"
        S0 = (rig.matrix_world @ rig.pose.bones[ua1].head).copy()
        T_v = Vector(wrist_target_world)
        R_rig0 = rig.matrix_world.to_3x3().normalized()
        rel_loc = R_rig0.transposed() @ (T_v - S0)
        # Rig local -Y is forward, +Z is up; keep subtle (max 5 deg) so shoulder NEVER shrugs into neck/ear!
        # Heavy items (load_mass_kg >= 0.40) visibly depress the carrying clavicle by up to -2.8 deg under gravity!
        w_load = max(0.0, min(1.0, (float(load_mass_kg) - 0.15) / 0.90))
        fwd_amt = max(0.0, min(1.0, (-rel_loc.y - 0.20) / 0.36))
        up_amt = max(-0.3, min(1.0, (rel_loc.z + 0.06) / 0.38))
        elev_sign = -1.0 if side == "R" else 1.0  # -Z elevates R clavicle, +Z elevates L clavicle!
        cl_prot = math.radians(max(0.0, min(5.0, fwd_amt * 4.5)))
        cl_elev_deg = max(-3.8, min(4.2, up_amt * 3.8 - 2.8 * w_load))
        cl_elev = math.radians(cl_elev_deg) * elev_sign
        dq_cl = Euler((cl_prot, 0.0, cl_elev), "XYZ").to_quaternion()
        pb_cl.rotation_quaternion = (pb_cl.rotation_quaternion @ dq_cl).normalized()
        bpy.context.view_layer.update()

    S = (rig.matrix_world @ rig.pose.bones[ua1].head).copy()
    T = Vector(wrist_target_world)

    def _dist_at(theta_rad):
        rig.pose.bones[la1].rotation_quaternion = Euler((theta_rad, 0.0, 0.0), "XYZ").to_quaternion()
        bpy.context.view_layer.update()
        return ((rig.matrix_world @ rig.pose.bones[wr].head) - S).length

    lo_ang, hi_ang = math.radians(14.0), math.radians(122.0)
    d_max = _dist_at(lo_ang)
    d_min = _dist_at(hi_ang)
    ST = T - S
    d_des = max(d_min + 0.005, min(d_max - 0.005, ST.length))
    T_clamped = S + ST.normalized() * d_des

    # 1) Exact 1D bisection for pure +X elbow hinge flexion angle
    lo, hi = lo_ang, hi_ang
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if _dist_at(mid) > d_des:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi)
    rig.pose.bones[la1].rotation_quaternion = Euler((theta, 0.0, 0.0), "XYZ").to_quaternion()
    bpy.context.view_layer.update()

    # 2) Single rigid rotation on upperarm01 aligning shoulder->wrist & anatomy-matched elbow pole
    W_cur = rig.matrix_world @ rig.pose.bones[wr].head
    u_cur = (W_cur - S).normalized()
    u_des = (T_clamped - S).normalized()
    _set_world_bone_rot(rig, ua1, u_cur.rotation_difference(u_des).to_matrix())

    sgn = 1.0 if side == "R" else -1.0
    E_now = rig.matrix_world @ rig.pose.bones[la1].head
    el_cur = (E_now - S) - u_des * (E_now - S).dot(u_des)
    w_load = max(0.0, min(1.0, (float(load_mass_kg) - 0.15) / 0.90))
    if pole_dir_world is None:
        R_rig = rig.matrix_world.to_3x3().normalized()
        # Carrying heavier weight pulls the elbow slightly deeper downward & tucked closer to the torso (biceps load brace!)
        if hand_orient == "underhand":
            pole_loc = Vector(((0.04 + 0.06 * w_load) * sgn, 0.24, -0.97 - 0.10 * w_load))
        elif hand_orient == "side_hold":
            pole_loc = Vector(((-0.14 + 0.08 * w_load) * sgn, 0.20, -0.97 - 0.12 * w_load))
        else:
            pole_loc = Vector(((-0.28 + 0.10 * w_load) * sgn, 0.16, -0.95 - 0.14 * w_load))
        pole_w = (R_rig @ pole_loc).normalized()
    else:
        pole_w = Vector(pole_dir_world).normalized()
    el_des = pole_w - u_des * pole_w.dot(u_des)
    if el_cur.length > 1e-4 and el_des.length > 1e-4:
        el_cur.normalize()
        el_des.normalize()
        sin_r = u_des.dot(el_cur.cross(el_des))
        cos_r = max(-1.0, min(1.0, el_cur.dot(el_des)))
        _set_world_bone_rot(rig, ua1, Matrix.Rotation(math.atan2(sin_r, cos_r), 3, u_des))

    # 3) Analytic forearm pronation/supination strictly on lowerarm02 (keeps elbow 0.0deg twist!)
    pb_la2 = rig.pose.bones[la2]
    if auto_pronate_overhand:
        bpy.context.view_layer.update()
        fa_h = rig.matrix_world @ pb_la2.head
        fa_t = rig.matrix_world @ pb_la2.tail
        fa_axis = (fa_t - fa_h).normalized()
        hf = hand_frame_world_side(rig, side=side)
        palm_cur = hf["palm_normal"]

        # Forearm-relative horizontal inward vector (100% invariant to customer yaw & cross-body reach!)
        up_w = Vector((0.0, 0.0, 1.0))
        fa_right = fa_axis.cross(up_w)
        if fa_right.length < 1e-3:
            fa_right = Vector((1.0, 0.0, 0.0))
        else:
            fa_right.normalize()
        inward_fa = (-fa_right if side == "R" else fa_right)

        if target_palm_world is not None:
            t_palm = Vector(target_palm_world).normalized()
        elif hand_orient == "underhand":
            # Natural oblique underhand power-wrap (pose/#08,#11,#14,#15,#17,#21,#28):
            # Palm angled ~42-55 deg up-inward (NEVER flat 90 deg waiter tray!) so BOTH opposing thumb & curled
            # fingers visibly clamp the product from below/side while product sits above the hand!
            t_palm = (Vector((0.0, 0.0, 0.64)) + inward_fa * 0.77).normalized()
        elif hand_orient == "side_hold":
            # Palm facing INWARD perpendicular to forearm -> thumb points straight UP (+Z) (pose/#02,#06,#10,#22,#24)!
            t_palm = (inward_fa * 0.96 + Vector((0.0, 0.0, -0.05))).normalized()
        else:
            # Overhand: palm DOWN (-Z) & gently inward/forward -> back of hand faces top CCTV camera (pose/#00,#01,#07,#27)!
            t_palm = (Vector((0.0, 0.0, -0.94)) + inward_fa * 0.24).normalized()

        p_cur = palm_cur - fa_axis * palm_cur.dot(fa_axis)
        p_des = t_palm - fa_axis * t_palm.dot(fa_axis)
        alpha_align = 0.0
        if p_cur.length > 1e-3 and p_des.length > 1e-3:
            p_cur.normalize()
            p_des.normalize()
            sin_a = fa_axis.dot(p_cur.cross(p_des))
            cos_a = max(-1.0, min(1.0, p_cur.dot(p_des)))
            alpha_align = math.atan2(sin_a, cos_a)

        total_y = alpha_align + math.radians(forearm_roll_delta_deg * sgn)
        # Strict physiological forearm rotation limits ([-88 deg supin, +88 deg pronat] -> ZERO candy-wrap!)
        pronate_rad = -total_y * sgn
        pronate_rad = max(math.radians(-86.0), min(math.radians(88.0), pronate_rad))
        total_y = -pronate_rad * sgn
        pb_la2.rotation_quaternion = Euler((0.0, total_y, 0.0), "XYZ").to_quaternion()
    elif abs(forearm_roll_delta_deg) > 1e-3:
        dq = Euler((0.0, math.radians(forearm_roll_delta_deg * sgn), 0.0), "XYZ").to_quaternion()
        pb_la2.rotation_quaternion = (pb_la2.rotation_quaternion @ dq).normalized()

    if abs(wrist_ext_delta_deg) > 1e-3 or abs(wrist_ulnar_delta_deg) > 1e-3:
        pb = rig.pose.bones[wr]
        dq = Euler((math.radians(-wrist_ext_delta_deg), 0.0, math.radians(wrist_ulnar_delta_deg * sgn)), "XYZ").to_quaternion()
        pb.rotation_quaternion = (pb.rotation_quaternion @ dq).normalized()

    # 4) Physics-grounded gravitational wrist sag under load (tilts hand gently downward toward world -Z!)
    #    Uses exact 3D world-to-wrist projection so direction is ALWAYS physically downward for overhand/side_hold/underhand & R/L!
    if w_load > 0.05:
        bpy.context.view_layer.update()
        hf_g = hand_frame_world_side(rig, side=side)
        h_fwd = hf_g["hand_fwd"]
        grav_down = Vector((0.0, 0.0, -1.0))
        sag_axis = h_fwd.cross(grav_down)
        if sag_axis.length > 0.15:
            sag_axis.normalize()
            # Natural gravitational wrist yield: 2.5 deg (light-medium 350g) up to 9.5 deg (heavy 1.05kg jug)
            sag_rad = math.radians(2.5 + 7.0 * w_load)
            _set_world_bone_rot(rig, wr, Matrix.Rotation(sag_rad, 3, sag_axis))

    bpy.context.view_layer.update()
    return (rig.matrix_world @ rig.pose.bones[wr].head).copy()


def build_empty_hand_pose(base_quats, rng, side="R"):
    """Build a natural relaxed open/reaching empty-hand pose (.R or .L) for Hard Negative samples."""
    q = dict(base_quats)
    sgn = 1.0 if side == "R" else -1.0
    openness = rng.uniform(0.55, 1.25)
    arch = rng.uniform(0.25, 0.65)
    for bn, rx0, rz0 in [
        (f"metacarpal1.{side}", 2.0, -1.5),
        (f"metacarpal2.{side}", 4.0, 0.0),
        (f"metacarpal3.{side}", 7.0, 1.5),
        (f"metacarpal4.{side}", 10.0, 3.0),
    ]:
        e = Euler((math.radians(rx0 * arch), 0.0, math.radians(rz0 * arch * sgn)), "XYZ").to_quaternion()
        q[bn] = [e.w, e.x, e.y, e.z]

    for k, fi in enumerate(FINGER_IDS):
        casc = 1.0 + 0.14 * k
        mcp = (16.0 * casc * openness) + rng.uniform(-4.0, 4.0)
        pip = (22.0 * casc * openness) + rng.uniform(-5.0, 5.0)
        dip = (12.0 * casc * openness) + rng.uniform(-3.0, 3.0)
        splay = ((3.5 - 2.3 * k) + rng.uniform(-2.5, 2.5)) * sgn
        for j, (rx, rz) in enumerate([(mcp, splay), (pip, 0.0), (dip, 0.0)], start=1):
            e = Euler((math.radians(rx), 0.0, math.radians(rz)), "XYZ").to_quaternion()
            q[f"finger{fi}-{j}.{side}"] = [e.w, e.x, e.y, e.z]

    t1 = Euler((
        math.radians(rng.uniform(10, 24)),
        math.radians(rng.uniform(-26, -12) * sgn),
        math.radians(rng.uniform(-22, -8) * sgn),
    ), "XYZ").to_quaternion()
    t2 = Euler((math.radians(rng.uniform(8, 22)), 0.0, 0.0), "XYZ").to_quaternion()
    t3 = Euler((math.radians(rng.uniform(6, 20)), 0.0, 0.0), "XYZ").to_quaternion()
    q[f"finger1-1.{side}"] = [t1.w, t1.x, t1.y, t1.z]
    q[f"finger1-2.{side}"] = [t2.w, t2.x, t2.y, t2.z]
    q[f"finger1-3.{side}"] = [t3.w, t3.x, t3.y, t3.z]
    return q


def kelvin_to_rgb(kelvin):
    """Convert color temperature (3000K..7500K) to normalized linear-ish RGB tuple for Blender lights."""
    t = max(1000.0, min(12000.0, float(kelvin))) / 100.0
    if t <= 66.0:
        r = 1.0
        g = max(0.0, min(1.0, (99.4708025861 * math.log(t) - 161.1195681661) / 255.0))
        b = 0.0 if t <= 19.0 else max(0.0, min(1.0, (138.5177312231 * math.log(t - 10.0) - 305.0447927307) / 255.0))
    else:
        r = max(0.0, min(1.0, (329.698727446 * ((t - 60.0) ** -0.1332047592)) / 255.0))
        g = max(0.0, min(1.0, (288.1221695283 * ((t - 60.0) ** -0.0755148492)) / 255.0))
        b = 1.0
    return (r, g, b)
