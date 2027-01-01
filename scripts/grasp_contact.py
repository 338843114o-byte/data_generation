"""Contact fitting on the evaluated MPFB hand, in product-local millimetres."""
import math

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

MAX_PENETRATION = 0.62
MAX_PAD_GAP = 0.85
DIGITS = range(1, 6)


def center_wrap(sku, mode):
    if sku in ("银鹭八宝粥", "东鹏特饮", "CoCo罐"):
        return mode in ("cyl_side_wrap", "cyl_precision_3finger")
    return sku in ("酸酸乳原味", "酸酸乳蓝莓", "酸酸乳草莓", "王老吉") and mode in ("box_side_wrap", "box_diagonal_carry")


def heavy_palm_wrap(sku, mode):
    """Heavy 1L jugs need deep palm/thenar cradle + firm opposing wrap."""
    return sku == "冰红茶" and mode in ("large_bottle_shoulder", "bottle_upper_shoulder_pull", "bottle_underhand_cradle")


def power_palm_wrap(sku, mode):
    """Power-wrap modes where the palm must seat firmly against the package (no C-clamp air gap)."""
    return mode in (
        "cyl_side_wrap",
        "bottle_horiz_mid",
        "bottle_upper_shoulder_pull",
        "large_bottle_shoulder",
        "bottle_underhand_cradle",
        "box_side_wrap",
        "box_diagonal_carry",
        "long_box_wrap",
        "bucket_full_body_hug",
    )


def load_digits(mode, active):
    # Index (2) and middle (3) must always remain load-bearing; never drop D2 into a clenched fist
    # or drop D4 on a power wrap (which creates weird isolated ring-finger curling).
    if mode in ("pouch_side_hold", "box_end_pinch", "cyl_precision_3finger"):
        return [1, 2, 3]
    if mode in ("cyl_side_wrap", "box_side_wrap", "box_diagonal_carry",
                "pouch_flat_pinch", "pouch_thumb_face_grab",
                "large_bottle_shoulder", "bottle_upper_shoulder_pull", "bottle_underhand_cradle",
                "bucket_full_body_hug"):
        return [1, 2, 3, 4]
    if mode in ("bottle_horiz_mid", "long_box_wrap"):
        return [1, 2, 3, 4, 5]
    kept = sorted(set(active) | {1, 2})
    return kept


class ProductSurface:
    def __init__(self, obj):
        mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        self.scale = np.array(obj.matrix_world.to_scale()) * 1000
        xyz = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", xyz)
        points = xyz.reshape(-1, 3) * self.scale
        self.low, self.high = points.min(0), points.max(0)
        self.center = Vector((self.low + self.high) / 2)
        self.radius = (self.high - self.low).dot(self.high - self.low) ** 0.5
        self.tree = BVHTree.FromPolygons(points, [p.vertices[:] for p in mesh.polygons])

    def distances(self, points):
        # Packaging includes nested shells and labels with inconsistent winding.
        # Classify inside from the outermost radial hit, as in the offline solver.
        in_box = ((points >= self.low) & (points <= self.high)).all(axis=1)
        gaps = np.empty(len(points))
        normals = np.empty_like(points)
        for i, point in enumerate(points):
            p = Vector(point)
            nearest, normal, _, dist = self.tree.find_nearest(p)
            inside = False
            if in_box[i]:
                ray = (p - self.center).normalized()
                hit = self.tree.ray_cast(self.center + ray * self.radius, -ray, self.radius)[0]
                inside = hit is not None and (hit - p).dot(ray) > 0
            gaps[i] = -dist if inside else dist
            if dist > 1e-5:
                normal = (p - nearest) / gaps[i]
            normals[i] = normal
        return gaps, normals


class HandMesh:
    """Cache topology and skinning weights only. Coordinates are read for every pose."""
    def __init__(self, body, mesh, side):
        groups = {body.vertex_groups[f"finger{i}-{j}.{side}"].index: (i-1)*3+j-1
                  for i in DIGITS for j in range(1, 4)}
        palm = {body.vertex_groups[f"metacarpal{i}.{side}"].index for i in range(1, 5)}
        palm.add(body.vertex_groups[f"wrist.{side}"].index)
        mc1_id = body.vertex_groups[f"metacarpal1.{side}"].index
        mc234_ids = {body.vertex_groups[f"metacarpal{i}.{side}"].index for i in range(2, 5)}
        mc2_id = body.vertex_groups[f"metacarpal2.{side}"].index
        group_ids = groups.keys() | palm
        weights = []
        w_mc1_list = []
        w_mc2_list = []
        w_mc234_list = []
        indices = []
        for vertex in mesh.vertices:
            row = {g.group: g.weight for g in vertex.groups if g.weight > 0.001}
            if not group_ids.intersection(row):
                continue
            w = np.zeros(16)
            mc1_v = 0.0
            mc2_v = 0.0
            mc234_v = 0.0
            for group, value in row.items():
                if group in groups:
                    w[groups[group]] = value
                elif group in palm:
                    w[15] += value
                    if group == mc1_id:
                        mc1_v += value
                    if group == mc2_id:
                        mc2_v += value
                    if group in mc234_ids:
                        mc234_v += value
            if w.sum() > 0.05:
                indices.append(vertex.index)
                weights.append(w)
                w_mc1_list.append(mc1_v)
                w_mc2_list.append(mc2_v)
                w_mc234_list.append(mc234_v)
        if not indices:
            raise RuntimeError("Evaluated hand has no deform weights")
        self.ids = np.array(indices)
        weights = np.array(weights)
        w_mc1 = np.array(w_mc1_list)
        w_mc2 = np.array(w_mc2_list)
        w_mc234 = np.array(w_mc234_list)
        self.palm = weights[:, 15] > 0.30
        fingers = weights[:, :15].reshape(-1, 5, 3)
        self.mcp_palm = (w_mc234 + 0.45 * fingers[:, 1:, 0].sum(axis=1)) > 0.32
        w_th_base = w_mc1 + fingers[:, 0, 0]
        w_ix_base = w_mc2 + fingers[:, 1, 0]
        self.thumb_web = (w_th_base > 0.25) | ((w_th_base > 0.08) & (w_ix_base > 0.06))
        self.joint_weights = fingers[:, :, ::-1].cumsum(axis=2)[:, :, ::-1].reshape(-1, 15)
        self.labels = weights.argmax(axis=1) // 3
        self.tips = [fingers[:, i, 2] > 0.25 for i in range(5)]
        # Thumb (i=0) MUST use its true distal pad (finger1-3) so base/web contact on finger1-2
        # can never satisfy pad_mm[1] while the thumb tip floats 10-18mm away from a carton!
        self.pads = [fingers[:, 0, 2] > 0.35] + [fingers[:, i, 1:].sum(axis=1) > 0.55 for i in range(1, 5)]
        self.prox_masks = [fingers[:, i, 0] > 0.32 for i in range(5)]
        self.mid_masks = [fingers[:, i, 1] > 0.30 for i in range(5)]
        mapping = np.full(len(mesh.vertices), -1, dtype=int)
        mapping[self.ids] = np.arange(len(self.ids))
        triangles = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", triangles)
        triangles = mapping[triangles.reshape(-1, 3)]
        self.triangles = triangles[(triangles >= 0).all(axis=1)]

    def collision_pairs(self, points):
        # Ignore neighbouring triangles along the shared web between fingers.
        labels = self.labels[self.triangles]
        trees = []
        pairs = []
        for digit in range(5):
            faces = self.triangles[(labels == digit).all(axis=1)]
            tree = BVHTree.FromPolygons(points, faces, all_triangles=True)
            for prev, other in enumerate(trees):
                if tree.overlap(other):
                    pairs.append((prev + 1, digit + 1))
            trees.append(tree)
        return pairs

    def collisions(self, points):
        return bool(self.collision_pairs(points))


class ContactFit:
    def __init__(self, rig, body, obj, side, surface, active):
        self.rig, self.body, self.obj = rig, body, obj
        self.side, self.surface, self.active = side, surface, active
        self.center_wrap = False
        self.palm_support = False
        self.full_phalanx_wrap = False
        self.max_palm_gap = MAX_PAD_GAP
        self.min_opposition = -0.1
        self.max_thumb_height = None
        self.bones = [rig.pose.bones[f"finger{i}-{j}.{side}"] for i in DIGITS for j in range(1, 4)]
        self.topology = None

    def measure(self):
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        mesh = self.body.evaluated_get(dg).data
        if self.topology is None:
            self.topology = HandMesh(self.body, mesh, self.side)
        hand = self.topology
        obj_inv = self.obj.matrix_world.inverted()
        transform = obj_inv @ self.body.matrix_world
        rot3 = np.array(transform.to_3x3())
        xyz = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", xyz)
        local = xyz.reshape(-1, 3)[hand.ids] @ rot3.T
        self.points = (local + np.array(transform.translation)) * self.surface.scale

        vn_all = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("normal", vn_all)
        vn_loc = (vn_all.reshape(-1, 3)[hand.ids] @ rot3.T) * self.surface.scale
        self.vnormals = vn_loc / np.maximum(1e-8, np.linalg.norm(vn_loc, axis=1, keepdims=True))

        # Exact anatomical palm & thumb-web normals in product-local space
        mw_rig = obj_inv @ self.rig.matrix_world
        def _bpos(bname):
            return np.array(mw_rig @ self.rig.pose.bones[f"{bname}.{self.side}"].head) * self.surface.scale
        p_w = _bpos("wrist")
        p_i = _bpos("finger2-1")
        p_m = _bpos("finger3-1")
        p_r = _bpos("finger4-1")
        p_p = _bpos("finger5-1")
        kn = 0.25 * (p_i + p_m + p_r + p_p)
        fwd = kn - p_w
        fwd /= max(1e-8, np.linalg.norm(fwd))
        rad_raw = p_i - p_p
        rad_raw /= max(1e-8, np.linalg.norm(rad_raw))
        palm_n = np.cross(rad_raw, fwd) if self.side == "R" else np.cross(fwd, rad_raw)
        palm_n /= max(1e-8, np.linalg.norm(palm_n))
        rad = (np.cross(fwd, palm_n) if self.side == "R" else np.cross(palm_n, fwd))
        rad /= max(1e-8, np.linalg.norm(rad))
        web_n = 0.62 * palm_n + 0.52 * fwd - 0.32 * rad
        web_n /= max(1e-8, np.linalg.norm(web_n))
        self.palm_normal = palm_n

        palmar_dot = self.vnormals @ palm_n
        web_dot = self.vnormals @ web_n
        palmar_p = hand.palm & (palmar_dot > 0.08)
        self.palmar_palm_rows = np.flatnonzero(palmar_p if np.any(palmar_p) else hand.palm)
        mcp_p = hand.mcp_palm & (palmar_dot > 0.08)
        self.mcp_palm_rows = np.flatnonzero(mcp_p if np.any(mcp_p) else hand.mcp_palm)
        web_p = hand.thumb_web & ((web_dot > 0.05) | (palmar_dot > 0.08))
        self.web_palm_rows = np.flatnonzero(web_p if np.any(web_p) else hand.thumb_web)

        self.gaps, self.normals = self.surface.distances(self.points)
        self.axes = []
        self.origins = []
        self.pads = []
        self.prox_pads = []
        self.mid_pads = []
        dorsal_flags = palmar_dot < -0.32
        for j, bone in enumerate(self.bones):
            matrix = mw_rig @ bone.matrix
            self.origins.append(np.array(matrix.translation) * self.surface.scale)
            axes = np.array(matrix.to_3x3()).T * self.surface.scale
            axes /= np.linalg.norm(axes, axis=1)[:, None]
            self.axes.append(axes)
            d_idx = j // 3
            ph_idx = j % 3
            vn_z = self.vnormals @ axes[2]
            nor_z = self.normals @ axes[2]
            if ph_idx == 0:
                p_mask = hand.prox_masks[d_idx] & (nor_z < 0.32) & (vn_z > -0.05)
                self.prox_pads.append(np.flatnonzero(p_mask))
            elif ph_idx == 1:
                m_mask = hand.mid_masks[d_idx] & (nor_z < 0.34) & (vn_z > -0.10)
                self.mid_pads.append(np.flatnonzero(m_mask))
            else:
                # Positive local X flexes the digit toward +Z. Reject dorsal/nail contact (>0.45 or dorsal vnormal).
                pad = hand.pads[d_idx] & (nor_z < 0.45) & (vn_z > -0.18)
                self.pads.append(np.flatnonzero(pad))
                dorsal_flags = dorsal_flags | (hand.tips[d_idx] & (vn_z < -0.25))
        self.dorsal_mask = dorsal_flags
        self.contacts = {}
        self.prox_contacts = {}
        self.mid_contacts = {}
        for i in self.active:
            rows = self.pads[i-1]
            if len(rows):
                self.contacts[i] = rows[np.argsort(self.gaps[rows])[:4]]
            prows = self.prox_pads[i-1]
            if len(prows):
                self.prox_contacts[i] = prows[np.argsort(self.gaps[prows])[:2]]
            mrows = self.mid_pads[i-1]
            if len(mrows):
                self.mid_contacts[i] = mrows[np.argsort(self.gaps[mrows])[:2]]

    def intersects(self, other):
        a = BVHTree.FromPolygons(self.points, self.topology.triangles, all_triangles=True)
        b = BVHTree.FromPolygons(other.points, other.topology.triangles, all_triangles=True)
        return bool(a.overlap(b))

    def audit(self):
        hand = self.topology
        gaps = self.gaps
        primary = {i: float(gaps[rows[0]]) for i, rows in self.contacts.items()}
        normals = {i: self.normals[rows].mean(0) for i, rows in self.contacts.items()}
        opposition = min((float(normals[1] @ n) for i, n in normals.items()
                          if i != 1 and 1 in normals), default=1.0)
        heights = {i: float((self.points[rows[0], 2] - self.surface.low[2]) /
                            (self.surface.high[2] - self.surface.low[2])) for i, rows in self.contacts.items()}
        palmar_min = float(gaps[self.palmar_palm_rows].min())
        palmar_p25 = float(np.percentile(gaps[self.palmar_palm_rows], 25))
        mcp_min = float(gaps[self.mcp_palm_rows].min()) if len(self.mcp_palm_rows) else palmar_min
        web_min = float(gaps[self.web_palm_rows].min()) if len(self.web_palm_rows) else palmar_min
        dorsal_min = float(gaps[self.dorsal_mask].min()) if np.any(self.dorsal_mask) else 0.0
        center_target = 0.56 if len(self.active) <= 3 else 0.50
        center_tol = 0.18 if len(self.active) <= 3 else 0.15

        # Biomechanical finger joint posture check (prevents swan-neck hyperextension, rigid straight fingers,
        # dropped-index fists, and grotesque isolated ring-finger curling).
        flex = [math.degrees(b.rotation_quaternion.to_euler("XYZ").x) for b in self.bones]
        act_set = set(self.active)
        min_act_pip = 14.0 if self.full_phalanx_wrap else 10.0
        min_act_pip_dip = 24.0 if self.full_phalanx_wrap else 16.0
        posture_reason = None
        if len(act_set) >= 2 and 2 not in act_set:
            posture_reason = "missing_index"
        elif flex[1] < -4.0 or flex[2] < -4.0:
            posture_reason = "finger_hyperext"
        else:
            for d in range(2, 6):
                mcp, pip, dip = flex[(d - 1) * 3 : d * 3]
                if mcp < -3.0 or pip < 5.0 or dip < 3.0:
                    posture_reason = "finger_hyperext"
                    break
                if d in act_set and (pip < min_act_pip or (pip + dip) < min_act_pip_dip):
                    posture_reason = "straight_finger"
                    break
                if d not in act_set and (pip > 66.0 or dip > 48.0):
                    posture_reason = "free_finger_fist"
                    break
            if posture_reason is None:
                for d in (2, 3, 4):
                    m0, p0, _ = flex[(d - 1) * 3 : d * 3]
                    m1, p1, _ = flex[d * 3 : (d + 1) * 3]
                    both_act = (d in act_set) and ((d + 1) in act_set)
                    if both_act:
                        if abs(p0 - p1) > 32.0 or abs(m0 - m1) > 36.0:
                            posture_reason = "finger_disjoint"
                            break
                    else:
                        if abs(p0 - p1) > 42.0:
                            posture_reason = "finger_disjoint"
                            break
                if posture_reason is None and (4 not in act_set) and (5 not in act_set):
                    if flex[3 * 3 + 1] > flex[4 * 3 + 1] + 12.0:
                        posture_reason = "free_finger_fist"

        tips_by_d = {i: float(gaps[hand.tips[i-1]].min()) for i in DIGITS}
        palmar_seat = min(palmar_min, mcp_min, web_min) if self.palm_support else palmar_min
        reason = "ok"
        if gaps.min() < -MAX_PENETRATION:
            reason = "penetration"
        elif len(primary) != len(self.active) or max(primary.values(), default=math.inf) > MAX_PAD_GAP:
            reason = "pad_gap"
        elif 1 in self.active and tips_by_d[1] > 1.25:
            reason = "thumb_tip_gap"
        elif self.palm_support and palmar_seat > self.max_palm_gap:
            reason = "palm_gap"
        elif len(self.active) >= 2 and 1 in self.active and opposition > self.min_opposition:
            reason = "no_opposition"
        elif self.max_thumb_height is not None and 1 in heights and heights[1] > self.max_thumb_height:
            reason = "thumb_on_top_end"
        elif self.center_wrap and (abs(np.mean(list(heights.values())) - center_target) > center_tol or
                                   any(h < 0.04 or h > 0.955 for h in heights.values())):
            reason = "end_contact"
        elif hand.collisions(self.points):
            reason = "finger_collision"
        elif posture_reason is not None:
            reason = posture_reason
        return {
            "whole_min_mm": round(float(gaps.min()), 3),
            "palm_min_mm": round(palmar_min, 3),
            "palmar_p25_mm": round(palmar_p25, 3),
            "mcp_min_mm": round(mcp_min, 3),
            "web_min_mm": round(web_min, 3),
            "tips_mm": {i: round(float(gaps[hand.tips[i-1]].min()), 3) for i in DIGITS},
            "digit_mins_mm": {i: round(float(gaps[hand.labels == i-1].min()), 3) for i in DIGITS},
            "pad_mm": {i: round(g, 3) for i, g in primary.items()},
            "height_ratio": {i: round(h, 3) for i, h in heights.items()},
            "opposition": round(opposition, 3), "reason": reason,
        }

    def step(self, angles, delta, lock_object=False):
        # Linearize signed distance along each contact normal. Translation in mm,
        # local flexion and MCP spread in degrees. Re-evaluate DQ after each step.
        rows = []
        target = []
        weight = []
        finger_only_row = []
        pad_tgt = -0.12 if self.full_phalanx_wrap else -0.06
        for i, indices in self.contacts.items():
            rows.extend(indices)
            target.extend([pad_tgt] * len(indices))
            weight.extend([1.0] + [0.24] * (len(indices) - 1))
            finger_only_row.extend([False] * len(indices))
            if self.full_phalanx_wrap and float(self.gaps.min()) >= -0.45:
                # Gently seat middle & proximal phalanges using finger flexion ONLY (never shoving rigid object!)
                for r_m in self.mid_contacts.get(i, [])[:1]:
                    if -0.05 < self.gaps[r_m] < 4.5:
                        rows.append(r_m)
                        target.append(-0.08)
                        weight.append(0.38)
                        finger_only_row.append(True)
                for r_p in self.prox_contacts.get(i, [])[:1]:
                    if -0.05 < self.gaps[r_p] < 3.8:
                        rows.append(r_p)
                        target.append(-0.06)
                        weight.append(0.30)
                        finger_only_row.append(True)
        if self.palm_support:
            p_rows = self.palmar_palm_rows
            rows.append(p_rows[self.gaps[p_rows].argmin()])
            target.append(-0.10 if self.full_phalanx_wrap else min(0.15, self.max_palm_gap * 0.25))
            weight.append(1.0 if self.max_palm_gap <= 2.2 else 0.80)
            finger_only_row.append(False)
        n_pad = len(rows)
        if n_pad == 0:
            return None
        # Include points that could enter the package too deeply during this step.
        near = np.flatnonzero(self.gaps < 8)
        rows.extend(near)
        n = self.normals[rows]
        jac = np.zeros((len(rows), 23))
        if not lock_object:
            jac[:, :3] = -n
            for idx_r, f_only in enumerate(finger_only_row):
                if f_only:
                    jac[idx_r, :3] = 0.0
        for j in range(15):
            arm = self.points[rows] - self.origins[j]
            torque = np.cross(arm, n) * (math.pi / 180)
            torque *= self.topology.joint_weights[rows, j, None]
            jac[:, 3+j] = torque @ self.axes[j][0]
            if j % 3 == 0:
                jac[:, 18+j//3] = torque @ self.axes[j][2]
        w = np.array(weight)
        residual = (np.array(target) - self.gaps[rows[:n_pad]]) * w
        constraints = jac[n_pad:]
        jac = jac[:n_pad] * w[:, None]
        reg_diag = ([10.0]*3 if lock_object else [0.042]*3) + [0.012, 0.016, 0.012]*5 + [0.046]*5
        reg = np.diag(reg_diag)
        lhs = [jac, reg]
        rhs = [residual, -reg @ delta]
        act_set = set(self.active)
        min_pip_target = 22.0 if self.full_phalanx_wrap else 14.0
        for i in range(1, 5):
            j = 3 * i
            d_num = i + 1
            # Natural DIP ≈ 0.62 * PIP anatomical tendon coupling
            coupling = np.zeros(23)
            coupling[j + 4 : j + 6] = [-0.62, 1.0]
            lhs.append([coupling * 0.035])
            rhs.append([(0.62 * angles[j + 1] - angles[j + 2]) * 0.035])
            # Encourage curved wrap rather than flat straight fingers on active digits
            if d_num in act_set and angles[j + 1] < min_pip_target:
                bend_row = np.zeros(23)
                bend_row[j + 4] = 1.0
                lhs.append([bend_row * 0.040])
                rhs.append([(min_pip_target - angles[j + 1]) * 0.040])
            # Per-joint smoothness across adjacent fingers (prevents MCP/PIP swan-neck jumps!)
            if i > 1:
                both_act = (d_num in act_set) and ((d_num - 1) in act_set)
                w_sm = 0.026 if both_act else 0.012
                for k_ph, bias in ((0, 2.0), (1, 2.0), (2, 1.0)):
                    sm = np.zeros(23)
                    sm[3 + j - 3 + k_ph] = -1.0
                    sm[3 + j + k_ph] = 1.0
                    lhs.append([sm * w_sm])
                    rhs.append([(angles[j - 3 + k_ph] - angles[j + k_ph] + bias) * w_sm])
        # Allow snug soft-flesh pad compression down to -0.26mm (zero floating air gap, zero deep clipping!).
        # When starting from deeper DQ bulge penetration (< -0.45mm), strongly prioritize popping out to >= -0.10mm.
        deep_pen = float(self.gaps.min()) < -0.45
        c_wt = 7.5 if deep_pen else 3.5
        c_tgt = -0.05 if deep_pen else -0.16
        for _ in range(28):
            update = np.linalg.lstsq(np.vstack(lhs), np.concatenate(rhs), rcond=None)[0]
            if lock_object:
                update[:3] = 0.0
            predicted = self.gaps[near] + constraints @ update
            if not len(predicted) or predicted.min() >= -0.26:
                break
            worst = int(predicted.argmin())
            lhs.append([constraints[worst] * c_wt])
            rhs.append([(c_tgt - self.gaps[near[worst]]) * c_wt])
        t_norm = float(np.linalg.norm(update[:3]))
        a_max = float(np.abs(update[3:]).max()) if len(update) > 3 else 0.0
        scale = min(1.0, 2.0 / max(1e-6, t_norm), 4.0 / max(1.0, a_max))
        return update * scale

    def solve(self, iterations=12, refine=False, lock_object=False):
        if self.center_wrap and not lock_object:
            self.measure()
            if self.contacts:
                old_min = float(self.gaps.min())
                old_mat = self.obj.matrix_world.copy()
                mid = np.mean([self.points[idx[0], 2] for idx in self.contacts.values()])
                offset = (mid - self.surface.center.z) / self.surface.scale[2]
                if abs(offset) > 0.05 * (self.surface.high[2] - self.surface.low[2]) / self.surface.scale[2]:
                    for frac in (1.0, 0.5, 0.25):
                        self.obj.matrix_world = old_mat.copy()
                        self.obj.matrix_world.translation = old_mat @ Vector((0, 0, offset * frac))
                        self.measure()
                        if float(self.gaps.min()) >= min(-0.20, old_min - 0.05):
                            break
                    else:
                        self.obj.matrix_world = old_mat
        initial = self.obj.matrix_world.copy()
        base = [b.rotation_quaternion.to_euler("XYZ") for b in self.bones]
        start = np.degrees([e.x for e in base])
        delta = np.zeros(23)
        best = None
        for iteration in range(iterations + 1):
            self.measure()
            report = self.audit()
            if report["reason"] == "ok":
                best = (self.obj.matrix_world.copy(), [b.rotation_quaternion.copy() for b in self.bones], report)
                if not refine or iteration >= 3:
                    return report
            if iteration == iterations:
                break
            update = self.step(start + delta[3:18], delta, lock_object=lock_object)
            if update is None:
                break
            prev_min = float(self.gaps.min())
            prev_delta = delta.copy()
            # Proactively separate any colliding adjacent fingers (verified MPFB2 sign: +Z on .R moves ULNARLY toward pinky!).
            pairs = self.topology.collision_pairs(self.points)
            sep = np.zeros(23)
            if pairs:
                sgn = 1.0 if self.side == "R" else -1.0
                for d1, d2 in pairs:
                    sep[18 + (d1 - 1)] -= 2.4 * sgn  # move radial finger toward thumb
                    sep[18 + (d2 - 1)] += 2.4 * sgn  # move ulnar finger toward pinky
                    if d2 not in self.active:
                        sep[3 + (d2 - 1) * 3] -= 2.5
                    elif d1 not in self.active:
                        sep[3 + (d1 - 1) * 3] -= 2.5
            act_set = set(self.active)
            lo_lim = [-4.0, 0.0, 0.0]
            hi_lim = [66.0, 58.0, 52.0]
            for d_num in range(2, 6):
                if d_num in act_set:
                    if self.full_phalanx_wrap:
                        lo_lim.extend([0.0, 14.0, 8.0])
                        hi_lim.extend([76.0, 92.0, 64.0])
                    else:
                        lo_lim.extend([0.0, 10.0, 6.0])
                        hi_lim.extend([72.0, 84.0, 58.0])
                else:
                    lo_lim.extend([6.0, 16.0, 10.0])
                    hi_lim.extend([58.0, 64.0, 44.0])
            lo_arr = np.array(lo_lim)
            hi_arr = np.array(hi_lim)

            # Backtracking line-search: never let a linearized step deepen penetration!
            best_cand = None
            best_cmin = -1e9
            for alpha in (1.0, 0.5, 0.25, 0.10):
                cand = prev_delta + alpha * update + sep
                if lock_object:
                    cand[:3] = 0.0
                else:
                    cand[:3] = np.clip(cand[:3], -9, 9)
                cand[18:] = np.clip(cand[18:], -12, 12)
                cand[3:18] = np.clip(start + cand[3:18], lo_arr, hi_arr) - start
                if not lock_object:
                    matrix = initial.copy()
                    matrix.translation = initial @ Vector(cand[:3] / self.surface.scale)
                    self.obj.matrix_world = matrix
                for j, bone in enumerate(self.bones):
                    angle = base[j].copy()
                    angle.x += math.radians(cand[3+j])
                    if j % 3 == 0:
                        angle.z += math.radians(cand[18+j//3])
                    bone.rotation_quaternion = angle.to_quaternion()
                self.measure()
                cur_min = float(self.gaps.min())
                if cur_min > best_cmin:
                    best_cmin = cur_min
                    best_cand = cand.copy()
                thresh = prev_min - 0.02 if prev_min < -0.55 else -0.55
                if cur_min >= thresh:
                    delta = cand
                    break
            else:
                delta = best_cand
                if not lock_object:
                    matrix = initial.copy()
                    matrix.translation = initial @ Vector(delta[:3] / self.surface.scale)
                    self.obj.matrix_world = matrix
                for j, bone in enumerate(self.bones):
                    angle = base[j].copy()
                    angle.x += math.radians(delta[3+j])
                    if j % 3 == 0:
                        angle.z += math.radians(delta[18+j//3])
                    bone.rotation_quaternion = angle.to_quaternion()
        if best:
            if not lock_object:
                self.obj.matrix_world = best[0]
            for bone, quat in zip(self.bones, best[1]):
                bone.rotation_quaternion = quat
            bpy.context.view_layer.update()
            return best[2]
        return report


def deform_soft_pouch(fit, rng=None):
    """Physically deform a high-poly soft snack pouch mesh around the evaluated hand contact pads.

    Workflow (zero shelf pollution, 100% pixel-exact RGB/Depth/Mask synchronization):
      1. Gently squeeze active grasping fingers inward (+2.5..+4.5 deg flexion, collision-checked)
         so fingertip pads press naturally into the air-filled foil pillow by ~2.5-5.0 mm.
      2. Clone obj.data to a temporary single-user mesh (caller restores orig_mesh after render).
      3. Sculpt four physically coupled deformations in product-local millimetres:
         - Exact hand-conforming finger indentation bowls (strictly clearing every squeezing hand vertex)
         - Volume-conserving displaced-air rim bulge around compressed pads
         - Radiating anisotropic foil pinch creases & diagonal tension wrinkles
         - Subtle organic flex of the unsupported half of the pouch
      4. Re-build ProductSurface & re-audit (with micro finger refit if needed); atomically revert on failure.

    Returns (orig_mesh, temp_mesh, new_audit) if applied, or (None, None, None) if skipped/reverted.
    """
    obj = fit.obj
    orig_mesh = obj.data
    if orig_mesh is None or len(orig_mesh.vertices) < 2000:
        return None, None, None

    saved_quats = [b.rotation_quaternion.copy() for b in fit.bones]
    saved_surface = fit.surface
    saved_obj_mat = obj.matrix_world.copy()

    def _revert(temp_m=None):
        obj.data = orig_mesh
        obj.matrix_world = saved_obj_mat
        for bone, quat in zip(fit.bones, saved_quats):
            bone.rotation_quaternion = quat
        fit.surface = saved_surface
        bpy.context.view_layer.update()
        if temp_m is not None and temp_m.users == 0:
            bpy.data.meshes.remove(temp_m)

    # 1. Measure baseline contact pads before squeezing
    fit.measure()
    if not fit.contacts:
        return None, None, None

    scale = np.array(obj.matrix_world.to_scale(), dtype=np.float64) * 1000.0
    inv_scale = 1.0 / np.where(np.abs(scale) > 1e-8, scale, 1.0)
    n_v = len(orig_mesh.vertices)
    co_orig = np.empty(n_v * 3, dtype=np.float32)
    orig_mesh.vertices.foreach_get("co", co_orig)
    pts_orig = co_orig.reshape(-1, 3).astype(np.float64) * scale

    low = pts_orig.min(axis=0)
    high = pts_orig.max(axis=0)
    span = high - low
    thin_ax = int(np.argmin(span))
    long_ax = int(np.argmax(span))
    wide_ax = 3 - thin_ax - long_ax
    if span[thin_ax] < 10.0:
        return None, None, None

    y_mid = 0.5 * (low[thin_ax] + high[thin_ax])
    y_rel = pts_orig[:, thin_ax] - y_mid
    side_sign = np.where(y_rel >= 0.0, 1.0, -1.0)
    abs_y = np.abs(y_rel)

    # Smooth mask: protect only the narrow outer heat-sealed seam (~5.5mm) so top/side pinches still deform naturally
    crimp_margin = min(6.5, 0.045 * span[long_ax])
    edge_margin = min(6.5, 0.055 * span[wide_ax])
    d_long = np.minimum(pts_orig[:, long_ax] - low[long_ax], high[long_ax] - pts_orig[:, long_ax])
    d_wide = np.minimum(pts_orig[:, wide_ax] - low[wide_ax], high[wide_ax] - pts_orig[:, wide_ax])
    m_long = np.clip((d_long - 2.0) / max(1.0, crimp_margin), 0.0, 1.0)
    m_wide = np.clip((d_wide - 1.5) / max(1.0, edge_margin), 0.0, 1.0)
    m_thick = np.clip((abs_y - 1.5) / 3.5, 0.0, 1.0)
    soft_mask = (m_long * m_long * (3.0 - 2.0 * m_long)) * (m_wide * m_wide * (3.0 - 2.0 * m_wide)) * m_thick

    px = pts_orig[:, wide_ax]
    pz = pts_orig[:, long_ax]
    squeeze_scale = rng.uniform(0.90, 1.15) if rng is not None else 1.0
    base_phase = rng.uniform(0.0, 2.0 * math.pi) if rng is not None else 0.7
    ray_jitters = [rng.uniform(-0.25, 0.25) if rng is not None else 0.0 for _ in range(6)]
    ray_amps = [rng.uniform(0.90, 1.25) if rng is not None else 1.05 for _ in range(6)]
    bend_mag = rng.uniform(3.2, 5.2) if rng is not None else 4.2

    temp_mesh = orig_mesh.copy()
    obj.data = temp_mesh

    # Try progressive squeeze levels (1.0 -> 0.55 -> 0.0). Even at 0.0 (e.g. tight top-crimp pinch),
    # the pillow still gets displaced-air bulge rims, radiating foil creases & organic flex with 0 clipping!
    limits = [65, 55, 50] + [78, 92, 65] * 4
    for att_mult in (1.0, 0.55, 0.0):
        # Reset pose & surface to undeformed baseline before trying this squeeze level
        obj.matrix_world = saved_obj_mat.copy()
        for bone, quat in zip(fit.bones, saved_quats):
            bone.rotation_quaternion = quat.copy()
        fit.surface = saved_surface
        if att_mult > 0.0:
            for i in fit.active:
                base_j = (i - 1) * 3
                incs = (1.5, 3.2, 2.2) if i == 1 else (1.6, 3.8, 2.8)
                for k_ph, d_deg in enumerate(incs):
                    j = base_j + k_ph
                    e = saved_quats[j].to_euler("XYZ")
                    nx = min(limits[j], math.degrees(e.x) + d_deg * squeeze_scale * att_mult)
                    e.x = math.radians(nx)
                    fit.bones[j].rotation_quaternion = e.to_quaternion()
        fit.measure()
        if fit.topology.collisions(fit.points) or not fit.contacts:
            continue

        near_hand_idx = np.flatnonzero(fit.gaps < 2.5)
        hand_pts = fit.points[near_hand_idx]
        hand_gaps = fit.gaps[near_hand_idx]

        pad_centers, pad_depths, pad_signs = [], [], []
        for i, rows in fit.contacts.items():
            pc = fit.points[rows].mean(axis=0)
            pen_i = max(0.0, -float(fit.gaps[rows].min()))
            sgn_i = 1.0 if (pc[thin_ax] - y_mid) >= 0.0 else -1.0
            # Match indentation floor flush to actual squeeze penetration (+0.02mm) -> ZERO air gap!
            depth_i = float(np.clip(pen_i + 0.02, 0.05, 6.2))
            pad_centers.append(pc)
            pad_depths.append(depth_i)
            pad_signs.append(sgn_i)

        disp_y = np.zeros(n_v, dtype=np.float64)
        hand_block = np.zeros(n_v, dtype=np.float64)

        # Field A1: Finger dimple bowls + Field B: bold displaced-air pillow rim bulge
        for pc, depth_i, sgn_i in zip(pad_centers, pad_depths, pad_signs):
            same_face = (side_sign == sgn_i)
            dx = px - pc[wide_ax]
            dz = pz - pc[long_ax]
            r2 = dx * dx + dz * dz
            r = np.sqrt(r2)
            bowl = np.exp(-r2 / (2.0 * 11.0 * 11.0))
            disp_y -= np.where(same_face, depth_i * bowl * sgn_i, 0.0)
            # Even on mild pinch, displaced air puffs the foil rim around the fingertips (+2.0..3.2mm)
            rim_amp = max(1.85, 0.45 * depth_i + 1.4)
            rim = np.exp(-((r - 23.0) / 14.0) ** 2) * (1.0 - np.exp(-r2 / (2.0 * 11.5 * 11.5)))
            disp_y += np.where(same_face, rim_amp * rim * sgn_i, 0.0)
            hand_block = np.maximum(hand_block, np.where(same_face, np.exp(-r2 / (2.0 * 14.5 * 14.5)), 0.0))

        # Field C: Crisp radiating foil pinch creases & diagonal tension wrinkles (catches real specular highlights!)
        pinch_c = np.mean(pad_centers, axis=0)
        dx_c = px - pinch_c[wide_ax]
        dz_c = pz - pinch_c[long_ax]
        r_c = np.sqrt(dx_c * dx_c + dz_c * dz_c)
        ang_c = np.arctan2(dz_c, dx_c)

        crease_field = np.zeros(n_v, dtype=np.float64)
        n_rays = 6
        ray_env = (r_c / (r_c + 13.0)) * np.exp(-r_c / 74.0)
        for k in range(n_rays):
            theta_k = base_phase + k * (2.0 * math.pi / n_rays) + ray_jitters[k]
            d_ang = np.arctan2(np.sin(ang_c - theta_k), np.cos(ang_c - theta_k))
            width_ang = 0.16 + 0.05 * (k % 2)
            sign_fold = 1.0 if (k % 2 == 0) else -1.0
            amp_fold = (2.15 if (k % 2 == 0) else 1.65) * ray_amps[k]
            crease_field += sign_fold * amp_fold * np.exp(-0.5 * (d_ang / width_ang) ** 2) * ray_env

        # Secondary diagonal crinkle ribs radiating between opposing thumb and fingers
        if len(pad_centers) >= 2:
            t_vec = np.array([pad_centers[1][wide_ax] - pad_centers[0][wide_ax],
                              pad_centers[1][long_ax] - pad_centers[0][long_ax]])
            t_len = float(np.hypot(t_vec[0], t_vec[1]))
            if t_len > 3.0:
                t_dir = t_vec / t_len
                perp = -t_dir[1] * dx_c + t_dir[0] * dz_c
                along = t_dir[0] * dx_c + t_dir[1] * dz_c
                crinkle = np.sin(perp * 0.30 + 0.45 * np.sin(along * 0.10)) * np.exp(-r_c / 58.0) * (r_c / (r_c + 11.0))
                crease_field += 1.15 * crinkle

        # Strictly suppress outward creases under ALL near-hand points (both fingers and palm!)
        if len(hand_pts) > 0:
            hp_sub = hand_pts[::max(1, len(hand_pts) // 120)]
            hx_lo, hx_hi = hp_sub[:, wide_ax].min() - 18.0, hp_sub[:, wide_ax].max() + 18.0
            hz_lo, hz_hi = hp_sub[:, long_ax].min() - 18.0, hp_sub[:, long_ax].max() + 18.0
            near_v = np.flatnonzero((px >= hx_lo) & (px <= hx_hi) & (pz >= hz_lo) & (pz <= hz_hi))
            if len(near_v) > 0:
                d2_min = ((px[near_v, None] - hp_sub[None, :, wide_ax]) ** 2 +
                          (pz[near_v, None] - hp_sub[None, :, long_ax]) ** 2).min(axis=1)
                hand_block[near_v] = np.maximum(hand_block[near_v], np.exp(-d2_min / (2.0 * 11.0 * 11.0)))

        disp_y += crease_field * side_sign * (1.0 - 0.96 * hand_block)

        # Field D: Subtle organic bow/flex of the free unsupported half of the pouch
        bag_mid_z = 0.5 * (low[long_ax] + high[long_ax])
        free_dir = 1.0 if (bag_mid_z - pinch_c[long_ax]) >= 0.0 else -1.0
        dist_free = np.maximum(0.0, (pz - pinch_c[long_ax]) * free_dir) / max(1.0, span[long_ax])
        bend_sign = float(np.sign(np.mean(pad_signs))) if abs(np.mean(pad_signs)) > 0.1 else 1.0
        macro_bend = (bend_mag * bend_sign) * (dist_free ** 2) * (1.0 - hand_block)

        new_y = pts_orig[:, thin_ax] + disp_y * soft_mask + macro_bend

        # Field A2: Exact hand-skin clearance projection (clears every squeezing hand vertex cleanly)
        pen_mask = hand_gaps < 0.75
        if np.any(pen_mask):
            h_pen = hand_pts[pen_mask]
            if len(h_pen) > 180:
                h_pen = h_pen[::max(1, len(h_pen) // 180)]
            h_sgn = np.where(h_pen[:, thin_ax] - y_mid >= 0.0, 1.0, -1.0)
            hx_lo, hx_hi = h_pen[:, wide_ax].min() - 14.0, h_pen[:, wide_ax].max() + 14.0
            hz_lo, hz_hi = h_pen[:, long_ax].min() - 14.0, h_pen[:, long_ax].max() + 14.0
            cand = np.flatnonzero((px >= hx_lo) & (px <= hx_hi) & (pz >= hz_lo) & (pz <= hz_hi) & (abs_y > 1.8))
            if len(cand) > 0:
                cx = px[cand, None] - h_pen[None, :, wide_ax]
                cz = pz[cand, None] - h_pen[None, :, long_ax]
                r2_ch = cx * cx + cz * cz
                same_f = (side_sign[cand, None] == h_sgn[None, :])
                cur_y_c = new_y[cand, None]
                req = np.where(same_f, (cur_y_c - h_pen[None, :, thin_ax]) * h_sgn[None, :] + 0.03, 0.0)
                req = np.maximum(0.0, req)
                w_ch = np.exp(-r2_ch / (2.0 * 6.5 * 6.5))
                push_in = (req * w_ch).max(axis=1)
                new_y[cand] -= push_in * side_sign[cand]

        pos_f = (y_rel > 1.5)
        neg_f = (y_rel < -1.5)
        new_y = np.where(pos_f, np.maximum(new_y, y_mid + 2.0), new_y)
        new_y = np.where(neg_f, np.minimum(new_y, y_mid - 2.0), new_y)

        pts_cur = pts_orig.copy()
        pts_cur[:, thin_ax] = new_y
        co_new = (pts_cur * inv_scale).astype(np.float32).ravel()
        temp_mesh.vertices.foreach_set("co", co_new)
        temp_mesh.update()
        bpy.context.view_layer.update()

        fit.surface = ProductSurface(obj)
        fit.measure()
        audit = fit.audit()
        if audit["reason"] != "ok":
            audit = fit.solve(iterations=6, refine=False, lock_object=True)
        if audit["reason"] == "ok":
            return orig_mesh, temp_mesh, audit

    _revert(temp_mesh)
    return None, None, None
