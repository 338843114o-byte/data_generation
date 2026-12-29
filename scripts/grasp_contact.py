"""Contact fitting on the evaluated MPFB hand, in product-local millimetres."""
import math

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

MAX_PENETRATION = 0.5
MAX_PAD_GAP = 1.0
DIGITS = range(1, 6)


def center_wrap(sku, mode):
    if sku in ("银鹭八宝粥", "东鹏特饮", "CoCo罐"):
        return mode in ("cyl_side_wrap", "cyl_precision_3finger")
    return sku in ("酸酸乳原味", "酸酸乳蓝莓", "酸酸乳草莓", "王老吉") and mode in ("box_side_wrap", "box_diagonal_carry")


def load_digits(mode, active):
    # The little finger can support a wrap without being forced onto a small lid.
    if mode in ("pouch_flat_pinch", "pouch_side_hold", "box_end_pinch", "cyl_precision_3finger"):
        return [1, 2, 3]
    if mode in ("cyl_side_wrap", "box_side_wrap", "pouch_thumb_face_grab",
                "large_bottle_shoulder", "bottle_upper_shoulder_pull", "bottle_underhand_cradle"):
        return [1, 2, 3, 4]
    return list(active)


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
        group_ids = groups.keys() | palm
        weights = []
        indices = []
        for vertex in mesh.vertices:
            row = {g.group: g.weight for g in vertex.groups if g.weight > 0.001}
            if not group_ids.intersection(row):
                continue
            w = np.zeros(16)
            for group, value in row.items():
                if group in groups:
                    w[groups[group]] = value
                elif group in palm:
                    w[15] += value
            if w.sum() > 0.05:
                indices.append(vertex.index)
                weights.append(w)
        if not indices:
            raise RuntimeError("Evaluated hand has no deform weights")
        self.ids = np.array(indices)
        weights = np.array(weights)
        self.palm = weights[:, 15] > 0.30
        fingers = weights[:, :15].reshape(-1, 5, 3)
        self.joint_weights = fingers[:, :, ::-1].cumsum(axis=2)[:, :, ::-1].reshape(-1, 15)
        self.labels = weights.argmax(axis=1) // 3
        self.tips = [fingers[:, i, 2] > 0.25 for i in range(5)]
        self.pads = [fingers[:, i, 1:].sum(axis=1) > 0.55 for i in range(5)]
        mapping = np.full(len(mesh.vertices), -1, dtype=int)
        mapping[self.ids] = np.arange(len(self.ids))
        triangles = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", triangles)
        triangles = mapping[triangles.reshape(-1, 3)]
        self.triangles = triangles[(triangles >= 0).all(axis=1)]

    def collisions(self, points):
        # Ignore neighbouring triangles along the shared web between fingers.
        labels = self.labels[self.triangles]
        trees = []
        for digit in range(5):
            faces = self.triangles[(labels == digit).all(axis=1)]
            tree = BVHTree.FromPolygons(points, faces, all_triangles=True)
            if any(tree.overlap(other) for other in trees):
                return True
            trees.append(tree)
        return False


class ContactFit:
    def __init__(self, rig, body, obj, side, surface, active):
        self.rig, self.body, self.obj = rig, body, obj
        self.side, self.surface, self.active = side, surface, active
        self.center_wrap = False
        self.palm_support = False
        self.bones = [rig.pose.bones[f"finger{i}-{j}.{side}"] for i in DIGITS for j in range(1, 4)]
        self.topology = None

    def measure(self):
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        mesh = self.body.evaluated_get(dg).data
        if self.topology is None:
            self.topology = HandMesh(self.body, mesh, self.side)
        hand = self.topology
        transform = self.obj.matrix_world.inverted() @ self.body.matrix_world
        xyz = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", xyz)
        local = xyz.reshape(-1, 3)[hand.ids] @ np.array(transform.to_3x3()).T
        self.points = (local + np.array(transform.translation)) * self.surface.scale
        self.gaps, self.normals = self.surface.distances(self.points)
        self.axes = []
        self.origins = []
        self.pads = []
        for j, bone in enumerate(self.bones):
            matrix = self.obj.matrix_world.inverted() @ self.rig.matrix_world @ bone.matrix
            self.origins.append(np.array(matrix.translation) * self.surface.scale)
            axes = np.array(matrix.to_3x3()).T * self.surface.scale
            axes /= np.linalg.norm(axes, axis=1)[:, None]
            self.axes.append(axes)
            if j % 3 == 2:
                # Positive local X flexes the digit toward +Z. Reject dorsal/nail contact.
                pad = hand.pads[j // 3] & ((self.normals @ axes[2]) < 0.25)
                self.pads.append(np.flatnonzero(pad))
        self.contacts = {}
        for i in self.active:
            rows = self.pads[i-1]
            if len(rows):
                closest = rows[np.argsort(self.gaps[rows])[:4]]
                self.contacts[i] = closest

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
        reason = "ok"
        if gaps.min() < -MAX_PENETRATION:
            reason = "penetration"
        elif len(primary) != len(self.active) or max(primary.values(), default=math.inf) > MAX_PAD_GAP:
            reason = "pad_gap"
        elif self.palm_support and gaps[hand.palm].min() > MAX_PAD_GAP:
            reason = "palm_gap"
        elif opposition > -0.1:
            reason = "no_opposition"
        elif self.center_wrap and (abs(np.mean(list(heights.values())) - 0.5) > 0.17 or
                                   any(h < 0.035 or h > 0.965 for h in heights.values())):
            reason = "end_contact"
        elif hand.collisions(self.points):
            reason = "finger_collision"
        return {
            "whole_min_mm": round(float(gaps.min()), 3),
            "palm_min_mm": round(float(gaps[hand.palm].min()), 3),
            "tips_mm": {i: round(float(gaps[hand.tips[i-1]].min()), 3) for i in DIGITS},
            "digit_mins_mm": {i: round(float(gaps[hand.labels == i-1].min()), 3) for i in DIGITS},
            "pad_mm": {i: round(g, 3) for i, g in primary.items()},
            "height_ratio": {i: round(h, 3) for i, h in heights.items()},
            "opposition": round(opposition, 3), "reason": reason,
        }

    def step(self, angles, delta):
        # Linearize signed distance along each contact normal. Translation in mm,
        # local flexion and MCP spread in degrees. Re-evaluate DQ after each step.
        rows = []
        target = []
        weight = []
        for i, indices in self.contacts.items():
            rows.extend(indices)
            target.extend([0.22] * len(indices))
            weight.extend([1.0] + [0.20] * (len(indices) - 1))
        if self.palm_support:
            palm_rows = np.flatnonzero(self.topology.palm)
            rows.append(palm_rows[self.gaps[palm_rows].argmin()])
            target.append(0.25)
            weight.append(1.0)
        n_pad = len(rows)
        # Include points that could enter the package during this step.
        near = np.flatnonzero(self.gaps < 8)
        rows.extend(near)
        n = self.normals[rows]
        jac = np.zeros((len(rows), 23))
        jac[:, :3] = -n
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
        # Soft DIP/PIP coupling and neighbouring finger curl. Contact has priority.
        reg = np.diag([0.045]*3 + [0.012]*15 + [0.045]*5)
        lhs = [jac, reg]
        rhs = [residual, -reg @ delta]
        for i in range(1, 5):
            j = 3*i
            coupling = np.zeros(23)
            coupling[j+4:j+6] = [-0.6, 1]
            lhs.append([coupling * 0.025])
            rhs.append([(0.6 * angles[j+1] - angles[j+2]) * 0.025])
            if i > 1:
                smooth = np.zeros(23)
                smooth[j:j+3] = -1
                smooth[j+3:j+6] = 1
                lhs.append([smooth * 0.008])
                rhs.append([(angles[j-3:j].sum() - angles[j:j+3].sum() + 4) * 0.008])
        # Add the worst predicted penetration as a constraint, then re-solve.
        # This prevents a step that clears the palm from burying a fingertip.
        for _ in range(16):
            update = np.linalg.lstsq(np.vstack(lhs), np.concatenate(rhs), rcond=None)[0]
            predicted = self.gaps[near] + constraints @ update
            if not len(predicted) or predicted.min() >= -0.05:
                break
            worst = predicted.argmin()
            lhs.append([constraints[worst] * 3])
            rhs.append([(0.10 - self.gaps[near[worst]]) * 3])
        return update * min(1, 4 / max(1, np.abs(update).max()))

    def solve(self, iterations=12, refine=False):
        if self.center_wrap:
            self.measure()
            if self.contacts:
                mid = np.mean([self.points[idx[0], 2] for idx in self.contacts.values()])
                offset = (mid - self.surface.center.z) / self.surface.scale[2]
                if abs(offset) > 0.05 * (self.surface.high[2] - self.surface.low[2]) / self.surface.scale[2]:
                    self.obj.matrix_world.translation = self.obj.matrix_world @ Vector((0, 0, offset))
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
            update = self.step(start + delta[3:18], delta)
            if update is None:
                break
            delta += update
            delta[:3] = np.clip(delta[:3], -8, 8)
            delta[18:] = np.clip(delta[18:], -7, 7)
            limits = [65, 55, 50] + [78, 92, 65] * 4
            delta[3:18] = np.clip(start + delta[3:18], 0, limits) - start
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
            self.obj.matrix_world = best[0]
            for bone, quat in zip(self.bones, best[1]):
                bone.rotation_quaternion = quat
            bpy.context.view_layer.update()
            return best[2]
        return report
