"""Build an MPFB2 realistic rigged character inside the vending machine scene.

Runs inside Blender 5.3 background:
  blender -b "<base_vending.blend>" --python build_mpfb_scene.py

Optional env MPFB_ARGS (JSON) for Domain Randomization:
  {
    "out_blend": ".../Vending_MPFB2_人物底座.blend",
    "gender": 1.0, "age": 0.35, "muscle": 0.52, "weight": 0.46, "height": 0.72,
    "skin": "Young asian male",
    "top": "Toigo fisherman sweater", "top_color": [0.58, 0.60, 0.63],
    "bottom": "Toigo wool pants", "bottom_color": [0.16, 0.17, 0.19],
    "shoes": "Shoes03", "hair": "Short02",
    "wrist_target": [0.122, -0.575, 1.120],
    "wrist_ext_deg": 18.0, "wrist_ulnar_deg": 7.0, "forearm_roll_deg": -25.0
  }
"""
import bpy
import os
import sys
import json
import math
import numpy as np
from mathutils import Vector, Matrix, Quaternion, Euler

from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService
from bl_ext.blender_org.mpfb.services.assetservice import AssetService
from bl_ext.blender_org.mpfb.services.locationservice import LocationService

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ARGS = json.loads(os.environ.get("MPFB_ARGS", "{}"))
OUT_BLEND = ARGS.get("out_blend", os.path.abspath(os.path.join(SCRIPT_DIR, "..", "assets", "Vending_MPFB2_人物底座.blend")))

AssetService.update_all_asset_lists()


def remove_existing_mpfb_character():
    """Remove any pre-existing MPFB_Rig / MPFB_Human & child clothes/hair/eyes so this script
    can run cleanly directly on assets/Vending_MPFB2_人物底座.blend (100% self-contained on Linux!)."""
    old_rig = bpy.data.objects.get("MPFB_Rig")
    to_remove = []
    if old_rig is not None:
        for o in list(bpy.data.objects):
            if o == old_rig or o.parent == old_rig:
                to_remove.append(o)
    else:
        for nm in ("MPFB_Human",):
            o = bpy.data.objects.get(nm)
            if o is not None:
                to_remove.append(o)
    if to_remove:
        for o in to_remove:
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
        print(f"Removed {len(to_remove)} existing MPFB2 character objects for clean rebuild.")


def hide_old_character():
    """Hide original A_Pose_Male / A_Pose_Rig.001 / old held cola non-destructively."""
    old_arm = bpy.data.objects.get("A_Pose_Rig.001")
    old_mesh = bpy.data.objects.get("A_Pose_Male")
    to_hide = []
    if old_mesh:
        to_hide.append(old_mesh)
    if old_arm:
        to_hide.append(old_arm)
        for o in bpy.data.objects:
            if o.parent == old_arm:
                to_hide.append(o)
    for o in to_hide:
        o.hide_viewport = True
        o.hide_render = True
    print(f"Hid {len(to_hide)} legacy character/prop objects.")


def tint_material(obj, rgb, roughness=None):
    """Subtly tint clothes Principled BSDF for clean natural appearance."""
    for slot in obj.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        if rgb is not None:
            bc = bsdf.inputs.get("Base Color")
            if bc:
                if bc.is_linked:
                    # Desaturate original fabric texture to preserve weave/knit luminance, then tint with target rgb!
                    src_socket = bc.links[0].from_socket
                    hsv = nt.nodes.new("ShaderNodeHueSaturation")
                    hsv.inputs["Saturation"].default_value = 0.10
                    hsv.inputs["Value"].default_value = 1.35
                    mix = nt.nodes.new("ShaderNodeMix")
                    mix.data_type = "RGBA"
                    mix.blend_type = "MULTIPLY"
                    mix.inputs["Factor"].default_value = 0.92
                    mix.inputs["B"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
                    nt.links.new(src_socket, hsv.inputs["Color"])
                    nt.links.new(hsv.outputs["Color"], mix.inputs["A"])
                    nt.links.new(mix.outputs["Result"], bc)
                else:
                    bc.default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        if roughness is not None and "Roughness" in bsdf.inputs:
            r_in = bsdf.inputs["Roughness"]
            if not r_in.is_linked:
                r_in.default_value = roughness


def hide_broken_background():
    """Hide broken photogrammetry background shards (Object_2/3/4) so real indoor HDRIs provide clean environment."""
    hid = 0
    for nm in ("Object_2", "Object_3", "Object_4"):
        o = bpy.data.objects.get(nm)
        if o:
            o.hide_viewport = True
            o.hide_render = True
            hid += 1
    if hid:
        print(f"Hid {hid} broken grey background shards (Object_2/3/4).")


def setup_hdri_world(hdri_path=None, rot_z_deg=0.0, strength=0.85):
    """Configure Blender World shader with a CC0 indoor HDRI (Mapping Z-rotation + Environment Texture)."""
    if hdri_path is None:
        hdir = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "assets", "hdris"))
        default_hdr = os.path.join(hdir, "gear_store_2k.hdr")
        if os.path.exists(default_hdr):
            hdri_path = default_hdr
    if not hdri_path or not os.path.exists(hdri_path):
        print("[WARN] No HDRI file found; keeping existing World.")
        return
    sc = bpy.context.scene
    if sc.world is None:
        sc.world = bpy.data.worlds.new("World")
    w = sc.world
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.name = "HDRI_Mapping"
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rot_z_deg))
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.name = "HDRI_EnvTex"
    env.image = bpy.data.images.load(hdri_path, check_existing=True)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.name = "HDRI_Background"
    bg.inputs["Strength"].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    print(f"Configured World HDRI: {os.path.basename(hdri_path)} (rotZ={rot_z_deg:.0f} deg, strength={strength:.2f})")


def tune_skin_material(basemesh):
    """Upgrade MPFB2 ENHANCED_SSS skin + dedicated glossy keratin fingernails inside the MPFB2 shader group."""
    for slot in basemesh.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes:
            continue
        is_nail = ("nail" in mat.name.lower())
        nt = mat.node_tree
        grp_node = next((n for n in nt.nodes if n.type == "GROUP" and n.node_tree), None)

        if is_nail and grp_node:
            # Dedicated glossy realistic keratin fingernail look (pink-peach translucent, high clearcoat, smooth)
            if "Roughness" in grp_node.inputs:
                grp_node.inputs["Roughness"].default_value = 0.16
            if "Clearcoat" in grp_node.inputs:
                grp_node.inputs["Clearcoat"].default_value = 0.85
            if "Clearcoat Roughness" in grp_node.inputs:
                grp_node.inputs["Clearcoat Roughness"].default_value = 0.08
            if "Pore strength" in grp_node.inputs:
                grp_node.inputs["Pore strength"].default_value = 0.02
            if "colorMixIn" in grp_node.inputs:
                grp_node.inputs["colorMixIn"].default_value = (0.94, 0.70, 0.65, 1.0)
            if "colorMixInStrength" in grp_node.inputs:
                grp_node.inputs["colorMixInStrength"].default_value = 0.28
            if "SSS strength" in grp_node.inputs:
                grp_node.inputs["SSS strength"].default_value = 0.28
            continue

        if grp_node:
            # Body skin: micro-roughness variation + finer pores + warmer realistic SSS + reduced plastic coat
            if "Pore scale" in grp_node.inputs:
                grp_node.inputs["Pore scale"].default_value = 1400.0
            if "Pore detail" in grp_node.inputs:
                grp_node.inputs["Pore detail"].default_value = 4.0
            if "Pore strength" in grp_node.inputs:
                grp_node.inputs["Pore strength"].default_value = 0.28
            if "Clearcoat" in grp_node.inputs:
                grp_node.inputs["Clearcoat"].default_value = 0.04
            if "Clearcoat Roughness" in grp_node.inputs:
                grp_node.inputs["Clearcoat Roughness"].default_value = 0.35
            if "SSS strength" in grp_node.inputs:
                grp_node.inputs["SSS strength"].default_value = 0.34
            if "SSS radius scale" in grp_node.inputs:
                grp_node.inputs["SSS radius scale"].default_value = 0.12
            if "SSS radius R" in grp_node.inputs:
                grp_node.inputs["SSS radius R"].default_value = 1.0
            if "SSS radius G" in grp_node.inputs:
                grp_node.inputs["SSS radius G"].default_value = 0.24
            if "SSS radius B" in grp_node.inputs:
                grp_node.inputs["SSS radius B"].default_value = 0.14

            # Inject procedural micro-variation roughness into Roughness input (breaks flat CG plastic shine!)
            if "Roughness" in grp_node.inputs and not grp_node.inputs["Roughness"].is_linked:
                tc = nt.nodes.new("ShaderNodeTexCoord")
                ns = nt.nodes.new("ShaderNodeTexNoise")
                ns.inputs["Scale"].default_value = 55.0
                ns.inputs["Detail"].default_value = 6.0
                ns.inputs["Roughness"].default_value = 0.60
                mr = nt.nodes.new("ShaderNodeMapRange")
                mr.inputs["From Min"].default_value = 0.25
                mr.inputs["From Max"].default_value = 0.75
                mr.inputs["To Min"].default_value = 0.36
                mr.inputs["To Max"].default_value = 0.56
                nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
                nt.links.new(ns.outputs["Fac"], mr.inputs["Value"])
                nt.links.new(mr.outputs["Result"], grp_node.inputs["Roughness"])

            # Tune inner Principled BSDF Specular IOR & Subsurface Scale once
            gnt = grp_node.node_tree
            for inner in gnt.nodes:
                if inner.type == "BSDF_PRINCIPLED":
                    if "Specular IOR Level" in inner.inputs and not inner.inputs["Specular IOR Level"].is_linked:
                        inner.inputs["Specular IOR Level"].default_value = 0.36
                    if "Subsurface Scale" in inner.inputs and not inner.inputs["Subsurface Scale"].is_linked:
                        inner.inputs["Subsurface Scale"].default_value = 0.006


def smooth_and_subdivide(obj, levels=1, render_levels=2, add_subsurf=True):
    """Apply smooth shading, Preserve Volume on Armature, and optional Subsurf."""
    if obj.type != "MESH":
        return
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    obj.data.update()
    for m in obj.modifiers:
        if m.type == "ARMATURE":
            m.use_deform_preserve_volume = True
    if add_subsurf and not any(m.type == "SUBSURF" for m in obj.modifiers):
        sub = obj.modifiers.new(name="Subsurf_MPFB", type="SUBSURF")
        sub.levels = levels
        sub.render_levels = render_levels


def create_mpfb_character():
    md = TargetService.get_default_macro_info_dict()
    md["gender"] = float(ARGS.get("gender", 1.0))
    md["age"] = float(ARGS.get("age", 0.35))
    md["muscle"] = float(ARGS.get("muscle", 0.52))
    md["weight"] = float(ARGS.get("weight", 0.46))
    md["height"] = float(ARGS.get("height", 0.72))
    md["proportions"] = float(ARGS.get("proportions", 0.52))
    md["race"] = {
        "asian": float(ARGS.get("asian", 0.85)),
        "caucasian": float(ARGS.get("caucasian", 0.15)),
        "african": float(ARGS.get("african", 0.0)),
    }

    basemesh = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
        macro_detail_dict=md,
    )
    basemesh.name = "MPFB_Human"

    # Load hands01 anatomical detail targets (thenar/hypothenar pads & finger shape)
    ud = LocationService.get_user_data()
    hand_targets = [
        ("targets/hands/mindfront_hand_thenar_eminence.target", float(ARGS.get("thenar", 0.65))),
        ("targets/hands/mindfront_hand_hypothenar.target", float(ARGS.get("hypothenar", 0.55))),
        ("targets/hands/mindfront_hand_fingers_correction.target", float(ARGS.get("fingers_corr", 0.50))),
    ]
    for rel, w in hand_targets:
        tp = os.path.join(ud, rel)
        if os.path.exists(tp):
            TargetService.load_target(basemesh, tp, weight=w)

    # Add MPFB2 'default' rig (has forearm twist, 4 metacarpals, 3-bone thumb, clean weights)
    rig = HumanService.add_builtin_rig(basemesh, "default", import_weights=True)
    rig.name = "MPFB_Rig"

    # Skin
    skins = AssetService.get_asset_list("skins")
    skin_name = ARGS.get("skin", "Young asian male")
    if skin_name in skins:
        HumanService.set_character_skin(skins[skin_name]["full_path"], basemesh, skin_type="ENHANCED_SSS")
        tune_skin_material(basemesh)

    # Eyes
    eyes = AssetService.get_asset_list("eyes")
    if "High-poly" in eyes:
        eye_obj = HumanService.add_mhclo_asset(
            eyes["High-poly"]["full_path"], basemesh, asset_type="Eyes", subdiv_levels=0, set_up_rigging=True
        )
        smooth_and_subdivide(eye_obj, add_subsurf=False)

    # Hair
    hairs = AssetService.get_asset_list("hair")
    hair_name = ARGS.get("hair", "Short02")
    if hair_name and hair_name in hairs:
        hair_obj = HumanService.add_mhclo_asset(
            hairs[hair_name]["full_path"], basemesh, asset_type="Hair", subdiv_levels=0, set_up_rigging=True
        )
        smooth_and_subdivide(hair_obj, add_subsurf=False)

    # Clothes
    clothes = AssetService.get_asset_list("clothes")
    cloth_specs = [
        (ARGS.get("top", "Toigo fisherman sweater"), ARGS.get("top_color", [0.68, 0.70, 0.72]), 0.85),
        (ARGS.get("bottom", "Toigo wool pants"), ARGS.get("bottom_color", [0.18, 0.19, 0.21]), 0.85),
        (ARGS.get("shoes", "Shoes03"), None, None),
    ]
    cloth_objs = []
    for cname, tint_rgb, rough in cloth_specs:
        if cname and cname in clothes:
            cobj = HumanService.add_mhclo_asset(
                clothes[cname]["full_path"], basemesh, asset_type="Clothes", subdiv_levels=1, set_up_rigging=True
            )
            smooth_and_subdivide(cobj, levels=1, render_levels=1, add_subsurf=False)
            if tint_rgb is not None:
                tint_material(cobj, tint_rgb, roughness=rough)
            cloth_objs.append(cobj)

    # High-res smooth skin + Dual Quaternion skinning on basemesh (render_levels=1 = ~76K quads, crisp & fast)
    smooth_and_subdivide(basemesh, levels=1, render_levels=1, add_subsurf=True)

    return rig, basemesh, cloth_objs


def set_world_bone_rot(rig, bname, R_world_delta):
    """Apply a world-space incremental rotation matrix to a pose bone (post-updating view layer)."""
    pb = rig.pose.bones[bname]
    pb.rotation_mode = "QUATERNION"
    bpy.context.view_layer.update()
    # Current bone world rotation = (rig.matrix_world @ pb.matrix).to_3x3()
    M_cur = (rig.matrix_world @ pb.matrix).to_3x3().normalized()
    # We want M_new = R_world_delta @ M_cur = M_cur @ (M_cur^T @ R_world_delta @ M_cur)
    R_local_delta = M_cur.transposed() @ R_world_delta @ M_cur
    pb.rotation_quaternion = (pb.rotation_quaternion @ R_local_delta.to_quaternion()).normalized()
    bpy.context.view_layer.update()


def aim_bone_toward(rig, bname, target_world):
    """Rotate bone so its +Y axis points directly from its head to target_world."""
    pb = rig.pose.bones[bname]
    bpy.context.view_layer.update()
    head_w = rig.matrix_world @ pb.head
    tail_w = rig.matrix_world @ pb.tail
    cur_dir = (tail_w - head_w).normalized()
    des_dir = (Vector(target_world) - head_w).normalized()
    dq = cur_dir.rotation_difference(des_dir)
    set_world_bone_rot(rig, bname, dq.to_matrix())


def solve_two_bone_ik_right_arm(rig, wrist_target, pole_dir_world):
    """Analytical 2-bone IK for upperarm01.R (+02) and lowerarm01.R (+02) reaching wrist_target."""
    bpy.context.view_layer.update()
    S = rig.matrix_world @ rig.pose.bones["upperarm01.R"].head
    E0 = rig.matrix_world @ rig.pose.bones["lowerarm01.R"].head
    W0 = rig.matrix_world @ rig.pose.bones["wrist.R"].head
    L1 = (E0 - S).length
    L2 = (W0 - E0).length
    T = Vector(wrist_target)
    ST = T - S
    d = ST.length
    max_d = (L1 + L2) * 0.985
    if d > max_d:
        print(f"[WARN] wrist target distance {d:.3f}m > arm reach {max_d:.3f}m, clamping")
        T = S + ST.normalized() * max_d
        ST = T - S
        d = max_d
    d = max(d, abs(L1 - L2) + 0.02)

    u = ST.normalized()
    # Build bend plane normal using pole_dir_world (direction elbow should point toward)
    p = Vector(pole_dir_world)
    p = p - u * p.dot(u)
    p.normalize()

    cos_a = max(-1.0, min(1.0, (L1 * L1 + d * d - L2 * L2) / (2.0 * L1 * d)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    E_target = S + u * (L1 * cos_a) + p * (L1 * sin_a)

    # Aim upperarm01.R toward E_target
    aim_bone_toward(rig, "upperarm01.R", E_target)
    # Keep upperarm02 straight along upperarm01
    rig.pose.bones["upperarm02.R"].rotation_mode = "QUATERNION"
    rig.pose.bones["upperarm02.R"].rotation_quaternion = Quaternion()
    bpy.context.view_layer.update()

    # Aim lowerarm01.R toward T
    aim_bone_toward(rig, "lowerarm01.R", T)
    rig.pose.bones["lowerarm02.R"].rotation_mode = "QUATERNION"
    rig.pose.bones["lowerarm02.R"].rotation_quaternion = Quaternion()
    bpy.context.view_layer.update()

    W_actual = rig.matrix_world @ rig.pose.bones["wrist.R"].head
    print(f"2-bone IK solved: shoulder={[round(x,3) for x in S]} elbow={[round(x,3) for x in E_target]} wrist_err={(W_actual - T).length*1000:.2f} mm")


def orient_hand_natural(rig, desired_palm_normal, desired_finger_dir, wrist_ext_deg=18.0, wrist_ulnar_deg=7.0):
    """Roll forearm smoothly (split 45%/55% across lowerarm01/02) so palm faces desired_palm_normal,
    then add natural wrist extension & ulnar deviation matching the reference photo."""
    bpy.context.view_layer.update()
    # Compute current hand palm normal and finger forward direction in world space
    p_wrist = rig.matrix_world @ rig.pose.bones["wrist.R"].head
    p_idx = rig.matrix_world @ rig.pose.bones["finger2-1.R"].head
    p_pnk = rig.matrix_world @ rig.pose.bones["finger5-1.R"].head
    p_mid_t = rig.matrix_world @ rig.pose.bones["finger3-1.R"].tail

    hand_fwd = ((p_idx + p_pnk) * 0.5 - p_wrist).normalized()
    # Right hand: (idx - pnk) points radially (toward thumb). hand_fwd x (idx - pnk) -> check sign:
    # In rest pose: hand_fwd ~ (0,-1,-0.5), idx-pnk ~ (+0.025,-0.055,+0.027) -> cross gives palm/dorsal.
    # Let's check using thumb head vs palm center!
    p_th = rig.matrix_world @ rig.pose.bones["finger1-1.R"].head
    radial = (p_idx - p_pnk).normalized()
    # For right hand: cross(radial, hand_fwd) points OUT of palm (palmar) or dorsal?
    # Let's verify via rest-pose finger curl vector (finger2-3 tail - finger2-1 head vs finger2-1 dir)
    v1 = (rig.matrix_world @ rig.pose.bones["finger2-2.R"].head - p_idx).normalized()
    v2 = (rig.matrix_world @ rig.pose.bones["finger2-3.R"].tail - rig.matrix_world @ rig.pose.bones["finger2-2.R"].head).normalized()
    # Actually MPFB rest fingers curve slightly toward palm! Use (v2 - v1) dot n to guarantee palm sign:
    n_cand = radial.cross(hand_fwd).normalized()
    if (v2 - v1).dot(n_cand) < 0:
        n_cand = -n_cand
    cur_palm = n_cand

    # Forearm axis in world
    la_head = rig.matrix_world @ rig.pose.bones["lowerarm01.R"].head
    la_tail = rig.matrix_world @ rig.pose.bones["wrist.R"].head
    fa_axis = (la_tail - la_head).normalized()

    # Project cur_palm and desired_palm_normal perpendicular to fa_axis to find pure pronation/supination roll
    cp = cur_palm - fa_axis * cur_palm.dot(fa_axis)
    dp = Vector(desired_palm_normal) - fa_axis * Vector(desired_palm_normal).dot(fa_axis)
    if cp.length > 1e-4 and dp.length > 1e-4:
        cp.normalize(); dp.normalize()
        sin_r = fa_axis.dot(cp.cross(dp))
        cos_r = max(-1.0, min(1.0, cp.dot(dp)))
        roll_rad = math.atan2(sin_r, cos_r)
        # Split twist smoothly across lowerarm01.R (35%), lowerarm02.R (45%), wrist.R (20%)
        for bn, frac in [("lowerarm01.R", 0.35), ("lowerarm02.R", 0.45), ("wrist.R", 0.20)]:
            R_roll = Matrix.Rotation(roll_rad * frac, 3, fa_axis)
            set_world_bone_rot(rig, bn, R_roll)
        print(f"Applied forearm pronation/supination roll: {math.degrees(roll_rad):.1f} deg")

    # Now apply natural wrist extension (tilting back of hand slightly upward/dorsally) + slight ulnar deviation
    bpy.context.view_layer.update()
    p_wrist = rig.matrix_world @ rig.pose.bones["wrist.R"].head
    p_idx = rig.matrix_world @ rig.pose.bones["finger2-1.R"].head
    p_pnk = rig.matrix_world @ rig.pose.bones["finger5-1.R"].head
    hand_fwd = ((p_idx + p_pnk) * 0.5 - p_wrist).normalized()
    radial = (p_idx - p_pnk).normalized()
    v1 = (rig.matrix_world @ rig.pose.bones["finger2-2.R"].head - p_idx).normalized()
    v2 = (rig.matrix_world @ rig.pose.bones["finger2-3.R"].tail - rig.matrix_world @ rig.pose.bones["finger2-2.R"].head).normalized()
    palm_n = radial.cross(hand_fwd).normalized()
    if (v2 - v1).dot(palm_n) < 0:
        palm_n = -palm_n
    # Wrist extension rotates hand_fwd away from palm_n (toward dorsal -palm_n) about radial axis:
    # Check cross(radial, hand_fwd): if radial x hand_fwd == palm_n, then -angle around radial rotates hand_fwd toward -palm_n (extension)!
    ext_sign = -1.0 if radial.cross(hand_fwd).dot(palm_n) > 0 else 1.0
    R_ext = Matrix.Rotation(math.radians(wrist_ext_deg) * ext_sign, 3, radial)
    set_world_bone_rot(rig, "wrist.R", R_ext)

    # Ulnar deviation rotates hand_fwd toward pinky (-radial) about palm_n:
    uln_sign = -1.0 if palm_n.cross(hand_fwd).dot(radial) > 0 else 1.0
    R_uln = Matrix.Rotation(math.radians(wrist_ulnar_deg) * uln_sign, 3, palm_n)
    set_world_bone_rot(rig, "wrist.R", R_uln)

    # Align overall hand_fwd slightly toward desired_finger_dir if specified (blended softly)
    if desired_finger_dir is not None:
        bpy.context.view_layer.update()
        p_wrist = rig.matrix_world @ rig.pose.bones["wrist.R"].head
        p_idx = rig.matrix_world @ rig.pose.bones["finger2-1.R"].head
        p_pnk = rig.matrix_world @ rig.pose.bones["finger5-1.R"].head
        hf = ((p_idx + p_pnk) * 0.5 - p_wrist).normalized()
        dq = hf.rotation_difference(Vector(desired_finger_dir).normalized())
        # Blend 40% so wrist extension stays natural
        dq_soft = Quaternion().slerp(dq, 0.4)
        set_world_bone_rot(rig, "wrist.R", dq_soft.to_matrix())


def pose_relaxed_left_arm_and_torso(rig):
    """Give the left arm and torso a natural casual standing posture instead of stiff A-pose."""
    for bn in rig.pose.bones:
        bn.rotation_mode = "QUATERNION"

    # Subtle natural torso twist toward right cabinet & very slight forward lean
    rig.pose.bones["spine02"].rotation_quaternion = Euler((math.radians(3.0), math.radians(-4.0), 0.0), "XYZ").to_quaternion()
    rig.pose.bones["spine03"].rotation_quaternion = Euler((math.radians(3.0), math.radians(-4.0), 0.0), "XYZ").to_quaternion()
    rig.pose.bones["neck01"].rotation_quaternion = Euler((math.radians(6.0), math.radians(-5.0), 0.0), "XYZ").to_quaternion()

    # Relax left arm down along body with slight natural elbow bend
    bpy.context.view_layer.update()
    sh_L = rig.matrix_world @ rig.pose.bones["upperarm01.L"].head
    # Drop left elbow downward and slightly back
    el_L_target = sh_L + Vector((-0.06, -0.05, -0.27))
    aim_bone_toward(rig, "upperarm01.L", el_L_target)
    el_L_now = rig.matrix_world @ rig.pose.bones["lowerarm01.L"].head
    wr_L_target = el_L_now + Vector((0.03, 0.09, -0.22))
    aim_bone_toward(rig, "lowerarm01.L", wr_L_target)

    # Relax left fingers naturally (gentle curl)
    for fi, scale in [(2, 0.8), (3, 0.95), (4, 1.1), (5, 1.25)]:
        for j, base in [(1, 18), (2, 24), (3, 14)]:
            pb = rig.pose.bones[f"finger{fi}-{j}.L"]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Euler((math.radians(base * scale), 0.0, 0.0), "XYZ").to_quaternion()
    for j, ang in [(1, 12), (2, 10), (3, 8)]:
        pb = rig.pose.bones[f"finger1-{j}.L"]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Euler((math.radians(ang), 0.0, 0.0), "XYZ").to_quaternion()
    bpy.context.view_layer.update()


def apply_natural_pre_grip_right_hand(rig):
    """Apply an anatomically natural cylinder-holding pre-pose (reference-photo inspired) on the right hand."""
    # Gentle palmar arch via metacarpals 2..4 (cupping the palm around the bottle!)
    for bn, rx, rz in [
        ("metacarpal1.R", 2.0, -1.5),
        ("metacarpal2.R", 4.0, 0.0),
        ("metacarpal3.R", 7.0, 1.5),
        ("metacarpal4.R", 11.0, 3.0),
    ]:
        pb = rig.pose.bones[bn]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Euler((math.radians(rx), 0.0, math.radians(rz)), "XYZ").to_quaternion()

    # Four fingers: compact natural cascade (MCP + PIP strongly curved around bottle, DIP gently curved)
    # Note: slight MCP adduction/splay (rz) brings index..pinky closer together like reference photo!
    finger_spec = {
        2: [(34.0, 0.0, 3.0), (46.0, 0.0, 0.0), (24.0, 0.0, 0.0)],   # index
        3: [(38.0, 0.0, 1.0), (50.0, 0.0, 0.0), (26.0, 0.0, 0.0)],   # middle
        4: [(42.0, 0.0, -1.0), (52.0, 0.0, 0.0), (28.0, 0.0, 0.0)],  # ring
        5: [(46.0, 0.0, -3.5), (50.0, 0.0, 0.0), (26.0, 0.0, 0.0)],  # pinky
    }
    for fi, joints in finger_spec.items():
        for j, (rx, ry, rz) in enumerate(joints, start=1):
            pb = rig.pose.bones[f"finger{fi}-{j}.R"]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ").to_quaternion()

    # Thumb: true opposition (finger1-1 abduction + internal roll + flexion, finger1-2 & 1-3 curved!)
    thumb_spec = {
        "finger1-1.R": (26.0, -28.0, -18.0),
        "finger1-2.R": (22.0, 0.0, 0.0),
        "finger1-3.R": (24.0, 0.0, 0.0),
    }
    for bn, (rx, ry, rz) in thumb_spec.items():
        pb = rig.pose.bones[bn]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ").to_quaternion()

    bpy.context.view_layer.update()


def main():
    remove_existing_mpfb_character()
    hide_old_character()
    hide_broken_background()
    setup_hdri_world(ARGS.get("hdri", None), float(ARGS.get("hdri_rot_deg", 25.0)), float(ARGS.get("hdri_strength", 0.85)))
    rig, basemesh, clothes = create_mpfb_character()

    # Place MPFB2 character at the exact customer standing position & facing angle of A_Pose_Rig.001
    # Legacy feet midpoint ~ (-0.175, -1.061, -0.056), facing (+0.469, +0.883, 0) -> MPFB -Y rotated by +152 deg
    yaw_deg = float(ARGS.get("yaw_deg", 150.0))
    loc = ARGS.get("loc", [-0.090, -0.930, -0.056])
    rig.location = Vector(loc)
    rig.rotation_mode = "XYZ"
    rig.rotation_euler = Euler((0.0, 0.0, math.radians(yaw_deg)), "XYZ")
    bpy.context.view_layer.update()

    # Natural torso & left arm
    pose_relaxed_left_arm_and_torso(rig)

    # Slight right clavicle lift for comfortable reach into cabinet
    rig.pose.bones["clavicle.R"].rotation_mode = "QUATERNION"
    rig.pose.bones["clavicle.R"].rotation_quaternion = Euler((math.radians(4.0), 0.0, math.radians(-5.0)), "XYZ").to_quaternion()
    bpy.context.view_layer.update()

    # 2-bone IK for right arm to reach the natural bottle-holding zone in front of camera
    wrist_target = ARGS.get("wrist_target", [0.125, -0.585, 1.125])
    # Elbow pole: slightly outward (+X) and downward (-Z) for a relaxed natural elbow drop
    pole_dir = ARGS.get("elbow_pole", [0.55, -0.15, -0.82])
    solve_two_bone_ik_right_arm(rig, wrist_target, pole_dir)

    # Orient palm downward-inward (like reaching from above-side to grab a bottle from shelf, matching ref photo!)
    # Palm faces slightly down (-Z) and inward (-X / +Y) so back of hand faces up-outward toward camera!
    desired_palm = ARGS.get("palm_normal", [-0.45, 0.20, -0.87])
    desired_fwd = ARGS.get("hand_fwd", [-0.08, 0.96, -0.25])
    orient_hand_natural(
        rig,
        desired_palm_normal=desired_palm,
        desired_finger_dir=desired_fwd,
        wrist_ext_deg=float(ARGS.get("wrist_ext_deg", 18.0)),
        wrist_ulnar_deg=float(ARGS.get("wrist_ulnar_deg", 7.0)),
    )

    # Apply natural reference-inspired pre-grip hand pose
    apply_natural_pre_grip_right_hand(rig)

    # Report key world positions
    bpy.context.view_layer.update()
    for bn in ["upperarm01.R", "lowerarm01.R", "wrist.R", "finger2-1.R", "finger1-1.R"]:
        p = rig.matrix_world @ rig.pose.bones[bn].head
        print(f"  MPFB {bn:14s}: {[round(x, 3) for x in p]}")

    os.makedirs(os.path.dirname(OUT_BLEND), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print("Saved MPFB2 scene ->", OUT_BLEND)


if __name__ == "__main__":
    main()

