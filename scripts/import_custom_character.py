"""Route 1 Commercial Character Importer (CC4 / Daz3D / RenderPeople / Mixamo -> Blender Cycles Pipeline).

Imports a high-detail scanned/commercial East Asian character (.fbx or .blend with humanoid + 5-finger
armature) into the vending cooler base scene, auto-scales height, aligns stance in front of the open
doorway, renames standard humanoid bones to our MPFB2 canonical rig schema (so 03_solve_grasps.py &
04_generate_dataset.py work out-of-the-box with ZERO AI refinement!), saves a ready-to-render .blend,
and prints the exact one-line command to solve DQ-audited grips & register in manifest.json.

Usage:
  /home/data_manager/opt/blender-5.3.0/blender -b assets/Vending_MPFB2_人物底座.blend \
    --python scripts/import_custom_character.py -- \
    --input /path/to/CC4_Asian_Male_Jacket.fbx \
    --char-id CUSTOM_01_cc4_male_jacket \
    --target-height 1.74 \
    --rig-preset cc4
"""
import os
import sys
import json
import math
import argparse
import bpy
from mathutils import Vector, Euler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

# Standard commercial rig -> MPFB2 canonical bone mapping tables
PRESET_MAPS = {
    "cc4": {
        "CC_Base_Hip": "root",
        "CC_Base_Waist": "spine05",
        "CC_Base_Spine01": "spine04",
        "CC_Base_Spine02": "spine03",
        "CC_Base_NeckTwist01": "neck01",
        "CC_Base_Head": "head",
        "CC_Base_L_Clavicle": "clavicle.L",
        "CC_Base_L_Upperarm": "upperarm01.L",
        "CC_Base_L_UpperarmTwist01": "upperarm02.L",
        "CC_Base_L_Forearm": "lowerarm01.L",
        "CC_Base_L_ForearmTwist01": "lowerarm02.L",
        "CC_Base_L_Hand": "wrist.L",
        "CC_Base_R_Clavicle": "clavicle.R",
        "CC_Base_R_Upperarm": "upperarm01.R",
        "CC_Base_R_UpperarmTwist01": "upperarm02.R",
        "CC_Base_R_Forearm": "lowerarm01.R",
        "CC_Base_R_ForearmTwist01": "lowerarm02.R",
        "CC_Base_R_Hand": "wrist.R",
        "CC_Base_L_Thigh": "upperleg01.L",
        "CC_Base_L_Calf": "lowerleg01.L",
        "CC_Base_L_Foot": "foot.L",
        "CC_Base_R_Thigh": "upperleg01.R",
        "CC_Base_R_Calf": "lowerleg01.R",
        "CC_Base_R_Foot": "foot.R",
    },
    "mixamo": {
        "mixamorig:Hips": "root",
        "mixamorig:Spine": "spine05",
        "mixamorig:Spine1": "spine04",
        "mixamorig:Spine2": "spine03",
        "mixamorig:Neck": "neck01",
        "mixamorig:Head": "head",
        "mixamorig:LeftShoulder": "clavicle.L",
        "mixamorig:LeftArm": "upperarm01.L",
        "mixamorig:LeftForeArm": "lowerarm01.L",
        "mixamorig:LeftHand": "wrist.L",
        "mixamorig:RightShoulder": "clavicle.R",
        "mixamorig:RightArm": "upperarm01.R",
        "mixamorig:RightForeArm": "lowerarm01.R",
        "mixamorig:RightHand": "wrist.R",
        "mixamorig:LeftUpLeg": "upperleg01.L",
        "mixamorig:LeftLeg": "lowerleg01.L",
        "mixamorig:LeftFoot": "foot.L",
        "mixamorig:RightUpLeg": "upperleg01.R",
        "mixamorig:RightLeg": "lowerleg01.R",
        "mixamorig:RightFoot": "foot.R",
    },
}

# Add all 30 CC4 & Mixamo finger phalanges cleanly
for _side, _cc_s, _mx_s in (("L", "L", "Left"), ("R", "R", "Right")):
    for _fi, _fn in ((1, "Thumb"), (2, "Index"), (3, "Mid"), (4, "Ring"), (5, "Pinky")):
        _mx_fn = "Middle" if _fn == "Mid" else _fn
        for _j in (1, 2, 3):
            PRESET_MAPS["cc4"][f"CC_Base_{_cc_s}_{_fn}{_j}"] = f"finger{_fi}-{_j}.{_side}"
            PRESET_MAPS["mixamo"][f"mixamorig:{_mx_s}Hand{_mx_fn}{_j}"] = f"finger{_fi}-{_j}.{_side}"


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Import commercial CC4/Mixamo/Daz3D character into vending cabinet scene")
    ap.add_argument("--input", required=True, help="Path to character .fbx or .blend file")
    ap.add_argument("--char-id", required=True, help="Unique character ID (e.g. CUSTOM_01_cc4_male_jacket)")
    ap.add_argument("--rig-preset", default="cc4", choices=["cc4", "mixamo", "mpfb"], help="Source rig naming convention")
    ap.add_argument("--target-height", type=float, default=1.72, help="Target standing height in meters (e.g. 1.63 female, 1.75 male)")
    ap.add_argument("--out-blend", default="", help="Optional output .blend path (default: assets/dr_characters/<char-id>.blend)")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    in_path = os.path.abspath(args.input)
    assert os.path.isfile(in_path), f"Input character file not found: {in_path}"

    # 1. Record reference doorway stance & remove existing MPFB2 character objects
    old_rig = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    ref_loc = old_rig.location.copy() if old_rig else Vector((-0.15, -1.015, -0.047))
    old_objs = set(bpy.data.objects)
    if old_rig is not None:
        to_del = [o for o in bpy.data.objects if o == old_rig or o.parent == old_rig]
        for o in to_del:
            bpy.data.objects.remove(o, do_unlink=True)

    # 2. Import commercial character (.fbx or .blend)
    before = set(bpy.data.objects)
    ext = os.path.splitext(in_path)[1].lower()
    if ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=in_path, automatic_bone_orientation=True)
    elif ext == ".blend":
        with bpy.data.libraries.load(in_path, link=False) as (data_from, data_to):
            data_to.objects = data_from.objects
        for o in data_to.objects:
            if o is not None:
                bpy.context.scene.collection.objects.link(o)
    else:
        raise ValueError(f"Unsupported character format: {ext} (expected .fbx or .blend)")

    imported = [o for o in bpy.data.objects if o not in before]
    new_rig = next((o for o in imported if o.type == "ARMATURE"), None)
    assert new_rig is not None, "Imported file contains no Armature!"
    new_meshes = [o for o in imported if o.type == "MESH"]
    print(f"Imported {len(new_meshes)} meshes + armature '{new_rig.name}' from {os.path.basename(in_path)}")

    # 3. Auto-scale character to realistic East Asian height & place at doorway reference
    bpy.context.view_layer.update()
    zs = []
    for m in new_meshes:
        for c in m.bound_box:
            zs.append((m.matrix_world @ Vector(c)).z)
    cur_h = max(zs) - min(zs) if zs else 1.72
    scale_f = float(args.target_height) / max(0.2, cur_h)
    new_rig.scale = new_rig.scale * scale_f
    bpy.context.view_layer.update()

    # Ground lowest shoe vertex cleanly to cabinet floor Z = -0.06
    zs2 = [(m.matrix_world @ Vector(c)).z for m in new_meshes for c in m.bound_box]
    new_rig.location = Vector((ref_loc.x, ref_loc.y, new_rig.location.z + (-0.06 - min(zs2))))
    new_rig.name = "MPFB_Armature"

    # 4. Remap commercial bones to MPFB2 canonical names
    bmap = PRESET_MAPS.get(args.rig_preset, {})
    renamed = 0
    if bmap:
        for b in new_rig.data.bones:
            if b.name in bmap:
                b.name = bmap[b.name]
                renamed += 1
    print(f"Remapped {renamed} bones using preset '{args.rig_preset}'.")

    # Audit required canonical bones for 03_solve_grasps.py & 04_generate_dataset.py
    req = ["root", "spine05", "spine03", "head", "upperarm01.R", "lowerarm01.R", "wrist.R",
           "upperarm01.L", "lowerarm01.L", "wrist.L", "finger1-1.R", "finger2-1.R", "finger3-1.R"]
    missing = [bn for bn in req if bn not in new_rig.data.bones]
    if missing:
        print(f"[WARN] Missing canonical bones (rename manually or adjust PRESET_MAPS): {missing}")
    else:
        print("[OK] All core canonical bones present!")

    out_blend = os.path.abspath(args.out_blend) if args.out_blend else os.path.join(
        ROOT_DIR, "assets", "dr_characters", f"{args.char_id}.blend"
    )
    os.makedirs(os.path.dirname(out_blend), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    grips_out = os.path.join(ROOT_DIR, "configs", f"sku_grips_{args.char_id}.json")
    print(f"\nSAVED ready-to-render character scene -> {out_blend}")
    print("Next step — solve DQ-audited grips for this character's exact hand geometry:")
    print(f"  SIM5_ARGS='{{\"out\":\"{grips_out}\"}}' blender -b \"{out_blend}\" --python scripts/03_solve_grasps.py")


if __name__ == "__main__":
    main()
