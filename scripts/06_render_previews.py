"""Render unoccluded 3-angle audit showcase for v5 multi-mode diverse grasps."""
import bpy
import os
import sys
import json
from mathutils import Vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mpfb_common as C

ARGS = json.loads(os.environ.get("V5_PREV_ARGS", "{}"))
GRIPS_FILE = ARGS.get("grips", os.path.abspath(os.path.join(SCRIPT_DIR, "..", "configs", "sku_grips_v5.json")))
PAIRS = ARGS.get("pairs", [
    ["水溶C100", "cyl_top_cap_claw"],
    ["水溶C100", "cyl_precision_3finger"],
    ["魔法士", "pouch_corner_pinch"],
    ["奥利奥原味", "box_end_pinch"],
    ["酸酸乳原味", "box_end_pinch"],
    ["康师傅桶面", "bucket_side_rim"],
])
SAMPLES = int(ARGS.get("samples", 10))
OUT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "previews", "raw"))
os.makedirs(OUT_DIR, exist_ok=True)

data = json.load(open(GRIPS_FILE, encoding="utf-8"))
BASE_POSE = data["base_pose"]
SKUS = data["skus"]

sc = bpy.context.scene
rig = C.get_rig()
bm = C.get_basemesh()
for m in bm.modifiers:
    if m.type == "SUBSURF":
        m.render_levels = 1

products = C.product_objects()
person_objs = set(C.person_objects())
base_mats = {o.name: o.matrix_world.copy() for o in products}
base_hide = {o.name: o.hide_render for o in bpy.data.objects}
main_cam = sc.camera

sc.render.engine = "BLENDER_EEVEE"
sc.eevee.taa_render_samples = SAMPLES
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"

cu_data = bpy.data.cameras.new("V5AuditCam")
cu_data.lens = 50.0
cu_cam = bpy.data.objects.new("V5AuditCam", cu_data)
sc.collection.objects.link(cu_cam)


def aim_cam(cam, pos, target):
    cam.location = Vector(pos)
    cam.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()


for sku, mode in PAIRS:
    if sku not in SKUS or mode not in SKUS[sku]["modes"]:
        continue
    g = SKUS[sku]["modes"][mode]
    inst = SKUS[sku]["instances"][0]
    for o in products:
        o.matrix_world = base_mats[o.name].copy()
    for o in bpy.data.objects:
        if o.name in base_hide:
            o.hide_render = base_hide[o.name]

    q = dict(BASE_POSE)
    q.update(g["quats"])
    C.apply_pose(rig, q)

    obj = bpy.data.objects[inst]
    obj.matrix_world = C.product_matrix_from_grip(obj, g, twist_deg=0.0)
    bpy.context.view_layer.update()

    tag = f"{sku}_{mode}"
    # 1) Cabinet camera view
    sc.camera = main_cam
    sc.render.resolution_x = 960
    sc.render.resolution_y = 540
    sc.render.filepath = os.path.join(OUT_DIR, f"{tag}_cam.png")
    bpy.ops.render.render(write_still=True)

    # 2) Unoccluded close-ups
    keep = person_objs | {obj}
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.hide_render = (o not in keep)

    hf = C.hand_frame_world(rig)
    # Focus close-up halfway between object center and palm center so BOTH hand & object stay well-framed!
    center = Vector(g["center"]) * 0.55 + hf["palm_center"] * 0.45
    palm_n = hf["palm_normal"]
    fwd = hf["hand_fwd"]
    rad = hf["radial"]

    sc.camera = cu_cam
    sc.render.resolution_x = 640
    sc.render.resolution_y = 640
    dist = 0.34 if sku in ("魔法士", "康师傅桶面", "奥利奥原味") else 0.28

    # View A: Dorsal / Reference-photo-2 angle (looking from above/behind wrist along hand & fingers!)
    if mode == "cyl_top_cap_claw":
        pos_a = center - palm_n * (dist * 0.90) - fwd * (dist * 0.45) + rad * (dist * 0.10)
    else:
        pos_a = center + fwd * (dist * 0.72) - palm_n * (dist * 0.45) + rad * (dist * 0.35)
    aim_cam(cu_cam, pos_a, center)
    sc.render.filepath = os.path.join(OUT_DIR, f"{tag}_viewA.png")
    bpy.ops.render.render(write_still=True)

    # View B: Opposite / Pinch-contact side (verifying thumb + active finger contact & relaxed free fingers!)
    pos_b = center + palm_n * (dist * 0.60) + rad * (dist * 0.70) + fwd * (dist * 0.15)
    aim_cam(cu_cam, pos_b, center)
    sc.render.filepath = os.path.join(OUT_DIR, f"{tag}_viewB.png")
    bpy.ops.render.render(write_still=True)

for o in bpy.data.objects:
    if o.name in base_hide:
        o.hide_render = base_hide[o.name]
print("V5 showcase renders complete ->", OUT_DIR)

