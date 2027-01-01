r"""Synthetic data batch generator for MPFB2 realistic character + v5 multi-mode grips (Blender 5.3).

Built-in Sim2Real Quality & Domain Randomization Features (all configurable via SYNTH_ARGS JSON):
  1. Multi-mode grasp sampling across all 18 SKUs (39 physically verified grasp poses)
  2. 3D Wrist Trajectory Randomization via Analytical 2-Bone IK (breaks single-location overfitting!)
  3. Shelf Inventory & Placement Randomization (random stockouts 10-35% + slight shelf-item shift/yaw)
  4. Lighting & Color-Temperature Randomization (LED strip intensity 0.65-1.4x + 3500K-6500K Kelvin)
  5. Camera Mount Micro-Jitter (subtle +-1.5 deg / +-8 mm cross-machine tolerance)
  6. Empty-Hand Hard Negative Samples (default 12% frames with relaxed reaching hand, no held item)
  7. Amodal Held-Product Mask (0.2s extra Workbench pass -> exact visibility_ratio & amodal_bbox)
  8. Configurable Render Engine: EEVEE (default 24 samples) or Cycles (GPU/CPU + OpenImageDenoise)

Usage (PowerShell):
  $env:SYNTH_ARGS = '{"n":36,"seed":20261224,"out":"C:\\path\\to\\out","engine":"EEVEE","samples":24}'
  & "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b "...\assets\Vending_MPFB2_人物底座.blend" --python "...\scripts\04_generate_dataset.py"
"""
import bpy
import os
import sys
import json
import math
import time
import random
import numpy as np
from mathutils import Vector, Matrix, Euler, Quaternion
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mpfb_common as C
import grasp_contact as GC
import scene_realism as SR

ARGS = json.loads(os.environ.get("SYNTH_ARGS", "{}"))
N = int(ARGS.get("n", 18))
START_IDX = int(ARGS.get("start_idx", 0))
CHAR_ID = str(ARGS.get("character_id", os.path.splitext(os.path.basename(bpy.data.filepath))[0]))
RAW_META_OUT = ARGS.get("raw_meta_out", None)
SEED = int(ARGS.get("seed", 20261224))
OUT_DIR = ARGS.get("out", os.path.abspath(os.path.join(SCRIPT_DIR, "..", "output_dataset")))
GRIPS_FILE = ARGS.get("grips", os.path.abspath(os.path.join(SCRIPT_DIR, "..", "configs", "sku_grips_v5.json")))

# Render settings (default CYCLES GPU OptiX for server photorealism; EEVEE available for fast previews)
ENGINE = str(ARGS.get("engine", "CYCLES")).upper()  # "CYCLES" or "EEVEE"
SAMPLES = int(ARGS.get("samples", 64 if ENGINE == "CYCLES" else 24))
ADAPTIVE_THRESHOLD = float(ARGS.get("adaptive_threshold", 0.025))
RES_X = int(ARGS.get("res_x", 1920))
RES_Y = int(ARGS.get("res_y", 1080))
SUBSURF_RENDER = int(ARGS.get("subsurf_render", 2 if ENGINE == "CYCLES" else 1))
STORE_BOX_ENABLED = bool(ARGS.get("store_box", True))
GLASS_CONDENSATION = bool(ARGS.get("glass_condensation", True))
PHASE2_CHAR_REALISM = bool(ARGS.get("phase2_char_realism", True))
WRIST_ACC_PROB = float(ARGS.get("wrist_acc_prob", 0.35))
PHONE_PROB = float(ARGS.get("phone_prob", 0.0))  # Disabled by default (opt-in via --phone-prob)
WINTER_SLEEVE_PROB = float(ARGS.get("winter_sleeve_prob", 0.0))
CABINET_WEAR_ENABLED = bool(ARGS.get("cabinet_wear", True))
STANCE_RAND_ENABLED = bool(ARGS.get("stance_rand", True))
PAD_COMPRESS_ENABLED = bool(ARGS.get("pad_compress", False))  # Keep the nail and fingertip mesh clear of Shrinkwrap by default.
SOFT_POUCH_DEFORM = bool(ARGS.get("soft_pouch_deform", True))  # Physically indent & crinkle high-poly soft snack pouches at contact pads!
MOTION_BLUR_PROB = float(ARGS.get("motion_blur_prob", 0.20 if ENGINE == "CYCLES" else 0.0))
CCTV_OPTICS_ENABLED = bool(ARGS.get("cctv_optics", True))
POSE_BANK_PATH = ARGS.get("pose_bank", "")

# Hand/arm micro-jitter & 3D IK trajectory randomization (anatomically comfortable limits, zero sleeve/wrist twist!)
FINGER_JITTER = float(ARGS.get("finger_jitter", 1.1))
THUMB_JITTER = float(ARGS.get("thumb_jitter", 0.6))
TWIST_RANGE = float(ARGS.get("twist_range", 68.0))
TWO_HAND_PROB = float(ARGS.get("two_hand_prob", 0.36))
IK_TRAJ_ENABLED = bool(ARGS.get("ik_trajectory", True))
# Natural doorway reach envelope & comfortable wrist angles grounded in real pose/ CCTV footage
IK_BOX = ARGS.get("ik_box", {
    "dx": [-0.22, 0.60],
    "dy": [-0.84, -0.22],
    "dz": [0.74, 1.44],
    "roll_deg": [-26.0, 26.0],
    "ext_deg": [-18.0, 20.0],
    "ulnar_deg": [-12.0, 12.0],
})
CLEAR_CHECK_ENABLED = bool(ARGS.get("clear_check", True))
MAX_IK_RETRIES = int(ARGS.get("max_ik_retries", 48))

# Domain randomization toggles
LEFT_HAND_RATIO = float(ARGS.get("left_hand_ratio", 0.45))
DOOR_RAND_ENABLED = bool(ARGS.get("door_rand", True))
DOOR_ANGLE_RANGE = ARGS.get("door_angle_range", [58.0, 126.0])
EMPTY_HAND_RATIO = float(ARGS.get("empty_hand_ratio", 0.12))
SHELF_DROPOUT_RANGE = ARGS.get("shelf_dropout", [0.02, 0.12])  # densely stocked shelves (train_split1 style!)
SHELF_POS_JITTER_M = float(ARGS.get("shelf_pos_jitter_m", 0.008))
SHELF_YAW_JITTER_DEG = float(ARGS.get("shelf_yaw_jitter_deg", 14.0))
LIGHT_RAND_ENABLED = bool(ARGS.get("light_rand", True))
HDRI_RAND_ENABLED = bool(ARGS.get("hdri_rand", True))
HDRI_DIR = ARGS.get("hdri_dir", os.path.abspath(os.path.join(SCRIPT_DIR, "..", "assets", "hdris")))
REAL_CCTV_CAM = bool(ARGS.get("real_cctv_cam", True))
INVERT_CAM_PROB = float(ARGS.get("invert_cam_prob", 1.0))  # 100% shelf-top/customer-bottom (matches train_split15/!)
CAM_JITTER_DEG = float(ARGS.get("cam_jitter_deg", 2.5))
CAM_JITTER_M = float(ARGS.get("cam_jitter_m", 0.015))
STORE_BG_ID = 200  # Encoded in _raw_masks for pixel-exact exterior store background AI zone (zeroed in final instance masks)
PERSON_SKIN_ID = 100     # Bare skin (hands, arms, face) + wrist accessories -> 100% locked!
PERSON_SHOE_ID = 101     # Shoes/footwear -> 100% locked!
PERSON_CLOTHES_ID = 102  # Clothing (tops, jackets, sweaters, trousers) -> selective AI texture zone!
PERSON_HAIR_ID = 103     # Hair -> selective AI texture zone!
RENDER_AMODAL = bool(ARGS.get("amodal_mask", True))
EXPORT_DEPTH = bool(ARGS.get("export_depth", True))
DEPTH_RANGE_M = ARGS.get("depth_range_m", [0.25, 3.0])  # ControlNet inverse depth: 0.25m->white, 3.0m->black

IMG_DIR = os.path.join(OUT_DIR, "images")
DEPTH_DIR = os.path.join(OUT_DIR, "depth")
RAW_MASK_DIR = os.path.join(OUT_DIR, "_raw_masks")
RAW_AMODAL_DIR = os.path.join(OUT_DIR, "_raw_amodal")
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(RAW_MASK_DIR, exist_ok=True)
if RENDER_AMODAL:
    os.makedirs(RAW_AMODAL_DIR, exist_ok=True)
if EXPORT_DEPTH:
    os.makedirs(DEPTH_DIR, exist_ok=True)

grips_data = json.load(open(GRIPS_FILE, encoding="utf-8"))
BASE_POSE = grips_data["base_pose"]
SKUS_GRIPS = grips_data["skus"]

sc = bpy.context.scene
sc.render.resolution_x = RES_X
sc.render.resolution_y = RES_Y

rig = C.get_rig()
bm = C.get_basemesh()
for _m in bm.modifiers:
    if _m.type == "SUBSURF":
        _m.render_levels = SUBSURF_RENDER
        _m.levels = min(1, SUBSURF_RENDER)
person_meshes = C.person_objects()
products = C.product_objects()
assert len(products) == 75, f"Expected 75 cabinet products, got {len(products)}"

# Baseline pose & wrist position for THIS loaded character (handles any yaw/height safely!)
CHAR_BASE_POSE = C.snapshot_pose(rig)
WRIST_BASE_POS = (rig.matrix_world @ rig.pose.bones["wrist.R"].head).copy()

# SKU catalog & palette (consistent IDs with 05_postprocess.py)
sku_labels = sorted(set(C.classify(o.name) for o in products))
sku_order = [s for s in C.CYL_PREFIX if s in sku_labels] + [s for s in sku_labels if s not in C.CYL_PREFIX]
sku_id = {s: i for i, s in enumerate(sku_order)}
sku_catalog = [
    {
        "id": sku_id[s],
        "name": s,
        "cylindrical": s in C.CYL_PREFIX,
        "grip_key": s if s in SKUS_GRIPS else None,
        "instances": [o.name for o in products if C.classify(o.name) == s],
    }
    for s in sku_order
]

palette = {}
prod_id = {}
for i, o in enumerate(products):
    pid = i + 1
    prod_id[o.name] = pid
    palette[str(pid)] = {
        "name": o.name,
        "type": "product",
        "sku_id": sku_id[C.classify(o.name)],
        "sku": C.classify(o.name),
        "is_cylindrical": C.classify(o.name) in C.CYL_PREFIX,
    }
PERSON_ID = 100
palette[str(PERSON_ID)] = {
    "name": "MPFB_Human",
    "type": "person",
    "sku_id": None,
    "sku": "person",
    "is_cylindrical": False,
}

# Apply Phase 1 physical realism upgrades (Z-fighting fix, narrow LED strips, physical glass, 3D store box)
SR.fix_shelf_z_fighting()
SR.tune_cabinet_lights_phase1()
SR.rebuild_glass_material(engine=ENGINE, edge_condensation=GLASS_CONDENSATION)
if CABINET_WEAR_ENABLED:
    SR.apply_cabinet_wear_and_dirt(skip_names=set(o.name for o in products) | set(o.name for o in person_meshes))
if STORE_BOX_ENABLED:
    SR.build_convenience_store_box(floor_style="tile_light")

# Apply Phase 2 East Asian character realism (RANDOM_WALK_SKIN + AO creases, cloth Sheen, pad compression, wrist accessories, left-hand phone)
ACC_OBJS = []
PHONE_POOL = {}
if PHASE2_CHAR_REALISM:
    SR.upgrade_character_skin_and_nails_phase2(bm, engine=ENGINE)
    SR.upgrade_character_hair_phase2(person_meshes, bm)
    SR.upgrade_clothing_sheen_phase2(person_meshes, bm)
    if PAD_COMPRESS_ENABLED:
        SR.setup_fingertip_soft_tissue_compression(bm)
    if WRIST_ACC_PROB > 0:
        ACC_OBJS = SR.build_wrist_accessories_pool(rig, bm, person_id=PERSON_ID)
        person_meshes = list(person_meshes) + ACC_OBJS
    if PHONE_PROB > 0:
        PHONE_POOL = SR.build_hand_phone_props(rig, person_id=PERSON_ID)
        if PHONE_POOL:
            person_meshes = list(person_meshes) + list(PHONE_POOL.values())

POSE_BANK = None
if POSE_BANK_PATH and os.path.exists(POSE_BANK_PATH):
    POSE_BANK = json.load(open(POSE_BANK_PATH, encoding="utf-8"))
    print(f"Loaded real_pose_bank: {len(POSE_BANK.get('body_poses', []))} body poses, {len(POSE_BANK.get('hand_grips', []))} hand grips.")

RIG_BASE_LOC = rig.location.copy()
RIG_BASE_ROT = rig.rotation_euler.copy()

# Workbench object-ID colors (products=1..75, person sub-parts: 100=skin/acc, 101=shoes, 102=clothes, 103=hair)
for o in bpy.data.objects:
    if o.type == "MESH":
        o.color = (0.0, 0.0, 0.0, 1.0)
for o in products:
    o.color = (prod_id[o.name] / 255.0, 0.0, 0.0, 1.0)
for pm_obj in person_meshes:
    lname = pm_obj.name.lower()
    if pm_obj == bm or any(k in lname for k in ("eye", "acc_", "phone", "teeth", "tongue")):
        pid_sub = PERSON_SKIN_ID
    elif any(k in lname for k in ("shoe", "sneaker", "boot", "sandal", "heel", "loafer", "sock")):
        pid_sub = PERSON_SHOE_ID
    elif any(k in lname for k in ("hair", "ponytail", "short0", "long0", "bob", "braid", "bun", "curls")):
        pid_sub = PERSON_HAIR_ID
    else:
        pid_sub = PERSON_CLOTHES_ID
    pm_obj.color = (pid_sub / 255.0, 0.0, 0.0, 1.0)

# Snapshot scene baselines (products, lights, camera, world, visibility)
base_mats = {o.name: o.matrix_world.copy() for o in products}
base_hide = {o.name: o.hide_render for o in bpy.data.objects}
targets = set(o.name for o in products) | set(o.name for o in person_meshes)

lights = [o for o in bpy.data.objects if o.type == "LIGHT" and not o.name.startswith("Store_")]
base_lights = {o.name: (o.data.energy, tuple(o.data.color)) for o in lights}
main_cam = sc.camera
base_cam_mat = main_cam.matrix_world.copy() if main_cam else None

# Configure Cycles GPU OptiX + AgX (or EEVEE + AgX)
CYCLES_BACKEND = "CPU"
if ENGINE == "CYCLES":
    CYCLES_BACKEND = SR.configure_cycles_optix(sc, samples=SAMPLES, adaptive_threshold=ADAPTIVE_THRESHOLD)
    print(f"Configured Cycles ({CYCLES_BACKEND}), samples={SAMPLES} + OpenImageDenoise (RGB_ALBEDO_NORMAL/ACCURATE) + AgX")
else:
    SR.apply_agx_color_management(sc, exposure=-0.30)
    print(f"Configured EEVEE, samples={SAMPLES} + AgX")

CCTV_COMP_READY = SR.setup_cctv_compositor_phase3(sc, fog_glow=True, dispersion=0.0035) if CCTV_OPTICS_ENABLED else False
sc.render.use_compositing = False  # enabled strictly during render_rgb() only!

S = {
    "film_transparent": sc.render.film_transparent,
    "dither": sc.render.dither_intensity,
    "vt": sc.view_settings.view_transform,
    "look": sc.view_settings.look,
    "exposure": sc.view_settings.exposure,
    "gamma": sc.view_settings.gamma,
}


# Hide broken grey photogrammetry shards if still visible in base blend
for _bg_nm in ("Object_2", "Object_3", "Object_4"):
    _bgo = bpy.data.objects.get(_bg_nm)
    if _bgo:
        _bgo.hide_render = True
        _bgo.hide_viewport = True

# Discover CC0 indoor HDRIs
HDRI_FILES = []
if HDRI_RAND_ENABLED and os.path.isdir(HDRI_DIR):
    HDRI_FILES = sorted(
        os.path.join(HDRI_DIR, f) for f in os.listdir(HDRI_DIR)
        if f.lower().endswith((".hdr", ".exr"))
    )
    print(f"Loaded {len(HDRI_FILES)} indoor HDRIs for environment randomization.")


def get_or_create_depth_material():
    """Create a ControlNet-ready inverse depth override material (near=white, far=black)."""
    mat = bpy.data.materials.get("_Synth_Depth_Override")
    if mat is None:
        mat = bpy.data.materials.new("_Synth_Depth_Override")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    cd = nt.nodes.new("ShaderNodeCameraData")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.inputs["From Min"].default_value = float(DEPTH_RANGE_M[0])
    mr.inputs["From Max"].default_value = float(DEPTH_RANGE_M[1])
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(cd.outputs["View Z Depth"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


DEPTH_MAT = get_or_create_depth_material() if EXPORT_DEPTH else None
GLASS_NAMES = {"右侧玻璃门白模", "左侧玻璃门白模"}


def _build_world_bvh(obj):
    """Build a world-space BVHTree for a static/posed mesh object."""
    me = obj.data
    M = obj.matrix_world
    verts = [M @ v.co for v in me.vertices]
    polys = [tuple(p.vertices) for p in me.polygons]
    if not verts or not polys:
        return None
    return BVHTree.FromPolygons(verts, polys)


def build_cabinet_occluder_bvhs():
    """Build world-space BVHTrees for STATIC cabinet structures (excluding dynamic right door meshes)."""
    skip_prefixes = ("Store_", "Object_", "A_Pose", "棱角球", "_Cab_")
    visible_names = set()
    def _walk_lc(lc):
        if lc.exclude or lc.collection.hide_render:
            return
        for o in lc.collection.objects:
            visible_names.add(o.name)
        for ch in lc.children:
            _walk_lc(ch)
    _walk_lc(bpy.context.view_layer.layer_collection)

    collision_bvhs = []
    occluder_bvhs = []
    for o in bpy.data.objects:
        if o.type != "MESH" or o.hide_render or o.name not in visible_names:
            continue
        if o.name in targets or o.name.startswith(skip_prefixes) or o.name in SR.RIGHT_DOOR_MESH_NAMES:
            continue
        bvh = _build_world_bvh(o)
        if bvh is None:
            continue
        collision_bvhs.append((o.name, bvh))
        if o.name not in GLASS_NAMES:
            occluder_bvhs.append((o.name, bvh))
    print(f"Built static cabinet guards: {len(collision_bvhs)} collision meshes, {len(occluder_bvhs)} opaque occluders (right door dynamic per-frame).")
    return collision_bvhs, occluder_bvhs


STATIC_COLLISION_BVHS, STATIC_OCCLUDER_BVHS = build_cabinet_occluder_bvhs()
CABINET_COLLISION_BVHS = list(STATIC_COLLISION_BVHS)
CABINET_OCCLUDER_BVHS = list(STATIC_OCCLUDER_BVHS)
DOOR_COLLISION_BVHS = []


def refresh_dynamic_door_bvhs():
    """Rebuild BVHTrees for the 5 right-door meshes (~2ms) after rotating 右玻璃门_旋转开关."""
    global CABINET_COLLISION_BVHS, CABINET_OCCLUDER_BVHS, DOOR_COLLISION_BVHS
    door_col = []
    door_occ = []
    for nm in SR.RIGHT_DOOR_MESH_NAMES:
        o = bpy.data.objects.get(nm)
        if o is None or o.type != "MESH" or o.hide_render:
            continue
        bvh = _build_world_bvh(o)
        if bvh is not None:
            door_col.append((o.name, bvh))
            if o.name not in GLASS_NAMES:
                door_occ.append((o.name, bvh))
    DOOR_COLLISION_BVHS = door_col
    CABINET_COLLISION_BVHS = STATIC_COLLISION_BVHS + door_col
    CABINET_OCCLUDER_BVHS = STATIC_OCCLUDER_BVHS + door_occ


refresh_dynamic_door_bvhs()


def check_body_clear_of_door(rig, clearance_m=0.10):
    """Verify customer torso, head, shoulders, legs AND both arms stay strictly clear of the rotated glass door & cabinet."""
    probe_bones = (
        "spine05", "spine03", "spine01", "head",
        "upperarm01.R", "lowerarm01.R", "wrist.R",
        "upperarm01.L", "lowerarm01.L", "wrist.L",
        "upperleg01.R", "lowerleg01.R", "foot.R",
        "upperleg01.L", "lowerleg01.L", "foot.L",
    )
    for bn in probe_bones:
        pb = rig.pose.bones.get(bn)
        if pb is None:
            continue
        pt = rig.matrix_world @ pb.head
        c_rad = 0.055 if ("lowerarm" in bn or "wrist" in bn) else clearance_m
        for nm, bvh in DOOR_COLLISION_BVHS:
            loc, _n, _i, dist = bvh.find_nearest(pt, c_rad)
            if loc is not None and dist < c_rad:
                return False, f"body_door:{bn}:{nm}"
        # Keep torso/head/hips strictly outside the cabinet shelf bay (Y < -0.44 for torso/head!)
        if bn in ("spine05", "spine03", "spine01", "head") and pt.y > -0.43:
            return False, f"body_in_cabinet:{bn}"
        # Keep character's head >= 0.58m clear of ceiling lens AND block upturned face/chin from entering bottom border!
        if bn == "head" and main_cam is not None:
            head_top = rig.matrix_world @ pb.tail
            cam_pos = main_cam.matrix_world.translation
            if (head_top - cam_pos).length < 0.58 or (pt - cam_pos).length < 0.56:
                return False, "head_too_close_to_camera"
            # Project exact nose/face front point (MPFB2 head bone +Z is nose forward): NEVER let a 3D face enter frame!
            M_head = (rig.matrix_world @ pb.matrix).to_3x3().normalized()
            face_fwd = (M_head @ Vector((0.0, 0.0, 1.0))).normalized()
            face_pt = ((pt + head_top) * 0.5) + face_fwd * 0.11
            f_uv = world_to_camera_view(sc, main_cam, face_pt)
            if f_uv.z > 0.1 and -0.02 < f_uv.x < 1.02 and 0.02 < f_uv.y < 0.98:
                return False, "face_visible_in_frame"
    return True, "ok"


def _bbox_sample_points_world(obj):
    """Return (8 world corners, 27 world sample points: corners + center + 6 face centers + 12 edge midpoints)."""
    M = obj.matrix_world
    corners = [M @ Vector(c) for c in obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    # Use object-local grid mapped by M so rotated items stay tightly sampled
    lo = Vector((min(v[0] for v in obj.bound_box), min(v[1] for v in obj.bound_box), min(v[2] for v in obj.bound_box)))
    hi = Vector((max(v[0] for v in obj.bound_box), max(v[1] for v in obj.bound_box), max(v[2] for v in obj.bound_box)))
    mid = (lo + hi) * 0.5
    pts = []
    for fx in (lo.x, mid.x, hi.x):
        for fy in (lo.y, mid.y, hi.y):
            for fz in (lo.z, mid.z, hi.z):
                pts.append(M @ Vector((fx, fy, fz)))
    return corners, pts


def check_held_pose_clear(obj, cam, clearance_m=0.010, frustum_margin=0.02, max_occ_frac=0.22):
    """Verify held product has:
      1) Zero 3D clipping / interpenetration with any cabinet door, frame, divider, or shelf
      2) Full placement inside camera frustum (no edge cropping)
      3) >= 78% unobstructed camera line-of-sight (allows authentic shelf-lip reach-in grabs without hiding item!)
    """
    if not CLEAR_CHECK_ENABLED:
        return True, "disabled"
    corners, sample_pts = _bbox_sample_points_world(obj)
    if cam is not None:
        # Reject cropped candidates before building a high-poly product BVH.
        for pt in corners:
            co = world_to_camera_view(sc, cam, pt)
            if co.z <= 0.15 or co.x < frustum_margin or co.x > 1.0 - frustum_margin or co.y < frustum_margin or co.y > 1.0 - frustum_margin:
                return False, "frustum"

    obj_bvh = _build_world_bvh(obj)

    # Exact 3D collision & near-clearance check against all cabinet structures (incl. glass doors)
    for nm, bvh in CABINET_COLLISION_BVHS:
        if obj_bvh is not None and obj_bvh.overlap(bvh):
            return False, f"clip:{nm}"
        for pt in corners:
            loc, _n, _i, dist = bvh.find_nearest(pt, clearance_m)
            if loc is not None and dist < clearance_m:
                return False, f"near:{nm}"

    if cam is not None:
        # Camera line-of-sight visibility guard (allows minor <=22% shelf-wire edge overlap on shelf reach-ins!)
        cam_pos = cam.matrix_world.translation
        occ_cnt = 0
        max_occ = max(0, int(round(len(sample_pts) * max_occ_frac)))
        last_occ_nm = ""
        for pt in sample_pts:
            vec = pt - cam_pos
            dist = vec.length
            if dist < 1e-4:
                continue
            direction = vec / dist
            max_d = max(0.0, dist - 0.005)
            hit_any = False
            for nm, bvh in CABINET_OCCLUDER_BVHS:
                hit, _n, _i, _hd = bvh.ray_cast(cam_pos, direction, max_d)
                if hit is not None:
                    hit_any = True
                    last_occ_nm = nm
                    break
            if hit_any:
                occ_cnt += 1
                if occ_cnt > max_occ:
                    return False, f"occluded:{last_occ_nm}"
    return True, "ok"


def check_hand_clear(rig, clearance_m=0.015, side="R"):
    """Verify reaching forearm/wrist/fingertips (.R or .L) stay strictly clear of cabinet doors/frames/shelves."""
    if not CLEAR_CHECK_ENABLED:
        return True, "disabled"
    probe_bones = (
        f"lowerarm02.{side}", f"wrist.{side}",
        f"finger1-3.{side}", f"finger2-3.{side}", f"finger3-3.{side}", f"finger4-3.{side}", f"finger5-3.{side}",
    )
    pts = []
    for bn in probe_bones:
        pb = rig.pose.bones.get(bn)
        if pb is not None:
            pts.append(rig.matrix_world @ pb.head)
            pts.append(rig.matrix_world @ pb.tail)
    for nm, bvh in CABINET_COLLISION_BVHS:
        for pt in pts:
            loc, _n, _i, dist = bvh.find_nearest(pt, clearance_m)
            if loc is not None and dist < clearance_m:
                return False, f"hand_near:{nm}"
    return True, "ok"


def _point_to_seg_dist(p, a, b):
    ab = b - a
    denom = ab.dot(ab)
    if denom < 1e-8:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / denom))
    return (p - (a + ab * t)).length


def check_body_self_clear(rig, obj, wt_desired, w_actual, side="R", sku="", mode_name="", hand_orient="overhand"):
    """Prevent arm-into-torso, product-into-chest/thigh/other-arm clipping, stiff straight arms,
    unnatural wrist/forearm twists, and gravity-violating product orientations across all 3 real CCTV orientations!"""
    if not CLEAR_CHECK_ENABLED:
        return True, "disabled"
    if (w_actual - wt_desired).length > 0.030:
        return False, "ik_unreachable"

    # Keep reaching wrist inside full open doorway + shelf-reach corridor (covers u=0.14..0.86 across full frame!)
    if w_actual.x < -0.24 or w_actual.x > 0.62:
        return False, "outside_open_doorway_x"

    # Anatomical shoulder cone, elbow, wrist & orientation-matched hand sanity check
    ua_pb = rig.pose.bones.get(f"upperarm01.{side}")
    la_pb = rig.pose.bones.get(f"lowerarm01.{side}")
    wr_pb = rig.pose.bones.get(f"wrist.{side}")
    f3_pb = rig.pose.bones.get(f"finger3-1.{side}")
    R_rig_c = rig.matrix_world.to_3x3().normalized()
    fwd_w = (R_rig_c @ Vector((0.0, -1.0, 0.0))).normalized()
    right_w = (R_rig_c @ Vector((-1.0, 0.0, 0.0))).normalized()
    if ua_pb and la_pb and wr_pb:
        S_w = rig.matrix_world @ ua_pb.head
        E_w = rig.matrix_world @ la_pb.head
        W_w = rig.matrix_world @ wr_pb.head
        SW = W_w - S_w
        SE = E_w - S_w
        sw_fwd = SW.dot(fwd_w)
        # Signed lateral displacement: positive = OUTWARD away from torso, negative = INWARD cross-body!
        lat_sign = 1.0 if side == "R" else -1.0
        sw_out = SW.dot(right_w) * lat_sign
        se_out = SE.dot(right_w) * lat_sign
        # 1) Wrist must stay clearly in front of shoulder (>=22cm) — never crammed against chest/chin!
        if sw_fwd < 0.22:
            return False, f"wrist_too_close_chest:{sw_fwd:.2f}"
        # 2) Strict ergonomic shoulder horizontal adduction & abduction cone:
        #    Keep wrist & elbow naturally within shoulder corridor (never cross-body throat reach OR outward chicken-wing!)
        if sw_out < -0.09 or sw_out > 0.12:
            return False, f"cross_body_or_abduct_wrist:{sw_out:.2f}"
        if se_out < -0.04 or se_out > 0.12:
            return False, f"elbow_cross_body_or_wing:{se_out:.2f}"
        # 3) Shoulder elevation guard: elbow must stay below ear/shoulder impingement height
        if (E_w.z - S_w.z) > 0.06 or (W_w.z - S_w.z) > 0.16 or (W_w.z - S_w.z) < -0.36:
            return False, f"shoulder_impingement_z:ez={E_w.z-S_w.z:.2f},wz={W_w.z-S_w.z:.2f}"
        # 4) Natural relaxed bent elbow: 36 deg to 96 deg (eliminates both broomstick straight & hyper-folded chin arms!)
        v_up = SE.normalized()
        v_lo = (W_w - E_w).normalized()
        cos_el = max(-1.0, min(1.0, v_up.dot(v_lo)))
        elbow_bend_deg = math.degrees(math.acos(cos_el))
        if elbow_bend_deg < 36.0 or elbow_bend_deg > 96.0:
            return False, f"awkward_elbow:{elbow_bend_deg:.0f}"
        # 5) Wrist continuity: hand forward direction must not snap > 48 deg away from forearm direction!
        if f3_pb is not None:
            H_w = rig.matrix_world @ f3_pb.head
            v_hand = (H_w - W_w).normalized()
            wrist_bend_deg = math.degrees(math.acos(max(-1.0, min(1.0, v_lo.dot(v_hand)))))
            if wrist_bend_deg > 48.0:
                return False, f"awkward_wrist:{wrist_bend_deg:.0f}"

        # Orientation-matched hand realism guard (matches pose/#00..#29 overhand / side_hold / underhand!)
        hf = C.hand_frame_world_side(rig, side=side)
        palm_n = hf["palm_normal"]
        radial = hf["radial"]
        if hand_orient == "underhand":
            # Oblique underhand power-wrap (pose/#08,#11,#14,#15,#17,#21,#28): palm angled ~35-68 deg up-inward
            if palm_n.z < 0.22:
                return False, f"underhand_not_oblique_up:{palm_n.z:.2f}"
        elif hand_orient == "side_hold":
            if palm_n.z < -0.58 or palm_n.z > 0.58 or radial.z < 0.35:
                return False, f"side_hold_bad_orient:pz={palm_n.z:.2f},rz={radial.z:.2f}"
        else:
            if palm_n.z > -0.35:
                return False, f"palm_up_unnatural:{palm_n.z:.2f}"
            if palm_n.dot(-fwd_w) > 0.65:
                return False, f"palm_backward:{palm_n.dot(-fwd_w):.2f}"

    # Gravity-consistent product orientation guard (matches pose/#00..#29 real CCTV holds!)
    if obj is not None and sku:
        pkg = _sku_packaging_group(sku)
        R_obj = obj.matrix_world.to_3x3().normalized()
        obj_z_w = (R_obj @ Vector((0.0, 0.0, 1.0))).normalized()
        if mode_name == "bucket_full_body_hug":
            if obj_z_w.z < 0.05:
                return False, f"bucket_upside_down:{obj_z_w.z:.2f}"
        elif pkg == "bucket" or mode_name in ("can_top_spider_claw",):
            if obj_z_w.z < 0.25:
                return False, f"gravity_upright_fail:{obj_z_w.z:.2f}"
        elif pkg == "pouch":
            # Real CCTV bags (#02,#06,#07,#13,#17) are frequently held flat/horizontally as well as vertically;
            # true thumb-vs-finger opposition is already enforced by ContactFit (min_opposition = -0.75).
            pass
        elif pkg == "can":
            # Prevent tiny cans (e.g. 61x87.5mm 东鹏特饮) from being hidden directly behind the hand from the top CCTV camera!
            cam_obj = bpy.context.scene.camera
            if cam_obj is not None:
                cam_pos = cam_obj.matrix_world.translation
                hf_c = C.hand_frame_world_side(rig, side=side)
                hand_c = hf_c["palm_center"]
                _cs_o, _ = _bbox_sample_points_world(obj)
                obj_c = sum(_cs_o, Vector((0.0, 0.0, 0.0))) / float(len(_cs_o))
                to_cam = (cam_pos - obj_c).normalized()
                v_ho = hand_c - obj_c
                proj = v_ho.dot(to_cam)
                perp = (v_ho - to_cam * proj).length
                if proj > 0.012 and perp < 0.048:
                    return False, f"small_can_occluded_by_hand:proj={proj:.3f},perp={perp:.3f}"
        elif pkg == "bottle":
            mass_kg = _sku_mass_kg(sku)
            # World-space Gravity Torque & Pendulum CoM Equilibrium Guard:
            # Heavy liquid bottles (>=0.45kg) gripped ABOVE their Center of Mass CANNOT stick out horizontally!
            if mode_name in ("bottle_neck_hang", "cyl_top_cap_claw"):
                min_upright = 0.62 if mass_kg >= 0.45 else 0.30
                if obj_z_w.z < min_upright:
                    return False, f"gravity_pendulum_neck:{obj_z_w.z:.2f}<{min_upright:.2f}"
            elif mode_name in ("bottle_upper_shoulder_pull", "large_bottle_shoulder"):
                # Fixes horizontal cantilevering while allowing natural oblique overhand shoulder grabs on 1L bottles
                min_upright = 0.34 if mass_kg >= 0.45 else 0.15
                if obj_z_w.z < min_upright:
                    return False, f"gravity_pendulum_shoulder:{obj_z_w.z:.2f}<{min_upright:.2f}"
            if obj_z_w.z < -0.20:
                return False, f"bottle_upside_down:{obj_z_w.z:.2f}"
            if hand_orient == "overhand" and mode_name in ("cyl_side_wrap", "bottle_horiz_mid", "cyl_precision_3finger", "large_bottle_shoulder") and obj_z_w.z > 0.85:
                return False, f"bottle_vertical_dot:{obj_z_w.z:.2f}"

            # Compute exact axial cantilevered gravitational torque tau = m * g * |r_axial_horiz| (N*m)!
            # (Radial bottle thickness into the palm is directly supported by palm normal; only the axial CoM
            # offset along obj_z_w creates a tipping lever torque!)
            if mass_kg >= 0.45:
                hf_t = C.hand_frame_world_side(rig, side=side)
                grip_c = hf_t["palm_center"]
                _cs_b, _ = _bbox_sample_points_world(obj)
                obj_c = sum(_cs_b, Vector((0.0, 0.0, 0.0))) / float(len(_cs_b))
                # Liquid bottle CoM sits ~1.5cm below geometric center along -obj_z_w
                obj_com = obj_c - obj_z_w * 0.015
                r_lev = obj_com - grip_c
                r_axial = obj_z_w * r_lev.dot(obj_z_w)
                tau_nm = mass_kg * 9.81 * math.hypot(r_axial.x, r_axial.y)
                max_tau = 0.45 if mode_name in ("cyl_side_wrap", "bottle_underhand_cradle", "bottle_horiz_mid") else 0.34
                if tau_nm > max_tau:
                    return False, f"gravity_torque_high:{tau_nm:.2f}Nm>{max_tau:.2f}"
                # Anti-slip friction-cone guard: heavy smooth bottle held nearly upright with tiny 3-finger overhand pinch would slip!
                if hand_orient == "overhand" and mode_name == "cyl_precision_3finger" and obj_z_w.z > 0.72:
                    return False, f"heavy_slip_risk:{obj_z_w.z:.2f}"

    other = "L" if side == "R" else "R"
    _corners, sample_pts = _bbox_sample_points_world(obj)
    capsules = [
        ("spine05", "spine01", 0.155),
        ("spine01", "head", 0.145),
        ("upperleg01.L", "lowerleg01.L", 0.105),
        ("upperleg01.R", "lowerleg01.R", 0.105),
        (f"upperarm01.{other}", f"lowerarm01.{other}", 0.085),
        (f"lowerarm01.{other}", f"wrist.{other}", 0.075),
    ]
    segs = []
    for b0, b1, rad in capsules:
        pb0 = rig.pose.bones.get(b0)
        pb1 = rig.pose.bones.get(b1)
        if pb0 is not None and pb1 is not None:
            segs.append((rig.matrix_world @ pb0.head, rig.matrix_world @ pb1.tail, rad, f"{b0}-{b1}"))
    for pt in sample_pts:
        for a, b, rad, nm in segs:
            if _point_to_seg_dist(pt, a, b) < rad:
                return False, f"self_clip:{nm}"

    # CRITICAL anti-deformation guard: verify REACHING ARM (upperarm mid, elbow & forearm) stays clear of torso, neck, hips & thighs!
    arm_pts = []
    for bn in (f"upperarm02.{side}", f"lowerarm01.{side}", f"lowerarm02.{side}", f"wrist.{side}"):
        pb = rig.pose.bones.get(bn)
        if pb is not None:
            arm_pts.append((bn, rig.matrix_world @ pb.head))
            if bn == f"lowerarm01.{side}":
                arm_pts.append((bn + "_mid", rig.matrix_world @ ((pb.head + pb.tail) * 0.5)))
    for anm, apt in arm_pts:
        for a, b, rad, nm in segs:
            # Slightly tighter radius (0.88x) for arm bone centerline against torso/leg capsules
            if _point_to_seg_dist(apt, a, b) < rad * 0.88:
                return False, f"arm_self_clip:{anm}->{nm}"
    # Prevent tall customer's head from sitting directly in front of the held product along the camera ray!
    if main_cam is not None and obj is not None:
        pb_h = rig.pose.bones.get("head")
        if pb_h is not None:
            cam_p = main_cam.matrix_world.translation
            obj_c = obj.matrix_world @ Vector((0.0, 0.0, 0.0))
            head_c = rig.matrix_world @ ((pb_h.head + pb_h.tail) * 0.5)
            # If head is closer to camera than object AND within 0.16m of the camera->object ray, reject!
            if (head_c - cam_p).length < (obj_c - cam_p).length and _point_to_seg_dist(head_c, cam_p, obj_c) < 0.16:
                return False, "head_blocks_product"
    return True, "ok"


def aim_head_toward_point(rig, target_world, rng=None):
    """Gently turn neck01 & head toward the held product while keeping natural upright cervical posture
    (NEVER stacks 35 deg neck flexion on top of spine bend -> zero turtle-neck / chin-jutting!)."""
    pb_n = rig.pose.bones.get("neck01")
    pb_h = rig.pose.bones.get("head")
    if pb_n is None:
        return
    bpy.context.view_layer.update()
    head_pos = rig.matrix_world @ (pb_h.head if pb_h else pb_n.tail)
    R_rig = rig.matrix_world.to_3x3().normalized()
    v_loc = R_rig.transposed() @ (Vector(target_world) - head_pos)
    if v_loc.length < 0.05:
        return
    # Rig local forward is -Y, right is -X, up is +Z
    fwd = max(0.05, -v_loc.y)
    yaw_deg = math.degrees(math.atan2(v_loc.x, fwd)) * 0.45
    # Measure existing head forward tilt from spine flexion so we NEVER over-flex into turtle-neck!
    cur_head_up = (rig.matrix_world.to_3x3().normalized() @ pb_h.matrix.to_3x3() @ Vector((0, 1, 0))).normalized() if pb_h else Vector((0, 0, 1))
    cur_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, cur_head_up.z))))
    des_pitch = math.degrees(math.atan2(-v_loc.z, math.hypot(v_loc.x, fwd))) * 0.35
    if rng is not None:
        yaw_deg += rng.uniform(-6.0, 6.0)
        des_pitch += rng.uniform(-3.0, 3.0)
    yaw_deg = max(-18.0, min(18.0, yaw_deg))
    # Target total head-forward pitch in comfortable human range [10, 20] deg (natural downward gaze, zero jutting chin!)
    add_pitch = max(0.0, min(14.0, max(10.0, min(20.0, des_pitch)) - cur_tilt_deg))
    for bn, frac in (("neck01", 0.45), ("head", 0.55)):
        pb = rig.pose.bones.get(bn)
        if pb is not None:
            dq = Euler((math.radians(add_pitch * frac), math.radians(yaw_deg * frac), 0.0), "XYZ").to_quaternion()
            pb.rotation_quaternion = (pb.rotation_quaternion @ dq).normalized()
    bpy.context.view_layer.update()


def randomize_hdri(rng, strength_mult=1.0):
    """Randomly pick a CC0 indoor HDRI + Z-rotation + exposure strength (scaled by day/night/backlit mode)."""
    if not HDRI_FILES:
        return {}
    hp = rng.choice(HDRI_FILES)
    rot_deg = rng.uniform(0.0, 360.0)
    # Balanced ambient HDRI fill (0.40..0.72) so dark floors stay readable while directional cooler LEDs carve sharp finger shadows!
    strength = rng.uniform(0.40, 0.72) * float(strength_mult)
    if sc.world is None:
        sc.world = bpy.data.worlds.new("World")
    w = sc.world
    w.use_nodes = True
    nt = w.node_tree
    mp = nt.nodes.get("HDRI_Mapping")
    env = nt.nodes.get("HDRI_EnvTex")
    bg = nt.nodes.get("HDRI_Background")
    if not (mp and env and bg):
        nt.nodes.clear()
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping"); mp.name = "HDRI_Mapping"
        env = nt.nodes.new("ShaderNodeTexEnvironment"); env.name = "HDRI_EnvTex"
        bg = nt.nodes.new("ShaderNodeBackground"); bg.name = "HDRI_Background"
        out = nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    env.image = bpy.data.images.load(hp, check_existing=True)
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rot_deg))
    bg.inputs["Strength"].default_value = strength
    return {"hdri": os.path.basename(hp), "rot_z_deg": round(rot_deg, 1), "strength": round(strength, 2)}


def _eevee_engine_id():
    items = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    return "BLENDER_EEVEE" if "BLENDER_EEVEE" in items else "BLENDER_EEVEE_NEXT"


def render_depth_16bit(path):
    """Render 16-bit ControlNet-ready inverse depth PNG (hiding transparent glass panes so hand/shelf depth is crisp)."""
    vl = bpy.context.view_layer
    prev_override = vl.material_override
    prev_glass = {nm: bpy.data.objects[nm].hide_render for nm in GLASS_NAMES if nm in bpy.data.objects}
    for nm in prev_glass:
        bpy.data.objects[nm].hide_render = True
    # Pure black world background (depth = far = 0)
    prev_bg_str = None
    if sc.world and sc.world.use_nodes:
        bg = sc.world.node_tree.nodes.get("HDRI_Background") or next((n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg:
            prev_bg_str = bg.inputs["Strength"].default_value
            bg.inputs["Strength"].default_value = 0.0
    vl.material_override = DEPTH_MAT
    if ENGINE == "CYCLES":
        sc.render.engine = "CYCLES"
        sc.cycles.samples = 1
        sc.cycles.use_adaptive_sampling = False
        sc.cycles.use_denoising = False
        sc.cycles.max_bounces = 0
        sc.cycles.diffuse_bounces = 0
        sc.cycles.glossy_bounces = 0
        sc.cycles.transmission_bounces = 0
        sc.cycles.transparent_max_bounces = 0
    else:
        sc.render.engine = _eevee_engine_id()
        sc.eevee.taa_render_samples = 1
    sc.render.film_transparent = False
    sc.render.dither_intensity = 0.0
    sc.view_settings.view_transform = "Raw"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "BW"
    sc.render.image_settings.color_depth = "16"
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    vl.material_override = prev_override
    for nm, hv in prev_glass.items():
        bpy.data.objects[nm].hide_render = hv
    if prev_bg_str is not None and sc.world and sc.world.use_nodes:
        bg = sc.world.node_tree.nodes.get("HDRI_Background") or next((n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg:
            bg.inputs["Strength"].default_value = prev_bg_str


def render_rgb(path, motion_blur_shutter=0.0):
    if ENGINE == "CYCLES":
        sc.render.engine = "CYCLES"
        sc.cycles.samples = SAMPLES
        sc.cycles.use_adaptive_sampling = True
        sc.cycles.adaptive_threshold = ADAPTIVE_THRESHOLD
        sc.cycles.use_denoising = True
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
        if hasattr(sc.cycles, "denoising_input_passes"):
            sc.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        if hasattr(sc.cycles, "denoising_prefilter"):
            sc.cycles.denoising_prefilter = "ACCURATE"
        sc.cycles.max_bounces = 8
        sc.cycles.diffuse_bounces = 4
        sc.cycles.glossy_bounces = 4
        sc.cycles.transmission_bounces = 8
        sc.cycles.transparent_max_bounces = 8
        sc.cycles.sample_clamp_indirect = 10.0
        sc.render.use_motion_blur = (motion_blur_shutter > 1e-4)
        if sc.render.use_motion_blur:
            sc.render.motion_blur_shutter = float(motion_blur_shutter)
    else:
        sc.render.engine = _eevee_engine_id()
        sc.eevee.taa_render_samples = SAMPLES
        sc.render.use_motion_blur = False
    sc.render.filepath = path
    sc.render.film_transparent = S["film_transparent"]
    sc.render.dither_intensity = S["dither"]
    sc.view_settings.view_transform = S["vt"]
    sc.view_settings.look = S["look"]
    sc.view_settings.exposure = S["exposure"]
    sc.view_settings.gamma = S["gamma"]
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    sc.render.use_compositing = bool(CCTV_COMP_READY)
    bpy.ops.render.render(write_still=True)
    sc.render.use_compositing = False
    sc.render.use_motion_blur = False


def render_workbench_mask(path, visible_obj_names, include_occluders=True):
    """Render crisp flat object-ID mask with zero AA & Raw color transform (~0.25s).

    When include_occluders=True, opaque cabinet bezels & shelf bars stay visible with ID=0
    (hiding only transparent glass panes) so occluded shelf products never bleed through walls!
    """
    sc.render.engine = "BLENDER_WORKBENCH"
    sh = sc.display.shading
    sh.light = "FLAT"
    sh.color_type = "OBJECT"
    sc.display.render_aa = "OFF"
    sc.render.film_transparent = True
    sc.render.dither_intensity = 0.0
    sc.view_settings.view_transform = "Raw"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "8"
    prev_hide = {o.name: o.hide_render for o in bpy.data.objects if o.type == "MESH"}
    for o in bpy.data.objects:
        if o.type == "MESH":
            if include_occluders:
                if o.name in targets:
                    o.hide_render = (o.name not in visible_obj_names)
                elif o.name in GLASS_NAMES:
                    o.hide_render = True
                else:
                    # Keep opaque cabinet/shelf occluders visible as ID=0; mark exterior Store_* box as STORE_BG_ID
                    o.hide_render = prev_hide[o.name]
                    if o.name.startswith("Store_"):
                        o.color = (STORE_BG_ID / 255.0, 0.0, 0.0, 1.0)
                    else:
                        o.color = (0.0, 0.0, 0.0, 1.0)
            else:
                o.hide_render = (o.name not in visible_obj_names)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.hide_render = prev_hide[o.name]


def randomize_shelf(rng, held_name=None):
    """Randomly drop 10-35% of non-held shelf items & slightly jitter positions/yaws."""
    hidden_shelf = []
    drop_lo, drop_hi = SHELF_DROPOUT_RANGE
    drop_rate = rng.uniform(drop_lo, drop_hi) if drop_hi > 0 else 0.0
    for o in products:
        o.matrix_world = base_mats[o.name].copy()
        o.hide_render = base_hide[o.name]
        if o.name == held_name:
            continue
        if drop_rate > 0 and rng.random() < drop_rate:
            o.hide_render = True
            hidden_shelf.append(o.name)
        else:
            if SHELF_POS_JITTER_M > 0 or SHELF_YAW_JITTER_DEG > 0:
                dx = rng.uniform(-SHELF_POS_JITTER_M, SHELF_POS_JITTER_M)
                dy = rng.uniform(-SHELF_POS_JITTER_M, SHELF_POS_JITTER_M)
                dyaw = math.radians(rng.uniform(-SHELF_YAW_JITTER_DEG, SHELF_YAW_JITTER_DEG))
                M = o.matrix_world.copy()
                # Rotate about world Z around object's current translation
                loc = M.translation.copy()
                R_yaw = Matrix.Rotation(dyaw, 4, "Z")
                M_rel = Matrix.Translation(-loc) @ M
                o.matrix_world = Matrix.Translation(loc + Vector((dx, dy, 0.0))) @ R_yaw @ M_rel
    return hidden_shelf


def randomize_lights(rng):
    """Randomize cabinet LED strips (cool 5200K-6600K) & fill light intensity."""
    rec = {}
    if not LIGHT_RAND_ENABLED:
        return rec
    kelvin = rng.uniform(5200.0, 6600.0)
    tint = C.kelvin_to_rgb(kelvin)
    global_scale = rng.uniform(0.78, 1.28)
    for o in lights:
        e0, c0 = base_lights[o.name]
        e_new = e0 * global_scale * rng.uniform(0.90, 1.10)
        o.data.energy = e_new
        # Blend original color with Kelvin tint
        o.data.color = (
            c0[0] * (0.35 + 0.65 * tint[0]),
            c0[1] * (0.35 + 0.65 * tint[1]),
            c0[2] * (0.35 + 0.65 * tint[2]),
        )
        rec[o.name] = {"energy": round(e_new, 2)}
    rec["kelvin"] = round(kelvin, 0)
    return rec


def randomize_camera(rng):
    """Align camera to real train_split1/ top-bezel wide-angle CCTV mount (zero blocking top slab) + mount jitter."""
    if not main_cam:
        return {}
    if REAL_CCTV_CAM:
        # Tucked cleanly below 冷藏柜内部顶部板 (Z=1.56) at natural distortion-free 13.0-14.2mm CCTV lens (NO funhouse 10mm stretch!)
        loc = Vector((
            0.34 + rng.uniform(-0.025, 0.020),
            -0.412 + rng.uniform(-0.008, 0.008),
            1.545 + rng.uniform(-0.005, 0.005),
        ))
        rx_deg = rng.uniform(4.5, 9.5)
        ry_deg = rng.uniform(-9.5, -5.5)
        rz_deg = rng.uniform(171.0, 177.0)
        rot_m = Euler((math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)), "XYZ").to_matrix().to_4x4()
        inverted = (rng.random() < INVERT_CAM_PROB)
        if inverted:
            # Pure 180-deg optical-axis rotation (det=+1, NEVER mirrors text!): shelf TOP, customer BOTTOM (train_split1!)
            rot_m = rot_m @ Matrix.Rotation(math.pi, 4, "Z")
        main_cam.matrix_world = Matrix.Translation(loc) @ rot_m
        lens_mm = rng.uniform(13.0, 14.2)  # natural ~102-108 deg CCTV FOV -> zero giant-shoulder/toothpick-leg warping!
        main_cam.data.lens = lens_mm
        bpy.context.view_layer.update()
        return {
            "real_cctv_cam": True,
            "inverted_180": inverted,
            "lens_mm": round(lens_mm, 2),
            "loc": [round(x, 4) for x in loc],
            "rot_deg": [round(rx_deg, 2), round(ry_deg, 2), round(rz_deg, 2)],
        }
    if CAM_JITTER_DEG <= 0 and CAM_JITTER_M <= 0:
        return {}
    dt = Vector((
        rng.uniform(-CAM_JITTER_M, CAM_JITTER_M),
        rng.uniform(-CAM_JITTER_M, CAM_JITTER_M),
        rng.uniform(-CAM_JITTER_M, CAM_JITTER_M),
    ))
    dr = Euler((
        math.radians(rng.uniform(-CAM_JITTER_DEG, CAM_JITTER_DEG)),
        math.radians(rng.uniform(-CAM_JITTER_DEG, CAM_JITTER_DEG)),
        math.radians(rng.uniform(-CAM_JITTER_DEG, CAM_JITTER_DEG)),
    ), "XYZ").to_matrix().to_4x4()
    main_cam.matrix_world = base_cam_mat @ Matrix.Translation(dt) @ dr
    return {"dt_m": [round(x, 4) for x in dt], "rot_deg": [round(math.degrees(x), 2) for x in dr.to_euler()]}


# Physical real-world mass table (kg) for all 18 vending SKUs -> drives gravity torque, CoM pendulum droop,
# wrist/elbow/clavicle load-bearing sag, reach-envelope shortening & inward clamping pressure!
SKU_MASS_KG = {
    "冰红茶": 1.05,        # 1L rectangular jug
    "中沃体质能量": 0.65,   # 600ml thick PET energy bottle
    "百岁山": 0.60,        # 570ml mineral water
    "外星人电解质": 0.56,   # 500ml PET bottle
    "可口可乐": 0.55,       # 500ml PET cola
    "茶π": 0.55,           # 500ml PET tea
    "水溶C100": 0.50,      # 445ml PET juice
    "银鹭八宝粥": 0.42,     # 360g canned porridge
    "CoCo罐": 0.36,        # 330ml beverage can
    "王老吉": 0.27,        # 250ml Tetra Pak
    "酸酸乳原味": 0.27,     # 250ml Tetra Pak
    "酸酸乳草莓": 0.27,
    "酸酸乳蓝莓": 0.27,
    "东鹏特饮": 0.26,       # 250ml gold can
    "康师傅桶面": 0.14,     # bulky dry cup noodle
    "奥利奥原味": 0.12,     # light biscuit box
    "奥利奥草莓": 0.12,
    "魔法士": 0.06,         # light air-filled snack pouch
}


def _sku_mass_kg(sku):
    return float(SKU_MASS_KG.get(sku, 0.35))


def _sku_packaging_group(sku):
    if sku in ("康师傅桶面",):
        return "bucket"
    if sku in ("魔法士",):
        return "pouch"
    if sku in ("王老吉", "酸酸乳原味", "酸酸乳草莓", "酸酸乳蓝莓", "奥利奥原味", "奥利奥草莓"):
        return "box"
    if sku in ("银鹭八宝粥", "CoCo罐", "东鹏特饮"):
        return "can"
    return "bottle"


# Real-CCTV data-driven grasp taxonomy calibrated directly against pose/ (30 real clips) & 3000sku_seg/train_split15/ (2,680 real clips):
#   - Cartons (王老吉/酸酸乳): ~70% mid/side-wall hold (box_side_wrap/box_diagonal_carry) + ~30% top-end pinch (box_end_pinch, ts15_carton #2/#7)
#   - Cans (东鹏/CoCo/八宝粥): ~85% mid-cylinder wrap (cyl_side_wrap, pose_can #0..#3) + ~15% 3-finger pinch (0% top-lid claw!)
#   - 500-600ml Bottles       : ~65% mid-body wrap/cradle + ~35% side_hold shoulder hang (pose_bottle #0..#21)
#   - 1L Jug (冰红茶)          : ~55% side_hold shoulder hang + ~45% underhand cradle (ts15_jug_1L #0..#11)
#   - Pouches (魔法士)         : ~65% side/face grip + ~35% top-edge flat pinch (ts15_pouch #2/#6/#11)
#   - Cup Noodles (康师傅桶面)  : 100% side/underhand body hug + two-handed support (pose/1000153993)
MODE_VALID_ORIENTS = {
    # True opposing-clamp oblique overhand, tight side-hold & optional underhand modes
    "bottle_underhand_cradle":   ["underhand"],
    "bottle_upper_shoulder_pull": ["overhand", "side_hold"],
    "large_bottle_shoulder":     ["overhand", "side_hold"],
    "pouch_thumb_face_grab":     ["side_hold", "underhand"],
    "pouch_side_hold":           ["overhand", "side_hold"],
    "pouch_flat_pinch":          ["overhand"],
    "bucket_full_body_hug":      ["overhand", "side_hold", "underhand"],
    "box_diagonal_carry":        ["overhand", "side_hold", "underhand"],
    "box_side_wrap":             ["overhand", "side_hold", "underhand"],
    "box_end_pinch":             ["overhand", "side_hold"],
    "long_box_wrap":             ["overhand", "side_hold", "underhand"],
    "cyl_side_wrap":             ["overhand", "side_hold", "underhand"],
    "cyl_precision_3finger":     ["overhand", "side_hold", "underhand"],
    "bottle_horiz_mid":          ["overhand", "underhand"],
}

DEDICATED_UNDERHAND_MODES = {"bottle_underhand_cradle", "pouch_thumb_face_grab", "box_diagonal_carry", "bucket_full_body_hug"}


def pick_grasp_mode_and_orient(sku, sku_entry, rng, forced_orient=None, retry=False):
    """Real-CCTV data-driven grasp sampler calibrated to pose/ & train_split15/ customer statistics."""
    if "modes" not in sku_entry:
        return sku_entry.get("archetype", "cyl_wrap"), sku_entry, "side_hold", sku_entry["instances"]

    pkg = _sku_packaging_group(sku)
    avail = set(m for m in sku_entry["modes"].keys() if m in MODE_VALID_ORIENTS)

    if retry:
        verified = {m for m in avail if sku_entry["modes"][m].get("dq_audit", {}).get("reason") == "ok"}
        if forced_orient:
            verified = {m for m in verified if forced_orient in MODE_VALID_ORIENTS[m]}
        if verified:
            avail = verified
    if not avail:
        raise ValueError(f"No supported grasp mode for {sku}")

    def _pick_weighted(pairs):
        valid = [(m, o, w) for (m, o, w) in pairs if m in avail and (forced_orient is None or o == forced_orient)]
        if not valid:
            valid = [(m, o, w) for (m, o, w) in pairs if m in avail]
        if not valid:
            m0 = sorted(avail)[0]
            return m0, MODE_VALID_ORIENTS[m0][0]
        ms = [(m, o) for (m, o, _) in valid]
        ws = [w for (_, _, w) in valid]
        return rng.choices(ms, weights=ws, k=1)[0]

    if pkg == "can":
        # Real CCTV pose/#04,#06,#08,#10: predominantly oblique overhand & firm side_hold mid-cylinder wrap (no limp waiter-tray underhand!)
        if sku == "东鹏特饮":
            pairs = [
                ("cyl_side_wrap", "overhand", 0.38),
                ("cyl_side_wrap", "side_hold", 0.27),
                ("cyl_precision_3finger", "overhand", 0.20),
                ("cyl_precision_3finger", "side_hold", 0.15),
            ]
        else:
            pairs = [
                ("cyl_side_wrap", "overhand", 0.52),
                ("cyl_side_wrap", "side_hold", 0.33),
                ("cyl_precision_3finger", "overhand", 0.09),
                ("cyl_precision_3finger", "side_hold", 0.06),
            ]
    elif sku in ("王老吉", "酸酸乳原味", "酸酸乳草莓", "酸酸乳蓝莓"):
        # Real CCTV pose/#14 & ts15_carton: tight overhand & firm side wrap (eliminate limp palm-up underhand!)
        pairs = [
            ("box_side_wrap", "overhand", 0.36),
            ("box_side_wrap", "side_hold", 0.22),
            ("box_diagonal_carry", "overhand", 0.22),
            ("box_diagonal_carry", "side_hold", 0.10),
            ("box_end_pinch", "overhand", 0.10),
        ]
    elif sku in ("奥利奥原味", "奥利奥草莓"):
        # Real biscuit boxes: firm overhand & side middle wrap
        pairs = [
            ("long_box_wrap", "overhand", 0.44),
            ("long_box_wrap", "side_hold", 0.28),
            ("box_diagonal_carry", "overhand", 0.18),
            ("box_diagonal_carry", "side_hold", 0.10),
        ]
    elif pkg == "bucket":
        # Real cup noodle: firm overhand / side-hold curved body hug
        pairs = [
            ("bucket_full_body_hug", "overhand", 0.65),
            ("bucket_full_body_hug", "side_hold", 0.35),
        ]
    elif pkg == "pouch":
        # Calibrated 1:1 on real occluded_overlap_bag_seg photos:
        #   - pouch_flat_pinch (overhand)       : 4 fingers flat across top wide face, thumb opposing underneath (#02,#06,#07,#10,#13,#17)
        #   - pouch_thumb_face_grab (side_hold) : thumb clearly on top wide face, 4 fingers supporting underside (#04,#05,#08,#11,#12,#14,#19)
        #   - pouch_side_hold (overhand/side)   : 3-finger upper-edge/corner opposing pinch (#00,#03,#09,#15,#16)
        pairs = [
            ("pouch_flat_pinch", "overhand", 0.38),
            ("pouch_thumb_face_grab", "side_hold", 0.34),
            ("pouch_side_hold", "overhand", 0.16),
            ("pouch_side_hold", "side_hold", 0.12),
        ]
    elif sku == "冰红茶":
        # Real 1L jugs: 100% natural single-hand overhand & side_hold shoulder wrap (no two-hand cradling, no limp underhand!)
        pairs = [
            ("large_bottle_shoulder", "overhand", 0.42),
            ("large_bottle_shoulder", "side_hold", 0.26),
            ("bottle_upper_shoulder_pull", "overhand", 0.22),
            ("bottle_upper_shoulder_pull", "side_hold", 0.10),
        ]
    else:
        # Real 500-600ml bottles (pose/#01,#07,#27): dominant oblique overhand wrap + tight side_hold
        pairs = [
            ("bottle_horiz_mid", "overhand", 0.26),
            ("cyl_side_wrap", "overhand", 0.26),
            ("bottle_upper_shoulder_pull", "overhand", 0.18),
            ("bottle_upper_shoulder_pull", "side_hold", 0.16),
            ("cyl_side_wrap", "side_hold", 0.14),
        ]

    mode_name, hand_orient = _pick_weighted(pairs)
    return mode_name, sku_entry["modes"][mode_name], hand_orient, sku_entry["instances"]


def _door_safe_max_x(y_val, door_angle_deg=90.0):
    """Compute exact max safe world X inside the open right doorway given the hinged right glass door
    (hinge at X=+0.57, Y=-0.39) and right cabinet wall (X=+0.57) -> eliminates door/wall collisions!"""
    wall_cap = 0.46  # 11cm inside right cabinet side wall (X=+0.57)
    if y_val >= -0.39:
        return wall_cap
    dy_out = -0.39 - float(y_val)
    ang = max(45.0, min(135.0, float(door_angle_deg)))
    if ang >= 90.0:
        # Door opens outward (+X): doorway widens slightly outside Y=-0.39
        x_door = 0.57 + dy_out * math.tan(math.radians(ang - 90.0))
        return min(0.56, x_door - 0.14)
    # Door angled inward (< 90 deg): door leaf sweeps into doorway (-X)
    x_door = 0.57 - dy_out / max(0.25, math.tan(math.radians(ang)))
    return min(wall_cap, x_door - 0.14)


def sample_ik_wrist_target(rng, attempt=0, stance_name="", sku="", rig_ref=None, side="R", hand_orient="overhand", spatial_zone=None, door_angle_deg=90.0):
    """Sample wrist target across ALL 5 real-world CCTV spatial zones, strictly inside door clearance
    and modulated by SKU physical mass (heavier items bend elbow more & carry slightly lower/closer to body!)."""
    pkg = _sku_packaging_group(sku) if sku else "bottle"
    mass_kg = _sku_mass_kg(sku) if sku else 0.30
    w_load = max(0.0, min(1.0, (mass_kg - 0.15) / 0.90))
    # Rich natural wrist roll/flexion/ulnar variation (breaks stiff repetitive bottle/box tilt!)
    if hand_orient == "underhand":
        ang_lim = {
            "bottle": ((-22.0, 22.0), (-14.0, 18.0), 12.0),
            "can":    ((-18.0, 18.0), (-12.0, 14.0),  9.0),
            "box":    ((-18.0, 18.0), (-12.0, 14.0),  9.0),
            "bucket": ((-14.0, 14.0), (-10.0, 12.0),  8.0),
            "pouch":  ((-18.0, 18.0), (-12.0, 14.0),  9.0),
        }[pkg]
    elif hand_orient == "side_hold":
        ang_lim = {
            "bottle": ((-22.0, 22.0), (-16.0, 18.0), 12.0),
            "can":    ((-18.0, 18.0), (-14.0, 16.0),  9.0),
            "box":    ((-18.0, 18.0), (-14.0, 16.0),  9.0),
            "bucket": ((-14.0, 14.0), (-10.0, 12.0),  8.0),
            "pouch":  ((-18.0, 18.0), (-14.0, 16.0),  9.0),
        }[pkg]
    else:
        ang_lim = {
            "bottle": ((-26.0, 22.0), (-18.0, 20.0), 14.0),
            "can":    ((-22.0, 18.0), (-16.0, 18.0), 11.0),
            "box":    ((-22.0, 18.0), (-16.0, 16.0), 11.0),
            "bucket": ((-16.0, 14.0), (-12.0, 14.0),  8.0),
            "pouch":  ((-22.0, 18.0), (-16.0, 16.0), 11.0),
        }[pkg]
    (r_lo, r_hi), (e_lo, e_hi), u_lim = ang_lim

    if rig_ref is not None and rig_ref.pose.bones.get(f"upperarm01.{side}") is not None:
        pb_ua = rig_ref.pose.bones[f"upperarm01.{side}"]
        pb_la = rig_ref.pose.bones[f"lowerarm01.{side}"]
        pb_wr = rig_ref.pose.bones[f"wrist.{side}"]
        S_w = rig_ref.matrix_world @ pb_ua.head
        E_w0 = rig_ref.matrix_world @ pb_la.head
        W_w0 = rig_ref.matrix_world @ pb_wr.head
        arm_len = (E_w0 - S_w).length + (W_w0 - E_w0).length  # ~0.52m female, ~0.62m male

        R_rig = rig_ref.matrix_world.to_3x3().normalized()
        fwd_w = (R_rig @ Vector((0.0, -1.0, 0.0))).normalized()
        right_w = (R_rig @ Vector((-1.0, 0.0, 0.0))).normalized()
        up_w = Vector((0.0, 0.0, 1.0))
        lat_sign = 1.0 if side == "R" else -1.0

        if attempt >= MAX_IK_RETRIES - 8:
            # Safe centered relaxed reach with guaranteed ~45-65 deg bent elbow strictly clear of door & shelves
            d_fwd = rng.uniform(0.56, 0.74) * arm_len
            d_lat = rng.uniform(-0.14, 0.14) * arm_len * lat_sign
            d_up = rng.uniform(-0.30, -0.06) * arm_len
            offset = fwd_w * d_fwd + right_w * d_lat + up_w * d_up
            roll_d = rng.uniform(-10.0, 8.0)
            ext_d = rng.uniform(-6.0, 6.0)
            uln_d = rng.uniform(-5.0, 5.0)
            target = S_w + offset
            target.y = max(-0.84, min(-0.46, target.y))
        else:
            zone = spatial_zone
            if zone is None:
                if stance_name == "close_closeup_pull":
                    zone = rng.choices(["lens_closeup", "shelf_reach_in"], weights=[0.65, 0.35], k=1)[0]
                elif stance_name == "low_shelf_bend":
                    zone = rng.choices(["low_pullout", "shelf_reach_in"], weights=[0.70, 0.30], k=1)[0]
                else:
                    zone = rng.choices(
                        ["shelf_reach_in", "lens_closeup", "mid_doorway_right", "mid_doorway_left", "low_pullout"],
                        weights=[0.28, 0.18, 0.22, 0.16, 0.16],
                        k=1,
                    )[0]

            # Sample world-space target directly inside each real-world CCTV zone (shelf lip sits at Y=-0.35!)
            y_front_min = min(-0.44, float(S_w.y) + 0.26)
            if zone == "shelf_reach_in":
                # Right at the open white wire shelf lip (Y=-0.46..-0.36 -> image upper half v=0.52..0.78, ZERO wire clip!)
                ty = rng.uniform(max(-0.46, y_front_min), -0.36)
                x_hi = max(0.12, _door_safe_max_x(ty, door_angle_deg))
                tx = rng.uniform(0.06, x_hi)
                tz = rng.uniform(0.86, 1.18)
            elif zone == "lens_closeup":
                # Close natural pass beneath top camera lens (capped at Z<=1.17m so >=37cm below 1.545m lens: zero giant small-item foreshortening!)
                ty = rng.uniform(max(-0.54, y_front_min), -0.38)
                x_hi = max(0.12, _door_safe_max_x(ty, door_angle_deg))
                tx = rng.uniform(0.04, x_hi)
                tz = rng.uniform(1.00, 1.17)
            elif zone == "mid_doorway_right":
                # Center-right & right half near open glass door (u=0.52..0.84!)
                ty = rng.uniform(max(-0.72, y_front_min), -0.40)
                x_hi = max(0.24, _door_safe_max_x(ty, door_angle_deg))
                tx = rng.uniform(min(0.20, x_hi - 0.08), x_hi)
                tz = rng.uniform(0.84, 1.18)
            elif zone == "low_pullout":
                # Lower shelf / waist pull-out across full doorway width
                ty = rng.uniform(max(-0.76, y_front_min), -0.42)
                x_hi = max(0.12, _door_safe_max_x(ty, door_angle_deg))
                tx = rng.uniform(-0.14, x_hi)
                tz = rng.uniform(0.74, 0.98)
            else:  # mid_doorway_left
                ty = rng.uniform(max(-0.74, y_front_min), -0.42)
                tx = rng.uniform(-0.18, 0.22)
                tz = rng.uniform(0.84, 1.18)

            target = Vector((tx, ty, tz))
            offset = target - S_w
            # Enforce ergonomic shoulder reach cone BEFORE radial clamp so arm NEVER crosses chest OR wings sideways!
            # Heavier items (e.g. 1L 冰红茶, 600ml bottles) naturally stay closer to torso & slightly lower under gravity!
            o_fwd = max(0.22, offset.dot(fwd_w))
            o_out = max(-0.08, min(0.11 - 0.02 * w_load, offset.dot(right_w) * lat_sign))
            o_up = max(-0.34, min(0.13 - 0.07 * w_load, offset.z))
            offset = fwd_w * o_fwd + right_w * (o_out * lat_sign) + up_w * o_up
            # Clamp radial distance to relaxed human arm bend envelope (shorter lever arm for heavy loads!)
            r_dist = offset.length
            r_min = (0.56 - 0.03 * w_load) * arm_len
            r_max = (0.82 - 0.09 * w_load) * arm_len
            if r_dist > r_max:
                offset *= (r_max / r_dist)
            elif r_dist < r_min and r_dist > 1e-4:
                offset *= (r_min / r_dist)
            target = S_w + offset

            roll_d = rng.uniform(r_lo, r_hi)
            ext_d = rng.uniform(e_lo, e_hi)
            uln_d = rng.uniform(-u_lim, u_lim)

        # Enforce exact door-plane & shelf-lip bounds so right wall / wire bars NEVER cause fallback loops!
        y_max_safe = -0.42 if pkg in ("bucket",) else -0.35
        target.y = max(-0.86, min(y_max_safe, target.y))
        x_max_safe = _door_safe_max_x(target.y, door_angle_deg)
        target.x = max(-0.22, min(x_max_safe, target.x))
        target.z = max(0.72, min(1.22, target.z))
        return target, roll_d, ext_d, uln_d

    # Fallback to baseline box
    target = WRIST_BASE_POS + Vector((rng.uniform(-0.08, 0.08), rng.uniform(-0.06, 0.06), rng.uniform(-0.14, 0.14)))
    return target, rng.uniform(-15.0, 10.0), rng.uniform(-10.0, 10.0), rng.uniform(-6.0, 6.0)


def realign_stance(rig, side, sku, stance, rng):
    """Align the reaching shoulder with the open bay, then clear the lens."""
    yaw = rng.uniform(12, 32) if side == "R" else rng.uniform(-30, -8)
    rig.rotation_euler.z = RIG_BASE_ROT.z + math.radians(yaw)
    bpy.context.view_layer.update()
    shoulder = rig.matrix_world @ rig.pose.bones[f"upperarm01.{side}"].head
    forward = rig.matrix_world.to_3x3().normalized() @ Vector((0, -1, 0))
    # Make room for both ends of a long product in the overhead camera.
    extent = max((max(g.get("dims_m", [0])) for g in SKUS_GRIPS[sku].get("modes", {}).values()), default=0)
    margin = min(0.10, extent / 2)
    wrist_x = rng.uniform(0.02 + margin, 0.40 - margin)
    desired = Vector((wrist_x, rng.uniform(-0.74, -0.59), shoulder.z))
    rig.location += desired - shoulder - forward * 0.38
    bpy.context.view_layer.update()
    if main_cam:
        for point, radius in (("head", 0.57), ("tail", 0.59)):
            head = rig.matrix_world @ getattr(rig.pose.bones["head"], point)
            delta = head - main_cam.matrix_world.translation
            distance_y = math.sqrt(max(0, radius**2 - delta.x**2 - delta.z**2))
            rig.location.y -= max(0, delta.y + distance_y)
            bpy.context.view_layer.update()
    stance.update(dx_m=round(rig.location.x - RIG_BASE_LOC.x, 3),
                  dy_m=round(rig.location.y - RIG_BASE_LOC.y, 3), dyaw_deg=round(yaw, 2))


def validate_reach(obj, wt, actual, side, sku, mode, orientation):
    ok, reason = check_held_pose_clear(obj, main_cam)
    if ok:
        ok, reason = check_hand_clear(rig, clearance_m=0.012, side=side)
    if ok:
        ok, reason = check_body_self_clear(rig, obj, wt, actual, side=side, sku=sku,
                                           mode_name=mode, hand_orient=orientation)
    return ok, reason


def try_apply_two_handed_assist(rig, obj, primary_side, rng, primary_fit):
    """Real CCTV #12,#14,#18: Bring the secondary hand cleanly onto the opposite/lower side of the held item
    for natural two-handed support (bottles, boxes, snack pouches, cup noodles), with strict zero-clipping guards!
    Atomically reverts secondary arm bones if unreachable or colliding."""
    other = "L" if primary_side == "R" else "R"
    arm_bones = [
        f"clavicle.{other}", f"shoulder01.{other}",
        f"upperarm01.{other}", f"upperarm02.{other}",
        f"lowerarm01.{other}", f"lowerarm02.{other}", f"wrist.{other}",
    ] + [f"metacarpal{m}.{other}" for m in (1, 2, 3, 4)] + [f"finger{fi}-{j}.{other}" for fi in (1, 2, 3, 4, 5) for j in (1, 2, 3)]

    support = GC.ContactFit(rig, bm, obj, other, primary_fit.surface, [])
    saved_q = {}
    for bn in arm_bones:
        pb = rig.pose.bones.get(bn)
        if pb is not None:
            pb.rotation_mode = "QUATERNION"
            saved_q[bn] = pb.rotation_quaternion.copy()

    def _revert():
        for bn, q in saved_q.items():
            rig.pose.bones[bn].rotation_quaternion = q
        bpy.context.view_layer.update()

    ua_pb = rig.pose.bones.get(f"upperarm01.{other}")
    la_pb = rig.pose.bones.get(f"lowerarm01.{other}")
    wr_pb = rig.pose.bones.get(f"wrist.{other}")
    wr_pri = rig.pose.bones.get(f"wrist.{primary_side}")
    if not (ua_pb and la_pb and wr_pb and wr_pri):
        return False

    obj_bvh = _build_world_bvh(obj)
    if obj_bvh is None:
        return False

    corners, _ = _bbox_sample_points_world(obj)
    obj_c = sum(corners, Vector((0.0, 0.0, 0.0))) / float(len(corners))
    S_oth = rig.matrix_world @ ua_pb.head
    W_pri = rig.matrix_world @ wr_pri.head

    # Approach from secondary shoulder toward the opposite/lower side of the held object (away from primary wrist!)
    away_pri = (obj_c - W_pri)
    away_pri = away_pri.normalized() if away_pri.length > 1e-4 else Vector((0.0, 0.0, -1.0))
    from_sh = (S_oth - obj_c)
    from_sh = from_sh.normalized() if from_sh.length > 1e-4 else Vector((0.0, -1.0, 0.0))
    cradle_dir = (0.50 * away_pri + 0.50 * from_sh + Vector((0.0, 0.0, -0.35))).normalized()

    # Exact surface contact anchor on the opposite/lower surface of the product mesh
    probe_pt = obj_c + cradle_dir * 0.28
    p_surf, n_surf, _, _ = obj_bvh.find_nearest(probe_pt)
    if p_surf is None:
        return False
    if n_surf.dot(cradle_dir) < 0:
        n_surf = -n_surf
    n_surf = n_surf.normalized()

    # Soft natural supporting cradle curl on secondary hand
    sgn = 1.0 if other == "R" else -1.0
    for k, fi in enumerate((2, 3, 4, 5)):
        casc = 1.0 + 0.06 * k
        for j, deg in ((1, 24.0), (2, 30.0), (3, 16.0)):
            pb = rig.pose.bones.get(f"finger{fi}-{j}.{other}")
            if pb is not None:
                pb.rotation_quaternion = Euler((math.radians(deg * casc), 0.0, math.radians((4.0 - 2.5 * k) * sgn if j == 1 else 0.0)), "XYZ").to_quaternion()
    for j, (rx, ry, rz) in ((1, (20.0, -22.0 * sgn, -16.0 * sgn)), (2, (18.0, 0.0, 0.0)), (3, (12.0, 0.0, 0.0))):
        pb = rig.pose.bones.get(f"finger1-{j}.{other}")
        if pb is not None:
            pb.rotation_quaternion = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ").to_quaternion()

    # Try 2 natural supporting orientations (underhand cradle vs side_hold steady) with exact surface-slide search!
    orients_try = ["underhand", "side_hold"] if rng.random() < 0.65 else ["side_hold", "underhand"]
    roll_d = rng.uniform(-10.0, 10.0)
    ext_d = rng.uniform(-6.0, 8.0)
    uln_d = rng.uniform(-5.0, 5.0)
    sh_to_surf = (p_surf - S_oth)
    sh_to_surf = sh_to_surf.normalized() if sh_to_surf.length > 1e-4 else Vector((0.0, 1.0, 0.0))

    for ori_other in orients_try:
        # Place wrist ~7cm back toward shoulder from surface contact so fingertips/palm land RIGHT onto p_surf!
        for standoff in (0.012, 0.022, 0.032, 0.042, 0.054):
            wt_other = p_surf + n_surf * standoff - sh_to_surf * 0.068
            w_act = C.solve_arm_ik_to_wrist(
                rig, wt_other,
                forearm_roll_delta_deg=roll_d,
                wrist_ext_delta_deg=ext_d,
                wrist_ulnar_delta_deg=uln_d,
                side=other,
                hand_orient=ori_other,
            )
            bpy.context.view_layer.update()

            if (w_act - wt_other).length > 0.038:
                continue
            if (w_act - W_pri).length < 0.085:
                continue
            E_oth = rig.matrix_world @ la_pb.head
            v_up = (E_oth - S_oth).normalized()
            v_lo = (w_act - E_oth).normalized()
            el_deg = math.degrees(math.acos(max(-1.0, min(1.0, v_up.dot(v_lo)))))
            if el_deg < 24.0 or el_deg > 118.0:
                continue
            ok_cab, _ = check_hand_clear(rig, clearance_m=0.010, side=other)
            if not ok_cab:
                continue

            # Check ALL secondary phalanx tips & mid-joints: strictly outside mesh (> -1mm) AND >=2 tips near (<=2.4cm)!
            clip_found = False
            near_cnt = 0
            for fi in (1, 2, 3, 4, 5):
                for j_chk in (2, 3):
                    pb_f = rig.pose.bones.get(f"finger{fi}-{j_chk}.{other}")
                    if pb_f is None:
                        continue
                    pt = rig.matrix_world @ pb_f.tail
                    loc, nrm, _, dist = obj_bvh.find_nearest(pt)
                    if loc is not None:
                        if (pt - loc).dot(nrm) < -0.0015:
                            clip_found = True
                            break
                        if j_chk == 3 and dist <= 0.024:
                            near_cnt += 1
                if clip_found:
                    break
            if (not clip_found) and near_cnt >= 2:
                support.measure()
                # If secondary hand is close but slightly clipped or floating, conform its fingers
                # cleanly onto the held product surface (lock_object=True never shifts primary grasp!).
                if (support.gaps.min() < -GC.MAX_PENETRATION
                        or not any(support.gaps[pad].min(initial=math.inf) <= GC.MAX_PAD_GAP for pad in support.pads)):
                    saved_sec_f = [b.rotation_quaternion.copy() for b in support.bones]
                    near_digits = [i for i in (1, 2, 3, 4) if len(support.pads[i - 1]) and support.gaps[support.pads[i - 1]].min() < 24.0]
                    if len(near_digits) >= 2:
                        support.active = near_digits[:3]
                        support.solve(iterations=6, refine=False, lock_object=True)
                        support.measure()
                    if support.gaps.min() < -GC.MAX_PENETRATION or not any(support.gaps[pad].min(initial=math.inf) <= GC.MAX_PAD_GAP for pad in support.pads):
                        for b, qf in zip(support.bones, saved_sec_f):
                            b.rotation_quaternion = qf
                        bpy.context.view_layer.update()
                        continue
                if support.topology.collisions(support.points):
                    continue
                if not support.intersects(primary_fit) and check_body_clear_of_door(rig)[0]:
                    return True

    _revert()
    return False


def main():
    rng = random.Random(SEED)
    avail_skus = [s for s in C.ALL_SKUS if s in SKUS_GRIPS]
    only_skus = ARGS.get("skus", None)
    if only_skus:
        avail_skus = [s for s in only_skus if s in SKUS_GRIPS]

    # Decide which indices are empty-hand hard negatives
    n_empty = int(round(N * EMPTY_HAND_RATIO))
    if EMPTY_HAND_RATIO > 0 and N >= 5 and n_empty == 0:
        n_empty = 1
    empty_indices = set(rng.sample(range(N), min(n_empty, N)))

    n_pos = N - len(empty_indices)
    if n_pos and not avail_skus:
        raise ValueError("None of the requested SKUs has a grasp configuration")
    pos_skus = []
    while len(pos_skus) < n_pos:
        blk = list(avail_skus)
        rng.shuffle(blk)
        pos_skus.extend(blk)
    pos_skus = pos_skus[:n_pos]

    schedule = []
    pi = 0
    for idx in range(N):
        if idx in empty_indices:
            schedule.append(None)  # Empty-hand hard negative!
        else:
            schedule.append(pos_skus[pi])
            pi += 1

    # Stratify Left vs Right hand exactly to LEFT_HAND_RATIO (including N=1 multi-character shards!)
    forced_side = ARGS.get("force_grasp_side", None)
    if forced_side in ("L", "R"):
        side_schedule = [forced_side] * N
    elif N == 1:
        side_schedule = ["L" if rng.random() < LEFT_HAND_RATIO else "R"]
    else:
        n_left = int(round(N * LEFT_HAND_RATIO))
        if 0.0 < LEFT_HAND_RATIO < 1.0 and n_left == 0:
            n_left = 1
        n_left = max(0, min(N, n_left))
        side_schedule = ["L"] * n_left + ["R"] * (N - n_left)
        rng.shuffle(side_schedule)

    # Stratify spatial zones across the batch so EVERY batch covers top-shelf, lens close-up, left, right & low!
    zone_pool = ["shelf_reach_in", "mid_doorway_right", "lens_closeup", "mid_doorway_left", "low_pullout"]
    zone_schedule = [zone_pool[(START_IDX + i) % len(zone_pool)] for i in range(N)]
    if N >= 5:
        rng.shuffle(zone_schedule)

    samples_meta = []
    t_all = time.time()

    # Keep the sample index, SKU and handedness on retry. Resample the entire
    # stance and grasp instead of emitting an unchecked fixed right-hand pose.
    retries = []
    while len(samples_meta) < N:
        local_idx = len(samples_meta)
        sku = schedule[local_idx]
        if len(retries) >= 24:
            raise RuntimeError(f"Unable to place {sku} at index {local_idx}: {retries}")
        idx = START_IDX + local_idx
        t0 = time.time()
        is_empty = (sku is None)

        # 0) Randomize right glass door opening angle (52-122 deg) & rebuild dynamic door BVH (~2ms)!
        door_rec = SR.randomize_cabinet_doors(rng, right_angle_range=DOOR_ANGLE_RANGE) if DOOR_RAND_ENABLED else {"right_door_deg": 62.7}
        refresh_dynamic_door_bvhs()

        # Stratified grasping hand aligned naturally with spatial zone (no cross-body far-right left-hand reaches!)
        spatial_zone = rng.choice(zone_pool) if retries else zone_schedule[local_idx]
        for modifier in bm.modifiers:
            if modifier.type == "SUBSURF":
                modifier.levels = min(1, SUBSURF_RENDER)
        grasp_side = side_schedule[local_idx]
        if forced_side not in ("L", "R"):
            if len(retries) >= 8 and (len(retries) % 2 == 0):
                grasp_side = "L" if grasp_side == "R" else "R"
            if spatial_zone == "mid_doorway_right" and grasp_side == "L":
                spatial_zone = "mid_doorway_left"
            elif spatial_zone == "mid_doorway_left" and grasp_side == "R":
                spatial_zone = "mid_doorway_right"

        # Randomize store floor/lighting mode, HDRI, cabinet cool LEDs, camera, wrist accessory & stance
        store_rec = SR.randomize_store_environment(rng) if STORE_BOX_ENABLED else {}
        hdri_rec = randomize_hdri(rng, strength_mult=store_rec.get("hdri_mult", 1.0))
        light_rec = randomize_lights(rng)
        cam_rec = randomize_camera(rng)
        cloth_rec = SR.randomize_everyday_clothing_v10(person_meshes, bm, rng) if PHASE2_CHAR_REALISM else {}
        acc_name = SR.randomize_wrist_accessory(ACC_OBJS, rng, prob=WRIST_ACC_PROB) if ACC_OBJS else None
        free_side = "L" if grasp_side == "R" else "R"
        phone_state = SR.randomize_hand_phone(PHONE_POOL, rng, free_side=free_side, prob=PHONE_PROB) if PHONE_POOL else None
        winter_rec = (
            SR.randomize_winter_sleeve_bulk(person_meshes, bm, rng, prob=WINTER_SLEEVE_PROB)
            if (PHASE2_CHAR_REALISM and WINTER_SLEEVE_PROB > 0) else {}
        )

        if rig.animation_data:
            rig.animation_data_clear()
        sc.frame_set(1)
        if PHASE2_CHAR_REALISM and PAD_COMPRESS_ENABLED:
            SR.update_fingertip_compression(bm, None)

        if STANCE_RAND_ENABLED and PHASE2_CHAR_REALISM:
            for _st_try in range(10):
                cur_base_pose, stance_rec = SR.randomize_customer_stance_and_left_arm(
                    rig, RIG_BASE_LOC, RIG_BASE_ROT, CHAR_BASE_POSE, rng,
                    holding_phone=(phone_state is not None),
                    door_angle_deg=door_rec.get("right_door_deg", 75.0),
                    grasp_side=grasp_side,
                    spatial_zone=spatial_zone,
                )
                C.apply_pose(rig, cur_base_pose)
                if sku and len(retries) >= 2:
                    realign_stance(rig, grasp_side, sku, stance_rec, rng)
                if STORE_BOX_ENABLED and bpy.data.objects.get("Store_Floor_Proxy") is not None:
                    SR.ground_rig_shoes_to_floor(rig, bpy.data.objects["Store_Floor_Proxy"].location.z)
                _body_ok, reason = check_body_clear_of_door(rig)
                if not _body_ok and _st_try >= 2:
                    # Move the whole stance away from the cabinet, keeping feet
                    # grounded. The arm target is sampled from the new shoulder.
                    rig.location.y -= rng.uniform(0.14, 0.32)
                    stance_rec["dy_m"] = round(rig.location.y - RIG_BASE_LOC.y, 3)
                    bpy.context.view_layer.update()
                    _body_ok, reason = check_body_clear_of_door(rig)
                if _body_ok:
                    break
        else:
            rig.location = RIG_BASE_LOC.copy()
            rig.rotation_euler = RIG_BASE_ROT.copy()
            cur_base_pose = CHAR_BASE_POSE
            stance_rec = {"grasp_side": grasp_side}

        body_ok, reason = check_body_clear_of_door(rig)
        if CLEAR_CHECK_ENABLED and STANCE_RAND_ENABLED and PHASE2_CHAR_REALISM and not body_ok:
            retries.append(reason)
            continue
        if is_empty:
            # --- Hard Negative: Empty Hand Reaching Into Cabinet ---
            SR.update_fingertip_compression(bm, None)
            hidden_shelf = randomize_shelf(rng, held_name=None)
            q_empty = C.build_empty_hand_pose(cur_base_pose, rng, side=grasp_side)
            C.apply_pose(rig, q_empty)
            ik_rec = {}
            if IK_TRAJ_ENABLED:
                for _att in range(max(1, MAX_IK_RETRIES)):
                    C.apply_pose(rig, q_empty)
                    wt, roll_d, ext_d, uln_d = sample_ik_wrist_target(
                        rng, attempt=_att, stance_name=stance_rec.get("stance", ""), rig_ref=rig, side=grasp_side,
                        door_angle_deg=door_rec.get("right_door_deg", 90.0),
                    )
                    w_actual = C.solve_arm_ik_to_wrist(
                        rig, wt, forearm_roll_delta_deg=roll_d, wrist_ext_delta_deg=ext_d, wrist_ulnar_delta_deg=uln_d, side=grasp_side
                    )
                    bpy.context.view_layer.update()
                    _ok, _rsn = check_hand_clear(rig, side=grasp_side)
                    ik_rec = {
                        "grasp_side": grasp_side,
                        "wrist_world": [round(x, 4) for x in w_actual],
                        "roll_deg": round(roll_d, 1),
                        "ext_deg": round(ext_d, 1),
                        "clear_ok": _ok,
                        "clear_attempts": _att + 1,
                        "clear_reason": _rsn,
                    }
                    if _ok:
                        break
                if not _ok:
                    retries.append(_rsn)
                    continue
            retries = []
            bpy.context.view_layer.update()

            rgb_path = os.path.join(IMG_DIR, f"rgb_{idx:04d}.png")
            mask_path = os.path.join(RAW_MASK_DIR, f"mask_{idx:04d}.png")
            depth_rel = None
            render_rgb(rgb_path, motion_blur_shutter=0.0)
            if EXPORT_DEPTH:
                depth_path = os.path.join(DEPTH_DIR, f"depth_{idx:04d}.png")
                render_depth_16bit(depth_path)
                depth_rel = f"depth/depth_{idx:04d}.png"
            vis_targets = set(o.name for o in products if not o.hide_render) | set(o.name for o in person_meshes if not o.hide_render)
            render_workbench_mask(mask_path, vis_targets)

            samples_meta.append({
                "sample_id": idx,
                "character_id": CHAR_ID,
                "seed": SEED + idx,
                "is_empty_hand": True,
                "grasp_side": grasp_side,
                "door": door_rec,
                "rgb": f"images/rgb_{idx:04d}.png",
                "depth": depth_rel,
                "mask_raw": f"_raw_masks/mask_{idx:04d}.png",
                "mask_amodal_raw": None,
                "selected": None,
                "grip": {"version": 5, "rig": "MPFB_default", "mode": "empty_hand_negative"},
                "ik": ik_rec,
                "stance": stance_rec,
                "wrist_accessory": acc_name,
                "left_hand_phone": phone_state,
                "winter_sleeve": winter_rec,
                "shelf_hidden_count": len(hidden_shelf),
                "hdri": hdri_rec,
                "store_env": store_rec,
                "lighting": light_rec,
                "camera_jitter": cam_rec,
            })
            print(f"[{local_idx+1}/{N}] (id={idx:04d}, {CHAR_ID}) EMPTY_HAND({grasp_side}) door={door_rec['right_door_deg']}deg done in {time.time()-t0:.1f}s")
            continue

        # --- Positive Sample: Multi-Mode & Multi-Orientation Grasp (Overhand / Side-Hold / Underhand Cradle!) ---
        sku_entry = SKUS_GRIPS[sku]
        forced_ori = ARGS.get("force_hand_orient", None)
        mode_name, g, hand_orient, inst_list = pick_grasp_mode_and_orient(
            sku, sku_entry, rng, forced_orient=forced_ori, retry=bool(retries)
        )

        inst_name = rng.choice(inst_list)
        obj = bpy.data.objects[inst_name]
        if obj.animation_data:
            obj.animation_data_clear()
        hidden_shelf = randomize_shelf(rng, held_name=inst_name)

        # 1) Build mode pose on reaching hand (R directly, or FULL exact sagittal mirror of raised arm + hand onto L!)
        if grasp_side == "R":
            mode_quats = {}
            for bn, qv in g["quats"].items():
                if bn == "lowerarm01.R" and bn in BASE_POSE and bn in cur_base_pose:
                    dq = Quaternion(BASE_POSE[bn]).inverted() @ Quaternion(qv)
                    qn = (Quaternion(cur_base_pose[bn]) @ dq).normalized()
                    mode_quats[bn] = [qn.w, qn.x, qn.y, qn.z]
                else:
                    mode_quats[bn] = qv
        else:
            # CRITICAL: Mirror the FULL raised right arm chain from CHAR_BASE_POSE onto .L BEFORE applying
            # mirrored hand/wrist quats so upperarm01.L & lowerarm01.L start in natural anatomical twist!
            mode_quats = {}
            for bn_r in ("clavicle.R", "shoulder01.R", "upperarm01.R", "upperarm02.R", "lowerarm01.R", "lowerarm02.R", "wrist.R"):
                if bn_r in CHAR_BASE_POSE:
                    mode_quats[bn_r[:-2] + ".L"] = C.mirror_quat_r_to_l(CHAR_BASE_POSE[bn_r])
            mode_quats.update(C.mirror_hand_quats_r_to_l(g["quats"]))

        q_clean = dict(cur_base_pose)
        q_clean.update(mode_quats)
        C.apply_pose(rig, q_clean)
        if "ref_wrist_mat" in g:
            M_wrist_ref_R = Matrix(g["ref_wrist_mat"])
        else:
            M_wrist_ref_R = C.wrist_world_matrix(rig, side="R").copy()

        # Small joint variation is fitted back to the actual character below.
        active = GC.load_digits(mode_name, g.get("active_digits", [1, 2, 3, 4, 5]))
        sku_mass_kg = _sku_mass_kg(sku)
        eff_fj = 0.0 if len(retries) >= 4 else FINGER_JITTER
        eff_tj = 0.0 if len(retries) >= 4 else THUMB_JITTER
        q_jit, jitter_rec = C.build_jittered_pose(
            cur_base_pose, mode_quats, rng,
            finger_jitter_deg=eff_fj,
            thumb_jitter_deg=eff_tj,
            arm_spec_deg=None,
            side=grasp_side,
            load_mass_kg=sku_mass_kg,
            active_digits=active,
        )
        C.apply_pose(rig, q_jit)

        # 3) Solve shoulder-relative 3D IK trajectory & place held object (un-mirrored det=+1!) with quadruple clearance + physics torque guard!
        is_cyl = ("obj_quat" not in g)
        orig_center = [float(x) for x in (base_mats[inst_name] @ Vector(g["c_loc"]))]
        ik_rec = {}
        wt = WRIST_BASE_POS.copy()
        roll_d = ext_d = uln_d = 0.0
        twist_deg = rng.uniform(-TWIST_RANGE, TWIST_RANGE) if is_cyl else 0.0
        M_obj_final = None
        clear_ok = True
        clear_reason = "ok"
        clear_attempts = 1

        max_tries = max(1, MAX_IK_RETRIES) if (IK_TRAJ_ENABLED and CLEAR_CHECK_ENABLED) else 1
        for _att in range(max_tries):
            C.apply_pose(rig, q_jit)
            if IK_TRAJ_ENABLED:
                z_try = spatial_zone if _att < max_tries // 2 else None
                wt, roll_d, ext_d, uln_d = sample_ik_wrist_target(
                    rng, attempt=_att, stance_name=stance_rec.get("stance", ""), sku=sku, rig_ref=rig,
                    side=grasp_side, hand_orient=hand_orient, spatial_zone=z_try,
                    door_angle_deg=door_rec.get("right_door_deg", 90.0),
                )
                w_actual = C.solve_arm_ik_to_wrist(
                    rig, wt, forearm_roll_delta_deg=roll_d, wrist_ext_delta_deg=ext_d, wrist_ulnar_delta_deg=uln_d,
                    side=grasp_side, hand_orient=hand_orient, load_mass_kg=sku_mass_kg,
                )
            else:
                w_actual = rig.matrix_world @ rig.pose.bones[f"wrist.{grasp_side}"].head
                wt = w_actual.copy()
            M_wrist_final = C.wrist_world_matrix(rig, side=grasp_side).copy()
            M_obj_final = C.product_matrix_from_grip_side(
                obj, g, M_wrist_final, M_wrist_ref_R, side=grasp_side, twist_deg=twist_deg
            )
            obj.matrix_world = M_obj_final
            bpy.context.view_layer.update()

            clear_ok, clear_reason = validate_reach(obj, wt, w_actual, grasp_side, sku, mode_name, hand_orient)
            clear_attempts = _att + 1
            if clear_ok:
                break

        if not clear_ok:
            retries.append(clear_reason)
            print(f"[RETRY] {sku}/{mode_name}: {clear_reason}", flush=True)
            continue
        aim_head_toward_point(rig, obj.matrix_world @ Vector(g["c_loc"]), rng=rng)
        if PHASE2_CHAR_REALISM and PAD_COMPRESS_ENABLED:
            SR.update_fingertip_compression(bm, obj, side=grasp_side)
        for modifier in bm.modifiers:
            if modifier.type == "SUBSURF":
                modifier.levels = SUBSURF_RENDER
        fit = GC.ContactFit(rig, bm, obj, grasp_side, GC.ProductSurface(obj), active)
        fit.center_wrap = GC.center_wrap(sku, mode_name)
        fit.full_phalanx_wrap = GC.power_palm_wrap(sku, mode_name)
        if GC.heavy_palm_wrap(sku, mode_name):
            fit.palm_support = True
            fit.max_palm_gap = 2.4
            fit.min_opposition = -0.10 if mode_name == "bottle_underhand_cradle" else -0.35
        elif GC.power_palm_wrap(sku, mode_name):
            fit.palm_support = True
            fit.max_palm_gap = 2.2
            fit.min_opposition = -0.18 if mode_name == "bottle_underhand_cradle" else -0.30
        elif mode_name.startswith("pouch_"):
            fit.palm_support = False
            fit.min_opposition = -0.55
        elif mode_name == "box_end_pinch":
            fit.palm_support = False
            fit.min_opposition = -0.65
            fit.max_thumb_height = 0.90
        else:
            fit.palm_support = False
        audit = fit.solve(iterations=18, refine=True)
        if audit["reason"] != "ok":
            retries.append(mode_name + ":" + audit["reason"])
            print(f"[RETRY] {sku}/{mode_name} {audit}", flush=True)
            continue
        M_obj_final = obj.matrix_world.copy()
        clear_ok, clear_reason = validate_reach(obj, wt, w_actual, grasp_side, sku, mode_name, hand_orient)
        if clear_ok and CLEAR_CHECK_ENABLED and STANCE_RAND_ENABLED and PHASE2_CHAR_REALISM:
            clear_ok, clear_reason = check_body_clear_of_door(rig)
        if not clear_ok:
            retries.append(clear_reason)
            print(f"[RETRY] {sku}/{mode_name}: {clear_reason}", flush=True)
            continue

        orig_pouch_mesh = None
        temp_pouch_mesh = None
        pouch_deformed = False
        if SOFT_POUCH_DEFORM and _sku_packaging_group(sku) == "pouch":
            orig_pouch_mesh, temp_pouch_mesh, pouch_audit = GC.deform_soft_pouch(fit, rng=rng)
            if pouch_audit is not None:
                audit = pouch_audit
                pouch_deformed = True
                print(f"[POUCH DEFORM] {sku}/{mode_name}/{grasp_side} {audit}", flush=True)

        two_handed_used = False
        bulky_skus = {"康师傅桶面"}
        eff_two_hand_prob = min(0.35, TWO_HAND_PROB) if sku in bulky_skus else 0.0
        if (phone_state is None) and eff_two_hand_prob > 0.0 and _sku_packaging_group(sku) != "can" and w_actual.y < -0.38 and rng.random() < eff_two_hand_prob:
            two_handed_used = try_apply_two_handed_assist(rig, obj, grasp_side, rng, fit)

        if IK_TRAJ_ENABLED:
            ik_rec = {
                "grasp_side": grasp_side,
                "hand_orient": hand_orient,
                "spatial_zone": z_try,
                "resampled": retries,
                "two_handed": two_handed_used,
                "wrist_world": [round(x, 4) for x in w_actual],
                "roll_deg": round(roll_d, 1),
                "ext_deg": round(ext_d, 1),
                "ulnar_deg": round(uln_d, 1),
                "clear_ok": clear_ok,
                "clear_attempts": clear_attempts,
                "clear_reason": clear_reason,
            }
        retries = []
        print(f"[CONTACT] {sku}/{mode_name}/{grasp_side} {audit}", flush=True)

        # 4b) Optional realistic 3D reaching Motion Blur (keyframes frame 0 -> 1 -> 2, renders exact frame 1!)
        mb_shutter = 0.0
        if IK_TRAJ_ENABLED and MOTION_BLUR_PROB > 0 and ENGINE == "CYCLES" and (not two_handed_used) and rng.random() < MOTION_BLUR_PROB:
            vel = Vector((rng.uniform(-0.014, 0.014), rng.uniform(-0.022, 0.010), rng.uniform(-0.012, 0.012)))
            # Use the fitted wrist-relative transform at both shutter endpoints.
            # Restore the exact centre pose, including fitted fingers and head gaze.
            relative = M_wrist_final.inverted() @ M_obj_final
            arm_kfs = [f"{bone}.{grasp_side}" for bone in
                       ("clavicle", "upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "wrist")]
            middle = C.snapshot_pose(rig)
            endpoints = {1: (middle, M_obj_final)}
            for frame, sign in ((0, -1), (2, 1)):
                C.apply_pose(rig, {**middle, **{bn: q_jit[bn] for bn in arm_kfs}})
                target = wt + vel * sign
                actual = C.solve_arm_ik_to_wrist(
                    rig, target, forearm_roll_delta_deg=roll_d, wrist_ext_delta_deg=ext_d,
                    wrist_ulnar_delta_deg=uln_d, side=grasp_side, hand_orient=hand_orient,
                    load_mass_kg=sku_mass_kg,
                )
                obj.matrix_world = C.wrist_world_matrix(rig, side=grasp_side) @ relative
                fit.measure()
                ok, _ = validate_reach(obj, target, actual, grasp_side, sku, mode_name, hand_orient)
                if not ok or fit.audit()["reason"] != "ok":
                    break
                endpoints[frame] = (C.snapshot_pose(rig, arm_kfs), obj.matrix_world.copy())
            C.apply_pose(rig, middle)
            obj.matrix_world = M_obj_final
            if len(endpoints) == 3:
                mb_shutter = round(rng.uniform(0.06, 0.14), 3)
                prev_obj_rot_mode = obj.rotation_mode
                obj.rotation_mode = "QUATERNION"
                prev_arm_q = {}
                prev_obj_q = None
                for f_idx in range(3):
                    sc.frame_set(f_idx)
                    pose, transform = endpoints[f_idx]
                    C.apply_pose(rig, pose)
                    obj.matrix_world = transform
                    # Enforce shortest-path quaternion hemisphere so shutter interpolation never spins/detaches!
                    for bn in arm_kfs:
                        q_now = rig.pose.bones[bn].rotation_quaternion.copy()
                        if bn in prev_arm_q and q_now.dot(prev_arm_q[bn]) < 0.0:
                            q_now = -q_now
                            rig.pose.bones[bn].rotation_quaternion = q_now
                        prev_arm_q[bn] = q_now
                        rig.pose.bones[bn].keyframe_insert(data_path="rotation_quaternion", frame=f_idx)
                    oq = obj.rotation_quaternion.copy()
                    if prev_obj_q is not None and oq.dot(prev_obj_q) < 0.0:
                        oq = -oq
                        obj.rotation_quaternion = oq
                    prev_obj_q = oq
                    obj.keyframe_insert(data_path="location", frame=f_idx)
                    obj.keyframe_insert(data_path="rotation_quaternion", frame=f_idx)
                # Force LINEAR interpolation on motion-blur fcurves so arm and held object track identically!
                for ad in (rig.animation_data, obj.animation_data):
                    if ad and ad.action:
                        for fc in getattr(ad.action, "fcurves", []):
                            for kp in fc.keyframe_points:
                                kp.interpolation = "LINEAR"
                sc.frame_set(1)
                bpy.context.view_layer.update()

        # 5) Render RGB + Optional 16-bit Depth + Instance Mask + Optional Amodal Held-Only Mask
        rgb_path = os.path.join(IMG_DIR, f"rgb_{idx:04d}.png")
        mask_path = os.path.join(RAW_MASK_DIR, f"mask_{idx:04d}.png")
        depth_rel = None
        amodal_rel = None
        try:
            render_rgb(rgb_path, motion_blur_shutter=mb_shutter)
            if obj.animation_data:
                obj.animation_data_clear()
                obj.rotation_mode = prev_obj_rot_mode
                obj.matrix_world = M_obj_final
            if EXPORT_DEPTH:
                depth_path = os.path.join(DEPTH_DIR, f"depth_{idx:04d}.png")
                render_depth_16bit(depth_path)
                depth_rel = f"depth/depth_{idx:04d}.png"
            vis_targets = set(o.name for o in products if not o.hide_render) | set(o.name for o in person_meshes if not o.hide_render)
            render_workbench_mask(mask_path, vis_targets)

            if RENDER_AMODAL:
                amodal_path = os.path.join(RAW_AMODAL_DIR, f"amodal_{idx:04d}.png")
                render_workbench_mask(amodal_path, {inst_name}, include_occluders=False)
                amodal_rel = f"_raw_amodal/amodal_{idx:04d}.png"
        finally:
            if orig_pouch_mesh is not None:
                obj.data = orig_pouch_mesh
                if temp_pouch_mesh is not None and temp_pouch_mesh.users == 0:
                    bpy.data.meshes.remove(temp_pouch_mesh)
                bpy.context.view_layer.update()

        samples_meta.append({
            "sample_id": idx,
            "character_id": CHAR_ID,
            "seed": SEED + idx,
            "is_empty_hand": False,
            "grasp_side": grasp_side,
            "door": door_rec,
            "rgb": f"images/rgb_{idx:04d}.png",
            "depth": depth_rel,
            "mask_raw": f"_raw_masks/mask_{idx:04d}.png",
            "mask_amodal_raw": amodal_rel,
            "selected": {
                "sku": sku,
                "sku_id": sku_id[sku],
                "object": inst_name,
                "palette_id": prod_id[inst_name],
                "orig_shelf_center": orig_center,
            },
            "grip": {
                "version": grips_data.get("version", 5),
                "rig": "MPFB_default",
                "mode": mode_name,
                "grasp_side": grasp_side,
                "hand_orient": hand_orient,
                "active_digits": active,
                "contact": audit,
                "pouch_deformed": pouch_deformed,
                "world_matrix": [list(row) for row in M_obj_final],
                "finger_quats": C.snapshot_pose(rig, [b.name for b in fit.bones]),
                "center": g["center"],
                "axis": g.get("axis"),
                "obj_quat": g.get("obj_quat"),
                "twist_deg": float(twist_deg),
            },
            "ik": ik_rec,
            "stance": stance_rec,
            "wrist_accessory": acc_name,
            "left_hand_phone": phone_state,
            "winter_sleeve": winter_rec,
            "motion_blur_shutter": mb_shutter,
            "jitter": jitter_rec,
            "shelf_hidden_count": len(hidden_shelf),
            "hdri": hdri_rec,
            "store_env": store_rec,
            "lighting": light_rec,
            "camera_jitter": cam_rec,
        })
        print(
            f"[{local_idx+1}/{N}] (id={idx:04d}, {CHAR_ID}) {sku} [{mode_name}/{grasp_side}/{hand_orient}] "
            f"door={door_rec['right_door_deg']}deg stance={stance_rec.get('stance')} ({inst_name}) "
            f"acc={acc_name} mb={mb_shutter} done in {time.time()-t0:.1f}s"
        )

    # Restore baseline camera & lights
    if main_cam and base_cam_mat:
        main_cam.matrix_world = base_cam_mat
    for o in lights:
        o.data.energy, o.data.color = base_lights[o.name]

    classes = sku_order + ["person"]
    out_raw = {
        "meta": {
            "seed": SEED,
            "resolution": [sc.render.resolution_x, sc.render.resolution_y],
            "camera": main_cam.name if main_cam else None,
            "engine": ENGINE,
            "cycles_backend": CYCLES_BACKEND if ENGINE == "CYCLES" else None,
            "samples": SAMPLES,
            "rig": "MPFB_default",
            "grip_version": grips_data.get("version", 5),
            "ik_trajectory": IK_TRAJ_ENABLED,
            "empty_hand_ratio": EMPTY_HAND_RATIO,
        },
        "person_id": PERSON_ID,
        "classes": classes,
        "sku_catalog": sku_catalog,
        "palette": palette,
        "samples": samples_meta,
    }
    meta_path = RAW_META_OUT if RAW_META_OUT else os.path.join(OUT_DIR, "samples_raw.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(out_raw, f, ensure_ascii=False, indent=1)
    if not RAW_META_OUT:
        with open(os.path.join(OUT_DIR, "run_config.json"), "w", encoding="utf-8") as f:
            json.dump(out_raw["meta"], f, ensure_ascii=False, indent=1)
    print(f"MPFB2 v5 batch complete ({N} samples, {len(empty_indices)} empty-hand negatives, {time.time()-t_all:.1f}s) -> {OUT_DIR}")


if __name__ == "__main__":
    main()
