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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mpfb_common as C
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
WRIST_ACC_PROB = float(ARGS.get("wrist_acc_prob", 0.45))
STANCE_RAND_ENABLED = bool(ARGS.get("stance_rand", True))
PAD_COMPRESS_ENABLED = bool(ARGS.get("pad_compress", True))
MOTION_BLUR_PROB = float(ARGS.get("motion_blur_prob", 0.25 if ENGINE == "CYCLES" else 0.0))
CCTV_OPTICS_ENABLED = bool(ARGS.get("cctv_optics", True))

# Hand/arm micro-jitter & 3D IK trajectory randomization
FINGER_JITTER = float(ARGS.get("finger_jitter", 1.2))
THUMB_JITTER = float(ARGS.get("thumb_jitter", 0.8))
TWIST_RANGE = float(ARGS.get("twist_range", 12.0))
IK_TRAJ_ENABLED = bool(ARGS.get("ik_trajectory", True))
# 3D box around baseline wrist [0.125, -0.597, 1.121]: (dx_min, dx_max), (dy_min, dy_max), (dz_min, dz_max) meters
# Careful: +X is outward toward cabinet right edge, +Y is deeper into cabinet, +Z is upward toward camera
IK_BOX = ARGS.get("ik_box", {
    "dx": [-0.14, 0.08],
    "dy": [-0.08, 0.14],
    "dz": [-0.18, 0.12],
    "roll_deg": [-14.0, 14.0],
    "ext_deg": [-8.0, 10.0],
    "ulnar_deg": [-6.0, 6.0],
})

# Domain randomization toggles
EMPTY_HAND_RATIO = float(ARGS.get("empty_hand_ratio", 0.12))
SHELF_DROPOUT_RANGE = ARGS.get("shelf_dropout", [0.10, 0.35])  # hide 10-35% of non-held shelf products
SHELF_POS_JITTER_M = float(ARGS.get("shelf_pos_jitter_m", 0.008))
SHELF_YAW_JITTER_DEG = float(ARGS.get("shelf_yaw_jitter_deg", 14.0))
LIGHT_RAND_ENABLED = bool(ARGS.get("light_rand", True))
HDRI_RAND_ENABLED = bool(ARGS.get("hdri_rand", True))
HDRI_DIR = ARGS.get("hdri_dir", os.path.abspath(os.path.join(SCRIPT_DIR, "..", "assets", "hdris")))
CAM_JITTER_DEG = float(ARGS.get("cam_jitter_deg", 1.2))
CAM_JITTER_M = float(ARGS.get("cam_jitter_m", 0.006))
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
if STORE_BOX_ENABLED:
    SR.build_convenience_store_box(floor_style="tile_light")

# Apply Phase 2 East Asian character realism (RANDOM_WALK_SKIN + AO creases, cloth Sheen, pad compression, wrist accessories)
ACC_OBJS = []
if PHASE2_CHAR_REALISM:
    SR.upgrade_character_skin_and_nails_phase2(bm, engine=ENGINE)
    SR.upgrade_clothing_sheen_phase2(person_meshes, bm)
    if PAD_COMPRESS_ENABLED:
        SR.setup_fingertip_soft_tissue_compression(bm)
    if WRIST_ACC_PROB > 0:
        ACC_OBJS = SR.build_wrist_accessories_pool(rig, bm, person_id=PERSON_ID)
        person_meshes = list(person_meshes) + ACC_OBJS

RIG_BASE_LOC = rig.location.copy()
RIG_BASE_ROT = rig.rotation_euler.copy()

# Workbench object-ID colors (products=1..75, person=100, opaque cabinet/shelf/store occluders=0)
for o in bpy.data.objects:
    if o.type == "MESH":
        o.color = (0.0, 0.0, 0.0, 1.0)
for o in products:
    o.color = (prod_id[o.name] / 255.0, 0.0, 0.0, 1.0)
for pm_obj in person_meshes:
    pm_obj.color = (PERSON_ID / 255.0, 0.0, 0.0, 1.0)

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
    SR.apply_agx_color_management(sc, exposure=-0.45)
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


def randomize_hdri(rng):
    """Randomly pick a CC0 indoor HDRI + Z-rotation + exposure strength."""
    if not HDRI_FILES:
        return {}
    hp = rng.choice(HDRI_FILES)
    rot_deg = rng.uniform(0.0, 360.0)
    strength = rng.uniform(0.55, 1.15)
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
    sc.render.engine = "BLENDER_EEVEE"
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
        sc.cycles.transmission_bounces = 8
        sc.cycles.transparent_max_bounces = 8
        sc.cycles.sample_clamp_indirect = 10.0
        sc.render.use_motion_blur = (motion_blur_shutter > 1e-4)
        if sc.render.use_motion_blur:
            sc.render.motion_blur_shutter = float(motion_blur_shutter)
    else:
        sc.render.engine = "BLENDER_EEVEE"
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
                    # Keep opaque cabinet/shelf occluders visible as ID=0 if normally rendered
                    o.hide_render = prev_hide[o.name]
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
    """Apply tiny camera mount tolerance jitter."""
    if not main_cam or (CAM_JITTER_DEG <= 0 and CAM_JITTER_M <= 0):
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


def sample_ik_wrist_target(rng):
    bx = IK_BOX
    dx = rng.uniform(bx["dx"][0], bx["dx"][1])
    dy = rng.uniform(bx["dy"][0], bx["dy"][1])
    dz = rng.uniform(bx["dz"][0], bx["dz"][1])
    target = WRIST_BASE_POS + Vector((dx, dy, dz))
    roll_d = rng.uniform(bx["roll_deg"][0], bx["roll_deg"][1])
    ext_d = rng.uniform(bx["ext_deg"][0], bx["ext_deg"][1])
    uln_d = rng.uniform(bx["ulnar_deg"][0], bx["ulnar_deg"][1])
    return target, roll_d, ext_d, uln_d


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

    samples_meta = []
    t_all = time.time()

    for local_idx, sku in enumerate(schedule):
        idx = START_IDX + local_idx
        t0 = time.time()
        is_empty = (sku is None)

        # Randomize HDRI, store floor/warm ceiling, cabinet cool LEDs, camera, wrist accessory & stance
        hdri_rec = randomize_hdri(rng)
        store_rec = SR.randomize_store_environment(rng) if STORE_BOX_ENABLED else {}
        light_rec = randomize_lights(rng)
        cam_rec = randomize_camera(rng)
        acc_name = SR.randomize_wrist_accessory(ACC_OBJS, rng, prob=WRIST_ACC_PROB) if ACC_OBJS else None

        if STANCE_RAND_ENABLED and PHASE2_CHAR_REALISM:
            cur_base_pose, stance_rec = SR.randomize_customer_stance_and_left_arm(
                rig, RIG_BASE_LOC, RIG_BASE_ROT, CHAR_BASE_POSE, rng
            )
        else:
            rig.location = RIG_BASE_LOC.copy()
            rig.rotation_euler = RIG_BASE_ROT.copy()
            cur_base_pose = CHAR_BASE_POSE
            stance_rec = {}

        if rig.animation_data:
            rig.animation_data_clear()
        sc.frame_set(1)

        if is_empty:
            # --- Hard Negative: Empty Hand Reaching Into Cabinet ---
            SR.update_fingertip_compression(bm, None)
            hidden_shelf = randomize_shelf(rng, held_name=None)
            q_empty = C.build_empty_hand_pose(cur_base_pose, rng)
            C.apply_pose(rig, q_empty)
            ik_rec = {}
            if IK_TRAJ_ENABLED:
                wt, roll_d, ext_d, uln_d = sample_ik_wrist_target(rng)
                w_actual = C.solve_arm_ik_to_wrist(
                    rig, wt, forearm_roll_delta_deg=roll_d, wrist_ext_delta_deg=ext_d, wrist_ulnar_delta_deg=uln_d
                )
                ik_rec = {"wrist_world": [round(x, 4) for x in w_actual], "roll_deg": round(roll_d, 1), "ext_deg": round(ext_d, 1)}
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
                "rgb": f"images/rgb_{idx:04d}.png",
                "depth": depth_rel,
                "mask_raw": f"_raw_masks/mask_{idx:04d}.png",
                "mask_amodal_raw": None,
                "selected": None,
                "grip": {"version": 5, "rig": "MPFB_default", "mode": "empty_hand_negative"},
                "ik": ik_rec,
                "stance": stance_rec,
                "wrist_accessory": acc_name,
                "shelf_hidden_count": len(hidden_shelf),
                "hdri": hdri_rec,
                "store_env": store_rec,
                "lighting": light_rec,
                "camera_jitter": cam_rec,
            })
            print(f"[{local_idx+1}/{N}] (id={idx:04d}, {CHAR_ID}) EMPTY_HAND (negative) done in {time.time()-t0:.1f}s")
            continue

        # --- Positive Sample: Multi-Mode Grasp + 3D IK Trajectory ---
        sku_entry = SKUS_GRIPS[sku]
        if "modes" in sku_entry:
            mode_name = rng.choice(list(sku_entry["modes"].keys()))
            g = sku_entry["modes"][mode_name]
            inst_list = sku_entry["instances"]
        else:
            mode_name = sku_entry.get("archetype", "cyl_wrap")
            g = sku_entry
            inst_list = g["instances"]

        inst_name = rng.choice(inst_list)
        obj = bpy.data.objects[inst_name]
        if obj.animation_data:
            obj.animation_data_clear()
        hidden_shelf = randomize_shelf(rng, held_name=inst_name)

        # 1) Build mode pose on top of THIS character's stance pose (preserving relative forearm roll!)
        mode_quats = {}
        for bn, qv in g["quats"].items():
            if bn == "lowerarm01.R" and bn in BASE_POSE and bn in cur_base_pose:
                dq = Quaternion(BASE_POSE[bn]).inverted() @ Quaternion(qv)
                qn = (Quaternion(cur_base_pose[bn]) @ dq).normalized()
                mode_quats[bn] = [qn.w, qn.x, qn.y, qn.z]
            else:
                mode_quats[bn] = qv

        q_clean = dict(cur_base_pose)
        q_clean.update(mode_quats)
        C.apply_pose(rig, q_clean)
        if "ref_wrist_mat" in g:
            M_wrist_ref = Matrix(g["ref_wrist_mat"])
        else:
            M_wrist_ref = C.wrist_world_matrix(rig).copy()

        # 2) Micro-jitter fingers (subtle, keeps contact intact)
        q_jit, jitter_rec = C.build_jittered_pose(
            cur_base_pose, mode_quats, rng,
            finger_jitter_deg=FINGER_JITTER,
            thumb_jitter_deg=THUMB_JITTER,
            arm_spec_deg=None,
        )
        C.apply_pose(rig, q_jit)

        # 3) Solve 3D IK trajectory to move arm & wrist across the cabinet reaching zone!
        ik_rec = {}
        wt = WRIST_BASE_POS.copy()
        roll_d = ext_d = uln_d = 0.0
        if IK_TRAJ_ENABLED:
            wt, roll_d, ext_d, uln_d = sample_ik_wrist_target(rng)
            w_actual = C.solve_arm_ik_to_wrist(
                rig, wt, forearm_roll_delta_deg=roll_d, wrist_ext_delta_deg=ext_d, wrist_ulnar_delta_deg=uln_d
            )
            ik_rec = {
                "wrist_world": [round(x, 4) for x in w_actual],
                "roll_deg": round(roll_d, 1),
                "ext_deg": round(ext_d, 1),
                "ulnar_deg": round(uln_d, 1),
            }

        M_wrist_final = C.wrist_world_matrix(rig).copy()
        delta_hand = M_wrist_final @ M_wrist_ref.inverted()

        # 4) Rigidly place held object following delta_hand (zero relative slip!) + fingertip pad compression
        is_cyl = ("obj_quat" not in g)
        twist_deg = rng.uniform(-TWIST_RANGE, TWIST_RANGE) if is_cyl else 0.0
        orig_center = [float(x) for x in (base_mats[inst_name] @ Vector(g["c_loc"]))]
        M_obj_final = C.product_matrix_from_grip(obj, g, twist_deg=twist_deg, delta=delta_hand)
        obj.matrix_world = M_obj_final
        if PHASE2_CHAR_REALISM and PAD_COMPRESS_ENABLED:
            SR.update_fingertip_compression(bm, obj)
        bpy.context.view_layer.update()

        # 4b) Optional realistic 3D reaching Motion Blur (keyframes frame 0 -> 1 -> 2, renders exact frame 1!)
        mb_shutter = 0.0
        if MOTION_BLUR_PROB > 0 and ENGINE == "CYCLES" and rng.random() < MOTION_BLUR_PROB:
            mb_shutter = round(rng.uniform(0.20, 0.38), 3)
            vel = Vector((rng.uniform(-0.014, 0.014), rng.uniform(-0.022, 0.010), rng.uniform(-0.012, 0.012)))
            arm_kfs = ("upperarm01.R", "lowerarm01.R", "lowerarm02.R", "wrist.R")
            q_mid = {bn: rig.pose.bones[bn].rotation_quaternion.copy() for bn in arm_kfs}
            for f_idx, sgn in ((0, -1.0), (1, 0.0), (2, 1.0)):
                sc.frame_set(f_idx)
                if sgn == 0.0:
                    for bn in arm_kfs:
                        rig.pose.bones[bn].rotation_quaternion = q_mid[bn]
                    obj.matrix_world = M_obj_final
                else:
                    C.apply_pose(rig, q_jit)
                    C.solve_arm_ik_to_wrist(
                        rig, wt + vel * sgn, forearm_roll_delta_deg=roll_d, wrist_ext_delta_deg=ext_d, wrist_ulnar_delta_deg=uln_d
                    )
                    M_w_f = C.wrist_world_matrix(rig).copy()
                    obj.matrix_world = C.product_matrix_from_grip(obj, g, twist_deg=twist_deg, delta=M_w_f @ M_wrist_ref.inverted())
                for bn in arm_kfs:
                    rig.pose.bones[bn].keyframe_insert(data_path="rotation_quaternion", frame=f_idx)
                obj.keyframe_insert(data_path="location", frame=f_idx)
                obj.keyframe_insert(data_path="rotation_euler", frame=f_idx)
            sc.frame_set(1)
            bpy.context.view_layer.update()

        # 5) Render RGB + Optional 16-bit Depth + Instance Mask + Optional Amodal Held-Only Mask
        rgb_path = os.path.join(IMG_DIR, f"rgb_{idx:04d}.png")
        mask_path = os.path.join(RAW_MASK_DIR, f"mask_{idx:04d}.png")
        depth_rel = None
        amodal_rel = None
        render_rgb(rgb_path, motion_blur_shutter=mb_shutter)
        if obj.animation_data:
            obj.animation_data_clear()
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

        samples_meta.append({
            "sample_id": idx,
            "character_id": CHAR_ID,
            "seed": SEED + idx,
            "is_empty_hand": False,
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
                "active_digits": g.get("active_digits", [1, 2, 3, 4, 5]),
                "center": g["center"],
                "axis": g.get("axis"),
                "obj_quat": g.get("obj_quat"),
                "twist_deg": float(twist_deg),
            },
            "ik": ik_rec,
            "stance": stance_rec,
            "wrist_accessory": acc_name,
            "motion_blur_shutter": mb_shutter,
            "jitter": jitter_rec,
            "shelf_hidden_count": len(hidden_shelf),
            "hdri": hdri_rec,
            "store_env": store_rec,
            "lighting": light_rec,
            "camera_jitter": cam_rec,
        })
        print(
            f"[{local_idx+1}/{N}] (id={idx:04d}, {CHAR_ID}) {sku} [{mode_name}] ({inst_name}) "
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
