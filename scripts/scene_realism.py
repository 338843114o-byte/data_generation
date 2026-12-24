"""Photorealistic Scene, Lighting, Glass, Store Environment & Character Helpers (Phase 1-3).

Designed for Blender 5.3 GPU server production (Cycles OptiX default, ~4-8 GB VRAM,
while remaining 100% compatible with fast local EEVEE preview).
"""
import bpy
import math
from mathutils import Vector, Euler

GLASS_NAMES = {"右侧玻璃门白模", "左侧玻璃门白模"}


# ---------------------------------------------------------------------------
# Phase 1.1: Cycles OptiX + AgX + Shelf Z-Fighting Fix
# ---------------------------------------------------------------------------
def configure_cycles_optix(scene, samples=64, adaptive_threshold=0.02):
    """Configure Cycles GPU OptiX (fallback CUDA -> CPU) with OpenImageDenoise & AgX."""
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    chosen = "CPU"
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = "GPU"
                chosen = backend
                break
        except Exception:
            pass
    if chosen == "CPU":
        scene.cycles.device = "CPU"

    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = float(adaptive_threshold)
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(scene.cycles, "denoising_input_passes"):
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(scene.cycles, "denoising_prefilter"):
        scene.cycles.denoising_prefilter = "ACCURATE"

    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.sample_clamp_indirect = 10.0

    apply_agx_color_management(scene, exposure=-0.45)
    return chosen


def apply_agx_color_management(scene, exposure=-0.45):
    """Apply Blender AgX tone mapping so white shelves & LED strips retain crisp highlight rolloff."""
    try:
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except Exception:
            scene.view_settings.look = "None"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = float(exposure)
    scene.view_settings.gamma = 1.0


def fix_shelf_z_fighting():
    """Eliminate coplanar Z-fighting black squares in Cycles between L1..L5 横向 & 纵向 shelf bars.

    Both bar sets share identical Z bounds (e.g. [0.2760, 0.2840]). Scaling 纵向 Z by 0.88 around
    their center separates top and bottom faces by ~0.5 mm while keeping intersections solid.
    """
    fixed = 0
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        if o.name[:2] in ("L1", "L2", "L3", "L4", "L5") and ("纵向" in o.name):
            if o.get("_zfight_fixed"):
                continue
            # Shrink local Z thickness slightly (~0.9mm total -> 0.45mm inset top & bottom)
            o.scale = (o.scale.x, o.scale.y, o.scale.z * 0.88)
            o["_zfight_fixed"] = True
            fixed += 1
    if fixed:
        bpy.context.view_layer.update()
        print(f"[Phase 1] Fixed coplanar Z-fighting on {fixed} longitudinal shelf wire bars.")
    return fixed


# ---------------------------------------------------------------------------
# Phase 1.2: Physical Chilled Double-Pane Glass + Subtle Edge Condensation
# ---------------------------------------------------------------------------
def rebuild_glass_material(engine="CYCLES", mat_name="透明玻璃", edge_condensation=True):
    """Rebuild cabinet glass door shader:
      - CYCLES: true physical glass (IOR 1.52, Transmission=1.0, crisp center Roughness=0.015)
        with subtle Voronoi condensation droplets/mist near outer door frame edges + Shadow Ray
        transparent bypass so zero dark glass shadows pollute the cabinet interior.
      - EEVEE: crisp Fresnel Transparent + Glossy BLENDED glass (eliminates EEVEE grey speckles!).
    """
    mat = bpy.data.materials.get(mat_name)
    if not mat:
        return
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    if str(engine).upper() == "EEVEE":
        mix = nt.nodes.new("ShaderNodeMixShader")
        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        glossy = nt.nodes.new("ShaderNodeBsdfGlossy")
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        ramp = nt.nodes.new("ShaderNodeValToRGB")

        transp.inputs["Color"].default_value = (0.95, 0.99, 0.98, 1.0)
        glossy.inputs["Color"].default_value = (0.98, 1.0, 1.0, 1.0)
        glossy.inputs["Roughness"].default_value = 0.025
        lw.inputs["Blend"].default_value = 0.14
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.04, 0.04, 0.04, 1.0)
        ramp.color_ramp.elements[1].position = 0.85
        ramp.color_ramp.elements[1].color = (0.42, 0.42, 0.42, 1.0)

        nt.links.new(lw.outputs["Fresnel"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], mix.inputs["Fac"])
        nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
        nt.links.new(glossy.outputs["BSDF"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        mat.use_backface_culling = True
        print("[Phase 1] Rebuilt EEVEE crisp Fresnel glass material (zero grey speckles).")
        return

    # --- CYCLES True Physical Chilled Glass ---
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.96, 0.995, 0.985, 1.0)
    bsdf.inputs["IOR"].default_value = 1.52
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 1.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.55

    if edge_condensation:
        # Compute normalized distance from glass panel center using Generated coords [0..1]
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

        # |x - 0.5| and |z - 0.5| (and |y - 0.5| for rotated right door; max of two large axes)
        def _abs_from_half(sock):
            sub = nt.nodes.new("ShaderNodeMath")
            sub.operation = "SUBTRACT"
            sub.inputs[1].default_value = 0.5
            ab = nt.nodes.new("ShaderNodeMath")
            ab.operation = "ABSOLUTE"
            nt.links.new(sock, sub.inputs[0])
            nt.links.new(sub.outputs["Value"], ab.inputs[0])
            return ab.outputs["Value"]

        ax = _abs_from_half(sep.outputs["X"])
        az = _abs_from_half(sep.outputs["Z"])
        mx = nt.nodes.new("ShaderNodeMath")
        mx.operation = "MAXIMUM"
        nt.links.new(ax, mx.inputs[0])
        nt.links.new(az, mx.inputs[1])

        # Edge mask: 0 in crisp center (<0.38), ramps up to 1 near outer 10% border (>0.47)
        edge_mr = nt.nodes.new("ShaderNodeMapRange")
        edge_mr.clamp = True
        edge_mr.inputs["From Min"].default_value = 0.39
        edge_mr.inputs["From Max"].default_value = 0.49
        edge_mr.inputs["To Min"].default_value = 0.0
        edge_mr.inputs["To Max"].default_value = 1.0
        nt.links.new(mx.outputs["Value"], edge_mr.inputs["Value"])

        # Break uniform edge line with soft cloud noise so mist looks organic
        mist_n = nt.nodes.new("ShaderNodeTexNoise")
        mist_n.inputs["Scale"].default_value = 6.5
        mist_n.inputs["Detail"].default_value = 4.0
        nt.links.new(tc.outputs["Object"], mist_n.inputs["Vector"])

        edge_mul = nt.nodes.new("ShaderNodeMath")
        edge_mul.operation = "MULTIPLY"
        nt.links.new(edge_mr.outputs["Result"], edge_mul.inputs[0])
        nt.links.new(mist_n.outputs["Fac"], edge_mul.inputs[1])

        # Roughness: 0.015 crystal clear in center -> up to 0.24 misty condensation near frame
        rough_mr = nt.nodes.new("ShaderNodeMapRange")
        rough_mr.clamp = True
        rough_mr.inputs["From Min"].default_value = 0.0
        rough_mr.inputs["From Max"].default_value = 0.7
        rough_mr.inputs["To Min"].default_value = 0.015
        rough_mr.inputs["To Max"].default_value = 0.22
        nt.links.new(edge_mul.outputs["Value"], rough_mr.inputs["Value"])
        nt.links.new(rough_mr.outputs["Result"], bsdf.inputs["Roughness"])

        # Micro-droplet Voronoi bump strictly weighted by edge_mul
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.feature = "F1"
        vor.inputs["Scale"].default_value = 260.0
        nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])

        drop_ramp = nt.nodes.new("ShaderNodeValToRGB")
        drop_ramp.color_ramp.elements[0].position = 0.0
        drop_ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
        drop_ramp.color_ramp.elements[1].position = 0.28
        drop_ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
        nt.links.new(vor.outputs["Distance"], drop_ramp.inputs["Fac"])

        bump_str = nt.nodes.new("ShaderNodeMath")
        bump_str.operation = "MULTIPLY"
        bump_str.inputs[1].default_value = 0.22
        nt.links.new(edge_mul.outputs["Value"], bump_str.inputs[0])

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.0015
        nt.links.new(bump_str.outputs["Value"], bump.inputs["Strength"])
        nt.links.new(drop_ramp.outputs["Color"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.015

    # Architectural Shadow-Ray Transparent Bypass (no dark shadows cast by glass!)
    lp = nt.nodes.new("ShaderNodeLightPath")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.98, 1.0, 0.99, 1.0)
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    mat.use_backface_culling = False
    print("[Phase 1] Rebuilt Cycles physical chilled glass (IOR 1.52 + edge condensation + shadow bypass).")


# ---------------------------------------------------------------------------
# Phase 1.3: Narrow-Beam LED Strips + 3D Convenience Store Environment Box
# ---------------------------------------------------------------------------
def tune_cabinet_lights_phase1():
    """Narrow cabinet LED strip beams to realistic recessed strips (85 deg) to stop white blowout."""
    tuned = 0
    for o in bpy.data.objects:
        if o.type != "LIGHT" or o.data.type != "AREA":
            continue
        L = o.data
        if o.name.startswith("灯带补光"):
            L.energy = 24.0
            L.size = 0.035
            L.size_y = 0.95
            if hasattr(L, "spread"):
                L.spread = math.radians(85.0)
            L.color = (0.94, 0.97, 1.0)  # cool chilled cabinet LED
            tuned += 1
        elif o.name == "FantaFill":
            L.energy = 5.0
            if hasattr(L, "spread"):
                L.spread = math.radians(110.0)
            tuned += 1
    # Also ensure visible LED strip mesh emission isn't excessively blown out
    em_mat = bpy.data.materials.get("柜内灯带")
    if em_mat and em_mat.use_nodes:
        for n in em_mat.node_tree.nodes:
            if n.type == "EMISSION":
                n.inputs["Strength"].default_value = min(float(n.inputs["Strength"].default_value), 4.0)
    print(f"[Phase 1] Tuned {tuned} cabinet LED lights (narrow 85 deg beam, balanced energy).")


def _detect_character_shoe_z():
    """Find exact world Z of lowest character shoe/foot vertex so store floor touches soles cleanly."""
    rig = bpy.data.objects.get("MPFB_Rig")
    min_z = None
    if rig:
        for o in bpy.data.objects:
            if o.type == "MESH" and o.parent == rig and not o.hide_render:
                for corner in o.bound_box:
                    wz = (o.matrix_world @ Vector(corner)).z
                    if min_z is None or wz < min_z:
                        min_z = wz
    if min_z is None:
        return -0.056
    return float(min_z)


def build_convenience_store_box(floor_style="tile_light", floor_z=None):
    """Build a lightweight 3D convenience-store room outside the vending cabinet:
      - Procedural PBR tile/wood floor right under the customer's shoes (casts real foot shadows!)
      - Matte retail walls + dark baseboard (visible in wide-angle corners & glass reflections)
      - Warm 3800K store ceiling area light (creates cool-cabinet vs warm-store contrast + foot shadow)
    All store meshes get color=(0,0,0,1) so instance masks treat them as background ID=0.
    """
    if floor_z is None:
        floor_z = _detect_character_shoe_z()

    # Reuse or create collection
    col = bpy.data.collections.get("Store_Environment")
    if col is None:
        col = bpy.data.collections.new("Store_Environment")
        bpy.context.scene.collection.children.link(col)

    def _link_only(obj):
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)
        obj.color = (0.0, 0.0, 0.0, 1.0)

    # 1. Floor material (supports 3 realistic convenience-store floor presets with true 60x60cm tiles & wood grain)
    mat_floor = bpy.data.materials.get("Mat_Store_Floor")
    if mat_floor is None:
        mat_floor = bpy.data.materials.new("Mat_Store_Floor")
    mat_floor.use_nodes = True
    nt = mat_floor.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    grain_map = nt.nodes.new("ShaderNodeMapping")
    grain_n = nt.nodes.new("ShaderNodeTexNoise")
    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    map_r = nt.nodes.new("ShaderNodeMapRange")
    bump = nt.nodes.new("ShaderNodeBump")

    presets = {
        "tile_light": {
            "scale": 1.0, "w": 0.60, "h": 0.60, "offset": 0.0, "mortar": 0.004,
            "c1": (0.36, 0.36, 0.35, 1.0), "c2": (0.32, 0.32, 0.31, 1.0), "cm": (0.14, 0.14, 0.14, 1.0),
            "r_min": 0.18, "r_max": 0.36, "coat": 0.25, "grain_scale": (6.0, 6.0, 6.0), "grain_mix": 0.14,
        },
        "tile_warm_mall": {
            "scale": 1.0, "w": 0.60, "h": 0.60, "offset": 0.0, "mortar": 0.004,
            "c1": (0.40, 0.36, 0.31, 1.0), "c2": (0.36, 0.32, 0.27, 1.0), "cm": (0.15, 0.14, 0.12, 1.0),
            "r_min": 0.15, "r_max": 0.32, "coat": 0.32, "grain_scale": (5.0, 5.0, 5.0), "grain_mix": 0.18,
        },
        "wood_store": {
            "scale": 1.0, "w": 1.10, "h": 0.18, "offset": 0.5, "mortar": 0.003,
            "c1": (0.28, 0.19, 0.12, 1.0), "c2": (0.22, 0.14, 0.09, 1.0), "cm": (0.08, 0.05, 0.03, 1.0),
            "r_min": 0.26, "r_max": 0.46, "coat": 0.15, "grain_scale": (1.5, 18.0, 4.0), "grain_mix": 0.26,
        },
    }
    pr = presets.get(floor_style, presets["tile_light"])
    brick.offset = pr["offset"]
    brick.inputs["Scale"].default_value = pr["scale"]
    brick.inputs["Brick Width"].default_value = pr["w"]
    brick.inputs["Row Height"].default_value = pr["h"]
    brick.inputs["Mortar Size"].default_value = pr["mortar"]
    brick.inputs["Mortar Smooth"].default_value = 0.40
    brick.inputs["Color1"].default_value = pr["c1"]
    brick.inputs["Color2"].default_value = pr["c2"]
    brick.inputs["Mortar"].default_value = pr["cm"]

    grain_map.inputs["Scale"].default_value = pr["grain_scale"]
    grain_n.inputs["Scale"].default_value = 4.5
    grain_n.inputs["Detail"].default_value = 6.0
    grain_n.inputs["Roughness"].default_value = 0.65
    col_mix.blend_type = "MULTIPLY"
    col_mix.inputs["Factor"].default_value = pr["grain_mix"]

    noise.inputs["Scale"].default_value = 7.0
    noise.inputs["Detail"].default_value = 5.0
    map_r.inputs["To Min"].default_value = pr["r_min"]
    map_r.inputs["To Max"].default_value = pr["r_max"]

    bump.inputs["Strength"].default_value = 0.05
    bump.inputs["Distance"].default_value = 0.0025
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = pr["coat"]
        bsdf.inputs["Coat Roughness"].default_value = 0.16

    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], grain_map.inputs["Vector"])
    nt.links.new(grain_map.outputs["Vector"], grain_n.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], col_mix.inputs["A"])
    nt.links.new(grain_n.outputs["Color"], col_mix.inputs["B"])
    nt.links.new(col_mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Floor plane centered in front of cabinet so customer stands squarely on it
    floor = bpy.data.objects.get("Store_Floor_Proxy")
    if floor is None:
        bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0.0, -1.8, floor_z))
        floor = bpy.context.active_object
        floor.name = "Store_Floor_Proxy"
        _link_only(floor)
    else:
        floor.location.z = floor_z
        floor.hide_render = False
        floor.hide_viewport = False
    floor.data.materials.clear()
    floor.data.materials.append(mat_floor)

    # 2. Subtle Store Back & Side Walls + Baseboard (adds realistic store depth & glass reflections)
    mat_wall = bpy.data.materials.get("Mat_Store_Wall")
    if mat_wall is None:
        mat_wall = bpy.data.materials.new("Mat_Store_Wall")
    mat_wall.use_nodes = True
    wnt = mat_wall.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputMaterial")
    wbsdf = wnt.nodes.new("ShaderNodeBsdfPrincipled")
    wbsdf.inputs["Base Color"].default_value = (0.58, 0.56, 0.52, 1.0)  # warm off-white retail wall
    wbsdf.inputs["Roughness"].default_value = 0.72
    wnt.links.new(wbsdf.outputs["BSDF"], wout.inputs["Surface"])

    wall_specs = [
        ("Store_Wall_Front", (0.0, -3.6, floor_z + 1.5), (math.radians(90), 0.0, 0.0), (6.0, 3.0, 1.0)),
        ("Store_Wall_Right", (2.4, -1.5, floor_z + 1.5), (math.radians(90), 0.0, math.radians(90)), (4.5, 3.0, 1.0)),
        ("Store_Wall_Left", (-2.4, -1.5, floor_z + 1.5), (math.radians(90), 0.0, math.radians(90)), (4.5, 3.0, 1.0)),
    ]
    for wname, wloc, wrot, wscale in wall_specs:
        wo = bpy.data.objects.get(wname)
        if wo is None:
            bpy.ops.mesh.primitive_plane_add(size=1.0, location=wloc, rotation=wrot)
            wo = bpy.context.active_object
            wo.name = wname
            wo.scale = wscale
            _link_only(wo)
        wo.data.materials.clear()
        wo.data.materials.append(mat_wall)

    # 3. Warm Convenience Store Ceiling Panel Light (casts authentic customer shadow onto tile floor!)
    cl = bpy.data.objects.get("Store_Ceiling_Warm")
    if cl is None:
        ld = bpy.data.lights.new("Store_Ceiling_Warm", type="AREA")
        ld.shape = "RECTANGLE"
        ld.size = 1.2
        ld.size_y = 0.6
        ld.energy = 65.0
        ld.color = (1.0, 0.87, 0.72)  # ~3900K warm retail ceiling light
        if hasattr(ld, "spread"):
            ld.spread = math.radians(115.0)
        cl = bpy.data.objects.new("Store_Ceiling_Warm", ld)
        cl.location = (0.05, -1.55, 2.55)
        cl.rotation_euler = Euler((math.radians(10.0), 0.0, 0.0), "XYZ")
        col.objects.link(cl)

    print(f"[Phase 1] Built 3D Convenience Store Box (floor_style={floor_style}, floor_z={floor_z:.3f}m).")
    return floor, cl


def randomize_store_environment(rng):
    """Per-frame store floor style & warm ceiling light randomization (cool cabinet vs warm store)."""
    style = rng.choice(["tile_light", "tile_warm_mall", "wood_store"])
    floor, cl = build_convenience_store_box(floor_style=style)
    if cl and cl.type == "LIGHT":
        cl.data.energy = rng.uniform(48.0, 88.0)
        # Warm retail range 3400K-4500K
        warm_t = rng.uniform(0.0, 1.0)
        cl.data.color = (1.0, 0.82 + 0.12 * warm_t, 0.64 + 0.22 * warm_t)
    return {"floor_style": style, "store_light_energy": round(cl.data.energy, 1) if cl else None}
