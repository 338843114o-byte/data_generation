"""Photorealistic Scene, Lighting, Glass, Store Environment & Character Helpers (Phase 1-3).

Designed for Blender 5.3 GPU server production (Cycles OptiX default, ~4-8 GB VRAM,
while remaining 100% compatible with fast local EEVEE preview).
"""
import os
import bpy
import math
from mathutils import Vector, Euler, Matrix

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
    scene.render.use_persistent_data = True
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

    apply_agx_color_management(scene, exposure=-0.28)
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
    bsdf.inputs["Base Color"].default_value = (0.93, 0.97, 0.96, 1.0)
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

        # Organic chilled condensation mist + faint customer smudge patches across glass
        mist_n = nt.nodes.new("ShaderNodeTexNoise")
        mist_n.inputs["Scale"].default_value = 5.5
        mist_n.inputs["Detail"].default_value = 5.0
        mist_n.inputs["Roughness"].default_value = 0.58
        nt.links.new(tc.outputs["Object"], mist_n.inputs["Vector"])

        smudge_n = nt.nodes.new("ShaderNodeTexNoise")
        smudge_n.inputs["Scale"].default_value = 3.2
        smudge_n.inputs["Detail"].default_value = 4.0
        nt.links.new(tc.outputs["Object"], smudge_n.inputs["Vector"])

        smudge_mr = nt.nodes.new("ShaderNodeMapRange")
        smudge_mr.clamp = True
        smudge_mr.inputs["From Min"].default_value = 0.50
        smudge_mr.inputs["From Max"].default_value = 0.76
        smudge_mr.inputs["To Min"].default_value = 0.0
        smudge_mr.inputs["To Max"].default_value = 0.115  # realistic chilled haze & faint customer touch smudges
        nt.links.new(smudge_n.outputs["Fac"], smudge_mr.inputs["Value"])

        edge_mul = nt.nodes.new("ShaderNodeMath")
        edge_mul.operation = "MULTIPLY"
        nt.links.new(edge_mr.outputs["Result"], edge_mul.inputs[0])
        nt.links.new(mist_n.outputs["Fac"], edge_mul.inputs[1])

        # Roughness: 0.018 clear + lived-in smudge haze -> up to 0.38 misty chilled frame edge
        rough_mr = nt.nodes.new("ShaderNodeMapRange")
        rough_mr.clamp = True
        rough_mr.inputs["From Min"].default_value = 0.0
        rough_mr.inputs["From Max"].default_value = 0.68
        rough_mr.inputs["To Min"].default_value = 0.018
        rough_mr.inputs["To Max"].default_value = 0.38
        nt.links.new(edge_mul.outputs["Value"], rough_mr.inputs["Value"])

        rough_add = nt.nodes.new("ShaderNodeMath")
        rough_add.operation = "ADD"
        rough_add.use_clamp = True
        nt.links.new(rough_mr.outputs["Result"], rough_add.inputs[0])
        nt.links.new(smudge_mr.outputs["Result"], rough_add.inputs[1])
        nt.links.new(rough_add.outputs["Value"], bsdf.inputs["Roughness"])

        # Double-pane insulated dark aluminum spacer rim right inside the outer 3% glass border
        spacer_mr = nt.nodes.new("ShaderNodeMapRange")
        spacer_mr.clamp = True
        spacer_mr.inputs["From Min"].default_value = 0.468
        spacer_mr.inputs["From Max"].default_value = 0.476
        spacer_mr.inputs["To Min"].default_value = 0.0
        spacer_mr.inputs["To Max"].default_value = 1.0
        nt.links.new(mx.outputs["Value"], spacer_mr.inputs["Value"])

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
        bump_str.inputs[1].default_value = 0.24
        nt.links.new(edge_mul.outputs["Value"], bump_str.inputs[0])

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.0015
        nt.links.new(bump_str.outputs["Value"], bump.inputs["Strength"])
        nt.links.new(drop_ramp.outputs["Color"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        # Blend double-pane metallic spacer bar into BSDF along outer 3% border
        spacer_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        spacer_bsdf.inputs["Base Color"].default_value = (0.13, 0.14, 0.15, 1.0)
        spacer_bsdf.inputs["Metallic"].default_value = 0.78
        spacer_bsdf.inputs["Roughness"].default_value = 0.28
        glass_or_spacer = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(spacer_mr.outputs["Result"], glass_or_spacer.inputs["Fac"])
        nt.links.new(bsdf.outputs["BSDF"], glass_or_spacer.inputs[1])
        nt.links.new(spacer_bsdf.outputs["BSDF"], glass_or_spacer.inputs[2])
        glass_surface_sock = glass_or_spacer.outputs["Shader"]
    else:
        bsdf.inputs["Roughness"].default_value = 0.015
        glass_surface_sock = bsdf.outputs["BSDF"]

    # Architectural Shadow-Ray Transparent Bypass (no dark shadows cast by glass!)
    lp = nt.nodes.new("ShaderNodeLightPath")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.98, 1.0, 0.99, 1.0)
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
    nt.links.new(glass_surface_sock, mix_sh.inputs[1])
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
    """Calibrate cabinet LED strips to authentic real-cooler interior exposure (moody shelf shadows, zero whiteout!)."""
    tuned = 0
    for o in bpy.data.objects:
        if o.type != "LIGHT" or o.data.type != "AREA":
            continue
        L = o.data
        if o.name.startswith("灯带补光"):
            L.energy = 11.8  # crisp directional cooler LED key light (gives real top-down finger & knuckle shadows!)
            L.size = 0.024
            L.size_y = 0.92
            if hasattr(L, "spread"):
                L.spread = math.radians(56.0)  # tighter overhead beam for authentic real-CCTV contrast
            L.color = (0.89, 0.95, 1.0)
            tuned += 1
        elif o.name == "FantaFill":
            L.energy = 0.7   # keep fill minimal so fingers & knuckles retain strong 3D shadow contrast
            if hasattr(L, "spread"):
                L.spread = math.radians(85.0)
            tuned += 1
    # Realistic frosted polycarbonate SMD LED strip (controlled 1.8 -> 4.2 brightness, zero milky glare blowout!)
    em_mat = bpy.data.materials.get("柜内灯带")
    if em_mat and em_mat.use_nodes:
        nt_em = em_mat.node_tree
        nt_em.nodes.clear()
        out_em = nt_em.nodes.new("ShaderNodeOutputMaterial")
        tc_em = nt_em.nodes.new("ShaderNodeTexCoord")
        wave = nt_em.nodes.new("ShaderNodeTexWave")
        wave.name = "_Sim2Real_LED_Dots"
        wave.wave_type = "BANDS"
        wave.bands_direction = "Z"
        wave.wave_profile = "SIN"
        wave.inputs["Scale"].default_value = 62.0
        wave.inputs["Distortion"].default_value = 0.0
        mr_em = nt_em.nodes.new("ShaderNodeMapRange")
        mr_em.clamp = True
        mr_em.inputs["From Min"].default_value = 0.0
        mr_em.inputs["From Max"].default_value = 1.0
        mr_em.inputs["To Min"].default_value = 1.80
        mr_em.inputs["To Max"].default_value = 4.20
        em_node = nt_em.nodes.new("ShaderNodeEmission")
        em_node.inputs["Color"].default_value = (0.89, 0.955, 1.0, 1.0)
        nt_em.links.new(tc_em.outputs["Generated"], wave.inputs["Vector"])
        nt_em.links.new(wave.outputs["Fac"], mr_em.inputs["Value"])
        nt_em.links.new(mr_em.outputs["Result"], em_node.inputs["Strength"])
        nt_em.links.new(em_node.outputs["Emission"], out_em.inputs["Surface"])
    print(f"[Phase 1] Tuned {tuned} cabinet LED lights (energy=11.8, 56 deg beam, FantaFill=0.7, crisp overhead contrast).")


def _build_slotted_pilaster_rail_material():
    """Brushed galvanized steel vertical shelf-clip pilaster track with stamped rectangular slot cutouts."""
    mat = bpy.data.materials.get("_Cab_Slotted_Steel_Rail")
    if mat is None:
        mat = bpy.data.materials.new("_Cab_Slotted_Steel_Rail")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.84

    tc = nt.nodes.new("ShaderNodeTexCoord")
    # Brick texture creates authentic repeating vertical stamped shelf-clip slots along Z (~18mm pitch)
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 28.0, 42.0)
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Color1"].default_value = (0.04, 0.045, 0.05, 1.0)    # dark recessed rectangular slot hole
    brick.inputs["Color2"].default_value = (0.04, 0.045, 0.05, 1.0)
    brick.inputs["Mortar"].default_value = (0.52, 0.55, 0.58, 1.0)     # brushed steel surround
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Mortar Size"].default_value = 0.36
    brick.inputs["Mortar Smooth"].default_value = 0.05
    brick.inputs["Brick Width"].default_value = 0.45
    brick.inputs["Row Height"].default_value = 0.55

    # Brushed steel grain along Z
    mp_br = nt.nodes.new("ShaderNodeMapping")
    mp_br.inputs["Scale"].default_value = (60.0, 60.0, 4.0)
    br_n = nt.nodes.new("ShaderNodeTexNoise")
    br_n.inputs["Scale"].default_value = 14.0
    br_n.inputs["Detail"].default_value = 6.0
    r_mr = nt.nodes.new("ShaderNodeMapRange")
    r_mr.clamp = True
    r_mr.inputs["From Min"].default_value = 0.25
    r_mr.inputs["From Max"].default_value = 0.75
    r_mr.inputs["To Min"].default_value = 0.22
    r_mr.inputs["To Max"].default_value = 0.40

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.045
    mul_ao = nt.nodes.new("ShaderNodeMix")
    mul_ao.data_type = "RGBA"
    mul_ao.blend_type = "MULTIPLY"
    mul_ao.inputs["Factor"].default_value = 0.38

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.45
    bump.inputs["Distance"].default_value = 0.0025

    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], mul_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mul_ao.inputs["B"])
    nt.links.new(mul_ao.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(tc.outputs["Object"], mp_br.inputs["Vector"])
    nt.links.new(mp_br.outputs["Vector"], br_n.inputs["Vector"])
    nt.links.new(br_n.outputs["Fac"], r_mr.inputs["Value"])
    nt.links.new(r_mr.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _build_cabinet_rubber_gasket_material():
    """Ribbed dark-grey magnetic EPDM fridge door seal rubber."""
    mat = bpy.data.materials.get("_Cab_Door_Gasket_Rubber")
    if mat is None:
        mat = bpy.data.materials.new("_Cab_Door_Gasket_Rubber")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.11, 0.115, 0.12, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.78

    tc = nt.nodes.new("ShaderNodeTexCoord")
    rib = nt.nodes.new("ShaderNodeTexWave")
    rib.wave_type = "BANDS"
    rib.bands_direction = "Y"
    rib.inputs["Scale"].default_value = 18.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.002
    nt.links.new(tc.outputs["Object"], rib.inputs["Vector"])
    nt.links.new(rib.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _build_door_gasket_and_handle_details():
    """Add ribbed magnetic rubber gasket along right door inner frame + brushed silver grab handle on outer face.
    Parented strictly to 右玻璃门_滑杆驱动 so they swing 100% locked with the door & NEVER collide with hands/products!
    """
    driver = bpy.data.objects.get("右玻璃门_滑杆驱动")
    if driver is None or bpy.data.objects.get("_Cab_DoorHandle_R") is not None:
        return 0
    import bmesh
    from mathutils import Matrix

    def _add_parented_box(name, local_center, local_size, mat, bevel_w=0.002):
        me = bpy.data.meshes.new(name + "_Mesh")
        bm_d = bmesh.new()
        bmesh.ops.create_cube(bm_d, size=1.0)
        for v in bm_d.verts:
            v.co.x = v.co.x * local_size[0] + local_center[0]
            v.co.y = v.co.y * local_size[1] + local_center[1]
            v.co.z = v.co.z * local_size[2] + local_center[2]
        bm_d.to_mesh(me)
        bm_d.free()
        o = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(o)
        o.parent = driver
        o.matrix_parent_inverse = Matrix.Identity(4)
        o.color = (0.0, 0.0, 0.0, 1.0)
        o.data.materials.append(mat)
        if bevel_w > 0:
            bv = o.modifiers.new("Bevel", "BEVEL")
            bv.width = bevel_w
            bv.segments = 2
        for p in o.data.polygons:
            p.use_smooth = True
        return o

    # Measure right door frame in driver's LOCAL space so placements are exact at ANY hinge rotation angle!
    M_inv = driver.matrix_world.inverted()
    frame_objs = [bpy.data.objects.get(n) for n in ("右门上横框", "右门下横框", "右门左竖框", "右门右竖框")]
    frame_objs = [o for o in frame_objs if o is not None]
    if len(frame_objs) < 4:
        return 0
    xs, ys, zs = [], [], []
    for fo in frame_objs:
        for c in fo.bound_box:
            p = M_inv @ (fo.matrix_world @ Vector(c))
            xs.append(p.x); ys.append(p.y); zs.append(p.z)
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    z_min, z_max = min(zs), max(zs)
    cx, cz = 0.5 * (x_min + x_max), 0.5 * (z_min + z_max)
    w_x, h_z = (x_max - x_min), (z_max - z_min)

    gasket_mat = _build_cabinet_rubber_gasket_material()
    # Flush 10mm ribbed rubber magnetic seal along the cabinet-facing (+Y) inner perimeter of right glass door
    y_in = y_max + 0.004
    created = 0
    for nm, loc, sz in [
        ("_Cab_DoorGasket_Top", (cx, y_in, z_max - 0.012), (w_x - 0.016, 0.010, 0.016)),
        ("_Cab_DoorGasket_Bot", (cx, y_in, z_min + 0.012), (w_x - 0.016, 0.010, 0.016)),
        ("_Cab_DoorGasket_L",   (x_min + 0.012, y_in, cz), (0.016, 0.010, h_z - 0.016)),
        ("_Cab_DoorGasket_R",   (x_max - 0.012, y_in, cz), (0.016, 0.010, h_z - 0.016)),
    ]:
        _add_parented_box(nm, loc, sz, gasket_mat, bevel_w=0.002)
        created += 1

    # Brushed commercial metallic grab handle strictly on the OUTER (-Y) face of the free edge (x_min)
    handle_mat = bpy.data.materials.get("_Cab_Handle_Anodized")
    if handle_mat is None:
        handle_mat = bpy.data.materials.new("_Cab_Handle_Anodized")
    handle_mat.use_nodes = True
    nt_h = handle_mat.node_tree
    nt_h.nodes.clear()
    out_h = nt_h.nodes.new("ShaderNodeOutputMaterial")
    bsdf_h = nt_h.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_h.inputs["Base Color"].default_value = (0.42, 0.44, 0.46, 1.0)
    bsdf_h.inputs["Metallic"].default_value = 0.78
    bsdf_h.inputs["Roughness"].default_value = 0.36
    nt_h.links.new(bsdf_h.outputs["BSDF"], out_h.inputs["Surface"])

    # Determine which vertical edge is farthest from hinge (handle goes on free edge, outside -Y face!)
    hinge = bpy.data.objects.get("右玻璃门_旋转开关")
    hx_loc = (M_inv @ hinge.matrix_world.translation).x if hinge is not None else x_max
    x_handle = (x_min + 0.020) if abs(x_min - hx_loc) > abs(x_max - hx_loc) else (x_max - 0.020)
    y_out = y_min - 0.032
    z_mid = z_min + 0.54 * h_z
    _add_parented_box("_Cab_DoorHandle_R",      (x_handle, y_out, z_mid),        (0.018, 0.014, 0.34), handle_mat, bevel_w=0.004)
    _add_parented_box("_Cab_DoorHandle_Post_T", (x_handle, y_min - 0.016, z_mid + 0.145), (0.018, 0.032, 0.020), handle_mat, bevel_w=0.002)
    _add_parented_box("_Cab_DoorHandle_Post_B", (x_handle, y_min - 0.016, z_mid - 0.145), (0.018, 0.032, 0.020), handle_mat, bevel_w=0.002)
    created += 3
    return created


def apply_cabinet_wear_and_dirt(skip_names=None):
    """Upgrade vending cooler cabinet to commercial appliance realism (strictly cabinet-only; zero impact on
    products, person, floors, or collision bounds!):
      1. Rounded epoxy-coated steel wire shelves (Bevel + Coat + weld-joint AO on L1..L5 & 防护栏)
      2. Stamped slotted galvanized steel pilaster tracks on 左侧前部卡槽导轨*
      3. Industrial powder-coated cold-rolled steel inner liner (orange-peel micro-bump + smudge roughness + AO)
      4. Brushed anodized dark aluminum door frames (Bevel + directional brushed grain + scratches)
      5. Ribbed magnetic rubber door gasket + commercial brushed-silver outer grab handle on right door
    """
    skip_names = set(skip_names or ())

    # 1) Bevel & smooth wire shelf bars + guard rails + door frame bars so edges catch real metallic speculars!
    beveled_wires = 0
    beveled_frames = 0
    slotted_rails = 0
    rail_mat = _build_slotted_pilaster_rail_material()
    for o in bpy.data.objects:
        if o.type != "MESH" or o.name in skip_names or o.name in GLASS_NAMES:
            continue
        if o.name.startswith(("Store_", "Object_", "A_Pose", "棱角球", "Acc_", "_Cab_")):
            continue
        is_wire = (o.name[:2] in ("L1", "L2", "L3", "L4", "L5") and ("横向" in o.name or "纵向" in o.name)) or o.name.startswith("防护栏")
        is_frame = o.name.startswith(("右门", "左门")) and ("框" in o.name)
        is_rail = ("卡槽导轨" in o.name)

        if is_wire and o.modifiers.get("_CabWireBevel") is None:
            bv = o.modifiers.new("_CabWireBevel", "BEVEL")
            bv.width = 0.0022
            bv.segments = 2
            bv.limit_method = "ANGLE"
            for p in o.data.polygons:
                p.use_smooth = True
            beveled_wires += 1
        elif is_frame and o.modifiers.get("_CabFrameBevel") is None:
            bv = o.modifiers.new("_CabFrameBevel", "BEVEL")
            bv.width = 0.0024
            bv.segments = 2
            bv.limit_method = "ANGLE"
            for p in o.data.polygons:
                p.use_smooth = True
            beveled_frames += 1

        if is_rail:
            if len(o.data.materials) == 0:
                o.data.materials.append(rail_mat)
            else:
                o.data.materials[0] = rail_mat
            slotted_rails += 1

    # 2) Rebuild core cabinet opaque materials with real industrial appliance shaders
    # 2A: Lived-in epoxy-coated steel wire shelves (白色货架金属 — worn & scuffed by thousands of bottles!)
    m_wire = bpy.data.materials.get("白色货架金属")
    if m_wire and m_wire.use_nodes and m_wire.node_tree.nodes.get("_Sim2Real_CabinetAO") is None:
        nt = m_wire.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Metallic"].default_value = 0.12
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.24
            bsdf.inputs["Coat Roughness"].default_value = 0.24

        tc = nt.nodes.new("ShaderNodeTexCoord")
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.name = "_Sim2Real_CabinetAO"
        ao.samples = 8
        ao.inputs["Distance"].default_value = 0.048

        scuff = nt.nodes.new("ShaderNodeTexNoise")
        scuff.inputs["Scale"].default_value = 22.0
        scuff.inputs["Detail"].default_value = 7.0
        scuff.inputs["Roughness"].default_value = 0.65
        col_mr = nt.nodes.new("ShaderNodeMapRange")
        col_mr.clamp = True
        col_mr.inputs["From Min"].default_value = 0.28
        col_mr.inputs["From Max"].default_value = 0.72
        col_mr.inputs["To Min"].default_value = 0.62   # visible bottle-sliding grey-brown scuffs
        col_mr.inputs["To Max"].default_value = 1.0

        mul_ao = nt.nodes.new("ShaderNodeMix")
        mul_ao.data_type = "RGBA"
        mul_ao.blend_type = "MULTIPLY"
        mul_ao.inputs["Factor"].default_value = 0.56   # deeper weld-joint grime & shadow
        mul_ao.inputs["A"].default_value = (0.55, 0.57, 0.585, 1.0)  # aged commercial off-white steel wire
        mul_sc = nt.nodes.new("ShaderNodeMix")
        mul_sc.data_type = "RGBA"
        mul_sc.blend_type = "MULTIPLY"
        mul_sc.inputs["Factor"].default_value = 0.52

        r_mr = nt.nodes.new("ShaderNodeMapRange")
        r_mr.clamp = True
        r_mr.inputs["From Min"].default_value = 0.25
        r_mr.inputs["From Max"].default_value = 0.75
        r_mr.inputs["To Min"].default_value = 0.28
        r_mr.inputs["To Max"].default_value = 0.54

        micro = nt.nodes.new("ShaderNodeTexNoise")
        micro.inputs["Scale"].default_value = 220.0
        micro.inputs["Detail"].default_value = 5.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.075
        bump.inputs["Distance"].default_value = 0.0012

        nt.links.new(ao.outputs["AO"], mul_ao.inputs["B"])
        nt.links.new(tc.outputs["Object"], scuff.inputs["Vector"])
        nt.links.new(scuff.outputs["Fac"], col_mr.inputs["Value"])
        nt.links.new(mul_ao.outputs["Result"], mul_sc.inputs["A"])
        nt.links.new(col_mr.outputs["Result"], mul_sc.inputs["B"])
        nt.links.new(mul_sc.outputs["Result"], bsdf.inputs["Base Color"])
        nt.links.new(scuff.outputs["Fac"], r_mr.inputs["Value"])
        nt.links.new(r_mr.outputs["Result"], bsdf.inputs["Roughness"])
        nt.links.new(tc.outputs["Object"], micro.inputs["Vector"])
        nt.links.new(micro.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 2B: Weathered commercial painted steel inner liner (白色内壁板 — realistic scuffs, dust & joint grime!)
    m_wall = bpy.data.materials.get("白色内壁板")
    if m_wall and m_wall.use_nodes and m_wall.node_tree.nodes.get("_Sim2Real_CabinetAO") is None:
        nt = m_wall.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Metallic"].default_value = 0.06
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.16
            bsdf.inputs["Coat Roughness"].default_value = 0.32

        tc = nt.nodes.new("ShaderNodeTexCoord")
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.name = "_Sim2Real_CabinetAO"
        ao.samples = 8
        ao.inputs["Distance"].default_value = 0.088

        # Dual-scale weathering: macro water-stain / dust blotches + fine horizontal/vertical wipe & bottle scuffs
        mp_st = nt.nodes.new("ShaderNodeMapping")
        mp_st.inputs["Scale"].default_value = (10.0, 10.0, 3.0)
        st_n = nt.nodes.new("ShaderNodeTexNoise")
        st_n.inputs["Scale"].default_value = 4.5
        st_n.inputs["Detail"].default_value = 7.0
        st_n.inputs["Roughness"].default_value = 0.65
        st_mr = nt.nodes.new("ShaderNodeMapRange")
        st_mr.clamp = True
        st_mr.inputs["From Min"].default_value = 0.28
        st_mr.inputs["From Max"].default_value = 0.74
        st_mr.inputs["To Min"].default_value = 0.64   # clearly visible lived-in stain/scuff variation
        st_mr.inputs["To Max"].default_value = 1.0

        r_mr = nt.nodes.new("ShaderNodeMapRange")
        r_mr.clamp = True
        r_mr.inputs["From Min"].default_value = 0.26
        r_mr.inputs["From Max"].default_value = 0.74
        r_mr.inputs["To Min"].default_value = 0.28
        r_mr.inputs["To Max"].default_value = 0.58

        mul_ao = nt.nodes.new("ShaderNodeMix")
        mul_ao.data_type = "RGBA"
        mul_ao.blend_type = "MULTIPLY"
        mul_ao.inputs["Factor"].default_value = 0.58   # strong corner & panel seam darkening
        mul_ao.inputs["A"].default_value = (0.52, 0.545, 0.555, 1.0)  # aged off-white liner (no showroom white!)
        mul_st = nt.nodes.new("ShaderNodeMix")
        mul_st.data_type = "RGBA"
        mul_st.blend_type = "MULTIPLY"
        mul_st.inputs["Factor"].default_value = 0.56

        # Sheet-metal orange-peel + fine scratch scuffs bump
        peel = nt.nodes.new("ShaderNodeTexNoise")
        peel.inputs["Scale"].default_value = 180.0
        peel.inputs["Detail"].default_value = 6.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.085
        bump.inputs["Distance"].default_value = 0.0014

        nt.links.new(ao.outputs["AO"], mul_ao.inputs["B"])
        nt.links.new(tc.outputs["Object"], mp_st.inputs["Vector"])
        nt.links.new(mp_st.outputs["Vector"], st_n.inputs["Vector"])
        nt.links.new(st_n.outputs["Fac"], st_mr.inputs["Value"])
        nt.links.new(mul_ao.outputs["Result"], mul_st.inputs["A"])
        nt.links.new(st_mr.outputs["Result"], mul_st.inputs["B"])
        nt.links.new(mul_st.outputs["Result"], bsdf.inputs["Base Color"])
        nt.links.new(st_n.outputs["Fac"], r_mr.inputs["Value"])
        nt.links.new(r_mr.outputs["Result"], bsdf.inputs["Roughness"])
        nt.links.new(tc.outputs["Object"], peel.inputs["Vector"])
        nt.links.new(peel.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 2C: Weathered brushed dark anodized aluminum door frames & base (黑色边框 — finger wear & dust!)
    m_blk = bpy.data.materials.get("黑色边框")
    if m_blk and m_blk.use_nodes and m_blk.node_tree.nodes.get("_Sim2Real_CabinetAO") is None:
        nt = m_blk.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Metallic"].default_value = 0.52

        tc = nt.nodes.new("ShaderNodeTexCoord")
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.name = "_Sim2Real_CabinetAO"
        ao.samples = 8
        ao.inputs["Distance"].default_value = 0.06

        mp_br = nt.nodes.new("ShaderNodeMapping")
        mp_br.inputs["Scale"].default_value = (42.0, 42.0, 4.0)
        br_n = nt.nodes.new("ShaderNodeTexNoise")
        br_n.inputs["Scale"].default_value = 12.0
        br_n.inputs["Detail"].default_value = 7.0

        r_mr = nt.nodes.new("ShaderNodeMapRange")
        r_mr.clamp = True
        r_mr.inputs["From Min"].default_value = 0.24
        r_mr.inputs["From Max"].default_value = 0.78
        r_mr.inputs["To Min"].default_value = 0.30
        r_mr.inputs["To Max"].default_value = 0.58

        mul_ao = nt.nodes.new("ShaderNodeMix")
        mul_ao.data_type = "RGBA"
        mul_ao.blend_type = "MULTIPLY"
        mul_ao.inputs["Factor"].default_value = 0.48
        mul_ao.inputs["A"].default_value = (0.042, 0.045, 0.050, 1.0)

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.09
        bump.inputs["Distance"].default_value = 0.0012

        nt.links.new(ao.outputs["AO"], mul_ao.inputs["B"])
        nt.links.new(mul_ao.outputs["Result"], bsdf.inputs["Base Color"])
        nt.links.new(tc.outputs["Object"], mp_br.inputs["Vector"])
        nt.links.new(mp_br.outputs["Vector"], br_n.inputs["Vector"])
        nt.links.new(br_n.outputs["Fac"], r_mr.inputs["Value"])
        nt.links.new(r_mr.outputs["Result"], bsdf.inputs["Roughness"])
        nt.links.new(br_n.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 3) Apply subtle AO grime to any remaining secondary cabinet materials (e.g. 侧板贴图)
    touched = set(("白色货架金属", "白色内壁板", "黑色边框"))
    for o in bpy.data.objects:
        if o.type != "MESH" or o.name in skip_names or o.name in GLASS_NAMES:
            continue
        if o.name.startswith(("Store_", "Object_", "A_Pose", "棱角球", "Acc_", "_Cab_")):
            continue
        for slot in o.material_slots:
            mat = slot.material
            if not mat or not mat.use_nodes or mat.name in touched:
                continue
            lname = mat.name.lower()
            if "玻璃" in mat.name or "灯" in mat.name or "glass" in lname or "skin" in lname or "rail" in lname:
                continue
            nt = mat.node_tree
            if nt.nodes.get("_Sim2Real_CabinetAO") is not None:
                continue
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            bc = bsdf.inputs.get("Base Color")
            if bc is None:
                continue
            ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
            ao.name = "_Sim2Real_CabinetAO"
            ao.samples = 8
            ao.inputs["Distance"].default_value = 0.045
            mul_ao = nt.nodes.new("ShaderNodeMix")
            mul_ao.data_type = "RGBA"
            mul_ao.blend_type = "MULTIPLY"
            mul_ao.inputs["Factor"].default_value = 0.28
            if bc.is_linked:
                nt.links.new(bc.links[0].from_socket, mul_ao.inputs["A"])
            else:
                mul_ao.inputs["A"].default_value = tuple(bc.default_value)
            nt.links.new(ao.outputs["AO"], mul_ao.inputs["B"])
            nt.links.new(mul_ao.outputs["Result"], bc)
            touched.add(mat.name)

    # 4) Build magnetic rubber door gasket & brushed commercial outer door handle on right door
    trim_cnt = _build_door_gasket_and_handle_details()
    print(
        f"[Sim2Real] Upgraded cabinet realism: {beveled_wires} wire bars beveled, "
        f"{beveled_frames} frame bars beveled, {slotted_rails} slotted steel rails, "
        f"{trim_cnt} door gasket/handle trims, {len(touched)} cabinet shaders."
    )
    return len(touched)


def _detect_character_shoe_z():
    """Find exact world Z of lowest character shoe/foot vertex so store floor touches soles cleanly."""
    rig = bpy.data.objects.get("MPFB_Rig")
    min_z = None
    if rig:
        for o in bpy.data.objects:
            if o.type != "MESH" or o.parent != rig or o.hide_render:
                continue
            if o.parent_type == "BONE" or o.name.startswith("Acc_"):
                continue
            for corner in o.bound_box:
                wz = (o.matrix_world @ Vector(corner)).z
                if min_z is None or wz < min_z:
                    min_z = wz
    if min_z is None:
        return -0.056
    return float(min_z)


def _load_image_cached(path, colorspace="sRGB"):
    """Load an image texture once into bpy.data.images (reused across frames for zero RAM leak)."""
    abs_p = os.path.abspath(path)
    for im in bpy.data.images:
        if im.filepath and os.path.abspath(bpy.path.abspath(im.filepath)) == abs_p:
            if hasattr(im, "colorspace_settings"):
                im.colorspace_settings.name = colorspace
            return im
    im = bpy.data.images.load(abs_p, check_existing=True)
    if hasattr(im, "colorspace_settings"):
        im.colorspace_settings.name = colorspace
    return im


def _discover_pbr_sets(subdir):
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", subdir))
    if not os.path.isdir(root):
        return {}
    out = {}
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d):
            continue
        files = {}
        for k in ("diff", "nor_gl", "rough"):
            for ext in (".jpg", ".png", ".exr"):
                p = os.path.join(d, k + ext)
                if os.path.isfile(p):
                    files[k] = p
                    break
        if "diff" in files:
            out[name] = files
    return out


def build_convenience_store_box(floor_style="tile_light", floor_z=None, floor_yaw_deg=0.0, floor_offset=(0.0, 0.0)):
    """Build a lightweight 3D convenience-store room outside the vending cabinet:
      - Real 2K photogrammetry-scanned PBR store floors (assets/pbr_floors/) OR procedural epoxy/warning tiles
      - Matte retail walls pushed far outside camera FOV (zero fake left glass door!)
      - Warm 3800K store ceiling area light (cool-cabinet vs warm-store contrast + crisp real foot shadows)
    All store meshes get color=(0,0,0,1) so instance masks treat them as background ID=0.
    """
    if floor_z is None:
        existing_floor = bpy.data.objects.get("Store_Floor_Proxy")
        if existing_floor is not None:
            floor_z = float(existing_floor.location.z)
        else:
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

    # 1. Real 2K Scanned PBR or procedural store floor shader
    mat_floor = bpy.data.materials.get("Mat_Store_Floor")
    if mat_floor is None:
        mat_floor = bpy.data.materials.new("Mat_Store_Floor")
    mat_floor.use_nodes = True
    nt = mat_floor.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    pbr_floors = _discover_pbr_sets("pbr_floors")
    if floor_style.startswith("pbr:") and floor_style[4:] in pbr_floors:
        pbr_name = floor_style[4:]
        pm = pbr_floors[pbr_name]
        mp = nt.nodes.new("ShaderNodeMapping")
        # Store_Floor_Proxy has 6m base plane * scale(2,2,1) -> 12m; Object coords are in local [-3,+3] -> 1 unit = 2m world!
        tile_rep = 0.85 if ("wood" in pbr_name or "laminate" in pbr_name) else (0.72 if "concrete" in pbr_name else 0.95)
        mp.inputs["Scale"].default_value = (tile_rep, tile_rep, 1.0)
        mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(floor_yaw_deg))
        mp.inputs["Location"].default_value = (float(floor_offset[0]), float(floor_offset[1]), 0.0)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

        t_diff = nt.nodes.new("ShaderNodeTexImage")
        t_diff.image = _load_image_cached(pm["diff"], "sRGB")
        t_diff.extension = "REPEAT"
        nt.links.new(mp.outputs["Vector"], t_diff.inputs["Vector"])

        # Subtle real-world foot-traffic wear/grime modulation & slightly darker convenience-store tone
        hsv_f = nt.nodes.new("ShaderNodeHueSaturation")
        hsv_f.inputs["Saturation"].default_value = 0.88
        hsv_f.inputs["Value"].default_value = 0.72
        n_wear = nt.nodes.new("ShaderNodeTexNoise")
        n_wear.inputs["Scale"].default_value = 1.6
        n_wear.inputs["Detail"].default_value = 5.0
        ramp_w = nt.nodes.new("ShaderNodeValToRGB")
        ramp_w.color_ramp.elements[0].position = 0.30
        ramp_w.color_ramp.elements[0].color = (0.72, 0.71, 0.68, 1.0)
        ramp_w.color_ramp.elements[1].position = 0.72
        ramp_w.color_ramp.elements[1].color = (1.04, 1.03, 1.01, 1.0)
        mix_w = nt.nodes.new("ShaderNodeMix")
        mix_w.data_type = "RGBA"
        mix_w.blend_type = "MULTIPLY"
        mix_w.inputs["Factor"].default_value = 0.55

        nt.links.new(t_diff.outputs["Color"], hsv_f.inputs["Color"])
        nt.links.new(tc.outputs["Object"], n_wear.inputs["Vector"])
        nt.links.new(n_wear.outputs["Fac"], ramp_w.inputs["Fac"])
        nt.links.new(hsv_f.outputs["Color"], mix_w.inputs["A"])
        nt.links.new(ramp_w.outputs["Color"], mix_w.inputs["B"])
        nt.links.new(mix_w.outputs["Result"], bsdf.inputs["Base Color"])

        is_glossy_tile = any(k in pbr_name for k in ("tile", "marble", "terrazzo", "laminate"))
        if "rough" in pm:
            t_r = nt.nodes.new("ShaderNodeTexImage")
            t_r.image = _load_image_cached(pm["rough"], "Non-Color")
            t_r.extension = "REPEAT"
            nt.links.new(mp.outputs["Vector"], t_r.inputs["Vector"])
            mr_r = nt.nodes.new("ShaderNodeMapRange")
            mr_r.clamp = True
            mr_r.inputs["To Min"].default_value = 0.14 if is_glossy_tile else 0.42
            mr_r.inputs["To Max"].default_value = 0.46 if is_glossy_tile else 0.88
            nt.links.new(t_r.outputs["Color"], mr_r.inputs["Value"])
            nt.links.new(mr_r.outputs["Result"], bsdf.inputs["Roughness"])
        else:
            bsdf.inputs["Roughness"].default_value = 0.28 if is_glossy_tile else 0.65

        if "nor_gl" in pm:
            t_n = nt.nodes.new("ShaderNodeTexImage")
            t_n.image = _load_image_cached(pm["nor_gl"], "Non-Color")
            t_n.extension = "REPEAT"
            nt.links.new(mp.outputs["Vector"], t_n.inputs["Vector"])
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.inputs["Strength"].default_value = 0.65 if is_glossy_tile else 0.90
            nt.links.new(t_n.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.16 if is_glossy_tile else 0.02
            bsdf.inputs["Coat Roughness"].default_value = 0.22

    elif floor_style == "dirty_concrete":
        # Multi-scale concrete aggregate + dark oil/water grime blotches + rough pitted bump
        n_base = nt.nodes.new("ShaderNodeTexNoise")
        n_base.inputs["Scale"].default_value = 2.8
        n_base.inputs["Detail"].default_value = 10.0
        n_base.inputs["Roughness"].default_value = 0.72
        n_grit = nt.nodes.new("ShaderNodeTexNoise")
        n_grit.inputs["Scale"].default_value = 26.0
        n_grit.inputs["Detail"].default_value = 8.0
        n_stain = nt.nodes.new("ShaderNodeTexNoise")
        n_stain.inputs["Scale"].default_value = 1.4
        n_stain.inputs["Detail"].default_value = 5.0

        ramp_c = nt.nodes.new("ShaderNodeValToRGB")
        ramp_c.color_ramp.elements[0].position = 0.28
        ramp_c.color_ramp.elements[0].color = (0.11, 0.11, 0.105, 1.0)
        ramp_c.color_ramp.elements[1].position = 0.74
        ramp_c.color_ramp.elements[1].color = (0.28, 0.275, 0.26, 1.0)

        ramp_st = nt.nodes.new("ShaderNodeValToRGB")
        ramp_st.color_ramp.elements[0].position = 0.42
        ramp_st.color_ramp.elements[0].color = (0.55, 0.53, 0.48, 1.0)
        ramp_st.color_ramp.elements[1].position = 0.68
        ramp_st.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

        mix_st = nt.nodes.new("ShaderNodeMix")
        mix_st.data_type = "RGBA"
        mix_st.blend_type = "MULTIPLY"
        mix_st.inputs["Factor"].default_value = 0.75

        mr_r = nt.nodes.new("ShaderNodeMapRange")
        mr_r.clamp = True
        mr_r.inputs["From Min"].default_value = 0.25
        mr_r.inputs["From Max"].default_value = 0.75
        mr_r.inputs["To Min"].default_value = 0.48
        mr_r.inputs["To Max"].default_value = 0.92

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.22
        bump.inputs["Distance"].default_value = 0.004

        nt.links.new(tc.outputs["Object"], n_base.inputs["Vector"])
        nt.links.new(tc.outputs["Object"], n_grit.inputs["Vector"])
        nt.links.new(tc.outputs["Object"], n_stain.inputs["Vector"])
        nt.links.new(n_base.outputs["Fac"], ramp_c.inputs["Fac"])
        nt.links.new(n_stain.outputs["Fac"], ramp_st.inputs["Fac"])
        nt.links.new(ramp_c.outputs["Color"], mix_st.inputs["A"])
        nt.links.new(ramp_st.outputs["Color"], mix_st.inputs["B"])
        nt.links.new(mix_st.outputs["Result"], bsdf.inputs["Base Color"])
        nt.links.new(n_base.outputs["Fac"], mr_r.inputs["Value"])
        nt.links.new(mr_r.outputs["Result"], bsdf.inputs["Roughness"])
        nt.links.new(n_grit.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    elif floor_style == "green_epoxy":
        # Industrial glossy green epoxy with worn scuff streaks, dust mottling & subtle expansion seams
        brick = nt.nodes.new("ShaderNodeTexBrick")
        brick.offset = 0.0
        brick.inputs["Scale"].default_value = 1.0
        brick.inputs["Brick Width"].default_value = 1.80
        brick.inputs["Row Height"].default_value = 1.80
        brick.inputs["Mortar Size"].default_value = 0.004
        brick.inputs["Color1"].default_value = (0.07, 0.20, 0.13, 1.0)
        brick.inputs["Color2"].default_value = (0.06, 0.18, 0.12, 1.0)
        brick.inputs["Mortar"].default_value = (0.025, 0.06, 0.04, 1.0)

        n_wear = nt.nodes.new("ShaderNodeTexNoise")
        n_wear.inputs["Scale"].default_value = 2.4
        n_wear.inputs["Detail"].default_value = 7.0
        n_wear.inputs["Roughness"].default_value = 0.65
        n_scuff = nt.nodes.new("ShaderNodeTexNoise")
        n_scuff.inputs["Scale"].default_value = 16.0
        n_scuff.inputs["Detail"].default_value = 6.0

        ramp_w = nt.nodes.new("ShaderNodeValToRGB")
        ramp_w.color_ramp.elements[0].position = 0.30
        ramp_w.color_ramp.elements[0].color = (0.62, 0.65, 0.60, 1.0)
        ramp_w.color_ramp.elements[1].position = 0.72
        ramp_w.color_ramp.elements[1].color = (1.05, 1.02, 0.98, 1.0)

        mix_c = nt.nodes.new("ShaderNodeMix")
        mix_c.data_type = "RGBA"
        mix_c.blend_type = "MULTIPLY"
        mix_c.inputs["Factor"].default_value = 0.65

        mr_r = nt.nodes.new("ShaderNodeMapRange")
        mr_r.clamp = True
        mr_r.inputs["From Min"].default_value = 0.28
        mr_r.inputs["From Max"].default_value = 0.72
        mr_r.inputs["To Min"].default_value = 0.12
        mr_r.inputs["To Max"].default_value = 0.48

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.07
        bump.inputs["Distance"].default_value = 0.002

        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.55
            bsdf.inputs["Coat Roughness"].default_value = 0.18

        nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
        nt.links.new(tc.outputs["Object"], n_wear.inputs["Vector"])
        nt.links.new(tc.outputs["Object"], n_scuff.inputs["Vector"])
        nt.links.new(n_wear.outputs["Fac"], ramp_w.inputs["Fac"])
        nt.links.new(brick.outputs["Color"], mix_c.inputs["A"])
        nt.links.new(ramp_w.outputs["Color"], mix_c.inputs["B"])
        nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])
        nt.links.new(n_wear.outputs["Fac"], mr_r.inputs["Value"])
        nt.links.new(mr_r.outputs["Result"], bsdf.inputs["Roughness"])
        nt.links.new(n_scuff.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    elif floor_style == "terrazzo_store":
        # Authentic convenience-store speckled terrazzo tiles (Voronoi mineral chips + tile joints)
        brick = nt.nodes.new("ShaderNodeTexBrick")
        brick.offset = 0.0
        brick.inputs["Scale"].default_value = 1.0
        brick.inputs["Brick Width"].default_value = 0.60
        brick.inputs["Row Height"].default_value = 0.60
        brick.inputs["Mortar Size"].default_value = 0.004
        brick.inputs["Color1"].default_value = (0.34, 0.33, 0.31, 1.0)
        brick.inputs["Color2"].default_value = (0.30, 0.29, 0.27, 1.0)
        brick.inputs["Mortar"].default_value = (0.12, 0.12, 0.11, 1.0)

        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.inputs["Scale"].default_value = 48.0
        ramp_chip = nt.nodes.new("ShaderNodeValToRGB")
        ramp_chip.color_ramp.elements[0].position = 0.25
        ramp_chip.color_ramp.elements[0].color = (0.14, 0.14, 0.15, 1.0)
        e_mid = ramp_chip.color_ramp.elements.new(0.55)
        e_mid.color = (0.34, 0.33, 0.31, 1.0)
        ramp_chip.color_ramp.elements[2].position = 0.80
        ramp_chip.color_ramp.elements[2].color = (0.58, 0.56, 0.52, 1.0)

        mix_t = nt.nodes.new("ShaderNodeMix")
        mix_t.data_type = "RGBA"
        mix_t.inputs["Factor"].default_value = 0.45

        n_r = nt.nodes.new("ShaderNodeTexNoise")
        n_r.inputs["Scale"].default_value = 4.0
        n_r.inputs["Detail"].default_value = 5.0
        mr_r = nt.nodes.new("ShaderNodeMapRange")
        mr_r.clamp = True
        mr_r.inputs["To Min"].default_value = 0.16
        mr_r.inputs["To Max"].default_value = 0.38

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.06
        bump.inputs["Distance"].default_value = 0.002

        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.35
            bsdf.inputs["Coat Roughness"].default_value = 0.15

        nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
        nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
        nt.links.new(vor.outputs["Color"], ramp_chip.inputs["Fac"])
        nt.links.new(brick.outputs["Color"], mix_t.inputs["A"])
        nt.links.new(ramp_chip.outputs["Color"], mix_t.inputs["B"])
        nt.links.new(mix_t.outputs["Result"], bsdf.inputs["Base Color"])
        nt.links.new(tc.outputs["Object"], n_r.inputs["Vector"])
        nt.links.new(n_r.outputs["Fac"], mr_r.inputs["Value"])
        nt.links.new(mr_r.outputs["Result"], bsdf.inputs["Roughness"])
        nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    else:
        # Tile / Brick / Wood presets with strong realistic surface wear, grime patches & micro-bump
        brick = nt.nodes.new("ShaderNodeTexBrick")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        grain_map = nt.nodes.new("ShaderNodeMapping")
        grain_n = nt.nodes.new("ShaderNodeTexNoise")
        stain_n = nt.nodes.new("ShaderNodeTexNoise")
        col_mix = nt.nodes.new("ShaderNodeMix")
        col_mix.data_type = "RGBA"
        stain_mix = nt.nodes.new("ShaderNodeMix")
        stain_mix.data_type = "RGBA"
        map_r = nt.nodes.new("ShaderNodeMapRange")
        bump = nt.nodes.new("ShaderNodeBump")

        presets = {
            "tile_light": {
                "scale": 1.0, "w": 0.60, "h": 0.60, "offset": 0.0, "mortar": 0.005,
                "c1": (0.36, 0.36, 0.35, 1.0), "c2": (0.30, 0.30, 0.29, 1.0), "cm": (0.11, 0.11, 0.11, 1.0),
                "r_min": 0.16, "r_max": 0.40, "coat": 0.28, "grain_scale": (5.0, 5.0, 5.0), "grain_mix": 0.24, "bump": 0.07,
            },
            "tile_warm_mall": {
                "scale": 1.0, "w": 0.60, "h": 0.60, "offset": 0.0, "mortar": 0.005,
                "c1": (0.38, 0.33, 0.27, 1.0), "c2": (0.31, 0.27, 0.22, 1.0), "cm": (0.11, 0.10, 0.09, 1.0),
                "r_min": 0.15, "r_max": 0.38, "coat": 0.30, "grain_scale": (4.5, 4.5, 4.5), "grain_mix": 0.26, "bump": 0.07,
            },
            "wood_store": {
                "scale": 1.0, "w": 1.10, "h": 0.18, "offset": 0.5, "mortar": 0.004,
                "c1": (0.26, 0.17, 0.10, 1.0), "c2": (0.18, 0.11, 0.07, 1.0), "cm": (0.05, 0.03, 0.02, 1.0),
                "r_min": 0.24, "r_max": 0.52, "coat": 0.18, "grain_scale": (1.4, 20.0, 4.0), "grain_mix": 0.36, "bump": 0.09,
            },
            "outdoor_brick": {
                "scale": 1.0, "w": 0.22, "h": 0.11, "offset": 0.5, "mortar": 0.009,
                "c1": (0.24, 0.23, 0.22, 1.0), "c2": (0.16, 0.155, 0.145, 1.0), "cm": (0.06, 0.07, 0.055, 1.0),
                "r_min": 0.58, "r_max": 0.92, "coat": 0.0, "grain_scale": (9.0, 9.0, 9.0), "grain_mix": 0.48, "bump": 0.24,
            },
            "tile_warning_tape": {
                "scale": 1.0, "w": 0.60, "h": 0.60, "offset": 0.0, "mortar": 0.005,
                "c1": (0.28, 0.29, 0.28, 1.0), "c2": (0.23, 0.24, 0.23, 1.0), "cm": (0.09, 0.09, 0.09, 1.0),
                "r_min": 0.22, "r_max": 0.48, "coat": 0.16, "grain_scale": (5.5, 5.5, 5.5), "grain_mix": 0.30, "bump": 0.08,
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
        grain_n.inputs["Detail"].default_value = 7.0
        grain_n.inputs["Roughness"].default_value = 0.68
        col_mix.blend_type = "MULTIPLY"
        col_mix.inputs["Factor"].default_value = pr["grain_mix"]

        stain_n.inputs["Scale"].default_value = 1.6
        stain_n.inputs["Detail"].default_value = 4.0
        stain_mix.blend_type = "MULTIPLY"
        stain_mix.inputs["Factor"].default_value = 0.28

        noise.inputs["Scale"].default_value = 5.5
        noise.inputs["Detail"].default_value = 6.0
        map_r.inputs["To Min"].default_value = pr["r_min"]
        map_r.inputs["To Max"].default_value = pr["r_max"]

        bump.inputs["Strength"].default_value = pr["bump"]
        bump.inputs["Distance"].default_value = 0.003
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = pr["coat"]
            bsdf.inputs["Coat Roughness"].default_value = 0.16

        nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
        nt.links.new(tc.outputs["Object"], grain_map.inputs["Vector"])
        nt.links.new(grain_map.outputs["Vector"], grain_n.inputs["Vector"])
        nt.links.new(tc.outputs["Object"], stain_n.inputs["Vector"])
        nt.links.new(brick.outputs["Color"], col_mix.inputs["A"])
        nt.links.new(grain_n.outputs["Color"], col_mix.inputs["B"])
        nt.links.new(col_mix.outputs["Result"], stain_mix.inputs["A"])
        nt.links.new(stain_n.outputs["Color"], stain_mix.inputs["B"])
        nt.links.new(stain_mix.outputs["Result"], bsdf.inputs["Base Color"])
        nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], map_r.inputs["Value"])
        nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])
        nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Universal lived-in convenience-store doorway wear, dust & foot-traffic scuff overlay
    # (Shader-only across ALL 12 floor styles: zero extra geometry, zero fake props, zero mask/shoe impact!)
    try:
        geom_w = nt.nodes.new("ShaderNodeNewGeometry")
        sep_w = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(geom_w.outputs["Position"], sep_w.inputs["Vector"])

        # Doorway high-traffic wear zone centered around customer stance & kickplate (world Y in [-1.55, -0.35])
        y_prox = nt.nodes.new("ShaderNodeMapRange")
        y_prox.clamp = True
        y_prox.inputs["From Min"].default_value = -1.55
        y_prox.inputs["From Max"].default_value = -0.35
        y_prox.inputs["To Min"].default_value = 0.25
        y_prox.inputs["To Max"].default_value = 1.0
        nt.links.new(sep_w.outputs["Y"], y_prox.inputs["Value"])

        # Multi-scale organic grime blotches + directional shoe-scuff streaks
        n_grime = nt.nodes.new("ShaderNodeTexNoise")
        n_grime.inputs["Scale"].default_value = 2.6
        n_grime.inputs["Detail"].default_value = 8.0
        n_grime.inputs["Roughness"].default_value = 0.68
        nt.links.new(geom_w.outputs["Position"], n_grime.inputs["Vector"])

        scuff_mp = nt.nodes.new("ShaderNodeMapping")
        scuff_mp.inputs["Scale"].default_value = (14.0, 4.5, 1.0)
        scuff_mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(24.0))
        nt.links.new(geom_w.outputs["Position"], scuff_mp.inputs["Vector"])
        n_scuff = nt.nodes.new("ShaderNodeTexNoise")
        n_scuff.inputs["Scale"].default_value = 1.8
        n_scuff.inputs["Detail"].default_value = 6.0
        n_scuff.inputs["Roughness"].default_value = 0.62
        nt.links.new(scuff_mp.outputs["Vector"], n_scuff.inputs["Vector"])

        ramp_g = nt.nodes.new("ShaderNodeValToRGB")
        ramp_g.color_ramp.elements[0].position = 0.30
        ramp_g.color_ramp.elements[0].color = (0.64, 0.63, 0.60, 1.0)
        ramp_g.color_ramp.elements[1].position = 0.70
        ramp_g.color_ramp.elements[1].color = (1.02, 1.01, 0.99, 1.0)
        nt.links.new(n_grime.outputs["Fac"], ramp_g.inputs["Fac"])

        ramp_s = nt.nodes.new("ShaderNodeValToRGB")
        ramp_s.color_ramp.elements[0].position = 0.56
        ramp_s.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
        ramp_s.color_ramp.elements[1].position = 0.76
        ramp_s.color_ramp.elements[1].color = (0.68, 0.67, 0.64, 1.0)
        nt.links.new(n_scuff.outputs["Fac"], ramp_s.inputs["Fac"])

        mix_gs = nt.nodes.new("ShaderNodeMix")
        mix_gs.data_type = "RGBA"
        mix_gs.blend_type = "MULTIPLY"
        mix_gs.inputs["Factor"].default_value = 0.85
        nt.links.new(ramp_g.outputs["Color"], mix_gs.inputs["A"])
        nt.links.new(ramp_s.outputs["Color"], mix_gs.inputs["B"])

        grime_fac = nt.nodes.new("ShaderNodeMath")
        grime_fac.operation = "MULTIPLY"
        grime_fac.inputs[1].default_value = 0.62
        nt.links.new(y_prox.outputs["Result"], grime_fac.inputs[0])

        bc_in = bsdf.inputs["Base Color"]
        if bc_in.is_linked:
            orig_bc_sock = bc_in.links[0].from_socket
            nt.links.remove(bc_in.links[0])
            mix_bc = nt.nodes.new("ShaderNodeMix")
            mix_bc.data_type = "RGBA"
            mix_bc.blend_type = "MULTIPLY"
            nt.links.new(grime_fac.outputs["Value"], mix_bc.inputs["Factor"])
            nt.links.new(orig_bc_sock, mix_bc.inputs["A"])
            nt.links.new(mix_gs.outputs["Result"], mix_bc.inputs["B"])
            nt.links.new(mix_bc.outputs["Result"], bc_in)

        scuff_r = nt.nodes.new("ShaderNodeMapRange")
        scuff_r.clamp = True
        scuff_r.inputs["From Min"].default_value = 0.35
        scuff_r.inputs["From Max"].default_value = 0.78
        scuff_r.inputs["To Min"].default_value = 0.04
        scuff_r.inputs["To Max"].default_value = 0.24
        nt.links.new(n_grime.outputs["Fac"], scuff_r.inputs["Value"])

        r_in = bsdf.inputs["Roughness"]
        if r_in.is_linked:
            orig_r_sock = r_in.links[0].from_socket
            nt.links.remove(r_in.links[0])
            add_r = nt.nodes.new("ShaderNodeMath")
            add_r.operation = "ADD"
            add_r.use_clamp = True
            nt.links.new(orig_r_sock, add_r.inputs[0])
            nt.links.new(scuff_r.outputs["Result"], add_r.inputs[1])
            nt.links.new(add_r.outputs["Value"], r_in)
        else:
            r_in.default_value = min(0.95, float(r_in.default_value) + 0.14)
    except Exception as _e:
        print(f"[Phase 1] Warning: universal floor wear overlay skipped: {_e}")

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Floor plane centered in front of cabinet (12m wide -> continuous open store floor, ZERO fake side wall edge in FOV!)
    floor = bpy.data.objects.get("Store_Floor_Proxy")
    if floor is None:
        bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, -2.5, floor_z))
        floor = bpy.context.active_object
        floor.name = "Store_Floor_Proxy"
        _link_only(floor)
    else:
        floor.location.z = floor_z
        floor.scale = (2.0, 2.0, 1.0)
        floor.hide_render = False
        floor.hide_viewport = False
    floor.data.materials.clear()
    floor.data.materials.append(mat_floor)

    # 2. Far Store Walls (pushed well outside camera FOV -> natural glass reflections without fake side walls/doors!)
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
        ("Store_Wall_Front", (0.0, -6.0, floor_z + 1.8), (math.radians(90), 0.0, 0.0), (12.0, 3.6, 1.0)),
        ("Store_Wall_Right", (5.2, -2.5, floor_z + 1.8), (math.radians(90), 0.0, math.radians(90)), (8.0, 3.6, 1.0)),
        ("Store_Wall_Left", (-5.2, -2.5, floor_z + 1.8), (math.radians(90), 0.0, math.radians(90)), (8.0, 3.6, 1.0)),
    ]
    for wname, wloc, wrot, wscale in wall_specs:
        wo = bpy.data.objects.get(wname)
        if wo is None:
            bpy.ops.mesh.primitive_plane_add(size=1.0, location=wloc, rotation=wrot)
            wo = bpy.context.active_object
            wo.name = wname
            wo.scale = wscale
            _link_only(wo)
        else:
            wo.location = wloc
            wo.scale = wscale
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

    # 4. Optional yellow floor warning tape strip for tile_warning_tape preset
    tape = bpy.data.objects.get("Store_Prop_WarningTape")
    if floor_style == "tile_warning_tape":
        if tape is None:
            bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, -0.78, floor_z + 0.002))
            tape = bpy.context.active_object
            tape.name = "Store_Prop_WarningTape"
            tape.scale = (2.2, 0.06, 1.0)
            _link_only(tape)
            m_tape = _make_simple_mat("Mat_Store_WarningTape", (0.78, 0.60, 0.06), roughness=0.42)
            tape.data.materials.append(m_tape)
        tape.location.z = floor_z + 0.002
        tape.hide_render = False
        tape.hide_viewport = False
    elif tape is not None:
        tape.hide_render = True
        tape.hide_viewport = True

    print(f"[Phase 1] Built 3D Convenience Store Box (floor_style={floor_style}, floor_z={floor_z:.3f}m).")
    return floor, cl


def _ensure_store_corner_props(floor_z):
    """Build realistic retail clutter props INSIDE the camera's visible exterior floor FOV (ID=0 background).

    Camera visible exterior floor: top-right open area is X in [-1.35, -0.58], Y in [-1.25, -0.48].
    Customer stands near X in [-0.30, +0.25], Y in [-1.05, -0.65], so X <= -0.68 stays 100% clear of shoes!
    """
    import bmesh as _bmesh

    col = bpy.data.collections.get("Store_Environment")
    if col is None:
        return {}

    def _finish_prop(name, mesh, loc, mat):
        obj = bpy.data.objects.new(name, mesh)
        col.objects.link(obj)
        obj.location = loc
        obj.color = (0.0, 0.0, 0.0, 1.0)
        obj.data.materials.append(mat)
        return obj

    props = {}

    # 1. Plastic 4-legged stool (authentic Chinese convenience-store / canteen plastic stool)
    stool = bpy.data.objects.get("Store_Prop_PlasticStool")
    if stool is None:
        bm_o = _bmesh.new()
        # Seat top (28x28x3cm at z=0.44m)
        r_top = _bmesh.ops.create_cube(bm_o, size=1.0)
        for v in r_top["verts"]:
            v.co = Vector((v.co.x * 0.28, v.co.y * 0.28, v.co.z * 0.032 + 0.435))
        # 4 slightly splayed legs
        for sx in (-1, 1):
            for sy in (-1, 1):
                r_leg = _bmesh.ops.create_cube(bm_o, size=1.0)
                for v in r_leg["verts"]:
                    t = (v.co.z + 0.5)  # 0 at bottom, 1 at top
                    ox = sx * (0.135 - 0.025 * t)
                    oy = sy * (0.135 - 0.025 * t)
                    v.co = Vector((v.co.x * 0.030 + ox, v.co.y * 0.030 + oy, t * 0.43))
        m_s = bpy.data.meshes.new("Store_Prop_PlasticStool_Mesh")
        bm_o.to_mesh(m_s)
        bm_o.free()
        stool = _finish_prop(
            "Store_Prop_PlasticStool", m_s, (-0.98, -0.88, floor_z),
            _make_simple_mat("Mat_Store_PlasticStool", (0.52, 0.11, 0.10), roughness=0.38, coat=0.25),
        )
    else:
        stool.location.z = floor_z
    props["stool"] = stool

    # 2. Ribbed dark entrance/anti-slip floor mat right under/in front of customer feet
    mat_obj = bpy.data.objects.get("Store_Prop_FloorMat")
    if mat_obj is None:
        bm_o = _bmesh.new()
        r_m = _bmesh.ops.create_cube(bm_o, size=1.0)
        for v in r_m["verts"]:
            v.co = Vector((v.co.x * 0.92, v.co.y * 0.58, v.co.z * 0.006 + 0.003))
        m_m = bpy.data.meshes.new("Store_Prop_FloorMat_Mesh")
        bm_o.to_mesh(m_m)
        bm_o.free()
        mat_obj = _finish_prop(
            "Store_Prop_FloorMat", m_m, (-0.12, -0.86, floor_z),
            _make_simple_mat("Mat_Store_FloorMat", (0.075, 0.078, 0.085), roughness=0.88),
        )
    else:
        mat_obj.location.z = floor_z
    props["floor_mat"] = mat_obj

    # 3. Compact tapered store trash bin in top-right open floor corner
    bin_obj = bpy.data.objects.get("Store_Prop_TrashBin")
    if bin_obj is None:
        bm_o = _bmesh.new()
        _bmesh.ops.create_cone(
            bm_o, cap_ends=True, cap_tris=False, segments=24,
            radius1=0.115, radius2=0.145, depth=0.34,
        )
        for v in bm_o.verts:
            v.co.z += 0.17
        m_b = bpy.data.meshes.new("Store_Prop_TrashBin_Mesh")
        bm_o.to_mesh(m_b)
        bm_o.free()
        m_b.polygons.foreach_set("use_smooth", [True] * len(m_b.polygons))
        bin_obj = _finish_prop(
            "Store_Prop_TrashBin", m_b, (-1.12, -0.62, floor_z),
            _make_simple_mat("Mat_Store_TrashBin", (0.20, 0.22, 0.24), roughness=0.52),
        )
    else:
        bin_obj.location.z = floor_z
    props["trash_bin"] = bin_obj

    # 4. Hollow retail basket/crate sitting near outer right edge (muted dark grey-blue, realistic rim)
    crate_obj = bpy.data.objects.get("Store_Prop_Crate")
    if crate_obj is None:
        bm_o = _bmesh.new()
        # Bottom slab + 4 thin side walls -> looks like an authentic open retail crate from top-down camera!
        r_bot = _bmesh.ops.create_cube(bm_o, size=1.0)
        for v in r_bot["verts"]:
            v.co = Vector((v.co.x * 0.42, v.co.y * 0.30, v.co.z * 0.02 + 0.01))
        for sy in (-0.142, 0.142):
            r_w = _bmesh.ops.create_cube(bm_o, size=1.0)
            for v in r_w["verts"]:
                v.co = Vector((v.co.x * 0.42, v.co.y * 0.016 + sy, v.co.z * 0.22 + 0.11))
        for sx in (-0.202, 0.202):
            r_w = _bmesh.ops.create_cube(bm_o, size=1.0)
            for v in r_w["verts"]:
                v.co = Vector((v.co.x * 0.016 + sx, v.co.y * 0.30, v.co.z * 0.22 + 0.11))
        m_c = bpy.data.meshes.new("Store_Prop_Crate_Mesh")
        bm_o.to_mesh(m_c)
        bm_o.free()
        crate_obj = _finish_prop(
            "Store_Prop_Crate", m_c, (-1.26, -1.10, floor_z),
            _make_simple_mat("Mat_Store_Crate", (0.10, 0.15, 0.24), roughness=0.52),
        )
    else:
        crate_obj.location.z = floor_z
    props["crate"] = crate_obj

    return props


def randomize_store_environment(rng, enable_props=False):
    """Per-frame 3D floor (84% real 2K scanned PBR) & real CCTV 'bright cooler vs dim exterior' lighting."""
    pbr_floors = _discover_pbr_sets("pbr_floors")
    if pbr_floors and rng.random() < 0.84:
        style = "pbr:" + rng.choice(sorted(pbr_floors.keys()))
    else:
        style = rng.choice(["green_epoxy", "tile_warning_tape", "dirty_concrete"])
    floor_yaw = rng.choice([0.0, 90.0, 180.0, 270.0]) + rng.uniform(-6.0, 6.0)
    floor_off = (rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8))
    floor, cl = build_convenience_store_box(floor_style=style, floor_yaw_deg=floor_yaw, floor_offset=floor_off)
    # Calibrated to train_split1/: 70% dim/moody exterior vs bright cool LED cabinet interior!
    lighting_mode = rng.choices(
        ["dim_convenience", "night_dark", "cool_supermarket", "warm_daylight"],
        weights=[0.42, 0.28, 0.20, 0.10], k=1,
    )[0]
    hdri_mult = 0.30
    if cl and cl.type == "LIGHT":
        if lighting_mode == "night_dark":
            cl.data.energy = rng.uniform(3.0, 9.0)
            hdri_mult = rng.uniform(0.05, 0.14)
            cl.data.color = (0.88, 0.88, 0.92)
        elif lighting_mode == "dim_convenience":
            cl.data.energy = rng.uniform(11.0, 26.0)
            hdri_mult = rng.uniform(0.15, 0.34)
            cl.data.color = (0.92, 0.94, 0.98)
        elif lighting_mode == "cool_supermarket":
            cl.data.energy = rng.uniform(34.0, 58.0)
            hdri_mult = rng.uniform(0.42, 0.68)
            cl.data.color = (0.92, 0.96, 1.0)
        else:
            cl.data.energy = rng.uniform(50.0, 78.0)
            hdri_mult = rng.uniform(0.58, 0.88)
            cl.data.color = (1.0, 0.94, 0.86)

    # Ensure any previously built exterior clutter props stay strictly hidden when enable_props=False
    for nm in ("Store_Prop_PlasticStool", "Store_Prop_FloorMat", "Store_Prop_TrashBin", "Store_Prop_Crate",
               "Store_Prop_Stool", "Store_Prop_SideTable"):
        obj = bpy.data.objects.get(nm)
        if obj is not None:
            obj.hide_render = True
            obj.hide_viewport = True

    return {
        "floor_style": style,
        "lighting_mode": lighting_mode,
        "hdri_mult": round(hdri_mult, 2),
        "store_light_energy": round(cl.data.energy, 1) if cl else None,
        "corner_props": [],
    }


# ---------------------------------------------------------------------------
# Phase 2.1: East Asian Hand Skin (RANDOM_WALK_SKIN + AO Creases + Mottling + Lunula Nails)
# ---------------------------------------------------------------------------
def _enrich_bsdf_skin_base_color(nt, bsdf):
    """Inject realistic East Asian CCTV skin tone, self-only anatomical AO creases,
    subcutaneous mottling/pigmentation/veins, spatially varying matte-satin roughness,
    and 1080p-visible multi-scale epidermal micro-bump (fixes smooth glossy CG plastic skin!)."""
    existing_ao = nt.nodes.get("_Phase2_SkinAO")
    if existing_ao is not None:
        existing_ao.only_local = True
        existing_ao.inputs["Distance"].default_value = 0.011
        existing_broad = nt.nodes.get("_Phase2_SkinAOBroad")
        if existing_broad is not None:
            existing_broad.only_local = True
            existing_broad.inputs["Distance"].default_value = 0.036
        return
    bc_inp = bsdf.inputs.get("Base Color")
    if not bc_inp or not bc_inp.is_linked:
        return
    src_socket = bc_inp.links[0].from_socket

    # 0. Calibrate overly pale/pinkish MPFB2 diffuse toward natural East Asian CCTV skin
    hsv_tone = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_tone.name = "_Phase2_SkinToneCalib"
    hsv_tone.inputs["Hue"].default_value = 0.504
    hsv_tone.inputs["Saturation"].default_value = 0.94
    hsv_tone.inputs["Value"].default_value = 0.82
    nt.links.new(src_socket, hsv_tone.inputs["Color"])
    base_col_sock = hsv_tone.outputs["Color"]

    # 1a. Self-only finger-web & crease AO (only_local=True -> NEVER paints artificial black borders against products!)
    ao_tight = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_tight.name = "_Phase2_SkinAO"
    ao_tight.samples = 16
    ao_tight.only_local = True
    ao_tight.inputs["Distance"].default_value = 0.011

    hsv_crease = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_crease.inputs["Hue"].default_value = 0.484
    hsv_crease.inputs["Saturation"].default_value = 1.28
    hsv_crease.inputs["Value"].default_value = 0.54

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"

    # 1b. Self-only broad sculptural AO (only_local=True -> natural palm-cup & tendon depth without contact halos)
    ao_broad = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_broad.name = "_Phase2_SkinAOBroad"
    ao_broad.samples = 16
    ao_broad.only_local = True
    ao_broad.inputs["Distance"].default_value = 0.036

    hsv_broad = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_broad.inputs["Hue"].default_value = 0.495
    hsv_broad.inputs["Saturation"].default_value = 1.08
    hsv_broad.inputs["Value"].default_value = 0.80

    mix_ao_broad = nt.nodes.new("ShaderNodeMix")
    mix_ao_broad.data_type = "RGBA"

    # 2. Subcutaneous blood-tone mottling + medium pigmentation grain (breaks flat uniform CG paint)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n_mottle = nt.nodes.new("ShaderNodeTexNoise")
    n_mottle.inputs["Scale"].default_value = 16.0
    n_mottle.inputs["Detail"].default_value = 4.0

    hsv_mottle = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_mottle.inputs["Hue"].default_value = 0.489
    hsv_mottle.inputs["Saturation"].default_value = 1.16
    hsv_mottle.inputs["Value"].default_value = 0.92

    mr_mottle = nt.nodes.new("ShaderNodeMapRange")
    mr_mottle.clamp = True
    mr_mottle.inputs["From Min"].default_value = 0.28
    mr_mottle.inputs["From Max"].default_value = 0.72
    mr_mottle.inputs["To Min"].default_value = 0.0
    mr_mottle.inputs["To Max"].default_value = 0.24

    mix_mottle = nt.nodes.new("ShaderNodeMix")
    mix_mottle.data_type = "RGBA"

    n_pigment = nt.nodes.new("ShaderNodeTexNoise")
    n_pigment.inputs["Scale"].default_value = 54.0
    n_pigment.inputs["Detail"].default_value = 5.0
    n_pigment.inputs["Roughness"].default_value = 0.65

    hsv_pigment = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_pigment.inputs["Hue"].default_value = 0.506
    hsv_pigment.inputs["Saturation"].default_value = 1.08
    hsv_pigment.inputs["Value"].default_value = 0.88

    mr_pigment = nt.nodes.new("ShaderNodeMapRange")
    mr_pigment.clamp = True
    mr_pigment.inputs["From Min"].default_value = 0.35
    mr_pigment.inputs["From Max"].default_value = 0.78
    mr_pigment.inputs["To Min"].default_value = 0.0
    mr_pigment.inputs["To Max"].default_value = 0.14

    mix_pigment = nt.nodes.new("ShaderNodeMix")
    mix_pigment.data_type = "RGBA"

    # 3. Subtle dorsal cool-olive vein undertone (8% max weight)
    n_vein = nt.nodes.new("ShaderNodeTexNoise")
    n_vein.inputs["Scale"].default_value = 12.0
    n_vein.inputs["Detail"].default_value = 4.5
    n_vein.inputs["Distortion"].default_value = 0.6
    mr_vein = nt.nodes.new("ShaderNodeMapRange")
    mr_vein.clamp = True
    mr_vein.inputs["From Min"].default_value = 0.55
    mr_vein.inputs["From Max"].default_value = 0.77
    mr_vein.inputs["To Min"].default_value = 0.0
    mr_vein.inputs["To Max"].default_value = 0.08
    hsv_vein = nt.nodes.new("ShaderNodeHueSaturation")
    hsv_vein.inputs["Hue"].default_value = 0.532
    hsv_vein.inputs["Saturation"].default_value = 0.90
    hsv_vein.inputs["Value"].default_value = 0.86
    mix_vein = nt.nodes.new("ShaderNodeMix")
    mix_vein.data_type = "RGBA"

    nt.links.new(base_col_sock, hsv_crease.inputs["Color"])
    nt.links.new(ao_tight.outputs["AO"], mix_ao.inputs["Factor"])
    nt.links.new(hsv_crease.outputs["Color"], mix_ao.inputs["A"])
    nt.links.new(base_col_sock, mix_ao.inputs["B"])

    nt.links.new(mix_ao.outputs["Result"], hsv_broad.inputs["Color"])
    nt.links.new(ao_broad.outputs["AO"], mix_ao_broad.inputs["Factor"])
    nt.links.new(hsv_broad.outputs["Color"], mix_ao_broad.inputs["A"])
    nt.links.new(mix_ao.outputs["Result"], mix_ao_broad.inputs["B"])

    nt.links.new(tc.outputs["Object"], n_mottle.inputs["Vector"])
    nt.links.new(n_mottle.outputs["Fac"], mr_mottle.inputs["Value"])
    nt.links.new(mix_ao_broad.outputs["Result"], hsv_mottle.inputs["Color"])
    nt.links.new(mr_mottle.outputs["Result"], mix_mottle.inputs["Factor"])
    nt.links.new(mix_ao_broad.outputs["Result"], mix_mottle.inputs["A"])
    nt.links.new(hsv_mottle.outputs["Color"], mix_mottle.inputs["B"])

    nt.links.new(tc.outputs["Object"], n_pigment.inputs["Vector"])
    nt.links.new(n_pigment.outputs["Fac"], mr_pigment.inputs["Value"])
    nt.links.new(mix_mottle.outputs["Result"], hsv_pigment.inputs["Color"])
    nt.links.new(mr_pigment.outputs["Result"], mix_pigment.inputs["Factor"])
    nt.links.new(mix_mottle.outputs["Result"], mix_pigment.inputs["A"])
    nt.links.new(hsv_pigment.outputs["Color"], mix_pigment.inputs["B"])

    nt.links.new(tc.outputs["Object"], n_vein.inputs["Vector"])
    nt.links.new(n_vein.outputs["Fac"], mr_vein.inputs["Value"])
    nt.links.new(mix_pigment.outputs["Result"], hsv_vein.inputs["Color"])
    nt.links.new(mr_vein.outputs["Result"], mix_vein.inputs["Factor"])
    nt.links.new(mix_pigment.outputs["Result"], mix_vein.inputs["A"])
    nt.links.new(hsv_vein.outputs["Color"], mix_vein.inputs["B"])

    nt.links.new(mix_vein.outputs["Result"], bc_inp)

    # 4. ACTUALLY WIRE spatially varying matte-satin skin roughness (0.48..0.68 + rougher crevices).
    #    Previously guarded by `not r_inp.is_linked`, which skipped completely because MPFB2 links Group Input.Roughness!
    r_inp = bsdf.inputs.get("Roughness")
    if r_inp is not None and not nt.nodes.get("_Phase2_SkinRoughMap"):
        for lnk in list(r_inp.links):
            nt.links.remove(lnk)
        n_r_broad = nt.nodes.new("ShaderNodeTexNoise")
        n_r_broad.inputs["Scale"].default_value = 24.0
        n_r_broad.inputs["Detail"].default_value = 4.5
        n_r_fine = nt.nodes.new("ShaderNodeTexNoise")
        n_r_fine.inputs["Scale"].default_value = 115.0
        n_r_fine.inputs["Detail"].default_value = 6.0
        n_r_fine.inputs["Roughness"].default_value = 0.65

        r_mix = nt.nodes.new("ShaderNodeMath")
        r_mix.operation = "MULTIPLY_ADD"
        r_mix.inputs[1].default_value = 0.65  # 0.65 * broad + 0.35 * fine (scaled below)
        r_fine_w = nt.nodes.new("ShaderNodeMath")
        r_fine_w.operation = "MULTIPLY"
        r_fine_w.inputs[1].default_value = 0.35

        mr_r = nt.nodes.new("ShaderNodeMapRange")
        mr_r.name = "_Phase2_SkinRoughMap"
        mr_r.clamp = True
        mr_r.inputs["From Min"].default_value = 0.25
        mr_r.inputs["From Max"].default_value = 0.75
        mr_r.inputs["To Min"].default_value = 0.48   # satin knuckle crests / fingertip pads
        mr_r.inputs["To Max"].default_value = 0.68   # matte dry dorsal hand & forearm skin

        # Deep AO creases are slightly more matte (+0.07) to eliminate shiny shadows in finger webs
        crevice_add = nt.nodes.new("ShaderNodeMapRange")
        crevice_add.clamp = True
        crevice_add.inputs["From Min"].default_value = 0.0
        crevice_add.inputs["From Max"].default_value = 1.0
        crevice_add.inputs["To Min"].default_value = 0.07
        crevice_add.inputs["To Max"].default_value = 0.0

        r_final = nt.nodes.new("ShaderNodeMath")
        r_final.operation = "ADD"
        r_final.use_clamp = True

        nt.links.new(tc.outputs["Object"], n_r_broad.inputs["Vector"])
        nt.links.new(tc.outputs["Object"], n_r_fine.inputs["Vector"])
        nt.links.new(n_r_fine.outputs["Fac"], r_fine_w.inputs[0])
        nt.links.new(n_r_broad.outputs["Fac"], r_mix.inputs[0])
        nt.links.new(r_fine_w.outputs["Value"], r_mix.inputs[2])
        nt.links.new(r_mix.outputs["Value"], mr_r.inputs["Value"])
        nt.links.new(ao_tight.outputs["AO"], crevice_add.inputs["Value"])
        nt.links.new(mr_r.outputs["Result"], r_final.inputs[0])
        nt.links.new(crevice_add.outputs["Result"], r_final.inputs[1])
        nt.links.new(r_final.outputs["Value"], r_inp)

    # 5. Multi-scale epidermal pores + dorsal skin grain & micro-wrinkle bump (visible at 1080p CCTV!)
    nor_inp = bsdf.inputs.get("Normal")
    if nor_inp is not None and not nt.nodes.get("_Phase2_SkinMicroBump"):
        n_pore = nt.nodes.new("ShaderNodeTexNoise")
        n_pore.inputs["Scale"].default_value = 210.0
        n_pore.inputs["Detail"].default_value = 7.0
        n_pore.inputs["Roughness"].default_value = 0.68
        n_fold = nt.nodes.new("ShaderNodeTexNoise")
        n_fold.inputs["Scale"].default_value = 52.0
        n_fold.inputs["Detail"].default_value = 5.0
        n_fold.inputs["Distortion"].default_value = 1.4
        mix_h = nt.nodes.new("ShaderNodeMath")
        mix_h.operation = "MULTIPLY_ADD"
        mix_h.inputs[1].default_value = 0.55
        bump = nt.nodes.new("ShaderNodeBump")
        bump.name = "_Phase2_SkinMicroBump"
        bump.inputs["Strength"].default_value = 0.28
        bump.inputs["Distance"].default_value = 0.0014
        nt.links.new(tc.outputs["Object"], n_pore.inputs["Vector"])
        nt.links.new(tc.outputs["Object"], n_fold.inputs["Vector"])
        nt.links.new(n_pore.outputs["Fac"], mix_h.inputs[0])
        nt.links.new(n_fold.outputs["Fac"], mix_h.inputs[2])
        nt.links.new(mix_h.outputs["Value"], bump.inputs["Height"])
        if nor_inp.is_linked:
            nt.links.new(nor_inp.links[0].from_socket, bump.inputs["Normal"])
        nt.links.new(bump.outputs["Normal"], nor_inp)


def upgrade_character_skin_and_nails_phase2(basemesh, engine="CYCLES"):
    """Upgrade MPFB2 East Asian skin & nails to authentic matte-satin Cycles RANDOM_WALK_SKIN
    with decoupled nail node group, dual-scale AO creases, real roughness variation & micro-bump."""
    # First decouple nail materials from the shared MPFB_Human.body node group so skin roughness/pores
    # NEVER leak onto fingernails and nail clearcoat/specular stays cleanly separated!
    for slot in basemesh.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes:
            continue
        if "nail" in mat.name.lower():
            grp_node = next((n for n in mat.node_tree.nodes if n.type == "GROUP" and n.node_tree), None)
            if grp_node and grp_node.node_tree.users > 1:
                grp_node.node_tree = grp_node.node_tree.copy()
                grp_node.node_tree.name = f"{mat.name}_Group"

    upgraded_groups = set()
    for slot in basemesh.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes:
            continue
        is_nail = ("nail" in mat.name.lower())
        nt = mat.node_tree
        grp_node = next((n for n in nt.nodes if n.type == "GROUP" and n.node_tree), None)

        if is_nail and grp_node:
            # Natural unpolished keratin nails (NOT glossy plastic salon acrylics!)
            if "Roughness" in grp_node.inputs:
                grp_node.inputs["Roughness"].default_value = 0.24
            if "Clearcoat" in grp_node.inputs:
                grp_node.inputs["Clearcoat"].default_value = 0.42
            if "Clearcoat Roughness" in grp_node.inputs:
                grp_node.inputs["Clearcoat Roughness"].default_value = 0.14
            if "Pore strength" in grp_node.inputs:
                grp_node.inputs["Pore strength"].default_value = 0.01
            if "SSS strength" in grp_node.inputs:
                grp_node.inputs["SSS strength"].default_value = 0.16
            if "colorMixIn" in grp_node.inputs:
                grp_node.inputs["colorMixIn"].default_value = (0.91, 0.76, 0.70, 1.0)
            if "colorMixInStrength" in grp_node.inputs:
                grp_node.inputs["colorMixInStrength"].default_value = 0.22
            for inner in grp_node.node_tree.nodes:
                if inner.type == "BSDF_PRINCIPLED":
                    if hasattr(inner, "subsurface_method"):
                        inner.subsurface_method = "RANDOM_WALK_SKIN"
                    if "Subsurface Scale" in inner.inputs and not inner.inputs["Subsurface Scale"].is_linked:
                        inner.inputs["Subsurface Scale"].default_value = 0.003
                    if "Specular IOR Level" in inner.inputs and not inner.inputs["Specular IOR Level"].is_linked:
                        inner.inputs["Specular IOR Level"].default_value = 0.42
            continue

        if grp_node:
            # Physically grounded East Asian epidermis: low wax SSS, near-zero clearcoat, realistic F0
            if "Roughness" in grp_node.inputs:
                grp_node.inputs["Roughness"].default_value = 0.58
            if "SSS strength" in grp_node.inputs:
                grp_node.inputs["SSS strength"].default_value = 0.18
            if "SSS radius scale" in grp_node.inputs:
                grp_node.inputs["SSS radius scale"].default_value = 0.055
            if "SSS radius R" in grp_node.inputs:
                grp_node.inputs["SSS radius R"].default_value = 1.0
            if "SSS radius G" in grp_node.inputs:
                grp_node.inputs["SSS radius G"].default_value = 0.30
            if "SSS radius B" in grp_node.inputs:
                grp_node.inputs["SSS radius B"].default_value = 0.13
            if "Clearcoat" in grp_node.inputs:
                grp_node.inputs["Clearcoat"].default_value = 0.015
            if "Clearcoat Roughness" in grp_node.inputs:
                grp_node.inputs["Clearcoat Roughness"].default_value = 0.45
            if "Pore strength" in grp_node.inputs:
                grp_node.inputs["Pore strength"].default_value = 0.38

            gnt = grp_node.node_tree
            if gnt.name not in upgraded_groups:
                for inner in gnt.nodes:
                    if inner.type == "BSDF_PRINCIPLED":
                        if hasattr(inner, "subsurface_method"):
                            inner.subsurface_method = "RANDOM_WALK_SKIN"
                        if "Subsurface Scale" in inner.inputs and not inner.inputs["Subsurface Scale"].is_linked:
                            inner.inputs["Subsurface Scale"].default_value = 0.0042
                        if "Specular IOR Level" in inner.inputs and not inner.inputs["Specular IOR Level"].is_linked:
                            inner.inputs["Specular IOR Level"].default_value = 0.34
                        _enrich_bsdf_skin_base_color(gnt, inner)
                upgraded_groups.add(gnt.name)
    print(f"[Phase 2] Upgraded MPFB2 skin (matte-satin RANDOM_WALK_SKIN + dual AO + real roughness map) & decoupled nails on {basemesh.name}.")


def ensure_product_contact_ao(obj):
    """Disabled artificial product albedo AO (previously painted an unnatural 1.6cm dark border
    between skin and packaging; Cycles ray-tracing handles real overhead contact shadows physically)."""
    return 0


# ---------------------------------------------------------------------------
# Phase 2.2: Cloth Fabric Weave/Wrinkles, Looseness & Realistic East Asian Hair
# ---------------------------------------------------------------------------
def upgrade_character_hair_phase2(person_meshes, basemesh):
    """Eliminate MPFB2 striped-plastic doll-wig look on overhead CCTV cameras!

    Converts hair shell shaders to authentic East Asian natural dark black/espresso hair with:
      - Deep natural melanin albedo (0.014-0.028) preserving subtle root-to-tip variation
      - High-frequency anisotropic micro-strand bump (stretched 14:1 along hair flow)
      - Scalp/parting AO depth darkening + natural non-plastic specular roughness (0.38-0.46)
    """
    cnt = 0
    for o in person_meshes:
        if o == basemesh:
            continue
        lname = o.name.lower()
        is_hair = any(k in lname for k in ("hair", "ponytail", "short0", "long0", "bob", "braid", "fringe", "bun", "curl", "eyebrow"))
        if not is_hair:
            continue
        for slot in o.material_slots:
            mat = slot.material
            if not mat or not mat.use_nodes:
                continue
            nt = mat.node_tree
            if nt.nodes.get("_Phase2_HairMicroStrand") is not None:
                continue
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue

            tc = nt.nodes.new("ShaderNodeTexCoord")
            # Radial crown-to-tip anisotropic micro-strands (eliminates flat black rubber swim-cap look from top CCTV!)
            n_strand_fine = nt.nodes.new("ShaderNodeTexNoise")
            n_strand_fine.name = "_Phase2_HairMicroStrand"
            n_strand_fine.inputs["Scale"].default_value = 95.0
            n_strand_fine.inputs["Detail"].default_value = 12.0
            n_strand_fine.inputs["Roughness"].default_value = 0.78
            n_strand_fine.inputs["Distortion"].default_value = 1.4

            mp_flow = nt.nodes.new("ShaderNodeMapping")
            mp_flow.inputs["Scale"].default_value = (28.0, 6.0, 28.0)  # directional strand streaks visible from overhead!
            n_clump = nt.nodes.new("ShaderNodeTexNoise")
            n_clump.inputs["Scale"].default_value = 7.5
            n_clump.inputs["Detail"].default_value = 10.0
            n_clump.inputs["Roughness"].default_value = 0.68
            n_clump.inputs["Distortion"].default_value = 0.9

            m_comb = nt.nodes.new("ShaderNodeMath")
            m_comb.operation = "MULTIPLY_ADD"
            m_comb.inputs[1].default_value = 0.62

            ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
            ao.samples = 16
            ao.inputs["Distance"].default_value = 0.040

            # Deep natural East Asian jet-black/espresso strand sheen variation
            ramp = nt.nodes.new("ShaderNodeValToRGB")
            ramp.color_ramp.elements[0].position = 0.22
            ramp.color_ramp.elements[0].color = (0.003, 0.0025, 0.0022, 1.0)
            e_mid = ramp.color_ramp.elements.new(0.62)
            e_mid.color = (0.014, 0.011, 0.009, 1.0)
            ramp.color_ramp.elements[2].position = 0.88
            ramp.color_ramp.elements[2].color = (0.036, 0.027, 0.021, 1.0)

            mix_ao = nt.nodes.new("ShaderNodeMix")
            mix_ao.data_type = "RGBA"
            mix_ao.blend_type = "MULTIPLY"
            mix_ao.inputs["Factor"].default_value = 0.55

            bump = nt.nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0.68
            bump.inputs["Distance"].default_value = 0.0028

            mr_r = nt.nodes.new("ShaderNodeMapRange")
            mr_r.clamp = True
            mr_r.inputs["From Min"].default_value = 0.20
            mr_r.inputs["From Max"].default_value = 0.85
            mr_r.inputs["To Min"].default_value = 0.28
            mr_r.inputs["To Max"].default_value = 0.56

            nt.links.new(tc.outputs["Object"], mp_flow.inputs["Vector"])
            nt.links.new(mp_flow.outputs["Vector"], n_clump.inputs["Vector"])
            nt.links.new(tc.outputs["Object"], n_strand_fine.inputs["Vector"])
            nt.links.new(n_clump.outputs["Fac"], m_comb.inputs[0])
            nt.links.new(n_strand_fine.outputs["Fac"], m_comb.inputs[2])
            nt.links.new(m_comb.outputs["Value"], ramp.inputs["Fac"])
            nt.links.new(ramp.outputs["Color"], mix_ao.inputs["A"])
            nt.links.new(ao.outputs["Color"], mix_ao.inputs["B"])
            nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
            nt.links.new(m_comb.outputs["Value"], mr_r.inputs["Value"])
            nt.links.new(mr_r.outputs["Result"], bsdf.inputs["Roughness"])
            nt.links.new(m_comb.outputs["Value"], bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

            if "Anisotropic" in bsdf.inputs:
                bsdf.inputs["Anisotropic"].default_value = 0.72
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.42
            if "Sheen Weight" in bsdf.inputs:
                bsdf.inputs["Sheen Weight"].default_value = 0.38
                bsdf.inputs["Sheen Roughness"].default_value = 0.42
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.18
                bsdf.inputs["Coat Roughness"].default_value = 0.26
            cnt += 1
    print(f"[Phase 2] Upgraded {cnt} hair materials (natural East Asian dark micro-strand hair + scalp AO).")


def upgrade_clothing_sheen_phase2(person_meshes, basemesh):
    """Upgrade MPFB2 tight smooth clothes with multi-scale fabric weave, garment fold wrinkles,
    AO crease shadows, roughness variation, and subtle natural looseness (no more rubber bodysuit!)."""
    cnt = 0
    for o in person_meshes:
        if o == basemesh:
            continue
        lname = o.name.lower()
        if any(k in lname for k in ("eye", "hair", "ponytail", "short0", "long0", "bob", "braid", "shoe", "acc_")):
            continue
        is_pants = ("pant" in lname or "jean" in lname or "trouser" in lname)
        for slot in o.material_slots:
            mat = slot.material
            if not mat or not mat.use_nodes:
                continue
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            if "Sheen Weight" in bsdf.inputs:
                bsdf.inputs["Sheen Weight"].default_value = 0.42 if is_pants else 0.88
            if "Sheen Roughness" in bsdf.inputs:
                bsdf.inputs["Sheen Roughness"].default_value = 0.56
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.26

            if nt.nodes.get("_Phase2_ClothFolds") is None:
                tc = nt.nodes.new("ShaderNodeTexCoord")
                # 1. Medium-scale organic cloth fold/wrinkle creases (elbow, shoulder, back, knee folds!)
                n_fold = nt.nodes.new("ShaderNodeTexNoise")
                n_fold.name = "_Phase2_ClothFolds"
                n_fold.inputs["Scale"].default_value = 11.5 if not is_pants else 13.0
                n_fold.inputs["Detail"].default_value = 5.5
                n_fold.inputs["Roughness"].default_value = 0.58
                n_fold.inputs["Distortion"].default_value = 1.65

                # 2. High-frequency textile micro-weave (cotton/knit/denim grain)
                n_weave = nt.nodes.new("ShaderNodeTexNoise")
                n_weave.inputs["Scale"].default_value = 185.0
                n_weave.inputs["Detail"].default_value = 6.0
                n_weave.inputs["Roughness"].default_value = 0.72

                m_add = nt.nodes.new("ShaderNodeMath")
                m_add.operation = "MULTIPLY_ADD"
                m_add.inputs[1].default_value = 0.72

                bump = nt.nodes.new("ShaderNodeBump")
                bump.inputs["Strength"].default_value = 0.26 if not is_pants else 0.22
                bump.inputs["Distance"].default_value = 0.0045

                nt.links.new(tc.outputs["Object"], n_fold.inputs["Vector"])
                nt.links.new(tc.outputs["Object"], n_weave.inputs["Vector"])
                nt.links.new(n_fold.outputs["Fac"], m_add.inputs[0])
                nt.links.new(n_weave.outputs["Fac"], m_add.inputs[2])
                nt.links.new(m_add.outputs["Value"], bump.inputs["Height"])
                nor_inp = bsdf.inputs.get("Normal")
                if nor_inp is not None:
                    if nor_inp.is_linked:
                        nt.links.new(nor_inp.links[0].from_socket, bump.inputs["Normal"])
                    nt.links.new(bump.outputs["Normal"], nor_inp)

                # 3. Spatially varying matte fabric roughness (0.72-0.94 -> zero plastic shine!)
                r_inp = bsdf.inputs.get("Roughness")
                if r_inp is not None and not r_inp.is_linked:
                    mr_r = nt.nodes.new("ShaderNodeMapRange")
                    mr_r.clamp = True
                    mr_r.inputs["From Min"].default_value = 0.25
                    mr_r.inputs["From Max"].default_value = 0.75
                    mr_r.inputs["To Min"].default_value = 0.72
                    mr_r.inputs["To Max"].default_value = 0.94
                    nt.links.new(n_fold.outputs["Fac"], mr_r.inputs["Value"])
                    nt.links.new(mr_r.outputs["Result"], r_inp)

                # 4. Subtle AO crease darkening on Base Color for authentic deep fold shadows
                bc_inp = bsdf.inputs.get("Base Color")
                if bc_inp is not None:
                    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
                    ao.samples = 12
                    ao.inputs["Distance"].default_value = 0.065
                    mix_ao = nt.nodes.new("ShaderNodeMix")
                    mix_ao.data_type = "RGBA"
                    mix_ao.blend_type = "MULTIPLY"
                    mix_ao.inputs["Factor"].default_value = 0.45
                    if bc_inp.is_linked:
                        nt.links.new(bc_inp.links[0].from_socket, mix_ao.inputs["A"])
                    else:
                        mix_ao.inputs["A"].default_value = tuple(bc_inp.default_value)
                    nt.links.new(ao.outputs["Color"], mix_ao.inputs["B"])
                    nt.links.new(mix_ao.outputs["Result"], bc_inp)
            cnt += 1

        # Disable mesh-deforming CLOUDS Displace (prevented belly/hip/shoulder bulges!); rely on clean normal-bump folds & AO.
        disp = o.modifiers.get("_Phase2_ClothDrape")
        if disp is not None:
            disp.show_render = False
            disp.show_viewport = False
    print(f"[Phase 2] Upgraded {cnt} clothing materials (weave + fold wrinkles + AO creases, clean zero-distortion silhouette).")


def randomize_everyday_clothing_v10(person_meshes, basemesh, rng):
    """Per-frame casual everyday clothing looseness + sneaker/footwear color randomization (train_split1 style).
    Breaks the 'tight spandex NPC + pointy black dress shoes' look safely with strictly outward displacement.
    """
    # Curated high-contrast everyday outfits (top + pants NEVER fuse into a flat monochrome grey bodysuit!)
    outfit_pairs = [
        ("navy_denim_jacket", (0.032, 0.052, 0.105, 1.0), "khaki_chinos",      (0.220, 0.185, 0.135, 1.0)),
        ("offwhite_loose_tee",(0.600, 0.585, 0.550, 1.0), "dark_jeans",        (0.032, 0.045, 0.082, 1.0)),
        ("olive_casual_coat", (0.080, 0.105, 0.068, 1.0), "black_joggers",     (0.024, 0.025, 0.030, 1.0)),
        ("charcoal_hoodie",   (0.055, 0.058, 0.066, 1.0), "washed_blue_jeans", (0.095, 0.145, 0.220, 1.0)),
        ("slate_blue_top",    (0.095, 0.145, 0.215, 1.0), "black_joggers",     (0.026, 0.028, 0.034, 1.0)),
        ("khaki_overshirt",   (0.255, 0.210, 0.155, 1.0), "dark_jeans",        (0.035, 0.048, 0.085, 1.0)),
        ("burgundy_jacket",   (0.165, 0.045, 0.052, 1.0), "dark_jeans",        (0.034, 0.046, 0.080, 1.0)),
        ("dark_black_jacket", (0.024, 0.025, 0.030, 1.0), "grey_sweatpants",   (0.235, 0.240, 0.250, 1.0)),
    ]
    shoe_palette = [
        ("white_sneakers",    (0.68, 0.69, 0.71, 1.0), 0.58),
        ("grey_trainers",     (0.24, 0.25, 0.27, 1.0), 0.66),
        ("black_sneakers",    (0.03, 0.032, 0.036, 1.0), 0.68),
        ("navy_sneakers",     (0.04, 0.06, 0.11, 1.0), 0.64),
        ("beige_casual",      (0.32, 0.27, 0.21, 1.0), 0.65),
    ]
    top_name, top_col, pants_name, pants_col = rng.choice(outfit_pairs)
    shoe_name, shoe_col, shoe_rough = rng.choice(shoe_palette)

    # Zero mesh-warping displacement -> preserves 100% clean natural human anatomy & proportions!
    top_drape = 0.0
    pants_drape = 0.0
    jacket_thick = 0.0

    for o in person_meshes:
        if o == basemesh:
            continue
        lname = o.name.lower()
        if any(k in lname for k in ("eye", "hair", "ponytail", "short0", "long0", "bob", "braid", "acc_")):
            continue
        is_shoe = ("shoe" in lname or "sneaker" in lname or "boot" in lname)
        is_pants = ("pant" in lname or "jean" in lname or "trouser" in lname)

        if is_shoe:
            for slot in o.material_slots:
                mat = slot.material
                if not mat or not mat.use_nodes:
                    continue
                bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if bsdf is None:
                    continue
                if "Base Color" in bsdf.inputs and not bsdf.inputs["Base Color"].is_linked:
                    bsdf.inputs["Base Color"].default_value = shoe_col
                elif "Base Color" in bsdf.inputs:
                    # Tint existing shoe texture softly toward everyday sneaker color
                    nt = mat.node_tree
                    tn = nt.nodes.get("_V10_ShoeTint")
                    if tn is None:
                        tn = nt.nodes.new("ShaderNodeMix")
                        tn.name = "_V10_ShoeTint"
                        tn.data_type = "RGBA"
                        tn.blend_type = "MIX"
                        src_sock = bsdf.inputs["Base Color"].links[0].from_socket
                        nt.links.new(src_sock, tn.inputs["A"])
                        nt.links.new(tn.outputs["Result"], bsdf.inputs["Base Color"])
                    tn.inputs["Factor"].default_value = 0.72
                    tn.inputs["B"].default_value = shoe_col
                if "Roughness" in bsdf.inputs and not bsdf.inputs["Roughness"].is_linked:
                    bsdf.inputs["Roughness"].default_value = shoe_rough
                if "Specular IOR Level" in bsdf.inputs:
                    bsdf.inputs["Specular IOR Level"].default_value = 0.25
            continue

        # Keep mesh-warping drape disabled so torso/hip/leg proportions stay 100% undistorted
        disp = o.modifiers.get("_Phase2_ClothDrape")
        if disp is not None:
            disp.strength = 0.0
            disp.show_render = False
            disp.show_viewport = False

        # Optional relaxed jacket/hoodie thickness on tops (strictly outward!)
        if not is_pants:
            sol = o.modifiers.get("_V10_LooseShell")
            if jacket_thick > 0:
                if sol is None:
                    sol = o.modifiers.new(name="_V10_LooseShell", type="SOLIDIFY")
                sol.thickness = jacket_thick
                sol.offset = 1.0
                sol.use_even_offset = True
                sol.show_render = True
                sol.show_viewport = True
            elif sol is not None:
                sol.show_render = False
                sol.show_viewport = False

        # Detect knit sweater meshes that ALREADY carry a rich woven UV texture -> keep their knit pattern & enhance!
        has_rich_knit = ("sweater" in lname or "fisherman" in lname)

        # Apply REAL 2K Scanned PBR garment fabric (assets/pbr_fabrics/) + waist-Z split for one-piece suits!
        pbr_fabs = _discover_pbr_sets("pbr_fabrics")
        top_fab_cands = [k for k in ("poly_wool_herringbone", "knitted_fleece", "caban", "denim_fabric", "jersey_melange") if k in pbr_fabs]
        pants_fab_cands = [k for k in ("denim_fabric", "denim_fabric_04", "caban") if k in pbr_fabs]
        top_fab_key = rng.choice(top_fab_cands) if top_fab_cands else None
        pants_fab_key = rng.choice(pants_fab_cands) if pants_fab_cands else None

        # Detect one-piece casualsuit mesh (spans torso + legs > 0.85m vertically) -> split cleanly at waist Z!
        bb_z = [(o.matrix_world @ Vector(c)).z for c in o.bound_box]
        is_onepiece = (not is_pants) and ((max(bb_z) - min(bb_z)) > 0.85)
        waist_z = (min(bb_z) + 0.56 * (max(bb_z) - min(bb_z))) if is_onepiece else 0.82

        tgt_col = pants_col if is_pants else top_col
        fab_key = pants_fab_key if is_pants else top_fab_key
        for slot in o.material_slots:
            mat = slot.material
            if not mat or not mat.use_nodes:
                continue
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue
            bc_inp = bsdf.inputs.get("Base Color")
            if bc_inp is None:
                continue

            if (not has_rich_knit) and fab_key is not None and pbr_fabs.get(fab_key):
                pm = pbr_fabs[fab_key]
                # Real 2K scanned Box-projected PBR fabric at visible real-world textile scale (2.6-3.6) + crisp contrast!
                tc_f = nt.nodes.get("_R1_FabTC") or nt.nodes.new("ShaderNodeTexCoord")
                tc_f.name = "_R1_FabTC"
                mp_f = nt.nodes.get("_R1_FabMap") or nt.nodes.new("ShaderNodeMapping")
                mp_f.name = "_R1_FabMap"
                fab_scale = 2.6 if ("herringbone" in fab_key or "knit" in fab_key) else 3.4
                mp_f.inputs["Scale"].default_value = (fab_scale, fab_scale, fab_scale)
                nt.links.new(tc_f.outputs["Object"], mp_f.inputs["Vector"])

                t_d = nt.nodes.get("_R1_FabDiff") or nt.nodes.new("ShaderNodeTexImage")
                t_d.name = "_R1_FabDiff"
                t_d.projection = "BOX"
                t_d.projection_blend = 0.25
                t_d.image = _load_image_cached(pm["diff"], "sRGB")
                nt.links.new(mp_f.outputs["Vector"], t_d.inputs["Vector"])

                # Boost micro-weave contrast slightly before tinting so yarn & twill stay crisp at CCTV distance!
                bc_c = nt.nodes.get("_R1_FabBC") or nt.nodes.new("ShaderNodeBrightContrast")
                bc_c.name = "_R1_FabBC"
                bc_c.inputs["Bright"].default_value = 0.05
                bc_c.inputs["Contrast"].default_value = 0.28
                nt.links.new(t_d.outputs["Color"], bc_c.inputs["Color"])

                hsv_d = nt.nodes.get("_R1_FabHSV") or nt.nodes.new("ShaderNodeHueSaturation")
                hsv_d.name = "_R1_FabHSV"
                hsv_d.inputs["Saturation"].default_value = 0.35
                hsv_d.inputs["Value"].default_value = 1.15
                nt.links.new(bc_c.outputs["Color"], hsv_d.inputs["Color"])

                # Waist split color for one-piece suit (top_col above waist_z, pants_col below waist_z!)
                if is_onepiece:
                    geo = nt.nodes.get("_R1_WaistGeo") or nt.nodes.new("ShaderNodeNewGeometry")
                    geo.name = "_R1_WaistGeo"
                    sep = nt.nodes.get("_R1_WaistSep") or nt.nodes.new("ShaderNodeSeparateXYZ")
                    sep.name = "_R1_WaistSep"
                    mr_w = nt.nodes.get("_R1_WaistMask") or nt.nodes.new("ShaderNodeMapRange")
                    mr_w.name = "_R1_WaistMask"
                    mr_w.clamp = True
                    mr_w.inputs["From Min"].default_value = waist_z - 0.015
                    mr_w.inputs["From Max"].default_value = waist_z + 0.015
                    mix_wp = nt.nodes.get("_R1_WaistCol") or nt.nodes.new("ShaderNodeMix")
                    mix_wp.name = "_R1_WaistCol"
                    mix_wp.data_type = "RGBA"
                    mix_wp.inputs["A"].default_value = pants_col
                    mix_wp.inputs["B"].default_value = top_col
                    nt.links.new(geo.outputs["Position"], sep.inputs["Vector"])
                    nt.links.new(sep.outputs["Z"], mr_w.inputs["Value"])
                    nt.links.new(mr_w.outputs["Result"], mix_wp.inputs["Factor"])
                    col_sock = mix_wp.outputs["Result"]
                else:
                    col_sock = None

                tn = nt.nodes.get("_R1_FabTint") or nt.nodes.new("ShaderNodeMix")
                tn.name = "_R1_FabTint"
                tn.data_type = "RGBA"
                tn.blend_type = "MULTIPLY"
                tn.inputs["Factor"].default_value = 0.94
                nt.links.new(hsv_d.outputs["Color"], tn.inputs["A"])
                if col_sock is not None:
                    nt.links.new(col_sock, tn.inputs["B"])
                else:
                    for lk in list(tn.inputs["B"].links):
                        nt.links.remove(lk)
                    tn.inputs["B"].default_value = tgt_col

                # Deep AO crease shadows on fabric folds
                ao_f = nt.nodes.get("_R1_FabAO") or nt.nodes.new("ShaderNodeAmbientOcclusion")
                ao_f.name = "_R1_FabAO"
                ao_f.samples = 12
                ao_f.inputs["Distance"].default_value = 0.085
                mix_ao = nt.nodes.get("_R1_FabAOMix") or nt.nodes.new("ShaderNodeMix")
                mix_ao.name = "_R1_FabAOMix"
                mix_ao.data_type = "RGBA"
                mix_ao.blend_type = "MULTIPLY"
                mix_ao.inputs["Factor"].default_value = 0.58
                nt.links.new(tn.outputs["Result"], mix_ao.inputs["A"])
                nt.links.new(ao_f.outputs["Color"], mix_ao.inputs["B"])
                nt.links.new(mix_ao.outputs["Result"], bc_inp)

                # Scanned Roughness mapped to realistic matte fabric range
                if "rough" in pm and bsdf.inputs.get("Roughness") is not None:
                    t_r = nt.nodes.get("_R1_FabRough") or nt.nodes.new("ShaderNodeTexImage")
                    t_r.name = "_R1_FabRough"
                    t_r.projection = "BOX"
                    t_r.projection_blend = 0.25
                    t_r.image = _load_image_cached(pm["rough"], "Non-Color")
                    mr_r = nt.nodes.get("_R1_FabRoughMap") or nt.nodes.new("ShaderNodeMapRange")
                    mr_r.name = "_R1_FabRoughMap"
                    mr_r.clamp = True
                    mr_r.inputs["To Min"].default_value = 0.74
                    mr_r.inputs["To Max"].default_value = 0.97
                    nt.links.new(mp_f.outputs["Vector"], t_r.inputs["Vector"])
                    nt.links.new(t_r.outputs["Color"], mr_r.inputs["Value"])
                    nt.links.new(mr_r.outputs["Result"], bsdf.inputs["Roughness"])

                # Strong scanned Fabric Normal + realistic garment crease fold bump combined!
                if "nor_gl" in pm and bsdf.inputs.get("Normal") is not None:
                    t_n = nt.nodes.get("_R1_FabNor") or nt.nodes.new("ShaderNodeTexImage")
                    t_n.name = "_R1_FabNor"
                    t_n.projection = "BOX"
                    t_n.projection_blend = 0.25
                    t_n.image = _load_image_cached(pm["nor_gl"], "Non-Color")
                    nmap = nt.nodes.get("_R1_FabNMap") or nt.nodes.new("ShaderNodeNormalMap")
                    nmap.name = "_R1_FabNMap"
                    nmap.inputs["Strength"].default_value = 1.05
                    nt.links.new(mp_f.outputs["Vector"], t_n.inputs["Vector"])
                    nt.links.new(t_n.outputs["Color"], nmap.inputs["Color"])

                    # Layer organic garment crease folds on top of scanned micro-weave normal!
                    n_fold = nt.nodes.get("_R1_FoldNoise") or nt.nodes.new("ShaderNodeTexNoise")
                    n_fold.name = "_R1_FoldNoise"
                    n_fold.inputs["Scale"].default_value = 8.5
                    n_fold.inputs["Detail"].default_value = 5.0
                    n_fold.inputs["Roughness"].default_value = 0.58
                    n_fold.inputs["Distortion"].default_value = 2.0
                    b_fold = nt.nodes.get("_R1_FoldBump") or nt.nodes.new("ShaderNodeBump")
                    b_fold.name = "_R1_FoldBump"
                    b_fold.inputs["Strength"].default_value = 0.42
                    b_fold.inputs["Distance"].default_value = 0.007
                    nt.links.new(tc_f.outputs["Object"], n_fold.inputs["Vector"])
                    nt.links.new(n_fold.outputs["Fac"], b_fold.inputs["Height"])
                    nt.links.new(nmap.outputs["Normal"], b_fold.inputs["Normal"])
                    nt.links.new(b_fold.outputs["Normal"], bsdf.inputs["Normal"])
            else:
                tn = nt.nodes.get("_V10_ClothTint")
                if tn is None:
                    tn = nt.nodes.new("ShaderNodeMix")
                    tn.name = "_V10_ClothTint"
                    tn.data_type = "RGBA"
                    tn.blend_type = "MIX"
                    if bc_inp.is_linked:
                        src_sock = bc_inp.links[0].from_socket
                        nt.links.new(src_sock, tn.inputs["A"])
                    else:
                        tn.inputs["A"].default_value = tuple(bc_inp.default_value)
                    nt.links.new(tn.outputs["Result"], bc_inp)
                tn.inputs["Factor"].default_value = rng.uniform(0.42, 0.72)
                tn.inputs["B"].default_value = tgt_col

    return {
        "top": top_name,
        "pants": pants_name,
        "shoes": shoe_name,
        "top_drape_m": top_drape,
        "pants_drape_m": pants_drape,
        "jacket_thick_m": jacket_thick,
    }


def randomize_winter_sleeve_bulk(person_meshes, basemesh, rng, prob=0.25):
    """Approximate thick winter fleece/puffer sleeves on existing long-sleeve tops via outward Solidify + high Sheen."""
    enable = (rng.random() < prob)
    thick = round(rng.uniform(0.003, 0.0055), 4) if enable else 0.0
    applied = []
    for o in person_meshes:
        if o == basemesh:
            continue
        lname = o.name.lower()
        if not any(k in lname for k in ("sweater", "jacket", "suit", "hoodie", "coat")):
            continue
        mod = o.modifiers.get("_Sim2Real_WinterBulk")
        if mod is None:
            mod = o.modifiers.new(name="_Sim2Real_WinterBulk", type="SOLIDIFY")
            mod.offset = 1.0  # strictly outward so body mesh never clips through
            mod.use_even_offset = True
        mod.thickness = thick if enable else 0.0
        mod.show_viewport = enable
        mod.show_render = enable
        for slot in o.material_slots:
            mat = slot.material
            if mat and mat.use_nodes:
                for n in mat.node_tree.nodes:
                    if n.type == "BSDF_PRINCIPLED" and "Sheen Weight" in n.inputs:
                        n.inputs["Sheen Weight"].default_value = 0.96 if enable else 0.85
        if enable:
            applied.append(o.name)
    return {"enabled": bool(applied), "thickness_m": thick if applied else 0.0}


# ---------------------------------------------------------------------------
# Phase 2.3: Fingertip Soft-Tissue Compression (Shrinkwrap Pad Flattening)
# ---------------------------------------------------------------------------
def setup_fingertip_soft_tissue_compression(basemesh):
    """Create separate fingertip_pads_R & fingertip_pads_L vertex groups + Shrinkwrap modifier (after Armature, before Subsurf)."""
    gi2name = {g.index: g.name for g in basemesh.vertex_groups}
    for side in ("R", "L"):
        vg_name = f"fingertip_pads_{side}"
        if basemesh.vertex_groups.get(vg_name) is None:
            vg = basemesh.vertex_groups.new(name=vg_name)
            tip_bones = {f"finger{fi}-3.{side}" for fi in (1, 2, 3, 4, 5)}
            n_added = 0
            for v in basemesh.data.vertices:
                w_tip = 0.0
                for ge in v.groups:
                    if gi2name.get(ge.group) in tip_bones:
                        w_tip += ge.weight
                if w_tip > 0.35:
                    vg.add([v.index], min(1.0, w_tip), "REPLACE")
                    n_added += 1
            print(f"[Phase 2] Built vertex group '{vg_name}' ({n_added} distal fingertip verts).")

    mod = basemesh.modifiers.get("_Phase2_PadCompress")
    if mod is None:
        mod = basemesh.modifiers.new(name="_Phase2_PadCompress", type="SHRINKWRAP")
        mod.wrap_method = "NEAREST_SURFACEPOINT"
        mod.wrap_mode = "OUTSIDE"  # NEVER "INSIDE"! Only gently flatten palmar pad flush onto surface, never crush dorsal/nails!
        mod.offset = 0.0002
        mod.vertex_group = "fingertip_pads_R"
        mod.show_viewport = False
        mod.show_render = False
        # Place right before Subsurf so flattened flesh pad subdivides smoothly
        sub_idx = next((i for i, m in enumerate(basemesh.modifiers) if m.type == "SUBSURF"), None)
        if sub_idx is not None:
            cur_idx = list(basemesh.modifiers).index(mod)
            while cur_idx > sub_idx:
                bpy.context.view_layer.objects.active = basemesh
                bpy.ops.object.modifier_move_up(modifier=mod.name)
                cur_idx -= 1
    return mod


def update_fingertip_compression(basemesh, target_obj, side="R"):
    """Enable soft-tissue fingertip compression STRICTLY on the active grasping hand (R or L)."""
    mod = basemesh.modifiers.get("_Phase2_PadCompress")
    if mod is None:
        return
    if target_obj is not None:
        mod.vertex_group = f"fingertip_pads_{side}"
        mod.target = target_obj
        mod.show_viewport = True
        mod.show_render = True
    else:
        mod.target = None
        mod.show_viewport = False
        mod.show_render = False


# ---------------------------------------------------------------------------
# Phase 2.4: Procedural Wrist Accessories Pool (Auto-Fitted to Wrist Ellipse!)
# ---------------------------------------------------------------------------
def _make_simple_mat(name, rgb, metallic=0.0, roughness=0.35, coat=0.0):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.05
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def build_wrist_accessories_pool(rig, basemesh, person_id=100):
    """Build 4 lightweight wrist accessories auto-fitted to THIS character's exact wrist cross-section.

    Parented cleanly to rig bone 'lowerarm02.R' so accessories follow every 3D IK pose accurately!
    Returns list of created accessory mesh objects.
    """
    import bmesh as _bmesh
    import numpy as _np
    from mathutils import Matrix

    existing = [o for o in bpy.data.objects if o.name.startswith("Acc_Wrist_") and o.parent == rig]
    if existing:
        return existing

    # Measure exact wrist cross-section right proximal to wrist.R head in wrist.R bone space
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    be = basemesh.evaluated_get(dg)
    me = be.to_mesh()
    M_wr = rig.matrix_world @ rig.pose.bones["wrist.R"].matrix
    M_wr_inv = M_wr.inverted()
    pts = []
    for v in me.vertices:
        pl = M_wr_inv @ (basemesh.matrix_world @ v.co)
        if -0.036 <= pl.y <= -0.008 and (pl.x * pl.x + pl.z * pl.z) < 0.055 ** 2:
            pts.append([pl.x, pl.y, pl.z])
    be.to_mesh_clear()

    if len(pts) >= 20:
        pts = _np.array(pts)
        cx = float(0.5 * (pts[:, 0].min() + pts[:, 0].max()))
        cz = float(0.5 * (pts[:, 2].min() + pts[:, 2].max()))
        rx = float(0.5 * (pts[:, 0].max() - pts[:, 0].min())) + 0.0018
        rz = float(0.5 * (pts[:, 2].max() - pts[:, 2].min())) + 0.0018
    else:
        cx, cz, rx, rz = 0.0, 0.0, 0.024, 0.025

    # Determine dorsal (back-of-hand) direction in wrist.R local space so watch face sits on TOP of wrist!
    p_idx = rig.matrix_world @ rig.pose.bones["finger2-1.R"].head
    p_pnk = rig.matrix_world @ rig.pose.bones["finger5-1.R"].head
    p_w = rig.matrix_world @ rig.pose.bones["wrist.R"].head
    p_f2tip = rig.matrix_world @ rig.pose.bones["finger2-3.R"].tail
    hand_fwd = ((p_idx + p_pnk) * 0.5 - p_w).normalized()
    radial = (p_idx - p_pnk).normalized()
    palm_n = radial.cross(hand_fwd).normalized()
    if (p_f2tip - p_idx).dot(palm_n) < 0:
        palm_n = -palm_n
    dorsal_loc = (M_wr_inv.to_3x3() @ (-palm_n)).normalized()
    # Project dorsal onto XZ plane perpendicular to forearm Y axis
    d_ang = math.atan2(dorsal_loc.z, dorsal_loc.x)
    dx_d, dz_d = math.cos(d_ang), math.sin(d_ang)

    # Convert wrist-local point to lowerarm02.R bone-local space (bone origin = tail of lowerarm02.R!)
    M_la2 = rig.matrix_world @ rig.pose.bones["lowerarm02.R"].matrix
    pb_la2 = rig.pose.bones["lowerarm02.R"]
    # Blender bone-parenting uses the bone's tail as child origin -> offset by bone.length along local +Y
    M_bone_child = M_la2 @ Matrix.Translation((0.0, pb_la2.length, 0.0))
    M_wr_to_child = M_bone_child.inverted() @ M_wr

    def _create_band_obj(name, y_center, band_w, band_t, mat_band, face_spec=None):
        bm_o = _bmesh.new()
        segs = 32
        r_in_x, r_in_z = rx, rz
        r_out_x, r_out_z = rx + band_t, rz + band_t
        y0, y1 = y_center - band_w * 0.5, y_center + band_w * 0.5
        ring_in0, ring_in1, ring_out0, ring_out1 = [], [], [], []
        for i in range(segs):
            a = 2.0 * math.pi * i / segs
            ca, sa = math.cos(a), math.sin(a)
            ring_in0.append(bm_o.verts.new((cx + r_in_x * ca, y0, cz + r_in_z * sa)))
            ring_in1.append(bm_o.verts.new((cx + r_in_x * ca, y1, cz + r_in_z * sa)))
            ring_out0.append(bm_o.verts.new((cx + r_out_x * ca, y0, cz + r_out_z * sa)))
            ring_out1.append(bm_o.verts.new((cx + r_out_x * ca, y1, cz + r_out_z * sa)))
        for i in range(segs):
            j = (i + 1) % segs
            bm_o.faces.new((ring_out0[i], ring_out0[j], ring_out1[j], ring_out1[i])).material_index = 0
            bm_o.faces.new((ring_in0[j], ring_in0[i], ring_in1[i], ring_in1[j])).material_index = 0
            bm_o.faces.new((ring_in0[i], ring_out0[i], ring_out0[j], ring_in0[j])).material_index = 0
            bm_o.faces.new((ring_out1[i], ring_in1[i], ring_in1[j], ring_out1[j])).material_index = 0

        mats = [mat_band]
        if face_spec is not None:
            # Build sleek watch/smartband case & glossy dial sitting squarely on dorsal wrist surface
            r_surf = math.sqrt((rx * dx_d) ** 2 + (rz * dz_d) ** 2)
            # Local basis on dorsal surface: normal=N_d, tangent_across=T_a, along_arm=Y
            N_d = Vector((dx_d, 0.0, dz_d)).normalized()
            Y_a = Vector((0.0, 1.0, 0.0))
            T_a = Y_a.cross(N_d).normalized()
            center_f = Vector((cx, y_center, cz)) + N_d * (r_surf + face_spec["h"] * 0.45)
            R_f = Matrix((T_a, Y_a, N_d)).transposed().to_4x4()
            M_f = Matrix.Translation(center_f) @ R_f

            mats.append(face_spec["mat_case"])
            mats.append(face_spec["mat_dial"])
            if face_spec["shape"] == "rect":
                ret = _bmesh.ops.create_cube(bm_o, size=1.0)
                for v in ret["verts"]:
                    v.co = M_f @ Vector((v.co.x * face_spec["w"], v.co.y * face_spec["l"], v.co.z * face_spec["h"]))
                for f in bm_o.faces:
                    if all(v in ret["verts"] for v in f.verts):
                        # Top face (+N_d) is glass dial
                        f.material_index = 2 if f.normal.dot(N_d) > 0.7 else 1
            else:
                ret = _bmesh.ops.create_cone(
                    bm_o, cap_ends=True, cap_tris=False, segments=24,
                    radius1=face_spec["r"], radius2=face_spec["r"] * 0.96, depth=face_spec["h"]
                )
                for v in ret["verts"]:
                    v.co = M_f @ v.co
                for f in bm_o.faces:
                    if all(v in ret["verts"] for v in f.verts):
                        f.material_index = 2 if f.normal.dot(N_d) > 0.7 else 1

        # Transform all verts from wrist.R local space -> lowerarm02.R child space
        _bmesh.ops.transform(bm_o, matrix=M_wr_to_child, verts=bm_o.verts)
        mesh = bpy.data.meshes.new(name + "_Mesh")
        bm_o.to_mesh(mesh)
        bm_o.free()
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        for m in mats:
            mesh.materials.append(m)

        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.parent = rig
        obj.parent_type = "BONE"
        obj.parent_bone = "lowerarm02.R"
        obj.color = (person_id / 255.0, 0.0, 0.0, 1.0)
        obj.hide_viewport = True
        obj.hide_render = True
        return obj

    m_silicone = _make_simple_mat("_Acc_Silicone", (0.04, 0.04, 0.045), metallic=0.0, roughness=0.55)
    m_oled = _make_simple_mat("_Acc_OLED", (0.015, 0.018, 0.025), metallic=0.1, roughness=0.04, coat=1.0)
    m_steel = _make_simple_mat("_Acc_Steel", (0.76, 0.78, 0.80), metallic=0.92, roughness=0.22)
    m_navy_dial = _make_simple_mat("_Acc_NavyDial", (0.03, 0.06, 0.14), metallic=0.2, roughness=0.06, coat=1.0)
    m_leather = _make_simple_mat("_Acc_Leather", (0.14, 0.07, 0.04), metallic=0.0, roughness=0.52)
    m_cream_dial = _make_simple_mat("_Acc_CreamDial", (0.82, 0.80, 0.75), metallic=0.05, roughness=0.08, coat=1.0)
    m_hairtie = _make_simple_mat("_Acc_HairTie", (0.03, 0.03, 0.035), metallic=0.0, roughness=0.82)

    objs = [
        _create_band_obj(
            "Acc_Wrist_Smartband", -0.024, 0.016, 0.0024, m_silicone,
            {"shape": "rect", "w": 0.020, "l": 0.034, "h": 0.007, "mat_case": m_silicone, "mat_dial": m_oled},
        ),
        _create_band_obj(
            "Acc_Wrist_WatchSilver", -0.024, 0.018, 0.0026, m_steel,
            {"shape": "round", "r": 0.018, "h": 0.008, "mat_case": m_steel, "mat_dial": m_navy_dial},
        ),
        _create_band_obj(
            "Acc_Wrist_WatchLeather", -0.024, 0.016, 0.0024, m_leather,
            {"shape": "round", "r": 0.016, "h": 0.0075, "mat_case": m_steel, "mat_dial": m_cream_dial},
        ),
        _create_band_obj("Acc_Wrist_HairTie", -0.022, 0.006, 0.0032, m_hairtie, None),
    ]
    print(f"[Phase 2] Built {len(objs)} auto-fitted wrist accessories (wrist rx={rx*1000:.1f}mm, rz={rz*1000:.1f}mm).")
    return objs


def randomize_wrist_accessory(acc_objs, rng, prob=0.45):
    """Randomly show at most one wrist accessory (prob=0.45), hiding the rest."""
    for o in acc_objs:
        o.hide_viewport = True
        o.hide_render = True
    if acc_objs and rng.random() < prob:
        chosen = rng.choice(acc_objs)
        chosen.hide_viewport = False
        chosen.hide_render = False
        return chosen.name
    return None


def _make_phone_materials():
    """Create shared photorealistic smartphone materials: everyday silicone/matte case, Gorilla Glass screen,
    anodized camera ring metal, dark sapphire lens glass, and warm LED flash."""
    # 0: Everyday phone case (color & roughness randomized per frame)
    m_case = bpy.data.materials.get("_Acc_PhoneCase")
    if m_case is None:
        m_case = bpy.data.materials.new("_Acc_PhoneCase")
    m_case.use_nodes = True
    nt = m_case.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.045, 0.048, 0.055, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.48
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.15
    tc = nt.nodes.new("ShaderNodeTexCoord")
    gr = nt.nodes.new("ShaderNodeTexNoise")
    gr.inputs["Scale"].default_value = 320.0
    gr.inputs["Detail"].default_value = 4.0
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.04
    bp.inputs["Distance"].default_value = 0.0005
    nt.links.new(tc.outputs["Object"], gr.inputs["Vector"])
    nt.links.new(gr.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 1: Glossy Gorilla Glass Screen (supports both screen-off mirror black & PIL UI textures!)
    m_screen = bpy.data.materials.get("_Acc_PhoneScreen")
    if m_screen is None:
        m_screen = bpy.data.materials.new("_Acc_PhoneScreen")
    m_screen.use_nodes = True
    nt_s = m_screen.node_tree
    nt_s.nodes.clear()
    out_s = nt_s.nodes.new("ShaderNodeOutputMaterial")
    bsdf_s = nt_s.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_s.inputs["Base Color"].default_value = (0.008, 0.010, 0.014, 1.0)
    bsdf_s.inputs["IOR"].default_value = 1.52
    bsdf_s.inputs["Roughness"].default_value = 0.032
    if "Specular IOR Level" in bsdf_s.inputs:
        bsdf_s.inputs["Specular IOR Level"].default_value = 0.65
    if "Coat Weight" in bsdf_s.inputs:
        bsdf_s.inputs["Coat Weight"].default_value = 1.0
        bsdf_s.inputs["Coat Roughness"].default_value = 0.02
    if "Emission Strength" in bsdf_s.inputs:
        bsdf_s.inputs["Emission Strength"].default_value = 0.0
    nt_s.links.new(bsdf_s.outputs["BSDF"], out_s.inputs["Surface"])

    # 2: Anodized metallic camera rings & side buttons
    m_metal = _make_simple_mat("_Acc_PhoneCamMetal", (0.28, 0.30, 0.33), metallic=0.90, roughness=0.22, coat=0.3)
    # 3: Recessed glossy sapphire camera lens glass
    m_lens = _make_simple_mat("_Acc_PhoneLensGlass", (0.006, 0.010, 0.022), metallic=0.15, roughness=0.02, coat=1.0)
    # 4: Warm LED flash module
    m_flash = _make_simple_mat("_Acc_PhoneFlash", (0.85, 0.80, 0.65), metallic=0.10, roughness=0.18, coat=0.6)
    return [m_case, m_screen, m_metal, m_lens, m_flash]


def _build_single_phone_for_side(rig, side="L", person_id=100, mats=None):
    """Build a realistic multi-part rounded smartphone (case + UV screen + triple rear camera island + buttons)
    rigidly anchored in 'wrist.{side}' bone-child space with zero palm/finger penetration."""
    import bmesh as _bmesh

    obj_name = f"Acc_Phone_{side}"
    existing = bpy.data.objects.get(obj_name)
    if existing and existing.parent == rig:
        return existing
    pb_w = rig.pose.bones.get(f"wrist.{side}")
    if pb_w is None:
        return None

    # Exact anatomical hand frame on .L or .R (guaranteed outward palm normal on both hands!)
    mw = rig.matrix_world
    p_w = mw @ pb_w.head
    p_idx = mw @ rig.pose.bones[f"finger2-1.{side}"].head
    p_mid = mw @ rig.pose.bones[f"finger3-1.{side}"].head
    p_rng = mw @ rig.pose.bones[f"finger4-1.{side}"].head
    p_pnk = mw @ rig.pose.bones[f"finger5-1.{side}"].head
    knuckle_mid = (p_idx + p_mid + p_rng + p_pnk) * 0.25
    hand_fwd = (knuckle_mid - p_w).normalized()
    radial_raw = (p_idx - p_pnk).normalized()
    palm_n = radial_raw.cross(hand_fwd) if side == "R" else hand_fwd.cross(radial_raw)
    palm_n.normalize()
    radial = (hand_fwd.cross(palm_n) if side == "R" else palm_n.cross(hand_fwd)).normalized()

    # Phone local axes: X = across width (towards thumb=+radial), Y = along length (towards fingers=+hand_fwd), Z = screen normal (+palm_n)
    # Rests cleanly on top of palm skin (+21mm along palm_n -> ~1-2mm snug contact, zero skin poke-through!)
    # Slight natural oblique hold (~7 deg tilt) & shifted 6mm toward fingers so 4 fingers wrap cleanly behind & around far bezel
    phone_x = radial
    phone_y = hand_fwd
    phone_z = palm_n
    if side == "L":
        # Flip local X so UV screen reads left-to-right upright on left hand too!
        phone_x = -radial
        phone_y = hand_fwd
        phone_z = phone_x.cross(phone_y).normalized()
        if phone_z.dot(palm_n) < 0:
            phone_x = -phone_x
            phone_z = palm_n

    tilt_ang = math.radians(-7.0 if side == "R" else 7.0)
    R_tilt = Matrix.Rotation(tilt_ang, 3, phone_z)
    px = (R_tilt @ phone_x).normalized()
    py = (R_tilt @ phone_y).normalized()
    pz = phone_z

    palm_center_w = (knuckle_mid * 0.48 + p_w * 0.52) + hand_fwd * 0.028 - radial * 0.004 + palm_n * 0.0255
    R_phone_w = Matrix((px, py, pz)).transposed().to_4x4()
    M_phone_w = Matrix.Translation(palm_center_w) @ R_phone_w

    M_wb = mw @ pb_w.matrix
    M_bone_child = M_wb @ Matrix.Translation((0.0, pb_w.length, 0.0))
    M_phone_child = M_bone_child.inverted() @ M_phone_w

    W_p, L_p, T_p = 0.073, 0.156, 0.0092  # Realistic modern smartphone with slim case (73 x 156 x 9.2 mm)
    bm_o = _bmesh.new()
    uv_layer = bm_o.loops.layers.uv.new("UVMap")

    # 1) Rounded Smartphone Case Body (mat 0)
    ret_body = _bmesh.ops.create_cube(bm_o, size=1.0)
    for v in ret_body["verts"]:
        v.co = Vector((v.co.x * W_p, v.co.y * L_p, v.co.z * T_p))
    # Round the 4 vertical corners sharply (5mm radius) and soften top/bottom case edges (1.5mm)
    bm_o.edges.ensure_lookup_table()
    vert_edges = [e for e in bm_o.edges if abs(e.verts[0].co.z - e.verts[1].co.z) > T_p * 0.5]
    _bmesh.ops.bevel(bm_o, geom=vert_edges, offset=0.0075, segments=4, affect="EDGES", clamp_overlap=True)
    bm_o.edges.ensure_lookup_table()
    rim_edges = [e for e in bm_o.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 0.0005]
    _bmesh.ops.bevel(bm_o, geom=rim_edges, offset=0.0016, segments=2, affect="EDGES", clamp_overlap=True)
    for f in bm_o.faces:
        f.material_index = 0
        f.smooth = True

    # 2) Crisp UV-Mapped Gorilla Glass Screen Panel inset inside top bezel (mat 1)
    sw, sl = (W_p - 0.0064) * 0.5, (L_p - 0.0080) * 0.5
    sz = T_p * 0.5 + 0.00025
    sv0 = bm_o.verts.new(Vector((-sw, -sl, sz)))
    sv1 = bm_o.verts.new(Vector((+sw, -sl, sz)))
    sv2 = bm_o.verts.new(Vector((+sw, +sl, sz)))
    sv3 = bm_o.verts.new(Vector((-sw, +sl, sz)))
    sf = bm_o.faces.new((sv0, sv1, sv2, sv3))
    sf.material_index = 1
    sf.smooth = False
    uv_coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for loop, uvc in zip(sf.loops, uv_coords):
        loop[uv_layer].uv = uvc

    # 3) Rear Triple-Camera Island (-Z face, upper-left corner) so phone looks 100% real from back too!
    isl_x, isl_y = -0.0155, +0.0505
    isl_w, isl_l, isl_h = 0.032, 0.033, 0.0022
    ret_isl = _bmesh.ops.create_cube(bm_o, size=1.0)
    for v in ret_isl["verts"]:
        v.co = Vector((v.co.x * isl_w + isl_x, v.co.y * isl_l + isl_y, v.co.z * isl_h - T_p * 0.5 - isl_h * 0.5))
    isl_faces = [f for f in bm_o.faces if all(v in ret_isl["verts"] for v in f.verts)]
    for f in isl_faces:
        f.material_index = 0
        f.smooth = True

    # 3 Metallic Camera Rings (mat 2) + 3 Recessed Sapphire Glass Lenses (mat 3) + LED Flash (mat 4)
    cam_z_ring = -T_p * 0.5 - isl_h - 0.0007
    for lx, ly in ((-0.0225, +0.0585), (-0.0225, +0.0435), (-0.0085, +0.0510)):
        ret_ring = _bmesh.ops.create_cone(
            bm_o, cap_ends=True, cap_tris=False, segments=16, radius1=0.0060, radius2=0.0058, depth=0.0014
        )
        for v in ret_ring["verts"]:
            v.co += Vector((lx, ly, cam_z_ring))
        for f in bm_o.faces:
            if all(v in ret_ring["verts"] for v in f.verts):
                f.material_index = 2
                f.smooth = True
        ret_lens = _bmesh.ops.create_cone(
            bm_o, cap_ends=True, cap_tris=False, segments=14, radius1=0.0044, radius2=0.0044, depth=0.0006
        )
        for v in ret_lens["verts"]:
            v.co += Vector((lx, ly, cam_z_ring - 0.00055))
        for f in bm_o.faces:
            if all(v in ret_lens["verts"] for v in f.verts):
                f.material_index = 3
                f.smooth = True

    ret_fl = _bmesh.ops.create_cone(
        bm_o, cap_ends=True, cap_tris=False, segments=10, radius1=0.0023, radius2=0.0023, depth=0.0006
    )
    for v in ret_fl["verts"]:
        v.co += Vector((-0.0085, +0.0605, -T_p * 0.5 - isl_h - 0.0002))
    for f in bm_o.faces:
        if all(v in ret_fl["verts"] for v in f.verts):
            f.material_index = 4
            f.smooth = True

    # 4) Side metallic power & volume buttons (mat 2)
    for by, bl in ((+0.022, 0.015), (+0.046, 0.022)):
        ret_bt = _bmesh.ops.create_cube(bm_o, size=1.0)
        for v in ret_bt["verts"]:
            v.co = Vector((v.co.x * 0.0016 + W_p * 0.5 + 0.0004, v.co.y * bl + by, v.co.z * 0.0028))
        for f in bm_o.faces:
            if all(v in ret_bt["verts"] for v in f.verts):
                f.material_index = 2

    _bmesh.ops.transform(bm_o, matrix=M_phone_child, verts=bm_o.verts)

    mesh = bpy.data.meshes.new(f"{obj_name}_Mesh")
    bm_o.to_mesh(mesh)
    bm_o.free()
    for m in mats:
        mesh.materials.append(m)

    obj = bpy.data.objects.new(obj_name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = rig
    obj.parent_type = "BONE"
    obj.parent_bone = f"wrist.{side}"
    obj.color = (person_id / 255.0, 0.0, 0.0, 1.0)
    obj.hide_viewport = True
    obj.hide_render = True
    return obj


def build_hand_phone_props(rig, person_id=100):
    """Build paired high-detail rounded smartphones for BOTH free hands (.L and .R)."""
    mats = _make_phone_materials()
    pool = {}
    for side in ("L", "R"):
        obj = _build_single_phone_for_side(rig, side=side, person_id=person_id, mats=mats)
        if obj is not None:
            pool[side] = obj
    print(f"[Sim2Real] Built dual-hand detailed smartphone props: {list(pool.keys())} (rounded case + UV screen + triple camera).")
    return pool


def build_left_hand_phone_prop(rig, person_id=100):
    """Backward-compatible wrapper returning the dual-hand smartphone pool."""
    return build_hand_phone_props(rig, person_id=person_id)


def hide_hand_phones(phone_pool):
    """Hide all smartphone props cleanly (used on two-handed grips or fallback frames)."""
    if not phone_pool:
        return
    objs = phone_pool.values() if isinstance(phone_pool, dict) else [phone_pool]
    for o in objs:
        if o is not None:
            o.hide_viewport = True
            o.hide_render = True


def randomize_hand_phone(phone_pool, rng, free_side="L", prob=0.55):
    """Show/hide smartphone strictly on the NON-GRASPING free_side (.L or .R), randomizing everyday case color
    and screen state (55% sleek dark mirror screen-off, 45% realistic low-brightness UI texture)."""
    hide_hand_phones(phone_pool)
    if not phone_pool:
        return None
    phone_obj = phone_pool.get(free_side) if isinstance(phone_pool, dict) else (phone_pool if free_side == "L" else None)
    if phone_obj is None or (rng.random() >= prob):
        return None

    phone_obj.hide_viewport = False
    phone_obj.hide_render = False

    # Randomize everyday phone case color & matte/silicone sheen
    m_case = bpy.data.materials.get("_Acc_PhoneCase")
    if m_case and m_case.use_nodes:
        bsdf_c = next((n for n in m_case.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf_c:
            case_rgb = rng.choice([
                (0.032, 0.035, 0.040),  # matte obsidian black (most common)
                (0.055, 0.060, 0.068),  # dark space grey
                (0.065, 0.095, 0.165),  # midnight navy silicone
                (0.140, 0.185, 0.155),  # muted sage green
                (0.580, 0.545, 0.485),  # warm sand / cream case
                (0.195, 0.058, 0.072),  # deep wine burgundy
                (0.260, 0.275, 0.300),  # translucent smoky grey
            ])
            bsdf_c.inputs["Base Color"].default_value = (*case_rgb, 1.0)
            bsdf_c.inputs["Roughness"].default_value = rng.uniform(0.36, 0.62)

    # Randomize screen: 65% glossy black mirror screen-off (most authentic in CCTV, like pose/1000153881!), 35% dimmed UI!
    screen_on = (rng.random() < 0.35)
    m_screen = bpy.data.materials.get("_Acc_PhoneScreen")
    screen_label = "screen_off"
    if m_screen and m_screen.use_nodes:
        nt_s = m_screen.node_tree
        nt_s.nodes.clear()
        out_s = nt_s.nodes.new("ShaderNodeOutputMaterial")
        bsdf_s = nt_s.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf_s.inputs["IOR"].default_value = 1.52
        bsdf_s.inputs["Roughness"].default_value = 0.032
        if "Specular IOR Level" in bsdf_s.inputs:
            bsdf_s.inputs["Specular IOR Level"].default_value = 0.65
        if "Coat Weight" in bsdf_s.inputs:
            bsdf_s.inputs["Coat Weight"].default_value = 1.0
            bsdf_s.inputs["Coat Roughness"].default_value = 0.02

        ui_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "phone_screens")
        ui_files = sorted(
            os.path.join(ui_dir, f) for f in os.listdir(ui_dir) if f.lower().endswith(".png")
        ) if os.path.isdir(ui_dir) else []

        if screen_on and ui_files:
            ui_path = rng.choice(ui_files)
            img = _load_image_cached(ui_path, colorspace="sRGB")
            tex = nt_s.nodes.new("ShaderNodeTexImage")
            tex.image = img
            tex.extension = "CLIP"
            nt_s.links.new(tex.outputs["Color"], bsdf_s.inputs["Base Color"])
            if "Emission Color" in bsdf_s.inputs:
                nt_s.links.new(tex.outputs["Color"], bsdf_s.inputs["Emission Color"])
            if "Emission Strength" in bsdf_s.inputs:
                # Subtle realistic indoor CCTV phone screen brightness (NEVER bright flat cartoon white!)
                bsdf_s.inputs["Emission Strength"].default_value = rng.uniform(0.28, 0.52)
            screen_label = f"ui:{os.path.splitext(os.path.basename(ui_path))[0]}"
        else:
            bsdf_s.inputs["Base Color"].default_value = (0.008, 0.010, 0.014, 1.0)
            if "Emission Strength" in bsdf_s.inputs:
                bsdf_s.inputs["Emission Strength"].default_value = 0.0
            screen_label = "screen_off"
        nt_s.links.new(bsdf_s.outputs["BSDF"], out_s.inputs["Surface"])

    return f"{free_side}:{screen_label}"


def randomize_left_hand_phone(phone_obj, rng, prob=0.45):
    """Backward-compatible wrapper."""
    return randomize_hand_phone(phone_obj, rng, free_side="L", prob=prob)


# ---------------------------------------------------------------------------
# Phase 2.5: REAL Dynamic Customer Body Stance, Leg Pose, Forward Lean & Auto-Grounding
# ---------------------------------------------------------------------------
def ground_rig_shoes_to_floor(rig, floor_z):
    """Snap rig.location.z so the lowest evaluated shoe/foot vertex touches floor_z cleanly (0.0mm float)."""
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    min_z = None
    for o in bpy.data.objects:
        if o.type != "MESH" or o.parent != rig or o.hide_render or o.parent_type == "BONE":
            continue
        lname = o.name.lower()
        if not any(k in lname for k in ("shoe", "human", "foot")):
            continue
        eo = o.evaluated_get(dg)
        me = eo.to_mesh()
        if len(me.vertices) > 0:
            M = eo.matrix_world
            for v in me.vertices:
                wz = (M @ v.co).z
                if min_z is None or wz < min_z:
                    min_z = wz
        eo.to_mesh_clear()
    if min_z is not None:
        rig.location.z += (float(floor_z) - float(min_z))
        bpy.context.view_layer.update()


RIGHT_DOOR_MESH_NAMES = {"右侧玻璃门白模", "右门上横框", "右门下横框", "右门右竖框", "右门左竖框"}


def randomize_cabinet_doors(rng, right_angle_range=(58.0, 126.0)):
    """Randomize right glass door opening angle across real-world range (58 deg half-open -> 126 deg wide-open)."""
    hinge_r = bpy.data.objects.get("右玻璃门_旋转开关")
    if hinge_r is None:
        return {"right_door_deg": 62.7}
    lo, hi = float(right_angle_range[0]), float(right_angle_range[1])
    # Real customers open fridge doors wide enough to stand centered or right: 25% half, 40% normal, 35% wide-open!
    band = rng.choices(["half", "normal", "wide"], weights=[0.25, 0.40, 0.35], k=1)[0]
    if band == "half":
        deg = rng.uniform(lo, min(78.0, hi))
    elif band == "wide":
        deg = rng.uniform(max(100.0, lo), hi)
    else:
        deg = rng.uniform(max(78.0, lo), min(102.0, hi))
    hinge_r.rotation_mode = "XYZ"
    hinge_r.rotation_euler.z = math.radians(deg)
    bpy.context.view_layer.update()
    return {"right_door_deg": round(deg, 1), "door_band": band}


def randomize_customer_stance_and_left_arm(
    rig, base_loc, base_rot_euler, char_base_pose, rng,
    holding_phone=False, door_angle_deg=75.0, grasp_side="R", spatial_zone=None,
):
    """Place customer across 10 alive, diverse real-world postures distilled from train_split1/ (293 real photos)
    & pose/ (30 real photos):
      - left_profile_lean   : side-profile yaw -48..-74 deg, leaning in from left (ts1_1/#03,#06,#11, ts1_2/#15)
      - right_profile_reach : side-profile yaw +48..+74 deg, leaning in from right (ts1_1/#07,#12, ts1_2/#07,#12)
      - close_deep_lean     : close & leaning deeply 20-32 deg into doorway (ts1_1/#01,#03, ts1_2/#00,#01, noodles/#00)
      - close_closeup_pull  : close foreground reach pulling item near top lens (ts1_1/#05, ts1_2/#09,#14, noodles/#01,#02)
      - stride_step_left    : asymmetric walking stride (left foot forward, weight shifted, twisted hips/shoulders)
      - stride_step_right   : asymmetric walking stride (right foot forward, relaxed knee flex)
      - casual_angled_browse: relaxed S-curve angled browse stance
      - back_step_pullout   : stepping back pulling item out, full legs/stride visible (ts1_1/#09, ts1_2/#05,#06,#13)
      - half_open_peek      : peeking/leaning around a 52-74 deg half-open glass door (ts1_1/#04,#07, noodles/#05)
      - low_shelf_bend      : natural knee-bend + forward lean reaching down to lower shelves

    Also poses the NON-GRASPING free arm in 5 natural, alive human behaviors (chest-ready bend, door-brace reach,
    hip casual bend, counterbalance swing, or softly bent hang — with relaxed curled fingers, never stiff mannequin sticks!).
    """
    from mathutils import Quaternion

    if grasp_side == "L":
        cands = ["close_deep_lean", "close_closeup_pull", "stride_step_left", "stride_step_right",
                 "casual_angled_browse", "back_step_pullout", "low_shelf_bend"]
        weights = [0.16, 0.14, 0.12, 0.12, 0.12, 0.10, 0.10]
        if door_angle_deg >= 74.0:
            cands.append("right_profile_reach"); weights.append(0.18)
        if door_angle_deg < 78.0:
            cands.append("half_open_peek"); weights.append(0.14)
    else:
        cands = ["left_profile_lean", "close_deep_lean", "close_closeup_pull", "stride_step_left",
                 "stride_step_right", "casual_angled_browse", "back_step_pullout", "low_shelf_bend"]
        weights = [0.16, 0.15, 0.13, 0.11, 0.11, 0.11, 0.09, 0.09]
        if door_angle_deg < 78.0:
            cands.append("half_open_peek"); weights.append(0.16)
        if door_angle_deg >= 78.0:
            cands.append("right_profile_reach"); weights.append(0.12)

    stance_name = rng.choices(cands, weights=weights, k=1)[0]

    # World coordinates of the open right doorway bay: X in [0.00, +0.57] (center X = +0.28, camera at X = +0.34)!
    # Previously shifting around base_loc.x = -0.15 trapped 100% of customers on the LEFT edge of the image.
    # Now we sample true world_x cleanly across LEFT [-0.26,+0.04], CENTER [+0.04,+0.30], AND RIGHT [+0.26,x_max_door]!
    # Smooth exact door-clearance cap for customer torso center X (door hinge X=+0.57, Y=-0.39; torso Y~-0.85)
    if door_angle_deg < 90.0:
        x_door_at_body = 0.57 - 0.46 / max(0.45, math.tan(math.radians(max(45.0, door_angle_deg))))
        x_max_door = max(0.10, min(0.36, x_door_at_body - 0.22))
    else:
        x_max_door = min(0.46, 0.34 + 0.004 * (door_angle_deg - 90.0))

    if stance_name == "left_profile_lean":
        world_x = rng.uniform(-0.26, 0.04)
        dy = rng.uniform(-0.06, 0.16)
        dyaw_deg = rng.uniform(-62.0, -34.0)
    elif stance_name == "right_profile_reach":
        world_x = rng.uniform(max(0.16, x_max_door - 0.20), x_max_door)
        dy = rng.uniform(-0.06, 0.16)
        dyaw_deg = rng.uniform(32.0, 62.0)
    elif stance_name == "close_deep_lean":
        world_x = rng.uniform(-0.08, min(0.42, x_max_door))
        dy = rng.uniform(0.12, 0.26)
        dyaw_deg = rng.uniform(-28.0, 28.0)
    elif stance_name == "close_closeup_pull":
        world_x = rng.uniform(-0.10, min(0.44, x_max_door))
        dy = rng.uniform(0.08, 0.22)
        dyaw_deg = rng.uniform(-34.0, 34.0)
    elif stance_name in ("stride_step_left", "stride_step_right"):
        world_x = rng.uniform(-0.16, min(0.46, x_max_door))
        dy = rng.uniform(-0.10, 0.16)
        dyaw_deg = rng.uniform(-36.0, 36.0)
    elif stance_name == "back_step_pullout":
        world_x = rng.uniform(-0.12, min(0.44, x_max_door))
        dy = rng.uniform(-0.20, -0.04)
        dyaw_deg = rng.uniform(-30.0, 30.0)
    elif stance_name == "half_open_peek":
        world_x = rng.uniform(-0.22, min(0.18, x_max_door))
        dy = rng.uniform(-0.02, 0.16)
        dyaw_deg = rng.uniform(-42.0, 18.0)
    elif stance_name == "low_shelf_bend":
        world_x = rng.uniform(-0.08, min(0.42, x_max_door))
        dy = rng.uniform(0.00, 0.16)
        dyaw_deg = rng.uniform(-28.0, 28.0)
    else:  # casual_angled_browse
        world_x = rng.uniform(-0.14, min(0.48, x_max_door))
        dy = rng.uniform(-0.08, 0.16)
        dyaw_deg = rng.uniform(-40.0, 40.0)

    # Align stance X/Y smoothly with the target spatial_zone while keeping shoulder >=24cm behind wrist!
    if spatial_zone == "shelf_reach_in":
        world_x = rng.uniform(-0.02, min(0.42, x_max_door))
        dy = rng.uniform(0.06, 0.18)
        dyaw_deg = rng.uniform(-22.0, 22.0)
    elif spatial_zone == "mid_doorway_right" and x_max_door >= 0.24:
        world_x = rng.uniform(0.14, x_max_door)
        dy = rng.uniform(-0.02, 0.14)
        dyaw_deg = rng.uniform(-14.0, 44.0)
    elif spatial_zone == "lens_closeup":
        world_x = rng.uniform(-0.04, min(0.40, x_max_door))
        dy = rng.uniform(0.00, 0.12)
        dyaw_deg = rng.uniform(-26.0, 26.0)
    elif spatial_zone == "mid_doorway_left":
        world_x = rng.uniform(-0.24, 0.14)
        dy = rng.uniform(-0.08, 0.12)
        dyaw_deg = rng.uniform(-48.0, 12.0)

    dx = world_x - base_loc.x
    rig.location = Vector((world_x, base_loc.y + dy, base_loc.z))
    rig.rotation_mode = "XYZ"
    rig.rotation_euler = Euler((base_rot_euler.x, base_rot_euler.y, base_rot_euler.z + math.radians(dyaw_deg)), "XYZ")

    q_out = dict(char_base_pose)

    def _mul_euler(bn, rx, ry, rz):
        if bn in q_out:
            q0 = Quaternion(q_out[bn])
            dq = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ").to_quaternion()
            qn = (q0 @ dq).normalized()
            q_out[bn] = [qn.w, qn.x, qn.y, qn.z]

    # Natural, ergonomically verified multi-segment spine flexion (4-12 deg — NEVER hunched turtle-neck!)
    # Verified MPFB2 leg axes: upperleg01 +X=backward, -X=forward; +Z=rightward (-X), so:
    #   Left leg OUTWARD abduction = NEGATIVE Z (-2..-7 deg); Right leg OUTWARD abduction = POSITIVE Z (+2..+7 deg)!
    if stance_name == "close_deep_lean":
        bend = rng.uniform(7.5, 11.5)
        tw = rng.uniform(-10.0, 10.0)
        _mul_euler("spine05", bend * 0.34, tw * 0.4, rng.uniform(-2, 2))
        _mul_euler("spine04", bend * 0.36, tw * 0.4, rng.uniform(-2, 2))
        _mul_euler("spine03", bend * 0.30, tw * 0.2, 0.0)
        _mul_euler("neck01", rng.uniform(-3, 2), rng.uniform(-8, 8), 0.0)
        kn = rng.uniform(6.0, 11.0)
        _mul_euler("upperleg01.L", -kn * 0.55 + rng.uniform(-3, 3), rng.uniform(2, 7), rng.uniform(-6.5, -2.5))
        _mul_euler("upperleg01.R", -kn * 0.50 + rng.uniform(-3, 3), rng.uniform(-7, -2), rng.uniform(2.5, 6.5))
        _mul_euler("lowerleg01.L", kn, 0.0, 0.0)
        _mul_euler("lowerleg01.R", kn * 0.9, 0.0, 0.0)
    elif stance_name == "low_shelf_bend":
        bend = rng.uniform(8.5, 12.5)
        tw = rng.uniform(-10.0, 10.0)
        _mul_euler("spine05", bend * 0.35, tw * 0.4, 0.0)
        _mul_euler("spine04", bend * 0.35, tw * 0.4, 0.0)
        _mul_euler("spine03", bend * 0.30, tw * 0.2, 0.0)
        _mul_euler("neck01", rng.uniform(-4, 2), rng.uniform(-8, 8), 0.0)
        kn = rng.uniform(10.0, 17.0)
        _mul_euler("upperleg01.L", -kn * 0.65, rng.uniform(2, 7), rng.uniform(-7.0, -3.0))
        _mul_euler("upperleg01.R", -kn * 0.60, rng.uniform(-7, -2), rng.uniform(3.0, 7.0))
        _mul_euler("lowerleg01.L", kn * 1.0, 0.0, 0.0)
        _mul_euler("lowerleg01.R", kn * 0.92, 0.0, 0.0)
    elif stance_name in ("left_profile_lean", "half_open_peek"):
        bend = rng.uniform(5.0, 10.0)
        tw = rng.uniform(5.0, 14.0)  # torso twists cleanly toward open cabinet!
        _mul_euler("spine05", bend * 0.32, tw * 0.4, rng.uniform(-2, 2))
        _mul_euler("spine04", bend * 0.38, tw * 0.4, rng.uniform(-2, 2))
        _mul_euler("spine03", bend * 0.30, tw * 0.2, 0.0)
        _mul_euler("neck01", rng.uniform(-2, 4), rng.uniform(4, 12), 0.0)
        step = rng.uniform(7.0, 13.0)
        _mul_euler("upperleg01.R", -step, rng.uniform(-7, -2), rng.uniform(2.5, 6.5))
        _mul_euler("lowerleg01.R", step * 0.72, 0.0, 0.0)
        _mul_euler("upperleg01.L", step * 0.65, rng.uniform(2, 7), rng.uniform(-6.5, -2.5))
        _mul_euler("lowerleg01.L", rng.uniform(5, 10), 0.0, 0.0)
    elif stance_name == "right_profile_reach":
        bend = rng.uniform(5.0, 10.0)
        tw = rng.uniform(-14.0, -5.0)
        _mul_euler("spine05", bend * 0.32, tw * 0.4, rng.uniform(-2, 2))
        _mul_euler("spine04", bend * 0.38, tw * 0.4, rng.uniform(-2, 2))
        _mul_euler("spine03", bend * 0.30, tw * 0.2, 0.0)
        _mul_euler("neck01", rng.uniform(-2, 4), rng.uniform(-12, -4), 0.0)
        step = rng.uniform(7.0, 13.0)
        _mul_euler("upperleg01.L", -step, rng.uniform(2, 7), rng.uniform(-6.5, -2.5))
        _mul_euler("lowerleg01.L", step * 0.72, 0.0, 0.0)
        _mul_euler("upperleg01.R", step * 0.65, rng.uniform(-7, -2), rng.uniform(2.5, 6.5))
        _mul_euler("lowerleg01.R", rng.uniform(5, 10), 0.0, 0.0)
    elif stance_name in ("stride_step_left", "stride_step_right"):
        bend = rng.uniform(4.5, 9.5)
        s_dir = 1.0 if stance_name == "stride_step_left" else -1.0
        tw = rng.uniform(-10.0, 10.0)
        _mul_euler("spine05", bend * 0.35, tw * 0.4, rng.uniform(-2, 2))
        _mul_euler("spine04", bend * 0.35, tw * 0.4, 0.0)
        _mul_euler("spine03", bend * 0.30, tw * 0.2, 0.0)
        _mul_euler("neck01", rng.uniform(-2, 4), rng.uniform(-8, 8), 0.0)
        step = rng.uniform(8.0, 14.0) * s_dir
        _mul_euler("upperleg01.L", -step, rng.uniform(2, 7), rng.uniform(-6.5, -2.5))
        _mul_euler("lowerleg01.L", max(5.0, abs(step) * (0.72 if s_dir > 0 else 0.45)), 0.0, 0.0)
        _mul_euler("upperleg01.R", step * 0.80, rng.uniform(-7, -2), rng.uniform(2.5, 6.5))
        _mul_euler("lowerleg01.R", max(5.0, abs(step) * (0.72 if s_dir < 0 else 0.45)), 0.0, 0.0)
    else:  # close_closeup_pull, back_step_pullout, casual_angled_browse
        bend = rng.uniform(4.5, 9.5)
        tw = rng.uniform(-11.0, 11.0)
        _mul_euler("spine05", bend * 0.34, tw * 0.4, rng.uniform(-2, 2))
        _mul_euler("spine04", bend * 0.36, tw * 0.4, rng.uniform(-2, 2))
        _mul_euler("spine03", bend * 0.30, tw * 0.2, 0.0)
        _mul_euler("neck01", rng.uniform(-2, 4), rng.uniform(-10, 10), 0.0)
        ab = rng.uniform(2.5, 6.5)
        _mul_euler("upperleg01.L", rng.uniform(-7, 4), rng.uniform(2, 7), -ab)
        _mul_euler("upperleg01.R", rng.uniform(-4, 7), rng.uniform(-7, -2), ab)
        _mul_euler("lowerleg01.L", rng.uniform(4, 10), 0.0, 0.0)
        _mul_euler("lowerleg01.R", rng.uniform(4, 10), 0.0, 0.0)

    # Pose the NON-GRASPING free arm naturally beside the torso/hip (verified MPFB2 mirrored rest axes:
    # +X = swing forward, -X = swing backward; +Z = outward on .L, -Z = outward on .R; lowerarm01 +X = bend elbow forward!)
    if grasp_side == "L":
        for bn_l in ("clavicle.L", "shoulder01.L", "upperarm01.L", "upperarm02.L", "lowerarm01.L", "lowerarm02.L", "wrist.L"):
            bn_r = bn_l[:-2] + ".R"
            if bn_l in char_base_pose and bn_r in q_out:
                ql = char_base_pose[bn_l]
                q_out[bn_r] = [ql[0], ql[1], -ql[2], -ql[3]]
        for fi in (1, 2, 3, 4, 5):
            for j in (1, 2, 3):
                bn_l = f"finger{fi}-{j}.L"
                bn_r = f"finger{fi}-{j}.R"
                if bn_l in char_base_pose and bn_r in q_out:
                    ql = char_base_pose[bn_l]
                    q_out[bn_r] = [ql[0], ql[1], -ql[2], -ql[3]]

    free_side = "L" if grasp_side == "R" else "R"
    out_z = 1.0 if free_side == "L" else -1.0  # +Z moves .L outward, -Z moves .R outward!
    supin_sign = -1.0 if free_side == "L" else 1.0  # Verified in Blender: -Y supinates .L (palm up), +Y supinates .R!

    if holding_phone:
        # Authentic QR-scan customer phone-holding postures (distilled from pose/1000153881 & train_split1/):
        #   65% waist_screen_up : raised gently in front of waist/stomach, screen facing UP toward customer/lens!
        #   35% side_carry      : relaxed downward hold beside hip/thigh (shows rear camera island or side bezel!)
        free_arm_mode = rng.choices(["phone_waist_screen_up", "phone_side_carry"], weights=[0.65, 0.35], k=1)[0]
        if free_arm_mode == "phone_waist_screen_up":
            _mul_euler(f"upperarm01.{free_side}", rng.uniform(6.0, 14.0), rng.uniform(-4.0, 4.0), rng.uniform(9.5, 15.5) * out_z)
            _mul_euler(f"lowerarm01.{free_side}", rng.uniform(52.0, 72.0), 0.0, 0.0)
            _mul_euler(f"lowerarm02.{free_side}", 0.0, rng.uniform(42.0, 62.0) * supin_sign, 0.0)
            _mul_euler(f"wrist.{free_side}", rng.uniform(-5.0, 7.0), 0.0, rng.uniform(-5.0, 5.0))
        else:
            _mul_euler(f"upperarm01.{free_side}", rng.uniform(1.0, 8.0), rng.uniform(-4.0, 4.0), rng.uniform(8.0, 14.0) * out_z)
            _mul_euler(f"lowerarm01.{free_side}", rng.uniform(26.0, 44.0), 0.0, 0.0)
            _mul_euler(f"lowerarm02.{free_side}", 0.0, rng.uniform(-18.0, 22.0) * supin_sign, 0.0)
            _mul_euler(f"wrist.{free_side}", rng.uniform(-6.0, 6.0), 0.0, rng.uniform(-5.0, 5.0))

        # Anatomical phone-cradle finger wrap: 4 fingers gently hug the phone back & lip WITHOUT poking over the front screen!
        for k, fi in enumerate((2, 3, 4, 5)):
            for j, base_deg in ((1, 10.0 + 1.5 * k), (2, 26.0 + 2.5 * k), (3, 18.0 + 2.0 * k)):
                bn = f"finger{fi}-{j}.{free_side}"
                if bn in q_out:
                    e = Euler((math.radians(base_deg), 0.0, 0.0), "XYZ").to_quaternion()
                    q_out[bn] = [e.w, e.x, e.y, e.z]
        th_sgn = 1.0 if free_side == "R" else -1.0
        for j, (rx, ry, rz) in ((1, (14.0, -16.0 * th_sgn, -10.0 * th_sgn)), (2, (10.0, 0.0, 0.0)), (3, (8.0, 0.0, 0.0))):
            bn = f"finger1-{j}.{free_side}"
            if bn in q_out:
                e = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ").to_quaternion()
                q_out[bn] = [e.w, e.x, e.y, e.z]
    else:
        free_arm_mode = rng.choices(
            ["relaxed_natural_hang", "gentle_waist_rest", "subtle_stride_swing"],
            weights=[0.55, 0.30, 0.15],
            k=1,
        )[0]

        # Always keep free arm comfortably hanging near hip/thigh (NEVER sticking straight forward or jammed behind hip!)
        if free_arm_mode == "gentle_waist_rest":
            _mul_euler(f"upperarm01.{free_side}", rng.uniform(-3.0, 7.0), rng.uniform(-4, 4), rng.uniform(3.0, 8.0) * out_z)
            _mul_euler(f"lowerarm01.{free_side}", rng.uniform(22.0, 38.0), 0.0, 0.0)
        elif free_arm_mode == "subtle_stride_swing":
            _mul_euler(f"upperarm01.{free_side}", rng.uniform(-10.0, -3.0), rng.uniform(-4, 4), rng.uniform(3.0, 8.0) * out_z)
            _mul_euler(f"lowerarm01.{free_side}", rng.uniform(12.0, 22.0), 0.0, 0.0)
        else:  # relaxed_natural_hang
            _mul_euler(f"upperarm01.{free_side}", rng.uniform(-4.0, 5.0), rng.uniform(-4, 4), rng.uniform(2.0, 6.5) * out_z)
            _mul_euler(f"lowerarm01.{free_side}", rng.uniform(12.0, 24.0), 0.0, 0.0)

        # Relaxed softly closed natural fingers on the free hand (never rigid straight or hovering open claw!)
        curl_s = rng.uniform(0.95, 1.45)
        for k, fi in enumerate((2, 3, 4, 5)):
            casc = 1.0 + 0.14 * k
            for j, base_deg in ((1, 22.0), (2, 32.0), (3, 18.0)):
                bn = f"finger{fi}-{j}.{free_side}"
                if bn in q_out:
                    e = Euler((math.radians(base_deg * casc * curl_s), 0.0, 0.0), "XYZ").to_quaternion()
                    q_out[bn] = [e.w, e.x, e.y, e.z]

    return q_out, {
        "stance": stance_name,
        "free_arm_mode": free_arm_mode,
        "grasp_side": grasp_side,
        "dx_m": round(dx, 3),
        "dy_m": round(dy, 3),
        "dyaw_deg": round(dyaw_deg, 1),
    }


# ---------------------------------------------------------------------------
# Phase 3.1: Blender Compositor Surveillance CCTV Optics (Zero-Warp Pixel-Exact!)
# ---------------------------------------------------------------------------
def setup_cctv_compositor_phase3(scene, fog_glow=True, dispersion=0.0035):
    """Configure zero-warp surveillance camera optical bloom & subtle edge chromatic dispersion
    supporting both Blender 5.0+ (`scene.compositing_node_group`) and Blender 4.5 LTS (`scene.node_tree`).

    Uses distort=0.0 so YOLO/COCO instance masks & 16-bit depth maps remain 100.00% pixel-aligned!
    Toggled ON strictly during render_rgb(), OFF during depth & Workbench mask passes.
    """
    is_b5 = hasattr(scene, "compositing_node_group")
    if is_b5:
        ng = bpy.data.node_groups.get("_Synth_CCTV_Compositor")
        if ng is None:
            ng = bpy.data.node_groups.new("_Synth_CCTV_Compositor", "CompositorNodeTree")
        ng.nodes.clear()
        has_out_sock = any(
            getattr(item, "in_out", None) == "OUTPUT" and item.name == "Image"
            for item in ng.interface.items_tree
        )
        if not has_out_sock:
            ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        rl = ng.nodes.new("CompositorNodeRLayers")
        out = ng.nodes.new("NodeGroupOutput")
    else:
        scene.use_nodes = True
        ng = scene.node_tree
        ng.nodes.clear()
        rl = ng.nodes.new("CompositorNodeRLayers")
        out = ng.nodes.new("CompositorNodeComposite")
    cur_sock = rl.outputs["Image"]

    if fog_glow:
        try:
            gl = ng.nodes.new("CompositorNodeGlare")
            if hasattr(gl, "glare_type"):
                gl.glare_type = "FOG_GLOW"
            if hasattr(gl, "quality"):
                gl.quality = "MEDIUM"
            if "Threshold" in gl.inputs:
                gl.inputs["Threshold"].default_value = 3.0
            elif hasattr(gl, "threshold"):
                gl.threshold = 3.0
            if "Strength" in gl.inputs:
                gl.inputs["Strength"].default_value = 0.075
            elif "Mix" in gl.inputs:
                gl.inputs["Mix"].default_value = -0.925
            elif hasattr(gl, "mix"):
                gl.mix = -0.925
            if "Size" in gl.inputs:
                gl.inputs["Size"].default_value = 0.55 if gl.inputs["Size"].type == "VALUE" else 7
            elif hasattr(gl, "size"):
                gl.size = 7
            ng.links.new(cur_sock, gl.inputs["Image"])
            cur_sock = gl.outputs["Image"]
        except Exception as e:
            print(f"[Phase 3] Fog Glow skipped ({e})")

    if dispersion and dispersion > 1e-5:
        try:
            ld = ng.nodes.new("CompositorNodeLensdist")
            if "Distortion" in ld.inputs:
                ld.inputs["Distortion"].default_value = 0.0  # zero geometric warp -> 100% GT alignment
            elif "Distort" in ld.inputs:
                ld.inputs["Distort"].default_value = 0.0
            if "Dispersion" in ld.inputs:
                ld.inputs["Dispersion"].default_value = float(dispersion)
            ng.links.new(cur_sock, ld.inputs["Image"])
            cur_sock = ld.outputs["Image"]
        except Exception as e:
            print(f"[Phase 3] Lens Dispersion skipped ({e})")

    ng.links.new(cur_sock, out.inputs["Image"])
    if is_b5:
        scene.compositing_node_group = ng
    scene.render.use_compositing = False
    print(f"[Phase 3] Configured CCTV Compositor (blender5={is_b5}, fog_glow={fog_glow}, dispersion={dispersion}).")
    return True


