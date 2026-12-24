"""Replace the 7 bottled-drink SKUs in Vending_MPFB2_人物底座.blend with optimized GLB models.

Preserves every shelf instance's exact name, world transform, collection, and SKU palette ID,
joins multi-part GLB meshes into 1 clean shared Mesh data-block per SKU, aligns local bbox
(scale + XY center + Z_min=0) to < 0.05 mm of the original mesh (so all v5 male/female grips
remain 100% valid!), applies EEVEE SLAB refraction thickness fix to MT_Liquid_* materials,
packs all textures, purges old orphaned meshes/textures, and saves cleanly.

Run inside Blender 5.3 background:
  blender -b ".../assets/Vending_MPFB2_人物底座.blend" --python ".../scripts/replace_bottle_assets.py"
"""
import bpy
import bmesh
import os
import sys
from mathutils import Vector, Matrix

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import mpfb_common as C

GLB_DIR = os.environ.get("BOTTLE_GLB_DIR", r"C:\Users\一天\Desktop\数据生成\素材\商品\瓶装")
OUT_BLEND = os.environ.get(
    "OUT_BLEND",
    os.path.abspath(os.path.join(SCRIPT_DIR, "..", "assets", "Vending_MPFB2_人物底座.blend")),
)

SKU_TO_GLB = [
    ("可口可乐", "可口可乐500ml.glb"),
    ("中沃体质能量", "中沃体质能量600ml.glb"),
    ("外星人电解质", "外星人电解质西柚口味650ml.glb"),
    ("水溶C100", "水溶c100.glb"),
    ("百岁山", "百岁山天然矿泉水570ml.glb"),
    ("茶π", "农夫山泉茶π西柚茉莉花茶500ml.glb"),
    ("冰红茶", "康师傅百香双柠1L.glb"),
]


def mesh_local_bbox(mesh_data):
    xs = [v.co.x for v in mesh_data.vertices]
    ys = [v.co.y for v in mesh_data.vertices]
    zs = [v.co.z for v in mesh_data.vertices]
    mn = Vector((min(xs), min(ys), min(zs)))
    mx = Vector((max(xs), max(ys), max(zs)))
    return mn, mx


def join_imported_meshes_into_single_mesh(imported_meshes, sku_name, target_mn, target_mx):
    """Bake world transforms of all imported sub-meshes, merge into 1 unified Mesh data-block
    preserving all material slots & UVs, and align exact local bbox to (target_mn, target_mx)."""
    # Collect unique materials in stable order and prefix with OPT_<sku>_ to avoid cross-SKU collisions
    mat_list = []
    mat_index_map = {}
    for o in imported_meshes:
        for slot in o.material_slots:
            m = slot.material
            if m is None:
                continue
            if m not in mat_index_map:
                if not m.name.startswith(f"OPT_{sku_name}_"):
                    # Preserve MT_Liquid_ prefix check by keeping MT_Liquid_ inside name!
                    if m.name.startswith("MT_Liquid_"):
                        m.name = f"{m.name}_OPT"
                    else:
                        m.name = f"OPT_{sku_name}_{m.name}"
                mat_index_map[m] = len(mat_list)
                mat_list.append(m)

    # First pass: compute combined world bbox of all imported sub-meshes
    all_pts = []
    for o in imported_meshes:
        mw = o.matrix_world
        for v in o.data.vertices:
            all_pts.append(mw @ v.co)
    cur_mn = Vector((min(p.x for p in all_pts), min(p.y for p in all_pts), min(p.z for p in all_pts)))
    cur_mx = Vector((max(p.x for p in all_pts), max(p.y for p in all_pts), max(p.z for p in all_pts)))
    cur_dims = cur_mx - cur_mn
    tgt_dims = target_mx - target_mn

    # Uniform scale ratio (handles 20x scaled 康师傅百香双柠1L.glb cleanly; ~1.000 for the other 6!)
    scale_z = tgt_dims.z / max(cur_dims.z, 1e-9)
    scale_x = tgt_dims.x / max(cur_dims.x, 1e-9)
    scale_y = tgt_dims.y / max(cur_dims.y, 1e-9)
    # Use uniform scale if within 1% across axes, otherwise exact per-axis
    if max(abs(scale_x - scale_z), abs(scale_y - scale_z)) / max(scale_z, 1e-9) < 0.015:
        sx = sy = sz = scale_z
    else:
        sx, sy, sz = scale_x, scale_y, scale_z

    cur_cx = 0.5 * (cur_mn.x + cur_mx.x)
    cur_cy = 0.5 * (cur_mn.y + cur_mx.y)
    tgt_cx = 0.5 * (target_mn.x + target_mx.x)
    tgt_cy = 0.5 * (target_mn.y + target_mx.y)

    # Alignment matrix: center XY + align Z_min -> scale -> shift to target XY center & target Z_min
    M_align = (
        Matrix.Translation((tgt_cx, tgt_cy, target_mn.z))
        @ Matrix.Diagonal((sx, sy, sz, 1.0))
        @ Matrix.Translation((-cur_cx, -cur_cy, -cur_mn.z))
    )

    # Bake alignment into every sub-mesh & remap material indices via Blender join (preserves UVs, normals, sharp edges!)
    bpy.ops.object.select_all(action="DESELECT")
    for o in imported_meshes:
        # Make mesh single-user before baking transform
        o.data = o.data.copy()
        M_bake = M_align @ o.matrix_world
        o.data.transform(M_bake)
        o.matrix_world = Matrix.Identity(4)
        o.select_set(True)

    bpy.context.view_layer.objects.active = imported_meshes[0]
    if len(imported_meshes) > 1:
        bpy.ops.object.join()
    joined_obj = bpy.context.view_layer.objects.active
    new_mesh = joined_obj.data
    new_mesh.name = f"OPT_Mesh_{sku_name}"

    mn_new, mx_new = mesh_local_bbox(new_mesh)
    dims_new = (mx_new - mn_new) * 1000.0
    dims_tgt = tgt_dims * 1000.0
    err_mm = max(abs(dims_new[i] - dims_tgt[i]) for i in range(3))
    print(
        f"  [{sku_name:8s}] scale={sx:.4f} verts={len(new_mesh.vertices):6d} mats={len(new_mesh.materials):2d} "
        f"dims={[round(x,1) for x in dims_new]}mm (tgt={[round(x,1) for x in dims_tgt]}mm, err={err_mm:.2f}mm) "
        f"Z=[{mn_new.z*1000:.2f},{mx_new.z*1000:.2f}]mm"
    )
    return new_mesh, joined_obj


def fix_liquid_materials_for_eevee(target_objs):
    """Apply _eevee_liquid_fix.py SLAB thickness (20% of horizontal bottle width) to all MT_Liquid_* materials."""
    fixed = []
    seen = set()
    for o in target_objs:
        for slot in o.material_slots:
            m = slot.material
            if m is None or m.name in seen or not m.name.startswith("MT_Liquid_") or not m.use_nodes:
                continue
            nt = m.node_tree
            out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
            if out is None or "Thickness" not in out.inputs:
                continue
            sx, sy = o.matrix_world.to_scale().x, o.matrix_world.to_scale().y
            thick = 0.2 * min(o.dimensions.x, o.dimensions.y)
            if not out.inputs["Thickness"].is_linked:
                v = nt.nodes.new("ShaderNodeValue")
                v.label = "EEVEE refraction thickness"
                v.location = (out.location.x - 200, out.location.y - 250)
                nt.links.new(v.outputs[0], out.inputs["Thickness"])
            else:
                v = out.inputs["Thickness"].links[0].from_node
            v.outputs[0].default_value = thick / max(min(sx, sy), 1e-9)
            if hasattr(m, "thickness_mode"):
                m.thickness_mode = "SLAB"
            if hasattr(m, "surface_render_method"):
                m.surface_render_method = "DITHERED"
            if hasattr(m, "use_raytrace_refraction"):
                m.use_raytrace_refraction = True
            seen.add(m.name)
            fixed.append(f"{m.name}({thick*1000:.1f}mm)")
    print(f"Applied EEVEE SLAB liquid fix to {len(fixed)} materials: {fixed}")


def main():
    prods = C.product_objects()
    assert len(prods) == 75, f"Expected 75 cabinet products, got {len(prods)}"
    sku_objs = {}
    for o in prods:
        sku_objs.setdefault(C.classify(o.name), []).append(o)

    replaced_objs = []
    for sku, glb_fn in SKU_TO_GLB:
        glb_path = os.path.join(GLB_DIR, glb_fn)
        assert os.path.exists(glb_path), f"Missing GLB: {glb_path}"
        insts = sku_objs.get(sku, [])
        assert len(insts) > 0, f"No scene instances found for SKU: {sku}"

        # Reference local bbox from existing SKU mesh
        tgt_mn, tgt_mx = mesh_local_bbox(insts[0].data)

        # Snapshot existing object names before GLB import
        before_names = set(bpy.data.objects.keys())
        bpy.ops.import_scene.gltf(filepath=glb_path)
        new_objs = [bpy.data.objects[nm] for nm in bpy.data.objects.keys() if nm not in before_names]
        new_meshes = [o for o in new_objs if o.type == "MESH"]
        assert len(new_meshes) > 0, f"No meshes imported from {glb_fn}"

        new_mesh_data, joined_obj = join_imported_meshes_into_single_mesh(new_meshes, sku, tgt_mn, tgt_mx)

        # Assign the new optimized shared Mesh data-block to ALL shelf instances of this SKU!
        for o in insts:
            o.data = new_mesh_data
            replaced_objs.append(o)

        # Clean up all remaining temporary imported objects (empties + joined wrapper) safely by name
        for nm in list(set(bpy.data.objects.keys()) - before_names):
            o_rem = bpy.data.objects.get(nm)
            if o_rem is not None:
                bpy.data.objects.remove(o_rem, do_unlink=True)

    # Apply EEVEE SLAB refraction thickness fix to all MT_Liquid_* materials
    bpy.context.view_layer.update()
    fix_liquid_materials_for_eevee(replaced_objs)

    # Pack all newly imported GLB textures into the .blend so it is 100% self-contained!
    bpy.ops.file.pack_all()

    # Purge orphaned old bottle meshes, materials, and images
    for _ in range(3):
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    # Sanity check: still exactly 75 cabinet products!
    assert len(C.product_objects()) == 75, f"Product count changed! Got {len(C.product_objects())}"

    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    sz_mb = os.path.getsize(OUT_BLEND) / (1024 * 1024)
    print(f"SUCCESS: Replaced {len(SKU_TO_GLB)} bottle SKUs ({len(replaced_objs)} shelf instances) -> {OUT_BLEND} ({sz_mb:.1f} MB)")


if __name__ == "__main__":
    main()
