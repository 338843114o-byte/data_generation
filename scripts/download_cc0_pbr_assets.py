"""Download CC0 2K photogrammetry-scanned PBR store floors & garment fabrics from PolyHaven for Route 1."""
import os
import json
import urllib.request
import concurrent.futures

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

FLOORS = [
    "terrazzo_tiles", "blue_floor_tiles_01", "brown_floor_tiles", "marble_01",
    "laminate_floor", "laminate_floor_02", "old_wood_floor", "wood_floor", "concrete_floor",
]
FABRICS = [
    "denim_fabric", "denim_fabric_04", "cotton_jersey", "jersey_melange",
    "knitted_fleece", "poly_wool_herringbone", "caban", "fabric_leather_02",
]


def _fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))


def _dl_asset(aid, out_root):
    os.makedirs(os.path.join(out_root, aid), exist_ok=True)
    files = _fetch_json(f"https://api.polyhaven.com/files/{aid}")
    got = []
    for map_key, out_name in (("Diffuse", "diff"), ("nor_gl", "nor_gl"), ("Rough", "rough")):
        m = files.get(map_key, {})
        res_m = m.get("2k") or m.get("1k")
        if not res_m:
            continue
        fmt_m = res_m.get("jpg") or res_m.get("png")
        if not fmt_m:
            continue
        url = fmt_m["url"]
        ext = os.path.splitext(url)[1] or ".jpg"
        dst = os.path.join(out_root, aid, f"{out_name}{ext}")
        if not os.path.exists(dst) or os.path.getsize(dst) < 1024:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r, open(dst, "wb") as f:
                f.write(r.read())
        got.append(os.path.basename(dst))
    return aid, got


def main():
    tasks = (
        [(aid, os.path.join(ROOT_DIR, "assets", "pbr_floors")) for aid in FLOORS]
        + [(aid, os.path.join(ROOT_DIR, "assets", "pbr_fabrics")) for aid in FABRICS]
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(_dl_asset, a, d) for a, d in tasks]):
            aid, got = fut.result()
            print(f"  OK {aid:24s} -> {got}", flush=True)
    print("CC0 2K PBR download complete!")


if __name__ == "__main__":
    main()
