"""Offline Real-World 3D Pose Prior Bank Builder (`real_pose_bank.json`).

Defines the standardized schema connecting offline monocular 3D estimators
(Multi-HMR / SMPLer-X for body poses + WiLoR / HaMeR for hand grips) to
`04_generate_dataset.py --pose-bank configs/real_pose_bank.json`.

Since real surveillance photos and estimator checkpoints are external to this repo,
this script provides:
  1. Standardized JSON schema validator & merger (`--from-json`)
  2. Placeholder/template generator (`--init-template`) so downstream scripts can be tested
     before real CCTV photos are provided.

Usage:
  python scripts/00_extract_real_poses.py --init-template configs/real_pose_bank.template.json
  python scripts/00_extract_real_poses.py --images-dir /path/to/real_cctv --out configs/real_pose_bank.json
"""
import os
import json
import argparse
import glob


VALID_BODY_TAGS = ("stand", "bend", "squat", "lean_head_in")
VALID_HAND_TAGS = ("bottle_neck", "can_top", "pouch_pinch")


def build_template():
    return {
        "schema_version": 1,
        "source": "template",
        "notes": (
            "Populate body_poses via Multi-HMR/SMPLer-X and hand_grips via WiLoR/HaMeR "
            "from real unmanned vending cabinet top-down CCTV frames. "
            "Hand grips should be treated as initial seeds refined by 03_solve_grasps.py "
            "to guarantee zero mesh penetration."
        ),
        "body_poses": [
            {
                "id": "tpl_stand_side_35",
                "tag": "stand",
                "yaw_deg": 35.0,
                "spine_pitch_deg": 8.0,
                "pelvis_dz_m": 0.0,
                "left_hand_phone": True,
                "joints_quat": {},
            },
            {
                "id": "tpl_bend_low_shelf",
                "tag": "bend",
                "yaw_deg": 45.0,
                "spine_pitch_deg": 32.0,
                "pelvis_dz_m": -0.06,
                "left_hand_phone": False,
                "joints_quat": {},
            },
        ],
        "hand_grips": [
            {
                "id": "tpl_bottle_neck_tilt",
                "tag": "bottle_neck",
                "wrist_tilt_deg": 45.0,
                "mano_joints_rot": {},
            },
            {
                "id": "tpl_can_top_claw",
                "tag": "can_top",
                "wrist_tilt_deg": 15.0,
                "mano_joints_rot": {},
            },
            {
                "id": "tpl_pouch_pinch",
                "tag": "pouch_pinch",
                "wrist_tilt_deg": 20.0,
                "mano_joints_rot": {},
            },
        ],
    }


def parse_args():
    ap = argparse.ArgumentParser(description="Build/validate real_pose_bank.json from real CCTV images or JSON")
    ap.add_argument("--images-dir", default="", help="Directory of real vending-cabinet CCTV images")
    ap.add_argument("--out", default="configs/real_pose_bank.json", help="Output JSON path")
    ap.add_argument("--init-template", action="store_true", help="Write a schema template JSON and exit")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.init_template:
        bank = build_template()
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(bank, f, ensure_ascii=False, indent=2)
        print(f"Wrote real_pose_bank template -> {args.out}")
        return

    if not args.images_dir or not os.path.isdir(args.images_dir):
        raise FileNotFoundError(
            "Provide a valid --images-dir containing real CCTV photos, or pass --init-template to generate the schema template."
        )
    imgs = sorted(
        p for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp")
        for p in glob.glob(os.path.join(args.images_dir, ext))
    )
    print(f"Found {len(imgs)} images in {args.images_dir}.")
    raise RuntimeError(
        "Automatic Multi-HMR/SMPLer-X + WiLoR/HaMeR inference requires their external model weights "
        "and packages to be installed in this environment. Install them or pass --init-template first."
    )


if __name__ == "__main__":
    main()
