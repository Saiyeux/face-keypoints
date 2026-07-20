import argparse
import numpy as np
import torch
from torchvision import transforms
import cv2
import os
import glob
import json
from pfld.pfld import PFLDInference
from hdface.hdface import hdface_detector

# WFLW 98-point landmark indices (verified against 68pt→98pt mapping in create_300W_LP.py)
#
# Eye mapping (68pt → 98pt): 36-41 → [60,61,63,64,65,67]; 42-47 → [68,69,71,72,73,75]
#   → 98pt has 4 extra eye points: 62, 66 (left iris edges), 70, 74 (right iris edges)
# Nose mapping (68pt → 98pt): 27-35 → 51-59
#   → 55=nose tip, 56=left alare, 57=right alare, 58=subnasale, 59=septum base
# Mouth mapping (68pt → 98pt): 48-67 → 76-95
#   → 76=right corner, 82=left corner, 83-88=inner lip contour

LEFT_EYE_IDX = list(range(60, 68))       # person's left eye (image right)
RIGHT_EYE_IDX = list(range(68, 76))      # person's right eye (image left)

# Pupil center — X from corners, Y from lid centers (separate axes for accuracy)
LEFT_EYE_OUTER = 60                      # outer corner (person's left eye)
LEFT_EYE_INNER = 64                      # inner corner (person's left eye, near nose)
LEFT_EYE_UPPER = 62                      # upper lid center
LEFT_EYE_LOWER = 66                      # lower lid center
RIGHT_EYE_OUTER = 68                     # outer corner (person's right eye)
RIGHT_EYE_INNER = 72                     # inner corner (person's right eye, near nose)
RIGHT_EYE_UPPER = 70                     # upper lid center
RIGHT_EYE_LOWER = 74                     # lower lid center

# Nose center — single point between nostrils
NOSE_CENTER_IDX = 56                     # left alare → already close to center
SUBNASALE_IDX = 58                       # subnasale (center under nose)

# Mouth corners for horizontal centering
MOUTH_LEFT_CORNER = 82                   # left mouth corner (person's left, image right)
MOUTH_RIGHT_CORNER = 76                  # right mouth corner (person's right, image left)
# Mouth seam = upper inner lip contour (where lips meet)
INNER_MOUTH_UPPER_IDX = list(range(83, 86))   # 83-85: upper inner lip
INNER_MOUTH_LOWER_IDX = list(range(86, 89))   # 86-88: lower inner lip


def extract_key_points(landmarks_98):
    """Extract 5 key points from 98 landmarks (already in image pixel coords).

    - Pupils: centroid of inner eye points (skip outer/inner corners that bias outward)
    - Nose center: midpoint between left alare and subnasale
    - Mouth center seam: X = mouth corner midpoint, Y = mouth seam (upper inner lip)
    """
    # pupils: X = midpoint of outer+inner corners, Y = midpoint of upper+lower lid center
    left_pupil = np.array([
        (landmarks_98[LEFT_EYE_OUTER][0] + landmarks_98[LEFT_EYE_INNER][0]) / 2.0,
        (landmarks_98[LEFT_EYE_UPPER][1] + landmarks_98[LEFT_EYE_LOWER][1]) / 2.0,
    ])
    right_pupil = np.array([
        (landmarks_98[RIGHT_EYE_OUTER][0] + landmarks_98[RIGHT_EYE_INNER][0]) / 2.0,
        (landmarks_98[RIGHT_EYE_UPPER][1] + landmarks_98[RIGHT_EYE_LOWER][1]) / 2.0,
    ])

    # single nose center between nostrils
    nose_center = (landmarks_98[NOSE_CENTER_IDX] + landmarks_98[SUBNASALE_IDX]) / 2.0

    # mouth center seam:
    #   X = horizontally centered between mouth corners
    #   Y = at the seam where lips meet (upper inner lip, not the midpoint between
    #       upper & lower which biases downward into the mouth opening)
    mouth_x = (landmarks_98[MOUTH_LEFT_CORNER][0] + landmarks_98[MOUTH_RIGHT_CORNER][0]) / 2.0
    # seam = where lips meet = upper inner lip contour (not inside mouth opening)
    mouth_y = np.mean(landmarks_98[INNER_MOUTH_UPPER_IDX, 1])
    mouth_center = np.array([mouth_x, mouth_y])

    # reference: top-left corner of the person's RIGHT eye bounding box
    right_eye_pts = landmarks_98[RIGHT_EYE_IDX]
    ref = np.array([np.min(right_eye_pts[:, 0]), np.min(right_eye_pts[:, 1])])

    return {
        "ref_right_eye_topleft": ref.tolist(),
        "points": {
            "right_pupil": {
                "abs": right_pupil.tolist(),
                "rel_to_right_eye": (right_pupil - ref).tolist(),
            },
            "left_pupil": {
                "abs": left_pupil.tolist(),
                "rel_to_right_eye": (left_pupil - ref).tolist(),
            },
            "nose_center": {
                "abs": nose_center.tolist(),
                "rel_to_right_eye": (nose_center - ref).tolist(),
            },
            "mouth_center": {
                "abs": mouth_center.tolist(),
                "rel_to_right_eye": (mouth_center - ref).tolist(),
            },
        },
    }


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"Using device: {device}")

    det = hdface_detector(use_cuda=not args.cpu)
    checkpoint = torch.load(args.model_path, map_location=device)
    plfd_backbone = PFLDInference().to(device)
    plfd_backbone.load_state_dict(checkpoint)
    plfd_backbone.eval()
    transform = transforms.Compose([transforms.ToTensor()])

    root = args.images_path
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    extensions = ('*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG')
    path_list = []
    for ext in extensions:
        path_list.extend(glob.glob(os.path.join(root, ext)))

    for img_path in path_list:
        img = cv2.imread(img_path)
        if img is None:
            print(f"  [skip] cannot read: {img_path}")
            continue

        basename = os.path.splitext(os.path.basename(img_path))[0]
        height, width = img.shape[:2]
        img_det = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = det.detect_face(img_det)

        if len(result) == 0:
            print(f"  {basename}: 0 faces found, skipped")
            continue

        print(f"  {basename}: {len(result)} face(s)")

        # draw on a clean copy for saving
        out_img = img.copy()
        face_results = []

        for i, det_r in enumerate(result):
            box = det_r['box']
            pts = det_r['pts']
            x1_box, y1_box, x2_box, y2_box = box
            w = x2_box - x1_box + 1
            h = y2_box - y1_box + 1

            # --- expand crop region for PFPLD input ---
            size_w = int(max([w, h]) * 0.9)
            size_h = int(max([w, h]) * 0.9)
            cx = x1_box + w // 2
            cy = y1_box + h // 2
            x1 = cx - size_w // 2
            x2 = x1 + size_w
            y1 = cy - int(size_h * 0.4)
            y2 = y1 + size_h

            left = 0; top = 0; bottom = 0; right = 0
            if x1 < 0:
                left = -x1
            if y1 < 0:
                top = -y1
            if x2 >= width:
                right = x2 - width
            if y2 >= height:
                bottom = y2 - height

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            cropped = img[y1:y2, x1:x2]
            cropped = cv2.copyMakeBorder(cropped, top, bottom, left, right, cv2.BORDER_CONSTANT, 0)
            cropped = cv2.resize(cropped, (112, 112))

            # --- PFPLD inference ---
            inp = cv2.resize(cropped, (112, 112))
            inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB)
            inp = transform(inp).unsqueeze(0).to(device)
            pose, landmarks = plfd_backbone(inp)

            poses = pose.cpu().detach().numpy()[0] * 180.0 / np.pi
            pre_landmark = landmarks[0].cpu().detach().numpy().reshape(-1, 2) * [size_w, size_h]

            # map landmarks back to original image coords
            abs_landmarks = pre_landmark.copy()
            abs_landmarks[:, 0] += (x1 - left)
            abs_landmarks[:, 1] += (y1 - top)   # note: y1 - top (top was -y1 when y1<0)

            key_pts_img = extract_key_points(abs_landmarks)

            if args.draw_all:
                from pfld.utils import plot_pose_cube  # lazy import, only for draw_all
                # full viz: face rect + 98 landmarks + 5 key points + pose cube
                cv2.rectangle(out_img, (x1_box, y1_box), (x2_box, y2_box), (0, 255, 0), 2)
                for (lx, ly) in pre_landmark.astype(np.int32):
                    cv2.circle(out_img, (x1 - left + lx, y1 - top + ly), 1, (0, 255, 255), -1)
                for name, info in key_pts_img["points"].items():
                    px, py = int(info["abs"][0]), int(info["abs"][1])
                    cv2.circle(out_img, (px, py), 4, (0, 0, 255), -1)
                plot_pose_cube(out_img, poses[0], poses[1], poses[2],
                               tdx=pts['nose'][0], tdy=pts['nose'][1],
                               size=(x2_box - x1_box) // 2)
            else:
                # minimal: only the 5 key points with labels
                label_names = {
                    "right_pupil": "R-eye", "left_pupil": "L-eye",
                    "nose_center": "nose",
                    "mouth_center": "mouth",
                }
                colors = {
                    "right_pupil": (255, 0, 0), "left_pupil": (0, 255, 0),
                    "nose_center": (255, 0, 255),
                    "mouth_center": (0, 255, 255),
                }
                for name, info in key_pts_img["points"].items():
                    px, py = int(info["abs"][0]), int(info["abs"][1])
                    color = colors[name]
                    cv2.circle(out_img, (px, py), 5, color, -1)
                    cv2.putText(out_img, label_names[name], (px + 8, py - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                # draw reference corner (right-eye top-left) as a small cross
                rx, ry = key_pts_img["ref_right_eye_topleft"]
                cv2.drawMarker(out_img, (int(rx), int(ry)), (0, 0, 255),
                               cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)

            # --- build result with clean relative coords ---
            face_result = {
                "face_id": i,
                "pose_yaw": float(poses[0]),
                "pose_pitch": float(poses[1]),
                "pose_roll": float(poses[2]),
                "key_points": key_pts_img,
                # Keep the compact key_points payload for compatibility, but
                # preserve the detector output so downstream feature curves do
                # not have to reconstruct a face from four synthetic anchors.
                "landmarks_98_abs": abs_landmarks.tolist(),
                "landmark_schema": "wflw_98",
            }
            face_results.append(face_result)

        # --- save annotated image ---
        out_path = os.path.join(out_dir, f"{basename}.jpg")
        cv2.imwrite(out_path, out_img)

        # --- save individual JSON per image ---
        json_path = os.path.join(out_dir, f"{basename}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(face_results, f, indent=2, ensure_ascii=False)

        print(f"    saved -> {out_path}  +  {json_path}")

    print(f"\nDone. {len(path_list)} image(s) processed -> {out_dir}/")


def parse_args():
    parser = argparse.ArgumentParser(description='PFPLD inference — save images + key points JSON')
    parser.add_argument('--model_path', default="./models/pretrained/checkpoint_robust.pth", type=str)
    parser.add_argument('--images_path', default="./my_photos", type=str,
                        help='Directory containing input images')
    parser.add_argument('--out_dir', default="./output", type=str,
                        help='Directory to save annotated images and JSON')
    parser.add_argument('--cpu', action='store_true', help='Use CPU even if GPU is available')
    parser.add_argument('--draw_all', action='store_true',
                        help='Draw all 98 landmarks + face rect + pose cube (default: only 5 key points)')
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)
