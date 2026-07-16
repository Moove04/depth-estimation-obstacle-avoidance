"""
Depth Estimation from a Single Camera (MiDaS)
------------------------------------------------
Runs Intel's MiDaS monocular depth model on the live webcam feed to
produce a per-pixel relative depth map from ONE camera (no stereo pair
needed). Also does a simple "closest obstacle" check by looking at the
depth in a center region - directly relevant to GPS-denied
navigation / obstacle-avoidance work.

Note: MiDaS outputs *relative* inverse depth, not metric distance
(meters). Values are only meaningful relative to each other within
one frame - useful for "closer / farther" reasoning, not for absolute
measurements without extra calibration.

Requirements:
    pip install torch torchvision opencv-python numpy timm

First run auto-downloads the MiDaS_small weights from torch.hub (~80MB).

Run:
    python 3_depth_estimation_midas.py

Controls:
    q - quit
"""

import cv2
import numpy as np
import torch

MODEL_TYPE = "MiDaS_small"  # fastest variant, good for real-time webcam use
# Other options if you have a stronger GPU: "DPT_Hybrid" or "DPT_Large" (more accurate, much slower)

CENTER_BOX_FRACTION = 0.25   # size of the "obstacle check" region as a fraction of frame size
CLOSE_PERCENTILE = 90        # depth percentile inside the box used as the "closest point" estimate
WARNING_THRESHOLD = 0.65     # normalized depth value (0-1) above which we flag "too close"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device}")

    midas = torch.hub.load("intel-isl/MiDaS", MODEL_TYPE)
    midas.to(device).eval()

    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = midas_transforms.small_transform if "small" in MODEL_TYPE.lower() else midas_transforms.default_transform

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise IOError("Could not open webcam. Check your camera index/permissions.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_batch = transform(rgb).to(device)

        with torch.no_grad():
            prediction = midas(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth_map = prediction.cpu().numpy()

        # Normalize to 0-1 for visualization (higher value = closer, per MiDaS convention)
        depth_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
        depth_vis = (depth_norm * 255).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)

        # --- simple obstacle check in the center region ---
        h, w = depth_norm.shape
        box_h, box_w = int(h * CENTER_BOX_FRACTION), int(w * CENTER_BOX_FRACTION)
        cy, cx = h // 2, w // 2
        y1, y2 = cy - box_h // 2, cy + box_h // 2
        x1, x2 = cx - box_w // 2, cx + box_w // 2
        center_region = depth_norm[y1:y2, x1:x2]
        closeness = np.percentile(center_region, CLOSE_PERCENTILE)

        warning = closeness > WARNING_THRESHOLD

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255) if warning else (0, 255, 0), 2)
        cv2.rectangle(depth_color, (x1, y1), (x2, y2), (255, 255, 255), 2)

        status = "OBSTACLE CLOSE!" if warning else "Path clear"
        color = (0, 0, 255) if warning else (0, 255, 0)
        cv2.putText(frame, f"{status} (closeness={closeness:.2f})", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        combined = np.hstack([
            cv2.resize(frame, (frame.shape[1] // 1, frame.shape[0])),
            cv2.resize(depth_color, (frame.shape[1], frame.shape[0]))
        ])

        cv2.imshow("Depth Estimation (MiDaS) | left: RGB, right: depth", combined)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
