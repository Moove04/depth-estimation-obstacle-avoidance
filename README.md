# Monocular Depth Estimation for Obstacle Avoidance

Real-time relative depth estimation from a **single RGB camera** using
Intel's pretrained **MiDaS** model, with a simple center-region
proximity check that flags nearby obstacles — a minimal building
block for GPS-denied navigation and obstacle-avoidance perception,
extending the sensing approach used in my ISRO Robotics Challenge
drone navigation project (optical flow + stereo vision + TOF).

## Features
- Live monocular depth map from a single webcam (no stereo rig
  needed)
- Side-by-side RGB + colorized depth visualization
- Center-region "obstacle close" warning based on relative depth
  percentile

## How it works
1. Each webcam frame is preprocessed and passed through the MiDaS
   small model (`torch.hub`) to predict a per-pixel *relative* inverse
   depth map (closer objects → higher values).
2. The map is normalized to 0-1 and colorized for visualization.
3. A center region of the frame is sampled; if its depth percentile
   crosses a threshold, an on-screen "obstacle close" warning fires —
   a simplified stand-in for a real obstacle-avoidance trigger.

**Note:** MiDaS produces *relative* depth (closer vs. farther within
one frame), not metric distance in meters. Useful for
proximity/obstacle reasoning, not absolute measurement without extra
calibration — worth mentioning if this comes up in an interview.

## Setup
```bash
pip install torch torchvision opencv-python numpy timm
```
First run auto-downloads the `MiDaS_small` weights (~80MB) from
`torch.hub`.

## Run
```bash
python depth_estimation.py
```
Press `q` to quit.

## Possible extensions
- Combine with the multi-object tracker: track an object and report
  whether it's getting closer or farther over time using the depth
  values inside its bounding box.
- Calibrate against a known reference distance to approximate real
  metric depth.
- Swap `MiDaS_small` for `DPT_Hybrid`/`DPT_Large` for higher accuracy
  on a stronger GPU.

## Tech stack
Python, PyTorch, MiDaS (torch.hub), OpenCV, NumPy
