"""Turn generated demos into playable mp4s.

    bin/momasplat video --run sim_demo_8

Why this re-encodes.

1. `<run>/videos/*.mp4` is NOT the generated demo. It is the simulator's own render. The
   generated demo -- scene splat + object splat + robot, composited by depth -- lives in the h5
   under `obs/tiago_head_image`. Telling them apart by eye: a generated frame has a blurry splat
   background with a sharp simulated arm; the sim render is uniformly sharp. A crisp background
   means you are looking at the wrong file.

2. The h5 frames are written by OpenCV with the `mp4v` fourcc elsewhere in this project, which
   plays as a GREEN SCREEN in most players. Fourteen videos were shipped that way once. Every
   file this module writes goes through libx264 + yuv420p, and dimensions are forced even
   because yuv420p requires it.

3. Nothing is drawn on the frames -- no labels, no captions, no metrics. A demo video is the
   artefact; diagnostics belong in the terminal.
"""
from __future__ import annotations
import glob
import os
import shutil
import subprocess

import numpy as np


def _ffmpeg() -> str:
    """Find a WORKING ffmpeg.

    A bare `which ffmpeg` can find nothing even when one is installed, and the one inside this
    project's env was GLIBC-broken for a while -- so check that it actually runs.
    """
    cands = [shutil.which("ffmpeg")]
    cands += sorted(glob.glob(os.path.expanduser("~/miniconda3/envs/*/bin/ffmpeg")))
    cands += sorted(glob.glob("/data-local/*/miniconda3/envs/*/bin/ffmpeg"))
    for c in cands:
        if not c or not os.path.exists(c):
            continue
        try:
            if subprocess.run([c, "-version"], capture_output=True, timeout=20).returncode == 0:
                return c
        except Exception:
            continue
    raise SystemExit("momasplat: no working ffmpeg found. Install one into the env "
                     "(see docs/install.md -- libsystemd0 can break it).")


def _frames_from_h5(path: str):
    import h5py
    with h5py.File(path, "r") as f:
        if "obs" not in f or "tiago_head_image" not in f["obs"]:
            return None
        ds = f["obs"]["tiago_head_image"]
        for i in range(ds.shape[0]):
            yield np.asarray(ds[i])


def h5_to_mp4(h5_path: str, out_path: str, fps: int = 30) -> str | None:
    """Write the composited demo in `h5_path` to `out_path` as H.264.

    An episode that is still being written cannot be opened, and the raw h5py error for that
    ("unable to lock file" / "bad object header version number") names neither the cause nor
    the cure. Say which it is and keep going with the other episodes.
    """
    import h5py
    try:
        _probe = h5py.File(h5_path, "r")
        _probe.close()
    except (BlockingIOError, OSError) as e:
        print(f"[momasplat]   {os.path.basename(h5_path)}: cannot open -- {type(e).__name__}. "
              "This usually means the generation run is STILL WRITING it. Wait for the run to "
              "exit and re-run `video`; a killed run can also leave one corrupt, in which case "
              "delete that file and regenerate the pose.")
        return None
    with h5py.File(h5_path, "r") as f:
        if "obs" not in f or "tiago_head_image" not in f["obs"]:
            print(f"[momasplat]   {os.path.basename(h5_path)}: no obs/tiago_head_image, skipped")
            return None
        n, h, w = f["obs"]["tiago_head_image"].shape[:3]
    # yuv420p needs even dimensions; crop a row/column rather than rescale.
    ew, eh = w - (w % 2), h - (h % 2)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cmd = [_ffmpeg(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
           "-movflags", "+faststart"]
    if (ew, eh) != (w, h):
        cmd += ["-vf", f"crop={ew}:{eh}:0:0"]
    cmd += [out_path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fr in _frames_from_h5(h5_path):
            # The generated h5 is RGB, hence rgb24. A real capture h5 stores
            # obs/tiago_head_image as BGR, but the generated file under that same key is
            # written by our compositor and is RGB -- same key, opposite order.
            p.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    finally:
        p.stdin.close()
        rc = p.wait()
    if rc != 0 or not os.path.exists(out_path):
        print(f"[momasplat]   ffmpeg failed on {os.path.basename(h5_path)} (rc={rc})")
        return None
    mb = os.path.getsize(out_path) / 1e6
    print(f"[momasplat]   {os.path.basename(out_path)}  {n} frames  {ew}x{eh}  {mb:.1f} MB")
    return out_path


def _describe_pose(stem: str) -> str:
    """Say in words which viewpoint a filename encodes.

    The pose label is `dx_dy_dtorso_dyaw` with dx/dy/dtorso in metres and dyaw in RADIANS, and
    `0_0_0_0` is the origin -- the same viewpoint as the recording. Nobody should have to
    remember that to tell two deliverables apart.
    """
    import math
    tail = stem.split("_pose_", 1)[-1]
    parts = tail.split("_")
    try:
        dx, dy, dtorso, dyaw = (float(v) for v in parts[-4:])
    except ValueError:
        return "(pose label not recognised)"
    if dx == dy == dtorso == dyaw == 0.0:
        return "ORIGIN viewpoint -- should reproduce the recording"
    bits = [f"base {math.hypot(dx, dy)*100:.1f} cm (dx {dx*100:+.1f}, dy {dy*100:+.1f})",
            f"yaw {math.degrees(dyaw):+.1f} deg"]
    if dtorso:
        bits.append(f"torso {dtorso*100:+.1f} cm")
    return "NOVEL viewpoint -- " + ", ".join(bits)

def run(run_dir: str, out_dir: str | None = None, fps: int = 30) -> int:
    """Export every generated demo in a run directory."""
    if not os.path.isdir(run_dir):
        raise SystemExit(f"momasplat: no such run directory: {run_dir}")
    h5s = sorted(glob.glob(os.path.join(run_dir, "h5_saved", "*.h5")))
    if not h5s:
        print(f"[momasplat] no generated demos in {run_dir}/h5_saved/ yet.")
        print("[momasplat] (the mp4s under videos/ are the SIMULATOR render, not the demo)")
        return 1
    out_dir = out_dir or os.path.join(run_dir, "demo_videos")
    print(f"[momasplat] {len(h5s)} generated demo(s) -> {out_dir}")
    ok = 0
    for h in h5s:
        stem = os.path.splitext(os.path.basename(h))[0]
        if h5_to_mp4(h, os.path.join(out_dir, stem + ".mp4"), fps=fps):
            print(f"[momasplat]     {_describe_pose(stem)}")
            ok += 1
    print(f"[momasplat] wrote {ok}/{len(h5s)}")
    return 0 if ok else 1
