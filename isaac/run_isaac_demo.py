#!/usr/bin/env python3
"""Demonstration episode of LexoMotion in the Isaac Sim twin, also shown in RViz.

It produces the figures and videos of the paper, not the metrics (those come
from isaac/run_isaac_eval.py). It does the same as the evaluation, and also:
  * publishes to RViz (isaac/ros_bridge.py, "viz" operation) the agent's memory
    map, the route it plans, the path driven, the goal and the text of every
    decision (the LLM directive and the primitive chosen by the classifier);
  * saves a screenshot of the Isaac Sim window and of the RViz window at every decision;
  * records both windows on video for the whole episode and puts them side by side.

Needs Isaac Sim with a window, the bridge, the final model served and RViz open
with isaac/rviz/lexomotion.rviz (isaac/rviz.sh); X11 with xwininfo and GStreamer
(ximagesrc, openh264enc) for the screenshots and videos.

    python isaac/run_isaac_demo.py --room lab_twin --k 6 --model qwen-r2 \
        --cls runs/loop/r2/cls --out results/isaac/demo/lab_06
    python isaac/run_isaac_demo.py --recompose results/isaac/demo/lab_06    # rebuild the video only
"""
import argparse
import asyncio
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "isaac"))

from lexomotion import actions as A, maps  # noqa: E402
from lexomotion.env import NavEnv  # noqa: E402
from lexomotion.isaac_env import BridgeClient, IsaacSim  # noqa: E402
from run_isaac_eval import episodes  # noqa: E402

# names of the primitives in the paper
EN = {n: d.upper() for n, d in A.DISPLAY.items()}
FFMPEG = None
# useful areas of the windows (1440x900): the 3D view of Isaac Sim and the drawing area of RViz
CROP_ISAAC = "948:519:52:66"
CROP_RVIZ = "925:792:490:70"


def ffmpeg():
    global FFMPEG
    if FFMPEG is None:
        import imageio_ffmpeg
        FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
    return FFMPEG


def window_id(title):
    out = subprocess.run(["xwininfo", "-root", "-tree"], capture_output=True, text=True).stdout
    ids = [ln.split()[0] for ln in out.splitlines() if title in ln and ln.strip().startswith("0x")]
    return ids[-1] if ids else None


def snapshot(xid, path):
    subprocess.run(["gst-launch-1.0", "-q", "ximagesrc", f"xid={xid}", "use-damage=false", "show-pointer=false",
                    "num-buffers=1", "!", "videoconvert", "!", "pngenc", "!", "filesink", f"location={path}"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)


def start_recording(xid, path, fps=15):
    return subprocess.Popen(
        ["gst-launch-1.0", "-e", "ximagesrc", f"xid={xid}", "use-damage=false", "show-pointer=false", "!",
         f"video/x-raw,framerate={fps}/1", "!", "videoconvert", "!", "videoscale", "!", "video/x-raw,format=I420", "!",
         "openh264enc", "bitrate=8000000", "!", "h264parse", "!", "matroskamux", "!", "filesink", f"location={path}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop_recording(p):
    p.send_signal(signal.SIGINT)
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()


def memory_msg(mem, step=2):
    """The agent's memory map as an OccupancyGrid (-1 unknown, 0 free, 100 occupied)."""
    occ = mem.occupied()[::step, ::step]
    known = mem.known()[::step, ::step]
    data = np.where(occ, 100, np.where(known, 0, -1)).astype(np.int8)
    h, w = data.shape
    return {"res": mem.res * step, "w": w, "h": h, "x0": mem.x0, "y0": mem.y0, "data": data.ravel().tolist()}


class DemoSim(IsaacSim):
    """IsaacSim that sends the path driven to RViz every half second."""

    def __init__(self, spec, client, trail):
        self.trail, self._n = trail, 0
        super().__init__(spec, client)

    def step(self, cmd):
        c = super().step(cmd)
        self._n += 1
        if self._n % 10 == 0:
            self.trail.append((self.x, self.y))
            self.c.call(op="viz", trail=self.trail)
        return c


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", required=True, choices=maps.TWINS)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--model", default="qwen-r2")
    ap.add_argument("--cls", default=str(ROOT / "runs" / "loop" / "r2" / "cls"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", required=True)
    ap.add_argument("--isaac-window", default="Isaac Sim")
    ap.add_argument("--rviz-window", default="lexomotion.rviz")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--title", default="LexoMotion (final system) in the Isaac Sim twin. Left: Isaac Sim. Right: RViz")
    a = ap.parse_args()
    out = Path(a.out); (out / "frames").mkdir(parents=True, exist_ok=True)

    from lexomotion.agent import AgentCfg, LexoMotionAgent
    from lexomotion.classifier import ActionClassifier
    from lexomotion.llm import Reasoner
    from lexomotion.rag import RAG
    agent = LexoMotionAgent(AgentCfg(variant="full"), Reasoner(model=a.model), ActionClassifier(a.cls), RAG())

    xi, xr = window_id(a.isaac_window), window_id(a.rviz_window)
    print("windows: Isaac Sim", xi, "RViz", xr, flush=True)
    client = BridgeClient(a.port)
    spec = dict(episodes(a.room, a.k + 1))[a.k]
    trail = []
    sim = DemoSim(spec, client, trail)
    if not sim.placed:
        print("the robot could not be placed at the start"); return
    env = NavEnv(spec, safety=True, sim=sim)
    client.call(op="viz", goal=list(spec.goal), trail=[], route=[], memory=memory_msg(env.mem),
                text="LexoMotion\nready", color=[0.6, 0.8, 1.0])
    time.sleep(2.0)
    recs = []
    if not a.no_video:
        rec_i = start_recording(xi, out / "isaac.mkv") if xi else None
        rec_r = start_recording(xr, out / "rviz.mkv") if xr else None
        time.sleep(1.5)
    t_rec = time.time() - (1.5 if not a.no_video else 0.0)
    events = []                                    # (start, end, text) of the subtitles
    t0 = time.time()
    log = open(out / "decisions.jsonl", "w")
    while not env.done:
        sim.stop()
        client.call(op="viz", text="thinking...", color=[1.0, 0.85, 0.2])
        t_think = time.monotonic()
        w_a = time.time()
        act, cmd, rec = await agent.decide(env)
        dt = time.monotonic() - t_think
        sim.t0 += dt
        name = EN[A.NAMES[act]]
        path = env.path if env.path is not None else []
        client.call(op="viz", memory=memory_msg(env.mem), route=[list(map(float, p)) for p in path][::2],
                    text=name, color=[0.3, 1.0, 0.45])
        i = len(recs)
        w_b = time.time()
        events.append((w_a - t_rec, w_b - t_rec, f"Decision {i + 1}  |  the LLM is thinking..."))
        if xi and xr:
            time.sleep(0.35)                        # let RViz draw the new text
            snapshot(xi, out / "frames" / f"isaac_{i:03d}.png")
            snapshot(xr, out / "frames" / f"rviz_{i:03d}.png")
        r, _, _ = env.macro_step(a=act, cmd=cmd)
        events.append((w_b - t_rec, time.time() - t_rec,
                       f"Decision {i + 1}  |  LLM: \u201c{rec['directive'].strip().rstrip('.')}\u201d  \u2192  {name}"))
        rec.update({"reward": r, "primitive": name, "pose": [sim.x, sim.y, sim.yaw], "think_s": dt, "i": i})
        recs.append(rec)
        log.write(json.dumps({k: rec[k] for k in ("i", "directive", "reasoning", "primitive", "pose", "think_s", "reward", "state_text", "probs", "rag")
                              if k in rec}) + "\n"); log.flush()
        print(f"{i:3d} {name:17s} {rec['directive'][:70]}", flush=True)
    sim.stop()
    m = env.metrics()
    final = {"success": "REACHED", "collision": "COLLISION", "timeout": "TIMEOUT"}.get(m["outcome"], m["outcome"])
    client.call(op="viz", text=final, color=[0.3, 1.0, 0.45], trail=trail + [(sim.x, sim.y)], route=[])
    w_f = time.time()
    time.sleep(3.0)
    events.append((w_f - t_rec, time.time() - t_rec,
                   f"{ {'REACHED': 'Goal reached', 'COLLISION': 'Collision', 'TIMEOUT': 'Time out'}.get(final, final)}  |  {len(recs)} decisions, {m['time']:.0f} s of motion, SPL {m['spl']:.2f}"))
    if xi and xr:
        snapshot(xi, out / "frames" / "isaac_final.png")
        snapshot(xr, out / "frames" / "rviz_final.png")
    if not a.no_video:
        for p in (rec_i, rec_r):
            if p:
                stop_recording(p)
        write_ass(out / "subs.ass", events, a.title)
        side_by_side(out)
    m.update({"k": a.k, "room": a.room, "wall_s": time.time() - t0})
    json.dump(m, open(out / "metrics.json", "w"), indent=1)
    np.savez_compressed(out / "traj.npz", traj=np.array(env.traj, np.float32), goal=np.array(spec.goal),
                        start=np.array(spec.start))
    print("result:", m["outcome"], f"SPL {m['spl']:.2f}", f"{len(recs)} decisions", flush=True)


def _ts(t):
    t = max(t, 0.0)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def write_ass(path, events, title):
    """ASS subtitles: the title at the top at the start, and every decision in the bottom band."""
    hdr = """[Script Info]
ScriptType: v4.00+
PlayResX: 2120
PlayResY: 830

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Bar,DejaVu Sans,30,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,1,40,40,38,1
Style: Legend,DejaVu Sans,21,&H00C8C8C8,&H00C8C8C8,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,3,40,40,12,1
Style: Title,DejaVu Sans,30,&H00FFFFFF,&H00FFFFFF,&H00000000,&HA0000000,1,0,0,0,100,100,0,0,3,10,0,8,40,40,30,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    end = max(b for _, b, _ in events) + 5 if events else 60
    lines = [f"Dialogue: 0,{_ts(0)},{_ts(6)},Title,,0,0,0,,{title}",
             f"Dialogue: 0,{_ts(0)},{_ts(end)},Legend,,0,0,0,,RViz: robot's own map (white free, black occupied, grey unknown)"
             "   green: planned route   blue: path driven   red: G4 lidar"]
    for a, b, txt in events:
        lines.append(f"Dialogue: 0,{_ts(a)},{_ts(b)},Bar,,0,0,0,,{txt}")
    Path(path).write_text(hdr + "\n".join(lines) + "\n")


def side_by_side(out):
    """Isaac Sim on the left and RViz on the right, same height, as H.264 MP4."""
    fi, fr = out / "isaac.mkv", out / "rviz.mkv"
    for f in (fi, fr):
        if f.exists():
            subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", str(f), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "20", "-movflags", "+faststart", str(f.with_suffix(".mp4"))])
    if fi.exists() and fr.exists():
        subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", "isaac.mkv", "-i", "rviz.mkv", "-filter_complex",
                        f"[0:v]crop={CROP_ISAAC},scale=-2:720[a];[1:v]crop={CROP_RVIZ},scale=-2:720[b];"
                        "[a][b]hstack=inputs=2,pad=ceil(iw/2)*2:ceil(ih/2)*2[c];"
                        "[c]pad=iw:ih+110:0:0:color=0x1e2228,subtitles=subs.ass",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart",
                        "isaac_rviz.mp4"], cwd=out)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--recompose":
        # rebuild the video of an episode already recorded (without repeating it)
        side_by_side(Path(sys.argv[2]))
    else:
        asyncio.run(main())
