#!/usr/bin/env python3
"""
Offline anchor-closed expression clip generator for Vivic Live Video Call.
Uses MIT-licensed LivePortrait base & stitching/retargeting weights ONLY
(ZERO InsightFace, ZERO human driving video).

Every generated clip starts and ends on the exact 512x512 anchor portrait so
switching between listening, idle, expressions, and FlashHead speaking is seamless.
"""
import argparse, json, math, os, subprocess, sys
import cv2
import numpy as np
import torch
from PIL import Image

FPS = 25.0

def bell(t, center, width):
    u = (t - center) / width
    if abs(u) >= 1.0:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * u))

def plateau(t, t0, t1, ramp=0.35):
    if t <= t0 or t >= t1:
        return 0.0
    a = min(1.0, (t - t0) / ramp)
    b = min(1.0, (t1 - t) / ramp)
    a = a * a * (3.0 - 2.0 * a)
    b = b * b * (3.0 - 2.0 * b)
    return min(a, b)

def apply_lp_exp_deltas(exp_base, eye_x=0.0, eye_y=0.0, smile=0.0, eyebrow=0.0,
                        pout=0.0, purse=0.0, grin=0.0, lip_open=0.0):
    d = exp_base.clone()
    if abs(eye_x) > 1e-4 or abs(eye_y) > 1e-4:
        if eye_x > 0:
            d[0, 11, 0] += eye_x * 0.0007
            d[0, 15, 0] += eye_x * 0.0010
        else:
            d[0, 11, 0] += eye_x * 0.0010
            d[0, 15, 0] += eye_x * 0.0007
        d[0, 11, 1] += eye_y * -0.0010
        d[0, 15, 1] += eye_y * -0.0010
        blink_couple = -eye_y / 2.0
        d[0, 11, 1] += blink_couple * -0.0010
        d[0, 13, 1] += blink_couple * 0.0003
        d[0, 15, 1] += blink_couple * -0.0010
        d[0, 16, 1] += blink_couple * 0.0003
    if abs(smile) > 1e-4:
        d[0, 20, 1] += smile * -0.010
        d[0, 14, 1] += smile * -0.020
        d[0, 17, 1] += smile * 0.0065
        d[0, 17, 2] += smile * 0.0030
        d[0, 13, 1] += smile * -0.00275
        d[0, 16, 1] += smile * -0.00275
        d[0, 3, 1]  += smile * -0.0035
        d[0, 7, 1]  += smile * -0.0035
    if abs(eyebrow) > 1e-4:
        if eyebrow > 0:
            d[0, 1, 1] += eyebrow * 0.0010
            d[0, 2, 1] += eyebrow * -0.0010
        else:
            d[0, 1, 0] += eyebrow * -0.0010
            d[0, 2, 0] += eyebrow * 0.0010
            d[0, 1, 1] += eyebrow * 0.0003
            d[0, 2, 1] += eyebrow * -0.0003
    if abs(pout) > 1e-4:
        d[0, 19, 0] += pout
    if abs(purse) > 1e-4:
        d[0, 14, 1] += purse * 0.0010
        d[0, 3, 1]  += purse * -0.0005
        d[0, 7, 1]  += purse * -0.0005
        d[0, 17, 2] += purse * -0.0005
    if abs(grin) > 1e-4:
        d[0, 20, 2] += grin * -0.0010
        d[0, 20, 1] += grin * -0.0010
        d[0, 14, 1] += grin * -0.0010
    if abs(lip_open) > 1e-4:
        d[0, 19, 1] += lip_open * 0.0010
        d[0, 19, 2] += lip_open * 0.0001
        d[0, 17, 1] += lip_open * -0.0001
    return d

def build_pack(portrait_path, out_dir, lp_dir="/content/LivePortrait", char_id="gta2_yujie", char_name="苏晚 · 暖金御姐", force_overwrite_all=False):
    os.makedirs(out_dir, exist_ok=True)
    # Center-crop & resize portrait to exact 512x512 anchor
    raw = Image.open(portrait_path).convert("RGB")
    w, h = raw.size
    m = min(w, h)
    left, top = (w - m) // 2, (h - m) // 2
    anchor_pil = raw.crop((left, top, left + m, top + m)).resize((512, 512), Image.Resampling.LANCZOS)
    anchor_rgb = np.array(anchor_pil, dtype=np.uint8)
    anchor_pil.save(os.path.join(out_dir, "poster.jpg"), quality=92)

    sys.path.insert(0, lp_dir)
    prev_cwd = os.getcwd()
    os.chdir(lp_dir)
    from src.config.inference_config import InferenceConfig
    from src.live_portrait_wrapper import LivePortraitWrapper

    lp_cfg = InferenceConfig()
    lp_cfg.flag_use_half_precision = True
    lp_cfg.flag_stitching = True
    lp_cfg.flag_pasteback = False
    lp_cfg.flag_do_crop = False
    lp_cfg.device_id = 0
    lp = LivePortraitWrapper(inference_cfg=lp_cfg)

    crop_256 = cv2.resize(anchor_rgb, (256, 256), interpolation=cv2.INTER_AREA)
    I_s = lp.prepare_source(crop_256)
    x_s_info = lp.get_kp_info(I_s)
    f_s = lp.extract_feature_3d(I_s)
    x_s = lp.transform_keypoint(x_s_info)

    with lp.inference_ctx():
        out0 = lp.warp_decode(f_s, x_s, lp.stitching(x_s, x_s))
        rec0 = lp.parse_output(out0["out"])[0]
    diff_mean = (anchor_rgb.astype(np.float32) - rec0.astype(np.float32)).mean(axis=(0, 1), keepdims=True)
    print(f"[{char_id}] neutral color offset={diff_mean.ravel().round(2)}", flush=True)

    def render_frame(dp=0.0, dy=0.0, dr=0.0, blink=0.0, eye_x=0.0, eye_y=0.0,
                     smile=0.0, eyebrow=0.0, pout=0.0, purse=0.0, grin=0.0, lip_open=0.0, edge_blend=0.0):
        if (abs(dp)<1e-4 and abs(dy)<1e-4 and abs(dr)<1e-4 and blink<1e-4 and
            abs(eye_x)<1e-4 and abs(eye_y)<1e-4 and abs(smile)<1e-4 and abs(eyebrow)<1e-4 and
            abs(pout)<1e-4 and abs(purse)<1e-4 and abs(grin)<1e-4 and abs(lip_open)<1e-4):
            return anchor_rgb.copy()
        d_info = {k: v.clone() for k, v in x_s_info.items()}
        d_info["pitch"] = x_s_info["pitch"] + dp
        d_info["yaw"]   = x_s_info["yaw"] + dy
        d_info["roll"]  = x_s_info["roll"] + dr
        d_info["t"] = x_s_info["t"].clone()
        d_info["t"][:, 1] += dp * 0.0018
        d_info["t"][:, 0] -= dy * 0.0009
        d_info["exp"] = apply_lp_exp_deltas(
            x_s_info["exp"], eye_x=eye_x, eye_y=eye_y, smile=smile, eyebrow=eyebrow,
            pout=pout, purse=purse, grin=grin, lip_open=lip_open
        )
        x_d = lp.transform_keypoint(d_info)
        if blink > 1e-3:
            c_eye = torch.tensor([[0.42, 0.42, max(0.02, 0.42 * (1.0 - blink))]], device=x_s.device, dtype=x_s.dtype)
            x_d = x_d + lp.retarget_eye(x_s, c_eye) * min(1.0, blink)
        x_d = lp.stitching(x_s, x_d)
        with lp.inference_ctx():
            rgb = lp.parse_output(lp.warp_decode(f_s, x_s, x_d)["out"])[0].astype(np.float32)
        rgb = np.clip(rgb + diff_mean, 0, 255)
        if edge_blend > 0.0:
            rgb = rgb * (1.0 - edge_blend) + anchor_rgb.astype(np.float32) * edge_blend
        return np.clip(rgb, 0, 255).astype(np.uint8)

    # Define all 10 social-etiquette-compliant clips (all anchor-closed!)
    def clip_specs():
        # 1. listen_focus (5.0s loop): Strictly eye contact on user, organic blinks & tiny breathing ONLY
        def fn_listen_focus(t, dur):
            env = min(1.0, t / 0.4) * min(1.0, (dur - t) / 0.4)
            return dict(
                dp=0.35 * math.sin(2*math.pi*t/4.2) * env,
                dy=0.7 * math.sin(2*math.pi*t/5.0) * env,
                dr=0.5 * math.sin(2*math.pi*t/5.0 + 0.7) * env,
                blink=max(bell(t, 1.35, 0.11), bell(t, 3.95, 0.11)),
                smile=0.08 * env,
            )

        # 2. idle_daydream (6.0s loop): ONLY when nobody speaks >6s — brief glance side + down + relaxed breath
        def fn_idle_daydream(t, dur):
            env = min(1.0, t / 0.5) * min(1.0, (dur - t) / 0.5)
            p1 = plateau(t, 0.9, 2.7, ramp=0.45)
            p2 = plateau(t, 3.5, 5.2, ramp=0.45)
            return dict(
                dp=2.8 * p2 + 0.4 * math.sin(2*math.pi*t/4.8) * env,
                dy=2.2 * p1 - 1.4 * p2,
                dr=1.5 * p1 - 0.8 * p2,
                eye_x=-18.0 * p1 + 8.0 * p2,
                eye_y=6.0 * p1 - 28.0 * p2,
                blink=max(bell(t, 0.65, 0.11), bell(t, 3.10, 0.11), bell(t, 5.45, 0.11)),
            )

        # 3. think_glance (3.0s): "嗯嗯我想想哈..." — subtle glance up-right while thinking, returns to eye contact
        def fn_think_glance(t, dur):
            p = plateau(t, 0.25, 2.55, ramp=0.38)
            return dict(
                dp=-1.4 * p,
                dy=-2.4 * p,
                dr=1.8 * p,
                eye_x=17.0 * p,
                eye_y=16.0 * p,
                eyebrow=5.0 * p,
                blink=bell(t, 2.55, 0.10),
            )

        # 4. expr_nod (1.6s): Single content-driven affirmative nod (never loops on its own!)
        def fn_nod(t, dur):
            nod = 5.8 * bell(t, 0.72, 0.34) - 1.2 * bell(t, 1.04, 0.26)
            return dict(
                dp=nod,
                smile=0.22 * plateau(t, 0.20, 1.35, ramp=0.28),
                blink=bell(t, 0.68, 0.11),
            )

        # 5. expr_smile (2.6s): Warm genuine smile keeping eye contact on user
        def fn_smile(t, dur):
            p = plateau(t, 0.20, 2.35, ramp=0.40)
            return dict(
                dp=-0.6 * p,
                dr=1.6 * p,
                smile=0.58 * p,
                blink=bell(t, 1.85, 0.11),
            )

        # 6. expr_laugh (3.0s): Hearty happy laugh (大笑) with joyful open smile + gentle bounce
        def fn_laugh(t, dur):
            p = plateau(t, 0.22, 2.65, ramp=0.35)
            bounce = math.sin(2 * math.pi * t * 3.2) * p
            return dict(
                dp=-1.8 * p + 1.6 * bounce,
                dr=2.2 * p,
                smile=0.92 * p,
                grin=9.5 * p,
                lip_open=36.0 * p + 10.0 * max(0.0, bounce),
                blink=max(bell(t, 0.85, 0.12) * 0.6, bell(t, 2.45, 0.11)),
            )

        # 7. expr_surprise (2.2s): Genuine surprise ("欸等等！") keeping eye contact
        def fn_surprise(t, dur):
            p = plateau(t, 0.18, 1.90, ramp=0.28)
            return dict(
                dp=-1.8 * p,
                dr=2.0 * p,
                eyebrow=18.0 * p,
                eye_y=10.0 * p,
                lip_open=24.0 * p,
            )

        # 8. expr_eyeroll (2.4s): Playful speechless eye-roll ("无语翻白眼 / 别管我啦")
        def fn_eyeroll(t, dur):
            p = plateau(t, 0.22, 2.05, ramp=0.32)
            # Smooth arc across the top: left-up -> center-up -> right-up
            u = max(0.0, min(1.0, (t - 0.35) / 1.35))
            arc_x = -20.0 + 40.0 * u
            arc_y = 32.0 * math.sin(math.pi * u) + 14.0
            return dict(
                dp=-1.6 * p,
                dr=-2.4 * p,
                dy=1.8 * math.sin(math.pi * u) * p,
                eye_x=arc_x * p,
                eye_y=arc_y * p,
                eyebrow=-8.0 * p,
                purse=5.5 * p,
                blink=bell(t, 2.05, 0.10),
            )

        # 10. expr_note_down (3.6s): Looking down jotting notes (低头记录东西 for Vivic!)
        def fn_note_down(t, dur):
            p = plateau(t, 0.28, 3.25, ramp=0.42)
            jot = 0.7 * math.sin(2 * math.pi * t * 1.4) * p
            return dict(
                dp=6.2 * p + jot,
                dy=1.6 * p,
                dr=-1.4 * p,
                eye_y=-42.0 * p,
                eye_x=6.0 * p + 4.0 * math.sin(2 * math.pi * t * 0.9) * p,
                smile=0.10 * p,
                blink=max(bell(t, 1.40, 0.11), bell(t, 3.25, 0.11)),
            )

        return [
            ("listen_focus",   "专注听话", 5.0, True,  fn_listen_focus),
            ("idle_daydream",  "无人发呆", 6.0, True,  fn_idle_daydream),
            ("think_glance",   "思考瞥眼", 3.0, False, fn_think_glance),
            ("expr_nod",       "轻点头",   1.6, False, fn_nod),
            ("expr_smile",     "微笑",     2.6, False, fn_smile),
            ("expr_laugh",     "开心大笑", 3.0, False, fn_laugh),
            ("expr_surprise",  "惊讶挑眉", 2.2, False, fn_surprise),
            ("expr_eyeroll",   "无语白眼", 2.4, False, fn_eyeroll),
            ("expr_note_down", "低头记录", 3.6, False, fn_note_down),
        ]

    manifest_path = os.path.join(out_dir, "manifest.json")
    existing_clips = {}
    if os.path.exists(manifest_path):
        try:
            existing_clips = json.load(open(manifest_path, "r", encoding="utf-8")).get("clips", {})
        except Exception:
            existing_clips = {}

    manifest_clips = {}
    for key, label, dur, loop, fn in clip_specs():
        prev_spec = existing_clips.get(key)
        out_mp4 = os.path.join(out_dir, f"{key}.mp4")
        if (
            not force_overwrite_all
            and isinstance(prev_spec, dict)
            and prev_spec.get("source") not in (None, "", "liveportrait")
            and os.path.exists(out_mp4)
        ):
            print(f"  Preserving non-LivePortrait clip {key}.mp4 (source={prev_spec.get('source')})", flush=True)
            manifest_clips[key] = prev_spec
            continue
        n_frames = int(round(dur * FPS))
        raw_mp4 = os.path.join(out_dir, f"{key}.raw.mp4")
        vw = cv2.VideoWriter(raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (512, 512))
        for i in range(n_frames):
            t = i / FPS
            edge = max(0.0, 1.0 - min(i, n_frames - 1 - i) / 3.0)
            params = fn(t, dur)
            params["edge_blend"] = edge
            fr = render_frame(**params)
            vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        vw.release()
        subprocess.run([
            "ffmpeg", "-y", "-i", raw_mp4,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21",
            "-preset", "medium", "-movflags", "+faststart", "-an", out_mp4
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.remove(raw_mp4)
        kb = os.path.getsize(out_mp4) // 1024
        print(f"  Built {key}.mp4 ({dur}s, {n_frames}f, {kb} KB)", flush=True)
        manifest_clips[key] = {
            "file": f"{key}.mp4",
            "label": label,
            "duration": dur,
            "loop": loop,
            "frames": n_frames,
            "width": 512,
            "height": 512,
            "source": "liveportrait",
        }

    manifest = {
        "id": char_id,
        "name": char_name,
        "voice": "multi_female_shuangkuaisisi_v3_uranus_bigtts",
        "voiceLabel": "5号 思思",
        "poster": "poster.jpg",
        "fps": int(FPS),
        "clips": manifest_clips,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    os.chdir(prev_cwd)
    print(f"PACK_DONE {out_dir} ({len(manifest_clips)} clips)", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--portrait", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lp-dir", default="/content/LivePortrait")
    ap.add_argument("--id", default="gta2_yujie")
    ap.add_argument("--name", default="苏晚 · 暖金御姐")
    ap.add_argument("--force-overwrite-all", action="store_true", help="Overwrite existing non-LivePortrait clips (e.g. Flow 9:16 assets)")
    args = ap.parse_args()
    build_pack(args.portrait, args.out, args.lp_dir, args.id, args.name, force_overwrite_all=args.force_overwrite_all)
