import math
import numpy as np
import cv2
import torch
from scipy.signal import savgol_filter, find_peaks
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt

from model_defs import UNet, EDESLSTM

# const
IMG_SIZE = 112
SAVGOL_WIN = 11
SAVGOL_POLY = 3
SEG_BATCH = 64
N_DISKS = 20
MIN_CYCLE_DIST = 15
MIN_PROM_FRAC = 0.30
EF_MIN_VALID, EF_MAX_VALID = 0.0, 95.0
CALIBRATION_OFFSET = -4.175810 #model validation set bias

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# models
_seg_model = UNet().to(DEVICE)
_seg_model.load_state_dict(torch.load("models/lv_joint_finetuned.pth", map_location=DEVICE))
_seg_model.eval()

_lstm_model = EDESLSTM().to(DEVICE)
_lstm_model.load_state_dict(torch.load("models/lstm_ed_es.pth", map_location=DEVICE))
_lstm_model.eval()


#readin videos
def read_video_gray(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    return np.array(frames)   # (T, H, W) uint8

# segmentation
def _seg(frames112_f):
    """(B,112,112) float32 [0,1] -> (B,112,112) uint8 binary mask"""
    x = torch.from_numpy(frames112_f).unsqueeze(1).to(DEVICE)
    with torch.no_grad():
        return (_seg_model(x) > 0.5).cpu().numpy().astype(np.uint8)[:, 0]


def segment_echo(frames_u8):
    """EchoNet : 112x112 + /255 normalize, batch segmentation."""
    out = []
    for s in range(0, len(frames_u8), SEG_BATCH):
        b = frames_u8[s:s + SEG_BATCH]
        if b.shape[1] != IMG_SIZE or b.shape[2] != IMG_SIZE:
            b = np.stack([cv2.resize(f, (IMG_SIZE, IMG_SIZE)) for f in b])
        out.append(_seg(b.astype(np.float32) / 255.0))
    return np.concatenate(out, 0)


def largest_cc(mask_u8):
    n, lbl = cv2.connectedComponents(mask_u8.astype(np.uint8))
    if n <= 2:
        return mask_u8.astype(np.uint8)
    sizes = [(lbl == i).sum() for i in range(1, n)]
    return (lbl == (1 + int(np.argmax(sizes)))).astype(np.uint8)


# feat extr
def mask_features(mask_u8):
    area = float(mask_u8.sum())
    if area == 0:
        return 0.0, 0.0, np.nan, np.nan, 0.0
    cs, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return area, 0.0, np.nan, np.nan, 0.0
    largest = max(cs, key=cv2.contourArea)
    perim = float(cv2.arcLength(largest, True))
    M = cv2.moments(largest)
    cx = M['m10'] / M['m00'] if M['m00'] > 0 else np.nan
    cy = M['m01'] / M['m00'] if M['m00'] > 0 else np.nan
    ecc = 0.0
    if len(largest) >= 5:
        (_, _), (a1, a2), _ = cv2.fitEllipse(largest)
        mj, mn = max(a1, a2), min(a1, a2)
        if mj > 0:
            ecc = float(math.sqrt(max(0.0, 1.0 - (mn / mj) ** 2)))
    return area, perim, cx, cy, ecc


def build_4ch_series(masks_u8):
    feats = [mask_features(m) for m in masks_u8]
    arr = np.array(feats, dtype=np.float64)
    a, p, cx, cy, e = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    shift = np.zeros(len(arr))
    for t in range(1, len(arr)):
        if not (np.isnan(cx[t]) or np.isnan(cx[t - 1])):
            shift[t] = math.hypot(cx[t] - cx[t - 1], cy[t] - cy[t - 1])
    return np.stack([a, p, shift, e], axis=1)   # (T, 4)


def smooth_series(series):
    T = len(series)
    win = SAVGOL_WIN
    if win > T:
        win = T if T % 2 == 1 else T - 1
    if win < SAVGOL_POLY + 2:
        return series.copy()
    if series.ndim == 1:
        return savgol_filter(series, win, SAVGOL_POLY)
    return np.stack([savgol_filter(series[:, c], win, SAVGOL_POLY)
                     for c in range(series.shape[1])], axis=1)


# ed/es detection
def cycle_pairs(eds, ess, T):
    eds = sorted(int(x) for x in eds)
    ess = sorted(int(x) for x in ess)
    pairs, j = [], 0
    for i, ed in enumerate(eds):
        nxt = eds[i + 1] if i + 1 < len(eds) else T
        while j < len(ess) and ess[j] <= ed:
            j += 1
        if j < len(ess) and ess[j] < nxt:
            pairs.append((ed, ess[j])); j += 1
    return pairs


def lstm_probs(series_4ch):
    s = series_4ch.astype(np.float32).copy()
    mu = s.mean(0, keepdims=True)
    sd = s.std(0, keepdims=True); sd[sd < 1e-6] = 1.0
    s = (s - mu) / sd
    x = torch.from_numpy(s).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = _lstm_model(x)
    return torch.sigmoid(logits).cpu().numpy()[0]


#  anatomic axis + simpson vol
def lv_long_axis(mask_u8):
    m = largest_cc(mask_u8)
    pts = np.column_stack(np.nonzero(m)).astype(np.float64)
    if len(pts) < 12:
        return None
    c = pts.mean(0)
    w, v = np.linalg.eigh(np.cov((pts - c).T))
    long_dir, short_dir = v[:, -1], v[:, -2]
    pl = (pts - c) @ long_dir
    ps = (pts - c) @ short_dir
    lo = pl <= np.percentile(pl, 15)
    hi = pl >= np.percentile(pl, 85)
    w_lo = (ps[lo].max() - ps[lo].min()) if lo.any() else 0.0
    w_hi = (ps[hi].max() - ps[hi].min()) if hi.any() else 0.0
    if w_lo <= w_hi:
        apex_sel, base_sel = lo, hi
    else:
        apex_sel, base_sel = hi, lo
    apex = pts[apex_sel].mean(0)
    base = pts[base_sel].mean(0)
    return apex, base, short_dir


def disk_widths(mask_u8, n_disks=N_DISKS):
    ax = lv_long_axis(mask_u8)
    if ax is None:
        return None, None
    apex, base, _ = ax
    axis_vec = base - apex
    L = float(np.linalg.norm(axis_vec))
    if L < 1e-6:
        return None, None
    u = axis_vec / L
    perp = np.array([-u[1], u[0]])
    m = largest_cc(mask_u8)
    pts = np.column_stack(np.nonzero(m)).astype(np.float64)
    pl = (pts - apex) @ u
    ps = (pts - apex) @ perp
    edges = np.linspace(0.0, L, n_disks + 1)
    widths = np.zeros(n_disks)
    for k in range(n_disks):
        sel = (pl >= edges[k]) & (pl < edges[k + 1])
        if sel.any():
            widths[k] = ps[sel].max() - ps[sel].min()
    return widths, L


def simpson_single(mask_u8, n_disks=N_DISKS):
    w, L = disk_widths(mask_u8, n_disks)
    if w is None:
        return 0.0
    h = L / n_disks
    return float(np.sum(math.pi * (w / 2.0) ** 2 * h))


# main pipeline
def analyze_video(video_path, render_path= None):
    # returns: dict(ef, n_cycles, cycles, n_frames, area_series, ed_frames, es_frames)
    frames = read_video_gray(video_path)
    if len(frames) == 0:
        raise ValueError("Video okunamadı ya da boş.")
    T = len(frames)

    # 1)segmentation of all frames -> feature serie
    masks = segment_echo(frames)
    series = build_4ch_series(masks)
    area_sm = smooth_series(series)[:, 0]

    # 2) ED = peak detection
    amp = float(area_sm.max() - area_sm.min())
    prom = MIN_PROM_FRAC * amp if amp > 0 else None
    ed_cand, _ = find_peaks(area_sm, distance=MIN_CYCLE_DIST, prominence=prom)
    es_cand, _ = find_peaks(-area_sm, distance=MIN_CYCLE_DIST, prominence=prom)
    pairs = cycle_pairs(ed_cand, es_cand, T)

    if not pairs:
        return dict(ef=None, n_cycles=0, cycles=[], n_frames=T,
                    area_series=area_sm.tolist(), ed_frames=[], es_frames=[],
                    message="Couldn't detect cardiac cycle.")

    # 3) ES = LSTM 
    es_prob = lstm_probs(series)[:, 1]
    lstm_es_peaks, _ = find_peaks(es_prob)
    final_pairs = []
    for ic, (ed, peak_es) in enumerate(pairs):
        nxt = pairs[ic + 1][0] if ic + 1 < len(pairs) else T
        inc = [p for p in lstm_es_peaks if ed < p < nxt]
        chosen_es = min(inc, key=lambda p: abs(p - peak_es)) if inc else peak_es
        final_pairs.append((ed, chosen_es))

    # 4) EF calculation for each cycle
    efs, cycles = [], []
    for ed, es in final_pairs:
        v_ed = simpson_single(masks[ed])
        v_es = simpson_single(masks[es])
        if v_ed <= 0 or v_ed <= v_es:
            continue
        ef_i = 100.0 * (v_ed - v_es) / v_ed
        if EF_MIN_VALID <= ef_i <= EF_MAX_VALID:
            efs.append(ef_i)
            cycles.append(dict(ed_frame=int(ed), es_frame=int(es),
                               edv=round(v_ed, 1), esv=round(v_es, 1),
                               ef=round(ef_i, 1)))

    if not efs:
        return dict(ef=None, n_cycles=len(final_pairs), cycles=[], n_frames=T,
                    area_series=area_sm.tolist(),
                    ed_frames=[int(e) for e, _ in final_pairs],
                    es_frames=[int(s) for _, s in final_pairs],
                    message="The current EF could not be calculated.")

    ef_median = float(np.median(efs)) - CALIBRATION_OFFSET

    # XAI video render (istenirse)
    if render_path is not None:
        render_analysis_video(frames, masks, area_sm, cycles, render_path)

    return dict(
        ef=round(ef_median, 1),
        n_cycles=len(cycles),
        cycles=cycles,
        n_frames=T,
        area_series=area_sm.tolist(),
        ed_frames=[c["ed_frame"] for c in cycles],
        es_frames=[c["es_frame"] for c in cycles],
        message="OK",
    )

def render_analysis_video(frames, masks, area_sm, cycles, out_path, fps=30):
    # XAI overlay video. 0.5x speed, 1,5 sn stopp at ED/ES frames
    
    T = len(frames)
    DISP = 320 
    NORMAL_REPEAT = 2 
    HOLD_REPEAT = int(fps * 1.5)

    ed_set = {c["ed_frame"] for c in cycles}
    es_set = {c["es_frame"] for c in cycles}
    median_ef = float(np.median([c["ef"] for c in cycles])) if cycles else 0.0
    area_norm = area_sm.copy()

    out_w, out_h = DISP * 2, DISP
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, out_h))

    # Modern grafik teması
    plt.style.use("dark_background")

    for t in range(T):
        #  left panel: video + overlay 
        gray = cv2.resize(frames[t], (DISP, DISP))
        panel = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        mask = cv2.resize(masks[t], (DISP, DISP), interpolation=cv2.INTER_NEAREST)

        if t in ed_set:
            color = (0, 220, 0); phase = "ED - End Diastole"
        elif t in es_set:
            color = (60, 60, 240); phase = "ES - End Systole"
        else:
            color = (230, 140, 0); phase = ""

        fill = panel.copy()
        fill[mask > 0] = color
        panel = cv2.addWeighted(panel, 0.72, fill, 0.28, 0)
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel, cs, -1, color, 2)

        cv2.putText(panel, f"Frame {t}/{T-1}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, f"EF  {median_ef:.1f}%", (10, DISP - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        if phase:

            band = panel.copy()
            cv2.rectangle(band, (0, 30), (DISP, 56), (20, 20, 20), -1)
            panel = cv2.addWeighted(panel, 0.6, band, 0.4, 0)
            cv2.putText(panel, phase, (10, 49),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        # right panel: area graph
        fig, ax = plt.subplots(figsize=(DISP / 100, DISP / 100), dpi=100)
        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#0f172a")

        x = np.arange(len(area_norm))
        ax.plot(x, area_norm, color="#38bdf8", lw=2.2, solid_capstyle="round")
        ax.fill_between(x, area_norm, area_norm.min(), color="#38bdf8", alpha=0.12)

        ax.scatter([c["ed_frame"] for c in cycles],
                   [area_norm[c["ed_frame"]] for c in cycles],
                   color="#22c55e", s=55, zorder=5, edgecolors="white", linewidths=1.2)
        ax.scatter([c["es_frame"] for c in cycles],
                   [area_norm[c["es_frame"]] for c in cycles],
                   color="#ef4444", s=55, zorder=5, edgecolors="white", linewidths=1.2)

        ax.axvline(t, color="white", lw=1.2, alpha=0.7)
        ax.scatter([t], [area_norm[t]], color="white", s=40, zorder=6)

        ax.set_title("Left Ventricle Area", fontsize=11, color="#e2e8f0", pad=10)
        ax.set_xlabel("Frame", fontsize=9, color="#94a3b8")
        ax.tick_params(colors="#475569", labelsize=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(True, color="#1e293b", lw=0.8)
        fig.tight_layout(pad=0.6)

        fig.canvas.draw()
        plot_img = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        plot_img = plot_img.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        plot_img = cv2.cvtColor(plot_img, cv2.COLOR_RGBA2BGR)
        plot_img = cv2.resize(plot_img, (DISP, DISP))
        plt.close(fig)

        combined = np.hstack([panel, plot_img])

        repeat = HOLD_REPEAT if (t in ed_set or t in es_set) else NORMAL_REPEAT
        for _ in range(repeat):
            writer.write(combined)

    writer.release()
    plt.style.use("default")
    return out_path

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python3 pipeline.py <video_path>")
        sys.exit(1)
    result = analyze_video(sys.argv[1], render_path="output_analysis.mp4")
    print("\n--- Result ---")
    print(f"EF: {result['ef']}%")
    print(f"Number of cycles: {result['n_cycles']}")
    print(f"Number of frames: {result['n_frames']}")
    print(f"ED frames: {result['ed_frames']}")
    print(f"ES frames: {result['es_frames']}")
    for i, c in enumerate(result['cycles']):
        print(f"  Cycle {i+1}: ED={c['ed_frame']} ES={c['es_frame']} "
              f"EDV={c['edv']} ESV={c['esv']} EF={c['ef']}%")