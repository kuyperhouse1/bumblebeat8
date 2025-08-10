
import streamlit as st
import numpy as np
import base64, io, wave, contextlib, json, math

APP_VERSION = "v2.3 (full whitening + PCA/Mahalanobis + spectral whitening)"

st.set_page_config(page_title=f"Bumblebeat — Heart-Sound Stability ({APP_VERSION})", page_icon="🐝", layout="centered")
st.title(f"Bumblebeat — Heart-Sound Stability ({APP_VERSION})")
st.caption("Wellness feedback only — not diagnosis. You vs You with aligned cycles, multi-rank whitening, Mahalanobis residuals, and spectral whitening.")

# ---------------- WAV decoding & loudness normalization ----------------
def parse_wav_bytes(data: bytes):
    bio = io.BytesIO(data)
    with contextlib.closing(wave.open(bio, 'rb')) as wf:
        ch = wf.getnchannels(); sr = wf.getframerate(); sw = wf.getsampwidth(); n = wf.getnframes()
        raw = wf.readframes(n)
    if sw == 1:
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128; full = 127.0
    elif sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.int32); full = 32767.0
    elif sw == 3:
        a = np.frombuffer(raw, dtype=np.uint8).reshape(-1,3)
        b = (a[:,0].astype(np.int32) | (a[:,1].astype(np.int32)<<8) | (a[:,2].astype(np.int32)<<16))
        sign = (b & 0x800000) != 0; b = b - (1<<24)*sign; arr = b; full = (1 << 23) - 1
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.int64); full = (1 << 31) - 1
    else:
        return None, None
    if ch > 1: arr = arr.reshape(-1, ch).mean(axis=1)
    x = (arr / full).astype(np.float32)
    # RMS normalization to target ~ -20 dBFS (rms ~ 0.1), with anti-clipping
    rms = float(np.sqrt(np.mean(x**2)) + 1e-12)
    target = 0.1
    gain = target / rms
    peak = float(np.max(np.abs(x)) + 1e-12)
    max_gain = 0.98 / peak
    x = (x * min(gain, max_gain)).astype(np.float32)
    return x, int(sr)

# ---------------- FFT helpers ----------------
def bandpass_fft(x, sr, f1, f2):
    N = len(x)
    X = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(N, d=1.0/sr)
    mask = (freqs >= f1) & (freqs <= f2)
    Xf = np.zeros_like(X); Xf[mask] = X[mask]
    y = np.fft.irfft(Xf, n=N).astype(np.float32)
    return y

def moving_avg(x, win):
    if win <= 1: return x.copy()
    k = int(win)
    ker = np.ones(k, dtype=np.float32) / float(k)
    return np.convolve(x, ker, mode='same')

# ---------------- Autocorr-guided cycle segmentation ----------------
def estimate_rr(env, sr):
    min_bpm, max_bpm = 40, 140
    min_lag = int(sr * 60 / max_bpm)
    max_lag = int(sr * 60 / min_bpm)
    env_z = env - np.mean(env)
    ac = np.correlate(env_z, env_z, mode='full')[len(env_z)-1:]
    ac[:min_lag] = -np.inf
    if max_lag < len(ac): ac[max_lag:] = -np.inf
    lag = int(np.nanargmax(ac[min_lag:max_lag]) + min_lag)
    return max(lag, 1)

def segment_cycles(x, sr):
    lf = bandpass_fft(x, sr, 25.0, 120.0)
    env = np.abs(lf); env = moving_avg(env, int(0.02*sr))
    rr = estimate_rr(env, sr)
    if rr <= 0: return []
    th = np.percentile(env, 70)
    min_gap = max(int(0.6*rr), int(0.25*sr))
    max_gap = int(1.6*rr)
    peaks = []; i = 1; N = len(env)
    while i < N-1:
        if env[i] > th and env[i] >= env[i-1] and env[i] >= env[i+1]:
            if not peaks or (i - peaks[-1] > min_gap):
                peaks.append(i); i += min_gap; continue
        i += 1
    pk = [peaks[0]] if peaks else []
    for p in peaks[1:]:
        if (p - pk[-1]) < min_gap:
            if env[p] > env[pk[-1]]: pk[-1] = p
        elif (p - pk[-1]) <= max_gap:
            pk.append(p)
        else:
            pk.append(p)
    cycles = []
    for a, b in zip(pk[:-1], pk[1:]):
        if b <= a: continue
        seg = x[a:b]
        L = 512
        idx = np.linspace(0, len(seg)-1, L)
        seg_r = np.interp(idx, np.arange(len(seg)), seg).astype(np.float32)
        # per-cycle energy normalize
        e = float(np.sqrt(np.mean(seg_r**2)) + 1e-9)
        seg_r = seg_r / e
        cycles.append(seg_r)
    return cycles

# ---------------- Cycle alignment ----------------
def align_to_template(cycle, template):
    a = cycle.astype(np.float32)
    b = template.astype(np.float32)
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    A = np.fft.rfft(a); B = np.fft.rfft(b)
    xcorr = np.fft.irfft(A * np.conj(B))
    k = int(np.argmax(xcorr))
    return np.roll(a, k)

def iterative_template(cycles, rounds=2):
    if not cycles: return None
    T = np.median(np.stack(cycles, axis=0), axis=0).astype(np.float32)
    T = T / (np.linalg.norm(T) + 1e-9)
    for _ in range(rounds):
        aligned = [align_to_template(c, T) for c in cycles]
        T = np.median(np.stack(aligned, axis=0), axis=0).astype(np.float32)
        T = T / (np.linalg.norm(T) + 1e-9)
    return T

# ---------------- PCA whitening on residuals ----------------
def pca_fit(R, k=8):
    mu = np.mean(R, axis=0)
    Rc = R - mu
    U, S, Vt = np.linalg.svd(Rc, full_matrices=False)
    k = int(min(k, Rc.shape[0]-1, 32))
    if k <= 0:
        Vt_k = Vt[:1,:]; vars_k = (S[:1]**2) / max(1, Rc.shape[0]-1)
    else:
        Vt_k = Vt[:k,:]
        vars_k = (S[:k]**2) / max(1, Rc.shape[0]-1)
    return mu.astype(np.float32), Vt_k.astype(np.float32), vars_k.astype(np.float32)

def pca_mahalanobis(r, mu, Vt_k, vars_k):
    z = (r - mu).astype(np.float32)
    coeffs = Vt_k @ z
    denom = np.sqrt(np.maximum(vars_k, 1e-8))
    md = np.sqrt(np.sum((coeffs/denom)**2))
    return float(md)

# ---------------- Spectral features + whitening ----------------
def band_embed(x, sr, nfft=1024, hop=512, bands=16, fmin=20.0, fmax=600.0):
    if len(x) < nfft: x = np.pad(x, (0, nfft - len(x)))
    w = np.hanning(nfft).astype(np.float32)
    frames = max(1, (len(x)-nfft)//hop + 1)
    freqs = np.fft.rfftfreq(nfft, d=1.0/sr)
    edges = np.geomspace(fmin, fmax, bands+1)
    masks = [(freqs>=edges[i]) & (freqs<edges[i+1]) for i in range(bands)]
    E = np.zeros((frames, bands), dtype=np.float32)
    for i in range(frames):
        seg = x[i*hop:i*hop+nfft] * w
        P = (np.abs(np.fft.rfft(seg))**2).astype(np.float32)
        for b, m in enumerate(masks): E[i,b] = np.log1p(float(np.sum(P[m])))
    mu = E.mean(axis=0); sd = E.std(axis=0)
    feat = np.concatenate([mu, sd]).astype(np.float32)
    return feat, E

def spectral_whiten_stats(feat_list):
    F = np.stack(feat_list, axis=0)
    mu = F.mean(axis=0).astype(np.float32)
    sd = F.std(axis=0).astype(np.float32)
    sd = np.maximum(sd, 0.05)
    return mu, sd

def spectral_whiten_distance(feat, mu, sd):
    z = (feat - mu) / sd
    return float(np.sqrt(np.mean(z**2)))

# ---------------- Murmur ratio ----------------
def band_energy_ratio(x, sr, band_lo, band_hi, ref_lo=20.0, ref_hi=600.0):
    N = len(x)
    X = np.fft.rfft(x); P = np.abs(X)**2
    freqs = np.fft.rfftfreq(N, d=1.0/sr)
    ref = (freqs >= ref_lo) & (freqs <= ref_hi)
    band = (freqs >= band_lo) & (freqs <= band_hi)
    num = float(np.sum(P[band]) + 1e-12)
    den = float(np.sum(P[ref]) + 1e-12)
    return num / den

def murmur_ratio(x, sr):
    return float(band_energy_ratio(x, sr, 150.0, 600.0, 20.0, 600.0))

# ---------------- Token helpers ----------------
def pack_b64(arr: np.ndarray) -> str:
    return base64.b64encode(arr.astype(np.float32).tobytes()).decode("ascii")

def unpack_b64(s: str, dtype=np.float32) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s.encode("ascii")), dtype=dtype)

def pack_token(obj: dict) -> str:
    return base64.b64encode(json.dumps(obj).encode('utf-8')).decode('ascii')

def unpack_token(tok: str) -> dict:
    try:
        return json.loads(base64.b64decode(tok.encode('ascii')).decode('utf-8'))
    except Exception:
        return {}

# ---------------- Scoring with gates ----------------
def combine_score(spec_sim, mres_sim, rr_energy_sim, h_sim, rr_delta, h_delta):
    sim = 0.40*mres_sim + 0.30*rr_energy_sim + 0.20*spec_sim + 0.10*h_sim
    gate_residual = False
    gate_murmur = False
    if rr_delta > 0.06:
        sim = min(sim, 0.89); gate_residual = True
    elif rr_delta > 0.03:
        sim = min(sim, 0.94); gate_residual = True
    if h_delta > 0.06:
        sim = min(sim, 0.89); gate_murmur = True
    elif h_delta > 0.03:
        sim = min(sim, 0.94); gate_murmur = True
    return float(sim), gate_residual, gate_murmur

def status_from_score(score, calib=None):
    thr_similar = 0.97
    thr_little = 0.93
    if calib and ('mean' in calib) and ('std' in calib) and calib['std'] is not None:
        mu = calib['mean']; sd = calib['std']
        thr_similar = max(0.90, min(0.985, mu - 0.2*sd))
        thr_little  = max(0.85, min(0.97,  mu - 0.6*sd))
    if score >= thr_similar: return "Similar"
    if score >= thr_little: return "A little different (pending)"
    return "Different (needs confirm)"

# ---------------- UI ----------------
st.subheader("1) Create your baseline (3 WAVs)")
st.write("We’ll build an **aligned cycle template**, PCA/Mahalanobis residual model, and spectral whitening stats (plus murmur baseline).")
bfiles = st.file_uploader("Baseline WAVs (3 files)", type=["wav"], accept_multiple_files=True, key="baseline")
colA, colB = st.columns(2)
with colA: build = st.button("Build baseline", type="primary")
with colB: clear = st.button("Clear baseline")

if "baseline_tok" not in st.session_state: st.session_state["baseline_tok"] = None
if "calib_scores" not in st.session_state: st.session_state["calib_scores"] = []

if clear:
    st.session_state["baseline_tok"] = None
    st.session_state["calib_scores"] = []
    st.success("Baseline cleared.")

def make_baseline(files):
    cycles_all = []
    feats_spec = []
    mur_list = []
    for f in files:
        x, sr = parse_wav_bytes(f.read())
        if x is None: return None
        cycles = segment_cycles(x, sr)
        cycles_all += (cycles if cycles else [])
        feat, _ = band_embed(x, sr)
        feats_spec.append(feat)
        mur_list.append(murmur_ratio(x, sr))
    if not cycles_all or len(cycles_all) < 6:
        return None
    T = iterative_template(cycles_all, rounds=2)
    R = []
    for c in cycles_all:
        ca = align_to_template(c, T)
        coef = float(np.dot(ca, T)); proj = coef * T
        r = (ca - proj).astype(np.float32)
        R.append(r)
    R = np.stack(R, axis=0)
    mu_r, Vt_k, vars_k = pca_fit(R, k=8)
    rr_list = []
    for c in cycles_all:
        ca = align_to_template(c, T)
        coef = float(np.dot(ca, T)); proj = coef * T
        num = float(np.sum((ca - proj)**2)); den = float(np.sum(ca**2) + 1e-12)
        rr_list.append(num/den)
    rr0_med = float(np.median(np.array(rr_list, dtype=np.float32)))
    spec_mu, spec_sd = spectral_whiten_stats(feats_spec)
    h0 = float(np.median(np.array(mur_list, dtype=np.float32)))
    tok = pack_token({
        "T": pack_b64(T),
        "mu_r": pack_b64(mu_r),
        "Vt_k": pack_b64(Vt_k.reshape(-1)),
        "Vt_k_shape": [int(Vt_k.shape[0]), int(Vt_k.shape[1])],
        "vars_k": pack_b64(vars_k),
        "rr0_med": rr0_med,
        "spec_mu": pack_b64(spec_mu),
        "spec_sd": pack_b64(spec_sd),
        "murmur": h0,
        "calib": {"mean": None, "std": None, "n": 0},
        "app_version": APP_VERSION
    })
    return tok, rr0_med, h0, int(R.shape[0])

if build:
    if not bfiles or len(bfiles) != 3:
        st.error("Please upload exactly 3 WAV files.")
    else:
        res = make_baseline(bfiles)
        if res is None:
            st.error("Could not build baseline (need ≥6 clean aligned cycles). Re-record quietly, same spot, 20–30s each.")
        else:
            tok, rr0_med, h0, ncycles = res
            st.session_state["baseline_tok"] = tok
            st.success(f"Baseline ready. cycles={ncycles}, rr0_med={rr0_med:.6f}, murmur={h0:.6f}")

if st.session_state["baseline_tok"]:
    st.info("You can **download** your baseline token or paste an existing token below.")
    st.download_button("Download baseline token", data=st.session_state["baseline_tok"], file_name="baseline_token_v2_3.txt")
    tok_in = st.text_area("Paste an existing baseline token (optional)", value="", height=80, placeholder="Paste token here…")
    if tok_in.strip():
        st.session_state["baseline_tok"] = tok_in.strip()
        st.success("Baseline token replaced from pasted value.")

st.divider()
st.subheader("2) Weekly check-in (1 WAV) — full whitening + calibrated")
cfile = st.file_uploader("Check-in WAV", type=["wav"], key="checkin")
analyze = st.button("Analyze")

def analyze_once(tok, file):
    tokobj = unpack_token(tok)
    for key in ["T","mu_r","Vt_k","Vt_k_shape","vars_k","rr0_med","spec_mu","spec_sd","murmur"]:
        if key not in tokobj: return None
    x, sr = parse_wav_bytes(file.read())
    if x is None: return None
    cycles = segment_cycles(x, sr)
    if not cycles: return None

    T = unpack_b64(tokobj["T"])
    mu_r = unpack_b64(tokobj["mu_r"])
    Vt_k_flat = unpack_b64(tokobj["Vt_k"])
    k, L = tokobj["Vt_k_shape"]; Vt_k = Vt_k_flat.reshape(k, L)
    vars_k = unpack_b64(tokobj["vars_k"])
    rr0_med = float(tokobj["rr0_med"])
    spec_mu = unpack_b64(tokobj["spec_mu"])
    spec_sd = unpack_b64(tokobj["spec_sd"])
    h0 = float(tokobj["murmur"])

    rr_list = []; md_list = []
    for c in cycles:
        ca = align_to_template(c, T)
        coef = float(np.dot(ca, T)); proj = coef * T
        r = (ca - proj).astype(np.float32)
        num = float(np.sum((r)**2)); den = float(np.sum(ca**2) + 1e-12)
        rr_list.append(num/den)
        md = pca_mahalanobis(r, mu_r, Vt_k, vars_k)
        md_list.append(md)
    rr1_med = float(np.median(np.array(rr_list, dtype=np.float32)))
    md_med  = float(np.median(np.array(md_list, dtype=np.float32)))

    feat, _ = band_embed(x, sr)
    spec_w = spectral_whiten_distance(feat, spec_mu, spec_sd)

    h1 = float(murmur_ratio(x, sr))
    h_delta = abs(h1 - h0)

    rr_delta = max(0.0, rr1_med - rr0_med)
    rr_energy_sim = math.exp(-8.0 * rr_delta)
    mres_sim = math.exp(-1.5 * md_med)
    spec_sim = math.exp(-2.0 * spec_w)
    h_sim = math.exp(-8.0 * h_delta)

    sim, gate_residual, gate_murmur = combine_score(spec_sim, mres_sim, rr_energy_sim, h_sim, rr_delta, h_delta)
    calib = tokobj.get("calib", {"mean": None, "std": None, "n": 0})
    status = status_from_score(sim, calib=calib)

    return {
        "score": round(sim*100.0,1), "status": status,
        "rr0_med": float(f"{rr0_med:.6f}"), "rr1_med": float(f"{rr1_med:.6f}"), "rr_delta": float(f"{rr_delta:.6f}"),
        "md_med": float(f"{md_med:.6f}"), "spec_whiten_dist": float(f"{spec_w:.6f}"),
        "murmur0": float(f"{h0:.6f}"), "murmur1": float(f"{h1:.6f}"), "murmur_delta": float(f"{h_delta:.6f}"),
        "gates": {"residual": gate_residual, "murmur": gate_murmur},
        "app_version": APP_VERSION
    }

if analyze:
    tok = st.session_state.get("baseline_tok")
    if not tok:
        st.error("No baseline yet. Please build or paste a baseline token above.")
    elif not cfile:
        st.error("Please upload a check-in WAV.")
    else:
        res = analyze_once(tok, cfile)
        if not res:
            st.error("Analysis failed (no clean cycles or bad token). Try another recording (quiet room, same spot).")
        else:
            st.metric("Similarity score", f"{res['score']}")
            st.caption("PCA/Mahalanobis residual + residual-energy delta + spectral whitening + murmur delta (with caps)")
            st.text(f"GATES_APPLIED — residual={res['gates']['residual']}, murmur={res['gates']['murmur']}")
            with st.expander("Details"):
                st.write(f"Residual energy median — baseline: {res['rr0_med']} → this take: {res['rr1_med']} (Δ={res['rr_delta']})")
                st.write(f"PCA-Mahalanobis median (lower is more similar): {res['md_med']}")
                st.write(f"Spectral whitening distance (lower is more similar): {res['spec_whiten_dist']}")
                st.write(f"Murmur baseline: {res['murmur0']} → this take: {res['murmur1']} (Δ={res['murmur_delta']})")
            # Per-user calibration (last 7 scores)
            score01 = res['score']/100.0
            hist = st.session_state.get("calib_scores", [])
            hist = [score01] + hist
            hist = hist[:7]
            st.session_state["calib_scores"] = hist
            if len(hist) >= 5:
                mu = float(np.mean(hist)); sd = float(np.std(hist))
                tokobj = unpack_token(st.session_state["baseline_tok"])
                tokobj['calib'] = {"mean": mu, "std": sd, "n": len(hist), "app_version": APP_VERSION}
                new_tok = pack_token(tokobj)
                st.download_button("Download updated baseline token (with calibration)", data=new_tok, file_name="baseline_token_v2_3_calibrated.txt")

st.divider()
st.caption("© Bumblebeat — wellness feedback, not diagnosis.")
