# gate_vae.py — S4 gate: C++ flux2-vae decode vs oracle goldens.
# Runs ltx-strata.exe --flux2-vae on final_latent.bin, compares:
#   (a) raw out [3,H,W] NCHW  vs vae_oracle/raw_firststage.bin [1,3,H,W]  (fp16 golden -> corr)
#   (b) (clamp(raw,-1,1)+1)/2 NCHW->NHWC vs image_tensor.bin [0,1] NHWC   (the real golden)
# Verdict: corr-based (golden is fp16-compute; fp32 C++ has an fp16 noise floor).
import subprocess, numpy as np, os, sys, hashlib

SCR = r"C:\Users\shrap\AppData\Local\hermes\profiles\helper\cache\scratch"
GOLD = os.path.join(SCR, "klein_goldens_fp32")
VAE_ORACLE = os.path.join(SCR, "vae_oracle")
EXE = r"C:\Users\shrap\ltx-strata\build\ltx-strata.exe"
ST = r"J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\models\vae\flux2-vae.safetensors"
LATENT = os.path.join(GOLD, "final_latent.bin")
OUTDIR = os.path.join(SCR, "vae_gate")
os.makedirs(OUTDIR, exist_ok=True)
OUT = os.path.join(OUTDIR, "cpp_out.bin")

def corr(a, b):
    a = a.reshape(-1).astype(np.float64); b = b.reshape(-1).astype(np.float64)
    if a.size != b.size:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])

def stats(name, a, b):
    d = np.abs(a.reshape(-1).astype(np.float64) - b.reshape(-1).astype(np.float64))
    print(f"  {name}: corr={corr(a,b):.8f} max_abs={d.max():.4e} mean_abs={d.mean():.4e} "
          f"a_std={a.reshape(-1).std():.4f} b_std={b.reshape(-1).std():.4f}", flush=True)
    return corr(a, b)

print("[1] run C++ VAE decode...", flush=True)
if os.path.exists(OUT) and '--force' not in sys.argv:
    print(f"  reuse existing {OUT} (pass --force to re-decode)", flush=True)
else:
    r = subprocess.run([EXE, "--flux2-vae", ST, LATENT, OUT], capture_output=True, text=True)
    print(r.stdout.strip(), flush=True)
    if r.returncode != 0:
        print("C++ FAILED:", r.stderr.strip()[-500:], flush=True); sys.exit(1)

cpp = np.fromfile(OUT, dtype=np.float32)   # [3, H, W] NCHW
print(f"  cpp out n={cpp.size} min={cpp.min():.4f} max={cpp.max():.4f}", flush=True)
H = W = int(round((cpp.size / 3) ** 0.5))
print(f"  inferred {H}x{W}", flush=True)

print("[2] vs raw_firststage.bin (golden raw NCHW)...", flush=True)
raw_g = np.fromfile(os.path.join(VAE_ORACLE, "raw_firststage.bin"), dtype=np.float32)  # [1,3,H,W]
c_raw = stats("raw", cpp, raw_g)

print("[3] vs image_tensor.bin (golden [0,1] NHWC, after clamp+scale+transpose)...", flush=True)
conv = ((np.clip(cpp, -1, 1) + 1) / 2).reshape(3, H, W)   # [3,H,W]
conv_nhwc = conv.transpose(1, 2, 0).reshape(-1)      # [H,W,3]
golden_img = np.fromfile(os.path.join(GOLD, "image_tensor.bin"), dtype=np.float32)  # [1,H,W,3]
c_img = stats("image", conv_nhwc, golden_img)

# also dump the converted NHWC for vision check
conv_nhwc.reshape(H, W, 3).astype(np.float32).tofile(os.path.join(OUTDIR, "cpp_image_nhwc.bin"))

TOL = 0.99
ok = (c_raw == c_raw) and (c_img == c_img) and c_raw >= TOL and c_img >= TOL
print(f"VERDICT ({'PASS' if ok else 'FAIL'}: raw corr>={TOL} AND image corr>={TOL})", flush=True)
print("NOTE: golden is fp16-compute; fp32 C++ noise floor ~ corr 0.999+. Structural bugs -> corr <= 0.5.", flush=True)
sys.exit(0 if ok else 1)