# gate_dit_gpu.py — S6-2 gate: GPU DiT vs the comfy goldens (1024^2, 4 steps).
#
# Two measurements, one verdict:
#   1. TEACHER-FORCED (the verdict, S3's methodology): each step's euler input
#      is reconstructed from the GOLDEN chain (golden vpreds); the GPU forward
#      runs per step; vpred corr vs golden. Isolates forward fidelity.
#   2. FREE-RUN chain (informational): the GPU chain runs end-to-end with its
#      own vpreds; final latent vs golden. bf16-activation chains are different
#      REALIZATIONS of the same ODE — euler amplifies small forward differences
#      (~5x/step here, dominated by the last -0.767 sigma step), so free-run
#      corr is sensitivity info, not a forward defect. The CPU f32 port scores
#      0.9998 free-run; the GPU bf16 chain scores ~0.992 while matching the
#      CPU port's teacher-forced numbers step-for-step.
#
# Verdict: PASS iff teacher-forced per-step corr >= 0.99 everywhere.
import numpy as np
import subprocess, os, sys, time

EXE = r"C:\Users\shrap\ltx-strata\build\ltx-strata.exe"
ST = r"J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\models\diffusion_models\flux-2-klein-4b.safetensors"
GOLD = r"C:\Users\shrap\ltx-strata\build\goldens\fp32"
WORK = r"C:\Users\shrap\AppData\Local\hermes\profiles\helper\cache\scratch\dit_gpu_work"
os.makedirs(WORK, exist_ok=True)

sig = np.fromfile(os.path.join(GOLD, "sigmas.bin"), dtype=np.float64)
noise = np.fromfile(os.path.join(GOLD, "noise.bin"), dtype=np.float32)
N = noise.size // 128
W = 64
print(f"sigmas={sig.tolist()}  N={N}  (expect 5 sigmas, N=4096)")
assert N == 64 * 64, f"unexpected N {N}"


def v2l(v):
    # vpred [N,128] token-major -> latent [128*HW] channel-first: lat[c*HW+n] = vp[n*128+c]
    return v.reshape(N, 128).T.reshape(-1)


def corr_of(a, b):
    a = np.asarray(a).ravel().astype(np.float64)
    b = np.asarray(b).ravel().astype(np.float64)
    return float(np.corrcoef(a, b)[0, 1])


def run_step(x_f32, sigma, tag):
    inp = os.path.join(WORK, f"{tag}_x.bin")
    outp = os.path.join(WORK, f"{tag}_vp.bin")
    x_f32.astype(np.float32).tofile(inp)
    t0 = time.time()
    r = subprocess.run([EXE, "--flux2-dit", ST, inp, os.path.join(GOLD, "embeddings.bin"),
                        repr(float(sigma)), outp, str(W)], capture_output=True, text=True)
    if r.returncode != 0:
        print("RUN FAIL", (r.stdout or "")[-300:], (r.stderr or "")[-300:])
        sys.exit(1)
    return np.fromfile(outp, dtype=np.float32), time.time() - t0


# ---- 1. teacher-forced (the verdict) ----
print("\n[teacher-forced: golden-chain inputs, GPU forward per step]")
x = noise.astype(np.float64)
cors = []
for i in range(4):
    vp, wall = run_step(x, sig[i], f"tf{i}")
    vg = np.fromfile(os.path.join(GOLD, f"step{i}_vpred.bin"), dtype=np.float32)
    c = corr_of(vp, vg)
    cors.append(c)
    print(f"  step{i}: sigma={sig[i]:.6f} corr={c:.8f} wall={wall:.1f}s")
    x = x + (sig[i + 1] - sig[i]) * v2l(vg.astype(np.float64))   # advance the GOLDEN chain

# ---- 2. free-run chain (informational) ----
print("\n[free-run chain: GPU vpreds feed the euler update]")
x = noise.astype(np.float64)
for i in range(4):
    vp, wall = run_step(x, sig[i], f"fr{i}")
    x = x + (sig[i + 1] - sig[i]) * v2l(vp.astype(np.float64))
final = np.fromfile(os.path.join(GOLD, "final_latent.bin"), dtype=np.float32)
fc = corr_of(x.astype(np.float32), final)
print(f"  final latent vs golden: corr={fc:.8f} (informational)")

PASS = all(c >= 0.99 for c in cors)
print("\nVERDICT:", "PASS" if PASS else "FAIL",
      f"(teacher-forced per-step corr {['%.6f' % c for c in cors]}; need >= 0.99)")
sys.exit(0 if PASS else 1)