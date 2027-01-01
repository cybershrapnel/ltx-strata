# gate_te_gpu.py — S6-1 gate: GPU Qwen3-4B TE vs the CPU port vs the comfy golden.
#
# Three-way comparison on the GOLDEN tokens (build/goldens/fp32/token_ids.npy):
#   [GPU vs CPU-port]  isolates the new GPU code (expected: bf16-activation
#                      noise floor, corr >= 0.999)
#   [GPU vs GOLDEN]    the real reference (comfy fp32-compute embeddings)
#   [CPU vs GOLDEN]    sanity — should reproduce the S2 pass (corr ~1.0)
#
# Verdict: PASS iff per-tap corr >= 0.999 for BOTH GPU-vs-CPU and GPU-vs-GOLDEN.
import numpy as np
import subprocess, sys, os, time

EXE = r"C:\Users\shrap\ltx-strata\build\ltx-strata.exe"
ST = r"J:\ComfyUI-Dekstop\ComfyUI\ComfyUI\models\text_encoders\qwen_3_4b.safetensors"
GOLD_DIR = r"C:\Users\shrap\ltx-strata\build\goldens\fp32"
SCR = r"C:\Users\shrap\AppData\Local\hermes\profiles\helper\cache\scratch"
TOK = os.path.join(SCR, "golden_tokens.bin")
GPU = os.path.join(SCR, "te_gpu_emb.bin")
CPU = os.path.join(SCR, "te_cpu_emb.bin")

import json
with open(os.path.join(GOLD_DIR, "meta.json")) as f:
    meta = json.load(f)
tok = np.array(meta["token_ids"], dtype=np.int64).reshape(-1)
tok.tofile(TOK)
T = int(tok.size)
print(f"tokens: T={T} (from meta.json, n_tokens={meta.get('n_tokens')})")


def run(force_cpu, out):
    env = dict(os.environ)
    if force_cpu:
        env["FLUX2_TE_FORCE_CPU"] = "1"
    t0 = time.time()
    r = subprocess.run([EXE, "--flux2-te", ST, TOK, out],
                       capture_output=True, text=True, env=env)
    tail = (r.stdout or "").strip().splitlines()
    print("  " + (tail[-1] if tail else "(no stdout)"))
    if r.stderr and r.stderr.strip():
        print("  stderr: " + r.stderr.strip()[-200:])
    print(f"  rc={r.returncode} wall={time.time() - t0:.1f}s")
    return r.returncode == 0


print("[run] GPU path:")
ok_gpu = run(False, GPU)
print("[run] CPU path (A/B reference):")
ok_cpu = run(True, CPU)
if not (ok_gpu and ok_cpu):
    print("RUN FAIL")
    sys.exit(1)

g = np.fromfile(GPU, dtype=np.float32)
c = np.fromfile(CPU, dtype=np.float32)
gold = np.fromfile(os.path.join(GOLD_DIR, "embeddings.bin"), dtype=np.float32)
print(f"sizes: gpu={g.size} cpu={c.size} golden={gold.size} expect={T * 7680}")
if not (g.size == c.size == gold.size == T * 7680):
    print("SIZE FAIL")
    sys.exit(1)


def stats(a, b, la, lb):
    # RAVEL FIRST: np.corrcoef on 2-D arrays computes a ROW-PAIRWISE matrix
    # (the first gate run compared only token 0 -> bogus corr 0.07).
    a = np.asarray(a).ravel().astype(np.float64)
    b = np.asarray(b).ravel().astype(np.float64)
    corr = float(np.corrcoef(a, b)[0, 1])
    mean_rel = float(np.mean(np.abs(a - b) / np.maximum(np.abs(b), 1e-3)))
    max_abs = float(np.max(np.abs(a - b)))
    print(f"  {la} vs {lb}: corr={corr:.8f} mean_rel={mean_rel:.3e} max_abs={max_abs:.3e}")
    return corr


g3 = g.reshape(T, 3, 2560)
c3 = c.reshape(T, 3, 2560)
gold3 = gold.reshape(T, 3, 2560)
real = tok != 151643   # real-token rows are what the chain actually consumes;
                       # pad-row bf16 noise (~0.993+) is far below the DiT floor

print("[GPU vs CPU-port]  (bf16-activation noise floor expected)")
cors = [stats(g3[:, s, :], c3[:, s, :], f"gpu tap{s}", f"cpu tap{s}") for s in range(3)]
stats(g, c, "gpu all", "cpu all")
for s in range(3):
    stats(g3[real, s, :], c3[real, s, :], f"gpu tap{s} REAL-rows", f"cpu tap{s} REAL-rows")

print("[GPU vs comfy GOLDEN]  (the real reference)")
gcors = [stats(g3[:, s, :], gold3[:, s, :], f"gpu tap{s}", "golden") for s in range(3)]
stats(g, gold, "gpu all", "golden all")
for s in range(3):
    stats(g3[real, s, :], gold3[real, s, :], f"gpu tap{s} REAL-rows", "golden REAL-rows")

print("[CPU vs comfy GOLDEN]  (sanity — reproduces the S2 pass)")
stats(c, gold, "cpu all", "golden all")

PASS = min(cors) >= 0.999 and min(gcors) >= 0.999
print("VERDICT:", "PASS" if PASS else "FAIL",
      "(per-tap corr >= 0.999 for GPU-vs-CPU AND GPU-vs-GOLDEN)")
sys.exit(0 if PASS else 1)