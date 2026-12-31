#!/usr/bin/env python
"""klein_gen.py — FLUX.2 Klein image generation backend for ltx-strata.

Generates an image with FLUX.2 Klein 4B via a (locally managed) headless
ComfyUI server using the exact workflow the C++ port targets:
  UNETLoader flux-2-klein-4b fp8_e4m3fn / CLIPLoader qwen_3_4b flux2 cpu /
  VAELoader flux2-vae / CFGGuider cfg=1.0 / RandomNoise / KSamplerSelect euler /
  Flux2Scheduler / EmptyFlux2LatentImage / SamplerCustomAdvanced / VAEDecode / SaveImage.

The engine/server calls this tool for the "Klein premake" image-source option;
when the native C++ Klein port lands, this backend can be swapped without
changing the option plumbing.

Usage:
  python klein_gen.py --prompt "..." [--seed N] [--steps 4] [--width 1024] [--height 1024]
                      [--out-dir DIR] [--comfy-dir DIR] [--python EXE] [--port N] [--no-launch]

Prints a single JSON line on success:
  {"image": "<abs path>", "seed": N, "steps": S, "size": [W, H], "server": "reused|started"}
Exits nonzero with a JSON error line on failure.
"""
import argparse, base64, json, os, random, shutil, subprocess, sys, time, urllib.request, urllib.error

DEFAULT_COMFY = r"J:\ComfyUI-Dekstop\ComfyUI\ComfyUI"
DEFAULT_PORT = 8190

WORKFLOW = {
    "1":  {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-4b.safetensors", "weight_dtype": "fp8_e4m3fn"}},
    "2":  {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "flux2", "device": "cpu"}},
    "3":  {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
    "4":  {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
    "5":  {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
    "6":  {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "cfg": 1.0}},
    "7":  {"class_type": "RandomNoise", "inputs": {"noise_seed": 42}},
    "8":  {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
    "9":  {"class_type": "Flux2Scheduler", "inputs": {"steps": 4, "width": 1024, "height": 1024}},
    "10": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
    "11": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["7", 0], "guider": ["6", 0], "sampler": ["8", 0], "sigmas": ["9", 0], "latent_image": ["10", 0]}},
    "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
    "13": {"class_type": "SaveImage", "inputs": {"filename_prefix": "Flux2-Klein-4B", "images": ["12", 0]}},
}


def fail(msg):
    print(json.dumps({"error": msg}))
    sys.exit(1)


def http_json(url, timeout=10, data=None):
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def server_up(port):
    try:
        http_json(f"http://127.0.0.1:{port}/system_stats", timeout=3)
        return True
    except Exception:
        return False


def wait_up(port, proc, timeout_s=120):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            fail(f"ComfyUI process exited early (code {proc.returncode})")
        if server_up(port):
            return True
        time.sleep(2)
    fail("ComfyUI did not come up in time")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-b64", default=None, help="base64 prompt (server path; avoids shell escaping)")
    ap.add_argument("--seed", type=int, default=0, help="0 = random")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--comfy-dir", default=DEFAULT_COMFY)
    ap.add_argument("--python", default=None)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--no-launch", action="store_true", help="fail instead of starting ComfyUI")
    ap.add_argument("--negative", default="")
    a = ap.parse_args()

    if a.prompt_b64:
        a.prompt = base64.b64decode(a.prompt_b64).decode("utf-8")
    if not a.prompt:
        fail("no --prompt or --prompt-b64 given")

    seed = a.seed if a.seed > 0 else random.randint(1, 2**31 - 1)
    comfy = a.comfy_dir
    pyexe = a.python or os.path.join(comfy, ".venv", "Scripts", "python.exe")
    out_dir = a.out_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "output", "klein_images")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # --- server: reuse or start headless ---
    server_state = "reused"
    proc = None
    if server_up(a.port):
        pass
    elif a.no_launch:
        fail(f"ComfyUI not reachable on :{a.port} and --no-launch set")
    else:
        if not os.path.exists(os.path.join(comfy, "main.py")):
            fail(f"ComfyUI not found at {comfy}")
        if not os.path.exists(pyexe):
            fail(f"ComfyUI venv python not found at {pyexe}")
        proc = subprocess.Popen(
            [pyexe, "main.py", "--port", str(a.port), "--listen", "127.0.0.1", "--disable-all-custom-nodes"],
            cwd=comfy,
            creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS) if os.name == "nt" else 0,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        server_state = "started"
        wait_up(a.port, proc)

    # --- workflow ---
    wf = json.loads(json.dumps(WORKFLOW))
    wf["4"]["inputs"]["text"] = a.prompt
    wf["5"]["inputs"]["text"] = a.negative
    wf["7"]["inputs"]["noise_seed"] = seed
    wf["9"]["inputs"]["steps"] = a.steps
    wf["9"]["inputs"]["width"] = a.width
    wf["9"]["inputs"]["height"] = a.height
    wf["10"]["inputs"]["width"] = a.width
    wf["10"]["inputs"]["height"] = a.height

    try:
        resp = http_json(f"http://127.0.0.1:{a.port}/prompt", timeout=30,
                         data=json.dumps({"prompt": wf, "client_id": "ltx-strata-klein"}).encode())
    except urllib.error.HTTPError as e:
        fail(f"prompt rejected: {e.code} {e.read()[:400].decode(errors='replace')}")
    pid = resp.get("prompt_id")
    if not pid:
        fail(f"no prompt_id in response: {resp}")

    # --- wait + collect ---
    img_src = None
    t0 = time.time()
    while time.time() - t0 < 600:
        time.sleep(3)
        try:
            h = http_json(f"http://127.0.0.1:{a.port}/history/{pid}", timeout=15)
        except Exception:
            continue
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                fail(f"ComfyUI render error: {json.dumps(st)[:400]}")
            for out in h[pid].get("outputs", {}).values():
                for im in out.get("images", []) or []:
                    img_src = os.path.join(comfy, "output", im.get("subfolder", ""), im["filename"])
            break
    if img_src is None or not os.path.exists(img_src):
        fail(f"render finished but no image found (looked in {comfy}/output)")

    dest = os.path.join(out_dir, f"klein_{seed}.png")
    shutil.copyfile(img_src, dest)
    print(json.dumps({"image": dest, "seed": seed, "steps": a.steps,
                      "size": [a.width, a.height], "server": server_state}))


if __name__ == "__main__":
    main()