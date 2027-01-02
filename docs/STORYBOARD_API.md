# Storyboard API — agentic music-video orchestration

The 🎬 Storyboard card (web UI) is a thin layer over this HTTP API. Every step is
agent-drivable — an agent (mequavamp / MEQUAVIS / any script) can take a song from
"staged audio" to "finished music video" without a human touching the UI.

Base URL: `http://127.0.0.1:8791` (or the instance's port). Bodies are
`key:value` lines (LF-separated); images/audio arrive as base64 `data:` lines or
server-side `path:` lines. JSON responses.

## Endpoints

| Endpoint | Body / query | Does |
|---|---|---|
| `POST /api/audio-import` | `path:<abs>` or `name:<n>`+`data:<b64>` | Stage a song (mequavamp's send lands here). Ext: wav/mp3/ogg/flac/m4a/aac/opus/wma. |
| `POST /api/storyboard/auto` | `audio:<path>` (empty = staged), `mode:seg:<s>\|even:<N>\|time:<total>`, `chunk:<s>` (time-mode chunk length, default 5), `continuity:first\|chain\|reuse`, `prompt:<text>`, `gen:auto\|none`, `render:1`, `concat:1` | **One-shot agentic pipeline**: split → Klein-generate what the mode needs (reuse→global start image, chain→chunk 1 first, per-chunk→every chunk's first) → render every chunk → concat (with the full song for music videos; **video-only for `time:` long videos**). Async; progress in the `auto` field of `GET /api/storyboard`; `/api/storyboard/stop` cancels. |
| `POST /api/storyboard/split` | `audio:<path>` (empty = staged), `mode:seg:<s>\|even:<N>\|time:<total>`, `chunk:<s>`, `prompt:<text>`, `continuity:first\|chain\|reuse` | Split into chunks. `seg:`/`even:` slice a song (engine `--split-audio`); **`time:<total>` = LONG VIDEO: no song, chunked by TIME (server writes the manifest directly — no ffmpeg), video-only final**. Returns `{ok, run, total, chunks:[{i,sec,wav}]}` (wav empty for time mode). |
| `GET /api/storyboard?run=<run>` | — | Full session state: per-chunk `status` (pending/rendering/done/failed/cancelled), `video`, slot files (`first/middle/last/chain_first/lastframe`), `prompt`, `seed`, `error`, plus `continuity`, `reuse_first`, `auto` (pipeline progress). No `run` = latest session. |
| `POST /api/storyboard/frame` | `run`, `chunk:<i>\|root`, `slot:first\|middle\|last`, `action:set\|clear`, `path:<p>` or `name`+`data:<b64>` | Fill/clear one picture slot (upload). `chunk:root` = the shared start image of reuse mode. |
| `POST /api/storyboard/genframe` | `run`, `chunk:<i>\|root`, `slot`, `prompt` (empty = chunk/global prompt) | Generate that slot's image with FLUX.2 Klein **native** backend (4 steps, random seed, `--no-cpu-fallback`: a busy GPU is a clean error, never a CPU burn). Non-square sizes generate the covering square and center-crop (the VAE latents are square). ~30 s, synchronous. |
| `POST /api/storyboard/chunk` | `run`, `chunk`, `prompt`, `seed`, `source` (all optional — only sent keys are written) | Per-chunk prompt override / pinned seed / **first-frame source**: `default` (mode default), `own` (the chunk's own images only), `prev` (extend from the previous chunk's last frame), or `<index>` (extend from that chunk's last frame). |
| `POST /api/storyboard/genall` | `run`, `slots:first\|middle\|last\|all` | **Image-first**: Klein-generate the chosen slot(s) for EVERY chunk before any video — review base images in all slots, then render. Progress in the `genall` field of `GET /api/storyboard`; `/api/storyboard/stop` cancels. |
| `POST /api/storyboard/import-video` | `run`, `video:<path>` or `name`+`data:<b64>` | **Load a finished video back in**: split along the run's chunk timeline (frame-exact, video-only, 24 fps, engine encoder settings), install each piece as `chunks/<i>/video.mp4` (status done). Then re-render any single chunk you didn't like and concat again — the edit loop. Short source = plain error. |
| `POST /api/storyboard/render` | `run`, `chunk:<i>\|all`, `continuity` (optional), `steps`, `seed` | Render chunks (background thread, sequential). Per-chunk argv mirrors the swarm worker builder exactly (pins from slots, chain pin, `--audio` slice). Poll `GET /api/storyboard` for live status. |
| `POST /api/storyboard/stop` | — | Cooperative stop: kills the running engine child, remaining chunks → cancelled. |
| `POST /api/storyboard/chainframe` | `run`, `chunk`, `apply:1` | Extract chunk's last frame (`--last-frame`); `apply:1` makes it the NEXT chunk's `chain_first` pin. |
| `POST /api/storyboard/concat` | `run` | ALL chunks must be rendered (else a plain error listing the missing ones). Writes `swarm_mv_final.txt` + runs engine `--mv-concat` → `video.mp4` + `video_orig_audio.mp4` (the ENTIRE source audio in ONE continuous overlay — frame-perfect, zero drift). |
| `GET /api/sbfile?run=<run>&f=<i>/<file>` | — | Serve a chunk picture/video (`3/first.png`, `3/video.mp4`). |
| `GET /api/video?run=<run>[&v=orig]` | — | Serve the final `video.mp4` / `video_orig_audio.mp4`. |

## Canonical agent flow

**One-shot (the agentic path):** stage the song, then a single call does everything:

```
POST /api/storyboard/auto
audio:            (empty = staged)
mode:seg:5        (chunk length in seconds — the UI's Output duration equivalent)
continuity:first  (or chain / reuse)
prompt:<what the video shows>
```

Then poll `GET /api/storyboard` → the `auto` field walks
`split → gen … → render → DONE`. Stop anytime with `/api/storyboard/stop`.
(The UI's 🤖 **Autopilot** button is this same call; ✨ **Images** is `genall`.)

Run folders say what they are: `output\<ts>_v25_chain_seg5s\` — variant (2.3/2.5),
continuity mode (storyboard/chain/reuse), chunk length. Each run also carries
`storyboard\RUN_INFO.txt` (mode, prompt, song, which finals are which).

Per-chunk control (any mode): each chunk's **first from** dropdown — mode default,
`own` images, `prev` (extend from the previous chunk), or extend from ANY other
chunk's last frame. Redo a single chunk without touching the others: re-render it
(`render` with `chunk:<i>`) and `concat` again.

**Step-by-step (the manual/agent-hybrid path):**

1. `POST /api/audio-import` (or the user stages from mequavamp — same endpoint).
2. `POST /api/storyboard/split` with a mode + a storyboard prompt (+ continuity).
3. Per chunk, per slot: `genframe` (Klein, prompt-driven) or `frame` (upload).
   Review each image; `frame action:clear` + regenerate as needed.
4. `render` chunk by chunk (or `all`); poll `GET /api/storyboard` until each chunk
   is `done`. Re-render any chunk independently (pins/seed/prompt are per chunk).
5. Continuity — three modes, each with its own slot layout:
   - `first` (per-chunk / storyboard) — every chunk shows FIRST/MIDDLE/LAST,
     all settable or generatable; each chunk uses its own pins.
   - `chain` — every chunk shows its FIRST slot; after chunk *i* renders, its
     last frame becomes chunk *i+1*'s first pin automatically (manual variant:
     `chainframe apply:1`). Uploading/generating a chunk's own first overrides
     the chain for that chunk (own pin wins).
   - `reuse` — ONE global start image (`chunk:root`) feeds every chunk's first
     frame; a chunk's own first pin overrides it for that chunk.
6. `concat` → watch `/api/video?run=…` (generated audio) and
   `/api/video?run=…&v=orig` (the full original song, continuous).

## State layout (file-based, survives restarts)

```
output\<run>\storyboard\
  audio.txt mode.txt prompt.txt continuity.txt total.txt
  chunks\chunks.txt            "<i>\t<sec>\t<wav>" per line
  chunks\<i>\wav (slice) video.mp4 status.txt error.txt
           prompt.txt seed.txt used_seed.txt render_prompt.txt
           first|middle|last|chain_first|lastframe .png/.jpg/.bmp/.webp
output\<run>\video.mp4 + video_orig_audio.mp4   (after concat)
```

## Notes

- Concat refuses to run with missing chunks — a music video is only
  frame-perfect when every chunk is present (skipping one desyncs the
  whole timeline against the audio overlay).
- `genframe` always uses the native C++ Klein chain with `--no-cpu-fallback`
  (owner rule: no silent CPU burns). The Klein *premake* field in the Reference
  card also defaults to native now (`klein_backend` config, `comfy` still
  selectable).
- Render is local + sequential (one engine child at a time, `g_sb_busy`).
  Swarm-parallel chunk rendering is a future extension of the same protocol.
- Klein images: the VAE decodes square latents only, so non-square requests
  (e.g. 768×432) generate the covering square (768×768) and center-crop to the
  target. Square sizes are byte-identical to the golden outputs.