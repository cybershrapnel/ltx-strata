# MEQUAVAMP → ltx-strata audio import (staging endpoint)

**Status (2027-01-01): WIRED + VERIFIED.** mequavamp's `aceTakeSendToLtx` carries the
staging block (path-mode call, checks `ok`, notes "audio loaded into the UI audio drive")
and mequavamp.exe is built with it. ltx-strata `/api/audio-import` live-verified:
path mode ✓, name+data b64 mode ✓ (latest-wins), non-audio extension refused with a
clean error ✓, `/api/status` carries `staged_audio` ✓, the UI poller loads it into the
audio drive. Nothing left to do on either side.

**For:** the mequavamp side (MEQUAVIS agent / owner).
**What changed on the ltx-strata side:** a new endpoint that hands a finished track
to the ltx-strata UI **without generating anything**. The user then configures
prompt / images / knobs in ltx-strata and presses Generate themselves.
The old immediate-generate path (`/api/generate`, CLI `--generate-full`) is
**unchanged and still works** — this is purely additive.

---

## 1. The new endpoint

```
POST http://127.0.0.1:8791/api/audio-import
Content-Type: text/plain (body is line-format, like every other ltx-strata endpoint)
```

Three accepted body forms (send ONE):

| form | body | when |
|---|---|---|
| **path (recommended)** | `path:<absolute audio file path>` | ltx-strata is on the SAME machine, or `ltxDeliverAudio` already returned a server-side path (remote uploads land in the server's `uploads\` — pass that path) |
| data | `name:<file.wav>` + newline + `data:<base64 bytes>` | you want a single self-contained call |
| JSON | `{"path":"C:\\...\\track.wav"}` | convenience; doubled backslashes are unescaped |

Accepted audio extensions: `.wav .mp3 .ogg .flac .m4a .aac .opus .wma` (anything
else is rejected with a plain error — no silent fallback).

**Success response (HTTP 200):**
```json
{"ok":true,"path":"C:\\Users\\shrap\\ltx-strata\\build\\uploads\\import_<tick>_<n>.wav","src":"<the path you sent>","ts":1234567,"url":"/uploads/import_<tick>_<n>.wav"}
```
**Failure response (HTTP 200):** `{"ok":false,"error":"<reason>"}`
(reasons: `file not found`, `not an audio file (...)`, `copy failed`, `nothing to import`).

Server behavior: copies the track into `build\uploads\import_*.wav`, records it as
*staged*, and returns. **It does NOT start a job.** Only the latest import is
staged (importing again replaces it).

## 2. What the ltx-strata UI does with it

The UI polls `/api/status` (4 s while idle, 800 ms while a job runs, plus instantly
on page load). `/api/status` now carries:

```json
"staged_audio":{"path":"...uploads\\import_....wav","src":"<original path>","ts":<tick>}
```

When a NEW `ts` appears, the UI loads the track into the **Audio / video drive
(A2V)** card (filename shown, button flips to "Remove") and toasts:
*"🎵 Audio imported from <name> — set your prompt/images/knobs and press Generate.
Nothing is rendering yet."* The user then configures and presses Generate — the
existing flow takes it from there (full music-video mode needs the audio drive
filled, which it now is).

## 3. The exact mequavamp change

File: `C:\Users\shrap\mequavamp\src\main.cpp`, function `aceTakeSendToLtx`
(~line 5411). Everything **above** the `// ====== ACTION ======` marker stays as-is
(probe + `ltxDeliverAudio` are unchanged and already handle local-vs-remote
transport). **Replace the marked ACTION block** — currently the
`/api/generate` POST (`std::string genBody = "audio:" + audioPath + "\nfull:1\n"; ...`)
— with:

```cpp
    // ============================== ACTION ==============================
    // STAGING: hand the delivered audio path to /api/audio-import — ltx-strata
    // loads it into its UI audio drive WITHOUT auto-running. The user then
    // configures prompt/images/knobs in ltx-strata and presses Generate there.
    // Works for local (file's own path) AND remote (ltxDeliverAudio already
    // uploaded it and returned a server-side path — the import copies it).
    std::string impBody = "path:" + audioPath + "\n";
    std::string resp;
    if (!ltxHttp(L"POST", L"/api/audio-import", impBody, resp, 20000)) {
        aceNote("LTX: audio-import request failed"); return;
    }
    mj::Ptr v; std::string e;
    if (mj::parse(resp, v, e) && v && v->isObj() && v->getB("ok", false)) {
        aceNote("-> ltx-strata: audio loaded into the UI audio drive — set prompt/images there and press Generate");
    } else {
        std::string err = (v && v->isObj()) ? v->getS("error") : resp;
        if (err.size() > 120) err = err.substr(0, 117) + "...";
        aceNote("ltx-strata: " + err);
    }
```

Notes for the implementer:
- `audioPath` from `ltxDeliverAudio` is exactly what to send: local → the track's
  own absolute path; remote → the server-side `uploads\up_*.wav` path the upload
  returned. One code path, no branching.
- The response check flips from `"started"` (generate) to `"ok"` (import).
- Do NOT call `/api/generate` afterwards — that was the whole point.
- The tooltip at ~line 5114 ("SEND TO LTX-STRATA: ... full music-video generation")
  should be reworded to e.g. *"hand this track to ltx-strata — it loads into the UI
  audio drive for you to configure; nothing renders until you press Generate there"*.
- Rebuild mequavamp after the change.

## 4. Test procedure (after the new ltx-strata server is live)

1. `curl -s -X POST http://127.0.0.1:8791/api/audio-import -d "path:J:\AceStep\outputs\<any>.wav"`
   → expect `{"ok":true,...}`.
2. `curl -s http://127.0.0.1:8791/api/status` → `staged_audio` non-null with your path.
3. Open the ltx-strata UI → within ~4 s the Audio drive shows the track + toast;
   NO job starts (`running:false` the whole time).
4. Error paths: nonexistent path → `file not found`; a `.txt` → `not an audio file`.

## 5. Rollout dependency

The endpoint ships in the ltx-strata server build that also contains the Klein
S5 chain entry. As of this writing the live `:8791` server is still the OLD build
(a 33-segment render was in flight); it gets swapped for the new exe the moment
that render finishes. Until then `/api/audio-import` returns 404 — mequavamp's
error path (`audio-import request failed` / non-ok JSON) covers it gracefully,
but don't be surprised by a 404 before the swap.