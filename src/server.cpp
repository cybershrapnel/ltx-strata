// server.cpp — ltx-strata dual-app: embedded HTTP server, web GUI, job runner,
// and CLI client. Spawns the engine's own CLI modes as child processes and
// streams their stdout to the browser. No engine code is refactored.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>
#include <thread>
#include <fstream>
#include <chrono>
#include <random>
#include <filesystem>
#include <ctime>
#include <cstdlib>
#include <mutex>
#include <atomic>
#include <string>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include "server.hpp"

#pragma comment(lib, "ws2_32.lib")
#pragma comment(lib, "shell32.lib")

namespace {

const int    DEFAULT_PORT   = 8791;
const size_t OUTPUT_CAP     = 1u << 20;   // keep last ~1MB of child output

// ------------------------------------------------------------------ job state
struct Job {
    std::mutex    mtx;
    int           id        = 0;
    bool          running   = false;
    bool          gating    = false;    // waiting on the mequavamp orchestrator gate
    bool          abort_gate= false;    // stop requested while gating
    std::string   gate_msg;
    int           exit_code = -1;
    std::string   cmdline;
    std::string   output;
    HANDLE        process   = nullptr;
};
Job g_job;

// Optional web-server lifecycle (driven by the native GUI checkbox).
std::atomic<bool> g_web_running{ false };
std::mutex        g_web_mtx;
SOCKET            g_listen_sock = INVALID_SOCKET;

// ------------------------------------------------------------------- utilities
std::string jesc(const std::string& s) {
    std::string o; o.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
                else o += (char)c;
        }
    }
    return o;
}

// Quote one argument per the MSVC command-line rules (handles spaces).
std::string quote_win(const std::string& s) {
    // An EMPTY argument must survive as a quoted empty token (""), otherwise the
    // command line has a bare gap the CRT argv parser skips and positional args
    // (lora/seed/dur) shift left — the 2.5 variant (no LoRA) hit exactly this.
    if (s.empty()) return "\"\"";
    bool need = false;
    for (char c : s) if (c == ' ' || c == '\t' || c == '"') { need = true; break; }
    if (!need) return s;
    std::string o = "\"";
    int bs = 0;
    for (char c : s) {
        if (c == '\\') { bs++; o += c; continue; }
        if (c == '"')  { o.append(bs * 2, '\\'); o += "\\\""; bs = 0; continue; }
        o.append(bs, '\\'); bs = 0; o += c;
    }
    o.append(bs * 2, '\\');
    o += "\"";
    return o;
}

std::string exe_dir() {
    char buf[MAX_PATH] = {0};
    GetModuleFileNameA(nullptr, buf, MAX_PATH);
    std::string p(buf);
    size_t sl = p.find_last_of("\\/");
    return sl == std::string::npos ? std::string(".") : p.substr(0, sl);
}
std::string exe_path() {
    char buf[MAX_PATH] = {0};
    GetModuleFileNameA(nullptr, buf, MAX_PATH);
    return std::string(buf);
}

std::vector<std::string> split_lines(const std::string& body) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i <= body.size()) {
        size_t nl = body.find('\n', i);
        std::string line = (nl == std::string::npos) ? body.substr(i) : body.substr(i, nl - i);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) out.push_back(line);
        if (nl == std::string::npos) break;
        i = nl + 1;
    }
    return out;
}

// Forward declarations — the cfg helpers and the orchestrator client are defined
// after the job runner (they need the ini/write_bytes utilities), but start_job
// needs these.
std::string cfg_get(const std::string& key, const std::string& dflt);
bool orch_gate(std::string& log, bool force, bool& held, int timeout_s = 600, int lock_timeout_s = 1800);
void orch_release(std::string& log);
// Swarm client entry points (defined with the swarm block below do_runs()).
std::string swarm_submit_clip(const std::string& prompt, const std::string& negative,
                              const std::string& dur, const std::string& seed,
                              const std::vector<std::string>& imgs,
                              const std::string& video, const std::string& audio,
                              const std::string& steps, const std::string& refine,
                              const std::string& qblock, const std::string& tilew,
                              const std::string& chunk, const std::string& carry,
                              const std::string& res, const std::string& variant, std::string& err,
                              bool mv_trim = false);
void swarm_poll_thread(std::string job_id, std::string run_dir);
void swarm_mv_poll_thread(std::string run_dir, std::vector<std::pair<int, std::string>> jobs, std::string audio_path);
bool swarm_hosting();
bool swarm_url_parts(std::string& host, int& port);
std::string swarm_cancel(const std::string& query);
struct ExecResult { int rc = -1; std::string out; };
ExecResult capture_run(const std::string& cmdline, int timeout_ms, HANDLE* proc_sink);
std::string http_req_to(const std::string& host, int port, const std::string& method,
                        const std::string& path, const std::string& body, int recv_timeout_ms);
extern std::atomic<bool> g_swarm_rendering;   // true while a swarm worker job owns the GPU
extern HANDLE g_swarm_engine_proc;            // the worker's engine handle (stop kills it)
extern std::mutex g_swarm_eng_mtx;
void gpu_refresh();
void gpu_release();
void gpu_publish(const std::string& state, int depth, bool wants_gpu);
bool gpu_acquire(std::string& log, int timeout_s, bool watch_stop);

// ------------------------------------------------------------------ job runner
bool start_job(const std::vector<std::string>& args) {
    if (args.empty()) return false;
    std::lock_guard<std::mutex> lk(g_job.mtx);
    if (g_job.running) return false;
    if (g_swarm_rendering) return false;   // a swarm worker job owns the GPU right now

    std::string cmd = quote_win(exe_path());
    std::string joined;
    for (auto& a : args) { cmd += " "; cmd += quote_win(a); joined += (joined.empty() ? "" : " ") + a; }

    g_job.id++;
    g_job.running    = true;
    g_job.gating     = false;
    g_job.abort_gate = false;
    g_job.gate_msg.clear();
    g_job.exit_code  = -1;
    g_job.output.clear();
    g_job.cmdline    = joined;
    g_job.process    = nullptr;
    const int  jid   = g_job.id;
    const bool share = cfg_get("share_gpu", "0") == "1";

    // Launch runs on this thread so the optional orchestrator gate (seconds to
    // minutes) never blocks the HTTP handler; job-state writes check jid so an
    // aborted/superseded gate can't touch a later job.
    std::thread([cmd, jid, share]() {
        auto set_out = [jid](const std::string& s) {
            std::lock_guard<std::mutex> l2(g_job.mtx);
            if (g_job.id == jid) g_job.output += s;
        };
        bool held = false;
        if (share) {
            {
                std::lock_guard<std::mutex> l2(g_job.mtx);
                if (g_job.id != jid) return;
                g_job.gating   = true;
                g_job.gate_msg = "Waiting for GPU…";
            }
            std::string gate_log;
            const bool ok = orch_gate(gate_log, false, held);
            set_out(gate_log);
            {
                std::lock_guard<std::mutex> l2(g_job.mtx);
                if (g_job.id != jid) return;
                g_job.gating   = false;
                g_job.gate_msg.clear();
                if (g_job.abort_gate || !ok) {
                    g_job.running   = false;
                    g_job.exit_code = g_job.abort_gate ? 1 : 2;
                }
            }
            if (!ok) {
                if (held) { std::string r; orch_release(r); set_out(r); }
                return;
            }
            // Keep the GPU lock alive while we render (video runs outlast the 240 s
            // TTL). Self-terminating: when the job ends, release + republish idle.
            std::thread([jid]() {
                while (true) {
                    Sleep(30000);
                    bool alive;
                    { std::lock_guard<std::mutex> l2(g_job.mtx); alive = (g_job.id == jid) && g_job.running; }
                    if (!alive) break;
                    gpu_refresh();
                }
                gpu_release();
                gpu_publish("idle", 0, false);
            }).detach();
        }

        // ---- launch the engine (unchanged body, now after the optional gate) ----
        std::vector<char> cmdv(cmd.begin(), cmd.end());
        cmdv.push_back('\0');

        SECURITY_ATTRIBUTES sa{ sizeof(sa), nullptr, TRUE };
        HANDLE rdp = nullptr, wdp = nullptr;
        if (!CreatePipe(&rdp, &wdp, &sa, 0)) {
            std::lock_guard<std::mutex> l2(g_job.mtx);
            if (g_job.id == jid) { g_job.running = false; g_job.exit_code = -1; }
            return;
        }
        SetHandleInformation(wdp, HANDLE_FLAG_INHERIT, 0); // writer NOT inherited by grandchild? keep inherit for child
        SetHandleInformation(wdp, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);

        STARTUPINFOA si{ sizeof(si) };
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = wdp;
        si.hStdError  = wdp;
        si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);

        PROCESS_INFORMATION pi{};
        if (!CreateProcessA(nullptr, cmdv.data(), nullptr, nullptr, TRUE,
                            CREATE_NO_WINDOW, nullptr, exe_dir().c_str(), &si, &pi)) {
            CloseHandle(rdp); CloseHandle(wdp);
            std::lock_guard<std::mutex> l2(g_job.mtx);
            if (g_job.id == jid) { g_job.running = false; g_job.exit_code = -1; }
            return;
        }
        CloseHandle(wdp); // parent closes write end -> reader sees EOF when child exits
        {
            std::lock_guard<std::mutex> l2(g_job.mtx);
            if (g_job.id != jid) {   // aborted/superseded while launching
                TerminateProcess(pi.hProcess, 1);
                CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
                return;
            }
            g_job.process = pi.hProcess;
        }

        // stdout reader thread
        std::thread([rdp]() {
            char buf[4096]; DWORD n = 0;
            while (ReadFile(rdp, buf, sizeof(buf), &n, nullptr) && n > 0) {
                std::lock_guard<std::mutex> lk(g_job.mtx);
                if (g_job.output.size() < OUTPUT_CAP) {
                    g_job.output.append(buf, n);
                    if (g_job.output.size() > OUTPUT_CAP)
                        g_job.output.erase(0, g_job.output.size() - OUTPUT_CAP);
                }
            }
            CloseHandle(rdp);
        }).detach();

        // exit waiter thread — release MEQUAVAMP's hold once our GPU job is done
        std::thread([h = pi.hProcess, held]() {
            WaitForSingleObject(h, INFINITE);
            DWORD ec = 0; GetExitCodeProcess(h, &ec);
            { std::lock_guard<std::mutex> lk(g_job.mtx); g_job.running = false; g_job.exit_code = (int)ec; }
            CloseHandle(h);
            gpu_release();                       // idempotent; frees the lock the moment we're done
            gpu_publish("idle", 0, false);
            if (held) {
                std::string r; orch_release(r);
                std::lock_guard<std::mutex> lk(g_job.mtx);
                g_job.output += r;
            }
        }).detach();

        CloseHandle(pi.hThread);
    }).detach();
    return true;
}

bool stop_job() {
    std::lock_guard<std::mutex> lk(g_job.mtx);
    if (!g_job.running) return false;
    if (g_job.process == nullptr) {   // still gating, or a swarm client job: abort the wait
        g_job.abort_gate = true;
        g_job.gate_msg = "Stopping…";
        // A same-machine swarm render has no handle in g_job — kill it directly;
        // the worker then uploads the failure and the poller unwinds.
        std::lock_guard<std::mutex> l2(g_swarm_eng_mtx);
        if (g_swarm_engine_proc) TerminateProcess(g_swarm_engine_proc, 1);
        return true;
    }
    TerminateProcess(g_job.process, 1);
    return true;
}

std::string get_run_dir();   // defined below (web generator API)

// --- mequavamp / external audio import staging ---
// External tools (mequavamp) POST finished tracks to /api/audio-import. The server
// stages one (copies it into uploads\, records it here); /api/status exposes it and
// the UI loads it into the audio drive — NOTHING generates by itself. The CLI and
// /api/generate are untouched; this is an additive setup path.
std::mutex g_staged_mtx;
std::string g_staged_path;              // staged copy in uploads\ ("" = none)
std::string g_staged_src;               // original source path/name (for display)
unsigned long long g_staged_ts = 0;     // GetTickCount64 at import time
double g_staged_dur = -1.0;             // song length in seconds (for the UI)

std::string status_json() {
    std::string staged;   // built before taking g_job.mtx — no nested locks
    {
        std::lock_guard<std::mutex> lk(g_staged_mtx);
        if (!g_staged_path.empty())
            staged = ",\"staged_audio\":{\"path\":\"" + jesc(g_staged_path) + "\",\"src\":\"" + jesc(g_staged_src) + "\",\"ts\":" + std::to_string(g_staged_ts) + ",\"duration\":" + std::to_string(g_staged_dur) + "}";
        else
            staged = ",\"staged_audio\":null";
    }
    std::lock_guard<std::mutex> lk(g_job.mtx);
    std::string j = "{\"running\":"; j += g_job.running ? "true" : "false";
    j += ",\"gating\":"; j += g_job.gating ? "true" : "false";
    j += ",\"gate_msg\":\"" + jesc(g_job.gate_msg) + "\"";
    j += ",\"exit\":" + std::to_string(g_job.exit_code);
    j += ",\"id\":" + std::to_string(g_job.id);
    j += ",\"cmdline\":\"" + jesc(g_job.cmdline) + "\"";
    j += ",\"run\":\"" + jesc(get_run_dir()) + "\"";
    j += ",\"output\":\"" + jesc(g_job.output) + "\"" + staged + "}";
    return j;
}

// ----------------------------------------------------------------- HTTP server
void send_all(SOCKET c, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        int n = send(c, data.data() + sent, (int)(data.size() - sent), 0);
        if (n > 0) { sent += (size_t)n; continue; }
        int e = WSAGetLastError();
        if (e == WSAEINTR || e == WSAEWOULDBLOCK) { Sleep(1); continue; }  // transient — retry, don't drop the rest
        break;                                                                // real error — give up
    }
}

void respond(SOCKET c, int code, const char* ctype, const std::string& body) {
    const char* st = (code == 200) ? "OK" : (code == 404) ? "Not Found"
                   : (code == 400) ? "Bad Request" : "OK";
    std::string h = "HTTP/1.1 " + std::to_string(code) + " " + st + "\r\n"
                    "Content-Type: " + std::string(ctype) + "\r\n"
                    "Content-Length: " + std::to_string(body.size()) + "\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Cache-Control: no-store\r\n"
                    "Connection: close\r\n\r\n";
    send_all(c, h + body);
}

bool read_request(SOCKET c, std::string& method, std::string& path, std::string& body, std::string& hdrs) {
    std::string buf; char tmp[8192];
    size_t hdr_end = std::string::npos;
    while (true) {
        int n = recv(c, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, n);
        hdr_end = buf.find("\r\n\r\n");
        if (hdr_end != std::string::npos) break;
        if (buf.size() > (1u << 16)) return false;
    }
    std::string headers = buf.substr(0, hdr_end);
    std::string rest    = buf.substr(hdr_end + 4);
    hdrs = headers;

    size_t sp1 = headers.find(' ');
    size_t sp2 = (sp1 == std::string::npos) ? sp1 : headers.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    method = headers.substr(0, sp1);
    path   = headers.substr(sp1 + 1, sp2 - sp1 - 1);

    // case-insensitive Content-Length
    size_t clen = 0;
    std::string lower = headers;
    for (auto& ch : lower) ch = (char)std::tolower((unsigned char)ch);
    size_t cl = lower.find("content-length:");
    if (cl != std::string::npos) {
        size_t v = cl + 15;
        while (v < headers.size() && (headers[v] == ' ' || headers[v] == '\t')) v++;
        clen = (size_t)strtoul(headers.c_str() + v, nullptr, 10);
    }
    body = rest;
    while (body.size() < clen) {
        int n = recv(c, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        body.append(tmp, n);
    }
    if (body.size() > clen) body.resize(clen);
    return true;
}

// The single-page GUI (self-contained).
const char* GUI_HTML = R"LTXGUIHTML(<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ltx-strata</title>
<style>
:root{--bg:#0d1117;--panel:#161b22;--border:#30363d;--fg:#e6edf3;--mut:#8b949e;--acc:#58a6ff;--ok:#3fb950;--err:#f85149;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;}
header{display:flex;align-items:center;gap:12px;padding:16px 20px;border-bottom:1px solid var(--border);background:var(--panel);}
header h1{font-size:18px;margin:0;font-weight:650;letter-spacing:.01em}
header .sub{color:var(--mut);font-size:12px;margin-top:2px}
.pill{margin-left:auto;padding:4px 14px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid var(--border);color:var(--mut)}
.pill.run{color:var(--ok);border-color:var(--ok)}
.pill.done{color:var(--acc);border-color:var(--acc)}
.pill.err{color:var(--err);border-color:var(--err)}
main{display:grid;grid-template-columns:400px 1fr;gap:16px;padding:16px 20px;max-width:1500px}
@media(max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:16px}
.card h2{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--mut);margin:0 0 12px}
.presets{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px}
button{background:#21262d;color:var(--fg);border:1px solid var(--border);border-radius:8px;padding:8px 12px;font-size:13px;cursor:pointer;transition:border-color .12s}
button:hover{border-color:var(--acc)}
button.primary{background:var(--acc);color:#0d1117;border-color:var(--acc);font-weight:650}
button.danger{color:var(--err);border-color:var(--err);background:transparent}
button:disabled{opacity:.4;cursor:not-allowed}
textarea{width:100%;min-height:190px;background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:8px;padding:10px;font:12px/1.6 ui-monospace,Consolas,monospace;resize:vertical}
.hint{color:var(--mut);font-size:11px;margin:6px 0 12px}
.hint code{color:var(--acc)}
.row{display:flex;gap:8px}
pre#log{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:12px;height:560px;overflow:auto;font:12px/1.55 ui-monospace,Consolas,monospace;white-space:pre-wrap;word-break:break-word;margin:0}
.meta{color:var(--mut);font-size:12px;margin-top:12px;display:flex;gap:18px;flex-wrap:wrap}
.meta b{color:var(--fg);font-weight:600}
</style></head>
<body>
<header>
  <div><h1>ltx-strata</h1><div class="sub">LTX-Video 2.3 engine &mdash; local console</div></div>
  <div class="pill" id="pill">idle</div>
</header>
<main>
  <div class="card">
    <h2>Job</h2>
    <div class="presets" id="presets"></div>
    <textarea id="args" spellcheck="false"></textarea>
    <div class="hint">One argument per line &mdash; first line is the mode (e.g. <code>--selftest-arena</code>).</div>
    <div class="row">
      <button class="primary" id="run">&#9654;&nbsp;Run</button>
      <button class="danger" id="stop" disabled>&#9632;&nbsp;Stop</button>
    </div>
    <div class="meta"><span>port <b id="port">?</b></span><span>job <b id="jid">-</b></span><span>exit <b id="exit">-</b></span></div>
  </div>
  <div class="card">
    <h2>Output</h2>
    <pre id="log">(no job yet)</pre>
  </div>
</main>
<script>
const M='J:/ComfyUI-Dekstop/ComfyUI/ComfyUI/models/';
const GGUF=M+'diffusion_models/ltx-2-3-22b-dev-Q4_K_M.gguf';
const UPS =M+'latent_upscale_models/ltx-2.3-spatial-upscaler-x2-1.1.safetensors';
const VAEV=M+'vae/LTX23_video_vae_bf16.safetensors';
const AEVA=M+'vae/LTX23_audio_vae_bf16.safetensors';
const LORA=M+'loras/ltx-2.3-22b-distilled-lora-dynamic_fro09_avg_rank_105_bf16.safetensors';
const P={
 'Self-test':'--selftest-arena',
 'Kernels':'--ktest',
 'Pipeline + LoRA':['--pipe-test','build/dump5d','build/dump6d',GGUF,UPS,VAEV,LORA].join('\n'),
 'Pipeline (raw)':['--pipe-test','build/dump5d','build/dump6d',GGUF,UPS,VAEV].join('\n'),
 'Decode latents':['--decode-test','build/dump8d',VAEV,AEVA].join('\n'),
 'Inspect GGUF':['--inspect',GGUF].join('\n')
};
const $=id=>document.getElementById(id);
for(const [name,txt] of Object.entries(P)){const b=document.createElement('button');b.textContent=name;b.onclick=()=>{$('args').value=txt;};$('presets').appendChild(b);}
$('args').value=P['Self-test'];
let lastId=0;
async function refresh(){
  try{
    const r=await fetch('/api/status');const j=await r.json();
    const pill=$('pill');
    if(j.running){pill.textContent='running';pill.className='pill run';$('run').disabled=true;$('stop').disabled=false;}
    else{$('run').disabled=false;$('stop').disabled=true;
      if(j.id>0){ if(j.exit===0){pill.textContent='done';pill.className='pill done';} else {pill.textContent='exit '+j.exit;pill.className='pill err';} }
      else{pill.textContent='idle';pill.className='pill';}}
    $('jid').textContent=j.id>0?('#'+j.id):'-';
    $('exit').textContent=j.id>0?j.exit:'-';
    const log=$('log');const atB=log.scrollTop+log.clientHeight>=log.scrollHeight-40;
    log.textContent=j.output||'(no output)';
    if(atB)log.scrollTop=log.scrollHeight;
    lastId=j.id;
  }catch(e){const pill=$('pill');pill.textContent='offline';pill.className='pill err';}
}
$('run').onclick=async()=>{const args=$('args').value.split('\n').map(s=>s.replace(/\r$/,'')).filter(s=>s.trim().length);if(!args.length)return;await fetch('/api/run',{method:'POST',body:args.join('\n')});refresh();};
$('stop').onclick=async()=>{await fetch('/api/stop',{method:'POST'});refresh();};
$('port').textContent=location.port||'8791';
refresh();setInterval(refresh,1000);
</script>
</body></html>)LTXGUIHTML";

// ============================================================ web generator API
// Helpers for the polished web UI. The engine's --generate takes NO negative
// prompt (the distilled LTX-2.3 model is CFG-free, so negative is a no-op) and a
// FIXED 768x512 output (hardcoded latent geometry), so neither is exposed as a
// control — everything wired here maps 1:1 to a real engine parameter.

std::string g_run_dir;                       // current/last generation output folder
std::mutex  g_run_mtx;
void set_run_dir(const std::string& d) { std::lock_guard<std::mutex> lk(g_run_mtx); g_run_dir = d; }
std::string get_run_dir()   { std::lock_guard<std::mutex> lk(g_run_mtx); return g_run_dir; }

struct ModelDef { const char* key; const char* def; };
const ModelDef MODEL_DEFAULTS[] = {
    { "gemma3",   "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\text_encoders\\gemma_3_12B_it_fp4_mixed.safetensors" },
    { "textproj", "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\text_encoders\\ltx-2.3_text_projection_bf16.safetensors" },
    { "gguf",     "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\diffusion_models\\ltx-2-3-22b-dev-Q4_K_M.gguf" },
    { "lora",     "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\loras\\ltx-2.3-22b-distilled-lora-dynamic_fro09_avg_rank_105_bf16.safetensors" },
    { "ups",      "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\latent_upscale_models\\ltx-2.3-spatial-upscaler-x2-1.1.safetensors" },
    { "vaev",     "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\vae\\LTX23_video_vae_bf16.safetensors" },
    { "vaee",     "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\vae\\LTX23_audio_vae_bf16.safetensors" },
    // LTX-2.5 set (variant=2.5): gemma4 encoder (bundles the text projection
    // under the 2.3 projection's tensor names), distilled UD-Q4_K_XL DiT
    // (self-contained — no LoRA), and the 2.5 VAE/upscaler weights. The 2.5
    // VAE/upscaler architectures are VERIFIED IDENTICAL to 2.3 (tensor-name
    // set diffs empty: 170/170 video, 1329/1329 audio, 72/72 upscaler), so
    // the same engine code consumes them — only the paths change.
    { "gemma4",   "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\text_encoders\\gemma4-12b-with-proj-ltx-2.5-bf16.safetensors" },
    { "gguf25",   "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\diffusion_models\\ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf" },
    { "ups25",    "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\latent_upscale_models\\ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors" },
    { "vaev25",   "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\vae\\ltx-2.5-video-vae-conv-bf16.safetensors" },
    { "vaee25",   "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\vae\\ltx-2.5-audio-vae-bf16.safetensors" },
};

bool file_exists_(const std::string& p) {
    DWORD a = GetFileAttributesA(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}
std::string ini_file() { return exe_dir() + "\\gui_config.ini"; }
std::string cfg_get(const std::string& key, const std::string& dflt) {
    char buf[MAX_PATH * 2] = {0};
    GetPrivateProfileStringA("settings", key.c_str(), dflt.c_str(), buf, (DWORD)sizeof(buf), ini_file().c_str());
    return std::string(buf);
}
void cfg_set(const std::string& key, const std::string& val) {
    WritePrivateProfileStringA("settings", key.c_str(), val.c_str(), ini_file().c_str());
}
std::string model_path(const std::string& key) {
    for (const auto& m : MODEL_DEFAULTS)
        if (key == m.key) return cfg_get(key, m.def);
    return cfg_get(key, "");
}

std::string b64_decode(const std::string& in) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::string out; out.reserve(in.size() / 4 * 3 + 1);
    int acc = 0, bits = 0;
    for (char c : in) {
        if (c == '=') break;   // padding terminates the data
        if (c == '\n' || c == '\r' || c == ' ' || c == '\t') continue;
        int v = val(c); if (v < 0) continue;
        acc = (acc << 6) | v; bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back((char)((acc >> bits) & 0xFF)); }
    }
    return out;
}

void write_bytes(const std::string& path, const std::string& data) {
    HANDLE h = CreateFileA(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return;
    DWORD w = 0; WriteFile(h, data.data(), (DWORD)data.size(), &w, nullptr);
    CloseHandle(h);
}

// ------------------------------------------------- mequavamp orchestrator client
// Cross-app GPU sharing (build order #5). Contract per mequavamp's
// tools/orchestrator_example.py + AGENT_PROTOCOL.md:
//   GET/POST http://127.0.0.1:8181/api/orch   (needs WebOn + AceOrch)
//   snapshot  %APPDATA%\Mequavamp\ace\orchestrator.json (read-only, ~1.6 s refresh)
//   fallback  agent files %APPDATA%\Mequavamp\agent\incoming|outgoing (player-only)
// Polite heavy-render pattern: free_vram -> wait idle -> hold their queue during
// our job -> release when done. An unreachable MEQUAVAMP must NEVER block a job.
struct OrchState {
    bool reachable = false, via_http = false, fresh_file = false;
    int  depth = -1;
    bool resident = false, hold = false;
    long long vram_mb = 0;
};

std::string appdata_dir() {
    char buf[MAX_PATH * 2] = {0};
    DWORD n = GetEnvironmentVariableA("APPDATA", buf, (DWORD)sizeof(buf));
    return (n > 0 && n < sizeof(buf)) ? std::string(buf) : std::string();
}

// Naive extraction for the fixed tiny orchestrator schema (no JSON dependency).
bool json_bool(const std::string& s, const char* key, bool& out) {
    std::string k = std::string("\"") + key + "\"";
    size_t p = s.find(k); if (p == std::string::npos) return false;
    p = s.find(':', p); if (p == std::string::npos) return false;
    for (++p; p < s.size() && (s[p]==' '||s[p]=='\t'); ++p) {}
    if (s.compare(p, 4, "true") == 0)  { out = true;  return true; }
    if (s.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}
bool json_int(const std::string& s, const char* key, long long& out) {
    std::string k = std::string("\"") + key + "\"";
    size_t p = s.find(k); if (p == std::string::npos) return false;
    p = s.find(':', p); if (p == std::string::npos) return false;
    for (++p; p < s.size() && (s[p]==' '||s[p]=='\t'); ++p) {}
    char* end = nullptr;
    long long v = std::strtoll(s.c_str() + p, &end, 10);
    if (end == s.c_str() + p) return false;
    out = v; return true;
}

bool orch_http(const std::string& method, const std::string& path, const std::string& body, std::string& resp) {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return false;
    DWORD to = 5000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char*)&to, sizeof(to));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char*)&to, sizeof(to));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(8181);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(s, (sockaddr*)&addr, sizeof(addr)) != 0) { closesocket(s); return false; }
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:8181\r\n"
        "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
        "\r\nConnection: close\r\n\r\n" + body;
    if (send(s, req.c_str(), (int)req.size(), 0) < 0) { closesocket(s); return false; }
    char buf[8192];
    while (resp.size() < 512 * 1024) {
        int n = recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, n);
    }
    closesocket(s);
    return !resp.empty();
}

OrchState orch_query() {
    OrchState st;
    std::string resp;
    long long d = -1, vram = 0;
    bool res = false, hold = false;
    if (orch_http("GET", "/api/orch", "", resp)) {
        if (json_int(resp, "depth", d)) {
            st.reachable = true; st.via_http = true; st.depth = (int)d;
            json_bool(resp, "resident", res); st.resident = res;
            json_bool(resp, "hold", hold);    st.hold = hold;
            json_int(resp, "vram_mb", vram);  st.vram_mb = vram;
            return st;
        }
    }
    // Snapshot fallback (works with the web server off; the player publishes ~1.6 s).
    // Freshness: >15 s without a refresh = player stopped -> treat as unreachable.
    std::string ad = appdata_dir();
    if (ad.empty()) return st;
    std::string fp = ad + "\\Mequavamp\\ace\\orchestrator.json";
    HANDLE h = CreateFileA(fp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return st;
    DWORD sz = GetFileSize(h, nullptr);
    if (sz != INVALID_FILE_SIZE && sz > 0 && sz < 4 * 1024 * 1024) {
        std::string s(sz, '\0'); DWORD rd = 0;
        if (ReadFile(h, &s[0], sz, &rd, nullptr) && rd == sz) {
            long long fd = -1, fv = 0, fts = 0;
            if (json_int(s, "depth", fd) && json_int(s, "ts", fts)) {
                FILETIME ft; GetSystemTimeAsFileTime(&ft);
                ULARGE_INTEGER u; u.LowPart = ft.dwLowDateTime; u.HighPart = ft.dwHighDateTime;
                long long now = (long long)(u.QuadPart / 10000000ULL) - 11644473600LL;
                st.fresh_file = (now - fts) <= 15;
                st.reachable = st.fresh_file;      // stale snapshot = player off
                st.depth = (int)fd;
                json_bool(s, "resident", res); st.resident = res;
                json_bool(s, "hold", hold);    st.hold = hold;
                json_int(s, "vram_mb", fv);    st.vram_mb = fv;
            }
        }
    }
    CloseHandle(h);
    return st;
}

bool orch_command(const std::string& action, std::string& why) {
    std::string resp;
    if (orch_http("POST", "/api/orch", "{\"cmd\":\"" + action + "\"}", resp)) {
        bool ok = false;
        json_bool(resp, "ok", ok);
        why = ok ? std::string() : std::string("refused");
        return ok;
    }
    // Agent-file fallback: incoming\<cid>.json -> outgoing\<cid>.json (player-only path).
    std::string ad = appdata_dir();
    if (ad.empty()) { why = "player unreachable"; return false; }
    std::string inc = ad + "\\Mequavamp\\agent\\incoming";
    std::string outd = ad + "\\Mequavamp\\agent\\outgoing";
    CreateDirectoryA(inc.c_str(), nullptr);
    CreateDirectoryA(outd.c_str(), nullptr);
    static unsigned ctr = 0;
    char cid[80];
    snprintf(cid, sizeof(cid), "ltx-%llu-%u", (unsigned long long)GetTickCount64(), ++ctr);
    std::string outpath = outd + "\\" + cid + ".json";
    write_bytes(inc + "\\" + cid + ".json", "{\"cmd\":\"orch\",\"action\":\"" + action + "\"}");
    for (int i = 0; i < 200; i++) {           // up to ~20 s, like the example client
        if (file_exists_(outpath)) {
            HANDLE h = CreateFileA(outpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                DWORD sz = GetFileSize(h, nullptr);
                if (sz > 0 && sz < 65536) {
                    std::string s(sz, '\0'); DWORD rd = 0;
                    if (ReadFile(h, &s[0], sz, &rd, nullptr) && rd == sz) {
                        CloseHandle(h);
                        DeleteFileA(outpath.c_str());
                        bool ok = false;
                        json_bool(s, "ok", ok);
                        why = ok ? std::string() : std::string("refused");
                        return ok;
                    }
                }
                CloseHandle(h);
            }
        }
        Sleep(100);
    }
    why = "no agent response (timeout)";
    return false;
}

// Two layers, per mequavamp docs/GPU_ORCHESTRATOR.md:
//  1. Politeness (optional HTTP, mequavamp only): free_vram + bounded wait-idle
//     + hold their queue so it can't reload models mid-render. Never blocks.
//  2. The LOCK (canonical, file-based, works with mequavamp fully off): acquire
//     gpu-owner.json before any GPU work; the job thread refreshes it during the
//     render and releases on exit.
// Returns false ONLY on stop-during-wait. held=true => caller must orch_release.
bool orch_gate(std::string& log, bool force, bool& held, int timeout_s, int lock_timeout_s) {
    held = false;
    if (!force && cfg_get("share_gpu", "0") != "1") return true;
    OrchState st = orch_query();
    if (!st.reachable) {
        log += "orch: MEQUAVAMP not reachable - politeness layer skipped (HTTP); the file lock still applies\n";
    } else {
        log += "orch: GPU sharing with MEQUAVAMP - checking its queue...\n";
        log += "orch: mequavamp depth=" + std::to_string(st.depth) +
               " resident=" + (st.resident ? "yes" : "no") +
               " vram_mb=" + std::to_string(st.vram_mb) +
               (st.via_http ? " (http)" : " (snapshot)") + "\n";
        if (st.depth > 0 || st.resident || st.vram_mb > 0) {
            std::string why;
            orch_command("free_vram", why);   // refused while it is generating; the wait covers that
            const unsigned long long t0 = GetTickCount64();
            unsigned long long last_log = 0;
            while (true) {
                {   // stop requested while waiting -> abort the job cleanly
                    std::lock_guard<std::mutex> lk(g_job.mtx);
                    if (g_job.abort_gate) { log += "orch: stop requested while waiting - aborting\n"; return false; }
                }
                st = orch_query();
                if (!st.reachable) { log += "orch: MEQUAVAMP went unreachable mid-wait - proceeding\n"; break; }
                if (!(st.depth > 0 || st.resident || st.vram_mb > 0)) { log += "orch: GPU free\n"; break; }
                unsigned long long el = GetTickCount64() - t0;
                if (el > (unsigned long long)timeout_s * 1000ULL) {
                    log += "orch: WARNING - still busy after " + std::to_string(timeout_s) +
                           " s, proceeding anyway (VRAM contention possible)\n";
                    break;
                }
                if (el - last_log >= 10000) {
                    last_log = el;
                    log += "orch: waiting for MEQUAVAMP... depth=" + std::to_string(st.depth) +
                           " resident=" + (st.resident ? "yes" : "no") + "\n";
                }
                Sleep(2000);
            }
        } else {
            log += "orch: MEQUAVAMP already idle\n";
        }
        std::string why;
        if (orch_command("hold", why)) {
            held = true;
            log += "orch: MEQUAVAMP queue held for our job (auto-release when done)\n";
        } else {
            log += "orch: WARNING - could not hold its queue (" + why + "); it may reload mid-job\n";
        }
    }
    // The lock (authoritative): wait for free/stale/ours, never steal a fresh one.
    gpu_publish("waiting_gpu", 0, true);
    if (!gpu_acquire(log, lock_timeout_s, !force)) {
        gpu_publish("idle", 0, false);
        return false;
    }
    gpu_publish("rendering", 1, false);
    return true;
}

void orch_release(std::string& log) {
    std::string why;
    if (orch_command("release", why)) log += "orch: MEQUAVAMP queue released\n";
    else log += "orch: WARNING - could not release its queue (" + why + ")\n";
}

// ------------------------------------------------- GPU lock (gpu-orch files)
// Canonical cross-app protocol — mequavamp docs/GPU_ORCHESTRATOR.md:
//   %APPDATA%\gpu-orch\gpu-owner.json  the lock {owner, ts, ttl}
//   %APPDATA%\gpu-orch\ltx-strata.json our published state (cross talk)
// Files are authoritative and need no HTTP; writes are atomic (tmp + rename)
// so readers never see a partial file. A stale lock (> ttl old) is free, so a
// crashed app can't hold the GPU forever. We never steal a fresh lock.
std::string gpu_orch_dir() {
    std::string ad = appdata_dir();
    if (ad.empty()) return "";
    std::string d = ad + "\\gpu-orch";
    CreateDirectoryA(d.c_str(), nullptr);
    return d;
}

double gpu_now() {
    FILETIME ft; GetSystemTimeAsFileTime(&ft);
    ULARGE_INTEGER u; u.LowPart = ft.dwLowDateTime; u.HighPart = ft.dwHighDateTime;
    return (double)(u.QuadPart - 116444736000000000ULL) / 1e7;
}

bool gpu_write_atomic(const std::string& path, const std::string& json) {
    const std::string tmp = path + ".tmp";
    write_bytes(tmp, json);
    return MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
}

// Reads the lock. owner empty = null/missing (free). ttl defaults to 240.
bool gpu_read_owner(std::string& owner, double& ts, double& ttl) {
    owner.clear(); ts = 0; ttl = 240.0;
    const std::string d = gpu_orch_dir();
    if (d.empty()) return false;
    const std::string fp = d + "\\gpu-owner.json";
    HANDLE h = CreateFileA(fp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;   // missing = free
    DWORD sz = GetFileSize(h, nullptr);
    if (sz == INVALID_FILE_SIZE || sz == 0 || sz >= 65536) { CloseHandle(h); return false; }
    std::string s(sz, '\0'); DWORD rd = 0;
    const bool ok = ReadFile(h, &s[0], sz, &rd, nullptr) && rd == sz;
    CloseHandle(h);
    if (!ok) return false;
    size_t p = s.find("\"owner\"");
    if (p != std::string::npos) {
        p = s.find(':', p);
        if (p != std::string::npos) {
            for (++p; p < s.size() && (s[p]==' '||s[p]=='\t'); ++p) {}
            if (s.compare(p, 4, "null") == 0) owner = "";
            else if (p < s.size() && s[p] == '"') {
                const size_t e = s.find('"', p + 1);
                if (e != std::string::npos) owner = s.substr(p + 1, e - p - 1);
            }
        }
    }
    long long ll = 0;
    json_int(s, "ts", ll);     ts = (double)ll;
    if (json_int(s, "ttl", ll) && ll > 0) ttl = (double)ll;
    return true;
}

void gpu_write_owner_self() {
    const std::string d = gpu_orch_dir();
    if (d.empty()) return;
    char b[160];
    std::snprintf(b, sizeof(b), "{\"owner\": \"ltx-strata\", \"ts\": %.1f, \"ttl\": 240.0}", gpu_now());
    gpu_write_atomic(d + "\\gpu-owner.json", b);
}

void gpu_refresh() {           // no-op unless we hold the lock
    std::string owner; double ts = 0, ttl = 240;
    if (gpu_read_owner(owner, ts, ttl) && owner == "ltx-strata") gpu_write_owner_self();
}

void gpu_release() {           // no-op unless we hold the lock
    std::string owner; double ts = 0, ttl = 240;
    if (!gpu_read_owner(owner, ts, ttl) || owner != "ltx-strata") return;
    const std::string d = gpu_orch_dir();
    if (d.empty()) return;
    char b[128];
    std::snprintf(b, sizeof(b), "{\"owner\": null, \"ts\": %.1f, \"ttl\": 240.0}", gpu_now());
    gpu_write_atomic(d + "\\gpu-owner.json", b);
}

void gpu_publish(const std::string& state, int depth, bool wants_gpu) {
    const std::string d = gpu_orch_dir();
    if (d.empty()) return;
    char b[320];
    std::snprintf(b, sizeof(b),
        "{\"ts\": %.1f, \"state\": \"%s\", \"depth\": %d, \"queue\": [], \"vram_mb\": 0, \"wants_gpu\": %s}",
        gpu_now(), state.c_str(), depth, wants_gpu ? "true" : "false");
    gpu_write_atomic(d + "\\ltx-strata.json", b);
}

void gpu_orch_init() { gpu_publish("idle", 0, false); }   // startup: create folder + publish idle

// Acquire the lock: free / missing / stale / ours -> take it; a fresh peer lock
// -> wait (peers see us as waiting_gpu), never steal. Bounded like mequavamp's
// own 30-min deadlock escape, then force-acquire with a loud warning. Returns
// false only on stop-during-wait (watch_stop; the /api/orch-test path passes false).
bool gpu_acquire(std::string& log, int timeout_s, bool watch_stop) {
    const unsigned long long t0 = GetTickCount64();
    unsigned long long last_log = 0;
    while (true) {
        if (watch_stop) {
            std::lock_guard<std::mutex> lk(g_job.mtx);
            if (g_job.abort_gate) {
                log += "gpu-orch: stop requested while waiting for the GPU lock - aborting\n";
                return false;
            }
        }
        std::string owner; double ts = 0, ttl = 240;
        const bool have = gpu_read_owner(owner, ts, ttl);
        const double now = gpu_now();
        const bool free_ = !have || owner.empty() || owner == "ltx-strata" || (now - ts) > ttl;
        if (free_) {
            gpu_write_owner_self();
            log += "gpu-orch: acquired GPU lock\n";
            return true;
        }
        const unsigned long long el = GetTickCount64() - t0;
        if (el > (unsigned long long)timeout_s * 1000ULL) {
            log += "gpu-orch: WARNING - GPU lock held by " + owner + " for " + std::to_string(timeout_s) +
                   " s, proceeding anyway (VRAM contention possible)\n";
            gpu_write_owner_self();   // last-resort force-acquire, mirrors mequavamp's escape
            return true;
        }
        if (el - last_log >= 15000) {
            last_log = el;
            log += "gpu-orch: waiting for GPU lock (held by " + owner + ")...\n";
        }
        Sleep(2000);
    }
}

std::string make_run_dir(const std::string& suffix = "") {
    SYSTEMTIME st; GetLocalTime(&st);
    char name[64];
    sprintf_s(name, sizeof(name), "%04d-%02d-%02d_%02d-%02d-%02d_%03d",
              st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond, st.wMilliseconds);
    std::string out = exe_dir() + "\\output";
    CreateDirectoryA(out.c_str(), nullptr);
    std::string dir = out + "\\" + std::string(name) + (suffix.empty() ? "" : "_" + suffix);
    CreateDirectoryA(dir.c_str(), nullptr);
    return dir;
}

std::string query_param(const std::string& query, const std::string& key) {
    size_t pos = 0;
    while (pos < query.size()) {
        size_t amp = query.find('&', pos);
        std::string pair = (amp == std::string::npos) ? query.substr(pos) : query.substr(pos, amp - pos);
        size_t eq = pair.find('=');
        if (eq != std::string::npos && pair.substr(0, eq) == key) return pair.substr(eq + 1);
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    return "";
}

std::string content_type_for(const std::string& path) {
    size_t dot = path.find_last_of('.');
    std::string ext = (dot == std::string::npos) ? "" : path.substr(dot);
    for (auto& c : ext) c = (char)tolower((unsigned char)c);
    if (ext == ".mp4")  return "video/mp4";
    if (ext == ".wav")  return "audio/wav";
    if (ext == ".png")  return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".webp") return "image/webp";
    if (ext == ".html") return "text/html; charset=utf-8";
    if (ext == ".js")   return "application/javascript";
    if (ext == ".css")  return "text/css";
    return "application/octet-stream";
}

// Case-insensitive header lookup in a raw header block (returns "" when absent).
static std::string hdr_value(const std::string& headers, const std::string& lkey) {
    std::string lower = headers;
    for (auto& ch : lower) ch = (char)std::tolower((unsigned char)ch);
    const std::string needle = "\r\n" + lkey + ":";
    const size_t p = lower.find(needle);
    if (p == std::string::npos) return "";
    size_t v = p + needle.size();
    while (v < headers.size() && (headers[v] == ' ' || headers[v] == '\t')) v++;
    const size_t e = headers.find("\r\n", v);
    return headers.substr(v, e == std::string::npos ? std::string::npos : e - v);
}

bool send_file(SOCKET c, const std::string& path, const std::string& ctype,
               const std::string& headers = "") {
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) { respond(c, 404, "text/plain", "not found"); return false; }
    DWORD sz = GetFileSize(h, nullptr);
    // Honor single-byte ranges so the video player can SEEK without re-downloading
    // the whole file (we advertise Accept-Ranges; ignoring Range would be a lie
    // the browser's video element pays for in stalls). Suffix form bytes=-N too.
    long long r_start = 0, r_len = (long long)sz;
    {
        const std::string rh = hdr_value(headers, "range");
        if (rh.rfind("bytes=", 0) == 0 && rh.find(',', 6) == std::string::npos) {
            const std::string spec = rh.substr(6);
            const size_t dash = spec.find('-');
            if (dash != std::string::npos) {
                const std::string a = spec.substr(0, dash), b = spec.substr(dash + 1);
                long long s = -1, e = -1;
                if (!a.empty()) s = std::atoll(a.c_str());
                if (!b.empty()) e = std::atoll(b.c_str());
                if (a.empty() && !b.empty()) { s = (long long)sz - std::atoll(b.c_str()); if (s < 0) s = 0; e = (long long)sz - 1; }
                if (s >= 0 && s < (long long)sz) {
                    if (e < 0 || e >= (long long)sz) e = (long long)sz - 1;
                    if (e >= s) { r_start = s; r_len = e - s + 1; }
                }
            }
        }
    }
    const bool partial = (r_start != 0 || r_len != (long long)sz);
    std::string hdr = partial
        ? "HTTP/1.1 206 Partial Content\r\nContent-Type: " + ctype +
          "\r\nContent-Length: " + std::to_string(r_len) +
          "\r\nContent-Range: bytes " + std::to_string(r_start) + "-" +
          std::to_string(r_start + r_len - 1) + "/" + std::to_string(sz) +
          "\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\n"
          "Accept-Ranges: bytes\r\nConnection: close\r\n\r\n"
        : "HTTP/1.1 200 OK\r\nContent-Type: " + ctype +
          "\r\nContent-Length: " + std::to_string(sz) +
          "\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\n"
          "Accept-Ranges: bytes\r\nConnection: close\r\n\r\n";
    if (partial) SetFilePointer(h, (LONG)r_start, nullptr, FILE_BEGIN);
    send_all(c, hdr);
    std::vector<char> buf(65536);
    long long left = r_len;
    while (left > 0) {
        const DWORD want = (DWORD)(left < (long long)buf.size() ? left : (long long)buf.size());
        DWORD rd = 0;
        if (!ReadFile(h, buf.data(), want, &rd, nullptr) || rd == 0) break;
        send_all(c, std::string(buf.data(), rd));
        left -= (long long)rd;
    }
    CloseHandle(h);
    return true;
}

std::string load_ui_html() {
    std::string c1 = exe_dir() + "\\web\\index.html";
    std::string c2 = exe_dir() + "\\..\\web\\index.html";
    const std::string* cands[2] = { &c1, &c2 };
    for (const std::string* p : cands) {
        HANDLE h = CreateFileA(p->c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) continue;
        DWORD sz = GetFileSize(h, nullptr);
        if (sz == 0 || sz == INVALID_FILE_SIZE) { CloseHandle(h); continue; }
        std::string s(sz, '\0');
        DWORD rd = 0;
        BOOL ok = ReadFile(h, &s[0], sz, &rd, nullptr);
        CloseHandle(h);
        if (ok && rd == sz) return s;
    }
    return GUI_HTML;   // embedded fallback so the app still works without web/
}

// POST /api/generate — marker body: prompt:<b64>, duration:<s>, seed:<n>,
// image:<path>|<strength>|<position> (repeated). Builds the engine's exact
// --generate arg list, creates a timestamped run folder, writes the prompt file.
std::string b64_encode(const std::string& in);   // defined in the swarm section below
std::string do_generate(const std::string& body) {
    std::string prompt, negative, dur, seed = "42", variant;
    std::string video;             // "path|strength" for V2V conditioning
    std::string audio;             // "path" for A2V audio conditioning (source music)
    bool full = false;             // full music video mode: split audio -> segments -> concat
    std::string fullmode = "1";    // 1 = simple (same images every chunk) · 2 = per-image (equal chunks)
    bool fullswarm = false;        // full-mode variant: INDEPENDENT slices rendered in PARALLEL on the swarm
    // Pro knobs (Pro knob philosophy: the server NEVER clamps or refuses — empty
    // means "engine default"; the engine validates and refuses plainly).
    std::string steps, refine, qblock, tilew, chunk, carry, res, chain;
    std::vector<std::string> imgs;
    // Klein premake image source: "klein:<b64>" generates the start image with FLUX.2
    // Klein and uses it as the first-frame pin. Three ways to get
    // a start image: original (user pins), Klein premake via the ComfyUI backend,
    // or the native C++ backend (klein_backend=native — in-app GPU chain).
    std::string klein_prompt, klein_seed, klein_steps, klein_size;
    for (const std::string& line : split_lines(body)) {
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "prompt")        prompt = b64_decode(v);
        else if (k == "negative") negative = b64_decode(v);
        else if (k == "duration") dur = v;
        else if (k == "seed")     seed = v;
        else if (k == "image")    imgs.push_back(v);
        else if (k == "klein")       klein_prompt = b64_decode(v);
        else if (k == "klein_seed")  klein_seed = v;
        else if (k == "klein_steps") klein_steps = v;
        else if (k == "klein_size")  klein_size = v;
        else if (k == "video")    video = v;
        else if (k == "audio")    audio = v;
        else if (k == "full")     full = (v == "1" || v == "true");
        else if (k == "steps")    steps = v;
        else if (k == "refine")   refine = v;
        else if (k == "qblock")   qblock = v;
        else if (k == "tilew")    tilew = v;
        else if (k == "chunk")    chunk = v;
        else if (k == "carry")    carry = v;
        else if (k == "res")      res = v;
        else if (k == "chain")    chain = v;
        else if (k == "fullmode") fullmode = v;
        else if (k == "fullswarm") fullswarm = (v == "1" || v == "true");
        else if (k == "variant")   variant = v;
    }
    // --- Klein premake (image-source option): generate the start image BEFORE
    // validation/arg build so the generated pin flows through the normal path. ---
    std::string klein_image;
    if (!klein_prompt.empty()) {
        std::string kw = "1024", kh = "1024";
        { const size_t xb = klein_size.find('x');
          if (xb != std::string::npos && xb > 0 && xb + 1 < klein_size.size()) { kw = klein_size.substr(0, xb); kh = klein_size.substr(xb + 1); } }
        std::string cmd;
        if (cfg_get("klein_backend", "native") == "native") {
            // Native C++ backend: a --flux2-klein coprocess of THIS exe runs the
            // full GPU chain (TE + DiT + VAE, ~24 s @1024^2 on a 12 GB card) and
            // prints the same {"image": ...} JSON line the ComfyUI tool does.
            // No Python/ComfyUI involved. The handler blocks for the chain's
            // duration — same shape as the ComfyUI backend, far shorter.
            std::string te  = cfg_get("klein_te", "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\text_encoders\\qwen_3_4b.safetensors");
            std::string dit = cfg_get("klein_dit", "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\diffusion_models\\flux-2-klein-4b.safetensors");
            std::string vae = cfg_get("klein_vae", "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\vae\\flux2-vae.safetensors");
            std::string tok = cfg_get("klein_tokdir", "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\comfy\\text_encoders\\qwen25_tokenizer");
            std::string ts = std::to_string(GetTickCount64());
            CreateDirectoryA((exe_dir() + "\\output").c_str(), nullptr);
            CreateDirectoryA((exe_dir() + "\\output\\klein_images").c_str(), nullptr);
            std::string pf = exe_dir() + "\\output\\klein_prompt_" + ts + ".txt";
            write_bytes(pf, klein_prompt);
            std::string kseed = klein_seed;
            if (kseed.empty()) {
                std::mt19937 rng((uint32_t)(std::chrono::steady_clock::now().time_since_epoch().count() ^ (uint64_t)GetCurrentProcessId()));
                kseed = std::to_string(rng());
            }
            std::string ksteps = klein_steps.empty() ? "4" : klein_steps;
            std::string outbmp = exe_dir() + "\\output\\klein_images\\klein_native_" + ts + ".bmp";
            cmd = quote_win(exe_path()) + " --flux2-klein " + quote_win(te) + " " + quote_win(dit) +
                  " " + quote_win(vae) + " " + quote_win(tok) + " " + quote_win(pf) +
                  " " + kseed + " " + ksteps + " " + kw + " " + kh + " " + quote_win(outbmp);
        } else {
            std::string py    = cfg_get("klein_python", "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\.venv\\Scripts\\python.exe");
            std::string tool  = cfg_get("klein_tool", exe_dir() + "\\..\\tools\\klein_gen.py");
            std::string comfy = cfg_get("klein_comfy", "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI");
            std::string port  = cfg_get("klein_port", "8190");
            cmd = quote_win(py) + " " + quote_win(tool) +
                  " --prompt-b64 " + b64_encode(klein_prompt) +
                  " --comfy-dir " + quote_win(comfy) + " --port " + port +
                  " --width " + kw + " --height " + kh;
            if (!klein_seed.empty())  cmd += " --seed " + klein_seed;
            if (!klein_steps.empty()) cmd += " --steps " + klein_steps;
        }
        std::string gout;
        if (FILE* pp = _popen(cmd.c_str(), "r")) {
            char buf[4096]; size_t n;
            while ((n = fread(buf, 1, sizeof buf, pp)) > 0) gout.append(buf, n);
            int rc = _pclose(pp);
            if (rc != 0 && gout.find("\"image\"") == std::string::npos)
                return std::string("{\"started\":false,\"error\":\"Klein image generation failed: ") + jesc(gout.substr(0, 300)) + "\"}";
        } else {
            return std::string("{\"started\":false,\"error\":\"Klein image generation failed: could not run ") + jesc(cmd.substr(0, 120)) + "\"}";
        }
        size_t ip = gout.find("\"image\": \"");
        if (ip == std::string::npos) ip = gout.find("\"image\":\"");
        if (ip == std::string::npos)
            return std::string("{\"started\":false,\"error\":\"Klein generation returned no image: ") + jesc(gout.substr(0, 300)) + "\"}";
        ip = gout.find(':', ip) + 1;
        while (ip < gout.size() && (gout[ip] == ' ' || gout[ip] == '"')) ++ip;
        std::string p;
        for (size_t j = ip; j < gout.size(); ++j) {
            char c = gout[j];
            if (c == '\\' && j + 1 < gout.size()) { char n2 = gout[++j]; if (n2 == '"' || n2 == '\\' || n2 == '/') { p += n2; continue; } p += '\\'; p += n2; continue; }
            if (c == '"') break;
            p += c;
        }
        if (p.empty() || !file_exists_(p))
            return std::string("{\"started\":false,\"error\":\"Klein generation reported a missing image: ") + jesc(p) + "\"}";
        klein_image = p;
        imgs.insert(imgs.begin(), klein_image + "|1.0|first");
    }
    if (dur.empty()) dur = "5";
    // Variant: "2.3" (default) = the byte-exact regression path. "2.5" remaps
    // the component paths to the LTX-2.5 set; the engine gets --variant 2.5
    // --tok <gemma3 file> because the tokenizer is the SAME sentencepiece
    // (raw encodes proven identical; only <unused*> control pieces differ).
    if (variant.empty()) variant = cfg_get("variant", "2.3");
    const bool v25 = (variant == "2.5");
    std::string gemma3_orig = model_path("gemma3");
    std::string gemma = model_path("gemma3"), textproj = model_path("textproj"),
                gguf = model_path("gguf"), lora = model_path("lora"),
                ups = model_path("ups"), vaev = model_path("vaev"), vaee = model_path("vaee");
    if (v25) {
        gemma = model_path("gemma4"); textproj = model_path("gemma4");
        gguf = model_path("gguf25");  ups  = model_path("ups25");
        vaev = model_path("vaev25");  vaee = model_path("vaee25");
        lora.clear();   // 2.5 distilled GGUF is self-contained; the 2.3 LoRA belongs to the 2.3 dev model
    }
    std::string missing;
    if (!file_exists_(gemma))   missing += v25 ? "Gemma4 text encoder; " : "Gemma3 text encoder; ";
    if (!file_exists_(textproj))missing += "Text projection; ";
    if (!file_exists_(gguf))    missing += "DiT model (GGUF); ";
    if (!file_exists_(ups))     missing += "Latent upscaler; ";
    if (!file_exists_(vaev))    missing += "Video VAE; ";
    if (!file_exists_(vaee))    missing += "Audio VAE; ";
    if (!missing.empty())
        return "{\"started\":false,\"error\":\"Missing model files — fix them in Settings: " + jesc(missing) + "\"}";
    for (const std::string& im : imgs) {
        size_t b = im.find('|');
        std::string p = (b == std::string::npos) ? im : im.substr(0, b);
        if (!file_exists_(p))
            return "{\"started\":false,\"error\":\"Image not found: " + jesc(p) + "\"}";
    }
    if (!video.empty()) {
        size_t vb = video.find('|');
        std::string vp = (vb == std::string::npos) ? video : video.substr(0, vb);
        if (!file_exists_(vp))
            return "{\"started\":false,\"error\":\"Video not found: " + jesc(vp) + "\"}";
    }
    if (!audio.empty()) {
        size_t ab = audio.find('|');
        std::string ap = (ab == std::string::npos) ? audio : audio.substr(0, ab);
        if (!file_exists_(ap))
            return "{\"started\":false,\"error\":\"Audio not found: " + jesc(ap) + "\"}";
    }
    if (full && audio.empty())
        return "{\"started\":false,\"error\":\"Full music video mode needs an audio file — add one under Audio / video drive.\"}";
    if (full && !video.empty())
        return "{\"started\":false,\"error\":\"Full music video mode is audio-driven — remove the video drive.\"}";
    if (full && fullmode == "2" && imgs.empty())
        return "{\"started\":false,\"error\":\"Per-image full mode needs at least one image — add the image set under Full music video.\"}";
    // Normalize line endings to LF (the native GUI does the same via to_lf) so a
    // CRLF prompt doesn't feed stray \r characters into the text encoder.
    { std::string np; np.reserve(prompt.size());
      for (char c : prompt) if (c != '\r') np.push_back(c);
      prompt.swap(np); }
    // Swarm music video: one audio -> N INDEPENDENT whole-second slices -> N
    // parallel swarm jobs (no chain links: montage-style, but real parallel
    // speedup). This machine splits the audio with the engine's tested
    // splitter, submits one clip job per slice, and an aggregator thread
    // collects the results, concatenates, and muxes the ORIGINAL audio back.
    if (full && fullswarm) {
        if (cfg_get("swarm_use", "0") != "1")
            return "{\"started\":false,\"error\":\"Swarm music video needs 'Send my Generate jobs to the swarm' enabled (Swarm panel).\"}";
        { std::lock_guard<std::mutex> jl(g_job.mtx);
          if (g_job.running)
              return "{\"started\":false,\"error\":\"Could not start the job (is a job already running?)\"}"; }
        std::string apath = audio;
        { const size_t ab = apath.find('|'); if (ab != std::string::npos) apath = apath.substr(0, ab); }
        const std::string run = make_run_dir();
        write_bytes(run + "\\prompt_gui.txt", prompt);
        write_bytes(run + "\\negative_gui.txt", negative);
        std::filesystem::create_directories(run + "\\slices");
        set_run_dir(run);
        // Split with the engine's tested full-mode splitter (CPU-only, no models).
        const std::string split_dir = run + "\\swarm_splits";
        const std::string smode = (fullmode == "2") ? ("even:" + std::to_string(imgs.size()))
                                                    : ("seg:" + dur);
        const std::string spcmd = quote_win(exe_path()) + " --split-audio " + quote_win(apath) +
                                  " " + quote_win(split_dir) + " " + smode;
        const ExecResult sp = capture_run(spcmd, 0, nullptr);
        if (sp.rc != 0) {
            std::string e1 = sp.out;
            const size_t nl = e1.find('\n');
            if (nl != std::string::npos) e1 = e1.substr(0, nl);
            return "{\"started\":false,\"error\":\"audio split failed: " + jesc(e1) + "\"}";
        }
        // Manifest: "<whole seconds>\t<slice wav path>" per line.
        std::vector<std::pair<long, std::string>> mvs;
        {
            FILE* f = std::fopen((split_dir + "\\swarm_mv_slices.txt").c_str(), "rb");
            if (!f) return "{\"started\":false,\"error\":\"split produced no manifest\"}";
            char line[1024];
            while (std::fgets(line, sizeof(line), f)) {
                std::string s(line);
                while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
                const size_t t = s.find('\t');
                if (t == std::string::npos) continue;
                mvs.push_back({ std::atol(s.substr(0, t).c_str()), s.substr(t + 1) });
            }
            std::fclose(f);
        }
        if (mvs.empty())
            return "{\"started\":false,\"error\":\"audio split produced no slices\"}";
        // Submit one clip job per slice (same prompt/negative/knobs; seed+i per slice).
        std::string chost; int cport = DEFAULT_PORT;
        const bool cinproc = swarm_hosting();
        if (!cinproc && !swarm_url_parts(chost, cport))
            return "{\"started\":false,\"error\":\"swarm_use is on but no coordinator is set — enable Host swarm here, or fill in the coordinator URL in the Swarm panel\"}";
        std::string serr;
        long seed_base = 0;
        if (!seed.empty()) seed_base = std::strtol(seed.c_str(), nullptr, 10);
        else seed_base = (long)(std::time(nullptr) % 100000);
        std::vector<std::pair<int, std::string>> jobs;
        for (size_t si = 0; si < mvs.size(); si++) {
            std::vector<std::string> simg;
            if (fullmode == "2" && si < imgs.size()) simg.push_back(imgs[si]);
            const std::string j2 = swarm_submit_clip(prompt, negative, std::to_string(mvs[si].first),
                                                     std::to_string(seed_base + (long)si), simg, "",
                                                     mvs[si].second, steps, refine, qblock, tilew,
                                                     chunk, carry, res, variant, serr, true);
            if (j2.empty()) {
                for (const auto& p : jobs) {
                    if (cinproc) swarm_cancel("job_id=" + p.second);
                    else http_req_to(chost, cport, "POST", "/api/swarm/cancel?job_id=" + p.second, "", 8000);
                }
                return "{\"started\":false,\"error\":\"slice " + std::to_string(si) +
                       " submit failed: " + jesc(serr) + "\"}";
            }
            jobs.push_back({ (int)si, j2 });
        }
        std::thread(swarm_mv_poll_thread, run, jobs, apath).detach();   // background — the HTTP response must NOT wait
        const std::string rname = run.substr(run.find_last_of('\\') + 1);
        return "{\"started\":true,\"run\":\"" + jesc(run) + "\",\"run_name\":\"" + jesc(rname) +
               "\",\"swarm\":\"mv:" + std::to_string(jobs.size()) + "\"}";
    }
    // Swarm (v1): send this clip to an open LAN swarm instead of the local GPU.
    // Chained full music-video stays local (sequential by design); the
    // INDEPENDENT-slice swarm music video has its own branch above.
    if (cfg_get("swarm_use", "0") == "1" && !full) {
        { std::lock_guard<std::mutex> jl(g_job.mtx);
          if (g_job.running)
              return "{\"started\":false,\"error\":\"Could not start the job (is a job already running?)\"}"; }
        std::string serr;
        const std::string job_id = swarm_submit_clip(prompt, negative, dur, seed, imgs, video, audio,
                                                     steps, refine, qblock, tilew, chunk, carry, res, variant, serr);
        if (job_id.empty())
            return "{\"started\":false,\"error\":\"" + jesc(serr) + "\"}";
        const std::string srun = make_run_dir();
        write_bytes(srun + "\\prompt_gui.txt", prompt);
        write_bytes(srun + "\\negative_gui.txt", negative);
        set_run_dir(srun);
        std::thread(swarm_poll_thread, job_id, srun).detach();   // background — the HTTP response must NOT wait for the render
        const std::string sname = srun.substr(srun.find_last_of('\\') + 1);
        return "{\"started\":true,\"run\":\"" + jesc(srun) + "\",\"run_name\":\"" + jesc(sname) +
               "\",\"swarm\":\"" + jesc(job_id) + "\"}";
    }
    std::string run_dir = make_run_dir();
    write_bytes(run_dir + "\\prompt_gui.txt", prompt);
    // Negative prompt: recorded for parity with the desktop GUI (which writes
    // negative_gui.txt too). The distilled LTX-2.3 engine is CFG-free and does
    // not consume it yet — kept so every run is self-documenting + future-proof.
    write_bytes(run_dir + "\\negative_gui.txt", negative);
    if (!klein_image.empty())
        write_bytes(run_dir + "\\klein_gui.txt", "klein_prompt: " + klein_prompt + "\nklein_image: " + klein_image + "\n");
    std::vector<std::string> args = {
        full ? "--generate-full" : "--generate",
        gemma, textproj, run_dir + "\\prompt_gui.txt", run_dir,
        gguf, ups, vaev, vaee, lora, seed, dur,
    };
    // Full-mode argv: [12]=segment duration (already `dur`), [13]=chain strength
    // (UI knob; 0 = off, 1 = hard continuation; empty = production 1.0).
    if (full) args.push_back(chain.empty() ? "1.0" : chain);
    for (const std::string& im : imgs) {
        size_t b1 = im.find('|');
        size_t b2 = (b1 == std::string::npos) ? std::string::npos : im.find('|', b1 + 1);
        std::string p   = im.substr(0, b1);
        std::string s   = (b1 == std::string::npos) ? "1.0" : im.substr(b1 + 1, (b2 == std::string::npos ? std::string::npos : b2 - b1 - 1));
        std::string pos = (b2 == std::string::npos) ? "first" : im.substr(b2 + 1);
        if (s.empty())   s = "1.0";
        if (pos.empty()) pos = "first";
        args.push_back(p); args.push_back(s); args.push_back(pos);
    }
    // V2V: trailing --video <path> <strength> (engine pins every latent frame to a keyframe).
    if (!video.empty()) {
        size_t vb = video.find('|');
        std::string vp = (vb == std::string::npos) ? video : video.substr(0, vb);
        std::string vs = (vb == std::string::npos) ? "1.0" : video.substr(vb + 1);
        if (vs.empty()) vs = "1.0";
        args.push_back("--video"); args.push_back(vp); args.push_back(vs);
    }
    // A2V: trailing --audio <path> (engine encodes the source audio + pins it into the sampler's
    // audio stream so the video is generated FROM the music; the output carries that music).
    if (!audio.empty()) {
        size_t ab = audio.find('|');
        std::string ap = (ab == std::string::npos) ? audio : audio.substr(0, ab);
        args.push_back("--audio"); args.push_back(ap);
    }
    // Pro knobs: trailing engine flags, only when the user filled them in.
    auto addk = [&](const char* flag, const std::string& v) {
        if (!v.empty()) { args.push_back(flag); args.push_back(v); }
    };
    addk("--steps", steps);       addk("--refine-steps", refine);
    addk("--qblock", qblock);     addk("--tile-w", tilew);
    addk("--chunk", chunk);       addk("--carry", carry);
    addk("--res", res);
    if (v25) { args.push_back("--variant"); args.push_back("2.5"); args.push_back("--tok"); args.push_back(gemma3_orig); }
    // Full mode 2: the image triplets are the per-chunk set (role first|all);
    // the engine times chunks evenly from the audio and ignores seg_dur.
    if (full && fullmode == "2") args.push_back("--full-per-image");
    set_run_dir(run_dir);
    if (!start_job(args))
        return "{\"started\":false,\"error\":\"Could not start the engine (is a job already running?)\"}";
    std::string run_name = run_dir.substr(run_dir.find_last_of('\\') + 1);
    return "{\"started\":true,\"run\":\"" + jesc(run_dir) + "\",\"run_name\":\"" + jesc(run_name) + "\"}";
}

// POST /api/upload — marker body: name:<orig>, data:<b64>. Saves under uploads\
// and returns the server-side path (for the engine) + url (for persistence).
std::string do_upload(const std::string& body) {
    std::string name, data;
    for (const std::string& line : split_lines(body)) {
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "name") name = v;
        else if (k == "data") data = b64_decode(v);
    }
    if (data.empty()) return "{\"ok\":false,\"error\":\"empty upload\"}";
    std::string ext = ".png";
    size_t dot = name.find_last_of('.');
    if (dot != std::string::npos && dot + 1 < name.size()) {
        std::string e = name.substr(dot + 1);
        for (auto& ch : e) ch = (char)tolower((unsigned char)ch);
        if (e == "png" || e == "jpg" || e == "jpeg" || e == "webp" || e == "bmp" ||
            e == "mp4" || e == "webm" || e == "mov" || e == "avi" || e == "mkv" || e == "m4v" ||
            e == "mp3" || e == "wav" || e == "m4a" || e == "aac" || e == "ogg" || e == "flac" ||
            e == "opus" || e == "wma") ext = "." + e;
    }
    static std::atomic<unsigned> ctr{0};
    char fname[160];
    sprintf_s(fname, sizeof(fname), "up_%llu_%u%s",
              (unsigned long long)GetTickCount64(), ctr.fetch_add(1), ext.c_str());
    std::string dir = exe_dir() + "\\uploads";
    CreateDirectoryA(dir.c_str(), nullptr);
    std::string full = dir + "\\" + fname;
    write_bytes(full, data);
    return "{\"ok\":true,\"path\":\"" + jesc(full) + "\",\"url\":\"/uploads/" + fname + "\"}";
}

// POST /api/audio-import — stage a finished audio track into the UI's audio drive
// WITHOUT generating. Built for mequavamp (and any local tool): hand over the track,
// the user then configures prompt/images/knobs in the UI and presses Generate.
// Body (line format like the other endpoints):  path:<absolute audio file>
// or send bytes directly:                       name:<file>  data:<b64>
// A minimal JSON {"path":"..."} body is also accepted for convenience.
std::string do_audio_import(const std::string& body) {
    std::string src, name, data;
    for (const std::string& line : split_lines(body)) {
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "path") src = v;
        else if (k == "name") name = v;
        else if (k == "data") data = b64_decode(v);
    }
    if (src.empty()) {   // minimal JSON fallback: {"path": "..."}
        size_t p = body.find("\"path\"");
        if (p != std::string::npos) {
            p = body.find(':', p);
            size_t q1 = (p == std::string::npos) ? std::string::npos : body.find('"', p);
            size_t q2 = (q1 == std::string::npos) ? std::string::npos : body.find('"', q1 + 1);
            if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1)
                src = body.substr(q1 + 1, q2 - q1 - 1);
        }
    }
    if (!src.empty()) {  // un-escape JSON-style doubled backslashes (no-op for a raw line-format path)
        std::string u;
        for (size_t i = 0; i < src.size(); ++i) {
            if (src[i] == '\\' && i + 1 < src.size() && (src[i + 1] == '\\' || src[i + 1] == '"')) { u += src[i + 1]; ++i; continue; }
            u += src[i];
        }
        src = u;
    }
    std::string dir = exe_dir() + "\\uploads";
    CreateDirectoryA(dir.c_str(), nullptr);
    static std::atomic<unsigned> imp_ctr{0};
    std::string full;
    if (!data.empty()) {
        std::string ext = ".wav";
        size_t dot = name.find_last_of('.');
        if (dot != std::string::npos && dot + 1 < name.size()) ext = "." + name.substr(dot + 1);
        char fname[192];
        sprintf_s(fname, sizeof(fname), "import_%llu_%u%s",
                  (unsigned long long)GetTickCount64(), imp_ctr.fetch_add(1), ext.c_str());
        full = dir + "\\" + fname;
        write_bytes(full, data);
    } else if (!src.empty()) {
        if (!file_exists_(src))
            return "{\"ok\":false,\"error\":\"file not found: " + jesc(src) + "\"}";
        std::string ext;
        size_t dot = src.find_last_of('.');
        if (dot != std::string::npos) {
            ext = src.substr(dot);
            for (auto& ch : ext) ch = (char)tolower((unsigned char)ch);
        }
        static const char* AUD[] = { ".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".opus", ".wma" };
        bool aud = false;
        for (const char* a : AUD) if (ext == a) { aud = true; break; }
        if (!aud)
            return "{\"ok\":false,\"error\":\"not an audio file (wav/mp3/ogg/flac/m4a/aac/opus/wma): " + jesc(src) + "\"}";
        char fname[192];
        sprintf_s(fname, sizeof(fname), "import_%llu_%u%s",
                  (unsigned long long)GetTickCount64(), imp_ctr.fetch_add(1), ext.c_str());
        full = dir + "\\" + fname;
        if (!CopyFileA(src.c_str(), full.c_str(), FALSE))
            return "{\"ok\":false,\"error\":\"copy failed: " + jesc(src) + "\"}";
    } else {
        return "{\"ok\":false,\"error\":\"nothing to import (send path:<abs>, or name:<file>+data:<b64>, or JSON {\\\"path\\\":\\\"...\\\"})\"}";
    }
    unsigned long long ts = (unsigned long long)GetTickCount64();
    std::string fname_only = full.substr(full.find_last_of('\\') + 1);
    // Song length for the UI's "staged" line: the engine CLI decodes to null and
    // prints the exact length in seconds (WAV headers often say Duration: N/A).
    double dur = -1.0;
    {
        const ExecResult der = capture_run(quote_win(exe_path()) + " --audio-duration " + quote_win(full), 120000, nullptr);
        if (der.rc == 0) dur = std::atof(der.out.c_str());
    }
    {
        std::lock_guard<std::mutex> lk(g_staged_mtx);
        g_staged_path = full;
        g_staged_src = src.empty() ? name : src;
        g_staged_ts = ts;
        g_staged_dur = dur;
    }
    return "{\"ok\":true,\"path\":\"" + jesc(full) + "\",\"src\":\"" + jesc(src) + "\",\"ts\":" + std::to_string(ts) + ",\"duration\":" + std::to_string(dur) + ",\"url\":\"/uploads/" + fname_only + "\"}";
}

std::string do_config_get() {
    std::string j = "{";
    bool first = true;
    for (const auto& m : MODEL_DEFAULTS) {
        if (!first) j += ",";
        first = false;
        j += std::string("\"") + m.key + "\":\"" + jesc(cfg_get(m.key, m.def)) + "\"";
    }
    j += ",\"share_gpu\":\"" + jesc(cfg_get("share_gpu", "0")) + "\"";
    j += ",\"variant\":\"" + jesc(cfg_get("variant", "2.3")) + "\"";
    j += ",\"klein_backend\":\"" + jesc(cfg_get("klein_backend", "native")) + "\"";
    for (const char* k : { "swarm_host", "swarm_open", "swarm_lan", "swarm_enroll", "swarm_use", "swarm_name", "swarm_url" })
        j += ",\"" + std::string(k) + "\":\"" + jesc(cfg_get(k, "")) + "\"";
    j += "}";
    return j;
}
std::string do_config_set(const std::string& body) {
    for (const std::string& line : split_lines(body)) {
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "share_gpu" || k == "variant") { cfg_set(k, v); continue; }
        if (k == "swarm_host" || k == "swarm_open" || k == "swarm_lan" || k == "swarm_enroll" ||
            k == "swarm_use" || k == "swarm_name" || k == "swarm_url") { cfg_set(k, v); continue; }
        for (const auto& m : MODEL_DEFAULTS)
            if (k == m.key) { cfg_set(k, v); break; }
    }
    return "{\"saved\":true}";
}

// GET /api/runs — list past generations that produced a video.mp4, newest first.
std::string do_runs() {
    struct Ent { std::string name; long long mtime; long long size; bool orig; };
    std::vector<Ent> ents;
    std::string out = exe_dir() + "\\output";
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA((out + "\\*").c_str(), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            std::string name = fd.cFileName;
            if (!name.empty() && name[0] == '.') continue;
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
            std::string vpath = out + "\\" + name + "\\video.mp4";
            if (!file_exists_(vpath)) continue;
            long long mtime = 0, size = 0;
            WIN32_FILE_ATTRIBUTE_DATA fad;
            if (GetFileAttributesExA(vpath.c_str(), GetFileExInfoStandard, &fad)) {
                ULARGE_INTEGER mu; mu.LowPart = fad.ftLastWriteTime.dwLowDateTime; mu.HighPart = fad.ftLastWriteTime.dwHighDateTime;
                mtime = (long long)(mu.QuadPart / 10000000ULL) - 11644473600LL;   // FILETIME -> Unix seconds
                ULARGE_INTEGER su; su.LowPart = fad.nFileSizeLow; su.HighPart = fad.nFileSizeHigh;
                size = (long long)su.QuadPart;
            }
            bool has_orig = file_exists_(out + "\\" + name + "\\video_orig_audio.mp4");
            ents.push_back(Ent{name, mtime, size, has_orig});
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
    std::sort(ents.begin(), ents.end(), [](const Ent& a, const Ent& b){ return a.mtime > b.mtime; });
    std::string j = "[";
    for (size_t i = 0; i < ents.size() && i < 40; i++) {
        if (i) j += ",";
        j += "{\"name\":\"" + jesc(ents[i].name) + "\",\"mtime\":" + std::to_string(ents[i].mtime) + ",\"size\":" + std::to_string(ents[i].size) + ",\"orig\":" + (ents[i].orig ? "true" : "false") + "}";
    }
    j += "]";
    return j;
}

// ================================================================== swarm (LAN GPU network)
// v1 (2026-12-30): a HOSTING instance keeps the member registry + FIFO job queue behind
// /api/swarm/*. Enrolled WORKERS heartbeat, pull whole-clip jobs via /next, render them
// with the normal engine CLI into %APPDATA%\ltx-strata\swarm\jobs\<id>\, and POST the
// mp4 back to /result. CLIENTS submit via /submit (payload = BYTES, never paths —
// machines don't share disks), poll /job, then download /result-file into their own
// run dir. Job spec wire format = the same line-based k:v(b64) body /api/generate uses.
// No persistence by design: heartbeat re-registers unknown members (self-healing after
// a coordinator restart); a restart drops the queue and clients see the error plainly.
// "Users can use the swarm if it's open": /submit refuses with a plain message while
// the host has the swarm closed. v1 scope: single-clip jobs; full music-video mode
// renders locally (chained segments are sequential by design).

std::string b64_encode(const std::string& in) {
    static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o; o.reserve((in.size() + 2) / 3 * 4 + 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        const size_t rem = in.size() - i;
        uint32_t v = ((uint32_t)(unsigned char)in[i]) << 16;
        if (rem > 1) v |= ((uint32_t)(unsigned char)in[i + 1]) << 8;
        if (rem > 2) v |= ((uint32_t)(unsigned char)in[i + 2]);
        o += T[(v >> 18) & 63];
        o += T[(v >> 12) & 63];
        o += rem > 1 ? T[(v >> 6) & 63] : '=';
        o += rem > 2 ? T[v & 63] : '=';
    }
    return o;
}

std::string slurp_file(const std::string& path) {
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return "";
    const DWORD sz = GetFileSize(h, nullptr);
    if (sz == INVALID_FILE_SIZE) { CloseHandle(h); return ""; }
    std::string s; s.resize(sz);
    DWORD rd = 0;
    if (sz > 0 && !ReadFile(h, &s[0], sz, &rd, nullptr)) { CloseHandle(h); return ""; }
    CloseHandle(h);
    s.resize(rd);
    return s;
}

// HTTP to an arbitrary host (http_req is loopback-only). 3 s connect timeout so a
// dead coordinator can't stall the worker loop; recv timeout guards the read.
std::string http_req_to(const std::string& host, int port, const std::string& method,
                        const std::string& path, const std::string& body,
                        int recv_timeout_ms = 20000) {
    WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa);
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return "{\"error\":\"socket\"}";
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons((u_short)port);
    if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1) {
        // Not a dotted quad — try resolving a hostname (LAN boxes get names too).
        addrinfo* ai = nullptr;
        addrinfo hints{}; hints.ai_family = AF_INET; hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(host.c_str(), nullptr, &hints, &ai) != 0 || ai == nullptr) {
            if (ai) freeaddrinfo(ai);
            closesocket(s); WSACleanup();
            return "{\"error\":\"cannot resolve swarm host '" + host + "'\"}";
        }
        a = *reinterpret_cast<sockaddr_in*>(ai->ai_addr);
        a.sin_port = htons((u_short)port);
        freeaddrinfo(ai);
    }
    u_long nb = 1; ioctlsocket(s, FIONBIO, &nb);
    const int cr = connect(s, (sockaddr*)&a, sizeof(a));
    if (cr != 0) {
        const int err = WSAGetLastError();
        if (err != WSAEWOULDBLOCK && err != WSAEINPROGRESS) {
            closesocket(s); WSACleanup();
            return "{\"error\":\"cannot reach swarm host " + host + ":" + std::to_string(port) + "\"}";
        }
        fd_set wf; FD_ZERO(&wf); FD_SET(s, &wf);
        timeval tv{ 3, 0 };
        if (select(0, nullptr, &wf, nullptr, &tv) <= 0) {
            closesocket(s); WSACleanup();
            return "{\"error\":\"swarm host " + host + ":" + std::to_string(port) + " timed out\"}";
        }
        int so = 0; socklen_t sl = sizeof(so);
        getsockopt(s, SOL_SOCKET, SO_ERROR, (char*)&so, &sl);
        if (so) {
            closesocket(s); WSACleanup();
            return "{\"error\":\"swarm host " + host + ":" + std::to_string(port) + " refused\"}";
        }
    }
    u_long zb = 0; ioctlsocket(s, FIONBIO, &zb);
    const DWORD tmo = (DWORD)recv_timeout_ms;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tmo, sizeof(tmo));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char*)&tmo, sizeof(tmo));
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: " + host + "\r\n"
                      "Content-Length: " + std::to_string(body.size()) + "\r\n"
                      "Connection: close\r\n\r\n" + body;
    send_all(s, req);
    std::string resp; char buf[16384];
    while (true) {
        const int n = recv(s, buf, sizeof(buf), 0);
        if (n == 0) break;
        if (n < 0) { closesocket(s); WSACleanup(); return "{\"error\":\"recv timeout/failed\"}"; }
        resp.append(buf, n);
    }
    closesocket(s); WSACleanup();
    const size_t p = resp.find("\r\n\r\n");
    return (p == std::string::npos) ? resp : resp.substr(p + 4);
}

// Extract a "key":"value" string field (values are jesc'd upstream; good enough for
// the short status fields this uses — the job spec goes through json_unesc instead).
std::string json_str_field(const std::string& r, const std::string& key) {
    const std::string pat = "\"" + key + "\":\"";
    const size_t p = r.find(pat);
    if (p == std::string::npos) return "";
    size_t v = p + pat.size(), e = v;
    while (e < r.size()) {
        if (r[e] == '\\') { e += 2; continue; }
        if (r[e] == '"') break;
        e++;
    }
    return r.substr(v, e - v);
}

std::string json_unesc(const std::string& s) {
    std::string o; o.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] != '\\' || i + 1 >= s.size()) { o += s[i]; continue; }
        const char c = s[++i];
        switch (c) {
            case 'n': o += '\n'; break;
            case 'r': o += '\r'; break;
            case 't': o += '\t'; break;
            case 'b': o += '\b'; break;
            case 'f': o += '\f'; break;
            case 'u': {
                if (i + 4 < s.size()) {
                    unsigned cp = 0;
                    for (int k = 1; k <= 4; k++) {
                        const char h = s[i + k]; cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                    }
                    i += 4;
                    if (cp < 0x80) o += (char)cp;
                    else if (cp < 0x800) { o += (char)(0xC0 | (cp >> 6)); o += (char)(0x80 | (cp & 63)); }
                    else { o += (char)(0xE0 | (cp >> 12)); o += (char)(0x80 | ((cp >> 6) & 63)); o += (char)(0x80 | (cp & 63)); }
                }
                break;
            }
            default: o += c;   // \" \\ \/ and anything unknown passes through
        }
    }
    return o;
}

// The worker's engine handle while it runs, so /api/stop can kill a same-machine
// swarm render (the client poll job has no process of its own).
HANDLE g_swarm_engine_proc = nullptr;
std::mutex g_swarm_eng_mtx;
// Run a command line, capture stdout+stderr (capped), wait. timeout_ms 0 = forever.
// proc_sink (optional): receives the child HANDLE right after spawn, cleared after.
ExecResult capture_run(const std::string& cmdline, int timeout_ms, HANDLE* proc_sink = nullptr) {
    ExecResult R;
    std::vector<char> cmdv(cmdline.begin(), cmdline.end()); cmdv.push_back('\0');
    SECURITY_ATTRIBUTES sa{ sizeof(sa), nullptr, TRUE };
    HANDLE rdp = nullptr, wdp = nullptr;
    if (!CreatePipe(&rdp, &wdp, &sa, 0)) return R;
    SetHandleInformation(wdp, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
    STARTUPINFOA si{ sizeof(si) };
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wdp; si.hStdError = wdp; si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, cmdv.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                        nullptr, exe_dir().c_str(), &si, &pi)) {
        CloseHandle(rdp); CloseHandle(wdp); return R;
    }
    CloseHandle(wdp);
    if (proc_sink) { std::lock_guard<std::mutex> lk(g_swarm_eng_mtx); *proc_sink = pi.hProcess; }
    std::thread reader([&]() {
        char buf[8192];
        while (true) {
            DWORD rd = 0;
            if (!ReadFile(rdp, buf, sizeof(buf), &rd, nullptr) || rd == 0) break;
            if (R.out.size() < OUTPUT_CAP) R.out.append(buf, rd);
        }
        CloseHandle(rdp);
    });
    const DWORD wr = WaitForSingleObject(pi.hProcess, timeout_ms > 0 ? (DWORD)timeout_ms : INFINITE);
    if (wr == WAIT_TIMEOUT) { TerminateProcess(pi.hProcess, 1); WaitForSingleObject(pi.hProcess, 5000); }
    else { DWORD code = 0; GetExitCodeProcess(pi.hProcess, &code); R.rc = (int)code; }
    reader.join();
    if (proc_sink) { std::lock_guard<std::mutex> lk(g_swarm_eng_mtx); *proc_sink = nullptr; }
    CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
    return R;
}

std::string local_ip() {   // UDP-connect trick: picks the outbound route, sends nothing
    SOCKET s = socket(AF_INET, SOCK_DGRAM, 0);
    if (s == INVALID_SOCKET) return "127.0.0.1";
    sockaddr_in a{}; a.sin_family = AF_INET; inet_pton(AF_INET, "8.8.8.8", &a.sin_addr);
    connect(s, (sockaddr*)&a, sizeof(a));
    sockaddr_in nm{}; int nl = sizeof(nm);
    getsockname(s, (sockaddr*)&nm, &nl);
    closesocket(s);
    char buf[32] = {0};
    inet_ntop(AF_INET, &nm.sin_addr, buf, sizeof(buf));
    return buf[0] ? std::string(buf) : std::string("127.0.0.1");
}

bool swarm_hosting() { return cfg_get("swarm_host", "0") == "1"; }
bool swarm_open()    { return cfg_get("swarm_open", "0") == "1"; }
int  g_serve_port = DEFAULT_PORT;

struct SwarmMember { std::string id, name, addr, state = "idle"; long long gpu_mb = 0, last_beat = 0; };
struct SwarmJob { std::string id, spec, state = "queued", worker, result_path, error; long long ts = 0; };
std::mutex g_swarm_mtx;
std::vector<SwarmMember> g_swarm_members;
std::vector<SwarmJob> g_swarm_jobs;
std::string g_swarm_worker_id, g_swarm_worker_err;
std::atomic<bool> g_swarm_stop{ false };
std::atomic<bool> g_swarm_rendering{ false };

static long long swarm_now_ms() { return (long long)GetTickCount64(); }

void swarm_mkdirs(const std::string& d) {   // CreateDirectoryA builds one level at a time
    if (d.empty()) return;
    std::string cur;
    size_t i = 0;
    // Keep the root: drive-absolute ("C:\...") or slash-absolute ("\...").
    if (d.size() > 1 && d[1] == ':')      { cur = d.substr(0, 2); i = 2; }
    else if (d[0] == '\\' || d[0] == '/') { cur = "\\";           i = 1; }
    while (i < d.size()) {
        size_t nx = d.find_first_of("\\/", i);
        if (nx == std::string::npos) nx = d.size();
        if (nx > i) {
            if (!cur.empty() && cur.back() != '\\' && cur.back() != '/') cur += "\\";
            cur += d.substr(i, nx - i);
        }
        CreateDirectoryA(cur.c_str(), nullptr);   // this prefix level
        i = nx + 1;
    }
}
std::string swarm_jobs_dir() {
    char ap[MAX_PATH] = {0};
    const DWORD n = GetEnvironmentVariableA("APPDATA", ap, MAX_PATH);
    std::string d = (n > 0 && n < MAX_PATH) ? std::string(ap) : ".";
    d += "\\ltx-strata\\swarm\\jobs";
    swarm_mkdirs(d);
    return d;
}

bool swarm_url_parts(std::string& host, int& port) {
    std::string u = cfg_get("swarm_url", "");
    if (u.empty()) return false;
    const size_t p = u.find("://");
    if (p != std::string::npos) u = u.substr(p + 3);
    const size_t sl = u.find('/');
    if (sl != std::string::npos) u = u.substr(0, sl);
    port = DEFAULT_PORT;
    const size_t c = u.find(':');
    if (c != std::string::npos) { port = std::atoi(u.c_str() + c + 1); u = u.substr(0, c); }
    host = u;
    return !host.empty() && port > 0 && port < 65536;
}

// ---- coordinator endpoints (hosting instance) ------------------------------------
void swarm_sweep_locked() {   // g_swarm_mtx held; drop members whose heartbeat is stale
    const long long now = swarm_now_ms();
    // 75 s, not 30: the render keepalive beats every 30 s, so the threshold must
    // exceed one full beat period or a live worker can be evicted mid-job (and its
    // job requeued out from under it — results then get rejected: zombie loop).
    g_swarm_members.erase(std::remove_if(g_swarm_members.begin(), g_swarm_members.end(),
        [&](const SwarmMember& m) { return now - m.last_beat > 75000; }),
        g_swarm_members.end());
    // A job assigned to a vanished worker goes back in the queue — a dead worker
    // must not strand the client forever. Live workers heartbeat busy from the
    // keepalive thread from the first second of a job, so a long render (or a
    // slow lock acquire) never looks vanished.
    for (auto& j : g_swarm_jobs) {
        if (j.state != "assigned") continue;
        bool alive = false;
        for (const auto& m : g_swarm_members) if (m.id == j.worker) alive = true;
        if (!alive) { j.state = "queued"; j.worker.clear(); j.error = "worker vanished — requeued"; }
    }
}

std::string swarm_status_json() {
    std::lock_guard<std::mutex> lk(g_swarm_mtx);
    swarm_sweep_locked();
    const long long now = swarm_now_ms();
    std::string j = "{\"hosting\":true";
    j += ",\"open\":" + std::string(swarm_open() ? "true" : "false");
    j += ",\"lan\":" + std::string(cfg_get("swarm_lan", "0") == "1" ? "true" : "false");
    j += ",\"enrolled\":" + std::string(!g_swarm_worker_id.empty() ? "true" : "false");
    j += ",\"worker_id\":\"" + jesc(g_swarm_worker_id) + "\"";
    j += ",\"worker_err\":\"" + jesc(g_swarm_worker_err) + "\"";
    j += ",\"members\":[";
    bool f = true;
    for (const auto& m : g_swarm_members) {
        if (!f) j += ","; f = false;
        j += "{\"id\":\"" + jesc(m.id) + "\",\"name\":\"" + jesc(m.name) + "\",\"addr\":\"" + jesc(m.addr) +
             "\",\"gpu_mb\":" + std::to_string(m.gpu_mb) + ",\"state\":\"" + jesc(m.state) +
             "\",\"age_s\":" + std::to_string((now - m.last_beat) / 1000) + "}";
    }
    j += "],\"jobs\":[";
    int q = 0, asg = 0, dn = 0, fl = 0;
    f = true;
    for (const auto& jb : g_swarm_jobs) {
        if (jb.state == "queued") q++; else if (jb.state == "assigned") asg++;
        else if (jb.state == "done") dn++; else if (jb.state == "failed") fl++;
        if (!f) j += ","; f = false;
        j += "{\"id\":\"" + jesc(jb.id) + "\",\"state\":\"" + jesc(jb.state) + "\",\"worker\":\"" + jesc(jb.worker) +
             "\",\"error\":\"" + jesc(jb.error) + "\",\"age_s\":" + std::to_string((now - jb.ts) / 1000) + "}";
    }
    j += "],\"queue\":{\"queued\":" + std::to_string(q) + ",\"assigned\":" + std::to_string(asg) +
         ",\"done\":" + std::to_string(dn) + ",\"failed\":" + std::to_string(fl) + "}}";
    return j;
}

std::string swarm_enroll(const std::string& body) {
    std::string name, addr; long long gpu_mb = 0;
    for (const std::string& line : split_lines(body)) {
        const size_t c = line.find(':');
        if (c == std::string::npos) continue;
        const std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "name") name = v;
        else if (k == "addr") addr = v;
        else if (k == "gpu_mb") gpu_mb = std::atoll(v.c_str());
    }
    if (name.empty()) name = "worker";
    if (addr.empty()) addr = "local";
    const std::string id = name + "@" + addr;
    std::lock_guard<std::mutex> lk(g_swarm_mtx);
    bool known = false;
    for (const auto& m : g_swarm_members) if (m.id == id) known = true;
    if (!known && g_swarm_members.size() >= 16)
        return "{\"error\":\"swarm member cap reached (16)\"}";
    for (auto& m : g_swarm_members) {
        if (m.id == id) {   // re-enroll: refresh fields + heartbeat
            m.name = name; m.addr = addr; m.gpu_mb = gpu_mb;
            m.last_beat = swarm_now_ms(); m.state = "idle";
            return "{\"ok\":true,\"worker_id\":\"" + jesc(id) + "\"}";
        }
    }
    g_swarm_members.push_back(SwarmMember{id, name, addr, "idle", gpu_mb, swarm_now_ms()});
    return "{\"ok\":true,\"worker_id\":\"" + jesc(id) + "\"}";
}

std::string swarm_heartbeat(const std::string& body) {
    std::string wid, state;
    for (const std::string& line : split_lines(body)) {
        const size_t c = line.find(':');
        if (c == std::string::npos) continue;
        const std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "worker_id") wid = v;
        else if (k == "state") state = v;
    }
    std::lock_guard<std::mutex> lk(g_swarm_mtx);
    for (auto& m : g_swarm_members) {
        if (m.id == wid) {
            m.last_beat = swarm_now_ms();
            m.state = (state == "busy") ? "busy" : "idle";
            return "{\"ok\":true}";
        }
    }
    return "{\"ok\":false,\"why\":\"unknown worker\"}";   // host restarted -> worker re-enrolls
}

std::string swarm_next(const std::string& query) {
    const std::string wid = query_param(query, "worker_id");
    std::lock_guard<std::mutex> lk(g_swarm_mtx);
    swarm_sweep_locked();
    SwarmMember* me = nullptr;
    for (auto& m : g_swarm_members) if (m.id == wid) me = &m;
    if (!me) return "{\"ok\":false,\"why\":\"unknown worker\"}";
    if (me->state == "busy") return "{\"job\":null}";
    for (auto& j : g_swarm_jobs) {
        if (j.state == "queued") {
            j.state = "assigned"; j.worker = wid; j.ts = swarm_now_ms();
            return "{\"job_id\":\"" + jesc(j.id) + "\",\"spec\":\"" + jesc(j.spec) + "\"}";
        }
    }
    return "{\"job\":null}";
}

std::string swarm_submit(const std::string& body) {
    if (!swarm_hosting()) return "{\"error\":\"this instance is not hosting a swarm\"}";
    if (!swarm_open())   return "{\"error\":\"swarm is closed — the host has to open it first\"}";
    std::lock_guard<std::mutex> lk(g_swarm_mtx);
    int inflight = 0;
    for (const auto& j : g_swarm_jobs) if (j.state == "queued" || j.state == "assigned") inflight++;
    if (inflight >= 32) return "{\"error\":\"swarm queue is full (32 in flight)\"}";
    static long long counter = 0;
    SwarmJob j;
    j.id = "j" + std::to_string(swarm_now_ms()) + "-" + std::to_string(++counter);
    j.spec = body;
    j.ts = swarm_now_ms();
    g_swarm_jobs.push_back(j);
    return "{\"job_id\":\"" + jesc(j.id) + "\"}";
}

std::string swarm_result(const std::string& query, const std::string& body) {
    const std::string jid = query_param(query, "job_id");
    const std::string wid = query_param(query, "worker_id");
    const std::string which = query_param(query, "which");
    const bool ok = query_param(query, "ok") == "1";
    std::lock_guard<std::mutex> lk(g_swarm_mtx);
    for (auto& j : g_swarm_jobs) {
        if (j.id != jid) continue;
        if (j.state != "assigned")   // results only come from the worker that claimed the job
            return "{\"error\":\"job is not in flight\"}";
        // A requeued/reassigned job must not accept a zombie upload from the old worker.
        if (!wid.empty() && wid != j.worker)
            return "{\"ok\":false,\"why\":\"job is assigned to another worker\"}";
        // Second video (original-audio overlay): uploaded BEFORE the video
        // result while the job is still "assigned", so a client that sees
        // "done" is guaranteed the file is already on the host. No state change.
        if (which == "orig") {
            if (body.empty()) return "{\"ok\":false,\"why\":\"empty file\"}";
            const std::string opath = swarm_jobs_dir() + "\\" + j.id + "\\video_orig_audio.mp4";
            swarm_mkdirs(opath.substr(0, opath.find_last_of('\\')));
            write_bytes(opath, body);
            return "{\"ok\":true}";
        }
        if (ok) {
            if (body.empty()) { j.state = "failed"; j.error = "worker uploaded an empty file"; return "{\"ok\":false}"; }
            const std::string path = swarm_jobs_dir() + "\\" + j.id + "\\video.mp4";
            swarm_mkdirs(path.substr(0, path.find_last_of('\\')));
            write_bytes(path, body);
            j.result_path = path; j.state = "done"; j.error.clear();
        } else {
            j.state = "failed";
            j.error = body.size() > 2000 ? body.substr(0, 2000) : body;
        }
        return "{\"ok\":true}";
    }
    return "{\"error\":\"unknown job\"}";
}

std::string swarm_job_status(const std::string& query) {
    const std::string jid = query_param(query, "job_id");
    std::lock_guard<std::mutex> lk(g_swarm_mtx);
    for (const auto& j : g_swarm_jobs) {
        if (j.id != jid) continue;
        const bool has_orig = file_exists_(swarm_jobs_dir() + "\\" + j.id + "\\video_orig_audio.mp4");
        return "{\"state\":\"" + jesc(j.state) + "\",\"worker\":\"" + jesc(j.worker) + "\",\"error\":\"" + jesc(j.error) +
               "\",\"has_result\":" + std::string(j.state == "done" && !j.result_path.empty() ? "true" : "false") +
               ",\"orig\":" + std::string(has_orig ? "true" : "false") + "}";
    }
    return "{\"state\":\"unknown\"}";
}

std::string swarm_requeue(const std::string& query) {
    const std::string jid = query_param(query, "job_id");
    std::lock_guard<std::mutex> lk(g_swarm_mtx);
    for (auto& j : g_swarm_jobs)
        if (j.id == jid && j.state == "assigned") { j.state = "queued"; j.worker.clear(); return "{\"ok\":true}"; }
    return "{\"ok\":false}";
}

std::string swarm_cancel(const std::string& query) {
    const std::string jid = query_param(query, "job_id");
    std::lock_guard<std::mutex> lk(g_swarm_mtx);
    for (auto& j : g_swarm_jobs)
        if (j.id == jid && j.state == "queued") { j.state = "cancelled"; return "{\"ok\":true}"; }
    return "{\"ok\":false,\"why\":\"not queued (already rendering, or finished)\"}";
}

// ---- client side: submit a clip + poll for the result ------------------------------
std::string swarm_submit_clip(const std::string& prompt, const std::string& negative,
                              const std::string& dur, const std::string& seed,
                              const std::vector<std::string>& imgs,
                              const std::string& video, const std::string& audio,
                              const std::string& steps, const std::string& refine,
                              const std::string& qblock, const std::string& tilew,
                              const std::string& chunk, const std::string& carry,
                              const std::string& res, const std::string& variant, std::string& err,
                              bool mv_trim) {
    std::string host; int port = DEFAULT_PORT;
    if (swarm_hosting()) { host = "127.0.0.1"; port = g_serve_port; }
    else if (!swarm_url_parts(host, port)) {
        err = "swarm_use is on but no coordinator is set — enable Host swarm here, or fill in the coordinator URL in the Swarm panel";
        return "";
    }
    std::string spec;
    spec += "prompt:" + b64_encode(prompt) + "\n";
    if (!negative.empty()) spec += "negative:" + b64_encode(negative) + "\n";
    spec += "duration:" + dur + "\n";
    spec += "seed:" + seed + "\n";
    auto addk = [&](const char* k, const std::string& v) { if (!v.empty()) spec += std::string(k) + ":" + v + "\n"; };
    addk("steps", steps); addk("refine", refine); addk("qblock", qblock); addk("tilew", tilew);
    addk("chunk", chunk); addk("carry", carry); addk("res", res);
    addk("variant", variant);   // per-job model variant (2.3|2.5); older workers ignore it
    if (mv_trim) spec += "trim:1\n";   // swarm-MV slices: frame-perfect trim; older workers ignore it
    // Bytes, never paths — the worker machine can't read this machine's disk.
    for (const std::string& im : imgs) {
        const size_t b1 = im.find('|');
        const std::string p = (b1 == std::string::npos) ? im : im.substr(0, b1);
        const std::string rest = (b1 == std::string::npos) ? std::string("1.0|first") : im.substr(b1 + 1);
        const std::string data = slurp_file(p);
        if (data.empty()) { err = "image not found or unreadable: " + p; return ""; }
        spec += "image:" + b64_encode(data) + "|" + rest + "\n";
    }
    if (!video.empty()) {
        const size_t vb = video.find('|');
        const std::string vp = (vb == std::string::npos) ? video : video.substr(0, vb);
        std::string vs = (vb == std::string::npos) ? std::string("1.0") : video.substr(vb + 1);
        if (vs.empty()) vs = "1.0";
        const std::string data = slurp_file(vp);
        if (data.empty()) { err = "video not found or unreadable: " + vp; return ""; }
        spec += "video:" + b64_encode(data) + "|" + vs + "\n";
    }
    if (!audio.empty()) {
        const size_t ab = audio.find('|');
        const std::string ap = (ab == std::string::npos) ? audio : audio.substr(0, ab);
        const std::string data = slurp_file(ap);
        if (data.empty()) { err = "audio not found or unreadable: " + ap; return ""; }
        const size_t sl = ap.find_last_of('\\');
        const std::string base = (sl == std::string::npos) ? ap : ap.substr(sl + 1);
        spec += "audio:" + b64_encode(data) + "\naudio_name:" + base + "\n";
    }
    // Hosting locally? Submit IN-PROCESS — the accept loop is single-threaded and
    // is busy serving THIS very request, so an HTTP call to our own port would
    // deadlock until timeout. Remote coordinators go over the wire.
    std::string r;
    if (swarm_hosting()) r = swarm_submit(spec);
    else r = http_req_to(host, port, "POST", "/api/swarm/submit", spec, 60000);
    const std::string jid = json_str_field(r, "job_id");
    if (jid.empty()) {
        err = json_str_field(r, "error");
        if (err.empty()) err = "submit failed: " + r.substr(0, 160);
        return "";
    }
    return jid;
}

// Registers a g_job entry (so the UI + /api/stop behave exactly like a local job)
// and polls the coordinator until the result is downloadable.
void swarm_poll_thread(std::string job_id, std::string run_dir) {
    int jid;
    {
        std::lock_guard<std::mutex> lk(g_job.mtx);
        g_job.id++;
        jid = g_job.id;
        g_job.running = true; g_job.gating = false; g_job.abort_gate = false;
        g_job.exit_code = -1; g_job.process = nullptr;
        g_job.cmdline = "swarm:" + job_id;
        g_job.output = "swarm: job " + job_id + " submitted — waiting for an idle GPU\n";
    }
    auto set_out = [jid](const std::string& s) {
        std::lock_guard<std::mutex> lk(g_job.mtx);
        if (g_job.id == jid) g_job.output += s;
    };
    auto finish = [jid](int code) {
        std::lock_guard<std::mutex> lk(g_job.mtx);
        if (g_job.id == jid) { g_job.running = false; g_job.exit_code = code; }
    };
    std::string host; int port = DEFAULT_PORT;
    if (swarm_hosting()) { host = "127.0.0.1"; port = g_serve_port; }
    else swarm_url_parts(host, port);
    int misses = 0;
    std::string last_state;
    bool cancelled = false, finished = false;
    while (!finished && !cancelled) {
        Sleep(3000);
        {
            std::lock_guard<std::mutex> lk(g_job.mtx);
            if (g_job.id != jid || !g_job.running || g_job.abort_gate) { cancelled = true; break; }
        }
        const std::string r = http_req_to(host, port, "GET", "/api/swarm/job?job_id=" + job_id, "", 10000);
        if (r.find("\"error\"") != std::string::npos && r.find("\"state\"") == std::string::npos) {
            if (++misses > 40) {   // ~2 minutes of coordinator silence
                set_out("swarm: coordinator unreachable — giving up (" + json_str_field(r, "error") + ")\n");
                finish(1);
                break;
            }
            set_out("swarm: coordinator unreachable, retrying...\n");
            continue;
        }
        misses = 0;
        const std::string state = json_str_field(r, "state");
        if (state != last_state) {
            last_state = state;
            if (state == "assigned") set_out("swarm: rendering on worker " + json_str_field(r, "worker") + "\n");
            else if (state == "queued") set_out("swarm: queued\n");
        }
        if (state == "done") {
            const std::string data = http_req_to(host, port, "GET", "/api/swarm/result-file?job_id=" + job_id, "", 120000);
            // Real renders are mp4 (ftyp box at offset 4); anything small/text is an
            // error response (e.g. the plain-text 404) and must NOT land in the run dir.
            const bool looks_mp4 = data.size() > 12 && data.compare(4, 4, "ftyp") == 0;
            if (!looks_mp4) {
                set_out("swarm: could not download the result — " +
                        (data.empty() ? std::string("empty response")
                                      : (data.size() < 200 ? data : data.substr(0, 120))) + "\n");
                finish(1);
            } else {
                write_bytes(run_dir + "\\video.mp4", data);
                write_bytes(run_dir + "\\swarm_job.txt",
                            "swarm job " + job_id + " rendered on worker " + json_str_field(r, "worker") + "\n");
                set_out("swarm: DONE -> " + run_dir + "\\video.mp4 (" + std::to_string(data.size()) + " bytes)\n");
                // Second video (original-audio overlay): the worker uploads it
                // BEFORE the video result, so "done" guarantees it is on the host.
                if (r.find("\"orig\":true") != std::string::npos) {
                    const std::string odata = http_req_to(host, port, "GET",
                        "/api/swarm/result-file?job_id=" + job_id + "&which=orig", "", 120000);
                    if (odata.size() > 12 && odata.compare(4, 4, "ftyp") == 0) {
                        write_bytes(run_dir + "\\video_orig_audio.mp4", odata);
                        set_out("swarm: second video (original audio) -> " + run_dir +
                                "\\video_orig_audio.mp4 (" + std::to_string(odata.size()) + " bytes)\n");
                    } else {
                        set_out("swarm: WARNING - second video unavailable (" + std::to_string(odata.size()) + " bytes)\n");
                    }
                }
                finish(0);
            }
            finished = true;
        } else if (state == "failed" || state == "cancelled" || state == "unknown") {
            set_out("swarm: " + state +
                    (state == "failed" ? ": " + json_str_field(r, "error") : "") +
                    (state == "unknown" ? " — the coordinator lost the job (restart?); resubmit" : "") + "\n");
            finish(1);
            finished = true;
        }
    }
    if (cancelled) {
        http_req_to(host, port, "POST", "/api/swarm/cancel?job_id=" + job_id, "", 8000);
        set_out("swarm: cancelled client-side (a job already rendering on a worker will finish on its own)\n");
        finish(130);
    }
}

// Aggregator for a swarm music video: polls the N slice jobs, downloads each
// result into run_dir\slices\, then concatenates + muxes the original audio via
// the engine's --mv-concat. Stop/abort cancels the still-pending slice jobs.
void swarm_mv_poll_thread(std::string run_dir, std::vector<std::pair<int, std::string>> jobs, std::string audio_path) {
    int jid;
    {
        std::lock_guard<std::mutex> lk(g_job.mtx);
        g_job.id++;
        jid = g_job.id;
        g_job.running = true; g_job.gating = false; g_job.abort_gate = false;
        g_job.exit_code = -1; g_job.process = nullptr;
        const size_t bs = run_dir.find_last_of('\\');
        g_job.cmdline = "swarm-mv:" + run_dir.substr(bs == std::string::npos ? 0 : bs + 1);
        g_job.output = "swarm mv: " + std::to_string(jobs.size()) + " slice job(s) submitted — waiting for workers\n";
    }
    auto set_out = [jid](const std::string& s) {
        std::lock_guard<std::mutex> lk(g_job.mtx);
        if (g_job.id == jid) g_job.output += s;
    };
    auto finish = [jid](int code) {
        std::lock_guard<std::mutex> lk(g_job.mtx);
        if (g_job.id == jid) { g_job.running = false; g_job.exit_code = code; }
    };
    std::string host; int port = DEFAULT_PORT;
    if (swarm_hosting()) { host = "127.0.0.1"; port = g_serve_port; }
    else if (!swarm_url_parts(host, port)) {
        set_out("swarm mv: no coordinator — giving up\n");
        finish(1);
        return;
    }
    std::vector<bool> done(jobs.size(), false);
    int completed = 0;
    bool aborted = false, failed = false;
    std::string fail_msg, failed_jid;
    while (!aborted && !failed && completed < (int)jobs.size()) {
        { std::lock_guard<std::mutex> lk(g_job.mtx);
          if (g_job.id != jid || !g_job.running || g_job.abort_gate) aborted = true; }
        if (aborted) break;
        for (size_t i = 0; i < jobs.size() && !failed; i++) {
            if (done[i]) continue;
            const std::string r = http_req_to(host, port, "GET", "/api/swarm/job?job_id=" + jobs[i].second, "", 15000);
            const std::string state = json_str_field(r, "state");
            if (state == "done") {
                const std::string data = http_req_to(host, port, "GET",
                    "/api/swarm/result-file?job_id=" + jobs[i].second, "", 120000);
                if (data.size() > 12 && data.compare(4, 4, "ftyp") == 0) {
                    char nm[16];
                    std::snprintf(nm, sizeof(nm), "%03d", jobs[i].first);
                    write_bytes(run_dir + "\\slices\\slice_" + nm + ".mp4", data);
                    done[i] = true; completed++;
                    set_out("swarm mv: slice " + std::to_string(jobs[i].first + 1) + "/" +
                            std::to_string(jobs.size()) + " done (" + std::to_string(data.size()) +
                            " bytes) — " + std::to_string(completed) + "/" + std::to_string(jobs.size()) + " complete\n");
                } else {
                    failed = true;
                    failed_jid = jobs[i].second;
                    fail_msg = "slice " + std::to_string(jobs[i].first) + " result unreadable (" +
                               std::to_string(data.size()) + " bytes)";
                }
            } else if (state == "failed") {
                failed = true;
                failed_jid = jobs[i].second;
                fail_msg = "slice " + std::to_string(jobs[i].first) +
                           " failed on the worker: " + json_str_field(r, "error");
            }
            // queued / assigned → keep waiting (a vanished worker's job is requeued by the sweep)
        }
        if (failed || aborted) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(3000));
    }
    if (failed || aborted) {
        int left = 0;
        for (size_t i = 0; i < jobs.size(); i++) {
            if (done[i] || (failed && jobs[i].second == failed_jid)) continue;
            http_req_to(host, port, "POST", "/api/swarm/cancel?job_id=" + jobs[i].second, "", 8000);
            left++;
        }
        if (failed)
            set_out("swarm mv: FAILED — " + fail_msg +
                    (left ? "\n" + std::to_string(left) + " other slice job(s) stopped — queued ones cancelled; a rendering one finishes on its own\n"
                          : "\n"));
        else
            set_out("swarm mv: cancelled — " + std::to_string(left) +
                    " slice job(s) stopped — queued ones cancelled; a rendering one finishes on its own\n");
        finish(failed ? 1 : 130);
        return;
    }
    // All slices in — write the final manifest, then let the engine concat + mux.
    {
        FILE* f = std::fopen((run_dir + "\\swarm_mv_final.txt").c_str(), "wb");
        if (!f) { set_out("swarm mv: cannot write the final manifest\n"); finish(1); return; }
        for (const auto& p : jobs) {
            char nm[16];
            std::snprintf(nm, sizeof(nm), "%03d", p.first);
            std::fprintf(f, "%s\\slices\\slice_%s.mp4\n", run_dir.c_str(), nm);
        }
        if (!audio_path.empty()) std::fprintf(f, "orig:%s\n", audio_path.c_str());
        std::fclose(f);
    }
    set_out("swarm mv: all " + std::to_string(jobs.size()) + " slices in — concatenating...\n");
    const std::string cmd = quote_win(exe_path()) + " --mv-concat " + quote_win(run_dir);
    const ExecResult er = capture_run(cmd, 0, &g_swarm_engine_proc);   // /api/stop can kill the concat
    std::error_code ec;
    const std::string fin = run_dir + "\\video.mp4";
    if (er.rc == 0 && std::filesystem::exists(fin) && std::filesystem::file_size(fin, ec) > 0) {
        set_out("swarm mv: DONE -> " + fin + " (" +
                std::to_string((long long)std::filesystem::file_size(fin, ec)) + " bytes)\n");
        const std::string og = run_dir + "\\video_orig_audio.mp4";
        if (std::filesystem::exists(og))
            set_out("swarm mv: second video (original audio) -> " + og + "\n");
        finish(0);
    } else {
        set_out("swarm mv: concat FAILED (engine exit " + std::to_string(er.rc) + ")\n");
        finish(1);
    }
}

// ---- worker side: enroll, heartbeat, pull jobs, render, upload ---------------------
struct SwarmSpec {
    std::string prompt, negative, dur = "5", seed = "42";
    std::string audio, audio_name, video, video_str = "1.0";
    std::vector<std::pair<std::string, std::string>> imgs;   // (b64-decoded bytes, "strength|pos")
    std::string steps, refine, qblock, tilew, chunk, carry, res;
    std::string variant;   // per-job model variant (2.3|2.5); empty -> worker's cfg
    bool trim = false;     // swarm-MV slice: drop the +1 chain frame (frame-perfect slices)
};
SwarmSpec parse_swarm_spec(const std::string& spec) {
    SwarmSpec s;
    for (const std::string& line : split_lines(spec)) {
        const size_t c = line.find(':');
        if (c == std::string::npos) continue;
        const std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "prompt") s.prompt = b64_decode(v);
        else if (k == "negative") s.negative = b64_decode(v);
        else if (k == "duration") s.dur = v;
        else if (k == "seed") s.seed = v;
        else if (k == "audio") s.audio = b64_decode(v);
        else if (k == "audio_name") s.audio_name = v;
        else if (k == "video") {
            const size_t b = v.find('|');
            s.video = b64_decode(v.substr(0, b));
            s.video_str = (b == std::string::npos) ? "1.0" : v.substr(b + 1);
        } else if (k == "image") {
            const size_t b = v.find('|');
            s.imgs.push_back({ b64_decode(v.substr(0, b)),
                               (b == std::string::npos) ? std::string("1.0|first") : v.substr(b + 1) });
        }
        else if (k == "steps") s.steps = v;
        else if (k == "refine") s.refine = v;
        else if (k == "qblock") s.qblock = v;
        else if (k == "tilew") s.tilew = v;
        else if (k == "chunk") s.chunk = v;
        else if (k == "carry") s.carry = v;
        else if (k == "res") s.res = v;
        else if (k == "variant") s.variant = v;
        else if (k == "trim") s.trim = (v == "1" || v == "true");
    }
    return s;
}

void swarm_worker_loop(int port) {
    // Always spawned: swarm_enroll is a RUNTIME toggle (the Swarm panel checkbox
    // takes effect without a restart). Off -> step down (the host sweeps us via
    // the TTL); on -> (re-)enroll. Coordinator resolution lives IN the loop, and
    // no early return ever kills the thread — fixing the URL at runtime works.
    char cn[MAX_COMPUTERNAME_LENGTH + 1] = {0};
    DWORD cnl = MAX_COMPUTERNAME_LENGTH + 1;
    GetComputerNameA(cn, &cnl);
    std::string name = cfg_get("swarm_name", "");
    if (name.empty()) name = cn;
    const std::string addr = local_ip();
    std::string wid;
    long long gpu_mb = 0;
    while (!g_swarm_stop) {
        if (cfg_get("swarm_enroll", "0") != "1") {
            if (!wid.empty()) { wid.clear(); g_swarm_worker_id.clear(); g_swarm_worker_err.clear(); }
            Sleep(3000);
            continue;
        }
        std::string host; int cport = DEFAULT_PORT;
        if (swarm_hosting()) { host = "127.0.0.1"; cport = port; }
        else if (!swarm_url_parts(host, cport)) {
            g_swarm_worker_err = "swarm_enroll is on but no coordinator URL is set (Swarm panel)";
            Sleep(5000);
            continue;
        }
        if (wid.empty()) {   // (re-)enroll — also the self-heal path after a host restart
            if (gpu_mb == 0) {   // driver telemetry only (nvidia-smi) — never spins up a CUDA context
                const ExecResult ger = capture_run(quote_win("nvidia-smi") +
                                                   " --query-gpu=memory.total --format=csv,noheader,nounits", 15000);
                if (ger.rc == 0 && !ger.out.empty()) gpu_mb = std::atoll(ger.out.c_str());
            }
            const std::string body = "name:" + name + "\naddr:" + addr + "\ngpu_mb:" + std::to_string(gpu_mb) + "\n";
            const std::string r = http_req_to(host, cport, "POST", "/api/swarm/enroll", body, 10000);
            wid = json_str_field(r, "worker_id");
            if (wid.empty()) {
                g_swarm_worker_err = "enroll failed: " + r.substr(0, 140);
                Sleep(15000);
                continue;
            }
            g_swarm_worker_id = wid;
            g_swarm_worker_err.clear();
        }
        bool local_busy = false;
        { std::lock_guard<std::mutex> lk(g_job.mtx);
          // A swarm CLIENT poll job occupies g_job too — it is not a local GPU
          // render, and on a host+worker+client box it must not block pickup
          // (that would self-deadlock the single-machine swarm).
          local_busy = g_job.running && g_job.cmdline.rfind("swarm:", 0) != 0 &&
                               g_job.cmdline.rfind("swarm-mv:", 0) != 0; }
        const std::string hbr = http_req_to(host, cport, "POST", "/api/swarm/heartbeat",
                                            "worker_id:" + wid + "\nstate:" + (local_busy ? "busy" : "idle") + "\n", 8000);
        if (hbr.find("unknown worker") != std::string::npos) { wid.clear(); continue; }
        if (local_busy) { Sleep(2000); continue; }   // the user's own job owns the GPU first
        const std::string r = http_req_to(host, cport, "GET", "/api/swarm/next?worker_id=" + wid, "", 10000);
        const std::string jid = json_str_field(r, "job_id");
        if (jid.empty()) { Sleep(2000); continue; }
        const size_t p2 = r.find("\"spec\":\"");
        const std::string spec = (p2 == std::string::npos) ? "" : json_unesc(r.substr(p2 + 8, r.rfind("\"}") - (p2 + 8)));
        if (spec.empty()) { http_req_to(host, cport, "POST", "/api/swarm/requeue?job_id=" + jid, "", 8000); continue; }
        // Claim the render slot BEFORE the (potentially slow) lock acquire: the
        // keepalive then heartbeats busy from the first second, so the sweep can
        // never mistake a waiting render for a dead worker, and start_job refuses
        // new local jobs while we prepare.
        g_swarm_rendering = true;
        std::thread lock_keepalive([host, cport, wid]() {
            // FIRST beat immediately: the sweep evicts at 30 s of silence, and a
            // heartbeat that only starts after Sleep(30000) races the eviction —
            // that race requeued a job mid-render and put the worker in a
            // re-pickup loop (results rejected once the job left "assigned").
            http_req_to(host, cport, "POST", "/api/swarm/heartbeat",
                        "worker_id:" + wid + "\nstate:busy\n", 8000);
            while (g_swarm_rendering.load()) {
                Sleep(30000);
                if (!g_swarm_rendering.load()) break;
                gpu_refresh();   // no-op unless we hold the lock — safe pre-acquire
                // Keep the membership fresh + honestly busy while we wait/render —
                // the worker loop itself is blocked here and can't heartbeat.
                http_req_to(host, cport, "POST", "/api/swarm/heartbeat",
                            "worker_id:" + wid + "\nstate:busy\n", 8000);
            }
        });
        lock_keepalive.detach();
        // Local GPU safety: the canonical gpu-orch lock, exactly like a user job —
        // other apps see the GPU is busy; if it's held elsewhere, requeue honestly.
        std::string gate_log;
        if (!gpu_acquire(gate_log, 120, false)) {
            g_swarm_rendering = false;
            http_req_to(host, cport, "POST", "/api/swarm/requeue?job_id=" + jid, "", 8000);
            Sleep(5000);
            continue;
        }
        // Materialize the job dir, then run the NORMAL engine CLI (no special mode).
        SwarmSpec ss = parse_swarm_spec(spec);
        const std::string jobdir = swarm_jobs_dir() + "\\" + jid;
        swarm_mkdirs(jobdir);
        write_bytes(jobdir + "\\meta.txt", spec);   // self-documenting run dir
        write_bytes(jobdir + "\\prompt.txt", ss.prompt);
        write_bytes(jobdir + "\\negative_gui.txt", ss.negative);
        std::vector<std::string> img_paths;
        for (size_t i = 0; i < ss.imgs.size(); i++) {
            const std::string p = jobdir + "\\pin_" + std::to_string(i) + ".png";
            write_bytes(p, ss.imgs[i].first);
            img_paths.push_back(p);
        }
        std::string audio_path;
        if (!ss.audio.empty()) {
            std::string ext = ".wav";
            const size_t dot = ss.audio_name.find_last_of('.');
            if (dot != std::string::npos && dot + 1 < ss.audio_name.size()) ext = ss.audio_name.substr(dot);
            audio_path = jobdir + "\\audio" + ext;
            write_bytes(audio_path, ss.audio);
        }
        std::string video_path;
        if (!ss.video.empty()) { video_path = jobdir + "\\v2v_input.mp4"; write_bytes(video_path, ss.video); }
        auto fail_job = [&](const std::string& msg) {
            http_req_to(host, cport, "POST", "/api/swarm/result?job_id=" + jid + "&ok=0&worker_id=" + wid, msg, 10000);
        };
        // Model paths are the WORKER's own config — a worker missing its models
        // fails the job with a plain message instead of spawning a doomed engine.
        // Per-job variant: the client's resolved variant wins; empty falls back to
        // the worker's cfg (older clients never sent it). Mirrors do_generate.
        if (ss.variant.empty()) ss.variant = cfg_get("variant", "2.3");
        const bool v25 = (ss.variant == "2.5");
        std::string gemma3_orig = model_path("gemma3");
        std::string gemma = model_path("gemma3"), textproj = model_path("textproj"),
                        gguf = model_path("gguf"), lora = model_path("lora"),
                        ups = model_path("ups"), vaev = model_path("vaev"), vaee = model_path("vaee");
        if (v25) {
            gemma = model_path("gemma4"); textproj = model_path("gemma4");
            gguf = model_path("gguf25");  ups  = model_path("ups25");
            vaev = model_path("vaev25");  vaee = model_path("vaee25");
            lora.clear();   // 2.5 distilled GGUF is self-contained
        }
        std::string missing;
        if (!file_exists_(gemma))    missing += v25 ? "gemma4; " : "gemma3; ";
        if (!file_exists_(textproj)) missing += "textproj; ";
        if (!file_exists_(gguf))     missing += "DiT GGUF; ";
        if (!file_exists_(ups))      missing += "ups scaler; ";
        if (!file_exists_(vaev))     missing += "video VAE; ";
        if (!file_exists_(vaee))     missing += "audio VAE; ";
        if (!missing.empty()) {
            fail_job("worker is missing model files: " + missing);
        } else {
            std::vector<std::string> args = { "--generate", gemma, textproj, jobdir + "\\prompt.txt", jobdir,
                                               gguf, ups, vaev, vaee, lora, ss.seed, ss.dur };
            for (size_t i = 0; i < ss.imgs.size(); i++) {
                const size_t b = ss.imgs[i].second.find('|');
                std::string s   = (b == std::string::npos) ? ss.imgs[i].second : ss.imgs[i].second.substr(0, b);
                std::string pos = (b == std::string::npos) ? std::string("first") : ss.imgs[i].second.substr(b + 1);
                if (s.empty())   s = "1.0";     // same defaults the local path uses
                if (pos.empty()) pos = "first";
                args.push_back(img_paths[i]);
                args.push_back(s);
                args.push_back(pos);
            }
            if (!video_path.empty()) { args.push_back("--video"); args.push_back(video_path); args.push_back(ss.video_str); }
            if (!audio_path.empty()) { args.push_back("--audio"); args.push_back(audio_path); }
            auto addk = [&](const char* f, const std::string& v) { if (!v.empty()) { args.push_back(f); args.push_back(v); } };
            addk("--steps", ss.steps); addk("--refine-steps", ss.refine); addk("--qblock", ss.qblock);
            addk("--tile-w", ss.tilew); addk("--chunk", ss.chunk); addk("--carry", ss.carry); addk("--res", ss.res);
            if (ss.trim) args.push_back("--trim-last-frame");   // swarm-MV slices only
            if (v25) { args.push_back("--variant"); args.push_back("2.5"); args.push_back("--tok"); args.push_back(gemma3_orig); }
            std::string cmd = quote_win(exe_path());
            for (auto& a : args) { cmd += " "; cmd += quote_win(a); }
            const ExecResult er = capture_run(cmd, 0, &g_swarm_engine_proc);   // renders outlast any sane timeout; /api/stop kills it
            const std::string mp4 = jobdir + "\\video.mp4";
            if (er.rc == 0 && file_exists_(mp4)) {
                // Second video FIRST (original-audio overlay): the host accepts
                // it while the job is still "assigned", so a client that sees
                // "done" is guaranteed the file is already there — no race.
                const std::string orig = jobdir + "\\video_orig_audio.mp4";
                if (file_exists_(orig)) {
                    const std::string odata = slurp_file(orig);
                    if (!odata.empty())
                        http_req_to(host, cport, "POST",
                                    "/api/swarm/result?job_id=" + jid + "&ok=1&which=orig&worker_id=" + wid,
                                    odata, 300000);
                }
                const std::string data = slurp_file(mp4);
                http_req_to(host, cport, "POST", "/api/swarm/result?job_id=" + jid + "&ok=1&worker_id=" + wid, data, 300000);
            } else {
                std::string tail = er.out.size() > 1500 ? er.out.substr(er.out.size() - 1500) : er.out;
                fail_job("engine exit " + std::to_string(er.rc) + ": " + tail);
            }
        }
        g_swarm_rendering = false;
        gpu_release();
        gpu_publish("idle", 0, false);
        Sleep(1000);
    }
    g_swarm_worker_id.clear();
}

// ================================================================ STORYBOARD ==
// Music-video storyboard: the song is split into chunks (engine --split-audio),
// each chunk's first/middle/last picture slots can be filled by upload OR
// generated with FLUX.2 Klein (native backend, --no-cpu-fallback so a busy GPU
// is a clean error, never a CPU burn), chunks render INDIVIDUALLY with live
// status (monitor / control / re-render any subset), continuity can chain each
// rendered chunk's last frame into the next chunk's first pin (or keep the
// first-image pins as-is), and the final concat reuses the tested --mv-concat
// path: frame-perfect slices + ONE continuous original-audio overlay. State is
// file-based under <run>\storyboard\ — survives restarts, inspectable, and
// every step is plain HTTP so an agent (mequavamp / MEQUAVIS) can drive it.

std::atomic<bool> g_sb_busy{false};        // one storyboard render at a time
std::atomic<bool> g_sb_stop{false};        // cooperative stop between chunks
HANDLE g_sb_proc = nullptr;                // engine child of the running render
std::mutex g_sb_mtx;                       // guards g_sb_proc

static bool sb_safe_run(const std::string& run) {
    return !run.empty() && run.find("..") == std::string::npos &&
           run.find('/') == std::string::npos && run.find('\\') == std::string::npos &&
           run.find(':') == std::string::npos;
}
static std::string sb_root(const std::string& run) { return exe_dir() + "\\output\\" + run + "\\storyboard"; }
static std::string sb_chunks_dir(const std::string& run) { return sb_root(run) + "\\chunks"; }
static std::string sb_chunk_dir(const std::string& run, int i) {
    return sb_chunks_dir(run) + "\\" + std::to_string(i);
}
static std::string sb_read_trim(const std::string& p) {
    std::string s = slurp_file(p);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}
static std::string sb_tail(const std::string& s, size_t n = 300) {
    if (s.size() <= n) return s;
    return "..." + s.substr(s.size() - n);
}
static std::string sb_norm_lf(const std::string& s) {
    std::string np; np.reserve(s.size());
    for (char c : s) if (c != '\r') np.push_back(c);
    return np;
}
// chunks.txt line "<i>\t<sec>\t<wav>" -> facts for chunk i
static bool sb_chunk_facts(const std::string& run, int i, std::string* sec, std::string* wav) {
    const std::string man = sb_read_trim(sb_root(run) + "\\chunks\\chunks.txt");
    size_t pos = 0;
    while (pos < man.size()) {
        size_t nl = man.find('\n', pos);
        std::string line = man.substr(pos, (nl == std::string::npos ? man.size() : nl) - pos);
        pos = (nl == std::string::npos) ? man.size() : nl + 1;
        if (line.empty()) continue;
        size_t t1 = line.find('\t');
        if (t1 == std::string::npos) continue;
        size_t t2 = line.find('\t', t1 + 1);
        if (t2 == std::string::npos) continue;
        if (std::atoi(line.substr(0, t1).c_str()) != i) continue;
        *sec = line.substr(t1 + 1, t2 - t1 - 1);
        *wav = line.substr(t2 + 1);
        return true;
    }
    return false;
}
static int sb_chunk_count(const std::string& run) {
    const std::string man = sb_read_trim(sb_root(run) + "\\chunks\\chunks.txt");
    int n = 0; size_t pos = 0;
    while (pos < man.size()) {
        size_t nl = man.find('\n', pos);
        std::string line = man.substr(pos, (nl == std::string::npos ? man.size() : nl) - pos);
        pos = (nl == std::string::npos) ? man.size() : nl + 1;
        if (!line.empty()) n++;
    }
    return n;
}
static std::string sb_slot_file(const std::string& cd, const std::string& slot) {
    for (const char* ext : {".png", ".jpg", ".jpeg", ".bmp", ".webp"}) {
        const std::string p = cd + "\\" + slot + ext;
        if (std::filesystem::exists(p)) return p;
    }
    return "";
}
static void sb_clear_slot(const std::string& cd, const std::string& slot) {
    for (const char* ext : {".png", ".jpg", ".jpeg", ".bmp", ".webp"}) {
        std::error_code ec;
        std::filesystem::remove(cd + "\\" + slot + ext, ec);
    }
}

// ---- POST /api/storyboard/split ----
std::string do_storyboard_split(const std::string& body) {
    std::string audio, mode = "seg:45", prompt, continuity = "first", chunk_sec;
    for (const std::string& line : split_lines(body)) {
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        const std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "audio") audio = v;
        else if (k == "mode") mode = v;
        else if (k == "prompt") prompt = v;
        else if (k == "continuity") continuity = v;
        else if (k == "chunk") chunk_sec = v;
    }
    // time:<total seconds> = LONG VIDEO mode: no song, chunked by TIME (not audio),
    // chained generation, video-only final. chunk:<sec> (the UI duration field) sets
    // the chunk length, default 5 s.
    const bool is_time = (mode.rfind("time:", 0) == 0);
    if (!is_time && mode.rfind("seg:", 0) != 0 && mode.rfind("even:", 0) != 0)
        return "{\"ok\":false,\"error\":\"mode must be seg:<seconds>, even:<N>, or time:<total seconds>\"}";
    if (mode.rfind("seg:", 0) == 0 && !(std::atof(mode.c_str() + 4) > 0))
        return "{\"ok\":false,\"error\":\"chunk seconds must be greater than 0\"}";
    double time_total = 0.0;
    if (is_time) {
        time_total = std::atof(mode.c_str() + 5);
        if (!(time_total > 0)) return "{\"ok\":false,\"error\":\"time mode: total seconds must be greater than 0\"}";
    }
    if (is_time) {
        audio.clear();   // long video: no song, video-only final
    } else {
        if (audio.empty()) {   // default: whatever mequavamp (or the UI) staged
            std::lock_guard<std::mutex> lk(g_staged_mtx);
            audio = g_staged_path;
        }
        if (audio.empty())
            return "{\"ok\":false,\"error\":\"no audio - stage a song from mequavamp or pick an audio file\"}";
        if (!file_exists_(audio))
            return "{\"ok\":false,\"error\":\"audio not found: " + jesc(audio) + "\"}";
    }
    // The run folder says what this video IS: variant + continuity mode + chunk length
    // (owner: "folder names should say what we chose, 2.3 or 2.5, fully storyboard
    // mode or single pic continuity etc").
    std::string vtag = (cfg_get("variant", "2.3") == "2.5") ? "v25" : "v23";
    std::string ctag = (continuity == "chain") ? "chain" : (continuity == "reuse") ? "reuse" : "storyboard";
    std::string mtag;
    if (mode.rfind("seg:", 0) == 0) mtag = "seg" + mode.substr(4) + "s";
    else if (mode.rfind("even:", 0) == 0) mtag = "even" + mode.substr(5) + "way";
    else if (is_time) mtag = "time" + mode.substr(5) + "s";
    else mtag = "custom";
    { std::string clean; for (char ch : mtag) if ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') || ch == '_') clean += ch; mtag = clean; }
    const std::string run_dir = make_run_dir(vtag + "_" + ctag + "_" + mtag);
    const size_t sl = run_dir.find_last_of('\\');
    const std::string run = (sl == std::string::npos) ? run_dir : run_dir.substr(sl + 1);
    const std::string sb = sb_root(run), ch = sb_chunks_dir(run);
    CreateDirectoryA(sb.c_str(), nullptr);
    CreateDirectoryA(ch.c_str(), nullptr);
    write_bytes(sb + "\\audio.txt", audio);
    write_bytes(sb + "\\mode.txt", mode);
    write_bytes(sb + "\\prompt.txt", sb_norm_lf(prompt));
    write_bytes(sb + "\\continuity.txt", (continuity == "chain" || continuity == "reuse") ? continuity : "first");
    // Self-describing run: what this video IS (mode, continuity, prompt, song) —
    // so a folder of runs never leaves you guessing which test produced what.
    {
        std::tm lt{}; std::time_t now = std::time(nullptr); localtime_s(&lt, &now);
        char tbuf[64]; std::strftime(tbuf, sizeof(tbuf), "%Y-%m-%d %H:%M", &lt);
        const std::string mode_txt = (continuity == "chain")
            ? "CHAIN mode - each chunk's first frame continues from the previous chunk's last frame (continuous)"
            : (continuity == "reuse")
                ? "REUSE mode - ONE global start image feeds every chunk's first frame"
                : "PER-CHUNK (storyboard) mode - every chunk has its own first/middle/last images";
        const std::string run_kind = is_time ? "LONG VIDEO RUN (no song - time-chunked chained generation, video-only)" : "MUSIC VIDEO RUN";
        const std::string song_line = is_time ? "song: (none - video only)\n" : ("song: " + audio + "\n");
        const std::string final_line = is_time
            ? "final video: video.mp4 (picture only - no audio)\n"
            : "final videos: video.mp4 (picture) + video_orig_audio.mp4 (picture + full song, one continuous overlay)\n";
        write_bytes(sb + "\\RUN_INFO.txt",
            run_kind + "\ncreated: " + std::string(tbuf) + "\n" +
            "mode: " + mode_txt + "\nchunk length: " + mode + "\ntotal: " + sb_read_trim(sb + "\\total.txt") + " s\n" +
            song_line + "storyboard prompt: " + prompt + "\n" + final_line);
    }
    if (is_time) {
        // Time-based long video: no song, no ffmpeg. Chunk length from the chunk: param
        // (the UI duration field), default 5 s. Write the SAME manifest --split-audio
        // produces ("<sec>\t<wav>", wav empty) — the common parser below builds chunks.
        double cs = chunk_sec.empty() ? 5.0 : std::atof(chunk_sec.c_str());
        if (!(cs > 0)) cs = 5.0;
        const int nchunks = (int)(time_total / cs + 0.999999);   // ceil
        std::ofstream man(ch + "\\swarm_mv_slices.txt", std::ios::binary);
        double remaining = time_total;
        for (int ci = 0; ci < nchunks && remaining > 0.5; ci++) {
            double sec = (cs < remaining) ? cs : remaining;
            int isec = (int)(sec + 0.5);            // whole seconds (engine renders whole-second chunks)
            if (isec < 1) break;
            man << isec << "\t\n";
            remaining -= isec;
        }
        man.close();
    } else {
        const std::string cmd = quote_win(exe_path()) + " --split-audio " + quote_win(audio) +
                                " " + quote_win(ch) + " " + quote_win(mode);
        const ExecResult er = capture_run(cmd, 180000, nullptr);
        if (er.rc != 0)
            return "{\"ok\":false,\"error\":\"split failed: " + jesc(sb_tail(er.out)) + "\"}";
    }
    // manifest -> chunks.txt ("<i>\t<sec>\t<wav>"), echo the chunk list
    std::vector<std::string> chunks_json;
    double total = 0.0;
    {
        const std::string man = sb_read_trim(ch + "\\swarm_mv_slices.txt");
        std::ofstream cf(ch + "\\chunks.txt", std::ios::binary);
        int i = 0; size_t pos = 0;
        while (pos < man.size()) {
            size_t nl = man.find('\n', pos);
            std::string line = man.substr(pos, (nl == std::string::npos ? man.size() : nl) - pos);
            pos = (nl == std::string::npos) ? man.size() : nl + 1;
            while (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            const std::string sec_s = line.substr(0, tab), wav = line.substr(tab + 1);
            cf << i << "\t" << sec_s << "\t" << wav << "\n";
            CreateDirectoryA(sb_chunk_dir(run, i).c_str(), nullptr);   // frames/status/video live here
            total += std::atof(sec_s.c_str());
            chunks_json.push_back("{\"i\":" + std::to_string(i) + ",\"sec\":" + sec_s +
                                  ",\"wav\":\"" + jesc(wav) + "\"}");
            i++;
        }
    }
    if (chunks_json.empty())
        return "{\"ok\":false,\"error\":\"split produced no chunks\"}";
    char tot[32]; snprintf(tot, sizeof(tot), "%.3f", total);
    write_bytes(sb + "\\total.txt", tot);
    std::string out = "{\"ok\":true,\"run\":\"" + run + "\",\"total\":" + tot + ",\"chunks\":[";
    for (size_t i = 0; i < chunks_json.size(); i++) { if (i) out += ","; out += chunks_json[i]; }
    out += "]}";
    return out;
}

// ---- GET /api/storyboard?run= ----
std::string do_storyboard_get(const std::string& query) {
    std::string run = query_param(query, "run");
    if (run.empty()) {
        // No run given = the LATEST storyboard (timestamped dir names sort
        // chronologically) — the UI reopens where the user left off, on any browser.
        std::error_code ec;
        std::string best;
        for (auto& e : std::filesystem::directory_iterator(exe_dir() + "\\output", ec)) {
            if (!e.is_directory()) continue;
            const std::string sbp = e.path().string() + "\\storyboard";
            if (std::filesystem::is_directory(sbp)) {
                const std::string n = e.path().filename().string();
                if (n > best) best = n;
            }
        }
        run = best;
    }
    if (run.empty()) return "{\"ok\":false,\"error\":\"no storyboards yet\"}";
    if (!sb_safe_run(run)) return "{\"ok\":false,\"error\":\"bad run\"}";
    const std::string sb = sb_root(run);
    if (!std::filesystem::is_directory(sb)) return "{\"ok\":false,\"error\":\"no storyboards yet\"}";
    const std::string rf_abs = sb_slot_file(sb + "\\chunks\\root", "first");
    std::string rf_rel;
    if (!rf_abs.empty()) rf_rel = "root/" + std::filesystem::path(rf_abs).filename().string();
    std::string out = "{\"ok\":true,\"run\":\"" + jesc(run) +
        "\",\"audio\":\"" + jesc(sb_read_trim(sb + "\\audio.txt")) +
        "\",\"prompt\":\"" + jesc(sb_read_trim(sb + "\\prompt.txt")) +
        "\",\"continuity\":\"" + jesc(sb_read_trim(sb + "\\continuity.txt")) +
        "\",\"mode\":\"" + jesc(sb_read_trim(sb + "\\mode.txt")) +
        "\",\"total\":\"" + jesc(sb_read_trim(sb + "\\total.txt")) +
        "\",\"reuse_first\":\"" + jesc(rf_rel) +
        "\",\"auto\":\"" + jesc(sb_read_trim(sb + "\\auto_status.txt")) +
        "\",\"genall\":\"" + jesc(sb_read_trim(sb + "\\genall_status.txt")) +
        "\",\"rendering\":" + (g_sb_busy.load() ? "true" : "false") + ",\"chunks\":[";
    const std::string man = sb_read_trim(sb + "\\chunks\\chunks.txt");
    size_t pos = 0; bool first = true; int guard = 0;
    while (pos < man.size() && guard++ < 4096) {
        size_t nl = man.find('\n', pos);
        std::string line = man.substr(pos, (nl == std::string::npos ? man.size() : nl) - pos);
        pos = (nl == std::string::npos) ? man.size() : nl + 1;
        if (line.empty()) continue;
        std::string sec, wav;
        size_t t1 = line.find('\t');
        size_t t2 = (t1 == std::string::npos) ? std::string::npos : line.find('\t', t1 + 1);
        if (t1 == std::string::npos || t2 == std::string::npos) continue;
        const int i = std::atoi(line.substr(0, t1).c_str());
        sec = line.substr(t1 + 1, t2 - t1 - 1);
        wav = line.substr(t2 + 1);
        const std::string cd = sb_chunk_dir(run, i);
        std::string status = sb_read_trim(cd + "\\status.txt");
        if (status.empty()) status = "pending";
        const std::string first_f = sb_slot_file(cd, "first"), middle_f = sb_slot_file(cd, "middle"),
                        last_f = sb_slot_file(cd, "last"), chain_f = sb_slot_file(cd, "chain_first"),
                        lastframe_f = sb_slot_file(cd, "lastframe");
        auto rel = [&](const std::string& abs) -> std::string {
            if (abs.empty()) return "";
            const size_t k = abs.find_last_of('\\');
            return (k == std::string::npos) ? abs : abs.substr(k + 1);
        };
        if (!first) out += ",";
        first = false;
        out += "{\"i\":" + std::to_string(i) + ",\"sec\":\"" + jesc(sec) + "\",\"wav\":\"" + jesc(wav) +
            "\",\"status\":\"" + jesc(status) +
            "\",\"video\":" + (std::filesystem::exists(cd + "\\video.mp4") ? "\"video.mp4\"" : "null") +
            ",\"first\":\"" + rel(first_f) + "\",\"middle\":\"" + rel(middle_f) + "\",\"last\":\"" + rel(last_f) +
            "\",\"chain_first\":\"" + rel(chain_f) + "\",\"lastframe\":\"" + rel(lastframe_f) +
            "\",\"prompt\":\"" + jesc(sb_read_trim(cd + "\\prompt.txt")) +
            "\",\"source\":\"" + jesc(sb_read_trim(cd + "\\source.txt")) +
            "\",\"seed\":\"" + jesc(sb_read_trim(cd + "\\used_seed.txt")) +
            "\",\"error\":\"" + jesc(sb_tail(sb_read_trim(cd + "\\error.txt"), 200)) + "\"}";
    }
    out += "]}";
    return out;
}

// ---- POST /api/storyboard/frame ---- (set/clear one picture slot)
std::string do_storyboard_frame(const std::string& body) {
    std::string run, slot, action = "set", path, name, data, chunk_s;
    for (const std::string& line : split_lines(body)) {
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        const std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "run") run = v;
        else if (k == "chunk") chunk_s = v;
        else if (k == "slot") slot = v;
        else if (k == "action") action = v;
        else if (k == "path") path = v;
        else if (k == "name") name = v;
        else if (k == "data") data = v;
    }
    // chunk "root" = the shared start image of reuse mode (chunks\root\first.*)
    const bool is_root = (chunk_s == "root");
    const int chunk = std::atoi(chunk_s.c_str());
    if (!sb_safe_run(run) || (!is_root && chunk < 0)) return "{\"ok\":false,\"error\":\"bad run/chunk\"}";
    if (slot != "first" && slot != "middle" && slot != "last")
        return "{\"ok\":false,\"error\":\"slot must be first, middle or last\"}";
    std::string cd;
    if (is_root) {
        cd = sb_root(run) + "\\chunks\\root";
        std::filesystem::create_directories(cd);
    } else {
        cd = sb_chunk_dir(run, chunk);
        if (!std::filesystem::is_directory(cd)) return "{\"ok\":false,\"error\":\"no such chunk\"}";
    }
    if (action == "clear") { sb_clear_slot(cd, slot); return "{\"ok\":true}"; }
    std::string bytes, ext = ".png";
    if (!data.empty()) {
        bytes = b64_decode(data);
        size_t dot = name.find_last_of('.');
        if (dot != std::string::npos && dot + 1 < name.size()) ext = "." + name.substr(dot + 1);
    } else {
        if (path.empty() || !file_exists_(path)) return "{\"ok\":false,\"error\":\"image not found\"}";
        bytes = slurp_file(path);
        size_t dot = path.find_last_of('.');
        if (dot != std::string::npos && dot + 1 < path.size()) ext = "." + path.substr(dot + 1);
    }
    if (bytes.empty()) return "{\"ok\":false,\"error\":\"empty image\"}";
    if (ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".bmp" && ext != ".webp")
        return "{\"ok\":false,\"error\":\"unsupported image type\"}";
    sb_clear_slot(cd, slot);
    write_bytes(cd + "\\" + slot + ext, bytes);
    return "{\"ok\":true,\"slot\":\"" + slot + "\",\"file\":\"" + slot + ext + "\"}";
}

// ---- POST /api/storyboard/chunk ---- (per-chunk prompt override / pinned seed)
std::string do_storyboard_chunk(const std::string& body) {
    std::string run, prompt, seed, source;
    bool has_prompt = false;
    int chunk = -1;
    for (const std::string& line : split_lines(body)) {
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        const std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "run") run = v;
        else if (k == "chunk") chunk = std::atoi(v.c_str());
        else if (k == "prompt") { prompt = v; has_prompt = true; }
        else if (k == "seed") seed = v;
        else if (k == "source") source = v;
    }
    if (!sb_safe_run(run) || chunk < 0) return "{\"ok\":false,\"error\":\"bad run/chunk\"}";
    const std::string cd = sb_chunk_dir(run, chunk);
    if (!std::filesystem::is_directory(cd)) return "{\"ok\":false,\"error\":\"no such chunk\"}";
    if (has_prompt) write_bytes(cd + "\\prompt.txt", sb_norm_lf(prompt));
    if (!seed.empty()) write_bytes(cd + "\\seed.txt", seed);
    // per-chunk first-frame source: "default" | "own" | "prev" | "<chunk index>"
    if (!source.empty()) write_bytes(cd + "\\source.txt", sb_norm_lf(source));
    return "{\"ok\":true}";
}

// ---- POST /api/storyboard/genframe ---- (FLUX.2 Klein native, one slot image)
std::string do_storyboard_genframe(const std::string& body) {
    std::string run, slot, prompt, chunk_s;
    for (const std::string& line : split_lines(body)) {
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        const std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "run") run = v;
        else if (k == "chunk") chunk_s = v;
        else if (k == "slot") slot = v;
        else if (k == "prompt") prompt = v;
    }
    // chunk "root" = the shared start image of reuse mode (chunks\root\first.*)
    const bool is_root = (chunk_s == "root");
    const int chunk = std::atoi(chunk_s.c_str());
    if (!sb_safe_run(run) || (!is_root && chunk < 0)) return "{\"ok\":false,\"error\":\"bad run/chunk\"}";
    if (slot != "first" && slot != "middle" && slot != "last")
        return "{\"ok\":false,\"error\":\"slot must be first, middle or last\"}";
    std::string cd;
    if (is_root) {
        cd = sb_root(run) + "\\chunks\\root";
        std::filesystem::create_directories(cd);
    } else {
        cd = sb_chunk_dir(run, chunk);
        if (!std::filesystem::is_directory(cd)) return "{\"ok\":false,\"error\":\"no such chunk\"}";
    }
    if (prompt.empty()) prompt = sb_read_trim(cd + "\\prompt.txt");
    if (prompt.empty()) prompt = sb_read_trim(sb_root(run) + "\\prompt.txt");
    if (prompt.empty())
        return "{\"ok\":false,\"error\":\"no prompt - describe the frame (chunk prompt or storyboard prompt)\"}";
    const std::string te  = cfg_get("klein_te",  "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\text_encoders\\qwen_3_4b.safetensors");
    const std::string dit = cfg_get("klein_dit", "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\diffusion_models\\flux-2-klein-4b.safetensors");
    const std::string vae = cfg_get("klein_vae", "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\vae\\flux2-vae.safetensors");
    const std::string tok = cfg_get("klein_tokdir", "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\comfy\\text_encoders\\qwen25_tokenizer");
    const std::string pf = cd + "\\gen_prompt.txt";
    write_bytes(pf, sb_norm_lf(prompt));
    std::mt19937 rng((unsigned)(std::chrono::steady_clock::now().time_since_epoch().count() ^ GetCurrentProcessId()));
    const long long seed = (long long)(rng() % 2000000000) + 1;
    const std::string outbmp = cd + "\\" + slot + ".bmp";
    sb_clear_slot(cd, slot);
    // 768x432 = 16:9 (both /16), 4 steps — a storyboard frame, not a poster.
    // --no-cpu-fallback: busy/failed GPU is a clean error, never a CPU burn.
    const std::string cmd = quote_win(exe_path()) + " --flux2-klein " + quote_win(te) + " " +
        quote_win(dit) + " " + quote_win(vae) + " " + quote_win(tok) + " " + quote_win(pf) + " " +
        std::to_string(seed) + " 4 768 432 " + quote_win(outbmp) + " --no-cpu-fallback";
    std::string gate_log; bool held = false;
    if (!orch_gate(gate_log, false, held))
        return "{\"ok\":false,\"error\":\"GPU busy (orchestrator): " + jesc(gate_log.substr(0, 160)) + "\"}";
    const ExecResult er = capture_run(cmd, 600000, nullptr);
    if (held) orch_release(gate_log);
    if (er.rc != 0 || !file_exists_(outbmp))
        return "{\"ok\":false,\"error\":\"" + jesc(sb_tail(er.out, 240)) + "\"}";
    return "{\"ok\":true,\"slot\":\"" + slot + "\",\"file\":\"" + slot + ".bmp\",\"seed\":" +
           std::to_string(seed) + "}";
}

// ---- render thread: chunks one by one, live status files ----
static void sb_render_thread(std::string run, std::vector<int> targets, bool v25,
                             std::string gemma, std::string textproj, std::string gguf,
                             std::string lora, std::string ups, std::string vaev, std::string vaee,
                             std::string gemma3_orig, std::string steps, std::string body_seed) {
    // Orchestrator gate: hold the GPU (and mequavamp's queue) for the WHOLE render
    // so the ACE worker can't collide with us — the storyboard path used to bypass
    // this (gpu-orch state said "idle" while chunks rendered). Re-entry is safe
    // (owner == ltx-strata acquires instantly), so genframe/genall nesting is fine.
    std::string gate_log;
    bool held = false;
    if (!orch_gate(gate_log, false, held)) {
        for (int gi : targets) {
            write_bytes(sb_chunk_dir(run, gi) + "\\status.txt", "failed");
            write_bytes(sb_chunk_dir(run, gi) + "\\error.txt", "GPU busy — orchestrator gate timed out (mequavamp/ACE has the card)");
        }
        return;
    }
    const std::string sb = sb_root(run);
    const std::string continuity = sb_read_trim(sb + "\\continuity.txt");
    const std::string gprompt = sb_read_trim(sb + "\\prompt.txt");
    for (size_t ti = 0; ti < targets.size(); ti++) {
        const int i = targets[ti];
        const std::string cd = sb_chunk_dir(run, i);
        if (g_sb_stop.load()) { write_bytes(cd + "\\status.txt", "cancelled"); continue; }
        std::string sec, wav;
        if (!sb_chunk_facts(run, i, &sec, &wav)) { write_bytes(cd + "\\status.txt", "failed");
            write_bytes(cd + "\\error.txt", "chunk not in manifest"); continue; }
        write_bytes(cd + "\\status.txt", "rendering");
        { std::error_code ec; std::filesystem::remove(cd + "\\error.txt", ec); }
        std::string cpr = sb_read_trim(cd + "\\prompt.txt");
        const std::string prompt = cpr.empty() ? gprompt : cpr;
        if (prompt.empty()) { write_bytes(cd + "\\status.txt", "failed");
            write_bytes(cd + "\\error.txt", "no prompt for this chunk"); continue; }
        write_bytes(cd + "\\render_prompt.txt", sb_norm_lf(prompt));
        std::string used_seed = sb_read_trim(cd + "\\seed.txt");
        if (used_seed.empty() && !body_seed.empty()) used_seed = body_seed;
        if (used_seed.empty()) {
            std::mt19937 rng((unsigned)(std::chrono::steady_clock::now().time_since_epoch().count() ^ (i + 1) * 2654435761u));
            used_seed = std::to_string((long long)(rng() % 2000000000) + 1);
        }
        write_bytes(cd + "\\used_seed.txt", used_seed);
        if (!file_exists_(wav)) { write_bytes(cd + "\\status.txt", "failed");
            write_bytes(cd + "\\error.txt", "chunk wav missing: " + wav); continue; }
        // argv mirrors the swarm worker builder exactly (same engine contract)
        std::vector<std::string> args = { "--generate", gemma, textproj, cd + "\\render_prompt.txt", cd,
                                          gguf, ups, vaev, vaee, lora, used_seed, sec };
        for (const char* slot : {"first", "middle", "last"}) {
            const std::string f = sb_slot_file(cd, slot);
            if (!f.empty()) { args.push_back(f); args.push_back("1.0"); args.push_back(slot); }
        }
        // Per-chunk first-frame source (the "extend from" choice, source.txt):
        //   unset/"default" -> mode default (chain feeds from the previous chunk,
        //                      reuse feeds from the global start image)
        //   "own"           -> the chunk's own first image only; never extended
        //   "prev"          -> extend from the PREVIOUS chunk's last frame
        //   "N"             -> extend from chunk N's last frame
        // An explicit source pin is added AFTER the chunk's own pins, so it wins
        // frame 0 (that IS the handoff); "own" suppresses chain/reuse feeding.
        const std::string srcm = sb_read_trim(cd + "\\source.txt");
        const bool explicit_src = (srcm == "own" || srcm == "prev" ||
                                   (!srcm.empty() && srcm[0] >= '0' && srcm[0] <= '9'));
        int ext_from = -1;
        if (srcm == "prev") ext_from = i - 1;
        else if (!srcm.empty() && srcm[0] >= '0' && srcm[0] <= '9') ext_from = std::atoi(srcm.c_str());
        else if (!explicit_src && continuity == "chain" && i > 0 && sb_slot_file(cd, "first").empty())
            ext_from = i - 1;
        if (ext_from >= 0) {
            const std::string from_dir = sb_chunk_dir(run, ext_from);
            std::string cf = sb_slot_file(from_dir, "chain_first");
            if (cf.empty()) cf = sb_slot_file(from_dir, "lastframe");
            if (!cf.empty()) { args.push_back(cf); args.push_back("1.0"); args.push_back("first"); }
        }
        // reuse mode: one global start image feeds EVERY chunk's first frame
        // (skipped when the chunk explicitly says "own")
        if (continuity == "reuse" && !explicit_src && sb_slot_file(cd, "first").empty()) {
            const std::string rf = sb_slot_file(sb + "\\chunks\\root", "first");
            if (!rf.empty()) { args.push_back(rf); args.push_back("1.0"); args.push_back("first"); }
        }
        // No-audio long-video chunks carry an empty wav — only pass --audio when there
        // is a real slice (the music-video path always has one, so this is a no-op there).
        if (!wav.empty() && file_exists_(wav)) { args.push_back("--audio"); args.push_back(wav); }
        args.push_back("--video-only");   // pieces stay video-only; the original-audio
                                          // overlay happens once on the FINAL concat
        args.push_back("--trim-last-frame"); // drop the +1 chain-handoff frame so each
                                             // piece is EXACTLY D seconds — concat timeline
                                             // == audio timeline, zero drift (same fix the
                                             // full-MV mode uses; proven frame-perfect there)
        if (!steps.empty()) { args.push_back("--steps"); args.push_back(steps); }
        if (v25) { args.push_back("--variant"); args.push_back("2.5"); args.push_back("--tok"); args.push_back(gemma3_orig); }
        std::string cmd = quote_win(exe_path());
        for (auto& a : args) { cmd += " "; cmd += quote_win(a); }
        {
            std::lock_guard<std::mutex> lk(g_sb_mtx);
            const ExecResult er = capture_run(cmd, 0, &g_sb_proc);   // renders outlast any timeout; stop kills it
            const std::string mp4 = cd + "\\video.mp4";
            if (er.rc == 0 && file_exists_(mp4)) {
                write_bytes(cd + "\\status.txt", "done");
                if (continuity == "chain" && ti + 1 < targets.size()) {
                    // handoff: last frame of chunk i -> chain_first of chunk i+1
                    const std::string lf = cd + "\\lastframe.png";
                    const std::string lfcmd = quote_win(exe_path()) + " --last-frame " +
                        quote_win(mp4) + " " + quote_win(lf);
                    capture_run(lfcmd, 60000, nullptr);
                    if (file_exists_(lf)) {
                        const std::string ncd = sb_chunk_dir(run, targets[ti + 1]);
                        sb_clear_slot(ncd, "chain_first");
                        std::error_code ec;
                        std::filesystem::copy_file(lf, ncd + "\\chain_first.png",
                                                   std::filesystem::copy_options::overwrite_existing, ec);
                    }
                }
            } else {
                write_bytes(cd + "\\status.txt", g_sb_stop.load() ? "cancelled" : "failed");
                write_bytes(cd + "\\error.txt", sb_tail(er.out, 400));
            }
        }
    }
    if (held) orch_release(gate_log);
}

// ---- POST /api/storyboard/render ----
// Variant-aware model resolution — one source of truth for the render path and
// the auto pipeline (mirrors do_generate / the worker builder exactly).
struct SbModels {
    bool v25 = false;
    std::string gemma, textproj, gguf, lora, ups, vaev, vaee, gemma3_orig, missing;
};
static SbModels sb_resolve_models() {
    SbModels m;
    m.v25 = (cfg_get("variant", "2.3") == "2.5");
    m.gemma3_orig = model_path("gemma3");
    m.gemma = model_path("gemma3"); m.textproj = model_path("textproj");
    m.gguf = model_path("gguf"); m.lora = model_path("lora");
    m.ups = model_path("ups"); m.vaev = model_path("vaev"); m.vaee = model_path("vaee");
    if (m.v25) {
        m.gemma = model_path("gemma4"); m.textproj = model_path("gemma4");
        m.gguf = model_path("gguf25"); m.ups = model_path("ups25");
        m.vaev = model_path("vaev25"); m.vaee = model_path("vaee25");
        m.lora.clear();
    }
    if (!file_exists_(m.gemma))    m.missing += m.v25 ? "gemma4; " : "gemma3; ";
    if (!file_exists_(m.textproj)) m.missing += "textproj; ";
    if (!file_exists_(m.gguf))     m.missing += "DiT GGUF; ";
    if (!file_exists_(m.ups))      m.missing += "ups scaler; ";
    if (!file_exists_(m.vaev))     m.missing += "video VAE; ";
    if (!file_exists_(m.vaee))     m.missing += "audio VAE; ";
    return m;
}

std::string do_storyboard_render(const std::string& body) {
    std::string run, continuity, steps, seed, chunk_s = "all";
    for (const std::string& line : split_lines(body)) {
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        const std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "run") run = v;
        else if (k == "chunk") chunk_s = v;
        else if (k == "continuity") continuity = v;
        else if (k == "steps") steps = v;
        else if (k == "seed") seed = v;
    }
    if (!sb_safe_run(run)) return "{\"ok\":false,\"error\":\"bad run\"}";
    const std::string sb = sb_root(run);
    if (!std::filesystem::is_directory(sb)) return "{\"ok\":false,\"error\":\"no such storyboard\"}";
    if (!continuity.empty())
        write_bytes(sb + "\\continuity.txt", (continuity == "chain" || continuity == "reuse") ? continuity : "first");
    const int n = sb_chunk_count(run);
    if (n <= 0) return "{\"ok\":false,\"error\":\"no chunks - split the audio first\"}";
    std::vector<int> targets;
    if (chunk_s == "all" || chunk_s.empty()) { for (int i = 0; i < n; i++) targets.push_back(i); }
    else {
        const int i = std::atoi(chunk_s.c_str());
        if (i < 0 || i >= n) return "{\"ok\":false,\"error\":\"chunk out of range\"}";
        targets.push_back(i);
    }
    // model paths — variant-aware, exactly like do_generate / the worker builder
    const SbModels M = sb_resolve_models();
    if (!M.missing.empty())
        return "{\"ok\":false,\"error\":\"Missing model files - fix them in Settings: " + jesc(M.missing) + "\"}";
    bool expect = false;
    if (!g_sb_busy.compare_exchange_strong(expect, true))
        return "{\"ok\":false,\"error\":\"a storyboard render is already running\"}";
    g_sb_stop.store(false);
    std::thread([run, targets, M, steps, seed]() {
        sb_render_thread(run, targets, M.v25, M.gemma, M.textproj, M.gguf, M.lora, M.ups,
                         M.vaev, M.vaee, M.gemma3_orig, steps, seed);
        g_sb_busy.store(false);
    }).detach();
    return "{\"ok\":true,\"started\":true,\"chunks\":" + std::to_string(targets.size()) + "}";
}

// ---- POST /api/storyboard/stop ----
std::string do_storyboard_stop(const std::string& /*body*/) {
    g_sb_stop.store(true);
    {
        // NEVER block the (single-threaded) accept loop here. The render thread holds
        // g_sb_mtx for the WHOLE capture_run (~2 min/chunk), so a blocking lock in
        // /stop would wedge the server — every later request gets connection-refused
        // (hit this live: /stop mid-render killed the board). Try-lock instead: kill
        // the engine if we can grab the mutex (between chunks = instant); otherwise the
        // render thread sees g_sb_stop at the next chunk boundary and cancels the rest.
        std::unique_lock<std::mutex> lk(g_sb_mtx, std::try_to_lock);
        if (lk.owns_lock() && g_sb_proc) TerminateProcess(g_sb_proc, 1);
    }
    return "{\"ok\":true}";
}

// ---- POST /api/storyboard/chainframe ---- (manual last-frame handoff)
std::string do_storyboard_chainframe(const std::string& body) {
    std::string run, apply;
    int chunk = -1;
    for (const std::string& line : split_lines(body)) {
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        const std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "run") run = v;
        else if (k == "chunk") chunk = std::atoi(v.c_str());
        else if (k == "apply") apply = v;
    }
    if (!sb_safe_run(run) || chunk < 0) return "{\"ok\":false,\"error\":\"bad run/chunk\"}";
    const std::string cd = sb_chunk_dir(run, chunk);
    const std::string mp4 = cd + "\\video.mp4";
    if (!file_exists_(mp4)) return "{\"ok\":false,\"error\":\"chunk not rendered yet\"}";
    const std::string lf = cd + "\\lastframe.png";
    { std::error_code ec; std::filesystem::remove(lf, ec); }
    const std::string cmd = quote_win(exe_path()) + " --last-frame " + quote_win(mp4) + " " + quote_win(lf);
    const ExecResult er = capture_run(cmd, 60000, nullptr);
    if (er.rc != 0 || !file_exists_(lf))
        return "{\"ok\":false,\"error\":\"extract failed: " + jesc(sb_tail(er.out, 160)) + "\"}";
    if (apply == "1") {
        const std::string ncd = sb_chunk_dir(run, chunk + 1);
        if (!std::filesystem::is_directory(ncd))
            return "{\"ok\":false,\"error\":\"no next chunk to apply to\"}";
        sb_clear_slot(ncd, "chain_first");
        std::error_code ec;
        std::filesystem::copy_file(lf, ncd + "\\chain_first.png",
                                   std::filesystem::copy_options::overwrite_existing, ec);
        return "{\"ok\":true,\"applied\":\"chain_first\",\"chunk\": " + std::to_string(chunk + 1) + "}";
    }
    return "{\"ok\":true,\"lastframe\":\"lastframe.png\"}";
}

// ---- POST /api/storyboard/concat ---- (ALL chunks rendered -> --mv-concat)
std::string do_storyboard_concat(const std::string& body) {
    std::string run;
    for (const std::string& line : split_lines(body)) {
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        if (line.substr(0, c) == "run") run = line.substr(c + 1);
    }
    if (!sb_safe_run(run)) return "{\"ok\":false,\"error\":\"bad run\"}";
    const std::string sb = sb_root(run);
    if (!std::filesystem::is_directory(sb)) return "{\"ok\":false,\"error\":\"no such storyboard\"}";
    const std::string audio = sb_read_trim(sb + "\\audio.txt");
    const bool have_audio = !audio.empty() && file_exists_(audio);
    // No audio (long-video time mode) -> video-only final: omit the orig: line so
    // --mv-concat produces just video.mp4 (picture), no second overlay video.
    const int n = sb_chunk_count(run);
    std::vector<std::string> slices;
    std::vector<std::string> missing;
    for (int i = 0; i < n; i++) {
        const std::string mp4 = sb_chunk_dir(run, i) + "\\video.mp4";
        if (file_exists_(mp4)) slices.push_back(mp4);
        else missing.push_back(std::to_string(i));
    }
    // A music video concat is only frame-perfect when EVERY chunk is present —
    // skipping one would desync the whole timeline against the audio overlay.
    if (!missing.empty())
        return "{\"ok\":false,\"error\":\"chunks not rendered yet: " + [&]{
            std::string s; for (size_t i = 0; i < missing.size(); i++) { if (i) s += ", "; s += missing[i]; } return s;
        }() + " - render them first\"}";
    if (slices.empty()) return "{\"ok\":false,\"error\":\"nothing to concat\"}";
    const std::string run_dir = exe_dir() + "\\output\\" + run;
    std::string man = run_dir + "\\swarm_mv_final.txt";
    {
        std::ofstream f(man, std::ios::binary);
        for (auto& s : slices) f << s << "\n";
        if (have_audio) f << "orig:" << audio << "\n";
    }
    const std::string cmd = quote_win(exe_path()) + " --mv-concat " + quote_win(run_dir);
    const ExecResult er = capture_run(cmd, 300000, nullptr);
    if (er.rc != 0)
        return "{\"ok\":false,\"error\":\"concat failed: " + jesc(sb_tail(er.out)) + "\"}";
    return std::string("{\"ok\":true,\"video\":\"video.mp4\",\"orig\":") +
           (have_audio ? "\"video_orig_audio.mp4\"" : "null") + "}";
}

// ---- POST /api/storyboard/auto ---- (one-shot agentic pipeline)
// One call runs the whole music video: split the staged song into chunks,
// Klein-generate whatever images the mode needs, render every chunk (chain
// handoff / reuse pins included), then concat with the full original audio.
// Progress lands in <run>\storyboard\auto_status.txt — GET /api/storyboard
// surfaces it as "auto". /api/storyboard/stop cancels it.
std::string do_storyboard_auto(const std::string& body) {
    std::string audio, mode = "seg:5", continuity = "first", prompt, gen = "auto", do_render = "1", do_concat = "1", chunk_sec;
    for (const std::string& line : split_lines(body)) {
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        const std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "audio") audio = v;
        else if (k == "mode") mode = v;
        else if (k == "continuity") continuity = v;
        else if (k == "prompt") prompt = v;
        else if (k == "gen") gen = v;
        else if (k == "render") do_render = v;
        else if (k == "concat") do_concat = v;
        else if (k == "chunk") chunk_sec = v;
    }
    bool expect = false;
    if (!g_sb_busy.compare_exchange_strong(expect, true))
        return "{\"ok\":false,\"error\":\"a storyboard render is already running\"}";
    g_sb_stop.store(false);
    std::thread([audio, mode, continuity, prompt, gen, do_render, do_concat, chunk_sec]() {
        auto set_status = [](const std::string& run, const std::string& s) {
            write_bytes(sb_root(run) + "\\auto_status.txt", s);
        };
        // 1. split (audio defaults to whatever is staged; time: mode needs chunk:)
        std::string sb_body = "mode:" + mode + "\ncontinuity:" + continuity + "\nprompt:" + prompt;
        if (!audio.empty()) sb_body += "\naudio:" + audio;
        if (!chunk_sec.empty()) sb_body += "\nchunk:" + chunk_sec;
        const std::string sp = do_storyboard_split(sb_body);
        size_t rp = sp.find("\"run\":\"");
        if (rp == std::string::npos) {
            g_sb_busy.store(false);
            std::printf("auto: split failed: %s\n", sp.c_str());
            return;
        }
        rp += 7;
        const size_t re = sp.find('"', rp);
        const std::string run = sp.substr(rp, re - rp);
        set_status(run, "split: " + run);
        const int n = sb_chunk_count(run);
        // 2. Klein-generate what the mode needs: reuse -> the global start image,
        //    chain -> chunk 1's first, per-chunk -> every chunk's first. gen=none skips.
        if (gen == "auto" || gen == "1") {
            std::vector<std::pair<std::string, std::string>> slots;
            if (continuity == "reuse") slots.push_back({ "root", "first" });
            else if (continuity == "chain") slots.push_back({ "0", "first" });
            else for (int i = 0; i < n; i++) slots.push_back({ std::to_string(i), "first" });
            for (const auto& sl : slots) {
                if (g_sb_stop.load()) break;
                const std::string gr = do_storyboard_genframe("run:" + run + "\nchunk:" + sl.first + "\nslot:" + sl.second);
                set_status(run, "gen " + sl.first + "/" + sl.second + ": " + gr.substr(0, 70));
            }
        }
        if (g_sb_stop.load()) { set_status(run, "STOPPED"); g_sb_busy.store(false); return; }
        // 3. render every chunk inline (auto holds g_sb_busy for the whole pipeline)
        if (do_render == "1" || do_render == "auto") {
            const SbModels M = sb_resolve_models();
            if (!M.missing.empty()) {
                set_status(run, "FAILED: missing models: " + M.missing);
                g_sb_busy.store(false);
                return;
            }
            std::vector<int> targets;
            for (int i = 0; i < n; i++) targets.push_back(i);
            sb_render_thread(run, targets, M.v25, M.gemma, M.textproj, M.gguf, M.lora, M.ups,
                             M.vaev, M.vaee, M.gemma3_orig, "", "");
            if (g_sb_stop.load()) { set_status(run, "STOPPED"); g_sb_busy.store(false); return; }
            int done = 0;
            for (int i = 0; i < n; i++)
                if (sb_read_trim(sb_chunk_dir(run, i) + "\\status.txt") == "done") done++;
            if (done < n) {
                set_status(run, "FAILED: only " + std::to_string(done) + "/" + std::to_string(n) + " chunks rendered");
                g_sb_busy.store(false);
                return;
            }
            // 4. concat with the full original audio
            if (do_concat == "1" || do_concat == "auto") {
                const std::string cr = do_storyboard_concat("run:" + run);
                set_status(run, cr.find("\"ok\":true") != std::string::npos
                    ? "DONE: " + cr.substr(0, 160) : "concat failed: " + cr.substr(0, 160));
            } else set_status(run, "DONE (render only, " + std::to_string(done) + " chunks)");
        } else set_status(run, "DONE (setup only)");
        g_sb_busy.store(false);
    }).detach();
    return "{\"ok\":true,\"started\":true}";
}

// ---- POST /api/storyboard/genall ---- (image-first: fill the slots before any video)
// Generates the chosen slot type(s) for EVERY chunk with Klein, sequentially, so
// you can see base images in all the slots first — pick, clear, regenerate — and
// only then render the video. Progress in <run>/storyboard/genall_status.txt
// (surfaced by GET /api/storyboard as "genall"); /api/storyboard/stop cancels.
std::string do_storyboard_genall(const std::string& body) {
    std::string run, slots = "first";
    for (const std::string& line : split_lines(body)) {
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        const std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "run") run = v;
        else if (k == "slots") slots = v;
    }
    if (!sb_safe_run(run)) return "{\"ok\":false,\"error\":\"bad run\"}";
    const std::string sb = sb_root(run);
    if (!std::filesystem::is_directory(sb)) return "{\"ok\":false,\"error\":\"no such storyboard\"}";
    std::vector<std::string> slot_list;
    if (slots == "all") slot_list = { "first", "middle", "last" };
    else {
        for (const char* s : { "first", "middle", "last" })
            if (slots.find(s) != std::string::npos) slot_list.push_back(s);
    }
    if (slot_list.empty()) return "{\"ok\":false,\"error\":\"slots must be first, middle, last or all\"}";
    const int n = sb_chunk_count(run);
    if (n <= 0) return "{\"ok\":false,\"error\":\"no chunks - split the audio first\"}";
    bool expect = false;
    if (!g_sb_busy.compare_exchange_strong(expect, true))
        return "{\"ok\":false,\"error\":\"a storyboard render is already running\"}";
    std::thread([run, slot_list, n]() {
        std::string gate_log; bool held = false;
        if (!orch_gate(gate_log, false, held)) {
            write_bytes(sb_root(run) + "\\genall_status.txt", "FAILED: GPU busy — orchestrator gate timed out");
            g_sb_busy.store(false);
            return;
        }
        const int total = (int)slot_list.size() * n;
        int done = 0, ok = 0;
        write_bytes(sb_root(run) + "\\genall_status.txt", "starting (0/" + std::to_string(total) + ")");
        for (int i = 0; i < n && !g_sb_stop.load(); i++) {
            for (const auto& slot : slot_list) {
                if (g_sb_stop.load()) break;
                const std::string gr = do_storyboard_genframe("run:" + run + "\nchunk:" + std::to_string(i) + "\nslot:" + slot);
                done++;
                if (gr.find("\"ok\":true") != std::string::npos) ok++;
                write_bytes(sb_root(run) + "\\genall_status.txt",
                    std::to_string(done) + "/" + std::to_string(total) + " done (" + std::to_string(ok) +
                    " ok) - chunk " + std::to_string(i + 1) + "/" + std::to_string(n) + " " + slot);
            }
        }
        write_bytes(sb_root(run) + "\\genall_status.txt",
            g_sb_stop.load() ? "STOPPED" : "DONE (" + std::to_string(ok) + "/" + std::to_string(total) + " images)");
        if (held) orch_release(gate_log);
        g_sb_busy.store(false);
    }).detach();
    return "{\"ok\":true,\"started\":true,\"images\":" + std::to_string((long)slot_list.size() * n) + "}";
}

// ---- POST /api/storyboard/import-video ---- (load a finished video back in)
// Splits the source video along the run's chunk timeline and installs each piece
// as chunks/<i>/video.mp4 (status done). From there any single chunk can be
// re-rendered over the top (or left as-is) and the whole thing re-concat'd —
// "import the finished video, fix the one chunk I didn't like, rebuild".
// Pieces are re-encoded video-only 24 fps (engine settings) so the concat stays
// stream-copy clean. The source must cover the full timeline; a short source is
// a plain error, never a silent partial import.
static std::string sb_find_ffmpeg() {
    const char* cands[] = {
        "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\.venv\\Lib\\site-packages\\imageio_ffmpeg\\binaries\\ffmpeg-win-x86_64-v9.0.2.exe",
        "ffmpeg",
    };
    for (const char* c : cands) {
        std::string f(c);
        if (f != "ffmpeg" && !std::filesystem::exists(f)) continue;
        return f;
    }
    return "";
}

std::string do_storyboard_import_video(const std::string& body) {
    std::string run, video, name, data;
    for (const std::string& line : split_lines(body)) {
        size_t c = line.find(':');
        if (c == std::string::npos) continue;
        const std::string k = line.substr(0, c), v = line.substr(c + 1);
        if (k == "run") run = v;
        else if (k == "video") video = v;
        else if (k == "name") name = v;
        else if (k == "data") data = v;
    }
    if (!sb_safe_run(run)) return "{\"ok\":false,\"error\":\"bad run\"}";
    const std::string sb = sb_root(run);
    if (!std::filesystem::is_directory(sb)) return "{\"ok\":false,\"error\":\"no such storyboard\"}";
    bool expect = false;
    if (!g_sb_busy.compare_exchange_strong(expect, true))
        return "{\"ok\":false,\"error\":\"a storyboard render is already running\"}";
    // stage the source (server-side path, or base64 upload like audio-import)
    std::string src = video;
    if (!data.empty()) {
        std::string bytes = b64_decode(data);
        if (bytes.empty()) { g_sb_busy.store(false); return "{\"ok\":false,\"error\":\"empty video\"}"; }
        src = exe_dir() + "\\uploads\\import_vid_" + std::to_string(GetTickCount64()) + ".mp4";
        write_bytes(src, bytes);
    }
    if (src.empty() || !file_exists_(src)) { g_sb_busy.store(false); return "{\"ok\":false,\"error\":\"video not found\"}"; }
    const std::string ff = sb_find_ffmpeg();
    if (ff.empty()) { g_sb_busy.store(false); return "{\"ok\":false,\"error\":\"no ffmpeg found\"}"; }
    // timeline from chunks.txt
    std::vector<std::pair<int, double>> tl;
    {
        const std::string man = sb_read_trim(sb + "\\chunks\\chunks.txt");
        size_t pos = 0;
        while (pos < man.size()) {
            size_t nl = man.find('\n', pos);
            std::string line = man.substr(pos, (nl == std::string::npos ? man.size() : nl) - pos);
            pos = (nl == std::string::npos) ? man.size() : nl + 1;
            size_t t1 = line.find('\t'); if (t1 == std::string::npos) continue;
            size_t t2 = line.find('\t', t1 + 1); if (t2 == std::string::npos) continue;
            tl.push_back({ std::atoi(line.substr(0, t1).c_str()), std::atof(line.substr(t1 + 1, t2 - t1 - 1).c_str()) });
        }
    }
    if (tl.empty()) { g_sb_busy.store(false); return "{\"ok\":false,\"error\":\"no chunks - split the audio first\"}"; }
    double total = 0; for (auto& t : tl) total += t.second;
    // source duration (mp4/mov carry a Duration header)
    double dur = -1.0;
    {
        const ExecResult pr = capture_run("\"" + ff + "\" -hide_banner -i \"" + src + "\"", 60000, nullptr);
        for (size_t i = 0; i < pr.out.size(); ) {
            size_t nl = pr.out.find_first_of("\r\n", i);
            std::string part = pr.out.substr(i, (nl == std::string::npos ? pr.out.size() : nl) - i);
            i = (nl == std::string::npos) ? pr.out.size() : nl + 1;
            size_t d = part.find("Duration: ");
            if (d == std::string::npos) continue;
            int h = 0, m = 0; double ss = 0;
            if (std::sscanf(part.c_str() + d + 10, "%d:%d:%lf", &h, &m, &ss) == 3) { dur = h * 3600.0 + m * 60.0 + ss; break; }
        }
    }
    if (dur < 0) { g_sb_busy.store(false); return "{\"ok\":false,\"error\":\"cannot read video duration\"}"; }
    if (dur + 0.05 < total) {
        g_sb_busy.store(false);
        return "{\"ok\":false,\"error\":\"video too short: " + std::to_string((int)dur) + " s vs timeline " + std::to_string((int)total) + " s\"}";
    }
    // split + install each piece (frame-exact, video-only, 24 fps, engine encoder settings)
    int done = 0;
    double t = 0;
    for (auto& ci : tl) {
        const int frames = (int)std::llround(ci.second * 24.0);
        const std::string out = sb_chunk_dir(run, ci.first) + "\\video.mp4";
        const std::string cmd = "\"" + ff + "\" -y -loglevel error -ss " + std::to_string(t) +
            " -i \"" + src + "\" -frames:v " + std::to_string(frames) +
            " -r 24 -c:v libx264 -pix_fmt yuv420p -crf 14 -preset medium -an \"" + out + "\"";
        const ExecResult er = capture_run(cmd, 180000, nullptr);
        if (er.rc == 0 && file_exists_(out)) {
            write_bytes(sb_chunk_dir(run, ci.first) + "\\status.txt", "done");
            done++;
        }
        t += ci.second;
    }
    g_sb_busy.store(false);
    if (done < (int)tl.size())
        return "{\"ok\":false,\"error\":\"imported " + std::to_string(done) + "/" + std::to_string(tl.size()) + " pieces (see chunk statuses)\"}";
    return "{\"ok\":true,\"imported\":" + std::to_string(done) + ",\"run\":\"" + jesc(run) + "\"}";
}

void handle(SOCKET c) {
    std::string method, fullpath, body, headers;
    if (!read_request(c, method, fullpath, body, headers)) return;
    std::string path = fullpath, query;
    size_t q = fullpath.find('?');
    if (q != std::string::npos) { path = fullpath.substr(0, q); query = fullpath.substr(q + 1); }

    // Guard user-controlled file routes against path traversal.
    auto safe_name = [](const std::string& s) {
        return !s.empty() && s.find("..") == std::string::npos &&
               s.find('/') == std::string::npos && s.find('\\') == std::string::npos;
    };

    if (path == "/" || path == "/index.html") {
        respond(c, 200, "text/html; charset=utf-8", load_ui_html());
    } else if (path == "/api/status") {
        respond(c, 200, "application/json", status_json());
    } else if (path == "/api/output") {
        std::lock_guard<std::mutex> lk(g_job.mtx);
        respond(c, 200, "text/plain; charset=utf-8", g_job.output);
    } else if (path == "/api/generate" && method == "POST") {
        respond(c, 200, "application/json", do_generate(body));
    } else if (path == "/api/upload" && method == "POST") {
        respond(c, 200, "application/json", do_upload(body));
    } else if (path == "/api/audio-import" && method == "POST") {
        respond(c, 200, "application/json", do_audio_import(body));
    } else if (path == "/api/config" && method == "POST") {
        respond(c, 200, "application/json", do_config_set(body));
    } else if (path == "/api/config") {
        respond(c, 200, "application/json", do_config_get());
    } else if (path == "/api/runs") {
        respond(c, 200, "application/json", do_runs());
    } else if (path == "/api/video") {
        std::string run = query_param(query, "run");
        std::string which = query_param(query, "v");
        std::string dir = get_run_dir();
        if (safe_name(run)) dir = exe_dir() + "\\output\\" + run;
        // v=orig serves the second video: same picture, ORIGINAL source audio.
        const std::string fname = (which == "orig") ? "video_orig_audio.mp4" : "video.mp4";
        if (!dir.empty() && file_exists_(dir + "\\" + fname))
            send_file(c, dir + "\\" + fname, "video/mp4", headers);
        else
            respond(c, 404, "text/plain", which == "orig" ? "no original-audio video in this run" : "no video yet");
    } else if (path == "/api/has-orig") {
        std::string run = query_param(query, "run");
        std::string dir = get_run_dir();
        if (safe_name(run)) dir = exe_dir() + "\\output\\" + run;
        if (!dir.empty() && file_exists_(dir + "\\video_orig_audio.mp4"))
            respond(c, 200, "application/json", "{\"ok\":true}");
        else
            respond(c, 404, "application/json", "{\"ok\":false}");
    } else if (path == "/api/openfolder") {
        std::string run = query_param(query, "run");
        std::string dir = get_run_dir();
        if (safe_name(run)) dir = exe_dir() + "\\output\\" + run;
        if (!dir.empty())
            ShellExecuteA(nullptr, "open", dir.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        respond(c, 200, "application/json", "{\"opened\":true}");
    } else if (path.rfind("/uploads/", 0) == 0) {
        std::string name = path.substr(9);
        if (safe_name(name)) {
            std::string full = exe_dir() + "\\uploads\\" + name;
            if (file_exists_(full)) { send_file(c, full, content_type_for(full), headers); return; }
        }
        respond(c, 404, "text/plain", "not found");
    } else if (path == "/api/run" && method == "POST") {
        bool ok = start_job(split_lines(body));
        respond(c, 200, "application/json",
                ok ? "{\"started\":true}" : "{\"started\":false,\"error\":\"busy\"}");
    } else if (path == "/api/stop" && method == "POST") {
        bool ok = stop_job();
        respond(c, 200, "application/json",
                ok ? "{\"stopped\":true}" : "{\"stopped\":false}");
    } else if (path == "/api/storyboard" && method == "GET") {
        respond(c, 200, "application/json", do_storyboard_get(query));
    } else if (path == "/api/storyboard/split" && method == "POST") {
        respond(c, 200, "application/json", do_storyboard_split(body));
    } else if (path == "/api/storyboard/frame" && method == "POST") {
        respond(c, 200, "application/json", do_storyboard_frame(body));
    } else if (path == "/api/storyboard/chunk" && method == "POST") {
        respond(c, 200, "application/json", do_storyboard_chunk(body));
    } else if (path == "/api/storyboard/genframe" && method == "POST") {
        respond(c, 200, "application/json", do_storyboard_genframe(body));
    } else if (path == "/api/storyboard/render" && method == "POST") {
        respond(c, 200, "application/json", do_storyboard_render(body));
    } else if (path == "/api/storyboard/stop" && method == "POST") {
        respond(c, 200, "application/json", do_storyboard_stop(body));
    } else if (path == "/api/storyboard/chainframe" && method == "POST") {
        respond(c, 200, "application/json", do_storyboard_chainframe(body));
    } else if (path == "/api/storyboard/concat" && method == "POST") {
        respond(c, 200, "application/json", do_storyboard_concat(body));
    } else if (path == "/api/storyboard/auto" && method == "POST") {
        respond(c, 200, "application/json", do_storyboard_auto(body));
    } else if (path == "/api/storyboard/import-video" && method == "POST") {
        respond(c, 200, "application/json", do_storyboard_import_video(body));
    } else if (path == "/api/storyboard/genall" && method == "POST") {
        respond(c, 200, "application/json", do_storyboard_genall(body));
    } else if (path == "/api/sbfile") {
        // Storyboard picture/chunk-video serving: f is chunk-relative
        // ("3/first.png", "3/video.mp4") — no traversal, no drive letters.
        const std::string run = query_param(query, "run"), f = query_param(query, "f");
        bool okf = !f.empty() && f.find("..") == std::string::npos && f.find(':') == std::string::npos;
        std::string ext;
        { size_t dot = f.find_last_of('.'); if (dot != std::string::npos) ext = f.substr(dot); }
        for (auto& ch : ext) ch = (char)tolower((unsigned char)ch);
        std::string mime = "application/octet-stream";
        if (ext == ".png") mime = "image/png";
        else if (ext == ".jpg" || ext == ".jpeg") mime = "image/jpeg";
        else if (ext == ".bmp") mime = "image/bmp";
        else if (ext == ".webp") mime = "image/webp";
        else if (ext == ".mp4") mime = "video/mp4";
        const std::string full = exe_dir() + "\\output\\" + run + "\\storyboard\\chunks\\" + f;
        if (sb_safe_run(run) && okf && std::filesystem::is_regular_file(full))
            send_file(c, full, mime, headers);
        else
            respond(c, 404, "text/plain", "not found");
    } else if (path.rfind("/api/swarm", 0) == 0) {
        // Swarm endpoints live on the HOSTING instance; a non-host answers status
        // with hosting:false and everything else with a plain refusal.
        if (!swarm_hosting() && path != "/api/swarm/status") {
            respond(c, 404, "application/json", "{\"error\":\"this instance is not hosting a swarm\"}");
        } else if (path == "/api/swarm/status") {
            respond(c, 200, "application/json", swarm_hosting() ? swarm_status_json() : std::string("{\"hosting\":false}"));
        } else if (path == "/api/swarm/enroll" && method == "POST") {
            respond(c, 200, "application/json", swarm_enroll(body));
        } else if (path == "/api/swarm/heartbeat" && method == "POST") {
            respond(c, 200, "application/json", swarm_heartbeat(body));
        } else if (path == "/api/swarm/next" && method == "GET") {
            respond(c, 200, "application/json", swarm_next(query));
        } else if (path == "/api/swarm/submit" && method == "POST") {
            respond(c, 200, "application/json", swarm_submit(body));
        } else if (path == "/api/swarm/result" && method == "POST") {
            respond(c, 200, "application/json", swarm_result(query, body));
        } else if (path == "/api/swarm/job" && method == "GET") {
            respond(c, 200, "application/json", swarm_job_status(query));
        } else if (path == "/api/swarm/requeue" && method == "POST") {
            respond(c, 200, "application/json", swarm_requeue(query));
        } else if (path == "/api/swarm/cancel" && method == "POST") {
            respond(c, 200, "application/json", swarm_cancel(query));
        } else if (path == "/api/swarm/result-file" && method == "GET") {
            const std::string jid = query_param(query, "job_id");
            const std::string which = query_param(query, "which");
            std::string result_path;
            {
                std::lock_guard<std::mutex> lk(g_swarm_mtx);
                for (const auto& j : g_swarm_jobs) if (j.id == jid)
                    result_path = (which == "orig")
                        ? swarm_jobs_dir() + "\\" + j.id + "\\video_orig_audio.mp4"
                        : j.result_path;
            }
            // result_path is coordinator-built (never user text), but the job id
            // must still be sane before it reaches the filesystem.
            if (!result_path.empty() && jid.find("..") == std::string::npos && file_exists_(result_path))
                send_file(c, result_path, "video/mp4", headers);
            else
                respond(c, 404, "text/plain", "no result for that job");
        } else {
            respond(c, 404, "application/json", "{\"error\":\"unknown swarm endpoint\"}");
        }
    } else if (path == "/api/orch-status") {
        OrchState st = orch_query();
        std::string j = "{\"reachable\":" + std::string(st.reachable ? "true" : "false") +
            ",\"via_http\":" + std::string(st.via_http ? "true" : "false") +
            ",\"fresh_file\":" + std::string(st.fresh_file ? "true" : "false") +
            ",\"depth\":" + std::to_string(st.depth) +
            ",\"resident\":" + std::string(st.resident ? "true" : "false") +
            ",\"vram_mb\":" + std::to_string(st.vram_mb) +
            ",\"hold\":" + std::string(st.hold ? "true" : "false") + "}";
        respond(c, 200, "application/json", j);
    } else if (path == "/api/orch-test" && method == "POST") {
        // Verifies the orchestrator integration WITHOUT launching a GPU job:
        // runs the real gate sequence (forced, short timeout), then releases.
        bool busy;
        { std::lock_guard<std::mutex> lk(g_job.mtx); busy = g_job.running; }
        if (busy) {   // never disturb a live render: this test's cleanup would
                      // release that job's GPU lock (and nothing re-acquires it)
            respond(c, 200, "application/json",
                "{\"ok\":false,\"why\":\"a job is running - test skipped so its GPU lock stays held\"}");
        } else {
            std::string log; bool held = false;
            const bool ok = orch_gate(log, true, held, 20, 10);
            if (held) { std::string r; orch_release(r); log += r; }
            gpu_release();                        // the test never spawns a job -> drop the lock now
            gpu_publish("idle", 0, false);
            respond(c, 200, "application/json",
                "{\"ok\":" + std::string(ok ? "true" : "false") +
                ",\"held\":" + std::string(held ? "true" : "false") +
                ",\"log\":\"" + jesc(log) + "\"}");
        }
    } else {
        respond(c, 404, "text/plain", "not found");
    }
}

int serve_loop(int port) {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) { std::printf("WSAStartup failed\n"); return 1; }
    gpu_orch_init();   // publish idle state to %APPDATA%\gpu-orch so peers can see us
    g_serve_port = port;
    std::thread(swarm_worker_loop, port).detach();   // swarm worker: RUNTIME-toggleable via swarm_enroll (no restart needed)
    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) { std::printf("socket failed\n"); return 1; }
    u_long nb = 1; ioctlsocket(ls, FIONBIO, &nb); // non-blocking accept
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((u_short)port);
    // Swarm LAN mode binds 0.0.0.0 so other machines can enroll/submit; Windows
    // will fire its firewall prompt once. Loopback stays the default.
    const bool lan_bind = cfg_get("swarm_lan", "0") == "1";
    inet_pton(AF_INET, lan_bind ? "0.0.0.0" : "127.0.0.1", &addr.sin_addr);
    if (bind(ls, (sockaddr*)&addr, sizeof(addr)) != 0) {
        std::printf("bind %d failed (err %d) — is another instance running?\n", port, WSAGetLastError());
        closesocket(ls); WSACleanup(); return 1;
    }
    if (listen(ls, 16) != 0) { std::printf("listen failed\n"); closesocket(ls); WSACleanup(); return 1; }
    g_listen_sock = ls;
    ioctlsocket(ls, FIONBIO, &nb);
    std::printf("ltx-strata serving on http://%s:%d/  (Ctrl+C to quit)\n",
                lan_bind ? "0.0.0.0 (LAN)" : "127.0.0.1", port);
    std::fflush(stdout);

    while (true) {
        SOCKET c = accept(ls, nullptr, nullptr);
        if (c == INVALID_SOCKET) {
            int e = WSAGetLastError();
            if (e == WSAEWOULDBLOCK) { Sleep(20); continue; }
            break;
        }
        u_long blk = 0; ioctlsocket(c, FIONBIO, &blk);   // accepted sockets inherit non-blocking; force blocking so large file sends don't truncate
        handle(c);           // serve inline (local, single user)
        closesocket(c);
    }
    g_listen_sock = INVALID_SOCKET;
    closesocket(ls);
    WSACleanup();
    return 0;
}

// ------------------------------------------------------------------ HTTP client
std::string http_req(const std::string& method, const std::string& path,
                     const std::string& body, int port) {
    WSADATA wsa; WSAStartup(MAKEWORD(2, 2), &wsa);
    SOCKET s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) return "{\"error\":\"socket\"}";
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons((u_short)port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (connect(s, (sockaddr*)&a, sizeof(a)) != 0) {
        closesocket(s); WSACleanup();
        return "{\"error\":\"cannot connect to 127.0.0.1:" + std::to_string(port) +
               " — is an instance running? (ltx-strata.exe --serve)\"}";
    }
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                      "Content-Length: " + std::to_string(body.size()) + "\r\n"
                      "Connection: close\r\n\r\n" + body;
    send_all(s, req);
    std::string resp; char buf[8192];
    while (true) { int n = recv(s, buf, sizeof(buf), 0); if (n <= 0) break; resp.append(buf, n); }
    closesocket(s); WSACleanup();
    size_t p = resp.find("\r\n\r\n");
    return (p == std::string::npos) ? resp : resp.substr(p + 4);
}

int extract_port(int argc, char** argv, std::vector<std::string>& rest, int start) {
    int port = DEFAULT_PORT;
    for (int i = start; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) { port = std::atoi(argv[i + 1]); i++; continue; }
        rest.push_back(a);
    }
    return port;
}

} // namespace

// ------------------------------------------------------------------- public API
int gui_default_port() { return DEFAULT_PORT; }

int serve_cmd(int argc, char** argv) {
    std::vector<std::string> rest;
    int port = extract_port(argc, argv, rest, 2);
    return serve_loop(port);
}

bool port_serving(int port) {
    WSADATA wsa; if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
    SOCKET s = socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) { WSACleanup(); return false; }
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons((u_short)port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    // localhost: a dead port refuses instantly, a live one connects — no timeout needed.
    bool in_use = (connect(s, (sockaddr*)&a, sizeof(a)) == 0);
    closesocket(s); WSACleanup();
    return in_use;
}

void open_ui_browser(int port) {
    std::string url = "http://127.0.0.1:" + std::to_string(port) + "/";
    // Prefer a chromeless Edge app window (desktop-app feel); fall back to the
    // default browser. Edge ships with every Windows 10/11 install.
    const char* edge = "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
    if (GetFileAttributesA(edge) != INVALID_FILE_ATTRIBUTES) {
        std::string ps = "--app=" + url;
        if ((INT_PTR)ShellExecuteA(nullptr, "open", edge, ps.c_str(), nullptr, SW_SHOWNORMAL) > 32)
            return;
    }
    ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}

int gui_launch(int port) {
    if (port_serving(port)) {          // an instance is already serving — just show its UI
        open_ui_browser(port);
        return 0;
    }
    std::thread([port]() {             // give serve_loop a moment to bind, then open the UI
        Sleep(600);
        open_ui_browser(port);
    }).detach();
    return serve_loop(port);
}

int client_status(int argc, char** argv) {
    std::vector<std::string> rest;
    int port = extract_port(argc, argv, rest, 2);
    std::printf("%s\n", http_req("GET", "/api/status", "", port).c_str());
    return 0;
}

int client_run(int argc, char** argv) {
    std::vector<std::string> rest;
    int port = extract_port(argc, argv, rest, 2);
    if (rest.empty()) { std::printf("usage: --run <mode> [args...] [--port N]\n"); return 1; }
    std::string body;
    for (auto& a : rest) { body += a; body += "\n"; }
    std::printf("%s\n", http_req("POST", "/api/run", body, port).c_str());
    return 0;
}

int client_stop(int argc, char** argv) {
    std::vector<std::string> rest;
    int port = extract_port(argc, argv, rest, 2);
    std::printf("%s\n", http_req("POST", "/api/stop", "", port).c_str());
    return 0;
}

int client_logs(int argc, char** argv) {
    std::vector<std::string> rest;
    int port = extract_port(argc, argv, rest, 2);
    std::string r = http_req("GET", "/api/output", "", port);
    std::printf("%s\n", r.c_str());
    return 0;
}

void web_server_start(int port) {
    std::lock_guard<std::mutex> lk(g_web_mtx);
    if (g_web_running.load()) return;
    g_web_running.store(true);
    std::thread([port]() {
        serve_loop(port);
        g_web_running.store(false);
    }).detach();
}

void web_server_stop() {
    std::lock_guard<std::mutex> lk(g_web_mtx);
    if (!g_web_running.load()) return;
    g_web_running.store(false);
    SOCKET s = g_listen_sock;
    if (s != INVALID_SOCKET) { closesocket(s); g_listen_sock = INVALID_SOCKET; }
}

bool web_server_is_running() { return g_web_running.load(); }