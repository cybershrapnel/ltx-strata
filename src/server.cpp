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
#include <mutex>
#include <atomic>
#include <string>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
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

// ------------------------------------------------------------------ job runner
bool start_job(const std::vector<std::string>& args) {
    if (args.empty()) return false;
    std::lock_guard<std::mutex> lk(g_job.mtx);
    if (g_job.running) return false;

    std::string cmd = quote_win(exe_path());
    std::string joined;
    for (auto& a : args) { cmd += " "; cmd += quote_win(a); joined += (joined.empty() ? "" : " ") + a; }

    std::vector<char> cmdv(cmd.begin(), cmd.end());
    cmdv.push_back('\0');

    SECURITY_ATTRIBUTES sa{ sizeof(sa), nullptr, TRUE };
    HANDLE rdp = nullptr, wdp = nullptr;
    if (!CreatePipe(&rdp, &wdp, &sa, 0)) return false;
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
        return false;
    }
    CloseHandle(wdp); // parent closes write end -> reader sees EOF when child exits

    g_job.id++;
    g_job.running   = true;
    g_job.exit_code = -1;
    g_job.output.clear();
    g_job.cmdline   = joined;
    g_job.process   = pi.hProcess;
    int jid = g_job.id;
    (void)jid;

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

    // exit waiter thread
    std::thread([h = pi.hProcess]() {
        WaitForSingleObject(h, INFINITE);
        DWORD ec = 0; GetExitCodeProcess(h, &ec);
        { std::lock_guard<std::mutex> lk(g_job.mtx); g_job.running = false; g_job.exit_code = (int)ec; }
        CloseHandle(h);
    }).detach();

    CloseHandle(pi.hThread);
    return true;
}

bool stop_job() {
    std::lock_guard<std::mutex> lk(g_job.mtx);
    if (!g_job.running || g_job.process == nullptr) return false;
    TerminateProcess(g_job.process, 1);
    return true;
}

std::string status_json() {
    std::lock_guard<std::mutex> lk(g_job.mtx);
    std::string j = "{\"running\":"; j += g_job.running ? "true" : "false";
    j += ",\"exit\":" + std::to_string(g_job.exit_code);
    j += ",\"id\":" + std::to_string(g_job.id);
    j += ",\"cmdline\":\"" + jesc(g_job.cmdline) + "\"";
    j += ",\"output\":\"" + jesc(g_job.output) + "\"}";
    return j;
}

// ----------------------------------------------------------------- HTTP server
void send_all(SOCKET c, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        int n = send(c, data.data() + sent, (int)(data.size() - sent), 0);
        if (n <= 0) break;
        sent += (size_t)n;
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

bool read_request(SOCKET c, std::string& method, std::string& path, std::string& body) {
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

void handle(SOCKET c) {
    std::string method, path, body;
    if (!read_request(c, method, path, body)) return;
    size_t q = path.find('?');
    if (q != std::string::npos) path = path.substr(0, q);

    if (path == "/" || path == "/index.html") {
        respond(c, 200, "text/html; charset=utf-8", GUI_HTML);
    } else if (path == "/api/status") {
        respond(c, 200, "application/json", status_json());
    } else if (path == "/api/output") {
        std::lock_guard<std::mutex> lk(g_job.mtx);
        respond(c, 200, "text/plain; charset=utf-8", g_job.output);
    } else if (path == "/api/run" && method == "POST") {
        bool ok = start_job(split_lines(body));
        respond(c, 200, "application/json",
                ok ? "{\"started\":true}" : "{\"started\":false,\"error\":\"busy\"}");
    } else if (path == "/api/stop" && method == "POST") {
        bool ok = stop_job();
        respond(c, 200, "application/json",
                ok ? "{\"stopped\":true}" : "{\"stopped\":false}");
    } else {
        respond(c, 404, "text/plain", "not found");
    }
}

int serve_loop(int port) {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) { std::printf("WSAStartup failed\n"); return 1; }
    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) { std::printf("socket failed\n"); return 1; }
    u_long nb = 1; ioctlsocket(ls, FIONBIO, &nb); // non-blocking accept
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((u_short)port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (bind(ls, (sockaddr*)&addr, sizeof(addr)) != 0) {
        std::printf("bind %d failed (err %d) — is another instance running?\n", port, WSAGetLastError());
        closesocket(ls); WSACleanup(); return 1;
    }
    if (listen(ls, 16) != 0) { std::printf("listen failed\n"); closesocket(ls); WSACleanup(); return 1; }
    g_listen_sock = ls;
    ioctlsocket(ls, FIONBIO, &nb);
    std::printf("ltx-strata serving on http://127.0.0.1:%d/  (Ctrl+C to quit)\n", port);
    std::fflush(stdout);

    while (true) {
        SOCKET c = accept(ls, nullptr, nullptr);
        if (c == INVALID_SOCKET) {
            int e = WSAGetLastError();
            if (e == WSAEWOULDBLOCK) { Sleep(20); continue; }
            break;
        }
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

int gui_launch(int port) {
    std::thread([port]() {
        Sleep(450);
        std::string url = "http://127.0.0.1:" + std::to_string(port) + "/";
        ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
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