// win_gui.cpp — native Win32 desktop GUI for ltx-strata (rev 3, dark theme).
// Primary interface: Generate page (conditioning toggles, prompt, negative prompt, seed,
// run/stop, live log) + Options page (every model path / folder setting, persisted
// to gui_config.ini next to the exe). No CLI jargon. Engine jobs run as child
// processes; their output streams into the log pane. The web interface stays
// optional (checkbox on the Options page, off by default).
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#include <commctrl.h>
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <random>
#include "win_gui.hpp"
#include "server.hpp"

#pragma comment(lib, "comctl32.lib")
#pragma comment(lib, "comdlg32.lib")
#pragma comment(lib, "shell32.lib")

// ------------------------------------------------------------ job plumbing
namespace {
struct Job {
    std::mutex    mtx;
    bool          running   = false;
    int           exit_code = -1;
    int           id        = 0;
    std::string   cmdline;
    std::string   output;
    HANDLE        process   = nullptr;
};
Job g_job;
const size_t OUT_CAP = 1u << 20;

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
    CloseHandle(wdp);

    g_job.id++;
    g_job.running   = true;
    g_job.exit_code = -1;
    g_job.output.clear();
    g_job.cmdline   = joined;
    g_job.process   = pi.hProcess;

    std::thread([rdp]() {
        char buf[4096]; DWORD n = 0;
        while (ReadFile(rdp, buf, sizeof(buf), &n, nullptr) && n > 0) {
            std::lock_guard<std::mutex> lk(g_job.mtx);
            if (g_job.output.size() < OUT_CAP) {
                g_job.output.append(buf, n);
                if (g_job.output.size() > OUT_CAP)
                    g_job.output.erase(0, g_job.output.size() - OUT_CAP);
            }
        }
        CloseHandle(rdp);
    }).detach();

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

// --------------------------------------------------------------- gui state
enum {
    IDC_PG_GEN = 10, IDC_PG_OPT = 11,
    IDC_PROMPT = 21, IDC_NEG = 22, IDC_SEED = 23,
    IDC_RUN = 24, IDC_STOP = 25, IDC_OPENOUT = 26, IDC_LOG = 27, IDC_DUR = 28,
    IDC_RANDSEED = 29,
    // conditioning rows — composable toggles mirroring the workflow (guides stack
    // with audio; there are no mutually-exclusive "modes"):
    IDC_IMG0 = 70,       // image slot i: check = +i, path edit = +i, browse = +i,
    IDC_IMGP = 73,       // position combo = +i, strength edit = +i
    IDC_IMGB = 76,
    IDC_IMGPOS = 79,
    IDC_IMGSTR = 82,
    IDC_AUDC = 85, IDC_AUDP = 86, IDC_AUDB = 87,
    IDC_VIDC = 88, IDC_VIDP = 89, IDC_VIDB = 90,
    IDC_OPT0 = 40, IDC_OPT_N = 9,
    IDC_WEBCHK = 60, IDC_WEBPORT = 61, IDC_SAVE = 62,
};

HWND g_hPrompt, g_hNeg, g_hSeed, g_hDur, g_hRun, g_hStop, g_hOpenOut, g_hLog, g_hStatus;
HWND g_hImgC[3], g_hImgP[3], g_hImgB[3], g_hImgPos[3], g_hImgStr[3];
HWND g_hAudC, g_hAudP, g_hAudB;
HWND g_hVidC, g_hVidP, g_hVidB;
HWND g_hPgGen = nullptr, g_hPgOpt = nullptr, g_hTogGen = nullptr, g_hTogOpt = nullptr;
HWND g_hMain = nullptr;   // main window: page controls forward WM_COMMAND here
HWND g_hRandSeed = nullptr;
// BS_OWNERDRAW buttons carry NO internal check state — BM_SETCHECK/BM_GETCHECK
// are no-ops on them. Check state lives here; gui_drawitem reads it.
bool g_randSeedOn = false, g_webOn = false;
bool g_imgOn[3] = { false, false, false }, g_audOn = false, g_vidOn = false;
HWND g_hWebChk, g_hWebPort, g_hSave;
HWND g_hOpt[IDC_OPT_N];
HFONT g_gui_font = nullptr, g_mono_font = nullptr, g_big_font = nullptr;
HBRUSH g_brPage = nullptr, g_brEdit = nullptr, g_brLog = nullptr;
int g_page = 0;

std::mutex g_log_mtx;
std::string g_log_extra;          // GUI-only messages prepended to the engine output
void log_extra(const std::string& s) {
    std::lock_guard<std::mutex> lk(g_log_mtx);
    g_log_extra += s;
}

std::string get_text(HWND h) {
    int n = GetWindowTextLengthA(h);
    std::vector<char> b(n + 1);
    GetWindowTextA(h, b.data(), n + 1);
    return std::string(b.data());
}
void set_text(HWND h, const std::string& s) { SetWindowTextA(h, s.c_str()); }
void use_font(HWND h, HFONT f) { SendMessageA(h, WM_SETFONT, (WPARAM)f, TRUE); }
void set_status(const std::string& s) { SetWindowTextA(g_hStatus, s.c_str()); }

std::string to_crlf(std::string s) {
    std::string o; o.reserve(s.size() + 16);
    for (char c : s) { if (c == '\r') continue; if (c == '\n') o += '\r'; o += c; }
    return o;
}
std::string to_lf(std::string s) {
    std::string o; o.reserve(s.size());
    for (char c : s) if (c != '\r') o += c;
    return o;
}
std::string read_txt(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return "";
    std::string s; char buf[4096]; size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
    std::fclose(f);
    return s;
}
void write_txt(const std::string& p, const std::string& s) {
    FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) return;
    std::fwrite(s.data(), 1, s.size(), f);
    std::fclose(f);
}
bool file_exists(const std::string& p) {
    return !p.empty() && GetFileAttributesA(p.c_str()) != INVALID_FILE_ATTRIBUTES;
}
void mkdirs(const std::string& p) {
    std::string cur;
    for (char c : p) {
        cur += c;
        if ((c == '\\' || c == '/') && cur.size() > 3 && cur[1] == ':')
            CreateDirectoryA(cur.c_str(), nullptr);
    }
    CreateDirectoryA(p.c_str(), nullptr);
}

// ------------------------------------------------------------- settings ini
std::string g_ini, g_prompt_file, g_neg_file;
struct OptDef { const char* key; const char* label; const char* def; };
const OptDef g_opts[IDC_OPT_N] = {
    { "gemma3",  "Gemma3 text encoder",            "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\text_encoders\\gemma_3_12B_it_fp4_mixed.safetensors" },
    { "textproj","Text projection",                "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\text_encoders\\ltx-2.3_text_projection_bf16.safetensors" },
    { "gguf",    "DiT model (GGUF)",               "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\diffusion_models\\ltx-2-3-22b-dev-Q4_K_M.gguf" },
    { "lora",    "LoRA (optional)",                "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\loras\\ltx-2.3-22b-distilled-lora-dynamic_fro09_avg_rank_105_bf16.safetensors" },
    { "ups",     "Latent upscaler",                "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\latent_upscale_models\\ltx-2.3-spatial-upscaler-x2-1.1.safetensors" },
    { "vaev",    "Video VAE",                      "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\vae\\LTX23_video_vae_bf16.safetensors" },
    { "vaee",    "Audio VAE",                      "J:\\ComfyUI-Dekstop\\ComfyUI\\ComfyUI\\models\\vae\\LTX23_audio_vae_bf16.safetensors" },
    { "ffmpeg",  "ffmpeg (optional, blank = auto)","" },
    { "outdir",  "Output folder",                  "" },   // default = <exe dir>\output
};
std::string cfg_get(const char* key, const char* def) {
    char buf[1024];
    GetPrivateProfileStringA("settings", key, def, buf, sizeof(buf), g_ini.c_str());
    return buf;
}
void cfg_set(const char* key, const std::string& v) {
    WritePrivateProfileStringA("settings", key, v.c_str(), g_ini.c_str());
}

void save_settings() {
    cfg_set("seed", get_text(g_hSeed));
    cfg_set("randseed", g_randSeedOn ? "1" : "0");
    cfg_set("duration", get_text(g_hDur));
    for (int i = 0; i < 3; i++) {
        std::string k = "img" + std::to_string(i + 1);
        cfg_set((k + "_on").c_str(), g_imgOn[i] ? "1" : "0");
        cfg_set((k + "_path").c_str(), get_text(g_hImgP[i]));
        cfg_set((k + "_pos").c_str(), std::to_string((int)SendMessageA(g_hImgPos[i], CB_GETCURSEL, 0, 0)));
        cfg_set((k + "_str").c_str(), get_text(g_hImgStr[i]));
    }
    cfg_set("aud_on", g_audOn ? "1" : "0");
    cfg_set("aud_path", get_text(g_hAudP));
    cfg_set("vid_on", g_vidOn ? "1" : "0");
    cfg_set("vid_path", get_text(g_hVidP));
    for (int i = 0; i < IDC_OPT_N; i++) cfg_set(g_opts[i].key, get_text(g_hOpt[i]));
    cfg_set("webport", get_text(g_hWebPort));
    write_txt(g_prompt_file, to_lf(get_text(g_hPrompt)));
    write_txt(g_neg_file, to_lf(get_text(g_hNeg)));
}

void load_settings() {
    for (int i = 0; i < IDC_OPT_N; i++) {
        std::string def = g_opts[i].def;
        if (i == IDC_OPT_N - 1 && def.empty()) def = exe_dir() + "\\output";
        set_text(g_hOpt[i], cfg_get(g_opts[i].key, def.c_str()));
    }
    set_text(g_hSeed, cfg_get("seed", "42"));
    g_randSeedOn = atoi(cfg_get("randseed", "0").c_str()) != 0;
    EnableWindow(g_hSeed, !g_randSeedOn);
    set_text(g_hDur, cfg_get("duration", "5"));
    for (int i = 0; i < 3; i++) {
        std::string k = "img" + std::to_string(i + 1);
        g_imgOn[i] = atoi(cfg_get((k + "_on").c_str(), "0").c_str()) != 0;
        set_text(g_hImgP[i], cfg_get((k + "_path").c_str(), ""));
        int def_pos = i == 0 ? 0 : (i == 1 ? 2 : 1);   // First / Last / Middle defaults
        std::string pos_def = std::to_string(def_pos);
        int pos = atoi(cfg_get((k + "_pos").c_str(), pos_def.c_str()).c_str());
        if (pos < 0 || pos > 2) pos = def_pos;
        SendMessageA(g_hImgPos[i], CB_SETCURSEL, pos, 0);
        set_text(g_hImgStr[i], cfg_get((k + "_str").c_str(), "1.0"));
        EnableWindow(g_hImgP[i], g_imgOn[i]); EnableWindow(g_hImgB[i], g_imgOn[i]);
        EnableWindow(g_hImgPos[i], g_imgOn[i]); EnableWindow(g_hImgStr[i], g_imgOn[i]);
    }
    g_audOn = atoi(cfg_get("aud_on", "0").c_str()) != 0;
    set_text(g_hAudP, cfg_get("aud_path", ""));
    EnableWindow(g_hAudP, g_audOn); EnableWindow(g_hAudB, g_audOn);
    g_vidOn = atoi(cfg_get("vid_on", "0").c_str()) != 0;
    set_text(g_hVidP, cfg_get("vid_path", ""));
    EnableWindow(g_hVidP, g_vidOn); EnableWindow(g_hVidB, g_vidOn);
    set_text(g_hPrompt, to_crlf(read_txt(g_prompt_file)));
    std::string neg;
    if (file_exists(g_neg_file)) neg = read_txt(g_neg_file); else neg = "animation, cartoon";
    set_text(g_hNeg, to_crlf(neg));
    set_text(g_hWebPort, cfg_get("webport", "8791"));
    g_webOn = false;                              // web stays OFF by default
}

// ------------------------------------------------------------------ actions
void do_run(HWND hwnd) {
    if (g_job.running) return;
    save_settings();
    // Conditioning: Image slots 1-3 at ANY position are WIRED (each image pinned
    // into the latent at its frame, both sampler stages, KSamplerX0Inpaint parity
    // + LTXVPreprocess x264 compression round-trip). Video (V2V) and audio (A2V)
    // are pending engine paths - refuse plainly, never silently fall back to T2V.
    std::string pend;
    if (g_vidOn) pend += "Video (video-to-video)  ";
    if (g_audOn) pend += "Audio (audio-to-video)  ";
    if (!pend.empty()) {
        log_extra("Selected but not wired in the engine yet: " + pend + "\n");
        log_extra("Wired now: Image 1/2/3 at first/middle/last (pinned into the latent).\n");
        log_extra("Pending engine paths: V2V video drive, A2V audio drive.\n\n");
        set_status("Some conditioning paths not implemented yet - see log.");
        return;
    }
    bool rnd_seed = g_randSeedOn;
    int seed;
    if (rnd_seed) {
        std::random_device rd;
        std::uniform_int_distribution<int> dist(0, 2147483647);
        seed = dist(rd);
    } else {
        std::string seed_s = get_text(g_hSeed);
        seed = seed_s.empty() ? 42 : atoi(seed_s.c_str());
    }
    std::string dur_s = get_text(g_hDur);
    if (dur_s.empty() || atof(dur_s.c_str()) <= 0.0) dur_s = "5";
    std::string outdir = get_text(g_hOpt[8]);
    if (outdir.empty()) outdir = exe_dir() + "\\output";
    // never overwrite past runs: every run gets its own timestamped subfolder
    // (final video.mp4 + all intermediates land there; old runs stay untouched)
    SYSTEMTIME st;
    GetLocalTime(&st);
    char ts[48];
    std::snprintf(ts, sizeof(ts), "%04d-%02d-%02d_%02d-%02d-%02d_%03d",
                  st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond, st.wMilliseconds);
    const std::string run_dir = outdir + "\\" + ts;

    // validate the required model files
    const int req[6] = { 0, 1, 2, 4, 5, 6 };
    std::string missing;
    for (int i : req)
        if (!file_exists(get_text(g_hOpt[i])))
            missing += std::string("  - ") + g_opts[i].label + ": " + get_text(g_hOpt[i]) + "\n";
    std::string lora = get_text(g_hOpt[3]);
    if (!lora.empty() && !file_exists(lora))
        missing += std::string("  - LoRA: ") + lora + "\n";
    for (int i = 0; i < 3; i++)
        if (g_imgOn[i] && !file_exists(get_text(g_hImgP[i])))
            missing += std::string("  - Image ") + std::to_string(i + 1) + ": " + get_text(g_hImgP[i]) + "\n";
    if (!missing.empty()) {
        log_extra("These files were not found (fix them on the Options page):\n" + missing + "\n");
        set_status("Missing model files - see the Options page.");
        return;
    }

    mkdirs(run_dir);
    write_txt(run_dir + "\\prompt_gui.txt", to_lf(get_text(g_hPrompt)));
    write_txt(run_dir + "\\negative_gui.txt", to_lf(get_text(g_hNeg)));

    std::vector<std::string> args = {
        "--generate",
        get_text(g_hOpt[0]),      // gemma3
        get_text(g_hOpt[1]),      // text projection
        run_dir + "\\prompt_gui.txt",
        run_dir,
        get_text(g_hOpt[2]),      // DiT gguf
        get_text(g_hOpt[4]),      // upscaler
        get_text(g_hOpt[5]),      // video VAE
        get_text(g_hOpt[6]),      // audio VAE
        lora,                     // "" when unused
        std::to_string(seed),
        dur_s,
    };
    { std::lock_guard<std::mutex> lk(g_log_mtx); g_log_extra.clear(); }
    {   // I2V: every enabled image slot = (path, strength, position) triple -> latent-frame pin
        static const char* const pos_names[3] = { "first", "middle", "last" };
        for (int i = 0; i < 3; i++) {
            if (!g_imgOn[i]) continue;
            int p = (int)SendMessageA(g_hImgPos[i], CB_GETCURSEL, 0, 0);
            if (p < 0 || p > 2) p = 0;
            std::string str_s = get_text(g_hImgStr[i]);
            if (str_s.empty()) str_s = "1.0";
            args.push_back(get_text(g_hImgP[i]));
            args.push_back(str_s);
            args.push_back(pos_names[p]);
            log_extra("I2V: Image " + std::to_string(i + 1) + " @ " + pos_names[p] + ", strength " + str_s + "\n");
        }
    }
    if (rnd_seed) log_extra("Random seed this run: " + std::to_string(seed) + "\n");
    if (!start_job(args)) {
        log_extra("Could not start the engine job (is one already running?).\n");
        set_status("Could not start the job.");
        return;
    }
    set_status("Generating... video.mp4 will land in: " + run_dir);
}

// Owner-draw rendering for buttons/checkboxes. WM_DRAWITEM goes to the
// control's DIRECT parent — both the main window and the page containers
// must route it here, or page-resident owner-drawn buttons stay blank.
bool gui_drawitem(LPDRAWITEMSTRUCT di) {
    if (di->CtlType != ODT_BUTTON) return false;
    bool disabled = (di->itemState & ODS_DISABLED) != 0;
    bool pressed  = (di->itemState & ODS_SELECTED) != 0;
    int id = (int)di->itemID;
    if (id == IDC_WEBCHK || id == IDC_RANDSEED ||
        (id >= IDC_IMG0 && id <= IDC_IMG0 + 2) || id == IDC_AUDC || id == IDC_VIDC) {   // owner-drawn checkboxes
        bool checked;
        if (id == IDC_RANDSEED) checked = g_randSeedOn;
        else if (id == IDC_WEBCHK) checked = g_webOn;
        else if (id >= IDC_IMG0 && id <= IDC_IMG0 + 2) checked = g_imgOn[id - IDC_IMG0];
        else if (id == IDC_AUDC) checked = g_audOn;
        else checked = g_vidOn;
        RECT r = di->rcItem;
        HBRUSH b = CreateSolidBrush(RGB(33, 36, 43));
        FillRect(di->hDC, &r, b); DeleteObject(b);
        int cy = r.top + (r.bottom - r.top) / 2;
        RECT box{ r.left + 4, cy - 8, r.left + 20, cy + 8 };
        HBRUSH bb = CreateSolidBrush(RGB(18, 19, 24));
        FillRect(di->hDC, &box, bb); DeleteObject(bb);
        HPEN pen = CreatePen(PS_SOLID, 1, RGB(122, 128, 142));
        HPEN old = (HPEN)SelectObject(di->hDC, pen);
        HBRUSH tb = (HBRUSH)GetStockObject(NULL_BRUSH);
        HBRUSH oldb = (HBRUSH)SelectObject(di->hDC, tb);
        Rectangle(di->hDC, box.left, box.top, box.right, box.bottom);
        if (checked) {
            HPEN cp = CreatePen(PS_SOLID, 2, RGB(96, 156, 255));
            HPEN oldc = (HPEN)SelectObject(di->hDC, cp);
            MoveToEx(di->hDC, box.left + 4, cy, nullptr);
            LineTo(di->hDC, box.left + 7, cy + 3);
            LineTo(di->hDC, box.left + 12, cy - 4);
            SelectObject(di->hDC, oldc); DeleteObject(cp);
        }
        SelectObject(di->hDC, old); DeleteObject(pen);
        SelectObject(di->hDC, oldb);
        char txt[80]; GetWindowTextA((HWND)di->hwndItem, txt, 80);
        SetBkMode(di->hDC, TRANSPARENT);
        SetTextColor(di->hDC, disabled ? RGB(110, 115, 125) : RGB(216, 220, 228));
        RECT tr{ r.left + 26, r.top, r.right, r.bottom };
        DrawTextA(di->hDC, txt, -1, &tr, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
        return true;
    }
    COLORREF fill, text, border;
    if (id == IDC_PG_GEN || id == IDC_PG_OPT) {
        bool sel = (id == IDC_PG_GEN) == (g_page == 0);
        if (sel) {
            // Tab look (not a button): page-colored fill + accent underline,
            // no border — reads as "you are on this page", never as an action.
            RECT r = di->rcItem;
            HBRUSH b = CreateSolidBrush(RGB(28, 30, 36));
            FillRect(di->hDC, &r, b); DeleteObject(b);
            RECT acc{ r.left, r.bottom - 3, r.right, r.bottom };
            HBRUSH ab = CreateSolidBrush(RGB(37, 99, 235));
            FillRect(di->hDC, &acc, ab); DeleteObject(ab);
            SetBkMode(di->hDC, TRANSPARENT);
            SetTextColor(di->hDC, RGB(240, 243, 248));
            char t2[80]; GetWindowTextA((HWND)di->hwndItem, t2, 80);
            DrawTextA(di->hDC, t2, -1, &r, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            return true;
        }
        fill   = RGB(33, 36, 43);
        text   = RGB(150, 156, 168);
        border = RGB(58, 63, 74);
    } else if (id == IDC_RUN) {
        fill   = disabled ? RGB(38, 41, 48) : (pressed ? RGB(29, 78, 216) : RGB(37, 99, 235));
        text   = disabled ? RGB(110, 115, 125) : RGB(255, 255, 255);
        border = fill;
    } else {
        fill   = disabled ? RGB(36, 38, 45) : (pressed ? RGB(38, 41, 49) : RGB(47, 51, 61));
        text   = disabled ? RGB(110, 115, 125) : RGB(222, 226, 233);
        border = RGB(72, 78, 92);
    }
    HBRUSH b = CreateSolidBrush(fill);
    FillRect(di->hDC, &di->rcItem, b); DeleteObject(b);
    HBRUSH bb = CreateSolidBrush(border);
    FrameRect(di->hDC, &di->rcItem, bb); DeleteObject(bb);
    SetBkMode(di->hDC, TRANSPARENT);
    SetTextColor(di->hDC, text);
    char txt[80]; GetWindowTextA((HWND)di->hwndItem, txt, 80);
    RECT r = di->rcItem;
    DrawTextA(di->hDC, txt, -1, &r, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    return true;
}

// ------------------------------------------------------------------ WndProc
LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
    case WM_COMMAND: {
        int id = LOWORD(wParam);
        int code = HIWORD(wParam);
        if (id == IDC_RUN && code == BN_CLICKED) {
            do_run(hwnd);
        } else if (id == IDC_STOP && code == BN_CLICKED) {
            stop_job();
            set_status("Stopping...");
        } else if (id == IDC_OPENOUT && code == BN_CLICKED) {
            std::string outdir = get_text(g_hOpt[8]);
            if (outdir.empty()) outdir = exe_dir() + "\\output";
            mkdirs(outdir);
            ShellExecuteA(hwnd, NULL, outdir.c_str(), NULL, NULL, SW_SHOWNORMAL);
        } else if (id == IDC_SAVE && code == BN_CLICKED) {
            save_settings();
            set_status("Settings saved to gui_config.ini (next to the engine).");
        } else if ((id == IDC_PG_GEN || id == IDC_PG_OPT) && code == BN_CLICKED) {
            g_page = (id == IDC_PG_GEN) ? 0 : 1;
            ShowWindow(g_hPgGen, g_page == 0 ? SW_SHOW : SW_HIDE);
            ShowWindow(g_hPgOpt, g_page == 1 ? SW_SHOW : SW_HIDE);
            InvalidateRect(g_hTogGen, nullptr, TRUE);
            InvalidateRect(g_hTogOpt, nullptr, TRUE);
        } else if (id == IDC_WEBCHK && code == BN_CLICKED) {
            g_webOn = !g_webOn;
            int on = g_webOn;
            InvalidateRect(g_hWebChk, nullptr, TRUE);
            UpdateWindow(g_hWebChk);   // synchronous repaint (see IDC_RANDSEED note)
            int port = atoi(get_text(g_hWebPort).c_str());
            if (port <= 0 || port > 65535) port = 8791;
            cfg_set("webport", std::to_string(port));
            if (on) {
                web_server_start(port);
                set_status("Web interface enabled at http://127.0.0.1:" + std::to_string(port) + "/");
            } else {
                web_server_stop();
                set_status("Web interface disabled.");
            }
        } else if (id == IDC_RANDSEED && code == BN_CLICKED) {
            g_randSeedOn = !g_randSeedOn;
            EnableWindow(g_hSeed, !g_randSeedOn); // checked => fixed seed unused => gray it out
            cfg_set("randseed", g_randSeedOn ? "1" : "0");
            // Deferred paints proved unreliable inside the STATIC page — force a
            // synchronous WM_DRAWITEM right now or the checkmark never shows.
            InvalidateRect(g_hRandSeed, nullptr, TRUE);
            UpdateWindow(g_hRandSeed);
        } else if (id >= IDC_IMG0 && id <= IDC_IMG0 + 2 && code == BN_CLICKED) {
            int i = id - IDC_IMG0;
            g_imgOn[i] = !g_imgOn[i];
            EnableWindow(g_hImgP[i], g_imgOn[i]);   EnableWindow(g_hImgB[i], g_imgOn[i]);
            EnableWindow(g_hImgPos[i], g_imgOn[i]); EnableWindow(g_hImgStr[i], g_imgOn[i]);
            cfg_set(("img" + std::to_string(i + 1) + "_on").c_str(), g_imgOn[i] ? "1" : "0");
            InvalidateRect(g_hImgC[i], nullptr, TRUE);
            UpdateWindow(g_hImgC[i]);   // synchronous repaint (see IDC_RANDSEED note)
        } else if (id == IDC_AUDC && code == BN_CLICKED) {
            g_audOn = !g_audOn;
            EnableWindow(g_hAudP, g_audOn); EnableWindow(g_hAudB, g_audOn);
            cfg_set("aud_on", g_audOn ? "1" : "0");
            InvalidateRect(g_hAudC, nullptr, TRUE);
            UpdateWindow(g_hAudC);
        } else if (id == IDC_VIDC && code == BN_CLICKED) {
            g_vidOn = !g_vidOn;
            EnableWindow(g_hVidP, g_vidOn); EnableWindow(g_hVidB, g_vidOn);
            cfg_set("vid_on", g_vidOn ? "1" : "0");
            InvalidateRect(g_hVidC, nullptr, TRUE);
            UpdateWindow(g_hVidC);
        } else if (((id >= IDC_IMGB && id <= IDC_IMGB + 2) || id == IDC_AUDB || id == IDC_VIDB) && code == BN_CLICKED) {
            const bool is_vid = (id == IDC_VIDB);
            HWND edit = is_vid ? g_hVidP : ((id == IDC_AUDB) ? g_hAudP : g_hImgP[id - IDC_IMGB]);
            const bool is_aud = (id == IDC_AUDB);
            char buf[MAX_PATH] = { 0 }, initdir[MAX_PATH] = { 0 };
            std::string cur = get_text(edit);
            if (!cur.empty()) {
                size_t sl = cur.find_last_of("\\/");
                if (sl != std::string::npos && sl > 0 && sl < MAX_PATH - 1)
                    memcpy(initdir, cur.c_str(), sl);
            }
            OPENFILENAMEA ofn{ sizeof(ofn) };
            ofn.hwndOwner = hwnd;
            ofn.lpstrFilter = is_vid
                ? "Video files\0*.mp4;*.mov;*.avi;*.webm;*.mkv\0All files\0*.*\0"
                : (is_aud
                    ? "Audio files\0*.wav;*.mp3;*.flac;*.ogg;*.m4a\0All files\0*.*\0"
                    : "Image files\0*.png;*.jpg;*.jpeg;*.webp;*.bmp\0All files\0*.*\0");
            ofn.lpstrFile = buf; ofn.nMaxFile = MAX_PATH;
            ofn.lpstrInitialDir = initdir[0] ? initdir : nullptr;
            ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
            if (GetOpenFileNameA(&ofn)) set_text(edit, buf);
        }
        return 0;
    }
    case WM_DRAWITEM:
        if (gui_drawitem((LPDRAWITEMSTRUCT)lParam)) return TRUE;
        break;
    case WM_CTLCOLORSTATIC: {
        HDC dc = (HDC)wParam;
        SetTextColor(dc, RGB(198, 203, 212));
        SetBkColor(dc, RGB(28, 30, 36));
        return (LRESULT)g_brPage;
    }
    case WM_TIMER: {
        std::string extra, out; bool running; int ec, id;
        { std::lock_guard<std::mutex> lk(g_log_mtx); extra = g_log_extra; }
        { std::lock_guard<std::mutex> lk(g_job.mtx);
          out = g_job.output; running = g_job.running; ec = g_job.exit_code; id = g_job.id; }
        static std::string last; static int last_id = -1, last_shown = -999;
        std::string disp = extra + out;
        if (id != last_id || disp != last) {
            SetWindowTextA(g_hLog, disp.c_str());
            SendMessageA(g_hLog, EM_SETSEL, (WPARAM)-1, (LPARAM)-1);
            SendMessageA(g_hLog, EM_SCROLLCARET, 0, 0);
            last = disp; last_id = id;
        }
        EnableWindow(g_hRun, !running);
        EnableWindow(g_hStop, running);
        InvalidateRect(g_hRun, nullptr, TRUE);
        InvalidateRect(g_hStop, nullptr, TRUE);
        if (running) {
            if (last_shown != id) { set_status("Generating... output streams below."); last_shown = id; }
        } else if (id > 0 && last_shown != id) {
            if (ec == 0) set_status("Done! video.mp4 + audio.wav are in the output folder (press \"Open output folder\").");
            else { std::string s = "Job exited with error (code " + std::to_string(ec) + ") - see the log above."; set_status(s); }
            last_shown = id;
        }
        return 0;
    }
    case WM_CLOSE:
        save_settings();
        DestroyWindow(hwnd);
        return 0;
    case WM_DESTROY:
        KillTimer(hwnd, 1);
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcA(hwnd, msg, wParam, lParam);
}

// Page containers: dark colors for their child statics/edits (WM_CTLCOLOR*
// goes to the direct parent, which is the page, not the main window).
LRESULT CALLBACK PageProc(HWND h, UINT m, WPARAM w, LPARAM l) {
    switch (m) {
    case WM_COMMAND:
        // Clicks/notifications from controls ON THIS PAGE belong to the main
        // window's WndProc: WM_COMMAND goes to the control's DIRECT parent, so
        // without this forward every page-resident button is dead.
        if (g_hMain) return SendMessageA(g_hMain, m, w, l);
        break;
    case WM_CTLCOLORSTATIC: {
        HDC dc = (HDC)w;
        if ((HWND)l == g_hLog) {
            SetTextColor(dc, RGB(206, 212, 222));
            SetBkColor(dc, RGB(15, 16, 20));
            return (LRESULT)g_brLog;
        }
        SetTextColor(dc, RGB(198, 203, 212));
        SetBkColor(dc, RGB(28, 30, 36));
        return (LRESULT)g_brPage;
    }
    case WM_CTLCOLOREDIT: {
        HDC dc = (HDC)w;
        SetTextColor(dc, RGB(226, 230, 238));
        SetBkColor(dc, RGB(20, 21, 26));
        return (LRESULT)g_brEdit;
    }
    case WM_DRAWITEM:
        // owner-drawn buttons/checkboxes that live on this page
        if (gui_drawitem((LPDRAWITEMSTRUCT)l)) return TRUE;
        break;
    }
    WNDPROC orig = (WNDPROC)GetWindowLongPtrA(h, GWLP_USERDATA);
    return orig ? CallWindowProcA(orig, h, m, w, l) : DefWindowProcA(h, m, w, l);
}

HWND make_page(HWND parent, HINSTANCE hi, int id) {
    HWND h = CreateWindowExA(0, "STATIC", "", WS_CHILD | WS_VISIBLE | SS_LEFT,
                             12, 50, 916, 674, parent, (HMENU)(INT_PTR)id, hi, nullptr);
    WNDPROC orig = (WNDPROC)SetWindowLongPtrA(h, GWLP_WNDPROC, (LONG_PTR)PageProc);
    SetWindowLongPtrA(h, GWLP_USERDATA, (LONG_PTR)orig);
    return h;
}

// ---------------------------------------------------------- create controls
void create_controls(HWND hwnd) {
    HINSTANCE hi = (HINSTANCE)GetWindowLongPtrA(hwnd, GWLP_HINSTANCE);

    // segmented page toggles (owner-drawn, tab-like)
    g_hTogGen = CreateWindowExA(0, "BUTTON", "Generate", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                                12, 10, 150, 32, hwnd, (HMENU)IDC_PG_GEN, hi, nullptr);
    g_hTogOpt = CreateWindowExA(0, "BUTTON", "Options", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                                166, 10, 150, 32, hwnd, (HMENU)IDC_PG_OPT, hi, nullptr);
    use_font(g_hTogGen, g_gui_font); use_font(g_hTogOpt, g_gui_font);
    CreateWindowExA(0, "STATIC", "LTX-Video 2.3   -   C++ / CUDA engine, no Python",
                    WS_CHILD | WS_VISIBLE | SS_RIGHT, 500, 16, 428, 20, hwnd, nullptr, hi, nullptr);

    g_hPgGen = make_page(hwnd, hi, 1001);
    g_hPgOpt = make_page(hwnd, hi, 1002);

    // ---------------- Generate page ----------------
    HWND P = g_hPgGen;
    // Conditioning rows — composable toggles mirroring the workflow (image guides
    // stack with audio; positions follow LTXVAddGuide frame_idx semantics).
    const char* const img_names[3] = { "Image 1", "Image 2", "Image 3" };
    for (int i = 0; i < 3; i++) {
        int y0 = 4 + i * 28;
        g_hImgC[i] = CreateWindowExA(0, "BUTTON", img_names[i], WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                        8, y0, 88, 26, P, (HMENU)(INT_PTR)(IDC_IMG0 + i), hi, nullptr);
        use_font(g_hImgC[i], g_gui_font);
        g_hImgP[i] = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                        100, y0 + 1, 540, 24, P, (HMENU)(INT_PTR)(IDC_IMGP + i), hi, nullptr);
        use_font(g_hImgP[i], g_gui_font);
        g_hImgB[i] = CreateWindowExA(0, "BUTTON", "...", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                        644, y0, 30, 26, P, (HMENU)(INT_PTR)(IDC_IMGB + i), hi, nullptr);
        use_font(g_hImgB[i], g_gui_font);
        g_hImgPos[i] = CreateWindowExA(0, "COMBOBOX", "", WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST | WS_VSCROLL,
                        680, y0, 96, 300, P, (HMENU)(INT_PTR)(IDC_IMGPOS + i), hi, nullptr);
        SendMessageA(g_hImgPos[i], CB_ADDSTRING, 0, (LPARAM)"First");
        SendMessageA(g_hImgPos[i], CB_ADDSTRING, 0, (LPARAM)"Middle");
        SendMessageA(g_hImgPos[i], CB_ADDSTRING, 0, (LPARAM)"Last");
        use_font(g_hImgPos[i], g_gui_font);
        CreateWindowExA(0, "STATIC", "Str", WS_CHILD | WS_VISIBLE | SS_LEFT,
                        782, y0 + 3, 26, 20, P, nullptr, hi, nullptr);
        g_hImgStr[i] = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "1.0", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                        808, y0 + 1, 44, 24, P, (HMENU)(INT_PTR)(IDC_IMGSTR + i), hi, nullptr);
        use_font(g_hImgStr[i], g_gui_font);
    }
    {   // audio row
        int y0 = 88;
        g_hAudC = CreateWindowExA(0, "BUTTON", "Audio", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                        8, y0, 88, 26, P, (HMENU)IDC_AUDC, hi, nullptr);
        use_font(g_hAudC, g_gui_font);
        g_hAudP = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                        100, y0 + 1, 540, 24, P, (HMENU)IDC_AUDP, hi, nullptr);
        use_font(g_hAudP, g_gui_font);
        g_hAudB = CreateWindowExA(0, "BUTTON", "...", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                        644, y0, 30, 26, P, (HMENU)IDC_AUDB, hi, nullptr);
        use_font(g_hAudB, g_gui_font);
        CreateWindowExA(0, "STATIC", "drives the generated audio", WS_CHILD | WS_VISIBLE | SS_LEFT,
                        680, y0 + 3, 216, 20, P, nullptr, hi, nullptr);
    }
    {   // video row (V2V option — engine path lands after the image path)
        int y0 = 116;
        g_hVidC = CreateWindowExA(0, "BUTTON", "Video", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                        8, y0, 88, 26, P, (HMENU)IDC_VIDC, hi, nullptr);
        use_font(g_hVidC, g_gui_font);
        g_hVidP = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                        100, y0 + 1, 540, 24, P, (HMENU)IDC_VIDP, hi, nullptr);
        use_font(g_hVidP, g_gui_font);
        g_hVidB = CreateWindowExA(0, "BUTTON", "...", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                        644, y0, 30, 26, P, (HMENU)IDC_VIDB, hi, nullptr);
        use_font(g_hVidB, g_gui_font);
        CreateWindowExA(0, "STATIC", "video-to-video drive (engine path in progress)", WS_CHILD | WS_VISIBLE | SS_LEFT,
                        680, y0 + 3, 216, 20, P, nullptr, hi, nullptr);
    }

    CreateWindowExA(0, "STATIC", "Prompt:", WS_CHILD | WS_VISIBLE | SS_LEFT,
                    8, 144, 200, 16, P, nullptr, hi, nullptr);
    g_hPrompt = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "",
                    WS_CHILD | WS_VISIBLE | ES_MULTILINE | ES_AUTOVSCROLL | WS_VSCROLL,
                    8, 162, 900, 76, P, (HMENU)IDC_PROMPT, hi, nullptr);
    use_font(g_hPrompt, g_big_font);

    CreateWindowExA(0, "STATIC", "Negative prompt:", WS_CHILD | WS_VISIBLE | SS_LEFT,
                    8, 240, 200, 16, P, nullptr, hi, nullptr);
    g_hNeg = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "",
                    WS_CHILD | WS_VISIBLE | ES_MULTILINE | ES_AUTOVSCROLL | WS_VSCROLL,
                    8, 258, 900, 36, P, (HMENU)IDC_NEG, hi, nullptr);
    use_font(g_hNeg, g_big_font);

    CreateWindowExA(0, "STATIC", "Seed:", WS_CHILD | WS_VISIBLE | SS_LEFT,
                    8, 306, 36, 20, P, nullptr, hi, nullptr);
    g_hSeed = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "42",
                    WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                    46, 302, 56, 26, P, (HMENU)IDC_SEED, hi, nullptr);
    use_font(g_hSeed, g_gui_font);
    g_hRandSeed = CreateWindowExA(0, "BUTTON", "Random seed", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                    108, 299, 118, 32, P, (HMENU)IDC_RANDSEED, hi, nullptr);
    use_font(g_hRandSeed, g_gui_font);
    CreateWindowExA(0, "STATIC", "Duration (sec):", WS_CHILD | WS_VISIBLE | SS_LEFT,
                    234, 306, 96, 20, P, nullptr, hi, nullptr);
    g_hDur = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "5",
                    WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                    334, 302, 56, 26, P, (HMENU)IDC_DUR, hi, nullptr);
    use_font(g_hDur, g_gui_font);

    g_hRun = CreateWindowExA(0, "BUTTON", "Generate video", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                    404, 296, 150, 38, P, (HMENU)IDC_RUN, hi, nullptr);
    g_hStop = CreateWindowExA(0, "BUTTON", "Stop", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW | WS_DISABLED,
                    564, 296, 80, 38, P, (HMENU)IDC_STOP, hi, nullptr);
    g_hOpenOut = CreateWindowExA(0, "BUTTON", "Open output folder", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                    654, 296, 170, 38, P, (HMENU)IDC_OPENOUT, hi, nullptr);
    use_font(g_hRun, g_gui_font); use_font(g_hStop, g_gui_font); use_font(g_hOpenOut, g_gui_font);

    CreateWindowExA(0, "STATIC", "Output log:", WS_CHILD | WS_VISIBLE | SS_LEFT,
                    8, 346, 120, 18, P, nullptr, hi, nullptr);
    g_hLog = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "",
                    WS_CHILD | WS_VISIBLE | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL | WS_HSCROLL,
                    8, 366, 900, 298, P, (HMENU)IDC_LOG, hi, nullptr);
    use_font(g_hLog, g_mono_font);

    // ---------------- Options page ----------------
    P = g_hPgOpt;
    CreateWindowExA(0, "STATIC", "Model paths and folders", WS_CHILD | WS_VISIBLE | SS_LEFT,
                    8, 8, 400, 20, P, nullptr, hi, nullptr);
    for (int i = 0; i < IDC_OPT_N; i++) {
        int y = 34 + i * 34;
        CreateWindowExA(0, "STATIC", g_opts[i].label, WS_CHILD | WS_VISIBLE | SS_LEFT,
                        8, y + 3, 222, 20, P, nullptr, hi, nullptr);
        g_hOpt[i] = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "",
                        WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                        236, y, 672, 26, P, (HMENU)(INT_PTR)(IDC_OPT0 + i), hi, nullptr);
        use_font(g_hOpt[i], g_gui_font);
    }
    int wy = 34 + IDC_OPT_N * 34 + 12;      // web section
    CreateWindowExA(0, "STATIC", "Web interface (optional, off by default)", WS_CHILD | WS_VISIBLE | SS_LEFT,
                    8, wy, 420, 20, P, nullptr, hi, nullptr);
    g_hWebChk = CreateWindowExA(0, "BUTTON", "Enable web interface", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                    8, wy + 24, 220, 26, P, (HMENU)IDC_WEBCHK, hi, nullptr);
    use_font(g_hWebChk, g_gui_font);
    CreateWindowExA(0, "STATIC", "port", WS_CHILD | WS_VISIBLE | SS_LEFT,
                    238, wy + 26, 36, 20, P, nullptr, hi, nullptr);
    g_hWebPort = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "8791",
                    WS_CHILD | WS_VISIBLE | ES_NUMBER | ES_AUTOHSCROLL,
                    278, wy + 22, 64, 26, P, (HMENU)IDC_WEBPORT, hi, nullptr);
    use_font(g_hWebPort, g_gui_font);
    g_hSave = CreateWindowExA(0, "BUTTON", "Save settings", WS_CHILD | WS_VISIBLE | BS_OWNERDRAW,
                    8, wy + 62, 160, 36, P, (HMENU)IDC_SAVE, hi, nullptr);
    use_font(g_hSave, g_gui_font);
    CreateWindowExA(0, "STATIC", "Settings also save automatically when you run a job.",
                    WS_CHILD | WS_VISIBLE | SS_LEFT, 180, wy + 70, 500, 20, P, nullptr, hi, nullptr);
    CreateWindowExA(0, "STATIC",
                    "Output per run: video.mp4 (H.264, 24 fps), audio.wav (48 kHz stereo), frames.rgb24.\n"
                    "All models live on the J: drive; the engine itself needs no Python and no GPU driver changes.",
                    WS_CHILD | WS_VISIBLE | SS_LEFT, 8, wy + 112, 900, 40, P, nullptr, hi, nullptr);

    ShowWindow(g_hPgOpt, SW_HIDE);

    // status bar (main window child, always visible)
    g_hStatus = CreateWindowExA(0, "STATIC", "Ready.", WS_CHILD | WS_VISIBLE | SS_LEFT,
                    12, 732, 916, 20, hwnd, (HMENU)0xBAD, hi, nullptr);
    use_font(g_hStatus, g_gui_font);

    load_settings();
}
} // namespace

// ------------------------------------------------------------------- entry
int win_gui_run() {
    FreeConsole(); // clean desktop app: no console window when double-clicked

    INITCOMMONCONTROLSEX icc{ sizeof(icc), ICC_STANDARD_CLASSES };
    InitCommonControlsEx(&icc);

    g_gui_font = CreateFontA(-12, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                             OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                             DEFAULT_PITCH, "Segoe UI");
    g_mono_font = CreateFontA(-13, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                              OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, DRAFT_QUALITY,
                              DEFAULT_PITCH, "Consolas");
    g_big_font = CreateFontA(-14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                             OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                             DEFAULT_PITCH, "Segoe UI");
    g_brPage = CreateSolidBrush(RGB(28, 30, 36));
    g_brEdit = CreateSolidBrush(RGB(20, 21, 26));
    g_brLog  = CreateSolidBrush(RGB(15, 16, 20));

    g_ini         = exe_dir() + "\\gui_config.ini";
    g_prompt_file = exe_dir() + "\\gui_prompt.txt";
    g_neg_file    = exe_dir() + "\\gui_negative.txt";

    WNDCLASSEX wc{ sizeof(wc) };
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = GetModuleHandleA(nullptr);
    wc.hCursor = LoadCursorA(nullptr, (LPCSTR)IDC_ARROW);
    wc.hbrBackground = g_brPage;
    wc.lpszClassName = "ltxstrata_gui";
    RegisterClassExA(&wc);

    const int CLIENT_W = 940, CLIENT_H = 760;
    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    RECT rc{ 0, 0, CLIENT_W, CLIENT_H };
    AdjustWindowRect(&rc, style, FALSE);

    HWND hwnd = CreateWindowExA(0, "ltxstrata_gui", "ltx-strata  -  LTX-Video 2.3 Generator",
                    style, CW_USEDEFAULT, CW_USEDEFAULT,
                    rc.right - rc.left, rc.bottom - rc.top,
                    nullptr, nullptr, GetModuleHandleA(nullptr), nullptr);
    if (!hwnd) return 1;
    g_hMain = hwnd;

    create_controls(hwnd);
    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);
    SetTimer(hwnd, 1, 250, nullptr);

    MSG msg;
    while (GetMessageA(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }
    return (int)msg.wParam;
}

int ltx_run_process(const std::string& cmdline) {
    std::vector<char> cmdv(cmdline.begin(), cmdline.end());
    cmdv.push_back('\0');
    STARTUPINFOA si{ sizeof(si) };
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, cmdv.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi))
        return -2;
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD ec = 1;
    GetExitCodeProcess(pi.hProcess, &ec);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return (int)ec;
}

int ltx_run_process_capture(const std::string& cmdline, std::string& out, int timeout_ms) {
    std::vector<char> cmdv(cmdline.begin(), cmdline.end());
    cmdv.push_back('\0');
    SECURITY_ATTRIBUTES sa{ sizeof(sa), NULL, TRUE };
    HANDLE rd = NULL, wr = NULL;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return -2;
    STARTUPINFOA si{ sizeof(si) };
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = wr;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, cmdv.data(), nullptr, nullptr, TRUE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        CloseHandle(rd); CloseHandle(wr);
        return -2;
    }
    CloseHandle(wr);
    char buf[4096];
    DWORD got = 0;
    while (ReadFile(rd, buf, sizeof(buf), &got, nullptr) && got) out.append(buf, got);
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, timeout_ms > 0 ? (DWORD)timeout_ms : INFINITE);
    DWORD ec = 1;
    GetExitCodeProcess(pi.hProcess, &ec);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return (int)ec;
}