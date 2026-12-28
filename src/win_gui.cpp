// win_gui.cpp — native Win32 desktop GUI for ltx-strata.
// Primary interface: a friendly labeled form (no CLI jargon). Runs engine jobs
// as child processes, streams their output into a log pane. The web interface is
// optional — a checkbox starts/stops the embedded HTTP server.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commctrl.h>
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include "win_gui.hpp"
#include "server.hpp"

#pragma comment(lib, "comctl32.lib")

// ------------------------------------------------------------ default paths
namespace {
const char* DEF_D5   = "build/dump5d";
const char* DEF_D6   = "build/dump6d";
const char* DEF_GGUF = "J:/ComfyUI-Dekstop/ComfyUI/ComfyUI/models/diffusion_models/ltx-2-3-22b-dev-Q4_K_M.gguf";
const char* DEF_UPS  = "J:/ComfyUI-Dekstop/ComfyUI/ComfyUI/models/latent_upscale_models/ltx-2.3-spatial-upscaler-x2-1.1.safetensors";
const char* DEF_VAEV = "J:/ComfyUI-Dekstop/ComfyUI/ComfyUI/models/vae/LTX23_video_vae_bf16.safetensors";
const char* DEF_LORA = "J:/ComfyUI-Dekstop/ComfyUI/ComfyUI/models/loras/ltx-2.3-22b-distilled-lora-dynamic_fro09_avg_rank_105_bf16.safetensors";

// ------------------------------------------------------- self-contained job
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

// ------------------------------------------------------------- control ids
enum {
    IDC_OP = 100,
    IDC_F_D5 = 101, IDC_F_D6 = 102, IDC_F_GGUF = 103,
    IDC_F_UPS = 104, IDC_F_VAEV = 105, IDC_F_LORA = 106,
    IDC_RUN = 200, IDC_STOP = 201, IDC_WEBCHK = 202, IDC_WEBPORT = 203,
    IDC_LOG = 204, IDC_STATUS = 205
};

HWND g_hOp, g_hRun, g_hStop, g_hWebChk, g_hWebPort, g_hLog, g_hStatus;
HWND g_hF[6];
HFONT g_gui_font = nullptr, g_mono_font = nullptr;

std::string get_text(HWND h) {
    int n = GetWindowTextLengthA(h);
    std::vector<char> b(n + 1);
    GetWindowTextA(h, b.data(), n + 1);
    return std::string(b.data());
}
void set_text(HWND h, const std::string& s) { SetWindowTextA(h, s.c_str()); }
void use_font(HWND h, HFONT f) { SendMessageA(h, WM_SETFONT, (WPARAM)f, TRUE); }

// ------------------------------------------------------------------ WndProc
LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
    case WM_COMMAND: {
        int id = LOWORD(wParam);
        int code = HIWORD(wParam);
        if (id == IDC_RUN && code == BN_CLICKED) {
            if (g_job.running) break;
            int sel = (int)SendMessageA(g_hOp, CB_GETCURSEL, 0, 0);
            std::string d5   = get_text(g_hF[0]);
            std::string d6   = get_text(g_hF[1]);
            std::string gguf = get_text(g_hF[2]);
            std::string ups  = get_text(g_hF[3]);
            std::string vaev = get_text(g_hF[4]);
            std::string lora = get_text(g_hF[5]);
            std::vector<std::string> args;
            switch (sel) {
                case 0: args = { "--pipe-test", d5, d6, gguf, ups, vaev, lora }; break;
                case 1: args = { "--pipe-test", d5, d6, gguf, ups, vaev };       break;
                case 2: args = { "--selftest-arena" };                           break;
                case 3: args = { "--ktest" };                                    break;
                case 4: args = { "--inspect", gguf };                            break;
                default: break;
            }
            if (args.empty()) { set_text(g_hStatus, "Nothing to run."); break; }
            if (!start_job(args)) { set_text(g_hStatus, "Could not start job (is one already running?)."); break; }
            set_text(g_hStatus, "Running...");
        } else if (id == IDC_STOP && code == BN_CLICKED) {
            stop_job();
            set_text(g_hStatus, "Stopping...");
        } else if (id == IDC_WEBCHK && code == BN_CLICKED) {
            int checked = (int)SendMessageA(g_hWebChk, BM_GETCHECK, 0, 0);
            int port = 8791;
            std::string p = get_text(g_hWebPort);
            if (!p.empty()) port = atoi(p.c_str());
            if (checked) {
                web_server_start(port);
                set_text(g_hStatus, "Web interface enabled at http://127.0.0.1:" + std::to_string(port) + "/");
            } else {
                web_server_stop();
                set_text(g_hStatus, "Web interface disabled.");
            }
        }
        return 0;
    }
    case WM_TIMER: {
        std::string out; bool running; int ec, id;
        {
            std::lock_guard<std::mutex> lk(g_job.mtx);
            out = g_job.output; running = g_job.running; ec = g_job.exit_code; id = g_job.id;
        }
        static std::string last; static int last_id = -1;
        if (id != last_id || out != last) {
            SetWindowTextA(g_hLog, out.c_str());
            SendMessageA(g_hLog, EM_SETSEL, (WPARAM)-1, (LPARAM)-1);
            SendMessageA(g_hLog, EM_SCROLLCARET, 0, 0);
            last = out; last_id = id;
        }
        EnableWindow(g_hRun, !running);
        EnableWindow(g_hStop, running);
        char buf[160];
        if (running) std::snprintf(buf, sizeof(buf), "Running job #%d ...", id);
        else if (id > 0) std::snprintf(buf, sizeof(buf), "%s  (job #%d, exit %d)", ec == 0 ? "Finished" : "Exited with error", id, ec);
        else std::snprintf(buf, sizeof(buf), "Ready.");
        if (get_text(g_hStatus).rfind("Web interface", 0) != 0 || running || id != last_id)
            set_text(g_hStatus, buf);
        return 0;
    }
    case WM_DESTROY:
        KillTimer(hwnd, 1);
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcA(hwnd, msg, wParam, lParam);
}

// ---------------------------------------------------------- create controls
void create_controls(HWND hwnd) {
    HINSTANCE hi = (HINSTANCE)GetWindowLongPtrA(hwnd, GWLP_HINSTANCE);

    CreateWindowExA(0, "STATIC", "Operation:", WS_CHILD | WS_VISIBLE | SS_LEFT,
                    15, 17, 90, 20, hwnd, nullptr, hi, nullptr);
    g_hOp = CreateWindowExA(0, "COMBOBOX", "", WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST | WS_VSCROLL,
                    110, 13, 430, 300, hwnd, (HMENU)IDC_OP, hi, nullptr);
    const char* ops[] = {
        "Generate video - full pipeline (with LoRA)",
        "Generate video - pipeline (no LoRA)",
        "Arena self-test (quick GPU check)",
        "Kernel checks",
        "Inspect model file"
    };
    for (auto o : ops) SendMessageA(g_hOp, CB_ADDSTRING, 0, (LPARAM)o);
    SendMessageA(g_hOp, CB_SETCURSEL, 0, 0);
    use_font(g_hOp, g_gui_font);

    struct Field { const char* label; const char* def; };
    Field fields[] = {
        { "Base conditioning dir:", DEF_D5 },
        { "Reference dir:",         DEF_D6 },
        { "Model (GGUF):",          DEF_GGUF },
        { "Latent upscaler:",       DEF_UPS },
        { "Video VAE:",             DEF_VAEV },
        { "LoRA (optional):",       DEF_LORA },
    };
    int y = 50;
    for (int i = 0; i < 6; i++) {
        CreateWindowExA(0, "STATIC", fields[i].label, WS_CHILD | WS_VISIBLE | SS_LEFT,
                        15, y + 2, 170, 20, hwnd, nullptr, hi, nullptr);
        g_hF[i] = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", fields[i].def,
                        WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                        190, y, 575, 24, hwnd, (HMENU)(INT_PTR)(IDC_F_D5 + i), hi, nullptr);
        use_font(g_hF[i], g_gui_font);
        y += 30;
    }

    g_hRun = CreateWindowExA(0, "BUTTON", "Run", WS_CHILD | WS_VISIBLE | BS_DEFPUSHBUTTON,
                    15, y + 8, 110, 34, hwnd, (HMENU)IDC_RUN, hi, nullptr);
    g_hStop = CreateWindowExA(0, "BUTTON", "Stop", WS_CHILD | WS_VISIBLE | WS_DISABLED,
                    135, y + 8, 110, 34, hwnd, (HMENU)IDC_STOP, hi, nullptr);
    g_hWebChk = CreateWindowExA(0, "BUTTON", "Enable web interface", WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX,
                    270, y + 14, 175, 24, hwnd, (HMENU)IDC_WEBCHK, hi, nullptr);
    CreateWindowExA(0, "STATIC", "port", WS_CHILD | WS_VISIBLE | SS_LEFT,
                    452, y + 14, 32, 24, hwnd, nullptr, hi, nullptr);
    g_hWebPort = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "8791", WS_CHILD | WS_VISIBLE | ES_NUMBER | ES_AUTOHSCROLL,
                    486, y + 12, 58, 24, hwnd, (HMENU)IDC_WEBPORT, hi, nullptr);
    use_font(g_hRun, g_gui_font); use_font(g_hStop, g_gui_font);
    use_font(g_hWebChk, g_gui_font); use_font(g_hWebPort, g_gui_font);

    int ly = y + 54;
    CreateWindowExA(0, "STATIC", "Output:", WS_CHILD | WS_VISIBLE | SS_LEFT,
                    15, ly, 100, 18, hwnd, nullptr, hi, nullptr);
    g_hLog = CreateWindowExA(WS_EX_CLIENTEDGE, "EDIT", "",
                    WS_CHILD | WS_VISIBLE | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL | WS_HSCROLL,
                    15, ly + 20, 750, 250, hwnd, (HMENU)IDC_LOG, hi, nullptr);
    use_font(g_hLog, g_mono_font);

    g_hStatus = CreateWindowExA(0, "STATIC", "Ready.", WS_CHILD | WS_VISIBLE | SS_LEFT,
                    15, ly + 280, 750, 20, hwnd, (HMENU)IDC_STATUS, hi, nullptr);
    use_font(g_hStatus, g_gui_font);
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

    WNDCLASSEX wc{ sizeof(wc) };
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = GetModuleHandleA(nullptr);
    wc.hCursor = LoadCursorA(nullptr, (LPCSTR)IDC_ARROW);
    wc.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
    wc.lpszClassName = "ltxstrata_gui";
    RegisterClassExA(&wc);

    const int CLIENT_W = 780, CLIENT_H = 620;
    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    RECT rc{ 0, 0, CLIENT_W, CLIENT_H };
    AdjustWindowRect(&rc, style, FALSE);

    HWND hwnd = CreateWindowExA(0, "ltxstrata_gui", "ltx-strata  -  LTX-Video 2.3 Engine",
                    style, CW_USEDEFAULT, CW_USEDEFAULT,
                    rc.right - rc.left, rc.bottom - rc.top,
                    nullptr, nullptr, GetModuleHandleA(nullptr), nullptr);
    if (!hwnd) return 1;

    create_controls(hwnd);
    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);
    SetTimer(hwnd, 1, 400, nullptr);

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