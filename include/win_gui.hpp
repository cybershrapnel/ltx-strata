#pragma once
// Native Win32 GUI for ltx-strata — the primary desktop interface.
#include <string>
// Launched with no arguments or --gui. Runs engine jobs as child processes and
// shows their live output in a window; the web interface is optional (toggled
// inside the window via web_server_start/stop).
int win_gui_run();

// Run a command line directly via CreateProcessA (no cmd.exe, so Windows
// quoting rules apply as-is; no console window). Returns the exit code,
// or -2 if the process could not be spawned. Used for ffmpeg muxing.
int ltx_run_process(const std::string& cmdline);