#pragma once
// Native Win32 GUI for ltx-strata — the primary desktop interface.
// Launched with no arguments or --gui. Runs engine jobs as child processes and
// shows their live output in a window; the web interface is optional (toggled
// inside the window via web_server_start/stop).
int win_gui_run();