#pragma once
// ltx-strata dual-app: local HTTP server + web GUI + job runner + CLI client.
// The server spawns the engine's own command-line modes as child processes and
// streams their stdout back to the browser, so no engine code is refactored.

#ifdef __cplusplus
extern "C++" {
#endif

int  gui_default_port();                 // default listen port
int  serve_cmd(int argc, char** argv);   // --serve [--port N]   (blocks)
int  gui_launch(int port);               // no-args/--gui: serve + open browser (blocks)
int  client_status(int argc, char** argv); // --status [--port N]
int  client_run(int argc, char** argv);    // --run <mode> [args...] [--port N]
int  client_stop(int argc, char** argv);   // --stop [--port N]
int  client_logs(int argc, char** argv);   // --logs [--port N]

// Optional web interface control (used by the native GUI's checkbox).
void web_server_start(int port);           // start on a background thread if not running
void web_server_stop();                    // stop the running web server
bool web_server_is_running();

#ifdef __cplusplus
}
#endif