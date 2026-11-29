#pragma once

// Yoidgen Streamline tap: hooks the game's Streamline calls (sl.interposer.dll exports) to see exactly
// what the game hands DLSS / DLSS-G every frame: tagged resources with their D3D12 states, and the
// per-frame camera constants (matrices, jitter, motion-vector scale and conventions).
// This is the integration point the warp mod will use: at DLSS evaluate the depth, motion vectors
// and colour are valid, their states are known, and we get the engine's own D3D12 command list.

#include <cstdint>

struct ID3D12Resource;
#include <string>

namespace yoidgen_sl {

// Hooks sl.interposer.dll once it is loaded. Safe to call every frame.
void install();
bool installed();
std::string status();
std::string flip_spy_status();
void set_pad_track(bool on);           // stick: the warp follows the game's own frame steps (see port_pad_track_edit.py)
bool pad_track();
void set_pad_lead(float frames);       // stick: a game frame holds the stick's turn up to this many frame times past its input
float pad_lead();
// NvAPI_D3D12_SetFlipConfig with frames-per-batch (0 = metering off). queue: nullptr = the one DLSS-G last used.
// Returns the NvAPI status, or -999 when the call is not available.
int flip_config(void* queue, uint32_t frames_per_batch);
void set_flip_meter_active(bool on);   // while on, DLSS-G's own SetFlipConfig calls are swallowed   // NvAPI_D3D12_SetFlipConfig / NvAPI_D3D_SetReflexSync calls seen (DLSS-G's flip metering)

// Text log of every Streamline call for the next `frames` presents.
void request_trace(int frames, const std::string& file);
void start_mouse_log(double seconds, const std::string& file);   // per game frame: camera, counts, the model's state (csv)
std::string mouse_log_status();
// Copy every tagged resource (and the upscaler output after evaluate) at the next DLSS evaluate,
// read them back a few frames later and write DDS files into `dir`.
void request_capture(const std::string& dir);
std::string last_capture_result();

// Frame Generation: force DLSS-G off while the game believes it is on (keeps the HUD-less / UI tags).
void set_force_fg_off(bool v);
bool force_fg_off();
uint32_t game_fg_mode();   // UINT_MAX until the game sets options
uint32_t game_fg_flags();  // DLSSGFlags the game last passed (8 = retain resources when off)
void set_fg_release(bool v);   // experiment: clear "retain resources when off" while the mode is forced off
bool fg_release();
// Read back the tagged HUD-less colour, UI colour+alpha, depth, motion vectors and upscaler output at the
// next present, using their tagged states.
void request_present_capture(const std::string& dir);

// Inputs the game handed Streamline for the frame being presented.
struct FrameInputs {
    ID3D12Resource* hudless{};  uint32_t hudless_state{};   // 4K final colour without UI (HDR10 PQ, R10G10B10A2)
    ID3D12Resource* ui{};       uint32_t ui_state{};        // 4K UI colour + alpha (R8G8B8A8_SRGB, straight alpha)
    ID3D12Resource* depth{};    uint32_t depth_state{};     // render-res depth, reversed-Z
    ID3D12Resource* mv{};       uint32_t mv_state{};        // render-res motion vectors (UV units, prev - cur)
    ID3D12Resource* albedo{};      uint32_t albedo_state{};       // render-res diffuse albedo (ray reconstruction input; may be absent)
    ID3D12Resource* spec_albedo{}; uint32_t spec_albedo_state{};  // render-res specular albedo (same)
    uint32_t frame{};
    float jitter[2]{}, mv_scale[2]{};
    float view_to_clip[16]{}, clip_to_prev_clip[16]{};     // row-major as Streamline gives them
    float cam_pos[3]{}, cam_fwd[3]{}, cam_up[3]{}, cam_right[3]{};
    float cam_near{}, cam_far{}, cam_fov{};
    bool depth_inverted{}, camera_motion_included{};
    bool reset{};                   // the game's reset flag for this frame (camera cut): nothing before it is valid
    double input_time{};            // when the game sampled input for this frame (latency marker), 0 if unknown
    const void* frame_token{};      // Streamline's token object for this frame (for our latency markers)
};
// Latest inputs; returns false if the game has not tagged HUD-less colour + depth + MVs (FG must be enabled in game).
bool get_frame_inputs(FrameInputs& out);
// The game's camera data (slSetConstants) paired with the frame whose HUD-less colour is tagged, not simply the newest:
// the game thread sets the NEXT frame's constants while this frame's present is still held, and during a fast swing
// the next frame's camera motion differs from this one's by 20-30% (ground-truth dumps: the static world then
// "moves" 5-110 px, its history is erased, and the warp lands that far off).
void set_pair_constants(bool on);
struct PairStats { uint64_t frames{}, ahead{}, behind{}, missing{}; };
PairStats pair_stats();

// Synchronous readback of a texture (subresource 0) in `state` to a DDS file (stalls; for debugging dumps).
bool dump_texture(ID3D12Resource* r, uint32_t state, const std::string& path, std::string& note);

// Input probe: how the game reads the mouse, on which threads, and counts-per-degree calibration.
struct InputProbe {
    std::string hooks;
    uint64_t data_calls{}, buffer_calls{}, data_mouse{}, buffer_mouse{}, absolute_events{}, mouse_events{};
    int64_t total_dx{}, total_dy{};
    uint64_t pad_events{};               // virtual counts from the controller's right stick (set_pad_input)
    int pad_index{-1};                   // XInput user index in use, -1 none connected
    uint32_t input_thread{}, sim_thread{}, present_thread{}, present_marker_thread{};
    uint64_t pcl_markers{};
    uint32_t last_frame_token{};
    double frame_dt_ms{};
    // least squares through the origin: degrees = k * counts
    double n{}, sxx{}, sxy{}, syy{}, pxx{}, pxy{}, pyy{};
    double last_dx{}, last_dyaw{}, last_dy{}, last_dpitch{};
    // when the game processes mouse events relative to its next input sample
    double phase_events{}, phase_sum_ms{}, phase_within_2ms{};
    // timing / smoothing fit (see fit_timing): best split offset after the input-sample marker, fits, residuals
    bool fit_valid{};
    double fit_delta_ms{}, fit_r2_yaw{}, fit_r2_yaw_at0{}, fit_k_yaw{}, fit_r2_pitch{}, fit_k_pitch{}, fit_frames{};
    double fit_resid_deg{}, fit_resid_lag_deg{}, fit_lag[3]{};
    bool anchor_valid{};
    double anchor_c_yaw{};
    // orbit pivot relative to the camera (metres): distance ahead, to the right, up
    bool pivot_ok{};
    double pivot_d{}, pivot_s{}, pivot_h{}, pivot_frames{};
};
InputProbe input_probe();
void reset_calibration();
// Mouse counts the game has received after time t (QueryPerformanceCounter seconds, see now_seconds()).
bool mouse_since(double t, double& dx, double& dy);
double now_seconds();
void mouse_totals(int64_t& x, int64_t& y);
// Running mouse totals at time t (the GPU's late-latched turn is newest total - these).
void mouse_total_at(double t, int64_t& x, int64_t& y);
void mouse_total_raw(double t, int64_t& x, int64_t& y);   // the same without the game's input-delay fit: t is our own clock time
// Mouse counts the game has consumed for this frame (fractional): from the frame's camera angle when the anchor is
// calibrated (returns true), otherwise from the timing fit at time t. And the counts received since then.
bool frame_base(uint32_t frame, double t, double& bx, double& by);
// Everything the mouse warp needs for one frame, from the calibration of that frame's field of view
// (normal look and aiming have their own sensitivity, pivot and anchor). ok = false: do not turn this frame.
struct MouseFrame {
    bool ok{};
    const char* why{""};
    double fov_deg{}, frames{}, r2_yaw{}, r2_pitch{};
    double k_yaw{}, k_pitch{};          // degrees per count
    double base_x{}, base_y{};          // counts the game consumed for this frame (fractional)
    double dx{}, dy{};                  // counts received since (at the time of the call)
    bool anchored{};
    bool pivot_ok{};
    double pivot_d{}, pivot_s{}, pivot_h{};
    double pivot_rejected{};            // frames left out of the pivot fit (camera moved by more than a turn)
    double pitch_deg{};                 // the frame's camera pitch (for the pitch limit)
    double pitch_lim{};                 // the game's pitch limit (deg), 0 = none
    double pitch_lo{}, pitch_hi{};      // its range (deg; with pitch_lim > 0) - port_cam_ctx_edit.py
    bool yaw_lim{};                     // a yaw range around the player's facing (ladders...)
    double yaw_deg{}, yaw_lo{}, yaw_hi{}, body_yaw{};
    bool frozen{};                      // the game owns the camera / takes no input: ok, but turn scale 0 (port_cam_freeze_edit.py)
};
MouseFrame mouse_frame(uint32_t frame);
void set_mouse_model(int v);   // 2: no anchor, live pivot, k shared across FoV groups (2026-11-24); 1: the model before
int mouse_model();
bool mouse_since_frame(uint32_t frame, double t, double& dx, double& dy);
// A persistently mapped, GPU-visible int32[2] that the input hook keeps at the running mouse totals (or nullptr).
void set_mouse_mirror(volatile int32_t* p);
// Controller right stick (XInput) into the same running totals as virtual mouse counts: the mouse warp and the late
// latch then turn with the stick like with a mouse (the fit learns its degrees per count). Starts the poll thread once.
void set_pad_input(bool on);
void set_pad_curve(bool on);          // learn the game's stick response (turn rate by deflection) instead of a constant rate
bool pad_curve();
// the game's own camera-input values, pushed once per game frame by the embedded Lua hook (see YoidgenProbe)
void cam_push(double is_mouse, double yaw_speed, double pitch_speed, double yaw_max, double pitch_max, double acc_s, double dec_s, double raw_x,
              double raw_y, double intensity, double op, double mouse_x, double mouse_y);
std::string cam_status();
// camera context, pushed every frame by the embedded Lua (port_cam_ctx_edit.py): kind 0 player camera, 1 the game's own
// (cutscene, menu, inspect, grab...), 2 none; input locked; the live turn range (start, width, deg); the body's yaw
void cam_ctx_push(double kind, double inop, double ys, double yw, double ps, double pw, double body, double body_ok, double lim_ok, double aim3p = 0.0);
bool cam_aim_3p();
void cam_type_push(int t);   // auto mode: the game's camera (port_auto_mode_edit.py)
int cam_type();               // 0 other, 1 third person, 2 first person, 3 aiming (ADS); 0 when not fresh
void set_diag(bool on);       // Yoidgen's "extra diagnostics" (the probe's panel / keys follow it)
bool diag_on();
void probe_key(int bits);     // probe actions from Yoidgen's key table: 1 dump, 2 capture images, 4 trace
int probe_key_take();
bool flip_meter_working();    // our hardware flip metering calls succeed (RTX 50 + its driver)
void flip_meter_counts(uint64_t& calls, uint64_t& failed);   // our SetFlipConfig calls so far, and how many failed
// scopes and dot sights, pushed every frame by the embedded Lua (port_scope_sight_edit.py): the scope up (visible),
// a dot sight aimed, the scope filter's parameters (ScopeOffset xy, ScopeScale, ReticleOffset xy, ReticleScale,
// FrontRingOffset xy, FrontRingRadius, VignettingOffset xy, VignettingRadius, LensImageScale, ZoomIndex, ZoomRatio,
// ZoomRate - port_scope_zoom_edit.py)
void sight_ctx_push(double scope_vis, double dot_ads, const float* p, int n);
// the game's scope replaced (port_scope_replace_edit.py): set by the warp each frame, read by the embedded Lua
void set_scope_replace(int on);     // 1: the embedded Lua makes the game's scope filter neutral while it is up
int scope_replace();
float scope_lens_scale();   // LensImageScale of the newest scope update (0 = none)
bool scope_visible();
bool dot_sight_ads();
void scope_params(float* p16, float* prev16 = nullptr);
std::string sight_status();   // aiming in third person right now (port_aim_margin_edit.py)
void set_cam_gate(bool on);    // no input turn while the game owns the camera (fix, on)
bool cam_gate();
void set_cam_clamp(bool on);   // keep the warp inside the game's live view range (fix, on)
bool cam_clamp();
std::string cam_ctx_status();
void timed_log_add(uint32_t frame, double now, double input_time, double shown, double tr, double base_x, double base_y, double xr, double yr,
                   double k_yaw, double k_pitch);   // one row per real frame while the mouse log runs
void gen_log_add(uint32_t frame, int k, int mult, int path, double now, double shown, double t_sample, double base_x, double base_y, double xs,
                 double ys, double k_yaw, double yaw_deg, double pitch_deg, double real_yaw_deg, double in_interval);
void set_pad_cont(bool on);           // the stick's counts read continuously (fraction of a lump / continued at its rate)
bool pad_cont();
void set_cal_keep(bool on);           // yoidgen_calibration.txt: loaded at start, written as it changes
bool cal_keep();
std::string cal_keep_status();
void set_pad_ramp(bool on);           // the stick's turn rate follows the game's own ramp up / down
bool pad_ramp();
std::string pad_curve_status();
// Report a Streamline PC-latency marker (sl::PCLMarker value) for a frame token from FrameInputs.
void pcl_marker(uint32_t marker, const void* token);

// Call once per present (present thread): advances trace / capture readback.
void on_present();

// Reflex (sl.reflex): what the game asked for, how long slReflexSleep holds it each frame, and test overrides.
struct ReflexInfo {
    bool hooked_options{false}, hooked_sleep{false}, have_options{false};
    uint32_t mode{0};            // 0 off, 1 low latency, 2 low latency + boost (as the game set it)
    uint32_t frame_limit_us{0};  // 0 = no Reflex frame cap
    bool markers_optimize{false};
    uint64_t set_calls{0}, sleeps{0};
    double sleep_ms{0};          // average time inside slReflexSleep
    double sleep_max_ms{0};      // worst over the last second
};
ReflexInfo reflex_info();
// -1 = as the game set it
void set_reflex_override(int mode, int frame_limit_us);

// Yoidgen frame cap: the game is held at the start of its frame (inside its slReflexSleep call, before it reads
// input), like Reflex's own limiter. interval_s = game frame interval, 0 = off.
void set_frame_limit(double interval_s);
void set_limiter_phase(double start_time_s);   // present thread: a time a frame should start (0 = own schedule); repeats every interval
void shift_frame_limit(double dt_s);   // move the limiter's schedule (+ = later) from the next frame start on
struct LimiterInfo {
    double interval_ms{0};
    uint64_t frames{0};
    double wait_ms{0};          // average hold per frame
    double slow_pct{0};         // frames that started after their slot (game slower than the cap), recent %
    double start_err_ms{0};     // average |start - slot| for held frames (limiter precision)
};
LimiterInfo limiter_info();
// GPU utilization (port_dyn_cap6_edit.py): NVAPI's graphics-engine load %, polled 10x / s on its own thread
void gpu_util_start();
bool gpu_util_avg(double from_t, double& pct, double& span_s);   // average of the samples since from_t (qpc seconds)
std::string gpu_util_status();
bool reflex_sleep_hooked();    // false: Reflex could not be hooked this launch (its mode cannot be changed either)
void limiter_frame_start();    // the game's frame start, from another hook: runs the limiter when Reflex's sleep is not hooked

// Repeatable camera swings for A/B tests: the raw mouse moves are recorded (relative, with their times) together with
// marks where a ground-truth dump should be taken; a replay sends the same moves back through SendInput on its own
// thread at the same times and counts the marks it passes (the warp takes a dump at each).
void swing_record(bool on);
bool swing_recording();
void swing_mark();                       // while recording: a dump here
void swing_cut(double a, double b);      // while recording: cut [a, b] (now_seconds) out of the clock (a dump's hang)
struct SwingInfo { size_t events{}; size_t marks{}; double length{}; bool replaying{}; double progress{}; };
SwingInfo swing_info();
bool swing_save(const std::string& path);
bool swing_load(const std::string& path);
bool swing_replay_start(bool backwards = false);   // backwards: the moves undone in reverse order, no marks
void swing_replay_stop();
bool swing_replaying();
int swing_take_marks();                  // marks the replay passed since the last call

}
