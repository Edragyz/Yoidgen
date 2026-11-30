#pragma once

// Yoidgen for RE9. Stage 1: recompose every presented frame from the inputs the game hands Streamline
// (HUD-less colour + UI colour/alpha + depth + motion vectors) and write it to the back buffer.
// With the camera unchanged the result must match the game's own frame; debug views show each input
// and the difference to the game's frame. Later stages warp the HUD-less colour to a newer camera.
//
// Runs at REFramework's present hook on the game's present queue, with its own command list,
// descriptor heap, root signature and compute shaders (compiled at runtime with d3dcompiler_47).

#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <deque>

#include "Mod.hpp"
#include "YoidgenPresent.hpp"
#include "YoidgenSL.hpp"

struct ID3D12Device;
struct ID3D12Resource;

// Camera parameters for the GPU-side (late latched) mouse warp; layout matches latch_cs in the shader (floats).
struct LatchParams {
    float V[16];      // 0   view -> clip
    float Vi[16];     // 16  clip -> view
    float piv[3];     // 32  orbit pivot (view space)
    float os_c;       // 35  unused (was the off-axis margin's centre offset), 0
    float q[3];       // 36  pivot + alpha * pivot movement
    float cap_yaw_neg;// 39  unused (was the off-axis margin's cap for the other direction), 0
    float B[9];       // 40  camera basis rows: right, up, -forward (world)
    float k_yaw;      // 49  degrees per count
    float k_pitch;    // 50
    int32_t base_x;   // 51  mouse totals at the game's input sample
    int32_t base_y;   // 52
    float os;         // 53  overscan factor (target NDC scale), 0/1 = none
    float base_fx;    // 54  fractional part of the base (anchored to the frame's camera angle)
    float base_fy;    // 55
    float cap_yaw;    // 56  largest turn the overscan margin covers (radians), 0 = none
    float cap_pitch;  // 57
    float reach_cap;  // 58  reach cap: turn (output px) above which only part of the extra turn is warped, 0 = off
    float reach_keep; // 59  part of the extra turn kept above the cap
    float px_yaw;     // 60  output px per unit tan(yaw) at the screen centre
    float px_pitch;   // 61  ... per unit tan(pitch)
    float pad2[2];    // 62..63
};
static_assert(sizeof(LatchParams) == 256);

class YoidgenWarp : public Mod, public yoidgen_present::FrameHandler {
public:
    static std::shared_ptr<YoidgenWarp>& get();

    std::string_view get_name() const override { return "Yoidgen"; }

    std::optional<std::string> on_initialize() override;
    void on_draw_ui() override;
    void on_present() override;
    void on_post_present() override;
    void on_view_get_size(REManagedObject* scene_view, float* result) override;
    void on_camera_get_projection_matrix(REManagedObject* camera, Matrix4x4f* result) override;
    void on_pre_application_entry(void* entry, const char* name, size_t hash) override;
    void on_device_reset() override;
    void on_config_load(const utility::Config& cfg) override;
    void on_config_save(utility::Config& cfg) override;
    void load_settings(const utility::Config& cfg);   // every saved setting present in cfg (config, baselines)
    std::string m_baseline_status{};
    // present thread (stage 3): warp + present each real frame once it is finished on the GPU
    bool present_frame(uint32_t slot, ID3D12Resource* proxy, ID3D12Resource* real_bb) override;
    void after_present(uint32_t slot, double t_present) override;
    int generated_frames() override;
    int nogen_reason() override { return m_nogen_reason.load(); }
    std::atomic<int> m_nogen_reason{0};
    double gen_lead_s() override;
    double real_lead_s() override;
    bool present_generated(int k, int mult, ID3D12Resource* real_bb) override;
    bool prepare_generated(int k, int mult, ID3D12Resource* real_bb) override;
    double gpu_spin(double seconds) override;
    void after_generated(int k, double t_present) override;

private:
    struct Gpu;
    std::unique_ptr<Gpu> m_gpu;
    struct Recorder;
    std::unique_ptr<Recorder> m_rec;
    char m_rec_root[260]{"yoidgen_rec"};   // relative to the game folder, or a full path (Yoidgen_RecRoot)
    float m_rec_seconds{5.f};
    int m_rec_every{1};
    double m_rec_t0{0};
    std::string m_rec_status;
    void start_recording();
    void finish_recording(bool wait);
    void record_event(const char* kind);
    void record_frame(const yoidgen_sl::FrameInputs& in, uint32_t warp_mode, float obj, bool real, bool write_bb, float forward,
                      bool mouse, bool latched, int slot, uint64_t fence);
    bool init_gpu();
    bool submit(const yoidgen_sl::FrameInputs& in, bool real, bool write_bb, int warp, float forward, bool dump, const float* mat = nullptr,
                const LatchParams* lp = nullptr, ID3D12Resource* src_bb = nullptr, ID3D12Resource* dst_bb = nullptr);
    bool snapshot(yoidgen_sl::FrameInputs& in, int& k);
    bool mouse_matrix(const yoidgen_sl::FrameInputs& in, const yoidgen_sl::MouseFrame& mf, float alpha, float out[16], LatchParams* lp = nullptr);
    void marker(uint32_t type, const yoidgen_sl::FrameInputs& in);
    void release_gpu();

    bool m_enabled{false};
    int m_view{0};              // see kViewNames
    int m_warp{0};              // see kWarpNames
    float m_forward{1.f};       // camera extrapolation test, in frames
    bool m_fill{true};
    bool m_history{true};
    int m_settle{8};
    int m_margin_solid{28};         // history no-store margin (output px) beside a solid much-nearer edge (a coat)
    int m_margin_hair{28};          // ... beside a ragged one (hair, straps: background shows between the strands)
    bool m_refill{true};
    bool m_edge_clean{false};   // superseded by m_mv_fix (the ring is reassigned at its source); kept for comparison
    bool m_hnh_open{true};          // beside a character (gap not enclosed by him) his parts are not "a nearer surface"
    bool m_wide_reach{true};        // ...and enclosed only by his parts within 128 px on both sides
    bool m_hair_blobs{true};        // wall blobs up to ~30 px seen through the hair take the hair's colour
    bool m_pinch{true};             // history-filled strips pinched between two nearer parts (head / collar) take their colour
    bool m_wide_open{true};         // a wide hole beside a character (open on one side) keeps its history
    bool m_hole_history{true};      // a hole nothing else reaches takes its own history instead of the stretched source
    bool m_seam_dip{false};
    float m_seam_dip_strength{1.0f};   // fraction of the measured dip undone         // undo the seam's measured dip (the game's AO beside the character) in landed background
    bool m_seam_skip{true};         // the seam heal reads the background past the seam's 1-3 px line
    bool m_fringe_colour{false};    // experiment: hair-coloured wall-depth pixels beside the character move with it
    bool m_enclosed_specks{true};   // clusters of wall specks inside the hair take the hair's colour
    bool m_fringe_clean{true};      // hair fringe pixels carried away from the character take the clean copy
    bool m_mv_fix{true};
    bool m_band_gate{true};         // in_edge_band skipped where the depth tiles show no nearer surface in reach (works with the branch versions, 2026-11-24)
    bool m_heal_walk{true};         // heal_cs far-weight walk in growing steps (4 px to 32, 8 to 96, 16 to 256)
    bool m_heal_sparse{true};       // heal_cs: 2 px seam-line test + brightness loop on every 4th pixel (heal_t4_cs)
    bool m_edge_march{true};        // resolve_gap: edge_fill2 + nearer_edge_first on one shared march (history_not_here2)
    bool m_smooth_plain{true};      // fill_smooth averages the stored encoding instead of log nits (fill_smooth_t2_ti_cs)
    bool m_hist_branch{true};       // hist_resolve_b_cs: the history resolve with real branches (optional pipeline)
    std::atomic<bool> m_vram_req{false};   // "Measure VRAM now": the next submit() writes m_vram_report
    std::string m_vram_report;
    std::mutex m_vram_mx;
    double m_even_used_t{0};        // when the timed sample was last used for a real frame; m_even_why: why not, the last time it was not
    const char* m_even_why{""};
    double m_even_age_used_ms{0};   // the age after its floor, as last used
    float m_even_age_ms{5.f};       // that age (at least the GPU lead + 0.5 ms)
    double m_even_t{0};             // the real frame's mouse sample time under it
    uint32_t m_even_frame{0};
    bool m_even_ok{false};
    bool m_lat_overlay{false};      // latency readout drawn by compose_cs (LatchParams 62 / 63)
    double m_lat_cam_real_ms{0}, m_lat_cam_gen_ms{0}, m_lat_cam_real_t{0}, m_lat_cam_gen_t{0};   // mouse read -> shown, per kind of frame; when last measured
    double m_pt_age_t{0}, m_diag_age_t{0};   // when m_pt_age_ms / m_diag_age_ms were last measured
    float m_lat_shown[2]{};
    bool m_tap_bits{true};          // strong_tap's answers once per real frame (u_taps), read by scatter_b_cs / index_b_cs
    int m_tap_bits_used{0};
    int m_compiler{0};              // 0 FXC; 1 DXC cs_6_6 HLSL 2021; 2 DXC cs_6_6 HLSL 2018 (where the device and the compiler allow, else FXC's)
    std::string m_compiler_status;  // what init_gpu found: how many pipelines from which compiler, features
    int m_hist_branch_used{0};      // 1 in use, 0 off, -1 wanted but the driver refused the pipeline
    bool m_resolve_lean{true};      // resolve_l0_cs (landed path only, one filter by a branch) where resolve_cs would do nothing else
    bool m_speck_pass{true};        // through_crack / enclosed_speck / hair_blob after the resolve, on listed tiles (spk_ti_cs)
    bool m_native_clear{true};      // full-screen map clears by ClearUnorderedAccessViewUint instead of a compute pass
    bool m_measure_half{true};      // hist_measure at one thread per 2x2 pixels (even pixels; kept-copy sums weighted x4)
    bool m_hist_tiles{true};        // history -> target only on tiles (covered-history list, marked-tile clear); needs tile skip
    bool m_tile_skip{true};         // fill passes return at once in 8x8 tiles with no hole / depth edge within 4 tiles
    bool m_sight_follow{true};      // a far texel enclosed by the first-person weapon (red dot window) follows the weapon
    bool m_screen_lock{false};      // test: pixels drawn fixed to the screen (scope overlay) stay put (u_lock score); measured bad on the sniper scope 2026-11-20            // hair follows its character: motion vectors pick the surface a pixel belongs to
    bool m_surface_resample{false}; // Catmull-Rom from the pixel's own surface only (not supported by the dumps; for comparison)
    bool m_crack_fill{true};        // narrow gaps inside a surface filled from it, not from the history behind
    bool m_through_crack{true};     // landed background specks inside a much nearer surface take its colour
    bool m_enclosed_gap{true};      // gaps enclosed by a nearer surface: not filled from history far behind it
    bool m_wide_gap{true};
    bool m_gap_edge_history{true};  // at the edge of a wide gap (the character on one side only) the history is kept
    bool m_hist_exposure{true};     // covered background follows the game's exposure (median change of the steady scene)
    bool m_fill_far_copy{true};    // history_not_here keeps the copy when nothing nearer is within 64 px (the seam fix)
    bool m_fill_wedges{true};      // edge-filled wedges inside a history-filled gap take the copy under them
    bool m_fill_stripes{true};      // edge-filled specks / stripes inside a history-filled gap take its history
    bool m_bars{true};              // the game's own black borders stay as drawn (letterbox / pillarbox)
    bool m_hist_rise_limit{true};   // the stored background may brighten only slowly (muzzle flashes)
    bool m_band_follow{true};       // copies kept beside the character take the light change of the surface just outside
    bool m_fresh_measure{true};     // brightness measurements read only copies the frame refreshed (runaway copies fix)
    bool m_fill_pq{true};           // edge fill averaged as the frame stores it (PQ), not in linear light
    bool m_neutral_relight{true};   // kept copies re-lit by one luminance gain, not per channel (coloured specks fix)
    bool m_region_relight{true};    // covered copies follow an area's change (median of 128 px cells), not single blocks
    bool m_rise_flash_only{true};   // ... only where a flash lights the area (elsewhere the stored colour follows the frame)
    bool m_history_edge{true};      // history fill only where its own surface is the gap's nearest farther edge
    bool m_history_continues{true}; // ... unless the visible background runs on into the gap at least as close as that edge
    bool m_pair_constants{true};    // the game's camera data paired with the frame whose colour is processed (yoidgen_sl)
    bool m_hist_relight{true};      // kept copies (surface revealed < settle frames ago) take the frame's brightness / colour
    bool m_edge_fill{true};         // neighbour fill from the gap's own edges (not the farthest surface around)          // wide gaps between two nearer layers of a character: not filled from history behind it
    bool m_seam_far{true};          // seam heal at full strength at the gap's far edge, fading toward the uncovering object
    bool m_seam_heal{true};         // history-filled gaps matched in brightness to the same surface at their edges
    bool m_moving_by_mv{true};      // game camera: moving pixels follow their motion vectors (camera-carried objects)
    bool m_nn_on{true};             // learned heal (train_tools model) after the seam heal
    bool m_nn_reload{true};
    bool m_nn_real{false};          // learned heal on real frames too (generated frames always)
    bool m_two_stage{false};        // (off: in a GPU-bound scene the early slot shares the GPU with the game's next frame, ~5 ms)  // generated frames: the heal right after the real frame, applied at the warp
    int m_stage{0};                 // submit(): 1 = early half of a generated frame (heal only), 2 = its warp (heal applied)
    int m_early_k{0};               // generated frame whose heal was made early (0 = none)
    uint64_t m_early_done{0}, m_early_used{0};
    float m_nn_strength{1.f};
    char m_nn_dir[260]{"yoidgen_rec/model"};
    std::string m_nn_status;
    // learned judge (train_tools/train_judge.py): per 8x8 block, does the history filling the gaps show the wrong
    // surface? Where it says so (above the threshold), those pixels get the fill from the gap's own edges instead.
    bool m_fill_smooth{true};       // neighbour fills averaged over the gap (no diagonal streaks from the 8-direction edge fill)
    bool m_judge_on{false};
    bool m_judge_reload{true};
    float m_judge_threshold{0.5f};
    char m_judge_dir[260]{"yoidgen_rec/judge_model120"};
    std::string m_judge_status;
    // GPU queue priority test (panel button, own thread): one compute job on new queues of each priority under the game's load
    bool m_sl_gate{true};           // hold the game's next present until our generated frames are queued
    bool m_flip_first{true};        // ... and until the generated frame's present has run on the GPU
    bool m_anchor_beat{true};       // generated frames stay on the beat when their real frame missed it
    float m_present_ahead_ms{0.f};  // call Present this long before the frame's time, held on the GPU until then (0 = off)
    float m_real_spin_ms{0.f};      // real frames: GPU spin right before the present (0 = off) ...
    float m_real_flip_delay_ms{1.0f};   // ... ending this long after the slot (the frame flips then; generated frames land ~1 ms after theirs)
    uint64_t m_spins{0};
    bool m_log_gpu_timeline{true};  // the present log button also records the GPU timeline (D3D12Hook)
    double m_spin_last_ms{0.0}, m_spin_ns{0.0};
    bool m_ahead_gen{false};        // ... generated frames too (otherwise real frames only)
    bool m_front_edge{true};        // the game waits before its frame (limiter) instead of in the gate after it rendered (test: ran away)
    float m_fe_target_ms{0.3f};     // gate hold the front edge leaves (ms)
    double m_fe_shift_ms{0.0};      // how far it has moved the limiter's schedule (later +)
    uint64_t m_fe_last_late{0};
    bool m_real_after_done{true};   // present real frames once their warp is done
    bool m_cut_guard{true};         // no generated frames after a camera cut
    uint64_t m_cuts{0};
    bool m_carried_mouse{true};     // mouse warp: camera-carried pixels keep out of the mouse turn (first-person viewmodel)
    bool m_objects{true};
    bool m_resample{true};
    float m_paper_white{203.f}; // nits for UI white when compositing
    float m_diff_gain{16.f};
    bool m_compare{false};      // alternate game / ours every second
    std::string m_status{"off"};
    bool m_dump_request{false};
    // overscan (experiment for now)
    bool m_overscan{true};
    float m_overscan_pct{5.f};
    float m_os_applied_pct{5.f};
    float overscan_factor() const;
    float frame_os_now() const { return m_os_view ? m_os_cur.load() : overscan_factor(); }
    float m_os_aim_pct{25.f};              // view overscan: margin cap while aiming in third person (port_aim_margin_edit.py)
    bool m_os_aim_now{false};
    bool m_dot_auto{true};                 // dot sight aimed (game state): window follows the gun, dot held (port_scope_sight_edit.py)
    bool m_scope_auto{true};               // scope up (game state): no overscan margin
    bool m_dot_now{false}, m_scope_now{false};
    bool m_scope_layer_off{true};          // scope replaced: the game's scope post-effect layer off, raise / lower too (port_scope_transition_edit.py)
    bool m_scope_replace{true};            // scope up: the game's scope off, zoom in the projection, a fixed ring + dot (port_scope_replace_edit.py)
    float m_scope_ring_r{0.55f};           // the ring's radius, of the height (user: 0.55 fits both scopes)
    bool m_scope_ring_now{false};
    std::atomic<float> m_scope_zoom{1.f};  // projection x this (game thread reads it)
    float m_scope_lens_k{1.05f};           // the lens's magnification = LensImageScale x this (dumps: 2.10 at LensImageScale 2)
    bool m_wheel_fix{true};                // spinning wheels move with their vehicle (port_wheel_spin_edit.py)
    bool m_aim_carry{true};                // third-person aiming: the character keeps the carried path (port_aim_carry_edit.py)
    float m_aim_carry_m{3.0f};             // ... nearer than this (m; user: 3 minimises the pistol swing)
    bool m_train_still{false};   // training samples also while the camera is still (not saved: off at every start)
    // motion continued only as far as its last two frames agree (judder when hands / the camera stop or turn back)
    bool m_motion_trust{true};
    bool m_keep_mv{false};                 // this submit is the last generated frame: keep its motion vectors
    uint32_t m_mvprev_frame{0};            // the game frame whose motion vectors the GPU keeps as "previous"
    float m_c2p_cur[16]{}, m_c2p_prev[16]{};
    uint32_t m_c2p_cur_frame{0}, m_c2p_prev_frame{0};
    float m_cam_trust_shown{1.f};
    float camera_trust(const yoidgen_sl::FrameInputs& in);
    // view overscan: the margin from a wider view at the same render size, as wide as the camera's speed needs
    bool m_os_view{false};
    bool m_os_dynamic{true};
    float m_os_gain{2.f};                  // margin per side, in frames of camera motion
    float m_os_floor_pct{2.f};             // dynamic: margin at rest (% per side; the overscan % is the ceiling)
    std::atomic<float> m_os_cur{1.f};      // the factor the game renders its next frame with
    std::atomic<float> m_os_next{1.f};     // ...and the one it gets at the start of the frame after
    std::atomic<double> m_os_latch_t{0.0}; // when that hand-over last happened
    std::atomic<float> m_os_motion{0.f};   // newest real frame's camera motion (fraction of the frame's width)
    int m_os_hold{0};
    float m_os_override{0.f};              // ground-truth test: crop like the frame it is compared with
    uint64_t m_os_hits{0}, m_os_misses{0};
    std::mutex m_os_mtx;
    struct OsKey { float key{0.f}; float f{0.f}; };
    struct OsFrame { uint32_t frame{0}; float f{0.f}; };
    std::array<OsKey, 16> m_os_keys{};      // projection [0][0] -> factor, as the projection hook handed them out
    std::array<OsFrame, 16> m_os_frames{};  // frame -> factor, as resolved
    int m_os_key_n{0}, m_os_frame_n{0};
    void update_view_overscan();
    float frame_os(const yoidgen_sl::FrameInputs& in, float* prev = nullptr);
    void same_view_c2p(const yoidgen_sl::FrameInputs& in, float out[16], float* true_out = nullptr);
    uint64_t m_os_zoom_yes{0}, m_os_zoom_no{0};   // margin changes found / not found in the game's clip->prev clip
    uint32_t m_os_zoom_frame{0};
    std::string m_sizes;
    uint32_t m_bb_w{0}, m_bb_h{0};
    // frame generation (in-thread: generated frames are presented right after the game's present)
    bool m_fg{false};
    int m_fg_mult{2};
    bool m_fg_pending{false};
    yoidgen_sl::FrameInputs m_fg_in{};
    double m_last_real{0.0};
    double m_game_interval{0.0};
    uint64_t m_generated{0};
    bool m_present_thread{false};
    bool m_present_wait_gpu{true};
    bool m_test_skip_gen{false};
    bool m_test_latency2{false};
    int m_test_reflex_mode{0};    // 0 = as the game set it
    int m_test_reflex_limit{0};
    bool m_reflex_off_with_fg{true};
    // frame cap (Reflex-style: the game is held at the start of its frame)
    bool m_cap_on{true};
    float m_gpu_hold_ms{0.f};     // experiment: the game's new GPU work waits around each generated flip (0 = off)
    bool m_beat_creep{true};      // the beat creeps back after a late frame pushed it later
    bool m_limiter_follow{false};  // the limiter starts frames a steered lead before the present beat (one clock)
    float m_limiter_margin_ms{1.f};
    bool m_limiter_on{true};      // off (test): no wait at the game's frame start; the present beat and the gate pace it
    bool m_cap_auto{true};
    float m_cap_fps{153.f};       // output frames per second when not automatic
    bool m_refresh_guard{true};
    bool m_uncapped{false};          // testing: output beyond the display's refresh (no refresh guard, no V-Sync, tearing)
    bool m_even_pacing{true};
    double m_refresh_hz{0};
    double m_refresh_checked{0};
    float cap_output_fps() const; // the output cap in use (0 = none)
    // dynamic cap (port_dyn_cap_edit.py)
    float dyn_cap(float user, int mult);
    bool m_dyn_cap{false};
    bool m_meter_init{false};
    bool m_diag{false};              // extra diagnostics: its panel parts, keys and logging (Yoidgen_Diagnostics)
    int m_diag_applied{-1};          // ... last state handed to the present thread / probe
    bool m_vanilla_set{false}, m_vanilla_prev{false};   // Yoidgen off = vanilla: last Enabled state applied
    int m_meter_back{0};
    bool m_meter_failed{false};
    bool m_auto_resize{false};       // switch the armed present thread on by itself: Alt+Enter twice (Yoidgen_AutoResize)
    double m_ar_first{0.0}, m_ar_t{0.0}, m_ar_next{0.0};   // ... first seen armed, last press, next attempt (s)
    int m_ar_step{0}, m_ar_tries{0};
    bool m_ar_third{false};          // ... a third press was made (live in windowed -> borderless; port_lw_reflex_resize_edit.py)
    uint64_t m_ar_mode0{0};          // ... the window mode before the first press (see the auto resize block)
    std::string m_ar_status{};
    bool m_dlssg_hold{false}, m_dlssg_hold_prev{false};   // diagnostics: DLSS-G held off while Yoidgen is off too (not saved)      // hardware flip metering refused (not RTX 50): software pacing for the session             // ... our flip metering mode, given back when Yoidgen comes on again
    float m_dyn_floor_game{30.f};
    int m_dyn_game_fps{0}, m_dyn_mult{0}, m_dyn_top{0}, m_dyn_ceiling{0};
    double m_dyn_last_down{0}, m_dyn_last_up{0}, m_dyn_good_since{0}, m_dyn_ceiling_until{0}, m_dyn_nopace_since{0};
    uint64_t m_dyn_ev_prev{0}, m_dyn_downs{0}, m_dyn_ups{0};
    std::deque<double> m_dyn_events, m_dyn_late;
    double m_dyn_slow_since{0};
    int m_dyn_good_rate{0}, m_dyn_prev_rate{0}, m_dyn_fail_rate{0};
    double m_dyn_fail_until{0}, m_dyn_backoff{15.0}, m_dyn_rate_since{0};
    std::string m_dyn_why{"-"};
    uint64_t m_dyn_c_prev[5]{};
    double m_dyn_c_rate[5]{};        // per second: late, unready R, unready G, dropped G, caught up
    double m_dyn_c_t{0};
    float m_dyn_out{0.f};
    double m_dyn_util{-1.0}, m_dyn_util_ceil{95.0};   // GPU utilization behind the last decision (port_dyn_cap6_edit.py)
    bool m_reflex_auto_off{false};
    // present thread: guards m_gpu, the recorder and the warp state shared with the present thread
    std::recursive_mutex m_gpu_mtx;
    // present thread waiting for m_gpu_mtx (held by the game thread's on_present), and how long on_present holds it
    void note_lock_wait(double s);
    void note_game_hold(double s);
    double m_lockw_ema{0}, m_lockw_max{0}, m_lockw_max_shown{0}, m_lockw_t{0};
    double m_hold_ema{0}, m_hold_max{0}, m_hold_max_shown{0}, m_hold_t{0};
    uint64_t m_marker_skips{0};
    struct PtFrame {
        bool valid{false};
        int why{0};   // not valid: why (port_nogen2_edit.py codes 30..35)
        int snap{-1};
        yoidgen_sl::FrameInputs in{};   // resources point at our snapshots
    };
    std::array<PtFrame, 8> m_pt{};      // per proxy back buffer
    std::array<PtFrame, 8> m_pt_shown{};  // what went into the last present of each proxy (valid = mouse warp)
    PtFrame m_gen_src{};
    int m_gen_src_why{0};   // m_gen_src not valid: why (port_nogen2_edit.py)
    void run_ground_truth(const PtFrame& prev, const PtFrame& cur);
    bool m_gt_request{false};
    int m_burst_frames{12};         // Ctrl+Shift+F4: ground-truth dumps on this many real frames in a row
    int m_burst_left{0};
    // repeatable swings (yoidgen_sl swing_*): Page Up records / stops, Page Down runs the A/B rounds
    int m_swing_rounds{12};          // rounds alternate A, B, A, B ...
    int m_swing_a[2]{28, 28};        // history margin (solid, ragged) in A rounds
    int m_swing_b[2]{10, 10};        // ... in B rounds
    float m_swing_delay{3.f};        // seconds before each round's replay starts
    int m_swing_round{-1};           // round being run, -1 = none
    int m_swing_phase{0};            // 0 = waiting for the round's start, 1 = replaying, 2 = pause, 3 = replaying backwards
    bool m_swing_return{true};       // after each round, replay the swing backwards (back to where it started)
    double m_swing_t{0.0};
    std::string m_swing_status;
    int m_swing_what{0};             // what the A/B rounds alternate: 0 = history margins, 1 = learned heal off (A) / on (B)
    void swing_round_settings(int r) {
        if (m_swing_what == 4) return;   // plain repeats: nothing changes between rounds
        if (m_swing_what == 1) { m_nn_on = (r % 2 == 1); return; }
        if (m_swing_what == 2) { m_seam_heal = (r % 2 == 1); return; }
        if (m_swing_what == 3) { m_seam_heal = true; m_seam_far = (r % 2 == 1); return; }
        const int* s = (r % 2 == 0) ? m_swing_a : m_swing_b;
        m_margin_solid = s[0];
        m_margin_hair = s[1];
    }
    bool m_gt_dump{false};
    std::map<std::string, double> m_pass_ms;   // per-pass GPU time (real / generated frames), averaged
    std::map<std::string, std::vector<float>> m_pass_rec;   // every per-pass time while a recording runs
    double m_pass_rec_from{0.0}, m_pass_rec_until{0.0};     // now_seconds()
    std::string m_pass_rec_status;
    uint32_t m_rec_resample{0}, m_rec_fill{0};   // the last frame's switch words (pass-time recording header)
    // training samples for a learned gap fill: ground-truth pairs taken automatically while the camera turns
    bool m_train{false};
    bool m_train_dump{false};       // the dump being written is a training sample (reduced set, own folder)
    float m_train_every_s{3.f};
    bool m_dump_age{true};       // training samples also keep each gap copy's age / settled flag (index2 + history colour)
    bool m_dump_albedo{true};    // dumps / training samples also keep the game's albedo of both frames (and the lighting sums)
    int m_train_max{200};
    int m_train_count{0};
    double m_train_last{0};
    char m_train_dir[260]{"yoidgen_rec/train"};   // relative to the game folder, or a full path
    std::string m_last_dump_dir;                // last real frame, kept (with its snapshot) for the generated frames
    uint64_t m_pt_warped{0}, m_pt_plain{0}, m_pt_snap_busy{0};
    double m_pt_age_ms{0};              // game input sample -> our Present
    // Reflex A/B (port_reflex_ab_edit.py): diagnostics only, not saved
    bool m_rx_keep{false};              // test: the game's Reflex stays on during frame generation
    std::mutex m_rx_mtx;
    std::deque<std::pair<double, double>> m_rx_age;   // (present time, game input sample -> real frame presented ms), last 15 s
    double m_rx_from{0.0}, m_rx_until{0.0};
    std::string m_rx_last;
    void rx_tick();
    // latency readout M (port_lat_move_edit.py): (newest input sample, shown) per shown frame, last 3 s
    std::mutex m_lat_mtx;
    std::deque<std::pair<double, double>> m_lat_ev;
    double m_lat_move_ms{0.0}, m_lat_move_calc_t{0.0};
    void lat_event(double t_sample, double t_shown);
    double lat_move_ms();
    uint64_t m_pt_age_n{0};
    bool m_display_pacing{false};   // in-thread experiment: costs the game frame rate (see notes)
    double m_real_lag{0};             // seconds from handing a real frame to Present until its GPU work is done
    uint64_t m_real_lag_n{0};
    double m_gen_lag{0}, m_gen_lag_max{0};   // generated frame: submit -> its GPU work done
    uint64_t m_gen_lag_n{0};
    double m_last_real_call{0};
    bool m_pacing_capped{false};
    // mouse-driven camera (late warp)
    bool m_late_warp{false};         // real frames turn to the newest mouse input before they are shown (late warp)
    bool m_mouse_gen{false};         // generated frames from the newest mouse input (else they continue the motion)
    float m_lw_age_ms{10.f};         // late warp only: its input age (ms; with generation: m_even_age_ms)
    double age_ms() const { return m_fg ? double(m_even_age_ms) : double(m_lw_age_ms); }
    // modes: 0 off, 1 late warp + input-driven generation, 2 input-driven generation, 3 late warp only,
    // 4 late warp + motion-continuation generation, 5 motion-continuation generation
    int mode_now() const;
    void set_mode(int m);
    void press_mode(int m) { m_auto_mode = false; set_mode(mode_now() == m ? 0 : m); }   // a mode key: again in its own mode = off (by hand: auto off)
    bool m_auto_mode{false};         // auto mode by camera type (port_auto_mode_edit.py)
    int m_auto_mode_tps{2};          // ... third person: input-driven generation
    int m_auto_mode_fps{1};          // ... first person: late warp + input-driven generation
    bool m_auto_ads_keep_tps{false}; // ... aiming entered from third person keeps the third-person mode
    int m_auto_view{0}, m_auto_base{0}, m_auto_cam{0};   // view applied (1 third, 2 first), last plain view, camera now
    void auto_mode_tick();
    struct KeyBind { const char* id; const char* what; int vk; int mods; int def_vk; int def_mods; bool was; };   // mods: 1 Ctrl, 2 Shift, 4 Alt
    enum { kKeyEnable, kKeyModeLateGen, kKeyModeGen, kKeyModeLate, kKeyDiagFirst,
           kKeyDump = kKeyDiagFirst, kKeyGtDump, kKeyBurst, kKeyView, kKeyWarpTest, kKeyRecord, kKeyFlightLog, kKeySwingMark,
           kKeySwingRecord, kKeySwingRounds, kKeyProbeDump, kKeyProbeCapture, kKeyProbeTrace, kKeyCount };   // from kKeyDiagFirst: extra diagnostics only
    KeyBind m_keys[kKeyCount]{
        {"Enable", "Yoidgen on / off", 0x79, 0, 0x79, 0, false},                                          // F10
        {"ModeLateGen", "Late warp + input-driven generation (again: off)", 0x71, 0, 0x71, 0, false},     // F2
        {"ModeGen", "Input-driven generation (again: off)", 0x72, 0, 0x72, 0, false},                     // F3
        {"ModeLate", "Late warp only (again: off)", 0, 0, 0, 0, false},
        {"Dump", "Dump this frame's warp buffers", 0x73, 0, 0x73, 0, false},                                // F4
        {"GtDump", "Ground-truth dump (while recording a swing: mark a dump)", 0x73, 1, 0x73, 1, false},     // Ctrl+F4
        {"Burst", "Ground-truth burst (frames in a row)", 0x73, 3, 0x73, 3, false},                         // Ctrl+Shift+F4
        {"View", "Next view", 0x75, 0, 0x75, 0, false},                                                     // F6
        {"WarpTest", "Next warp test", 0x74, 0, 0x74, 0, false},                                            // F5
        {"Record", "Recorder start / stop", 0x7A, 0, 0x7A, 0, false},                                       // F11
        {"FlightLog", "Write the flight log (the present thread's last 60 s)", 0x70, 1, 0x70, 1, false},     // Ctrl+F1
        {"SwingMark", "Swing: mark a dump while recording", 0x23, 0, 0x23, 0, false},                       // End
        {"SwingRecord", "Swing: record the mouse start / stop", 0x21, 0, 0x21, 0, false},                   // Page Up
        {"SwingRounds", "Swing: run / stop the rounds", 0x22, 0, 0x22, 0, false},                           // Page Down
        {"ProbeDump", "Probe: dump", 0x76, 0, 0x76, 0, false},                                              // F7
        {"ProbeCapture", "Probe: capture images", 0x77, 0, 0x77, 0, false},                                 // F8
        {"ProbeTrace", "Probe: trace", 0x78, 0, 0x78, 0, false},                                            // F9
    };
    int m_key_capture{-1};           // Keys node: the bind waiting for a key press
    bool key_hit(KeyBind& k);
    std::string key_name(const KeyBind& k) const;
    void capture_key();
    bool m_pad_input{true};          // controller right stick drives the mouse warp / late latch like a mouse (XInput)
    bool m_gen_newer_on{false};      // ... the newer-input test switched on (it vibrates: warned, off)
    float m_gen_newer_ms{0.f};       // input-driven generation: mouse sample this much newer than matched (test; 0 = matched)
    double m_gen_newer_used_ms{0.0};  // ... as last applied (after the limits)
    double m_gen_newer_room_ms{0.0};  // ... the limit then (up to the next real frame's input time - 0.5 ms)
    double m_matched_off[2]{};       // matched input age: the base offset that used to be added (counts; diagnostic)
    double m_in_last{0}, m_in_interval{0};   // the real frames' input sample times: last, and the smoothed interval
    void note_input_time(double t);
    bool matched_matrix(const yoidgen_sl::FrameInputs& in, float fwd, float out[16]);
    // middle ground (late warp on, mouse-driven generated frames off): the real frame's mouse sample and the running
    // totals at the last two real frames (turn per real-frame interval, continued by the generated frames)
    yoidgen_sl::MouseFrame m_mid_mf{};
    bool m_mid_ok{false}, m_mid_prev_ok{false};
    double m_mid_total[2]{}, m_mid_prev_total[2]{};
    void mid_store(const yoidgen_sl::MouseFrame& mf, bool ok);
    bool mid_matrix(const yoidgen_sl::FrameInputs& in, float fwd, float out[16]);
    double m_real_yaw_deg_log{0.0};      // the real frame's applied turn (for the generated-frame log)
    bool m_cap_vector{true};         // the margin cap scales the whole turn (direction kept) instead of each axis
    float m_cap_reach{1.f};          // turn allowed: this many times what the overscan margin covers (rest: edge fill)
    uint64_t m_cap_hits{0}, m_cap_calls{0};
    float m_reach_cap_px{0.f};       // reach cap (plan step 6): px per generated frame, 0 = off
    float m_reach_keep{0.5f};        // part of the turn beyond the cap that is still warped
    bool m_use_pivot{true};
    bool m_pivot_manual{false};
    float m_pivot[3]{1.7f, 0.5f, 0.f};   // ahead, right, up (m)
    bool m_markers{true};
    bool m_late_latch{true};
    LatchParams m_lp{};
    double m_latch_age_ms{0};
    uint64_t m_latch_age_n{0};
    float m_gpu_lead_ms{4.f};
    bool m_mouse_active{false};
    bool m_gen_mouse{false};
    bool m_anchored{false};
    yoidgen_sl::MouseFrame m_last_mf{};
    double m_k_yaw{0}, m_k_pitch{0};
    double m_last_mouse_deg[2]{};
    double m_diag_age_ms{0}, m_diag_frames{0}, m_diag_frames_with_motion{0}, m_diag_abs_counts{0}, m_diag_presents{0};
    bool m_marker_present_end{false};
    yoidgen_sl::FrameInputs m_marker_in{};
    std::string m_dump_status;
    uint64_t m_frames{0};
    uint64_t m_skipped{0};
};
