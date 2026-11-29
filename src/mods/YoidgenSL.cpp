// Yoidgen Streamline tap. See YoidgenSL.hpp.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <deque>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>
#include <thread>
#include <type_traits>
#include <climits>
#include <cstring>
#include <algorithm>
#include <intrin.h>
#include <iterator>

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>

#include <spdlog/spdlog.h>
#include <utility/FunctionHook.hpp>
#include <utility/FunctionHookMinHook.hpp>

#include "yoidgen_sl/sl.h"
#include "yoidgen_sl/sl_dlss_g.h"
#include "yoidgen_sl/sl_pcl.h"
#include "yoidgen_sl/sl_reflex.h"
#include <cmath>

#include "REFramework.hpp"
#include "YoidgenSL.hpp"
#include "YoidgenPresent.hpp"

namespace yoidgen_sl {

using clock = std::chrono::steady_clock;

using SetTagForFrameFn = sl::Result (*)(const sl::FrameToken&, const sl::ViewportHandle&, const sl::ResourceTag*, uint32_t, sl::CommandBuffer*);
using SetTagFn = sl::Result (*)(const sl::ViewportHandle&, const sl::ResourceTag*, uint32_t, sl::CommandBuffer*);
using SetConstantsFn = sl::Result (*)(const sl::Constants&, const sl::FrameToken&, const sl::ViewportHandle&);
using EvaluateFn = sl::Result (*)(sl::Feature, const sl::FrameToken&, const sl::BaseStructure**, uint32_t, sl::CommandBuffer*);

static std::unique_ptr<FunctionHook> g_set_tag_for_frame, g_set_tag, g_set_constants, g_evaluate;
static std::unique_ptr<FunctionHook> g_dlssg_set_options;
using DLSSGSetOptionsFn = sl::Result (*)(const sl::ViewportHandle&, const sl::DLSSGOptions&);
static bool g_force_fg_off = false;
static uint32_t g_game_fg_mode = UINT_MAX;   // what the game last asked for
static uint32_t g_game_fg_flags = 0;         // DLSSGFlags the game last passed (8 = retain resources when off)
static bool g_fg_release = true;             // clear "retain resources when off" while the mode is forced off (0.6 GB back; 2026-11-24)
static std::string g_present_cap_dir;        // non-empty: capture tagged images at the next present

static bool g_installed = false;
static std::string g_status = "not hooked yet";

static std::mutex g_mtx;

struct Tag {
    uint32_t type{};
    ID3D12Resource* native{};
    uint32_t state{UINT_MAX};
    uint32_t lifecycle{};
    sl::Extent extent{};
    uint32_t viewport{};
    uint32_t frame{UINT32_MAX};   // the frame it was tagged for (slSetTagForFrame / evaluate), UINT32_MAX = global tag
    uint64_t present{};           // g_present_no when it was tagged
};
// Presents seen (on_present). A tag stays in g_tags after the game stops sending it: the albedo is only tagged with
// path tracing on, and once it is switched off its resource is freed while the old tag still points at it (copying it
// crashed the game). Optional buffers are therefore used only when tagged for this frame / within the last present.
static uint64_t g_present_no = 0;
static std::map<std::pair<uint32_t, uint32_t>, Tag> g_tags;   // (viewport, buffer type) -> latest tag
static sl::Constants g_constants{};
static bool g_have_constants = false;
// the last few frames' constants, to pair with the frame whose colour is being processed (see set_pair_constants)
static std::deque<std::pair<uint32_t, sl::Constants>> g_const_ring;
static bool g_pair_constants = true;
static PairStats g_pair{};
static uint32_t g_pair_last = UINT32_MAX;

// trace
static int g_trace_frames = 0;
static std::string g_trace_file;
static std::ostringstream g_trace;
static clock::time_point g_trace_t0{};

// capture
enum class Cap { Idle, Armed, Waiting };
static Cap g_cap = Cap::Idle;
static std::string g_cap_dir;
static int g_cap_wait = 0;
struct Copy { std::string name; ID3D12Resource* ours{}; std::string note; };
static std::vector<Copy> g_copies;
static std::string g_cap_result;

// ------------------------------------------------------------------------------------------------ names

static const char* buffer_name(uint32_t t) {
    switch (t) {
    case sl::kBufferTypeDepth: return "Depth";
    case sl::kBufferTypeMotionVectors: return "MotionVectors";
    case sl::kBufferTypeHUDLessColor: return "HUDLessColor";
    case sl::kBufferTypeScalingInputColor: return "ScalingInputColor";
    case sl::kBufferTypeScalingOutputColor: return "ScalingOutputColor";
    case sl::kBufferTypeNormals: return "Normals";
    case sl::kBufferTypeRoughness: return "Roughness";
    case sl::kBufferTypeAlbedo: return "Albedo";
    case sl::kBufferTypeSpecularAlbedo: return "SpecularAlbedo";
    case sl::kBufferTypeIndirectAlbedo: return "IndirectAlbedo";
    case sl::kBufferTypeSpecularMotionVectors: return "SpecularMotionVectors";
    case sl::kBufferTypeDisocclusionMask: return "DisocclusionMask";
    case sl::kBufferTypeEmissive: return "Emissive";
    case sl::kBufferTypeExposure: return "Exposure";
    case sl::kBufferTypeNormalRoughness: return "NormalRoughness";
    case sl::kBufferTypeUIColorAndAlpha: return "UIColorAndAlpha";
    case sl::kBufferTypeTransparencyHint: return "TransparencyHint";
    case sl::kBufferTypeBiasCurrentColorHint: return "BiasCurrentColorHint";
    case sl::kBufferTypeSpecularHitDistance: return "SpecularHitDistance";
    case sl::kBufferTypeSpecularRayDirectionHitDistance: return "SpecularRayDirectionHitDistance";
    case sl::kBufferTypeHiResDepth: return "HiResDepth";
    case sl::kBufferTypeLinearDepth: return "LinearDepth";
    case sl::kBufferTypeBackbuffer: return "Backbuffer";
    case sl::kBufferTypeNoWarpMask: return "NoWarpMask";
    default: return nullptr;
    }
}

static std::string buffer_label(uint32_t t) {
    auto n = buffer_name(t);
    return n ? std::string(n) : "Buffer" + std::to_string(t);
}

static const char* feature_name(uint32_t f) {
    switch (f) {
    case sl::kFeatureDLSS: return "DLSS";
    case sl::kFeatureReflex: return "Reflex";
    case sl::kFeaturePCL: return "PCL";
    case sl::kFeatureLatewarp: return "Latewarp";
    case sl::kFeatureDLSS_G: return "DLSS-G";
    case sl::kFeatureDLSS_RR: return "DLSS-RR";
    default: return "feature";
    }
}

static const char* lifecycle_name(uint32_t l) {
    switch (l) {
    case 0: return "OnlyValidNow";
    case 1: return "ValidUntilPresent";
    case 2: return "ValidUntilEvaluate";
    default: return "?";
    }
}

static const char* boolean_name(sl::Boolean b) {
    return b == sl::Boolean::eTrue ? "true" : b == sl::Boolean::eFalse ? "false" : "invalid";
}

static std::string describe(ID3D12Resource* r) {
    if (!r) return "(null)";
    D3D12_RESOURCE_DESC d{};
    try {
        d = r->GetDesc();
    } catch (...) {
        return "(GetDesc failed)";
    }
    char buf[160];
    snprintf(buf, sizeof(buf), "%llux%u fmt%d flags=0x%x", (unsigned long long)d.Width, d.Height, (int)d.Format, (unsigned)d.Flags);
    return buf;
}

static void trace_line(const std::string& s) {
    // caller holds g_mtx
    if (g_trace_frames <= 0) return;
    if (g_trace.tellp() == std::streampos(0)) g_trace_t0 = clock::now();
    char buf[48];
    snprintf(buf, sizeof(buf), "%9.3f tid %6u  ", std::chrono::duration<double, std::milli>(clock::now() - g_trace_t0).count(),
             (unsigned)GetCurrentThreadId());
    g_trace << buf << s << "\n";
}

static void record_tags(uint32_t vp, const sl::ResourceTag* tags, uint32_t n, const char* via, uint32_t frame) {
    for (uint32_t i = 0; i < n; ++i) {
        const auto& t = tags[i];
        Tag tag{};
        tag.type = t.type;
        tag.lifecycle = (uint32_t)t.lifecycle;
        tag.extent = t.extent;
        tag.viewport = vp;
        tag.frame = frame;
        tag.present = g_present_no;
        if (t.resource != nullptr) {
            tag.native = (ID3D12Resource*)t.resource->native;
            tag.state = t.resource->state;
        }
        g_tags[{vp, t.type}] = tag;
        if (g_trace_frames > 0) {
            char buf[320];
            snprintf(buf, sizeof(buf), "  %s vp%u %-22s native=%p state=0x%x %s %s extent=(%u,%u %ux%u)", via, vp,
                     buffer_label(t.type).c_str(), (void*)tag.native, tag.state, describe(tag.native).c_str(),
                     lifecycle_name(tag.lifecycle), t.extent.left, t.extent.top, t.extent.width, t.extent.height);
            trace_line(buf);
        }
    }
}

// ------------------------------------------------------------------------------------------------ capture at evaluate

static ID3D12Resource* make_copy_target(ID3D12Resource* src) {
    auto& hook = g_framework->get_d3d12_hook();
    auto device = hook != nullptr ? hook->get_device() : nullptr;
    if (device == nullptr || src == nullptr) return nullptr;
    auto desc = src->GetDesc();
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    ID3D12Resource* r = nullptr;
    if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&r)))) {
        return nullptr;
    }
    return r;
}

static void copy_now(ID3D12GraphicsCommandList* cl, const Tag& tag, const std::string& name) {
    Copy c{name};
    if (tag.native == nullptr || tag.state == UINT_MAX) {
        c.note = "no resource or unknown state";
        g_copies.push_back(c);
        return;
    }
    c.ours = make_copy_target(tag.native);
    if (c.ours == nullptr) {
        c.note = "could not create copy target";
        g_copies.push_back(c);
        return;
    }
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = tag.native;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = (D3D12_RESOURCE_STATES)tag.state;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    const bool need = b.Transition.StateBefore != D3D12_RESOURCE_STATE_COPY_SOURCE;
    if (need) cl->ResourceBarrier(1, &b);
    cl->CopyResource(c.ours, tag.native);
    if (need) {
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        cl->ResourceBarrier(1, &b);
    }
    char buf[200];
    snprintf(buf, sizeof(buf), "state 0x%x, %s, %s", tag.state, describe(tag.native).c_str(), lifecycle_name(tag.lifecycle));
    c.note = buf;
    g_copies.push_back(c);
}

// ------------------------------------------------------------------------------------------------ hooks

static sl::Result hook_set_tag_for_frame(const sl::FrameToken& frame, const sl::ViewportHandle& vp, const sl::ResourceTag* tags, uint32_t n,
                                         sl::CommandBuffer* cmd) {
    {
        std::scoped_lock _{g_mtx};
        if (g_trace_frames > 0) {
            char buf[96];
            snprintf(buf, sizeof(buf), "slSetTagForFrame frame=%u vp=%u n=%u", (uint32_t)frame, (uint32_t)vp, n);
            trace_line(buf);
        }
        record_tags((uint32_t)vp, tags, n, "tag", (uint32_t)frame);
    }
    return g_set_tag_for_frame->get_original<std::remove_pointer_t<SetTagForFrameFn>>()(frame, vp, tags, n, cmd);
}

static sl::Result hook_set_tag(const sl::ViewportHandle& vp, const sl::ResourceTag* tags, uint32_t n, sl::CommandBuffer* cmd) {
    {
        std::scoped_lock _{g_mtx};
        if (g_trace_frames > 0) {
            char buf[96];
            snprintf(buf, sizeof(buf), "slSetTag (global) vp=%u n=%u", (uint32_t)vp, n);
            trace_line(buf);
        }
        record_tags((uint32_t)vp, tags, n, "tag", UINT32_MAX);
    }
    return g_set_tag->get_original<std::remove_pointer_t<SetTagFn>>()(vp, tags, n, cmd);
}

// ------------------------------------------------------------------------------------------------ input probe
// Which raw-input API the game reads the mouse with, on which thread, and how mouse counts relate to the
// camera turn (calibration for the mouse-driven warp). Latency markers give each frame's input sample time.

static double qpc_s() {
    static LARGE_INTEGER f{};
    if (f.QuadPart == 0) QueryPerformanceFrequency(&f);
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return double(c.QuadPart) / double(f.QuadPart);
}

struct MouseEvt { double t; int32_t dx, dy; int64_t cx, cy; bool pad = false; };   // cx, cy: running totals including this event; pad: made from the stick
static double g_pad_pub_t = 0.0, g_pad_pub_rx = 0.0, g_pad_pub_ry = 0.0;
// the stick's speed law as of the pad thread's last wake (deg/s), for predicting its counts a little ahead (g_in_mtx)
struct PadLaw { double t = 0, vx = 0, vy = 0, tx = 0, ty = 0, ymax = 0, pmax = 0, acc = 0, dec = 0; bool input = false; };
static PadLaw g_pad_law;
static std::atomic<float> g_pad_lead{0.9f};
static double g_pad_lead_ms_used = 0.0;
static uint64_t g_pad_pred_n = 0;
// ---- the game's own trajectory for the stick (port_pad_track_edit.py), all (g_in_mtx)
static std::atomic<bool> g_pad_track{true};
static std::map<uint32_t, std::pair<double, double>> g_pad_speed_of;   // frame -> the game's yaw / pitch speed (pushed)
static double g_sgn_dy = 0.0, g_sgn_dp = 0.0;    // corr(camera step, game speed): sign = how speed turns the angle
static double g_sgn_ly = 0.0, g_sgn_lp = 0.0;    // corr(game speed, our law's speed): sign = our law -> the game's
static uint64_t g_track_n = 0, g_track_pred_n = 0;   // (g_in_mtx) the stick's count rate (counts/s) as of the pad thread's last wake
static std::mutex g_in_mtx;
static std::deque<MouseEvt> g_mouse;           // consumed by the game, recent (last few seconds)
struct FrameRec { double t; double yaw, pitch; uint32_t frame; int bucket; bool transition; };   // yaw unwrapped
// Per field of view (normal look vs aiming have their own sensitivity, pivot and anchor): live, decaying fits.
struct Cal {
    double sxx = 0, sxy = 0, syy = 0, pxx = 0, pxy = 0, pyy = 0, n = 0;
    std::deque<double> off_yaw, off_pitch;
    std::vector<double> piv_d, piv_s, piv_h;
    double piv_rejected = 0;
    int piv_reject_run = 0;
    double lk_yaw = 0, lk_pitch = 0;   // held sensitivity (model 2): set when the fit is good, used from then on
    bool locked = false;
};
// one set per camera type (0 = third person, 1 = first person: the game has separate sensitivity settings for them)
static std::map<int, Cal> g_cal_p[2];
static int g_person = 0;
#define g_cal g_cal_p[g_person]
static std::atomic<int> g_model_v{3};          // mouse / camera model version (see set_mouse_model)
struct PivLive { double d, s; };
static std::deque<PivLive> g_piv_live;         // model 2: recent pivot solves on frame-to-frame differences
static double g_pl_a1[3]{}, g_pl_a2[3]{}, g_pl_b[3]{}, g_pl_dyaw = 0.0;
static bool g_pl_ok = false;
static bool piv_live_median_locked(double& d, double& s) {
    if (g_piv_live.size() < 3) return false;
    std::vector<double> vd, vs;
    const size_t n = (std::min)(g_piv_live.size(), size_t(7));
    for (size_t i = g_piv_live.size() - n; i < g_piv_live.size(); ++i) { vd.push_back(g_piv_live[i].d); vs.push_back(g_piv_live[i].s); }
    std::nth_element(vd.begin(), vd.begin() + vd.size() / 2, vd.end());
    std::nth_element(vs.begin(), vs.begin() + vs.size() / 2, vs.end());
    d = vd[vd.size() / 2];
    s = vs[vs.size() / 2];
    return true;
}
static double g_prev_fov = 0;
static int g_prev_bucket = INT_MIN;
static double g_yaw_unwrapped = 0;
// Anchor: camera angle = k * (mouse counts the game consumed) + offset. Offsets are medians over recent frames, so
// the warp can take "counts consumed" from the frame's real camera angle instead of from a timing boundary.
static std::deque<double> g_off_yaw, g_off_pitch;
static double g_c_yaw = 0, g_c_pitch = 0;
static bool g_anchor_valid = false;
static std::deque<FrameRec> g_frames;          // per frame: input sample time and camera angles (recent)
static double g_delta = 0.0;                   // fitted: the game takes its input this long after its input-sample marker
// ---- the game's own values (model 3), all (g_in_mtx)
struct CamState { double t = 0; bool mouse = false; double yaw_speed = 0, pitch_speed = 0, yaw_max = 0, pitch_max = 0, acc_s = 0, dec_s = 0, op = 0; };
static CamState g_cam, g_cam_pad;              // the newest push; the newest one with the controller as the device
static float g_cam_int[65]{};                  // stick magnitude (x64) -> intensity after the game's curve
static bool g_cam_int_ok[65]{};
static uint64_t g_cam_pushes = 0;
// counts the game consumed per frame (mouse), from its _MouseVec2 (x16)
struct ConsRec { double x, y; };
static uint32_t g_sim_last_frame = 0;                // the frame whose simulation-start marker came last
static std::map<uint32_t, ConsRec> g_cons;           // frame -> consumed in that frame
static std::map<uint32_t, ConsRec> g_cons_cum;       // frame -> running total up to and including it
static double g_cons_cx = 0.0, g_cons_cy = 0.0;
static std::deque<double> g_cons_offx, g_cons_offy;  // our count stream at the frame's input time - the running total
static double g_cons_err[3]{1.0, 1.0, 1.0};          // camera turn against consumed counts, for frame shifts -1 / 0 / +1
static int g_cons_shift = 0;
static double g_cons_sx = 1.0, g_cons_sy = -1.0;     // sign of the game's per-frame value against raw counts (measured)
static double g_cons_cx_s = 0.0, g_cons_cy_s = 0.0;  // correlation of consumed with our stream between the same frames
static uint64_t g_cons_used = 0;
static double g_cam_raw_ratio = 0.0;
static constexpr double kPitchLim = 60.0;          // the game's pitch range (logs: -59.9 .. +60.06 in both cameras)
static std::atomic<double> g_cam_pitch_now{0.0};   // the newest frame's camera pitch (pad thread: stop at the limit)
static std::atomic<double> g_cam_yaw_now{0.0};     // ... and yaw (deg, camera forward) - port_cam_ctx_edit.py
// camera context from the embedded Lua (port_cam_ctx_edit.py)
static std::atomic<double> g_ctx_t{0.0};
static std::atomic<int> g_ctx_kind{0};
static std::atomic<bool> g_ctx_inop{false}, g_ctx_body_ok{false}, g_ctx_lim_ok{false};
static std::atomic<bool> g_ctx_aim3p{false};   // third-person aiming (port_aim_margin_edit.py)
static std::atomic<double> g_ctx_ys{-180.0}, g_ctx_yw{360.0}, g_ctx_ps{-60.0}, g_ctx_pw{120.0}, g_ctx_body{0.0};
static std::atomic<bool> g_ctx_gate{true}, g_ctx_clamp{true};   // gate = zero input now (port_cam_freeze_edit.py)
static std::atomic<uint64_t> g_ctx_gated{0}, g_ctx_clamped{0};
static double qpc_s();
static bool ctx_fresh() { return qpc_s() - g_ctx_t.load() < 0.25; }
static bool cam_owned_by_game() { return g_ctx_gate.load() && ctx_fresh() && (g_ctx_kind.load() != 0 || g_ctx_inop.load()); }
static double wrap180(double a) {
    while (a > 180.0) a -= 360.0;
    while (a < -180.0) a += 360.0;
    return a;
}
struct ViewLim {
    bool pitch{false}, yaw{false};
    double plo{0.0}, phi{0.0}, ylo{0.0}, yhi{0.0}, body{0.0};
};
static ViewLim view_lim(bool model3) {   // the game's live range, or the fixed +-60 pitch (model 3) when it is not known
    ViewLim L;
    if (g_ctx_clamp.load() && ctx_fresh() && g_ctx_lim_ok.load() && g_ctx_kind.load() == 0) {
        const double ps = g_ctx_ps.load(), pw = g_ctx_pw.load(), ys = g_ctx_ys.load(), yw = g_ctx_yw.load();
        if (pw > 1.0 && pw < 179.0) { L.pitch = true; L.plo = ps; L.phi = ps + pw; }
        if (yw > 1.0 && yw < 359.0 && g_ctx_body_ok.load()) { L.yaw = true; L.ylo = ys; L.yhi = ys + yw; L.body = g_ctx_body.load(); }
        return L;
    }
    if (model3) { L.pitch = true; L.plo = -kPitchLim; L.phi = kPitchLim; }
    return L;
}
// move from `cur` by `d` but not past [lo, hi]; from outside the range, never further out (no snap back either)
static double clamp_move(double cur, double d, double lo, double hi) {
    return std::clamp(cur + d, (std::min)(lo, cur), (std::max)(hi, cur)) - cur;
}           // the game's raw stick magnitude / XInput's (expected 1.00)
static constexpr double kMouseC = 4.0531e-6;   // degrees per mouse count per unit of max speed (logs: 0.084304 / 16 / 1300)
static constexpr double kPadDegPerCount = 0.005;
static double qpc_s();
static bool cam_fresh_locked(double now) { return g_cam.t > 0.0 && now - g_cam.t < 0.5; }
static double cam_intensity_locked(double m) {   // -1 = that part of the stick has not been seen yet
    const double x = std::clamp(m, 0.0, 1.0) * 64.0;
    int lo = (int)x, hi = (std::min)(lo + 1, 64);
    while (lo >= 0 && !g_cam_int_ok[lo]) --lo;
    while (hi <= 64 && !g_cam_int_ok[hi]) ++hi;
    if (lo < 0 || hi > 64) return lo >= 0 && x - lo < 1.0 ? g_cam_int[lo] : (hi <= 64 && hi - x < 1.0 ? g_cam_int[hi] : -1.0);
    if (hi - lo > 6) return -1.0;
    if (hi == lo) return g_cam_int[lo];
    return g_cam_int[lo] + (g_cam_int[hi] - g_cam_int[lo]) * (x - lo) / double(hi - lo);
}
static double g_pad_seen_t = 0.0;              // (g_in_mtx) the controller last produced input (its steady rate makes the offset unobservable)
static bool g_delta_valid = false;
static double g_k_yaw_fit = 0, g_k_pitch_fit = 0;
static int g_frames_since_fit = 0;
static InputProbe g_probe{};
static std::map<uint32_t, double> g_sim_start;  // frame token -> sim start time (recent)
static std::map<uint32_t, const sl::FrameToken*> g_token_ptr;   // frame token -> SL's token object (for our markers)
static float g_prev_pos[3]{}, g_prev_f[3]{}, g_prev_r[3]{}, g_prev_u[3]{};
static double g_piv_ata[9]{}, g_piv_atb[3]{};
static double g_piv_n = 0;
static std::vector<double> g_piv_d, g_piv_s, g_piv_h;   // per-frame estimates (recent), medians are used
static std::unique_ptr<FunctionHook> g_get_raw_input_data, g_get_raw_input_buffer, g_pcl_set_marker;
static bool g_input_hooked = false;
static double g_prev_yaw = 0, g_prev_pitch = 0;
static uint32_t g_prev_frame = 0;
static bool g_have_prev_cam = false;

static volatile int32_t* g_mouse_mirror = nullptr;   // GPU-visible running totals (late latching)

void set_mouse_mirror(volatile int32_t* p) {
    std::scoped_lock _{g_in_mtx};
    g_mouse_mirror = p;
    if (p) { p[0] = (int32_t)g_probe.total_dx; p[1] = (int32_t)g_probe.total_dy; }
}

// swing recording (g_in_mtx): relative moves with their times since the start, and the dump marks
struct SwingEv { double t; int32_t dx, dy; };
static std::vector<SwingEv> g_swing;
static std::vector<double> g_swing_marks;
static double g_swing_t0 = 0.0, g_swing_len = 0.0;
static std::atomic<bool> g_swing_rec{false}, g_swing_play{false}, g_swing_stop{false};
static std::atomic<int> g_swing_hit{0}, g_swing_taken{0};
static std::atomic<double> g_swing_progress{0.0};

static double g_last_real_mouse_t = 0.0;   // the last event from a real mouse (the stick's curve is not learned next to it)
static void add_mouse(int32_t dx, int32_t dy, bool buffer_api) {
    std::scoped_lock _{g_in_mtx};
    const double t = qpc_s();
    g_last_real_mouse_t = t;
    if (g_swing_rec && !g_swing_play) g_swing.push_back({t - g_swing_t0, dx, dy});
    ++g_probe.mouse_events;
    g_probe.total_dx += dx;
    g_probe.total_dy += dy;
    g_mouse.push_back({t, dx, dy, g_probe.total_dx, g_probe.total_dy});
    while (!g_mouse.empty() && g_mouse.front().t < t - 20.0) g_mouse.pop_front();   // > the fit's frame window
    if (g_mouse_mirror) {
        g_mouse_mirror[0] = (int32_t)g_probe.total_dx;
        g_mouse_mirror[1] = (int32_t)g_probe.total_dy;
    }
    g_probe.input_thread = GetCurrentThreadId();
    (buffer_api ? g_probe.buffer_mouse : g_probe.data_mouse)++;
}

static void take_rawinput(const RAWINPUT* r, bool buffer_api) {
    if (r->header.dwType != RIM_TYPEMOUSE) return;
    const auto& m = r->data.mouse;
    if (m.usFlags & MOUSE_MOVE_ABSOLUTE) { ++g_probe.absolute_events; return; }
    if (m.lLastX != 0 || m.lLastY != 0) add_mouse(m.lLastX, m.lLastY, buffer_api);
}

// ---- controller right stick -> virtual mouse counts (2026-11-19)
struct PadState { DWORD packet; WORD buttons; BYTE lt, rt; SHORT lx, ly, rx, ry; };   // XINPUT_STATE
using XInputGetStateFn = DWORD(WINAPI*)(DWORD, PadState*);
static std::atomic<bool> g_pad_on{false}, g_pad_started{false};
static std::atomic<int> g_pad_rx{0}, g_pad_ry{0}, g_pad_lx{0}, g_pad_ly{0};   // the sticks as last read (for the mouse log)
// ---- the game's stick response, learned (2026-11-25): yaw rate (deg/s, for a stick pushed straight sideways) by stick
// magnitude, per FoV class; the pad thread makes counts from it that are linear in what the game does.
static std::atomic<bool> g_pad_curve{true};
static constexpr int kPadBins = 24, kPadClasses = 16;   // 8 FoV classes x camera type
struct PadBin { float v[7]{}; int n = 0, w = 0; };
static PadBin g_pad_f[kPadClasses][kPadBins];                 // (g_in_mtx)
static std::deque<double> g_pad_pr[kPadClasses];              // pitch rate / yaw rate at the same deflection
static std::atomic<int> g_pad_class{4};
static std::atomic<double> g_pad_kabs_x{0.005}, g_pad_kabs_y{0.005};   // |degrees per count| of the current FoV group
static std::atomic<double> g_pad_active_t{0.0};               // the stick was last outside its deadzone
struct PadSmp { double t; float rx, ry; };
static PadSmp g_pad_ring[512]{};
static int g_pad_ring_w = 0;
static int g_pad_steady = 0;
static double g_pad_prev_m = 0.0;
static double g_pad_prev_ax = 0.0, g_pad_prev_ay = 0.0, g_pad_steady_since = 0.0, g_pad_prev_wy = 0.0, g_pad_prev_mmax = 0.0;
static std::atomic<bool> g_pad_ramp{true};
static std::deque<double> g_pad_up_s, g_pad_dn_s;                     // measured ramp times (s), (g_in_mtx)
static std::atomic<double> g_pad_t_up{0.10}, g_pad_t_dn{0.05};        // 0 -> rim rate, rim rate -> 0
static double pad_median(const std::deque<double>& d, double fallback) {
    if (d.size() < 3) return fallback;
    std::vector<double> v(d.begin(), d.end());
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}
static int g_pad_cls_cur = 4;
static int pad_bin(double m) { return std::clamp(int((m - 0.25) / 0.75 * kPadBins), 0, kPadBins - 1); }
static double pad_bin_centre(int b) { return 0.25 + (b + 0.5) * 0.75 / kPadBins; }
static double pad_bin_value_locked(int cls, int b) {
    const PadBin& x = g_pad_f[cls][b];
    if (x.n < 3) return -1.0;
    float t[7];
    const int n = (std::min)(x.n, 7);
    for (int i = 0; i < n; ++i) t[i] = x.v[i];
    std::nth_element(t, t + n / 2, t + n);
    return t[n / 2];
}
static double pad_rate_locked(int cls, double m) {   // deg/s at magnitude m, -1 = nothing learned for this class
    const int b = pad_bin(m);
    const double v = pad_bin_value_locked(cls, b);
    if (v >= 0.0) return v;
    int lo = -1, hi = -1;
    for (int i = b - 1; i >= 0; --i) if (pad_bin_value_locked(cls, i) >= 0.0) { lo = i; break; }
    for (int i = b + 1; i < kPadBins; ++i) if (pad_bin_value_locked(cls, i) >= 0.0) { hi = i; break; }
    if (lo < 0 && hi < 0) return -1.0;
    if (lo < 0) return pad_bin_value_locked(cls, hi) * std::clamp((m - 0.25) / (pad_bin_centre(hi) - 0.25), 0.0, 1.0);   // towards 0 at the deadzone
    if (hi < 0) return pad_bin_value_locked(cls, lo);
    const double a = pad_bin_value_locked(cls, lo), c = pad_bin_value_locked(cls, hi);
    return a + (c - a) * std::clamp((m - pad_bin_centre(lo)) / (pad_bin_centre(hi) - pad_bin_centre(lo)), 0.0, 1.0);
}
static double pad_pitch_ratio_locked(int cls) {
    const auto& d = g_pad_pr[cls];
    if (d.size() < 5) return 1.0;
    std::vector<double> v(d.begin(), d.end());
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return std::clamp(v[v.size() / 2], 0.2, 5.0);
}
static void add_pad(int32_t dx, int32_t dy, int index);
static void add_pad_seen(int32_t dx, int32_t dy, int index) {
    add_pad(dx, dy, index);
    std::scoped_lock _{g_in_mtx};
    g_pad_seen_t = qpc_s();
}
static void add_pad(int32_t dx, int32_t dy, int index) {
    std::scoped_lock _{g_in_mtx};
    const double t = qpc_s();
    ++g_probe.pad_events;
    g_probe.pad_index = index;
    g_probe.total_dx += dx;
    g_probe.total_dy += dy;
    g_mouse.push_back({t, dx, dy, g_probe.total_dx, g_probe.total_dy, true});
    while (!g_mouse.empty() && g_mouse.front().t < t - 20.0) g_mouse.pop_front();
    if (g_mouse_mirror) {
        g_mouse_mirror[0] = (int32_t)g_probe.total_dx;
        g_mouse_mirror[1] = (int32_t)g_probe.total_dy;
    }
}
void set_pad_input(bool on) {
    g_pad_on = on;
    if (!on || g_pad_started.exchange(true)) return;
    std::thread([] {
        HMODULE x = LoadLibraryW(L"xinput1_4.dll");
        if (x == nullptr) x = LoadLibraryW(L"xinput9_1_0.dll");
        const auto get = x ? (XInputGetStateFn)GetProcAddress(x, "XInputGetState") : nullptr;
        spdlog::info("[YoidgenSL] controller input: XInputGetState {}", get ? "found" : "NOT found");
        if (get == nullptr) return;
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        constexpr double kGain = 8000.0, kDead = 8689.0;   // counts/s at full tilt; XInput's right-stick deadzone
        int index = -1;
        double fx = 0.0, fy = 0.0, t_prev = qpc_s(), t_scan = 0.0;
        double vx = 0.0, vy = 0.0;   // the turn rate the stick is producing right now (deg/s, yaw / pitch), after the ramp
        double last_op = 0.0, last_max = 0.0;
        for (;;) {
            Sleep(1);
            const double t = qpc_s();
            const double dt = (std::min)(t - t_prev, 0.05);
            t_prev = t;
            if (!g_pad_on) { fx = fy = 0.0; continue; }
            PadState st{};
            if (index < 0 || get((DWORD)index, &st) != ERROR_SUCCESS) {
                fx = fy = 0.0;
                if (index >= 0) { index = -1; std::scoped_lock _{g_in_mtx}; g_probe.pad_index = -1; }
                if (t - t_scan < 1.0) continue;   // looking for a controller once a second (a miss costs a lot)
                t_scan = t;
                for (DWORD i = 0; i < 4; ++i) if (get(i, &st) == ERROR_SUCCESS) { index = (int)i; break; }
                if (index < 0) continue;
                std::scoped_lock _{g_in_mtx};
                g_probe.pad_index = index;
            }
            g_pad_rx = st.rx; g_pad_ry = st.ry; g_pad_lx = st.lx; g_pad_ly = st.ly;
            const double rx = st.rx, ry = st.ry, mag = std::sqrt(rx * rx + ry * ry);
            const bool curve = g_pad_curve.load() && g_model_v.load() >= 2;
            double f_rate = -1.0, f_pr = 1.0, f_full = -1.0;
            bool game = false;
            double gi = -1.0, g_ymax = 0.0, g_pmax = 0.0, g_acc = 0.0, g_dec = 0.0, g_op = 0.0;
            {
                std::scoped_lock _{g_in_mtx};
                g_pad_ring[g_pad_ring_w] = {t, float(rx / 32767.0), float(ry / 32767.0)};   // for calibrate(): the stick over each game frame
                g_pad_ring_w = (g_pad_ring_w + 1) % 512;
                if (g_model_v.load() >= 3 && cam_fresh_locked(t) && g_cam_pad.t > 0.0) {
                    game = true;
                    gi = cam_intensity_locked(mag / 32767.0);
                    g_ymax = g_cam_pad.yaw_max; g_pmax = g_cam_pad.pitch_max; g_acc = g_cam_pad.acc_s; g_dec = g_cam_pad.dec_s; g_op = g_cam_pad.op;
                }
                if (curve) {
                    const int cls = g_pad_class.load();
                    f_full = pad_rate_locked(cls, 1.0);
                    f_pr = pad_pitch_ratio_locked(cls);
                    if (mag > kDead) f_rate = pad_rate_locked(cls, mag / 32767.0);
                }
            }
            if (game) {
                // the game's law with the game's numbers (see port_cam_reader_edit.py)
                if (g_op != last_op || g_ymax != last_max) { vx = vy = 0.0; last_op = g_op; last_max = g_ymax; }   // view switched: the game restarts from 0
                const bool input = gi > 0.0 && mag > 0.0;
                const double tx = input ? rx / mag * gi * g_ymax : 0.0, ty = input ? ry / mag * gi * g_pmax : 0.0;
                auto step = [&](double& v, double target, double full) {
                    const bool fast = !input || target * v < 0.0;   // no input, or the other way: the decelerate time
                    const double tt = fast ? g_dec : g_acc;
                    const double s = tt > 1e-4 ? full / tt * dt : 1e9;
                    v += std::clamp(target - v, -s, s);
                };
                step(vx, tx, g_ymax);
                step(vy, ty, g_pmax);
                {   // the game stops at its pitch limit: so do we (counts past it would warp beyond what the game can show)
                    const double pn = g_cam_pitch_now.load();
                    const ViewLim L = view_lim(true);   // the game's live range (port_cam_ctx_edit.py)
                    if (L.pitch && ((pn >= L.phi - 0.3 && vy > 0.0) || (pn <= L.plo + 0.3 && vy < 0.0))) vy = 0.0;
                    if (L.yaw) {
                        const double rel = wrap180(g_cam_yaw_now.load() - L.body), dir = (g_sgn_dy < 0.0 ? -1.0 : 1.0) * vx;
                        if ((rel >= L.yhi - 0.3 && dir > 0.0) || (rel <= L.ylo + 0.3 && dir < 0.0)) vx = 0.0;
                    }
                }
                {
                    std::scoped_lock _{g_in_mtx};   // for reads after the last lump (totals_cont_locked)
                    g_pad_pub_t = t; g_pad_pub_rx = vx / kPadDegPerCount; g_pad_pub_ry = -vy / kPadDegPerCount;
                    g_pad_law = {t, vx, vy, tx, ty, g_ymax, g_pmax, g_acc, g_dec, input};
                }
                if (vx == 0.0 && vy == 0.0) { fx = fy = 0.0; continue; }
                g_pad_active_t = t;
                fx += vx / kPadDegPerCount * dt;
                fy -= vy / kPadDegPerCount * dt;
                const int32_t gx = (int32_t)fx, gy = (int32_t)fy;
                if (gx != 0 || gy != 0) { fx -= gx; fy -= gy; add_pad_seen(gx, gy, index); }
                continue;
            }
            if (mag > kDead) g_pad_active_t = t;
            if (curve) {
                // counts that are linear in the game's own response: (learned deg/s) / |deg per count|
                if (f_full <= 0.0) { fx = fy = vx = vy = 0.0; continue; }   // nothing learned for this FoV class yet: no warp from the stick
                double tx = 0.0, ty = 0.0;
                if (mag > kDead && f_rate >= 0.0) { tx = rx / mag * f_rate; ty = ry / mag * f_rate * f_pr; }
                const bool ramp = g_pad_ramp.load();
                const double t_up = (std::max)(g_pad_t_up.load(), 0.005), t_dn = (std::max)(g_pad_t_dn.load(), 0.005);
                auto slew = [&](double& v, double target, double full) {   // the game's own limiter: slower away from zero than back to it
                    const double d = target - v;
                    if (!ramp) { v = target; return; }
                    if (d == 0.0) return;
                    const bool away = v == 0.0 || (v > 0.0) == (d > 0.0);
                    double step = full / (away ? t_up : t_dn) * dt;
                    if (!away) step = (std::min)(step, std::abs(v));   // back to zero first, then out the other side at the ramp-up rate
                    v += std::clamp(d, -step, step);
                };
                slew(vx, tx, f_full);
                slew(vy, ty, f_full * f_pr);
                if (vx == 0.0 && vy == 0.0) { fx = fy = 0.0; continue; }
                g_pad_active_t = t;
                fx += vx / (std::max)(g_pad_kabs_x.load(), 1e-5) * dt;
                fy -= vy / (std::max)(g_pad_kabs_y.load(), 1e-5) * dt;
            } else if (mag <= kDead) {
                fx = fy = vx = vy = 0.0;
                continue;
            } else {
                const double n = (std::min)((mag - kDead) / (32767.0 - kDead), 1.0);
                fx += rx / mag * n * kGain * dt;
                fy -= ry / mag * n * kGain * dt;   // stick up = look up = mouse moving up (negative counts)
            }
            const int32_t ix = (int32_t)fx, iy = (int32_t)fy;
            if (ix == 0 && iy == 0) continue;
            fx -= ix;
            fy -= iy;
            add_pad_seen(ix, iy, index);
        }
    }).detach();
}

void swing_record(bool on) {
    std::scoped_lock _{g_in_mtx};
    if (on) {
        if (g_swing_play) return;
        g_swing.clear();
        g_swing_marks.clear();
        g_swing_t0 = qpc_s();
        g_swing_len = 0.0;
        g_swing_rec = true;
    } else if (g_swing_rec) {
        g_swing_rec = false;
        // throw away the idle time before the first move and after the last move / mark: a replay then starts with
        // the swing itself after the rounds' own wait, the same every time
        if (g_swing.empty()) { g_swing_marks.clear(); g_swing_len = 0.0; return; }
        const double t_first = g_swing.front().t;
        double t_last = g_swing.back().t;
        for (auto& e : g_swing) e.t -= t_first;
        for (auto& m : g_swing_marks) { m = (std::max)(m - t_first, 0.0); t_last = (std::max)(t_last, m + t_first); }
        g_swing_len = t_last - t_first;
    }
}
void swing_cut(double a, double b) {
    std::scoped_lock _{g_in_mtx};
    if (!g_swing_rec || b <= a) return;
    const double keep = (std::min)(0.25, b - a);          // moves made during the hang land this long after its start:
    const double ra = a - g_swing_t0, rk = ra + keep;      // after the frame a replay dumps, never inside it
    for (auto it = g_swing.rbegin(); it != g_swing.rend() && it->t > ra; ++it) it->t = rk;
    g_swing_t0 += b - a - keep;                            // later moves: the rest of the hang cut out
}
bool swing_recording() { return g_swing_rec; }
void swing_mark() {
    std::scoped_lock _{g_in_mtx};
    if (g_swing_rec) g_swing_marks.push_back(qpc_s() - g_swing_t0);
}
SwingInfo swing_info() {
    std::scoped_lock _{g_in_mtx};
    SwingInfo i;
    i.events = g_swing.size();
    i.marks = g_swing_marks.size();
    i.length = g_swing_rec ? qpc_s() - g_swing_t0 : g_swing_len;
    i.replaying = g_swing_play;
    i.progress = g_swing_progress;
    return i;
}
bool swing_save(const std::string& path) {
    std::scoped_lock _{g_in_mtx};
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const uint32_t magic = 0x474E5753u, n = (uint32_t)g_swing.size(), m = (uint32_t)g_swing_marks.size();   // "SWNG"
    f.write((const char*)&magic, 4); f.write((const char*)&n, 4); f.write((const char*)&m, 4);
    f.write((const char*)&g_swing_len, 8);
    if (n) f.write((const char*)g_swing.data(), sizeof(SwingEv) * n);
    if (m) f.write((const char*)g_swing_marks.data(), 8 * m);
    return (bool)f;
}
bool swing_load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    uint32_t magic = 0, n = 0, m = 0;
    double len = 0.0;
    if (!f.read((char*)&magic, 4) || magic != 0x474E5753u || !f.read((char*)&n, 4) || !f.read((char*)&m, 4) || !f.read((char*)&len, 8)) return false;
    if (n > 10000000u || m > 100000u) return false;
    std::vector<SwingEv> ev(n);
    std::vector<double> mk(m);
    if (n && !f.read((char*)ev.data(), sizeof(SwingEv) * n)) return false;
    if (m && !f.read((char*)mk.data(), 8 * m)) return false;
    std::scoped_lock _{g_in_mtx};
    if (g_swing_rec || g_swing_play) return false;
    g_swing.swap(ev);
    g_swing_marks.swap(mk);
    g_swing_len = len;
    return true;
}
bool swing_replay_start(bool backwards) {
    std::vector<SwingEv> ev;
    std::vector<double> mk;
    double len = 0.0;
    {
        std::scoped_lock _{g_in_mtx};
        if (g_swing_rec || g_swing_play || g_swing.empty()) return false;
        ev = g_swing;
        mk = g_swing_marks;
        len = (std::max)(g_swing_len, ev.back().t);   // (parenthesised: windows.h max macro)
        g_swing_play = true;
    }
    if (backwards) {   // the same path back: last move first, negated, mirrored in time; no dumps
        std::reverse(ev.begin(), ev.end());
        for (auto& e : ev) { e.t = len - e.t; e.dx = -e.dx; e.dy = -e.dy; }
        mk.clear();
    }
    g_swing_stop = false;
    g_swing_progress = 0.0;
    std::thread([ev = std::move(ev), mk = std::move(mk), len] {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        const double t0 = qpc_s();
        auto wait_until = [&](double due) {   // spins: Sleep(1) can take a whole 15.6 ms timer tick
            for (;;) {
                const double left = due - qpc_s();
                if (left <= 0.0 || g_swing_stop) return;
                if (left > 0.001) SwitchToThread(); else YieldProcessor();
            }
        };
        size_t m = 0;
        for (size_t i = 0; i < ev.size() && !g_swing_stop; ++i) {
            wait_until(t0 + ev[i].t);
            while (m < mk.size() && mk[m] <= ev[i].t) { ++g_swing_hit; ++m; }
            INPUT in{};
            in.type = INPUT_MOUSE;
            in.mi.dx = ev[i].dx;
            in.mi.dy = ev[i].dy;
            in.mi.dwFlags = MOUSEEVENTF_MOVE;
            SendInput(1, &in, sizeof(INPUT));
            g_swing_progress = len > 0.0 ? ev[i].t / len : 1.0;
        }
        for (; m < mk.size() && !g_swing_stop; ++m) { wait_until(t0 + mk[m]); ++g_swing_hit; }
        if (!g_swing_stop) wait_until(t0 + len);
        g_swing_progress = 1.0;
        g_swing_play = false;
    }).detach();
    return true;
}
void swing_replay_stop() { g_swing_stop = true; }
bool swing_replaying() { return g_swing_play; }
int swing_take_marks() {
    const int h = g_swing_hit, t = g_swing_taken;
    if (h == t) return 0;
    g_swing_taken = h;
    return h - t;
}

static UINT WINAPI hook_get_raw_input_data(HRAWINPUT h, UINT cmd, LPVOID data, PUINT size, UINT header) {
    const UINT r = g_get_raw_input_data->get_original<decltype(GetRawInputData)>()(h, cmd, data, size, header);
    ++g_probe.data_calls;
    static HRAWINPUT last_h = nullptr;   // the game reads each WM_INPUT twice: count each message once
    if (cmd == RID_INPUT && data != nullptr && r != (UINT)-1 && r >= sizeof(RAWINPUTHEADER) && h != last_h) {
        last_h = h;
        take_rawinput((const RAWINPUT*)data, false);
    }
    return r;
}

static UINT WINAPI hook_get_raw_input_buffer(PRAWINPUT data, PUINT size, UINT header) {
    const UINT n = g_get_raw_input_buffer->get_original<decltype(GetRawInputBuffer)>()(data, size, header);
    ++g_probe.buffer_calls;
    if (data != nullptr && n != (UINT)-1) {
        const RAWINPUT* r = data;
        for (UINT i = 0; i < n; ++i) {
            take_rawinput(r, true);
            // NEXTRAWINPUTBLOCK, without its QWORD typedef: next block, 8-byte aligned
            r = (const RAWINPUT*)(((ULONG_PTR)((const BYTE*)r + r->header.dwSize) + 7) & ~(ULONG_PTR)7);
        }
    }
    return n;
}

using PCLSetMarkerFn = sl::Result (*)(sl::PCLMarker, const sl::FrameToken&);
static sl::Result hook_pcl_set_marker(sl::PCLMarker marker, const sl::FrameToken& frame) {
    {
        std::scoped_lock _{g_in_mtx};
        const double t = qpc_s();
        ++g_probe.pcl_markers;
        if (marker == sl::PCLMarker::eSimulationStart) {
            // when were the mouse events since the previous input sample processed, relative to this one?
            if (!g_sim_start.empty()) {
                const double prev = g_sim_start.rbegin()->second;
                for (auto it = g_mouse.rbegin(); it != g_mouse.rend() && it->t > prev; ++it) {
                    const double before = t - it->t;
                    g_probe.phase_events += 1;
                    g_probe.phase_sum_ms += before * 1000.0;
                    if (before < 0.002) g_probe.phase_within_2ms += 1;
                }
            }
            g_sim_start[(uint32_t)frame] = t;
            g_sim_last_frame = (uint32_t)frame;
            if (g_sim_start.size() > 64) g_sim_start.erase(g_sim_start.begin());
            g_token_ptr[(uint32_t)frame] = &frame;
            if (g_token_ptr.size() > 64) g_token_ptr.erase(g_token_ptr.begin());
            g_probe.sim_thread = GetCurrentThreadId();
            g_probe.last_frame_token = (uint32_t)frame;
        } else if (marker == sl::PCLMarker::ePresentStart) {
            g_probe.present_marker_thread = GetCurrentThreadId();
        }
    }
    return g_pcl_set_marker->get_original<std::remove_pointer_t<PCLSetMarkerFn>>()(marker, frame);
}

static void install_input_probe() {
    if (g_input_hooked) return;
    g_input_hooked = true;
    if (HMODULE u = GetModuleHandleW(L"user32.dll")) {
        auto h = [&](const char* name, void* dest, std::unique_ptr<FunctionHook>& out) {
            if (auto fn = GetProcAddress(u, name)) {
                out = std::make_unique<FunctionHook>((uintptr_t)fn, (uintptr_t)dest);
                if (!out->create()) out.reset();
            }
            spdlog::info("[YoidgenSL] {} {}", name, out ? "hooked" : "NOT hooked");
        };
        h("GetRawInputData", (void*)&hook_get_raw_input_data, g_get_raw_input_data);
        h("GetRawInputBuffer", (void*)&hook_get_raw_input_buffer, g_get_raw_input_buffer);
    }
    if (HMODULE pcl = GetModuleHandleW(L"sl.pcl.dll")) {
        using GetPluginFunctionFn = void* (*)(const char*);
        void* fn = nullptr;
        if (auto gpf = (GetPluginFunctionFn)GetProcAddress(pcl, "slGetPluginFunction")) fn = gpf("slPCLSetMarker");
        if (fn) {
            g_pcl_set_marker = std::make_unique<FunctionHook>((uintptr_t)fn, (uintptr_t)&hook_pcl_set_marker);
            if (!g_pcl_set_marker->create()) g_pcl_set_marker.reset();
        }
        spdlog::info("[YoidgenSL] slPCLSetMarker {}", g_pcl_set_marker ? "hooked" : "NOT hooked");
    }
    g_probe.hooks = std::string("GetRawInputData ") + (g_get_raw_input_data ? "ok" : "--") + ", GetRawInputBuffer " +
                    (g_get_raw_input_buffer ? "ok" : "--") + ", slPCLSetMarker " + (g_pcl_set_marker ? "ok" : "--");
}

static bool solve3(const double A[9], const double b[3], double x[3]);

// Running mouse totals at time t (events the game had received by then). Caller holds g_in_mtx.
static void totals_at_locked(double t, int64_t& x, int64_t& y) {
    x = y = 0;
    if (g_mouse.empty()) { x = g_probe.total_dx; y = g_probe.total_dy; return; }
    auto it = std::upper_bound(g_mouse.begin(), g_mouse.end(), t, [](double v, const MouseEvt& e) { return v < e.t; });
    if (it == g_mouse.begin()) { x = it->cx - it->dx; y = it->cy - it->dy; return; }
    --it;
    x = it->cx;
    y = it->cy;
}

// Counts at a time, with the stick's part continuous: the pad thread adds its counts in lumps every 1-2 ms.
static std::atomic<bool> g_pad_cont{false};
static void totals_cont_locked(double t, double& x, double& y) {
    int64_t ix = 0, iy = 0;
    totals_at_locked(t, ix, iy);
    x = double(ix); y = double(iy);
    if (g_mouse.empty() || !g_pad_cont.load()) return;
    auto it = std::upper_bound(g_mouse.begin(), g_mouse.end(), t, [](double v, const MouseEvt& e) { return v < e.t; });
    if (it != g_mouse.end()) {
        if (!it->pad || it == g_mouse.begin()) return;
        const double t0 = std::prev(it)->t, span = it->t - t0;
        double f = 0.0;
        if (span > 0.0 && span < 0.004) f = (t - t0) / span;
        else if (span >= 0.004) f = (t - (it->t - 0.0015)) / 0.0015;   // first lump after a pause: it covers the last wake only
        f = std::clamp(f, 0.0, 1.0);
        x += it->dx * f; y += it->dy * f;
    } else if (g_mouse.back().pad && t > g_pad_pub_t && g_pad_pub_t >= g_mouse.back().t - 0.0005) {
        const double a = (std::min)(t - g_pad_pub_t, 0.004);
        x += g_pad_pub_rx * a; y += g_pad_pub_ry * a;
    }
}

// Stick (controller, game values): counts at t, beyond the pad thread's last wake predicted with the game's speed law and
// the stick as last read (see port_pad_lead2_edit.py).
static void pad_total_pred_locked(double t, double& x, double& y) {
    int64_t ix = 0, iy = 0;
    totals_at_locked(t, ix, iy);
    x = double(ix); y = double(iy);
    const PadLaw L = g_pad_law;
    if (L.t <= 0.0 || t <= L.t || t - L.t > 0.1) return;
    double vx = L.vx, vy = L.vy, px = 0.0, py = 0.0;
    auto step = [&](double& v, double target, double full, double dt) {
        const bool fast = !L.input || target * v < 0.0;
        const double tt = fast ? L.dec : L.acc;
        const double s = tt > 1e-4 ? full / tt * dt : 1e9;
        v += std::clamp(target - v, -s, s);
    };
    for (double u = L.t; u < t;) {
        const double dt = (std::min)(0.001, t - u);
        step(vx, L.tx, L.ymax, dt);
        step(vy, L.ty, L.pmax, dt);
        px += vx / kPadDegPerCount * dt;
        py -= vy / kPadDegPerCount * dt;
        u += dt;
    }
    x += px; y += py;
    ++g_pad_pred_n;
}
static double pad_lead_s_locked() {   // D: how far past its input a game frame holds the stick's turn
    if (g_pad_lead.load() <= 0.0f || g_frames.size() < 4) return 0.0;
    std::vector<double> iv;
    for (size_t i = g_frames.size() > 16 ? g_frames.size() - 16 : 1; i < g_frames.size(); ++i) {
        const double d = g_frames[i].t - g_frames[i - 1].t;
        if (d > 0.002 && d < 0.1) iv.push_back(d);
    }
    if (iv.size() < 3) return 0.0;
    std::nth_element(iv.begin(), iv.begin() + iv.size() / 2, iv.end());
    const double d = iv[iv.size() / 2] * double(g_pad_lead.load());
    g_pad_lead_ms_used = d * 1000.0;
    return d;
}
// The game's camera angle (yaw unwrapped, pitch) along time for the stick: frames at their input times, joined linearly;
// past the newest frame the game's step law run forward from its speed with the stick as held. false: not available.
static bool pad_track_on_locked();
static bool pad_track_locked(double t, double& yaw, double& pitch) {
    if (g_frames.size() < 4) return false;
    yaw = g_frames.back().yaw;   // (held at the newest frame unless something better is found below)
    pitch = g_frames.back().pitch;
    const size_t n = g_frames.size();
    const FrameRec& last = g_frames[n - 1];
    std::vector<double> iv;
    for (size_t i = n > 16 ? n - 16 : 1; i < n; ++i) {
        const double d = g_frames[i].t - g_frames[i - 1].t;
        if (d > 0.002 && d < 0.1) iv.push_back(d);
    }
    if (iv.size() < 3) return true;
    std::nth_element(iv.begin(), iv.begin() + iv.size() / 2, iv.end());
    const double T = iv[iv.size() / 2];
    if (t <= last.t + g_delta) {
        for (size_t i = n - 1; i >= 1 && i + 12 >= n; --i) {
            const FrameRec &a = g_frames[i - 1], &b = g_frames[i];
            const double ta = a.t + g_delta, tb = b.t + g_delta;
            if (t < ta || t > tb) continue;
            if (b.transition || tb - ta <= 0.0 || tb - ta > 0.1) { yaw = b.yaw; pitch = b.pitch; return true; }
            const double w = (t - ta) / (tb - ta);
            yaw = a.yaw + (b.yaw - a.yaw) * w;
            pitch = a.pitch + (b.pitch - a.pitch) * w;
            ++g_track_n;
            return true;
        }
        yaw = g_frames[n > 12 ? n - 12 : 0].yaw;   // older than the frames kept: the oldest one
        pitch = g_frames[n > 12 ? n - 12 : 0].pitch;
        return true;
    }
    auto sp = g_pad_speed_of.find(last.frame);
    if (sp == g_pad_speed_of.end() || last.transition) return true;   // held at the newest frame
    const PadLaw L = g_pad_law;
    if (L.t <= 0.0 || qpc_s() - L.t > 0.05) return true;
    const double sy = g_sgn_dy < 0.0 ? -1.0 : 1.0, sp_ = g_sgn_dp < 0.0 ? -1.0 : 1.0;   // speed -> angle
    const double ly = g_sgn_ly < 0.0 ? -1.0 : 1.0, lp = g_sgn_lp < 0.0 ? -1.0 : 1.0;    // our law -> the game's speed
    double vy = sp->second.first, vp = sp->second.second;
    double y0 = last.yaw, p0 = last.pitch, t0 = last.t + g_delta;
    auto step = [&](double& v, double target, double full) {
        const bool fast = !L.input || target * v < 0.0;
        const double tt = fast ? L.dec : L.acc;
        const double s = tt > 1e-4 ? full / tt * T : 1e9;
        v += std::clamp(target - v, -s, s);
    };
    for (int j = 0; j < 8; ++j) {
        step(vy, ly * L.tx, L.ymax);
        step(vp, lp * L.ty, L.pmax);
        double y1 = y0 + sy * vy * T, p1 = p0 + sp_ * vp * T;
        {   // the game's live range (port_cam_ctx_edit.py)
            const ViewLim VL = view_lim(true);
            if (VL.pitch) p1 = p0 + clamp_move(p0, p1 - p0, VL.plo, VL.phi);
            if (VL.yaw) y1 = y0 + clamp_move(wrap180(y0 - VL.body), y1 - y0, VL.ylo, VL.yhi);
        }
        const double t1 = t0 + T;
        if (t <= t1) {
            const double w = (t - t0) / T;
            yaw = y0 + (y1 - y0) * w;
            pitch = p0 + (p1 - p0) * w;
            ++g_track_pred_n;
            return true;
        }
        y0 = y1; p0 = p1; t0 = t1;
    }
    yaw = y0; pitch = p0;
    return true;
}
static bool pad_track_on_locked() { return g_pad_track.load() && g_model_v.load() >= 3 && cam_fresh_locked(qpc_s()) && !g_cam.mouse && g_frames.size() >= 4; }
static bool pad_is_device_locked() { return g_model_v.load() >= 3 && cam_fresh_locked(qpc_s()) && !g_cam.mouse; }

// Which split time between frames explains the camera's turn best? The game takes its input at some fixed offset
// from its input-sample marker; counting mouse movement at the wrong moment puts some of it in the wrong frame,
// which the warp shows as constant jitter. Also measures smoothing (does earlier movement still turn the camera?).
// (2026-11-27) the fit on a worker thread, on copies (see port_fit_bg_edit.py)
static void totals_in(const std::vector<MouseEvt>& M, double t, int64_t& x, int64_t& y) {
    x = y = 0;
    if (M.empty()) return;
    auto it = std::upper_bound(M.begin(), M.end(), t, [](double v, const MouseEvt& e) { return v < e.t; });
    if (it == M.begin()) { x = it->cx - it->dx; y = it->cy - it->dy; return; }
    --it;
    x = it->cx;
    y = it->cy;
}
static std::atomic<bool> g_fit_busy{false};
static void fit_timing_on(const std::vector<FrameRec>& F, const std::vector<MouseEvt>& Mv) {
    struct Fit { double r2, k, n; };
    auto fit_at = [&](double delta, bool pitch_axis, Fit& out, std::vector<double>* c0s, std::vector<double>* ds) {
        double sxx = 0, sxy = 0, syy = 0, n = 0;
        for (size_t i = 1; i < F.size(); ++i) {
            const auto& a = F[i - 1];
            const auto& b = F[i];
            if (b.t - a.t > 0.1 || b.t <= a.t) continue;
            if (Mv.empty() || a.t + delta < Mv.front().t) continue;   // older than the mouse history
            double d = pitch_axis ? b.pitch - a.pitch : b.yaw - a.yaw;
            if (d > 180) d -= 360;
            if (d < -180) d += 360;
            if (std::abs(d) > 20) continue;
            int64_t x0, y0, x1, y1;
            totals_in(Mv, a.t + delta, x0, y0);
            totals_in(Mv, b.t + delta, x1, y1);
            const double c = pitch_axis ? double(y1 - y0) : double(x1 - x0);
            if (c == 0 && std::abs(d) < 1e-4) continue;
            sxx += c * c; sxy += c * d; syy += d * d; n += 1;
            if (c0s) { c0s->push_back(c); ds->push_back(d); }
        }
        out.n = n;
        out.k = sxx > 0 ? sxy / sxx : 0;
        out.r2 = sxx > 0 && syy > 0 ? sxy * sxy / (sxx * syy) : 0;
    };
    Fit best{-1, 0, 0}, at0{};
    double best_delta = 0;
    fit_at(0.0, false, at0, nullptr, nullptr);
    for (int i = -40; i <= 40; ++i) {
        const double delta = i * 0.00025;
        Fit f{};
        fit_at(delta, false, f, nullptr, nullptr);
        if (f.n >= 100 && f.r2 > best.r2) { best = f; best_delta = delta; }
    }
    if (best.r2 < 0) return;
    Fit pf{};
    fit_at(best_delta, true, pf, nullptr, nullptr);

    // smoothing: yaw change against this frame's, the previous frame's and the one before's mouse movement
    std::vector<double> c0, d0;
    Fit tmp{};
    fit_at(best_delta, false, tmp, &c0, &d0);
    double A[9]{}, bb[3]{}, lag[3]{};
    double resid1 = 0, resid3 = 0, nres = 0;
    for (size_t i = 2; i < c0.size(); ++i) {
        const double x[3]{c0[i], c0[i - 1], c0[i - 2]};
        for (int r = 0; r < 3; ++r) {
            bb[r] += x[r] * d0[i];
            for (int c = 0; c < 3; ++c) A[r * 3 + c] += x[r] * x[c];
        }
    }
    const bool lag_ok = solve3(A, bb, lag);
    for (size_t i = 2; i < c0.size(); ++i) {
        const double e1 = d0[i] - best.k * c0[i];
        resid1 += e1 * e1;
        if (lag_ok) {
            const double e3 = d0[i] - (lag[0] * c0[i] + lag[1] * c0[i - 1] + lag[2] * c0[i - 2]);
            resid3 += e3 * e3;
        }
        nres += 1;
    }
    std::scoped_lock fit_lock_{g_in_mtx};   // results back under the lock
    auto& p = g_probe;
    p.fit_delta_ms = best_delta * 1000.0;
    p.fit_r2_yaw = best.r2;
    p.fit_r2_yaw_at0 = at0.r2;
    p.fit_k_yaw = best.k;
    p.fit_r2_pitch = pf.r2;
    p.fit_k_pitch = pf.k;
    p.fit_frames = best.n;
    p.fit_resid_deg = nres > 0 ? std::sqrt(resid1 / nres) : 0;
    p.fit_resid_lag_deg = nres > 0 && lag_ok ? std::sqrt(resid3 / nres) : 0;
    if (lag_ok) { p.fit_lag[0] = lag[0]; p.fit_lag[1] = lag[1]; p.fit_lag[2] = lag[2]; }
    if (g_model_v.load() < 2) g_delta = best_delta;
    else if (qpc_s() - g_pad_seen_t > 20.0 && std::abs(best_delta) <= 0.002) g_delta = best_delta;   // else: the last good one stays
    g_k_yaw_fit = best.k;
    g_k_pitch_fit = pf.r2 > 0.5 ? pf.k : 0.0;
    g_delta_valid = best.r2 > 0.9;
    p.fit_valid = g_delta_valid;
    p.anchor_valid = g_anchor_valid;
    p.anchor_c_yaw = g_c_yaw;
}
static void fit_timing() {   // called with g_in_mtx held: copy, then fit on a worker thread
    if (g_fit_busy.exchange(true)) return;
    std::vector<FrameRec> F(g_frames.begin(), g_frames.end());
    const double t0 = F.empty() ? 0.0 : F.front().t - 0.05;
    auto from = std::lower_bound(g_mouse.begin(), g_mouse.end(), t0, [](const MouseEvt& e, double v) { return e.t < v; });
    if (from != g_mouse.begin()) --from;   // the event before the window (its totals start the window)
    std::vector<MouseEvt> Mv(from, g_mouse.end());
    std::thread([F = std::move(F), Mv = std::move(Mv)] {
        fit_timing_on(F, Mv);
        g_fit_busy = false;
    }).detach();
}

// Per frame (from slSetConstants): camera yaw/pitch change vs the mouse counts the game consumed since the
// previous frame's input sample -> least-squares counts-per-degree (through the origin).
static double median_of(std::vector<double> v) {
    if (v.empty()) return 0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

// Mouse log (2026-11-24): one row per game frame while active, written when the time is up.
struct MLogRow {
    uint32_t frame; double t, fov; int bucket, transition; double yaw, pitch; float pos[3], f[3], r[3], u[3];
    long long tx, ty, raw_x, raw_y; double k_yaw, k_pitch, n, r2_yaw, r2_pitch, off_yaw_now, off_yaw_med, off_pitch_now, off_pitch_med;
    double piv_d, piv_s, piv_h, piv_n, piv_rej, delta; int pad_rx, pad_ry, pad_lx, pad_ly; double piv_live_d, piv_live_n;
};
static std::vector<MLogRow> g_mlog;
static double g_mlog_until = 0.0;
static std::string g_mlog_file, g_mlog_status;
struct TLogRow { uint32_t frame; double now, input_time, shown, tr, base_x, base_y, xr, yr, k_yaw, k_pitch; };
static std::vector<TLogRow> g_tlog;
struct GLogRow { uint32_t frame; int k, mult, path; double now, shown, ts, base_x, base_y, xs, ys, k_yaw, yaw, pitch, ryaw, interval; };
static std::vector<GLogRow> g_glog;
static void mlog_write_locked() {
    {
        std::string tf = g_mlog_file;
        const auto dot = tf.rfind(".csv");
        tf = (dot == std::string::npos ? tf : tf.substr(0, dot)) + "_timed.csv";
        std::ofstream ft(tf);
        ft << "frame,now,input_time,shown,tr,base_x,base_y,xr,yr,k_yaw,k_pitch\n";
        char tb[400];
        for (const auto& r : g_tlog) {
            snprintf(tb, sizeof(tb), "%u,%.7f,%.7f,%.7f,%.7f,%.3f,%.3f,%.3f,%.3f,%.9g,%.9g\n", r.frame, r.now, r.input_time, r.shown, r.tr, r.base_x, r.base_y, r.xr,
                     r.yr, r.k_yaw, r.k_pitch);
            ft << tb;
        }
        g_tlog.clear();
        std::string gf = g_mlog_file;
        const auto gd = gf.rfind(".csv");
        gf = (gd == std::string::npos ? gf : gf.substr(0, gd)) + "_gen.csv";
        std::ofstream fg(gf);
        fg << "frame,k,mult,path,now,shown,t_sample,base_x,base_y,xs,ys,k_yaw,yaw_deg,pitch_deg,real_yaw_deg,in_interval\n";
        for (const auto& r : g_glog) {
            snprintf(tb, sizeof(tb), "%u,%d,%d,%d,%.7f,%.7f,%.7f,%.3f,%.3f,%.3f,%.3f,%.9g,%.5f,%.5f,%.5f,%.7f\n", r.frame, r.k, r.mult, r.path, r.now, r.shown,
                     r.ts, r.base_x, r.base_y, r.xs, r.ys, r.k_yaw, r.yaw, r.pitch, r.ryaw, r.interval);
            fg << tb;
        }
        g_glog.clear();
    }
    std::ofstream f(g_mlog_file);
    f << "frame,t,fov,bucket,transition,yaw,pitch,px,py,pz,fx,fy,fz,rx,ry,rz,ux,uy,uz,tx,ty,raw_x,raw_y,k_yaw,k_pitch,n,r2_yaw,r2_pitch,"
         "off_yaw_now,off_yaw_med,off_pitch_now,off_pitch_med,piv_d,piv_s,piv_h,piv_n,piv_rej,delta,pad_rx,pad_ry,pad_lx,pad_ly,piv_live_d,piv_live_n\n";
    char b[1024];
    for (const auto& r : g_mlog) {
        snprintf(b, sizeof(b), "%u,%.6f,%.4f,%d,%d,%.6f,%.6f,%.5f,%.5f,%.5f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%lld,%lld,%lld,%lld,%.8f,%.8f,%.0f,%.4f,%.4f,"
                 "%.5f,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%.0f,%.0f,%.6f,%d,%d,%d,%d,%.4f,%.0f\n",
                 r.frame, r.t, r.fov, r.bucket, r.transition, r.yaw, r.pitch, r.pos[0], r.pos[1], r.pos[2], r.f[0], r.f[1], r.f[2], r.r[0], r.r[1], r.r[2],
                 r.u[0], r.u[1], r.u[2], r.tx, r.ty, r.raw_x, r.raw_y, r.k_yaw, r.k_pitch, r.n, r.r2_yaw, r.r2_pitch,
                 r.off_yaw_now, r.off_yaw_med, r.off_pitch_now, r.off_pitch_med, r.piv_d, r.piv_s, r.piv_h, r.piv_n, r.piv_rej, r.delta,
                 r.pad_rx, r.pad_ry, r.pad_lx, r.pad_ly, r.piv_live_d, r.piv_live_n);
        f << b;
    }
    g_mlog_status = "wrote " + std::to_string(g_mlog.size()) + " frames to " + g_mlog_file;
    g_mlog.clear();
    g_mlog_until = 0.0;
}
// ---- the calibration kept between sessions (2026-11-25)
static std::atomic<bool> g_cal_keep{true};
static bool g_cal_loaded = false;
static double g_cal_save_t = 0.0;
static std::string g_cal_saved, g_cal_file_status = "calibration file: not read yet";
static std::string cal_path() {
    wchar_t w[MAX_PATH]{};
    GetModuleFileNameW(nullptr, w, MAX_PATH);
    return (std::filesystem::path(w).parent_path() / "yoidgen_calibration.txt").string();
}
static std::string cal_text_locked() {
    std::string s = "yoidgen calibration 1\n";
    char b[512];
    for (int pe = 0; pe < 2; ++pe) for (const auto& [bk, c] : g_cal_p[pe]) {
        if (c.n < 30) continue;
        snprintf(b, sizeof(b), "calp %d %d %.9g %.9g %.9g %.9g %.9g %.9g %.0f %d %.6g %.6g %d %.6g %d %.9g %.9g\n", pe, bk, c.sxx, c.sxy, c.syy, c.pxx, c.pxy, c.pyy,
                 (std::min)(c.n, 100000.0), (int)c.piv_d.size(), c.piv_d.empty() ? 0.0 : median_of(c.piv_d), c.piv_s.empty() ? 0.0 : median_of(c.piv_s),
                 (int)c.piv_h.size(), c.piv_h.empty() ? 0.0 : median_of(c.piv_h), c.locked ? 1 : 0, c.lk_yaw, c.lk_pitch);
        s += b;
    }
    for (int cls = 0; cls < kPadClasses; ++cls) {
        for (int i = 0; i < kPadBins; ++i) {
            const PadBin& x = g_pad_f[cls][i];
            if (x.n < 3) continue;
            snprintf(b, sizeof(b), "padp %d %d %d %.5g %.5g %.5g %.5g %.5g %.5g %.5g\n", cls, i, x.n, x.v[0], x.v[1], x.v[2], x.v[3], x.v[4], x.v[5], x.v[6]);
            s += b;
        }
        if (g_pad_pr[cls].size() >= 5) { snprintf(b, sizeof(b), "padprp %d %.6g\n", cls, pad_pitch_ratio_locked(cls)); s += b; }
    }
    snprintf(b, sizeof(b), "ramp %.5g %.5g %d %d\n", g_pad_t_up.load(), g_pad_t_dn.load(), (int)g_pad_up_s.size(), (int)g_pad_dn_s.size());
    s += b;
    return s;
}
static void cal_load_locked() {
    std::ifstream f(cal_path());
    if (!f) { g_cal_file_status = "calibration file: none yet"; return; }
    std::string line;
    int groups = 0, bins = 0;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string tag;
        is >> tag;
        if (tag == "calp") {
            int pe = 0, bk = 0, nd = 0, nh = 0, lk = 0;
            double sxx, sxy, syy, pxx, pxy, pyy, n, d, sd, h, lky = 0, lkp = 0;
            if (!(is >> pe >> bk >> sxx >> sxy >> syy >> pxx >> pxy >> pyy >> n >> nd >> d >> sd >> nh >> h >> lk >> lky >> lkp) || pe < 0 || pe > 1 || bk < 0 || bk > 72 || !(sxx > 0) || !(n >= 30)) continue;
            Cal c;
            c.locked = lk != 0 && lky != 0.0; c.lk_yaw = lky; c.lk_pitch = lkp;
            c.sxx = sxx; c.sxy = sxy; c.syy = syy; c.pxx = pxx; c.pxy = pxy; c.pyy = pyy; c.n = n;
            if (nd >= 30) { c.piv_d.assign(30, d); c.piv_s.assign(30, sd); }
            if (nh >= 15) c.piv_h.assign(15, h);
            g_cal_p[pe][bk] = c;
            ++groups;
        } else if (tag == "padp") {
            int cls = 0, i = 0, n = 0;
            float v[7]{};
            if (!(is >> cls >> i >> n >> v[0] >> v[1] >> v[2] >> v[3] >> v[4] >> v[5] >> v[6]) || cls < 0 || cls >= kPadClasses || i < 0 || i >= kPadBins || n < 3 || n > 7) continue;
            PadBin& x = g_pad_f[cls][i];
            for (int k = 0; k < 7; ++k) x.v[k] = v[k];
            x.n = n; x.w = n % 7;
            ++bins;
        } else if (tag == "padprp") {
            int cls = 0;
            double r = 1;
            if ((is >> cls >> r) && cls >= 0 && cls < kPadClasses && r > 0.2 && r < 5.0) g_pad_pr[cls].assign(5, r);
        } else if (tag == "ramp") {
            double up = 0, dn = 0;
            int nu = 0, nd = 0;
            if (!(is >> up >> dn >> nu >> nd)) continue;
            if (nu >= 3 && up > 0.02 && up < 0.5) { g_pad_up_s.assign(3, up); g_pad_t_up = up; }
            if (nd >= 3 && dn > 0.02 && dn < 0.5) { g_pad_dn_s.assign(3, dn); g_pad_t_dn = dn; }
        }
    }
    char b[160];
    snprintf(b, sizeof(b), "calibration file: loaded %d field-of-view groups, %d stick steps", groups, bins);
    g_cal_file_status = b;
    g_cal_saved = cal_text_locked();
}
static void calibrate(const sl::Constants& c, uint32_t frame) {
    const double yaw = std::atan2((double)c.cameraFwd.x, (double)c.cameraFwd.z) * 57.29577951;
    const double pitch = std::asin(std::clamp((double)c.cameraFwd.y, -1.0, 1.0)) * 57.29577951;
    const double fov = (double)c.cameraFOV * 57.29577951;
    // 2.5 degree groups (normal look ~40, aiming ~30), with hysteresis so small field-of-view drifts while
    // walking do not switch calibrations; only a real zoom (> 0.2 degrees in one frame) pauses the warp
    int bucket = (int)std::lround(fov / 2.5);
    if (g_prev_bucket != INT_MIN && std::abs(fov - g_prev_bucket * 2.5) < 1.75) bucket = g_prev_bucket;
    // (model 2: the FoV drifts 40 -> 45 as the camera pulls in, with the same sensitivity throughout: only a jump pauses)
    const bool transition = g_model_v.load() >= 2 ? (!g_have_prev_cam || std::abs(fov - g_prev_fov) > 0.5)
                                                  : (!g_have_prev_cam || bucket != g_prev_bucket || std::abs(fov - g_prev_fov) > 0.2);
    std::scoped_lock _{g_in_mtx};
    {   // camera type from the live orbit pivot (kept while unknown or in between)
        double ld = 0, ls = 0;
        if (g_model_v.load() >= 2 && piv_live_median_locked(ld, ls)) {
            const double r = std::sqrt(ld * ld + ls * ls);
            if (r < 0.25) g_person = 1;
            else if (r > 0.45) g_person = 0;
        }
    }
    if (!g_cal_loaded) {
        g_cal_loaded = true;
        g_cal_save_t = qpc_s();
        if (g_cal_keep.load()) cal_load_locked();
    }
    Cal& cal = g_cal[bucket];
    auto it = g_sim_start.find(frame);
    auto ip = g_sim_start.find(g_prev_frame);
    if (g_have_prev_cam && it != g_sim_start.end() && ip != g_sim_start.end() && it->second > ip->second) {
        double dyaw = yaw - g_prev_yaw;
        if (dyaw > 180) dyaw -= 360;
        if (dyaw < -180) dyaw += 360;
        const double dpitch = pitch - g_prev_pitch;
        double dx = 0, dy = 0;
        for (auto& e : g_mouse) {
            if (e.t > ip->second && e.t <= it->second) { dx += e.dx; dy += e.dy; }
        }
        if (std::abs(dyaw) < 20 && std::abs(dpitch) < 20 && (std::abs(dyaw) > 0.05 || std::abs(dpitch) > 0.05)) {
            // Orbit rig: camera = pivot - D*fwd - s*right - h*up, so a turn moves the camera by
            // -D*dfwd - s*dright - h*dup (plus the character's own movement, which averages out).
            const float pos[3]{c.cameraPos.x, c.cameraPos.y, c.cameraPos.z};
            const float f[3]{c.cameraFwd.x, c.cameraFwd.y, c.cameraFwd.z};
            const float r[3]{c.cameraRight.x, c.cameraRight.y, c.cameraRight.z};
            const float u[3]{c.cameraUp.x, c.cameraUp.y, c.cameraUp.z};
            for (int i = 0; i < 3; ++i) {
                const double a[3]{-(f[i] - g_prev_f[i]), -(r[i] - g_prev_r[i]), -(u[i] - g_prev_u[i])};
                const double b = pos[i] - g_prev_pos[i];
                for (int j = 0; j < 3; ++j) {
                    g_piv_atb[j] += a[j] * b;
                    for (int k = 0; k < 3; ++k) g_piv_ata[j * 3 + k] += a[j] * a[k];
                }
            }
            g_piv_n += 1;
            // per-frame estimates: (D, s) from clear yaw turns, h from clear pitch turns; medians reject frames
            // where the character's own movement dominates
            double a1[3], a2[3], a3[3], bb[3];
            for (int i = 0; i < 3; ++i) {
                a1[i] = -(f[i] - g_prev_f[i]); a2[i] = -(r[i] - g_prev_r[i]); a3[i] = -(u[i] - g_prev_u[i]);
                bb[i] = pos[i] - g_prev_pos[i];
            }
            auto dot = [](const double* x, const double* y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; };
            auto push = [](std::vector<double>& v, double x) { v.push_back(x); if (v.size() > 255) v.erase(v.begin()); };
            if (std::abs(dyaw) > 0.3) {
                const double m11 = dot(a1, a1), m12 = dot(a1, a2), m22 = dot(a2, a2), r1 = dot(a1, bb), r2 = dot(a2, bb);
                const double det = m11 * m22 - m12 * m12;
                if (std::abs(det) > 1e-14) {
                    push(g_piv_d, (r1 * m22 - r2 * m12) / det);
                    push(g_piv_s, (m11 * r2 - m12 * r1) / det);
                    if (!transition) {
                        // Once established, only frames that move the camera like a pure turn about the current
                        // pivot (within 1 cm) refine it: walking while turning moves the camera too and would
                        // drag the estimate away from the character.
                        bool accept = true;
                        if (cal.piv_d.size() >= 30) {
                            const double D = median_of(cal.piv_d), S = median_of(cal.piv_s);
                            double r2s = 0;
                            for (int i = 0; i < 3; ++i) {
                                const double e = bb[i] - (D * a1[i] + S * a2[i]);
                                r2s += e * e;
                            }
                            accept = std::sqrt(r2s) < 0.01;
                            cal.piv_rejected += accept ? 0 : 1;

                        }
                        if (accept) {
                            push(cal.piv_d, (r1 * m22 - r2 * m12) / det);
                            push(cal.piv_s, (m11 * r2 - m12 * r1) / det);
                        }
                    }
                }
            }
            if (std::abs(dpitch) > 0.3) {
                const double A[9]{dot(a1, a1), dot(a1, a2), dot(a1, a3), dot(a2, a1), dot(a2, a2), dot(a2, a3), dot(a3, a1), dot(a3, a2), dot(a3, a3)};
                const double b3[3]{dot(a1, bb), dot(a2, bb), dot(a3, bb)};
                double x[3];
                if (solve3(A, b3, x)) {
                    push(g_piv_h, x[2]);
                    if (!transition) push(cal.piv_h, x[2]);
                }
            }
        }
        if (std::abs(dyaw) < 20 && std::abs(dpitch) < 20 && (dx != 0 || dy != 0)) {
            auto& p = g_probe;
            p.n += 1;
            p.sxx += dx * dx; p.sxy += dx * dyaw; p.syy += dyaw * dyaw;
            p.pxx += dy * dy; p.pxy += dy * dpitch; p.pyy += dpitch * dpitch;
            p.last_dx = dx; p.last_dyaw = dyaw; p.last_dy = dy; p.last_dpitch = dpitch;
        }
        g_probe.frame_dt_ms = (it->second - ip->second) * 1000.0;
    }
    {
        double dyw = yaw - g_prev_yaw;
        if (dyw > 180) dyw -= 360;
        if (dyw < -180) dyw += 360;
        g_yaw_unwrapped = g_have_prev_cam ? g_yaw_unwrapped + dyw : yaw;
    }
    if (it != g_sim_start.end()) {
        // live per-bucket fit (timing aligned), from the previous frame of the same field of view
        if (!transition && !g_frames.empty() && g_frames.back().bucket == bucket && !g_frames.back().transition &&
            it->second > g_frames.back().t && it->second - g_frames.back().t < 0.1) {
            const auto& pr = g_frames.back();
            int64_t x0, y0, x1, y1;
            totals_at_locked(pr.t + g_delta, x0, y0);
            totals_at_locked(it->second + g_delta, x1, y1);
            const double cx = double(x1 - x0), cy = double(y1 - y0);
            const double dyw = g_yaw_unwrapped - pr.yaw, dp = pitch - pr.pitch;
            if (std::abs(dyw) < 20 && std::abs(dp) < 20 && !(cx == 0 && cy == 0 && std::abs(dyw) < 1e-4 && std::abs(dp) < 1e-4)) {
                const double k = g_model_v.load() >= 2 ? 0.999 : 0.995;   // ~1000 / ~200 frames memory (the sensitivity is a constant; the short fit wandered +-5 %)
                // model 2: only frames WITH input on an axis count for it (a camera that turns by itself says nothing about
                // the sensitivity, it only pulled the fit's quality under the bar until a burst of input drowned it)
                const bool m2 = g_model_v.load() >= 2;
                if (!m2 || cx != 0) { cal.sxx = cal.sxx * k + cx * cx; cal.sxy = cal.sxy * k + cx * dyw; cal.syy = cal.syy * k + dyw * dyw; }
                if (!m2 || cy != 0) { cal.pxx = cal.pxx * k + cy * cy; cal.pxy = cal.pxy * k + cy * dp; cal.pyy = cal.pyy * k + dp * dp; }
                if (!m2 || cx != 0 || cy != 0) cal.n += 1;
                if (m2 && cal.n >= (cal.locked ? 30 : 120) && cal.sxx > 0 && cal.syy > 0) {
                    // held: a good fit sets (or refreshes) the sensitivity this group keeps for the rest of play
                    const double bar = g_pad_curve.load() && g_pad_active_t.load() > g_last_real_mouse_t ? 0.80 : 0.95;
                    if (cal.sxy * cal.sxy / (cal.sxx * cal.syy) >= bar) {
                        cal.lk_yaw = cal.sxy / cal.sxx;
                        if (cal.pxx > 0 && cal.pyy > 0 && cal.pxy * cal.pxy / (cal.pxx * cal.pyy) > 0.5) cal.lk_pitch = cal.pxy / cal.pxx;
                        cal.locked = cal.lk_yaw != 0.0;
                    }
                }
            }
            // anchor offsets for this field of view
            const bool kyok = cal.n >= 30 && cal.sxx > 0 && cal.syy > 0 && cal.sxy * cal.sxy / (cal.sxx * cal.syy) > 0.95;
            if (kyok) {
                const double ky = cal.sxy / cal.sxx;
                const bool kpok = cal.pxx > 0 && cal.pyy > 0 && cal.pxy * cal.pxy / (cal.pxx * cal.pyy) > 0.5;
                auto push = [](std::deque<double>& d, double v) { d.push_back(v); while (d.size() > 120) d.pop_front(); };
                push(cal.off_yaw, g_yaw_unwrapped - ky * double(x1));
                if (kpok) push(cal.off_pitch, pitch - (cal.pxy / cal.pxx) * double(y1));
            }
        }
        g_frames.push_back({it->second, g_yaw_unwrapped, pitch, frame, bucket, transition});
        if (g_delta_valid && g_k_yaw_fit != 0) {
            int64_t x, y;
            totals_at_locked(it->second + g_delta, x, y);
            auto push = [](std::deque<double>& d, double v) { d.push_back(v); while (d.size() > 120) d.pop_front(); };
            push(g_off_yaw, g_yaw_unwrapped - g_k_yaw_fit * double(x));
            if (g_k_pitch_fit != 0) push(g_off_pitch, pitch - g_k_pitch_fit * double(y));
            auto med = [](const std::deque<double>& d) {
                std::vector<double> v(d.begin(), d.end());
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                return v[v.size() / 2];
            };
            if (g_off_yaw.size() >= 30) {
                g_c_yaw = med(g_off_yaw);
                g_c_pitch = g_off_pitch.size() >= 30 ? med(g_off_pitch) : 0.0;
                g_anchor_valid = true;
            }
        }
        while (g_frames.size() > 900) g_frames.pop_front();
        if (++g_frames_since_fit >= 120 && g_frames.size() >= 240) {
            g_frames_since_fit = 0;
            fit_timing();
        }
    }
    if (g_model_v.load() >= 3 && g_cam.mouse && g_cam.yaw_max > 0.0 && it != g_sim_start.end()) {
        // what this frame contains, from the game: consumed counts (see port_mouse_consumed_edit.py)
        double dyw = yaw - g_prev_yaw;
        if (dyw > 180) dyw -= 360;
        if (dyw < -180) dyw += 360;
        const double kq = -kMouseC * g_cam.yaw_max;
        if (g_have_prev_cam && !transition && std::abs(dyw) < 20.0) {
            for (int s = -1; s <= 1; ++s) {
                auto c = g_cons.find(frame + s);
                if (c == g_cons.end()) continue;
                g_cons_err[s + 1] = g_cons_err[s + 1] * 0.97 + (std::min)(std::abs(dyw - kq * g_cons_sx * c->second.x), 2.0) * 0.03;
            }
            int best = g_cons_shift;
            for (int s = -1; s <= 1; ++s) if (g_cons_err[s + 1] < g_cons_err[best + 1] * 0.5) best = s;
            if (best != g_cons_shift) { g_cons_shift = best; g_cons_offx.clear(); g_cons_offy.clear(); }
        }
        auto c = g_cons.find(frame + g_cons_shift);
        if (c != g_cons.end() && ip != g_sim_start.end()) {   // the sign per axis: consumed against our own stream over the same frame
            int64_t ax = 0, ay = 0, bx = 0, by = 0;
            totals_at_locked(ip->second + g_delta, ax, ay);
            totals_at_locked(it->second + g_delta, bx, by);
            g_cons_cx_s = g_cons_cx_s * 0.98 + c->second.x * double(bx - ax);
            g_cons_cy_s = g_cons_cy_s * 0.98 + c->second.y * double(by - ay);
            const double nsx = g_cons_cx_s < 0.0 ? -1.0 : 1.0, nsy = g_cons_cy_s > 0.0 ? 1.0 : (g_cons_cy_s < 0.0 ? -1.0 : g_cons_sy);
            if (std::abs(g_cons_cx_s) > 1e4 && nsx != g_cons_sx) { g_cons_sx = nsx; g_cons_offx.clear(); g_cons_offy.clear(); }
            if (std::abs(g_cons_cy_s) > 1e4 && nsy != g_cons_sy) { g_cons_sy = nsy; g_cons_offx.clear(); g_cons_offy.clear(); }
        }
        if (c != g_cons.end()) {
            g_cons_cx += g_cons_sx * c->second.x; g_cons_cy += g_cons_sy * c->second.y;
            int64_t sx = 0, sy = 0;
            totals_at_locked(it->second + g_delta, sx, sy);
            g_cons_offx.push_back(double(sx) - g_cons_cx); g_cons_offy.push_back(double(sy) - g_cons_cy);
            while (g_cons_offx.size() > 31) { g_cons_offx.pop_front(); g_cons_offy.pop_front(); }
            g_cons_cum[frame] = {g_cons_cx, g_cons_cy};
            while (g_cons_cum.size() > 64) g_cons_cum.erase(g_cons_cum.begin());
        } else {
            g_cons_offx.clear(); g_cons_offy.clear();   // a frame without its record: the running total lost its place
        }
    } else if (!g_cons_offx.empty()) {
        g_cons_offx.clear(); g_cons_offy.clear();
    }
    g_cam_pitch_now = pitch;
    g_cam_yaw_now = yaw;
    if (g_have_prev_cam && !transition) {   // signs: how the game's speed turns the camera angle
        auto sp = g_pad_speed_of.find(frame);
        if (sp != g_pad_speed_of.end()) {
            double dyw = yaw - g_prev_yaw;
            if (dyw > 180) dyw -= 360;
            if (dyw < -180) dyw += 360;
            if (std::abs(dyw) < 20.0) g_sgn_dy = g_sgn_dy * 0.995 + dyw * sp->second.first;
            g_sgn_dp = g_sgn_dp * 0.995 + (pitch - g_prev_pitch) * sp->second.second;
        }
    }
    {   // the stick's response curve: this frame's turn rate against the stick held over it
        int cls = g_pad_cls_cur;
        if (std::abs(fov - cls * 10.0) > 6.0) cls = std::clamp((int)std::lround(fov / 10.0), 0, 7);
        g_pad_cls_cur = cls;
        cls += 8 * g_person;
        g_pad_class = cls;
        {   // degrees per count: the SAME value mouse_frame() will warp with (this group's held one, else a neighbour's)
            const Cal* use = cal.locked ? &cal : nullptr;
            for (int step = 1; use == nullptr && step <= 3; ++step) {
                auto lo = g_cal.find(bucket - step), hi = g_cal.find(bucket + step);
                if (lo != g_cal.end() && lo->second.locked) use = &lo->second;
                else if (hi != g_cal.end() && hi->second.locked) use = &hi->second;
            }
            g_pad_kabs_x = use ? (std::max)(std::abs(use->lk_yaw), 1e-5) : 0.005;
            g_pad_kabs_y = use && use->lk_pitch != 0.0 ? (std::max)(std::abs(use->lk_pitch), 1e-5) : g_pad_kabs_x.load();
        }
        if (g_have_prev_cam && !transition && it != g_sim_start.end() && ip != g_sim_start.end() && it->second > ip->second && it->second - ip->second < 0.1) {
            const double t0 = ip->second, t1 = it->second;
            double sx = 0, sy = 0, mmin = 9, mmax = 0, xmin = 9, xmax = -9, ymin = 9, ymax = -9;
            int n = 0;
            for (const auto& ps : g_pad_ring) {
                if (ps.t <= t0 || ps.t > t1) continue;
                const double m = std::sqrt(double(ps.rx) * ps.rx + double(ps.ry) * ps.ry);
                sx += ps.rx; sy += ps.ry; mmin = (std::min)(mmin, m); mmax = (std::max)(mmax, m);
                xmin = (std::min)(xmin, double(ps.rx)); xmax = (std::max)(xmax, double(ps.rx));
                ymin = (std::min)(ymin, double(ps.ry)); ymax = (std::max)(ymax, double(ps.ry));
                ++n;
            }
            if (n >= 4) {
                const double ax = sx / n, ay = sy / n, m = std::sqrt(ax * ax + ay * ay);
                // steady = BOTH axes still (a circle at the rim has a constant magnitude and is anything but steady)
                const bool steady = xmax - xmin < 0.06 && ymax - ymin < 0.06 && std::abs(ax - g_pad_prev_ax) < 0.06 && std::abs(ay - g_pad_prev_ay) < 0.06;
                if (!steady || g_pad_steady == 0) g_pad_steady_since = t1;
                g_pad_steady = steady ? g_pad_steady + 1 : 0;
                g_pad_prev_m = m;
                g_pad_prev_ax = ax; g_pad_prev_ay = ay;
                double dyw = yaw - g_prev_yaw;
                if (dyw > 180) dyw -= 360;
                if (dyw < -180) dyw += 360;
                const double dpw = pitch - g_prev_pitch, dtf = t1 - t0;
                {   // the game's ramp: frames in the middle of one (stick at the rim sideways: up; stick released: down)
                    const double f1 = pad_rate_locked(cls, 1.0), w = std::abs(dyw) / dtf, wprev = g_pad_prev_wy;
                    const bool mid = f1 > 20.0 && w > 0.1 * f1 && w < 0.9 * f1 && wprev > 0.1 * f1 && wprev < 0.9 * f1;
                    if (mid && g_last_real_mouse_t < t0 - 0.25) {
                        if (g_pad_steady >= 2 && std::abs(ax) > 0.9 && w > wprev + 0.02 * f1) {
                            const double s = f1 * dtf / (w - wprev);
                            if (s > 0.02 && s < 0.5) { g_pad_up_s.push_back(s); while (g_pad_up_s.size() > 15) g_pad_up_s.pop_front(); }
                        } else if (mmax < 0.2 && g_pad_prev_mmax < 0.2 && w < wprev - 0.02 * f1) {
                            const double s = f1 * dtf / (wprev - w);
                            if (s > 0.02 && s < 0.5) { g_pad_dn_s.push_back(s); while (g_pad_dn_s.size() > 15) g_pad_dn_s.pop_front(); }
                        }
                        g_pad_t_up = pad_median(g_pad_up_s, 0.10);
                        g_pad_t_dn = pad_median(g_pad_dn_s, 0.05);
                    }
                    g_pad_prev_wy = w;
                    g_pad_prev_mmax = mmax;
                }
                if (g_pad_steady >= 4 && t1 - g_pad_steady_since >= 0.2 && m > 0.28 && g_last_real_mouse_t < t0 - 0.25 && std::abs(dyw) < 20.0) {
                    const double wy = std::abs(dyw) / dtf, wp = std::abs(dpw) / dtf;
                    if (std::abs(ax) / m > 0.5) {
                        PadBin& pb = g_pad_f[cls][pad_bin(m)];
                        pb.v[pb.w] = float(wy * m / std::abs(ax));
                        pb.w = (pb.w + 1) % 7;
                        if (pb.n < 7) ++pb.n;
                    }
                    if (std::abs(ay) / m > 0.5) {
                        const double f = pad_rate_locked(cls, m);
                        if (f > 1.0) {
                            g_pad_pr[cls].push_back(wp * m / (std::abs(ay) * f));
                            while (g_pad_pr[cls].size() > 31) g_pad_pr[cls].pop_front();
                        }
                    }
                }
            } else {
                g_pad_steady = 0;
            }
        }
    }
    {   // model 2: the orbit pivot from the CHANGE between two consecutive frames (a steady walk cancels)
        double a1[3], a2[3], bb[3];
        const float cf[3]{c.cameraFwd.x, c.cameraFwd.y, c.cameraFwd.z}, cr[3]{c.cameraRight.x, c.cameraRight.y, c.cameraRight.z};
        const float cp[3]{c.cameraPos.x, c.cameraPos.y, c.cameraPos.z};
        for (int i = 0; i < 3; ++i) {
            a1[i] = -(double(cf[i]) - g_prev_f[i]);
            a2[i] = -(double(cr[i]) - g_prev_r[i]);
            bb[i] = double(cp[i]) - g_prev_pos[i];
        }
        double dyw = yaw - g_prev_yaw;
        if (dyw > 180) dyw -= 360;
        if (dyw < -180) dyw += 360;
        const bool step_ok = g_have_prev_cam && !transition && std::abs(dyw) < 20.0;
        if (transition) g_piv_live.clear();
        if (step_ok && g_pl_ok && std::abs(dyw - g_pl_dyaw) > 0.3) {
            double e1[3], e2[3], eb[3];
            for (int i = 0; i < 3; ++i) { e1[i] = a1[i] - g_pl_a1[i]; e2[i] = a2[i] - g_pl_a2[i]; eb[i] = bb[i] - g_pl_b[i]; }
            auto dot = [](const double* x, const double* y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; };
            const double m11 = dot(e1, e1), m12 = dot(e1, e2), m22 = dot(e2, e2), r1 = dot(e1, eb), r2 = dot(e2, eb);
            const double det = m11 * m22 - m12 * m12;
            if (std::abs(det) > 1e-14) {
                const double D = (r1 * m22 - r2 * m12) / det, S = (m11 * r2 - m12 * r1) / det;
                if (std::abs(D) < 10.0 && std::abs(S) < 10.0) {
                    g_piv_live.push_back({D, S});
                    while (g_piv_live.size() > 15) g_piv_live.pop_front();
                }
            }
        }
        for (int i = 0; i < 3; ++i) { g_pl_a1[i] = a1[i]; g_pl_a2[i] = a2[i]; g_pl_b[i] = bb[i]; }
        g_pl_dyaw = dyw;
        g_pl_ok = step_ok;
    }
    if (g_mlog_until > 0.0) {   // the mouse log's row for this frame
        MLogRow r{};
        r.frame = frame;
        r.t = it != g_sim_start.end() ? it->second : 0.0;
        r.fov = fov; r.bucket = bucket; r.transition = transition ? 1 : 0;
        r.yaw = g_yaw_unwrapped; r.pitch = pitch;
        r.pos[0] = c.cameraPos.x; r.pos[1] = c.cameraPos.y; r.pos[2] = c.cameraPos.z;
        r.f[0] = c.cameraFwd.x; r.f[1] = c.cameraFwd.y; r.f[2] = c.cameraFwd.z;
        r.r[0] = c.cameraRight.x; r.r[1] = c.cameraRight.y; r.r[2] = c.cameraRight.z;
        r.u[0] = c.cameraUp.x; r.u[1] = c.cameraUp.y; r.u[2] = c.cameraUp.z;
        int64_t tx = 0, ty = 0;
        if (it != g_sim_start.end()) totals_at_locked(it->second + g_delta, tx, ty);
        r.tx = tx; r.ty = ty; r.raw_x = g_probe.total_dx; r.raw_y = g_probe.total_dy;
        r.k_yaw = cal.sxx > 0 ? cal.sxy / cal.sxx : 0.0;
        r.k_pitch = cal.pxx > 0 ? cal.pxy / cal.pxx : 0.0;
        r.n = cal.n;
        r.r2_yaw = cal.sxx > 0 && cal.syy > 0 ? cal.sxy * cal.sxy / (cal.sxx * cal.syy) : 0.0;
        r.r2_pitch = cal.pxx > 0 && cal.pyy > 0 ? cal.pxy * cal.pxy / (cal.pxx * cal.pyy) : 0.0;
        r.off_yaw_now = g_yaw_unwrapped - r.k_yaw * double(tx);
        r.off_pitch_now = pitch - r.k_pitch * double(ty);
        r.off_yaw_med = cal.off_yaw.empty() ? 0.0 : median_of(std::vector<double>(cal.off_yaw.begin(), cal.off_yaw.end()));
        r.off_pitch_med = cal.off_pitch.empty() ? 0.0 : median_of(std::vector<double>(cal.off_pitch.begin(), cal.off_pitch.end()));
        r.piv_d = median_of(cal.piv_d); r.piv_s = median_of(cal.piv_s); r.piv_h = median_of(cal.piv_h);
        r.piv_n = (double)cal.piv_d.size(); r.piv_rej = cal.piv_rejected; r.delta = g_delta;
        r.pad_rx = g_pad_rx; r.pad_ry = g_pad_ry; r.pad_lx = g_pad_lx; r.pad_ly = g_pad_ly;
        { double ld = 0, ls = 0; r.piv_live_d = piv_live_median_locked(ld, ls) ? ld : 0.0; r.piv_live_n = (double)g_piv_live.size(); }
        if (g_mlog.size() < 100000) g_mlog.push_back(r);
        if (qpc_s() >= g_mlog_until) mlog_write_locked();
    }
    g_prev_yaw = yaw;
    g_prev_pitch = pitch;
    g_prev_pos[0] = c.cameraPos.x; g_prev_pos[1] = c.cameraPos.y; g_prev_pos[2] = c.cameraPos.z;
    g_prev_f[0] = c.cameraFwd.x; g_prev_f[1] = c.cameraFwd.y; g_prev_f[2] = c.cameraFwd.z;
    g_prev_r[0] = c.cameraRight.x; g_prev_r[1] = c.cameraRight.y; g_prev_r[2] = c.cameraRight.z;
    g_prev_u[0] = c.cameraUp.x; g_prev_u[1] = c.cameraUp.y; g_prev_u[2] = c.cameraUp.z;
    g_prev_frame = frame;
    g_have_prev_cam = true;
    if (g_cal_keep.load() && qpc_s() - g_cal_save_t > 30.0) {   // written when it changed, off this thread
        g_cal_save_t = qpc_s();
        std::string text = cal_text_locked();
        if (text != g_cal_saved) {
            g_cal_saved = text;
            std::thread([s = std::move(text), p = cal_path()] { std::ofstream f(p, std::ios::trunc); f << s; }).detach();
        }
    }
    g_prev_fov = fov;
    g_prev_bucket = bucket;
}

static bool solve3(const double A[9], const double b[3], double x[3]);
static double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}
static bool solve3(const double A[9], const double b[3], double x[3]) {
    const double det = A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);
    if (std::abs(det) < 1e-12) return false;
    for (int c = 0; c < 3; ++c) {
        double M[9];
        memcpy(M, A, sizeof(M));
        for (int r = 0; r < 3; ++r) M[r * 3 + c] = b[r];
        x[c] = (M[0] * (M[4] * M[8] - M[5] * M[7]) - M[1] * (M[3] * M[8] - M[5] * M[6]) + M[2] * (M[3] * M[7] - M[4] * M[6])) / det;
    }
    return true;
}

InputProbe input_probe() {
    std::scoped_lock _{g_in_mtx};
    auto p = g_probe;
    double x[3];
    (void)x;
    p.pivot_frames = (double)g_piv_d.size();
    if (g_piv_d.size() >= 30) {
        p.pivot_ok = true;
        p.pivot_d = median(g_piv_d);
        p.pivot_s = median(g_piv_s);
        p.pivot_h = g_piv_h.size() >= 15 ? median(g_piv_h) : 0.0;
    }
    return p;
}

MouseFrame mouse_frame(uint32_t frame) {
    std::scoped_lock _{g_in_mtx};
    MouseFrame m{};
    const FrameRec* rec = nullptr;
    for (auto it = g_frames.rbegin(); it != g_frames.rend(); ++it) {
        if (it->frame == frame) { rec = &*it; break; }
    }
    if (rec == nullptr) { m.why = "frame not recorded"; return m; }
    const bool frozen = cam_owned_by_game();   // (port_cam_freeze_edit.py: zero input, the warp itself stays on)
    m.fov_deg = rec->bucket * 2.5;
    const int model = g_model_v.load();
    if (rec->transition && model < 2) { m.why = "field of view changing"; return m; }   // (model 2 warps through it, see below)
    // (with the controller as the input the fit sees the game's ramps after big stick jumps: a lower bar there)
    // (while the controller was the LAST device used, however long ago: the bar must not move when the stick is let go)
    const double need = model >= 2 && g_pad_curve.load() && g_pad_active_t.load() > g_last_real_mouse_t ? 0.80 : 0.95;
    auto ready = [need, model](const Cal& x) { return model >= 2 ? x.locked : x.n >= 30 && x.sxx > 0 && x.syy > 0 && x.sxy * x.sxy / (x.sxx * x.syy) >= need; };
    auto ci = g_cal.find(rec->bucket);
    if (model >= 2 && (ci == g_cal.end() || !ready(ci->second))) {
        // this FoV group is not calibrated (yet): the nearest calibrated one within 7.5 degrees (same sensitivity
        // across the whole range the camera drifts through as it pulls in)
        for (int step = 1; step <= (rec->transition ? 8 : 3); ++step) {
            auto lo = g_cal.find(rec->bucket - step), hi = g_cal.find(rec->bucket + step);
            if (lo != g_cal.end() && ready(lo->second)) { ci = lo; break; }
            if (hi != g_cal.end() && ready(hi->second)) { ci = hi; break; }
        }
    }
    const bool game = model >= 3 && cam_fresh_locked(qpc_s());   // the game's own values: no calibration needed
    // frozen (zero input) needs no sensitivity: stay ok so the warp does not switch off (no calibration / stale game values, e.g. cutscenes)
    auto frozen_frame = [&]() {
        ++g_ctx_gated;
        m.frozen = true;
        m.k_yaw = m.k_pitch = 0.0;
        m.base_x = double(g_probe.total_dx);   // (continuous totals for the paths that difference them)
        m.base_y = double(g_probe.total_dy);
        m.dx = m.dy = 0.0;
        m.pitch_deg = rec->pitch;
        m.ok = true;
        return m;
    };
    if (ci == g_cal.end() && !game) {
        if (frozen) return frozen_frame();
        m.why = "no calibration for this field of view";
        return m;
    }
    static const Cal no_cal{};
    const Cal& c = ci != g_cal.end() ? ci->second : no_cal;
    m.frames = c.n;
    m.r2_yaw = c.sxx > 0 && c.syy > 0 ? c.sxy * c.sxy / (c.sxx * c.syy) : 0;
    m.r2_pitch = c.pxx > 0 && c.pyy > 0 ? c.pxy * c.pxy / (c.pxx * c.pyy) : 0;
    if (!game && (model >= 2 ? !c.locked : (c.n < 30 || m.r2_yaw < 0.95))) {
        if (frozen) return frozen_frame();
        m.why = "calibrating this field of view (move the mouse)";
        return m;
    }
    m.k_yaw = c.sxx > 0 ? c.sxy / c.sxx : 0.0;
    m.k_pitch = m.r2_pitch > 0.5 ? c.pxy / c.pxx : 0.0;
    if (model >= 2) { m.k_yaw = c.lk_yaw; m.k_pitch = c.lk_pitch; }   // the held values
    if (game) {
        if (g_cam.mouse) { m.k_yaw = -kMouseC * g_cam.yaw_max; m.k_pitch = -kMouseC * g_cam.pitch_max; }
        else m.k_yaw = m.k_pitch = -kPadDegPerCount;   // the stick's counts are made at this scale
    }
    if (model >= 2 && rec->transition && !game) {
        // zooming in or out: the sensitivity between the calibrated groups below and above this field of view
        const Cal *lo = nullptr, *hi = nullptr;
        int bl = 0, bh = 0;
        for (const auto& [bk, x] : g_cal) {
            if (!ready(x)) continue;
            if (bk <= rec->bucket) { lo = &x; bl = bk; }
            else if (hi == nullptr) { hi = &x; bh = bk; }
        }
        if (lo != nullptr && hi != nullptr && bh - bl <= 12) {
            const double w = double(rec->bucket - bl) / double(bh - bl);
            m.k_yaw = lo->lk_yaw * (1.0 - w) + hi->lk_yaw * w;
            const double pl = lo->lk_pitch, ph = hi->lk_pitch;
            if (pl != 0.0 && ph != 0.0) m.k_pitch = pl * (1.0 - w) + ph * w;
        }
    }
    // timing-based counts consumed, then the camera-angle anchor (limited to +-0.3 degrees around it)
    int64_t tx, ty;
    totals_at_locked(rec->t + g_delta, tx, ty);
    m.base_x = double(tx);
    m.base_y = double(ty);
    if (model >= 2) totals_cont_locked(rec->t + g_delta, m.base_x, m.base_y);   // the stick's part continuous
    if (game && pad_track_on_locked()) {
        // stick: the frame's base is its own camera angle in count units (the sample follows the game's trajectory)
        m.base_x = rec->yaw / -kPadDegPerCount;
        m.base_y = rec->pitch / -kPadDegPerCount;
    } else if (game && pad_is_device_locked()) {   // stick: the frame holds the turn up to D past its input
        const double d = pad_lead_s_locked();
        if (d > 0.0) pad_total_pred_locked(rec->t + g_delta + d, m.base_x, m.base_y);
    }
    if (game && g_cam.mouse && g_cons_offx.size() >= 15) {
        // mouse: exactly what the game consumed for this frame (the split by time is off by ~2 ms of movement on ~6 % of frames)
        auto cc = g_cons_cum.find(frame);
        if (cc != g_cons_cum.end()) {
            m.base_x = cc->second.x + median_of(std::vector<double>(g_cons_offx.begin(), g_cons_offx.end()));
            m.base_y = cc->second.y + median_of(std::vector<double>(g_cons_offy.begin(), g_cons_offy.end()));
            ++g_cons_used;
        }
    }
    m.pitch_deg = rec->pitch;
    {   // the game's live view range (port_cam_ctx_edit.py; before: model 3 -> +-60 pitch)
        const ViewLim L = view_lim(model >= 3);
        m.pitch_lim = L.pitch ? (std::max)(std::abs(L.plo), std::abs(L.phi)) : 0.0;
        m.pitch_lo = L.plo;
        m.pitch_hi = L.phi;
        m.yaw_lim = L.yaw;
        m.yaw_deg = rec->yaw;
        m.yaw_lo = L.ylo;
        m.yaw_hi = L.yhi;
        m.body_yaw = L.body;
    }
    auto med = [](const std::deque<double>& d) { return median_of(std::vector<double>(d.begin(), d.end())); };
    if (model < 2 && c.off_yaw.size() >= 30) {   // (model 2: no anchor, see port_mouse_model2_edit.py)
        const double lim = 0.3 / std::abs(m.k_yaw);
        m.base_x = std::clamp((rec->yaw - med(c.off_yaw)) / m.k_yaw, double(tx) - lim, double(tx) + lim);
        m.anchored = true;
    }
    if (model < 2 && m.k_pitch != 0 && c.off_pitch.size() >= 30) {
        const double lim = 0.3 / std::abs(m.k_pitch);
        m.base_y = std::clamp((rec->pitch - med(c.off_pitch)) / m.k_pitch, double(ty) - lim, double(ty) + lim);
    }
    m.dx = double(g_probe.total_dx) - m.base_x;
    m.dy = double(g_probe.total_dy) - m.base_y;
    if (game && pad_track_on_locked()) {   // stick: "now" on the game's trajectory (pairs with the angle base)
        double yw = 0.0, pt = 0.0;
        if (pad_track_locked(qpc_s(), yw, pt)) { m.dx = yw / -kPadDegPerCount - m.base_x; m.dy = pt / -kPadDegPerCount - m.base_y; }
    }
    if (c.piv_d.size() >= 30) {
        m.pivot_ok = true;
        m.pivot_d = median_of(c.piv_d);
        m.pivot_s = median_of(c.piv_s);
        m.pivot_h = c.piv_h.size() >= 15 ? median_of(c.piv_h) : 0.0;
    }
    if (model >= 2) {   // the pivot as the camera has it now
        double ld = 0, ls = 0;
        if (piv_live_median_locked(ld, ls)) {
            m.pivot_ok = true;
            m.pivot_d = ld;
            m.pivot_s = ls;
            if (m.pivot_h == 0.0 && g_piv_h.size() >= 15) m.pivot_h = median_of(g_piv_h);
        }
    }
    m.pivot_rejected = c.piv_rejected;
    if (frozen) {   // the game owns the camera / takes no input: every path turns by 0
        ++g_ctx_gated;
        m.frozen = true;
        m.k_yaw = m.k_pitch = 0.0;
        m.dx = m.dy = 0.0;
    }
    m.ok = true;
    return m;
}

// Counts the game has consumed for `frame`, from its camera angle (fractional), or from the timing fit as fallback.
bool frame_base(uint32_t frame, double t, double& bx, double& by) {
    std::scoped_lock _{g_in_mtx};
    if (g_anchor_valid && g_k_yaw_fit != 0) {
        for (auto it = g_frames.rbegin(); it != g_frames.rend(); ++it) {
            if (it->frame != frame) continue;
            bx = (it->yaw - g_c_yaw) / g_k_yaw_fit;
            int64_t x, y;
            totals_at_locked(it->t + g_delta, x, y);
            by = g_k_pitch_fit != 0 ? (it->pitch - g_c_pitch) / g_k_pitch_fit : double(y);
            return true;
        }
    }
    if (g_delta_valid) t += g_delta;
    int64_t x, y;
    totals_at_locked(t, x, y);
    bx = double(x);
    by = double(y);
    return false;
}

bool mouse_since_frame(uint32_t frame, double t, double& dx, double& dy) {
    double bx, by;
    const bool anchored = frame_base(frame, t, bx, by);
    std::scoped_lock _{g_in_mtx};
    dx = double(g_probe.total_dx) - bx;
    dy = double(g_probe.total_dy) - by;
    return anchored;
}

bool mouse_since(double t, double& dx, double& dy) {
    std::scoped_lock _{g_in_mtx};
    if (g_delta_valid) t += g_delta;
    int64_t x, y;
    totals_at_locked(t, x, y);
    dx = double(g_probe.total_dx - x);
    dy = double(g_probe.total_dy - y);
    return true;
}

double now_seconds() { return qpc_s(); }

void mouse_totals(int64_t& x, int64_t& y) {
    std::scoped_lock _{g_in_mtx};
    x = g_probe.total_dx;
    y = g_probe.total_dy;
}

void mouse_total_raw(double t, int64_t& x, int64_t& y) {
    std::scoped_lock _{g_in_mtx};
    double cx = 0, cy = 0;
    if (pad_track_on_locked()) {   // stick: the game's own trajectory at t
        double yw = 0.0, pt = 0.0;
        if (pad_track_locked(t, yw, pt)) {
            x = std::llround(yw / -kPadDegPerCount);
            y = std::llround(pt / -kPadDegPerCount);
            return;
        }
    }
    if (pad_is_device_locked()) {   // stick: sample at t + D (the base moved by D too), predicted past the last wake
        if (const double d = pad_lead_s_locked(); d > 0.0) {
            pad_total_pred_locked(t + d, cx, cy);
            x = std::llround(cx); y = std::llround(cy);
            return;
        }
    }
    totals_cont_locked(t, cx, cy);
    x = std::llround(cx); y = std::llround(cy);
}
void mouse_total_at(double t, int64_t& x, int64_t& y) {
    std::scoped_lock _{g_in_mtx};
    if (g_delta_valid) t += g_delta;
    double cx = 0, cy = 0;
    totals_cont_locked(t, cx, cy);
    x = std::llround(cx); y = std::llround(cy);
}

void pcl_marker(uint32_t marker, const void* token) {
    if (g_pcl_set_marker == nullptr || token == nullptr) return;
    g_pcl_set_marker->get_original<std::remove_pointer_t<PCLSetMarkerFn>>()((sl::PCLMarker)marker, *(const sl::FrameToken*)token);
}

void cam_push(double is_mouse, double yaw_speed, double pitch_speed, double yaw_max, double pitch_max, double acc_s, double dec_s, double raw_x,
              double raw_y, double intensity, double op, double mouse_x, double mouse_y) {
    std::scoped_lock _{g_in_mtx};
    if (!(yaw_max > 0.0) || !(pitch_max > 0.0)) return;
    if (is_mouse != 0.0) {
        g_cons[g_sim_last_frame] = {mouse_x * 16.0, mouse_y * 16.0};
        while (g_cons.size() > 64) g_cons.erase(g_cons.begin());
    }
    if (is_mouse == 0.0) {   // the game's speed for this frame (stick), for the trajectory
        g_pad_speed_of[g_sim_last_frame] = {yaw_speed, pitch_speed};
        while (g_pad_speed_of.size() > 64) g_pad_speed_of.erase(g_pad_speed_of.begin());
        g_sgn_ly = g_sgn_ly * 0.995 + yaw_speed * g_pad_law.vx;
        g_sgn_lp = g_sgn_lp * 0.995 + pitch_speed * g_pad_law.vy;
    }
    g_cam.t = qpc_s();
    g_cam.mouse = is_mouse != 0.0;
    g_cam.yaw_speed = yaw_speed; g_cam.pitch_speed = pitch_speed;
    g_cam.yaw_max = yaw_max; g_cam.pitch_max = pitch_max;
    g_cam.acc_s = acc_s; g_cam.dec_s = dec_s; g_cam.op = op;
    ++g_cam_pushes;
    if (!g_cam.mouse) {
        g_cam_pad = g_cam;
        const double m = std::sqrt(raw_x * raw_x + raw_y * raw_y);
        const double xm = std::sqrt(double(g_pad_rx.load()) * g_pad_rx.load() + double(g_pad_ry.load()) * g_pad_ry.load()) / 32767.0;
        if (m > 0.3 && xm > 0.3) g_cam_raw_ratio = g_cam_raw_ratio <= 0.0 ? m / xm : g_cam_raw_ratio * 0.98 + (m / xm) * 0.02;
        if (m > 0.01 && m <= 1.01 && intensity >= 0.0 && intensity <= 1.01) {
            const int b = std::clamp((int)std::lround(m * 64.0), 0, 64);
            if (std::abs(m * 64.0 - b) < 0.2) { g_cam_int[b] = (float)intensity; g_cam_int_ok[b] = true; }
        }
    }
}
void cam_ctx_push(double kind, double inop, double ys, double yw, double ps, double pw, double body, double body_ok, double lim_ok, double aim3p) {
    g_ctx_aim3p = aim3p != 0.0;
    g_ctx_kind = int(kind);
    g_ctx_inop = inop != 0.0;
    g_ctx_lim_ok = lim_ok != 0.0 && yw > 0.0 && pw > 0.0;
    g_ctx_ys = ys; g_ctx_yw = yw; g_ctx_ps = ps; g_ctx_pw = pw;
    g_ctx_body = body;
    g_ctx_body_ok = body_ok != 0.0;
    g_ctx_t = qpc_s();
}
void set_cam_gate(bool on) { g_ctx_gate = on; }
bool cam_gate() { return g_ctx_gate.load(); }
void set_cam_clamp(bool on) { g_ctx_clamp = on; }
bool cam_clamp() { return g_ctx_clamp.load(); }
bool cam_aim_3p() { return ctx_fresh() && g_ctx_aim3p.load(); }
static std::atomic<int> g_cam_type{0};
static std::atomic<double> g_cam_type_t{0.0};
void cam_type_push(int t) { g_cam_type = t; g_cam_type_t = qpc_s(); }
static std::atomic<bool> g_diag{false};
void set_diag(bool on) { g_diag = on; }
bool diag_on() { return g_diag.load(); }
static std::atomic<int> g_probe_keys{0};
void probe_key(int bits) { g_probe_keys.fetch_or(bits); }
int probe_key_take() { return g_probe_keys.exchange(0); }
int cam_type() { return qpc_s() - g_cam_type_t.load() < 0.5 ? g_cam_type.load() : 0; }
// scopes and dot sights (port_scope_sight_edit.py)
static std::atomic<double> g_sight_t{0.0};
static std::atomic<bool> g_scope_vis{false}, g_dot_ads{false};
static std::mutex g_scope_mtx;
static float g_scope_p[16]{}, g_scope_pp[16]{};
// pushed within 2 s (a Ctrl+F4 burst stalls the game ~0.35 s per frame: 0.25 s left all but the first dumped frames stale)
static bool sight_fresh() { return qpc_s() - g_sight_t.load() < 2.0; }
void sight_ctx_push(double scope_vis, double dot_ads, const float* p, int n) {
    {
        std::scoped_lock _{g_scope_mtx};
        for (int i = 0; i < 16; ++i) { g_scope_pp[i] = g_scope_p[i]; g_scope_p[i] = i < n ? p[i] : 0.f; }
    }
    g_scope_vis = scope_vis != 0.0;
    g_dot_ads = dot_ads != 0.0;
    g_sight_t = qpc_s();
}
static std::atomic<int> g_scope_replace{0};   // port_scope_replace_edit.py (a mode since port_scope_hide_edit.py)
void set_scope_replace(int mode) { g_scope_replace = mode; }
int scope_replace() { return g_scope_replace.load(); }
float scope_lens_scale() {
    std::scoped_lock _{g_scope_mtx};
    return g_scope_p[12];
}
bool scope_visible() { return sight_fresh() && g_scope_vis.load(); }
bool dot_sight_ads() { return sight_fresh() && g_dot_ads.load(); }
void scope_params(float* p16, float* prev16) {
    std::scoped_lock _{g_scope_mtx};
    for (int i = 0; i < 16; ++i) {
        p16[i] = g_scope_p[i];
        if (prev16 != nullptr) prev16[i] = g_scope_pp[i];
    }
}
std::string sight_status() {
    if (!sight_fresh()) return "scope / dot sight: not received (the embedded Lua did not run)";
    float p[16];
    scope_params(p);
    char b[400];
    snprintf(b, sizeof(b), "dot sight %s | scope %s: offset %.4f %.4f scale %.4f | reticle %.4f %.4f scale %.4f | ring %.4f %.4f r %.4f",
             g_dot_ads.load() ? "AIMED" : "-", g_scope_vis.load() ? "UP" : "-", p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]);
    std::string s = b;
    snprintf(b, sizeof(b), "\n    vignetting %.4f %.4f r %.4f | lens image scale %.4f | zoom index %.0f ratio %.4f rate %.4f",
             p[9], p[10], p[11], p[12], p[13], p[14], p[15]);
    return s + b;
}
std::string cam_ctx_status() {
    char b[320];
    if (!ctx_fresh()) return "camera context: not received (the embedded Lua did not run)";
    const int k = g_ctx_kind.load();
    snprintf(b, sizeof(b), "camera: %s%s | range yaw %.0f..%.0f around body %.1f%s, pitch %.0f..%.0f | %s | frames with zero input %llu",
             k == 0 ? "player" : (k == 1 ? "the game's own" : "none"), g_ctx_inop.load() ? ", input LOCKED / not taken" : "", g_ctx_ys.load(),
             g_ctx_ys.load() + g_ctx_yw.load(), g_ctx_body.load(), g_ctx_body_ok.load() ? "" : " (no body)", g_ctx_ps.load(),
             g_ctx_ps.load() + g_ctx_pw.load(), cam_owned_by_game() ? "ZERO INPUT (late warp on)" : "input turn on", (unsigned long long)g_ctx_gated.load());
    return b;
}
std::string cam_status() {
    std::scoped_lock _{g_in_mtx};
    char b[320];
    if (g_cam.t <= 0.0) return "game values: none received (script engine off or the hook failed): fitted model in use";
    int seen = 0;
    for (bool k : g_cam_int_ok) seen += k ? 1 : 0;
    char cb[360];
    char lb[260];
    snprintf(lb, sizeof(lb), "\nstick: game trajectory %s (%llu between frames, %llu past the newest; signs %+.0f %+.0f / %+.0f %+.0f); lead %.1f ms",
             g_pad_track.load() ? "ON" : "off", (unsigned long long)g_track_n, (unsigned long long)g_track_pred_n, g_sgn_dy < 0 ? -1.0 : 1.0,
             g_sgn_dp < 0 ? -1.0 : 1.0, g_sgn_ly < 0 ? -1.0 : 1.0, g_sgn_lp < 0 ? -1.0 : 1.0, g_pad_lead_ms_used);
    snprintf(cb, sizeof(cb), "\nmouse frames from the game: %s (frame shift %+d; turn error by shift -1/0/+1: %.3f / %.3f / %.3f deg; signs x %+.0f y %+.0f; used %llu times)",
             g_cons_offx.size() >= 15 ? "exact base IN USE" : "not available (split by time)", g_cons_shift, g_cons_err[0], g_cons_err[1], g_cons_err[2],
             g_cons_sx, g_cons_sy, (unsigned long long)g_cons_used);
    snprintf(b, sizeof(b), "game values: %s, device %s, max speed %.1f / %.1f deg/s, accelerate %.2f s, decelerate %.2f s, speed now %.1f; stick curve %d of 65 steps seen (game raw / XInput %.3f); %llu frames",
             cam_fresh_locked(qpc_s()) ? (g_model_v.load() >= 3 ? "IN USE" : "received (model 3 not selected)") : "STALE (fitted model in use)",
             g_cam.mouse ? "mouse" : "controller", g_cam.yaw_max, g_cam.pitch_max, g_cam.acc_s, g_cam.dec_s, g_cam.yaw_speed, seen, g_cam_raw_ratio, (unsigned long long)g_cam_pushes);
    return std::string(b) + cb + lb;
}
void set_pad_curve(bool on) { g_pad_curve = on; }
void set_pad_ramp(bool on) { g_pad_ramp = on; }
void set_pad_cont(bool on) { g_pad_cont = on; }
void gen_log_add(uint32_t frame, int k, int mult, int path, double now, double shown, double t_sample, double base_x, double base_y, double xs,
                 double ys, double k_yaw, double yaw_deg, double pitch_deg, double real_yaw_deg, double in_interval) {
    std::scoped_lock _{g_in_mtx};
    if (g_mlog_until <= 0.0 || g_glog.size() >= 200000) return;
    g_glog.push_back({frame, k, mult, path, now, shown, t_sample, base_x, base_y, xs, ys, k_yaw, yaw_deg, pitch_deg, real_yaw_deg, in_interval});
}
bool pad_cont() { return g_pad_cont.load(); }
void timed_log_add(uint32_t frame, double now, double input_time, double shown, double tr, double base_x, double base_y, double xr, double yr,
                   double k_yaw, double k_pitch) {
    std::scoped_lock _{g_in_mtx};
    if (g_mlog_until <= 0.0 || g_tlog.size() >= 100000) return;
    g_tlog.push_back({frame, now, input_time, shown, tr, base_x, base_y, xr, yr, k_yaw, k_pitch});
}
void set_cal_keep(bool on) { g_cal_keep = on; }
bool cal_keep() { return g_cal_keep.load(); }
std::string cal_keep_status() { std::scoped_lock _{g_in_mtx}; return g_cal_file_status; }
bool pad_ramp() { return g_pad_ramp.load(); }
bool pad_curve() { return g_pad_curve.load(); }
std::string pad_curve_status() {
    std::scoped_lock _{g_in_mtx};
    std::string s;
    char b[160];
    for (int cls = 0; cls < kPadClasses; ++cls) {
        int learned = 0;
        for (int i = 0; i < kPadBins; ++i) learned += pad_bin_value_locked(cls, i) >= 0.0 ? 1 : 0;
        if (learned == 0) continue;
        snprintf(b, sizeof(b), "%s FoV ~%d: %d of %d steps learned; deg/s at 0.4 / 0.6 / 0.8 / 1.0: %.0f / %.0f / %.0f / %.0f; pitch x%.2f\n", cls >= 8 ? "first person" : "third person", (cls % 8) * 10, learned, kPadBins,
                 pad_rate_locked(cls, 0.4), pad_rate_locked(cls, 0.6), pad_rate_locked(cls, 0.8), pad_rate_locked(cls, 1.0), pad_pitch_ratio_locked(cls));
        s += b;
    }
    {
        int held[2]{};
        for (int pe = 0; pe < 2; ++pe) for (const auto& [bk, c] : g_cal_p[pe]) held[pe] += c.locked ? 1 : 0;
        snprintf(b, sizeof(b), "camera now: %s; sensitivity held for %d FoV groups in third person, %d in first\n", g_person ? "first person" : "third person", held[0], held[1]);
        s = b + s;
    }
    if (s.size() < 100) s += "stick: nothing learned yet for some view: hold the stick at a few steady positions (no warp from the stick until then)\n";
    snprintf(b, sizeof(b), "input timing offset: %+.2f ms%s\n", g_delta * 1000.0, qpc_s() - g_pad_seen_t > 20.0 ? "" : " (held: controller in use)");
    s += b;
    snprintf(b, sizeof(b), "ramp: %.0f ms up (%d measured), %.0f ms down (%d measured)\n", g_pad_t_up.load() * 1000.0, (int)g_pad_up_s.size(), g_pad_t_dn.load() * 1000.0, (int)g_pad_dn_s.size());
    s += b;
    return s;
}
void set_mouse_model(int v) {
    if (g_model_v.exchange(v) == v) return;
    std::scoped_lock _{g_in_mtx};
    g_piv_live.clear();
    g_pl_ok = false;
}
int mouse_model() { return g_model_v.load(); }
void start_mouse_log(double seconds, const std::string& file) {
    std::scoped_lock _{g_in_mtx};
    g_mlog.clear();
    g_tlog.clear();
    g_glog.clear();
    g_mlog_file = file;
    g_mlog_until = qpc_s() + seconds;
    g_mlog_status = "logging to " + file;
}
std::string mouse_log_status() {
    std::scoped_lock _{g_in_mtx};
    return g_mlog_status;
}
void reset_calibration() {
    std::scoped_lock _{g_in_mtx};
    // (2026-11-24) everything learned, not only the pivots: per-group fits and offsets, the global anchor
    g_cal_p[0].clear(); g_cal_p[1].clear();
    g_cal_save_t = 0.0;   // the kept file follows at the next frame
    g_pad_up_s.clear(); g_pad_dn_s.clear(); g_pad_t_up = 0.10; g_pad_t_dn = 0.05;
    for (auto& row : g_pad_f) for (auto& x : row) x = PadBin{};
    for (auto& d : g_pad_pr) d.clear();
    g_piv_live.clear();
    g_pl_ok = false;
    g_off_yaw.clear(); g_off_pitch.clear();
    g_anchor_valid = false;
    auto& p = g_probe;
    p.n = 0; p.sxx = p.sxy = p.syy = p.pxx = p.pxy = p.pyy = 0;
    memset(g_piv_ata, 0, sizeof(g_piv_ata)); memset(g_piv_atb, 0, sizeof(g_piv_atb)); g_piv_n = 0;
    g_piv_d.clear(); g_piv_s.clear(); g_piv_h.clear();
    for (auto& [b, c] : g_cal) { c.piv_d.clear(); c.piv_s.clear(); c.piv_h.clear(); c.piv_rejected = 0; }
}

static uint32_t g_constants_frame = 0;
static sl::Result hook_set_constants(const sl::Constants& c, const sl::FrameToken& frame, const sl::ViewportHandle& vp) {
    calibrate(c, (uint32_t)frame);
    g_constants_frame = (uint32_t)frame;
    {
        std::scoped_lock _{g_mtx};
        g_constants = c;
        g_have_constants = true;
        g_const_ring.emplace_back((uint32_t)frame, c);
        while (g_const_ring.size() > 12) g_const_ring.pop_front();
        if (g_trace_frames > 0) {
            char buf[1400];
            const auto& m = c.cameraViewToClip;
            const auto& pc = c.clipToPrevClip;
            snprintf(buf, sizeof(buf),
                "slSetConstants frame=%u vp=%u structVersion=%zu\n"
                "    jitterOffset=(%.4f, %.4f) mvecScale=(%.6f, %.6f) depthInverted=%s cameraMotionIncluded=%s motionVectors3D=%s\n"
                "    motionVectorsJittered=%s motionVectorsDilated=%s reset=%s ortho=%s mvInvalidValue=%g\n"
                "    near=%g far=%g fov=%g aspect=%g pos=(%.3f %.3f %.3f) fwd=(%.4f %.4f %.4f) up=(%.4f %.4f %.4f) right=(%.4f %.4f %.4f)\n"
                "    viewToClip rows [%.5f %.5f %.5f %.5f] [%.5f %.5f %.5f %.5f] [%.5f %.5f %.5f %.5f] [%.5f %.5f %.5f %.5f]\n"
                "    clipToPrevClip rows [%.5f %.5f %.5f %.5f] [%.5f %.5f %.5f %.5f] [%.5f %.5f %.5f %.5f] [%.5f %.5f %.5f %.5f]",
                (uint32_t)frame, (uint32_t)vp, c.structVersion,
                c.jitterOffset.x, c.jitterOffset.y, c.mvecScale.x, c.mvecScale.y, boolean_name(c.depthInverted),
                boolean_name(c.cameraMotionIncluded), boolean_name(c.motionVectors3D),
                boolean_name(c.motionVectorsJittered), boolean_name(c.motionVectorsDilated), boolean_name(c.reset),
                boolean_name(c.orthographicProjection), c.motionVectorsInvalidValue,
                c.cameraNear, c.cameraFar, c.cameraFOV, c.cameraAspectRatio,
                c.cameraPos.x, c.cameraPos.y, c.cameraPos.z, c.cameraFwd.x, c.cameraFwd.y, c.cameraFwd.z,
                c.cameraUp.x, c.cameraUp.y, c.cameraUp.z, c.cameraRight.x, c.cameraRight.y, c.cameraRight.z,
                m.row[0].x, m.row[0].y, m.row[0].z, m.row[0].w, m.row[1].x, m.row[1].y, m.row[1].z, m.row[1].w,
                m.row[2].x, m.row[2].y, m.row[2].z, m.row[2].w, m.row[3].x, m.row[3].y, m.row[3].z, m.row[3].w,
                pc.row[0].x, pc.row[0].y, pc.row[0].z, pc.row[0].w, pc.row[1].x, pc.row[1].y, pc.row[1].z, pc.row[1].w,
                pc.row[2].x, pc.row[2].y, pc.row[2].z, pc.row[2].w, pc.row[3].x, pc.row[3].y, pc.row[3].z, pc.row[3].w);
            trace_line(buf);
        }
    }
    return g_set_constants->get_original<std::remove_pointer_t<SetConstantsFn>>()(c, frame, vp);
}

static bool same_type(const sl::StructType& a, const sl::StructType& b) {
    return memcmp(&a, &b, sizeof(sl::StructType)) == 0;
}

static sl::Result hook_evaluate(sl::Feature feature, const sl::FrameToken& frame, const sl::BaseStructure** inputs, uint32_t n,
                                sl::CommandBuffer* cmd) {
    const bool upscaler = feature == sl::kFeatureDLSS || feature == sl::kFeatureDLSS_RR;
    uint32_t vp = 0;
    bool capture = false;
    {
        std::scoped_lock _{g_mtx};
        // inputs: viewport handle and possibly local tags
        for (uint32_t i = 0; i < n; ++i) {
            const auto* in = inputs[i];
            if (in == nullptr) continue;
            if (same_type(in->structType, sl::ViewportHandle::s_structType)) {
                vp = (uint32_t)*(const sl::ViewportHandle*)in;
            }
        }
        for (uint32_t i = 0; i < n; ++i) {
            const auto* in = inputs[i];
            if (in != nullptr && same_type(in->structType, sl::ResourceTag::s_structType)) {
                record_tags(vp, (const sl::ResourceTag*)in, 1, "evaluate-input", (uint32_t)frame);
            }
        }
        if (g_trace_frames > 0) {
            char buf[160];
            snprintf(buf, sizeof(buf), "slEvaluateFeature %s(%u) frame=%u vp=%u inputs=%u cmdlist=%p", feature_name(feature), feature,
                     (uint32_t)frame, vp, n, cmd);
            trace_line(buf);
        }
        if (upscaler && g_cap == Cap::Armed && cmd != nullptr) {
            capture = true;
            auto cl = (ID3D12GraphicsCommandList*)cmd;
            for (auto& [key, tag] : g_tags) {
                if (key.first != vp) continue;
                copy_now(cl, tag, std::string("before_") + feature_name(feature) + "_" + buffer_label(tag.type));
            }
        }
    }

    const auto result = g_evaluate->get_original<std::remove_pointer_t<EvaluateFn>>()(feature, frame, inputs, n, cmd);

    if (capture) {
        std::scoped_lock _{g_mtx};
        auto cl = (ID3D12GraphicsCommandList*)cmd;
        auto it = g_tags.find({vp, sl::kBufferTypeScalingOutputColor});
        if (it != g_tags.end()) {
            copy_now(cl, it->second, std::string("after_") + feature_name(feature) + "_ScalingOutputColor");
        }
        g_cap = Cap::Waiting;
        g_cap_wait = 4;
    }
    return result;
}

// The game keeps tagging HUD-less colour / UI colour+alpha / depth / motion vectors (valid until present,
// in the tagged state) as long as it believes Frame Generation is on. Forcing the mode to off here makes
// DLSS-G pass frames straight through, so we get those inputs without any generated frames.
static sl::Result hook_dlssg_set_options(const sl::ViewportHandle& vp, const sl::DLSSGOptions& options) {
    auto& o = const_cast<sl::DLSSGOptions&>(options);
    const auto requested = o.mode;
    {
        std::scoped_lock _{g_mtx};
        g_game_fg_mode = (uint32_t)requested;
        g_game_fg_flags = (uint32_t)o.flags;
        if (g_trace_frames > 0) {
            char buf[128];
            snprintf(buf, sizeof(buf), "slDLSSGSetOptions vp=%u mode=%u frames=%u (forced off: %d)", (uint32_t)vp, (uint32_t)requested,
                     o.numFramesToGenerate, (int)g_force_fg_off);
            trace_line(buf);
        }
    }
    const auto flags_asked = o.flags;
    if (g_force_fg_off) {
        o.mode = sl::DLSSGMode::eOff;
        if (g_fg_release && yoidgen_present::fg_release_ok()) o.flags = (sl::DLSSGFlags)((uint32_t)o.flags & ~(uint32_t)sl::DLSSGFlags::eRetainResourcesWhenOff);
    }
    const auto r = g_dlssg_set_options->get_original<std::remove_pointer_t<DLSSGSetOptionsFn>>()(vp, options);
    o.mode = requested;
    o.flags = flags_asked;
    return r;
}

// ------------------------------------------------------------------------------------------------ Reflex

using ReflexSetOptionsFn = sl::Result (*)(const sl::ReflexOptions&);
using ReflexSleepFn = sl::Result (*)(const sl::FrameToken&);
// Reflex's functions: on some launches sl.reflex.dll loads where the usual hook cannot be placed ("IP relative
// instruction out of range"; then there was no limiter in Reflex's sleep and no control of Reflex's mode). Try the
// usual hook first, MinHook second.
struct EitherHook {
    std::unique_ptr<FunctionHook> a;
    std::unique_ptr<FunctionHookMinHook> b;
    template <typename T> T* get_original() const { return a ? a->get_original<T>() : b->get_original<T>(); }
    explicit operator bool() const { return a != nullptr || b != nullptr; }
    bool create(void* fn, void* dst) {
        a = std::make_unique<FunctionHook>((uintptr_t)fn, (uintptr_t)dst);
        if (a->create()) return true;
        a.reset();
        b = std::make_unique<FunctionHookMinHook>((uintptr_t)fn, (uintptr_t)dst);
        if (b->is_valid() && b->create()) return true;
        b.reset();
        return false;
    }
};
static EitherHook g_reflex_set_options, g_reflex_sleep;
static std::mutex g_reflex_mtx;
static sl::ReflexOptions g_reflex_game{};
static ReflexInfo g_reflex{};
static int g_reflex_mode_ovr = -1, g_reflex_limit_ovr = -1;
static double g_sleep_window_t = 0.0, g_sleep_window_max = 0.0;

static sl::ReflexOptions reflex_effective_locked() {
    sl::ReflexOptions o = g_reflex_game;
    if (g_reflex_mode_ovr >= 0) o.mode = (sl::ReflexMode)g_reflex_mode_ovr;
    if (g_reflex_limit_ovr >= 0) o.frameLimitUs = (uint32_t)g_reflex_limit_ovr;
    return o;
}

static sl::Result hook_reflex_set_options(const sl::ReflexOptions& options) {
    sl::ReflexOptions o;
    {
        std::scoped_lock _{g_reflex_mtx};
        g_reflex_game = options;
        g_reflex.have_options = true;
        g_reflex.mode = (uint32_t)options.mode;
        g_reflex.frame_limit_us = options.frameLimitUs;
        g_reflex.markers_optimize = options.useMarkersToOptimize;
        ++g_reflex.set_calls;
        o = reflex_effective_locked();
    }
    spdlog::info("[YoidgenSL] slReflexSetOptions mode {} frameLimitUs {} useMarkersToOptimize {}", (uint32_t)options.mode, options.frameLimitUs,
                 options.useMarkersToOptimize);
    return g_reflex_set_options.get_original<std::remove_pointer_t<ReflexSetOptionsFn>>()(o);
}

static std::atomic<double> g_limit_interval{0.0};
static double g_limit_next = 0.0;   // game thread only
static std::atomic<double> g_limit_shift{0.0};   // pending move of the schedule (s, + = later), applied at the next frame start
static HANDLE g_limit_timer = nullptr;
// Following the present beat: the present thread says when frames should start (a beat minus the lead a frame needs),
// and the limiter starts each frame on that grid instead of on a schedule of its own.
static std::atomic<double> g_limit_phase{0.0}, g_limit_phase_t{0.0};
static double g_limit_last_slot = 0.0;   // game thread only
static LimiterInfo g_limiter{};

static void precise_wait(double target) {
    if (g_limit_timer == nullptr) {
        g_limit_timer = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* high resolution */, TIMER_ALL_ACCESS);
        if (g_limit_timer == nullptr) g_limit_timer = CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS);
    }
    for (;;) {
        const double rem = target - qpc_s();
        if (rem <= 0.0) return;
        if (rem > 0.0015 && g_limit_timer != nullptr) {
            LARGE_INTEGER due{};
            due.QuadPart = -(LONGLONG)((rem - 0.001) * 1e7);
            if (SetWaitableTimer(g_limit_timer, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(g_limit_timer, 100);
            else Sleep(0);
        } else {
            YieldProcessor();
        }
    }
}

// The game's frame starts here: hold it until its slot.
static void limiter_wait() {
    const double iv = g_limit_interval.load();
    const double t0 = qpc_s();
    if (iv <= 0.0) {
        g_limit_next = 0.0;
        return;
    }
    if (g_limit_next > 0.0) g_limit_next += g_limit_shift.exchange(0.0);
    double slot = g_limit_next;
    bool restart = slot <= 0.0 || t0 - slot > iv;   // first frame, or more than a frame behind: new schedule
    const double ph = g_limit_phase.load();
    if (ph > 0.0 && t0 - g_limit_phase_t.load() < 0.25) {
        // the first start time on the beat's grid that is not already (well) past; never the same one twice
        slot = ph + std::ceil((t0 - ph) / iv - 0.25) * iv;
        if (g_limit_last_slot > 0.0 && slot < g_limit_last_slot + 0.5 * iv) slot += iv;
        restart = false;
    } else if (restart) slot = t0;
    g_limit_last_slot = slot;
    const bool slow = !restart && t0 > slot + 0.0002;
    if (slot > t0) precise_wait(slot);
    const double t1 = qpc_s();
    g_limit_next = slot + iv;
    std::scoped_lock _{g_reflex_mtx};
    const uint64_t n = ++g_limiter.frames;
    g_limiter.interval_ms = iv * 1000.0;
    g_limiter.wait_ms = n == 1 ? (t1 - t0) * 1000.0 : g_limiter.wait_ms * 0.98 + (t1 - t0) * 1000.0 * 0.02;
    g_limiter.slow_pct = g_limiter.slow_pct * 0.98 + (slow || restart ? 100.0 * 0.02 : 0.0);
    if (slot > t0) g_limiter.start_err_ms = g_limiter.start_err_ms * 0.98 + std::abs(t1 - slot) * 1000.0 * 0.02;
}

void set_frame_limit(double interval_s) { g_limit_interval = interval_s; }
void set_limiter_phase(double start_time_s) {
    g_limit_phase = start_time_s;
    g_limit_phase_t = start_time_s > 0.0 ? qpc_s() : 0.0;
}

void shift_frame_limit(double dt_s) {
    double old = g_limit_shift.load();
    while (!g_limit_shift.compare_exchange_weak(old, old + dt_s)) {
    }
}

// The limiter normally runs inside the game's Reflex sleep call. On some launches that function cannot be hooked
// (sl.reflex.dll loads at an address the hook cannot reach: "IP relative instruction out of range"); then the caller's
// own frame-start callback runs the limiter instead, so the cap holds on every launch.
bool reflex_sleep_hooked() { return bool(g_reflex_sleep); }
void limiter_frame_start() {
    if (!g_reflex_sleep) limiter_wait();
}

// ---- GPU utilization (port_dyn_cap6_edit.py): NvAPI_GPU_GetDynamicPstatesInfoEx, utilization[0] = graphics engine
static std::mutex g_gu_mtx;
static std::deque<std::pair<double, double>> g_gu;   // (qpc s, %), the last 10 s
static std::atomic<bool> g_gu_started{false};
static std::string g_gu_status = "not started";
static void gu_fail(const char* why) {
    std::scoped_lock _{g_gu_mtx};
    g_gu_status = why;
    spdlog::warn("[YoidgenSL] GPU utilization: {}", why);
}
static void gu_run() {
    HMODULE n = GetModuleHandleW(L"nvapi64.dll");
    if (n == nullptr) n = LoadLibraryW(L"nvapi64.dll");
    using QI = void* (*)(uint32_t);
    auto qi = n ? (QI)GetProcAddress(n, "nvapi_QueryInterface") : nullptr;
    if (qi == nullptr) return gu_fail("nvapi64.dll not found");
    using InitFn = int (*)();
    using EnumFn = int (*)(void**, uint32_t*);
    using DynFn = int (*)(void*, void*);
    auto init = (InitFn)qi(0x0150E828u);
    auto en = (EnumFn)qi(0xE5AC921Fu);
    auto dyn = (DynFn)qi(0x60DED2EDu);
    if (init == nullptr || en == nullptr || dyn == nullptr) return gu_fail("NVAPI functions not found");
    if (init() != 0) return gu_fail("NvAPI_Initialize failed");
    void* gpus[64]{};
    uint32_t cnt = 0;
    if (en(gpus, &cnt) != 0 || cnt == 0) return gu_fail("no NVIDIA GPU");
    struct Dyn {
        uint32_t version, flags;
        struct { uint32_t present, pct; } u[8];
    };
    for (;;) {
        double best = -1.0;
        for (uint32_t i = 0; i < cnt && i < 64; ++i) {
            Dyn d{};
            d.version = uint32_t(sizeof(Dyn)) | (1u << 16);
            if (dyn(gpus[i], &d) == 0 && (d.u[0].present & 1u) != 0) best = (std::max)(best, double(d.u[0].pct));
        }
        if (best >= 0.0) {
            const double t = qpc_s();
            std::scoped_lock _{g_gu_mtx};
            g_gu.emplace_back(t, best);
            while (!g_gu.empty() && t - g_gu.front().first > 10.0) g_gu.pop_front();
            char b[96];
            snprintf(b, sizeof(b), "GPU %.0f %% (%u NVIDIA GPU%s)", best, cnt, cnt == 1 ? "" : "s, the busiest");
            g_gu_status = b;
        }
        Sleep(100);
    }
}
void gpu_util_start() {
    if (g_gu_started.exchange(true)) return;
    std::thread(gu_run).detach();
}
bool gpu_util_avg(double from_t, double& pct, double& span_s) {
    std::scoped_lock _{g_gu_mtx};
    double sum = 0.0, t0 = 0.0, t1 = 0.0;
    int n = 0;
    for (const auto& [t, p] : g_gu) {
        if (t < from_t) continue;
        if (n == 0) t0 = t;
        t1 = t;
        sum += p;
        ++n;
    }
    if (n == 0) { pct = -1.0; span_s = 0.0; return false; }
    pct = sum / n;
    span_s = t1 - t0 + 0.1;
    return true;
}
std::string gpu_util_status() {
    std::scoped_lock _{g_gu_mtx};
    return g_gu_status;
}
LimiterInfo limiter_info() {
    std::scoped_lock _{g_reflex_mtx};
    auto r = g_limiter;
    r.interval_ms = g_limit_interval.load() * 1000.0;
    return r;
}

static sl::Result hook_reflex_sleep(const sl::FrameToken& frame) {
    limiter_wait();
    const double t0 = qpc_s();
    const auto r = g_reflex_sleep.get_original<std::remove_pointer_t<ReflexSleepFn>>()(frame);
    const double t1 = qpc_s();
    const double ms = (t1 - t0) * 1000.0;
    std::scoped_lock _{g_reflex_mtx};
    const uint64_t n = ++g_reflex.sleeps;
    g_reflex.sleep_ms = n == 1 ? ms : g_reflex.sleep_ms * 0.95 + ms * 0.05;
    if (ms > g_sleep_window_max) g_sleep_window_max = ms;
    if (t1 - g_sleep_window_t > 1.0) {
        g_reflex.sleep_max_ms = g_sleep_window_max;
        g_sleep_window_max = 0.0;
        g_sleep_window_t = t1;
    }
    return r;
}

ReflexInfo reflex_info() {
    std::scoped_lock _{g_reflex_mtx};
    auto r = g_reflex;
    r.hooked_options = bool(g_reflex_set_options);
    r.hooked_sleep = bool(g_reflex_sleep);
    return r;
}

void set_reflex_override(int mode, int frame_limit_us) {
    sl::ReflexOptions o;
    {
        std::scoped_lock _{g_reflex_mtx};
        if (mode == g_reflex_mode_ovr && frame_limit_us == g_reflex_limit_ovr) return;
        g_reflex_mode_ovr = mode;
        g_reflex_limit_ovr = frame_limit_us;
        if (!g_reflex_set_options) return;
        // options not seen yet: switching Reflex off needs nothing from them (defaults: off, no frame cap)
        if (!g_reflex.have_options && mode != 0) return;
        o = reflex_effective_locked();
    }
    const auto r = g_reflex_set_options.get_original<std::remove_pointer_t<ReflexSetOptionsFn>>()(o);
    spdlog::info("[YoidgenSL] Reflex override: mode {} frameLimitUs {} -> result {}", (uint32_t)o.mode, o.frameLimitUs, (int)r);
}

static void install_reflex_hooks() {
    HMODULE rx = GetModuleHandleW(L"sl.reflex.dll");
    if (rx == nullptr) {
        spdlog::info("[YoidgenSL] sl.reflex.dll not loaded");
        return;
    }
    using GetPluginFunctionFn = void* (*)(const char*);
    auto gpf = (GetPluginFunctionFn)GetProcAddress(rx, "slGetPluginFunction");
    auto find = [&](const char* name) -> void* {
        void* fn = (void*)GetProcAddress(rx, name);
        if (fn == nullptr && gpf != nullptr) fn = gpf(name);
        return fn;
    };
    if (void* fn = find("slReflexSetOptions")) {
        g_reflex_set_options.create(fn, (void*)&hook_reflex_set_options);
    }
    if (void* fn = find("slReflexSleep")) {
        g_reflex_sleep.create(fn, (void*)&hook_reflex_sleep);
    }
    spdlog::info("[YoidgenSL] slReflexSetOptions {}, slReflexSleep {}",
                 g_reflex_set_options ? (g_reflex_set_options.b ? "hooked (MinHook)" : "hooked") : "NOT hooked",
                 g_reflex_sleep ? (g_reflex_sleep.b ? "hooked (MinHook)" : "hooked") : "NOT hooked");
}

// ------------------------------------------------------------------------------------------------ install

// ---- flip spy (2026-11-27, see port_flip_spy_edit.py): what DLSS-G passes to the driver's flip metering
using NvApiFn4 = int (*)(void*, void*, void*, void*);
static std::unique_ptr<FunctionHook> g_flip_cfg_hook, g_reflex_sync_hook;
static std::mutex g_spy_mtx;
static std::vector<std::string> g_spy_lines;
static uint64_t g_spy_n[2]{};
static double g_spy_first_t[2]{}, g_spy_last_t[2]{};
static bool spy_read(const void* p, uint8_t* out, size_t n) {
    __try {
        memcpy(out, p, n);
        return true;
    } __except (1) {
        return false;
    }
}
static std::string spy_module(const void* p) {
    HMODULE m = nullptr;
    if (p == nullptr || !GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR)p, &m) || m == nullptr)
        return "-";
    wchar_t w[MAX_PATH]{};
    GetModuleFileNameW(m, w, MAX_PATH);
    const std::string name = std::filesystem::path(w).filename().string();
    char b[64];
    snprintf(b, sizeof(b), "+0x%llx", (unsigned long long)((uintptr_t)p - (uintptr_t)m));
    return name + b;
}
static double g_spy_prev_t[2]{};
static void* g_spy_last_queue = nullptr;          // the queue DLSS-G passes to SetFlipConfig
static std::atomic<bool> g_meter_active{false};
static uint64_t g_meter_swallowed = 0, g_meter_calls = 0, g_meter_fail = 0;
static int g_meter_last_ret = 0;
static uint32_t g_meter_last_batch = 0;
static void* g_spy_caller[2]{};
static void spy_log(int which, void* a, void* b, void* c, void* d, int ret) {
    const double t = qpc_s();
    std::scoped_lock _{g_spy_mtx};
    const uint64_t n = ++g_spy_n[which];
    if (n == 1) g_spy_first_t[which] = t;
    g_spy_last_t[which] = t;
    const double since = g_spy_prev_t[which] > 0.0 ? (t - g_spy_prev_t[which]) * 1000.0 : 0.0;
    g_spy_prev_t[which] = t;
    if (n > 24 && n % 600 != 0) return;
    std::string s = std::string(which == 0 ? "SetFlipConfig" : "SetReflexSync") + " #" + std::to_string(n);
    char b2[160];
    snprintf(b2, sizeof(b2), " t %.4f (+%.3f ms) ret %d args %p %p %p %p", t, since, ret, a, b, c, d);
    s += b2;
    {
        void* vt = nullptr;
        if (a != nullptr && (uintptr_t)a > 0x10000) spy_read(a, (uint8_t*)&vt, sizeof(vt));
        s += " | caller " + spy_module(g_spy_caller[which]) + " | a in " + spy_module(a) + ", a's vtable in " + spy_module(vt) + ", c in " + spy_module(c) +
             ", d in " + spy_module(d);
    }
    for (int k = 0; k < 4; ++k) {
        void* p = k == 0 ? a : k == 1 ? b : k == 2 ? c : d;
        uint8_t raw[64];
        if (p == nullptr || (uintptr_t)p < 0x10000 || !spy_read(p, raw, sizeof(raw))) continue;
        s += k == 0 ? " | *a:" : k == 1 ? " | *b:" : k == 2 ? " | *c:" : " | *d:";
        for (int i = 0; i < 64; i += 4) {
            uint32_t v = 0;
            memcpy(&v, raw + i, 4);
            snprintf(b2, sizeof(b2), " %08x", v);
            s += b2;
        }
    }
    spdlog::info("[YoidgenSL] flip spy: {}", s);
    if (g_spy_lines.size() < 60) g_spy_lines.push_back(s);
}
static int hook_set_flip_config(void* a, void* b, void* c, void* d) {
    g_spy_caller[0] = _ReturnAddress();
    { std::scoped_lock _{g_spy_mtx}; if (a != nullptr) g_spy_last_queue = a; }
    if (g_meter_active.load()) {   // ours is in charge: DLSS-G's (generation forced off) would reset the batch
        std::scoped_lock _{g_spy_mtx};
        ++g_meter_swallowed;
        return 0;
    }
    const int r = g_flip_cfg_hook->get_original<std::remove_pointer_t<NvApiFn4>>()(a, b, c, d);
    spy_log(0, a, b, c, d, r);
    return r;
}
static int hook_set_reflex_sync(void* a, void* b, void* c, void* d) {
    g_spy_caller[1] = _ReturnAddress();
    const int r = g_reflex_sync_hook->get_original<std::remove_pointer_t<NvApiFn4>>()(a, b, c, d);
    spy_log(1, a, b, c, d, r);
    return r;
}
static std::string g_spy_install = "not installed";
static void install_flip_spy() {
    HMODULE n = GetModuleHandleW(L"nvapi64.dll");
    if (n == nullptr) n = LoadLibraryW(L"nvapi64.dll");
    using QI = void* (*)(uint32_t);
    auto qi = n ? (QI)GetProcAddress(n, "nvapi_QueryInterface") : nullptr;
    if (qi == nullptr) { g_spy_install = "nvapi64.dll / nvapi_QueryInterface not found"; return; }
    std::string s;
    auto one = [&](uint32_t id, const char* name, void* dest, std::unique_ptr<FunctionHook>& out) {
        void* fn = qi(id);
        if (fn == nullptr) { s += std::string(name) + ": not in this driver; "; return; }
        out = std::make_unique<FunctionHook>((uintptr_t)fn, (uintptr_t)dest);
        if (!out->create()) { out.reset(); s += std::string(name) + ": hook failed; "; return; }
        s += std::string(name) + ": hooked; ";
    };
    one(0xf3148c42u, "NvAPI_D3D12_SetFlipConfig", (void*)&hook_set_flip_config, g_flip_cfg_hook);
    one(0xb9f6faffu, "NvAPI_D3D_SetReflexSync", (void*)&hook_set_reflex_sync, g_reflex_sync_hook);
    g_spy_install = s;
    spdlog::info("[YoidgenSL] flip spy: {}", s);
}
void flip_meter_counts(uint64_t& calls, uint64_t& failed) { std::scoped_lock _{g_spy_mtx}; calls = g_meter_calls; failed = g_meter_fail; }
bool flip_meter_working() { std::scoped_lock _{g_spy_mtx}; return g_meter_calls > 0 && g_meter_last_ret == 0; }
int flip_config(void* queue, uint32_t frames_per_batch) {
    if (!g_flip_cfg_hook) return -999;
    void* q = queue;
    {
        std::scoped_lock _{g_spy_mtx};
        if (g_spy_last_queue != nullptr) q = g_spy_last_queue;
    }
    if (q == nullptr) return -998;
    struct Params { uint32_t version, frames_per_batch, flag, pad[3]; } p{0x00010018u, frames_per_batch, 0u, {0u, 0u, 0u}};
    static_assert(sizeof(Params) == 24);
    const int r = g_flip_cfg_hook->get_original<std::remove_pointer_t<NvApiFn4>>()(q, nullptr, &p, nullptr);
    std::scoped_lock _{g_spy_mtx};
    ++g_meter_calls;
    if (r != 0) ++g_meter_fail;
    g_meter_last_ret = r;
    g_meter_last_batch = frames_per_batch;
    return r;
}
void set_pad_lead(float frames) { g_pad_lead = frames; }
void set_pad_track(bool on) { g_pad_track = on; }
bool pad_track() { return g_pad_track.load(); }
float pad_lead() { return g_pad_lead.load(); }
void set_flip_meter_active(bool on) {
    if (g_meter_active.exchange(on) == on) return;
    if (!on) flip_config(nullptr, 0);   // metering off again (DLSS-G sets its own on its next call)
}
std::string flip_spy_status() {
    std::scoped_lock _{g_spy_mtx};
    std::string s = g_spy_install + "\n";
    {
        char mb[220];
        snprintf(mb, sizeof(mb), "ours: %llu SetFlipConfig calls (last: batch %u, status %d; %llu failed); DLSS-G's swallowed: %llu; queue %p\n",
                 (unsigned long long)g_meter_calls, g_meter_last_batch, g_meter_last_ret, (unsigned long long)g_meter_fail,
                 (unsigned long long)g_meter_swallowed, g_spy_last_queue);
        s += mb;
    }
    char b[200];
    for (int w = 0; w < 2; ++w) {
        const double span = g_spy_last_t[w] - g_spy_first_t[w];
        snprintf(b, sizeof(b), "%s: %llu calls%s\n", w == 0 ? "SetFlipConfig" : "SetReflexSync", (unsigned long long)g_spy_n[w],
                 g_spy_n[w] > 1 && span > 0.0 ? (" (" + std::to_string(int(double(g_spy_n[w] - 1) / span + 0.5)) + " per second)").c_str() : "");
        s += b;
    }
    for (size_t i = 0; i < g_spy_lines.size() && i < 8; ++i) s += g_spy_lines[i].substr(0, 400) + "\n";
    return s;
}

void install() {
    if (g_installed) return;
    HMODULE m = GetModuleHandleW(L"sl.interposer.dll");
    if (m == nullptr) {
        g_status = "sl.interposer.dll not loaded";
        return;
    }
    auto hook = [&](const char* name, void* dest, std::unique_ptr<FunctionHook>& out) {
        auto fn = GetProcAddress(m, name);
        if (fn == nullptr) {
            spdlog::warn("[YoidgenSL] {} not exported", name);
            return false;
        }
        out = std::make_unique<FunctionHook>((uintptr_t)fn, (uintptr_t)dest);
        if (!out->create()) {
            spdlog::error("[YoidgenSL] failed to hook {}", name);
            out.reset();
            return false;
        }
        spdlog::info("[YoidgenSL] hooked {}", name);
        return true;
    };
    int ok = 0;
    ok += hook("slSetTagForFrame", (void*)&hook_set_tag_for_frame, g_set_tag_for_frame);
    ok += hook("slSetTag", (void*)&hook_set_tag, g_set_tag);
    ok += hook("slSetConstants", (void*)&hook_set_constants, g_set_constants);
    ok += hook("slEvaluateFeature", (void*)&hook_evaluate, g_evaluate);
    std::string fg = "DLSS-G options: ";
    if (HMODULE g = GetModuleHandleW(L"sl.dlss_g.dll")) {
        // The plugin does not export it; the interposer gets it from the plugin's slGetPluginFunction
        // (and slGetFeatureFunction hands that same pointer to the game), so ask the plugin directly.
        void* fn = (void*)GetProcAddress(g, "slDLSSGSetOptions");
        if (fn == nullptr) {
            using GetPluginFunctionFn = void* (*)(const char*);
            if (auto gpf = (GetPluginFunctionFn)GetProcAddress(g, "slGetPluginFunction")) {
                fn = gpf("slDLSSGSetOptions");
            }
        }
        if (fn != nullptr) {
            g_dlssg_set_options = std::make_unique<FunctionHook>((uintptr_t)fn, (uintptr_t)&hook_dlssg_set_options);
            if (g_dlssg_set_options->create()) {
                fg += "hooked";
                spdlog::info("[YoidgenSL] hooked slDLSSGSetOptions");
            } else {
                g_dlssg_set_options.reset();
                fg += "hook failed";
            }
        } else {
            fg += "not found in sl.dlss_g.dll";
        }
    } else {
        fg += "sl.dlss_g.dll not loaded";
    }
    install_input_probe();
    install_reflex_hooks();
    install_flip_spy();
    g_installed = true;
    g_status = "hooked " + std::to_string(ok) + "/4 Streamline functions; " + fg;
}

bool installed() { return g_installed; }
std::string status() { return g_status; }

void request_trace(int frames, const std::string& file) {
    std::scoped_lock _{g_mtx};
    g_trace.str("");
    g_trace.clear();
    g_trace_frames = frames;
    g_trace_file = file;
}

void request_capture(const std::string& dir) {
    std::scoped_lock _{g_mtx};
    if (g_cap != Cap::Idle) return;
    for (auto& c : g_copies) {
        if (c.ours) c.ours->Release();
    }
    g_copies.clear();
    g_cap_dir = dir;
    g_cap_result.clear();
    g_cap = Cap::Armed;
}

bool get_frame_inputs(FrameInputs& o) {
    std::scoped_lock _{g_mtx};
    auto get = [&](uint32_t type, ID3D12Resource*& r, uint32_t& st) {
        for (auto& [k, t] : g_tags) {
            if (k.second == type && t.native != nullptr) {
                r = t.native;
                st = t.state;
                return true;
            }
        }
        return false;
    };
    o = FrameInputs{};
    const bool ok = get(sl::kBufferTypeHUDLessColor, o.hudless, o.hudless_state) && get(sl::kBufferTypeDepth, o.depth, o.depth_state) &&
                    get(sl::kBufferTypeMotionVectors, o.mv, o.mv_state);
    get(sl::kBufferTypeUIColorAndAlpha, o.ui, o.ui_state);
    {
        // optional buffers (albedo: path tracing only): only when tagged for the same frame as the HUD-less colour, or
        // (global tags) within the last present - never a stale tag whose resource the game may have freed
        uint32_t hfr = UINT32_MAX;
        for (auto& [k, t] : g_tags) {
            if (k.second == sl::kBufferTypeHUDLessColor && t.native != nullptr) { hfr = t.frame; break; }
        }
        auto fresh = [&](uint32_t type, ID3D12Resource*& r, uint32_t& st) {
            for (auto& [k, t] : g_tags) {
                if (k.second != type || t.native == nullptr) continue;
                const bool same_frame = hfr != UINT32_MAX && t.frame == hfr;
                const bool recent = g_present_no - t.present <= 1;
                if (same_frame || (t.frame == UINT32_MAX && recent)) { r = t.native; st = t.state; }
                return;
            }
        };
        fresh(sl::kBufferTypeAlbedo, o.albedo, o.albedo_state);
        fresh(sl::kBufferTypeSpecularAlbedo, o.spec_albedo, o.spec_albedo_state);
    }
    if (g_have_constants) {
        // the constants of the frame whose HUD-less colour is tagged (the newest may already be the next frame's)
        const sl::Constants* cp = &g_constants;
        uint32_t cf = g_constants_frame;
        uint32_t hf = UINT32_MAX;
        for (auto& [k, t] : g_tags) {
            if (k.second == sl::kBufferTypeHUDLessColor && t.native != nullptr) { hf = t.frame; break; }
        }
        if (hf != UINT32_MAX && hf != g_constants_frame) {
            bool found = false;
            if (g_pair_constants) {
                for (auto it = g_const_ring.rbegin(); it != g_const_ring.rend(); ++it) {
                    if (it->first == hf) { cp = &it->second; cf = hf; found = true; break; }
                }
            }
            if (hf != g_pair_last) {
                ++(hf < g_constants_frame ? g_pair.ahead : g_pair.behind);
                if (g_pair_constants && !found) ++g_pair.missing;
            }
        }
        const uint32_t counted = hf != UINT32_MAX ? hf : g_constants_frame;
        if (counted != g_pair_last) { ++g_pair.frames; g_pair_last = counted; }
        const auto& c = *cp;
        o.jitter[0] = c.jitterOffset.x; o.jitter[1] = c.jitterOffset.y;
        o.mv_scale[0] = c.mvecScale.x; o.mv_scale[1] = c.mvecScale.y;
        for (int r = 0; r < 4; ++r) {
            const float* a = &c.cameraViewToClip.row[r].x;
            const float* b = &c.clipToPrevClip.row[r].x;
            for (int k = 0; k < 4; ++k) { o.view_to_clip[r * 4 + k] = a[k]; o.clip_to_prev_clip[r * 4 + k] = b[k]; }
        }
        o.cam_pos[0] = c.cameraPos.x; o.cam_pos[1] = c.cameraPos.y; o.cam_pos[2] = c.cameraPos.z;
        o.cam_fwd[0] = c.cameraFwd.x; o.cam_fwd[1] = c.cameraFwd.y; o.cam_fwd[2] = c.cameraFwd.z;
        o.cam_up[0] = c.cameraUp.x; o.cam_up[1] = c.cameraUp.y; o.cam_up[2] = c.cameraUp.z;
        o.cam_right[0] = c.cameraRight.x; o.cam_right[1] = c.cameraRight.y; o.cam_right[2] = c.cameraRight.z;
        o.cam_near = c.cameraNear; o.cam_far = c.cameraFar; o.cam_fov = c.cameraFOV;
        o.depth_inverted = c.depthInverted == sl::Boolean::eTrue;
        o.frame = cf;
        std::scoped_lock __{g_in_mtx};
        if (auto it = g_sim_start.find(cf); it != g_sim_start.end()) o.input_time = it->second;
        if (auto it = g_token_ptr.find(cf); it != g_token_ptr.end()) o.frame_token = it->second;
        o.camera_motion_included = c.cameraMotionIncluded == sl::Boolean::eTrue;
        o.reset = c.reset == sl::Boolean::eTrue;   // the game says: history invalid (camera cut, teleport)
    }
    return ok && g_have_constants;
}

void set_pair_constants(bool on) {
    std::scoped_lock _{g_mtx};
    g_pair_constants = on;
}
PairStats pair_stats() {
    std::scoped_lock _{g_mtx};
    return g_pair;
}

void set_force_fg_off(bool v) { g_force_fg_off = v; }
bool force_fg_off() { return g_force_fg_off; }
uint32_t game_fg_mode() { return g_game_fg_mode; }
uint32_t game_fg_flags() { return g_game_fg_flags; }
void set_fg_release(bool v) { g_fg_release = v; }
bool fg_release() { return g_fg_release; }

void request_present_capture(const std::string& dir) {
    std::scoped_lock _{g_mtx};
    g_present_cap_dir = dir;
}

std::string last_capture_result() {
    std::scoped_lock _{g_mtx};
    return g_cap_result;
}

// ------------------------------------------------------------------------------------------------ readback

static bool write_dds(const std::string& path, DXGI_FORMAT fmt, uint32_t w, uint32_t h, uint32_t row_bytes, const uint8_t* data,
                      uint32_t src_pitch) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t magic = 0x20534444;
    uint32_t hdr[31]{};
    hdr[0] = 124;
    hdr[1] = 0x1 | 0x2 | 0x4 | 0x1000 | 0x8;
    hdr[2] = h;
    hdr[3] = w;
    hdr[4] = row_bytes;
    hdr[6] = 1;
    hdr[18] = 32;
    hdr[19] = 0x4;
    hdr[20] = 0x30315844;
    hdr[26] = 0x1000;
    uint32_t dx10[5]{(uint32_t)fmt, 3, 0, 1, 0};
    f.write((const char*)&magic, 4);
    f.write((const char*)hdr, sizeof(hdr));
    f.write((const char*)dx10, sizeof(dx10));
    for (uint32_t y = 0; y < h; ++y) f.write((const char*)(data + size_t(y) * src_pitch), row_bytes);
    return true;
}

static DXGI_FORMAT typed(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R32_TYPELESS: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R32G8X24_TYPELESS: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R16G16_TYPELESS: return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R32G32_TYPELESS: return DXGI_FORMAT_R32G32_FLOAT;
    default: return f;
    }
}

static bool readback(ID3D12Resource* res, const std::string& path, std::string& note, uint32_t state = D3D12_RESOURCE_STATE_COPY_DEST) {
    auto& hook = g_framework->get_d3d12_hook();
    auto device = hook->get_device();
    auto queue = hook->get_command_queue();
    if (!device || !queue || !res) {
        note = "no device/queue/resource";
        return false;
    }
    const auto desc = res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    UINT rows = 0;
    UINT64 row_size = 0, total = 0;
    device->GetCopyableFootprints(&desc, 0, 1, 0, &fp, &rows, &row_size, &total);
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = total;
    bd.Height = 1;
    bd.DepthOrArraySize = 1;
    bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* rb = nullptr;
    if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)))) {
        note = "readback buffer failed";
        return false;
    }
    ID3D12CommandAllocator* alloc = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Fence* fence = nullptr;
    bool ok = SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) &&
              SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, IID_PPV_ARGS(&cl))) &&
              SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
    if (ok) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = res;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = (D3D12_RESOURCE_STATES)state;   // our own copy (COPY_DEST) or a tagged resource (its tagged state)
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        const bool need_barrier = b.Transition.StateBefore != D3D12_RESOURCE_STATE_COPY_SOURCE;
        if (need_barrier) cl->ResourceBarrier(1, &b);
        D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
        dst.pResource = rb;
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = fp;
        src.pResource = res;
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.SubresourceIndex = 0;
        cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        if (need_barrier) cl->ResourceBarrier(1, &b);
        cl->Close();
        ID3D12CommandList* lists[] = {cl};
        queue->ExecuteCommandLists(1, lists);
        queue->Signal(fence, 1);
        HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        fence->SetEventOnCompletion(1, ev);
        ok = WaitForSingleObject(ev, 5000) == WAIT_OBJECT_0;
        CloseHandle(ev);
        if (!ok) note = "GPU timeout";
    } else {
        note = "command list creation failed";
    }
    if (ok) {
        void* p = nullptr;
        D3D12_RANGE r{0, (SIZE_T)total};
        if (SUCCEEDED(rb->Map(0, &r, &p)) && p) {
            ok = write_dds(path, typed(fp.Footprint.Format), fp.Footprint.Width, fp.Footprint.Height, (uint32_t)row_size,
                           (const uint8_t*)p + fp.Offset, fp.Footprint.RowPitch);
            D3D12_RANGE none{0, 0};
            rb->Unmap(0, &none);
        } else {
            ok = false;
            note = "map failed";
        }
    }
    if (fence) fence->Release();
    if (cl) cl->Release();
    if (alloc) alloc->Release();
    rb->Release();
    return ok;
}

bool dump_texture(ID3D12Resource* r, uint32_t state, const std::string& path, std::string& note) {
    return readback(r, path, note, state);
}

void on_present() {
    install();
    {
        std::scoped_lock _{g_mtx};
        ++g_present_no;
    }
    g_probe.present_thread = GetCurrentThreadId();

    // Tagged images at present, in their tagged state (this is where the warp will read them).
    std::string pdir;
    std::vector<Tag> ptags;
    {
        std::scoped_lock _{g_mtx};
        pdir.swap(g_present_cap_dir);
        if (!pdir.empty()) {
            for (auto& [k, t] : g_tags) ptags.push_back(t);
        }
    }
    if (!pdir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(pdir, ec);
        std::ostringstream os;
        os << "Present capture " << pdir << " (game FG mode " << g_game_fg_mode << ", forced off " << g_force_fg_off << ")\n";
        for (auto& t : ptags) {
            const uint32_t keep[] = {sl::kBufferTypeHUDLessColor, sl::kBufferTypeUIColorAndAlpha, sl::kBufferTypeDepth,
                                     sl::kBufferTypeMotionVectors, sl::kBufferTypeScalingOutputColor};
            if (std::find(std::begin(keep), std::end(keep), t.type) == std::end(keep)) continue;
            std::string note;
            bool ok = false;
            if (t.native != nullptr && t.state != UINT_MAX) {
                ok = readback(t.native, pdir + "/present_" + buffer_label(t.type) + ".dds", note, t.state);
            } else {
                note = "no resource";
            }
            os << "  " << (ok ? "saved  " : "FAILED ") << buffer_label(t.type) << " state 0x" << std::hex << t.state << std::dec << " "
               << describe(t.native) << " " << lifecycle_name(t.lifecycle) << " " << note << "\n";
        }
        if (auto& hook = g_framework->get_d3d12_hook(); hook != nullptr && hook->get_swap_chain() != nullptr) {
            ID3D12Resource* bb = nullptr;
            auto sc = hook->get_swap_chain();
            if (SUCCEEDED(sc->GetBuffer(sc->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&bb))) && bb != nullptr) {
                std::string note;
                const bool ok = readback(bb, pdir + "/present_BackBuffer.dds", note, D3D12_RESOURCE_STATE_PRESENT);
                os << "  " << (ok ? "saved  " : "FAILED ") << "BackBuffer (final frame incl. UI) " << describe(bb) << " " << note << "\n";
                bb->Release();
            }
        }
        const auto text = os.str();
        std::ofstream(pdir + "/present_capture.txt") << text;
        spdlog::info("[YoidgenSL] {}", text);
        std::scoped_lock _{g_mtx};
        g_cap_result = text;
    }

    std::string trace_out, trace_file;
    bool do_readback = false;
    {
        std::scoped_lock _{g_mtx};
        if (g_trace_frames > 0) {
            trace_line("---- present ----");
            if (--g_trace_frames == 0) {
                trace_out = g_trace.str();
                trace_file = g_trace_file;
            }
        }
        if (g_cap == Cap::Waiting && --g_cap_wait <= 0) {
            do_readback = true;
        }
    }
    if (!trace_file.empty()) {
        std::ofstream f(trace_file, std::ios::trunc);
        f << "Streamline trace (" << g_status << ")\n" << trace_out;
        spdlog::info("[YoidgenSL] trace -> {}", trace_file);
    }
    if (do_readback) {
        std::vector<Copy> copies;
        std::string dir;
        sl::Constants c{};
        bool have_c = false;
        {
            std::scoped_lock _{g_mtx};
            copies = g_copies;
            dir = g_cap_dir;
            c = g_constants;
            have_c = g_have_constants;
        }
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        std::ostringstream os;
        os << "Streamline capture " << dir << "\n";
        if (copies.empty()) os << "  (no DLSS evaluate seen while armed)\n";
        for (auto& cp : copies) {
            std::string note = cp.note;
            bool ok = false;
            if (cp.ours) {
                std::string rnote;
                ok = readback(cp.ours, dir + "/" + cp.name + ".dds", rnote);
                if (!rnote.empty()) note += "; " + rnote;
            }
            os << "  " << (ok ? "saved  " : "FAILED ") << cp.name << "  " << note << "\n";
        }
        if (have_c) {
            char buf[400];
            snprintf(buf, sizeof(buf),
                "constants: jitter=(%.4f, %.4f) mvecScale=(%.6f, %.6f) depthInverted=%s cameraMotionIncluded=%s mv3D=%s mvJittered=%s near=%g far=%g fov=%g\n",
                c.jitterOffset.x, c.jitterOffset.y, c.mvecScale.x, c.mvecScale.y, boolean_name(c.depthInverted),
                boolean_name(c.cameraMotionIncluded), boolean_name(c.motionVectors3D), boolean_name(c.motionVectorsJittered),
                c.cameraNear, c.cameraFar, c.cameraFOV);
            os << buf;
        }
        const auto text = os.str();
        try {
            std::ofstream f(dir + "/streamline_capture.txt");
            f << text;
        } catch (...) {
        }
        spdlog::info("[YoidgenSL] {}", text);
        std::scoped_lock _{g_mtx};
        g_cap_result = text;
        g_cap = Cap::Idle;
    }
}

} // namespace yoidgen_sl
