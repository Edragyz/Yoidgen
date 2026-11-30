// Yoidgen for RE9. See YoidgenWarp.hpp.
//   Stage 1: recompose the game's frame from HUD-less colour + UI (pixel-exact, verified).
//   Stage 2a: depth-based camera warp of the HUD-less colour with the game's own matrices
//             (test targets: the previous frame's camera, or the camera extrapolated forward).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstring>
#include <string>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include <iterator>

#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxcapi.h>
#include <dxgi1_6.h>

#include <spdlog/spdlog.h>
#include <imgui.h>

#include <sdk/SceneManager.hpp>
// ViaDispatch needs the re9 layouts in the global regenny namespace first (as Graphics.cpp / VR.cpp do)
#include "sdk/regenny/re9/via/Window.hpp"
#include "sdk/regenny/re9/via/SceneView.hpp"
#include <sdk/ViaDispatch.hpp>

#include "REFramework.hpp"
#include "YoidgenPresent.hpp"
#include "YoidgenSL.hpp"
#include "YoidgenWarp.hpp"

namespace {

const char* kViewNames[] = {
    "Output (recomposed, with warp)",
    "HUD-less colour",
    "UI alpha",
    "Depth (render res)",
    "Motion vectors (render res)",
    "Difference: output vs game frame",
    "Warped HUD-less (holes magenta)",
    "Difference: warped vs previous frame (use 'to previous camera')",
    "Game frame (passthrough)",
    "Background history (invalid magenta)",
    "Own motion (red = moving, green = static)",
    "History trust (red tint = taken before it settled; blue = covered)",
};
constexpr int kViewCount = int(sizeof(kViewNames) / sizeof(kViewNames[0]));

const char* kWarpNames[] = {
    "None",
    "To previous frame's camera (test)",
    "Camera extrapolated forward (test)",
};
constexpr int kWarpCount = int(sizeof(kWarpNames) / sizeof(kWarpNames[0]));

const char* kShader = R"HLSL(
#ifdef YG_GFX
#define groupshared static
#define GroupMemoryBarrierWithGroupSync yg_no_barrier
void yg_no_barrier() { }
#endif
#ifdef YG_UNROLL
#define YG_DIR [unroll]
#else
#define YG_DIR [loop]
#endif
cbuffer C : register(b0)
{
    uint2 g_out_size;
    uint2 g_low_size;
    uint  g_view;
    float g_paper_white;
    float g_diff_gain;
    uint  g_hdr;
    uint  g_warp;          // 0 none, 1+ warp with g_m (3: a real frame's overscan crop only - resolve samples, no gaps)
    uint  g_fill;          // bit0: fill holes from neighbours, bit1: history from last frame valid, bit2: fill holes from history
    float g_obj;           // object-motion factor: target += g_obj * (own motion, prev - cur), 0 = camera only
    uint  g_resample;      // bit 0: Catmull-Rom from the exact source position (else nearest); (bits 1, 3, 4, 7: removed); bit 2: seam dip (dip_*_cs); bit 5: unreached holes take their own history; bit 6: wide holes open on one side keep history; bit 16: history_not_here open side; bit 17: wide-hole enclosure within 128 px; bit 18: wall blobs in the hair (hair_blob); (bit 19: resolve gates, removed); bit 20: pinched strips (pinch_cs); bit 21: band copies follow the light (band_follow); bit 22: brightness measurements read fresh copies only (hist_measure_cs); bit 23: edge fill averaged in the frame's encoding (edge_fill2); bit 24: regional relight of covered copies (rl_region_cs); bits 8-15: seam dip strength, percent
    row_major float4x4 g_m;      // current clip -> target clip (row vector: mul(clip, g_m))
    row_major float4x4 g_c2p;    // current clip -> previous clip (camera only), to separate object motion
    row_major float4x4 g_p2c;    // previous clip -> current clip (camera only), carries the background history
    float g_settle;              // frames a revealed surface must stay visible before its colour is trusted
    float g_os;                  // overscan: the target shows the central 1/g_os of the source (1 = none)
    uint  g_margin;              // history no-store margin (output px): bits 0-15 beside solid edges, 16-31 ragged ones
};

Texture2D<float4>   t_hud   : register(t0);
SamplerState        s_lin   : register(s0);   // linear, clamp (static sampler; unused since the 9-sample Catmull-Rom was removed)
Texture2D<float4>   t_ui    : register(t1);
Texture2D<float>    t_depth : register(t2);
Texture2D<float2>   t_mv    : register(t3);
Texture2D<float4>   t_game  : register(t4);
Texture2D<float4>   t_prev  : register(t5);   // previous frame's HUD-less colour
RWTexture2D<float4> u_out    : register(u0);
RWTexture2D<uint>   u_key    : register(u1);
RWTexture2D<uint>   u_index  : register(u2);
RWTexture2D<float4> u_warped : register(u3);
// Background history: what was behind moving objects (the static world), kept in the current camera.
// a = last frame's (previous camera), b = this frame's. Depth 0 = invalid, sky = kSky.
RWTexture2D<float4> u_hist_a   : register(u4);
RWTexture2D<float>  u_hist_da  : register(u5);
RWTexture2D<float4> u_hist_b   : register(u6);
RWTexture2D<float>  u_hist_db  : register(u7);
RWTexture2D<uint>   u_key2     : register(u8);
RWTexture2D<uint>   u_index2   : register(u9);
RWTexture2D<uint>   u_fgsel    : register(u12);  // render res: nearest much-nearer texel within ~24 px (1 + packed), 0 = none
RWTexture2D<uint>   u_sel      : register(u13);  // output res: the render-res texel whose depth + motion this pixel uses (1 + packed)
RWTexture2D<float2> u_heal     : register(u14);
RWStructuredBuffer<float> u_nn  : register(u15);  // learned heal: activations of every layer (channel-major tensors)
RWTexture2D<float2> u_mvprev : register(u17);   // render res: the previous game frame's motion vectors
RWStructuredBuffer<float> u_jn : register(u18);   // learned judge: activations (same layout as u_nn)
RWByteAddressBuffer u_jw : register(u19);         // learned judge: weights (same layout as u_nnw)
RWByteAddressBuffer u_rl : register(u20);
RWByteAddressBuffer u_ind    : register(u22);  // tile skip: the fill passes' indirect dispatch arguments (256, rows, 1)
RWTexture2D<float>  u_lock   : register(u21);  // output res: score of "drawn fixed to the screen" (scope overlay), 0..1
// an aimed dot sight (g_hdr bit 2, port_scope_sight_edit.py): its dot is drawn at the screen centre - the sight's
// window texels (u_fgsel bit 31) within 0.6 % of the height of the centre stay at their own screen position
bool dot_locked(uint2 p)
{
    if ((g_hdr & 4u) == 0) return false;
    const float2 d = float2(p) + 0.5 - float2(g_out_size) * 0.5;
    const float r = float(g_out_size.y) * 0.006;
    if (dot(d, d) > r * r) return false;
    const uint2 t = min(uint2((float2(p) + 0.5) * float2(g_low_size) / float2(g_out_size)), g_low_size - 1);
    return (u_fgsel[t] & 0x80000000u) != 0;
}
bool screen_locked(uint2 p) { return ((g_resample & 67108864u) != 0 && u_lock[p] > 0.5) || dot_locked(p); }         // kept-copy relight: per 16x16 block, the frame's and the stored copies' colour sums and a count
RWByteAddressBuffer u_nnw : register(u16);         // learned heal: weights (reordered in blocks of 8 output channels)  // quarter res: seam-heal gain of the history fill (log gain, 1), 0 = none
// Late latching: the GPU reads the newest mouse totals when it runs the warp (not when the CPU recorded it).
ByteAddressBuffer          t_mouse : register(t6);   // CPU-written, persistently mapped: total x, total y (int32)
ByteAddressBuffer          t_lp    : register(t7);   // this frame's camera parameters (see LatchParams)
RWStructuredBuffer<float4> u_latch : register(u10);  // rows of the latched warp matrix, then (dx, dy, yaw, pitch)

static const float m1 = 0.1593017578125, m2 = 78.84375, c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
float3 pq_to_linear(float3 n) { float3 p = pow(saturate(n), 1.0 / m2); return pow(max(p - c1, 0.0) / (c2 - c3 * p), 1.0 / m1); }
float3 linear_to_pq(float3 y) { float3 p = pow(saturate(y), m1); return pow((c1 + c2 * p) / (1.0 + c3 * p), m2); }
float3 rec709_to_rec2020(float3 c)
{
    return float3(dot(float3(0.6274, 0.3293, 0.0433), c), dot(float3(0.0691, 0.9195, 0.0114), c), dot(float3(0.0164, 0.0880, 0.8956), c));
}
float3 linear_to_srgb(float3 c)
{
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(max(c, 0.0), 1.0 / 2.4) - 0.055;
    return lerp(hi, lo, step(c, 0.0031308));
}
float4 encode_vis(float3 c)
{
    if ((g_hdr & 1u) != 0) return float4(linear_to_pq(rec709_to_rec2020(c) * (g_paper_white / 10000.0)), 1);
    return float4(linear_to_srgb(c), 1);
}

// ---------------------------------------------------------------- depth / projection helpers
static const float kSky = 1e-7;
bool in_bounds(int2 p) { return all(p >= 0) && all(p < int2(g_out_size)); }
// third-person aiming (port_aim_carry_edit.py): device depth nearer than which a pixel with its own motion is the
// player's character and stays carried; 0 = off
float carry_z() { return float(g_margin >> 22) * (0.25 / 1023.0); }
float2 mv_read(uint2 t) { return t_mv[t]; }
uint linear_index(int2 p) { return uint(p.y) * g_out_size.x + uint(p.x); }
int2 from_index(uint i) { i &= 0xFFFFFFu; return int2(i % g_out_size.x, i / g_out_size.x); }
uint2 low_of(uint2 p) { return min(uint2((float2(p) + 0.5) * float2(g_low_size) / float2(g_out_size)), g_low_size - 1); }
// Depth / motion are render-res (and jittered) while colour is 4K, so at silhouettes some output pixels would
// get the background's depth while showing the foreground (left behind as dark outlines, stored in the history)
// and the reverse (background-coloured lines travelling with the character). At a depth edge, take the nearest
// render-res texel around instead, so silhouette pixels move with the foreground (closest-depth dilation).
uint2 low_texel_raw(uint2 p)
{
    int2 c = int2(low_of(p));
    int2 hi = int2(g_low_size) - 1;
    float cd = t_depth[c];
    int2 best = c;
    float bd = cd;
    [unroll] for (int y = -1; y <= 1; ++y)
    [unroll] for (int x = -1; x <= 1; ++x)
    {
        int2 q = clamp(c + int2(x, y), 0, hi);
        float d = t_depth[q];
        if (d > bd) { bd = d; best = q; }
    }
    return bd > cd * 1.05 + 1e-7 ? uint2(best) : uint2(c);   // only at real depth edges, not along slopes
}
// The texel this pixel takes its depth and motion from: the selection made once per real frame (depth_fix_cs), which
// also moves hair to the character it belongs to; before any selection exists, the plain dilation above.
uint2 low_texel(uint2 p)
{
    if ((g_fill & 32) != 0)
    {
        uint s = u_sel[p];
        if (s != 0u) { s -= 1u; return uint2(s & 0xFFFFu, s >> 16); }
    }
    return low_texel_raw(p);
}
float depth_at(uint2 p) { return t_depth[low_texel(p)]; }

// Keys: bit 31 = primary hit (the pixel a source lands in), low 31 bits = asuint(depth), reversed-Z: larger = nearer.
// Indices: (proximity << 24) | (1 + source index). See the prototype's YoidgenPredict.hlsl for the reasoning.
static const uint kPrimary = 0x80000000u;
static const float kDepthTol = 0.005;
float key_depth(uint k) { return asfloat(k & 0x7FFFFFFFu); }
bool depth_close(uint winner, uint mine) { return ((winner ^ mine) & kPrimary) == 0 && key_depth(mine) >= key_depth(winner) * (1.0 - kDepthTol); }
uint proximity(float2 o) { float d2 = dot(o, o); return (255u - min(255u, uint(d2 * 127.5))) << 24; }

float2 uv_of_clip(float4 t) { float2 n = t.xy / t.w; return float2(n.x * 0.5 + 0.5, 0.5 - n.y * 0.5); }

// Own (object) motion of pixel q in UV, previous - current: the game's motion vector minus what the camera
// alone would have produced for a static surface at that depth.
float2 object_motion(uint2 q, float4 clip)
{
    float2 mv = mv_read(low_texel(q));
    float4 pc = mul(clip, g_c2p);
    if (pc.w <= 1e-6) return 0;
    float2 cam = uv_of_clip(pc) - (float2(q) + 0.5) / float2(g_out_size);
    return mv - cam;
}

// How far a pixel's own motion may be continued, from its last two motion vectors (this frame's, and the previous
// frame's where the pixel was then): 1 while it keeps or gains speed in the same direction, the speed ratio while it
// slows, 0 when it turns back. Continued at full speed, motion that was stopping or reversing (a hand settling after a
// reload, a weapon's recoil) overshot in the generated frame and snapped back in the next real one: judder.
float motion_trust(uint2 q)
{
    if ((g_fill & 65536) == 0) return 1.0;
    const float2 sz = float2(g_out_size);
    const float2 mv = mv_read(low_texel(q));
    const float2 now = mv * sz;
    const float nn = dot(now, now);
    if (nn < 0.25) return 1.0;
    const float2 puv = (float2(q) + 0.5) / sz + mv;
    if (any(puv < 0.0) || any(puv >= 1.0)) return 1.0;
    const float2 prev = u_mvprev[low_texel(uint2(puv * sz))] * sz;
    const float pp = dot(prev, prev);
    if (pp < 0.25) return 1.0;   // from rest: nothing to judge by
    return saturate(dot(now, prev) / max(pp, sqrt(pp * nn)));
}
[numthreads(8, 8, 1)]
void mvkeep_cs(uint2 id : SV_DispatchThreadID)
{
    uint w, h;
    t_mv.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) return;
    u_mvprev[id] = mv_read(id);
}

float4 clip_of(uint2 q, float d)
{
    float2 uv = (float2(q) + 0.5) / float2(g_out_size);
    return float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, max(d, kSky), 1.0);
}

// Where pixel q at depth d lands through matrix M (+ objf * own motion): base pixel of the 2x2 footprint,
// sub-pixel offset, depth key.
// Things carried along with the camera - a car's interior while it drives, a character the camera follows - move
// little on screen while the camera alone would move them a lot: their own motion cancels the camera's. Split into
// camera motion (extrapolated in 3D) plus own motion (linear), the two large terms stop cancelling when the camera
// moves fast relative to their distance; in two driving cutscene dumps the whole car interior was lost or magnified.
// With the game's own camera (frame generation without the mouse warp, the ground-truth test; g_fill bit 2048) such
// pixels continue their screen motion instead (their motion vector): error 0.47 -> 0.02 and 5.2 -> 0.47 in those
// dumps, gameplay dumps unchanged. Only pixels whose own motion is large (8-16 px) and whose screen motion is well
// under what the camera alone would give (ratio 0.75-0.25) switch: anything else keeps the exact camera part (small
// own motions during fast turns measured worse as plain motion vectors).
// With the mouse warp the same pixels do not take the mouse turn either: RE9's first-person arms and weapon moved
// -0.13..+0.08 of the camera's turn per frame in five dumps (the game turns them with the camera, plus some sway), so
// turning them with the newest mouse input and then seeing the game's frame put them back was the first-person judder.
// Their own screen motion is continued at 3/4: sway reverses (half was best there) while animation such as a reload
// keeps going (full was best there); over eight first-person dumps 3/4 had the lowest weapon error (mean 0.19, vs
// 0.21 at half and 0.26 at full; car interiors unchanged).
static const float kCarriedFollow = 0.75;
// frame: q is a pixel of the current frame (its motion vector applies); false for the history (static background,
// whose pixels sit under whatever covers them now - the motion vector there belongs to the thing in front)
bool project(uint2 q, float d, float4x4 M, float objf, bool frame, out int2 base, out float2 f, out uint key)
{
    base = 0; f = 0; key = 0;
    float4 clip = clip_of(q, d);
    if (frame && objf < 0.0 && d > 0.0) objf *= motion_trust(q);   // continuing forward (generated frames)
    float s = 0.0;               // 0: camera matrix + own motion, 1: own screen motion
    float2 tuv_mv = 0;
    if (frame && d > 0.0 && (g_fill & 2048) != 0)
    {
        float2 uv = (float2(q) + 0.5) / float2(g_out_size);
        float2 mv = mv_read(low_texel(q));
        float4 pc = mul(clip, g_c2p);
        if (pc.w > 1e-6)
        {
            const float2 sz = float2(g_out_size);
            const float2 cam = uv_of_clip(pc) - uv;
            const float own_px = length((mv - cam) * sz);
            const float rho = length(mv * sz) / max(length(cam * sz), 1e-3);
            s = saturate((own_px - 8.0) * 0.125) * saturate((0.75 - rho) * 2.0);
            const float cz = carry_z();   // third-person aiming: the character, with motion of its own, stays carried
            if (cz > 0.0 && d > cz && own_px > 8.0) s = 1.0;
        }
        else s = 1.0;            // not in front of the previous camera as a static surface: it moved with the camera
        tuv_mv = (uv + kCarriedFollow * objf * mv - 0.5) * g_os + 0.5;
    }
    float4 t = mul(clip, M);
    float2 tuv;
    float z;
    if (t.w > 1e-6)
    {
        float3 n = t.xyz / t.w;
        tuv = float2(n.x * 0.5 + 0.5, 0.5 - n.y * 0.5);
        // own motion is measured in the source image; the target shows it g_os times larger
        if (objf != 0.0 && d > 0.0) tuv += objf * object_motion(q, clip) * g_os;
        z = n.z;
        if (s > 0.0) { tuv = lerp(tuv, tuv_mv, s); z = lerp(z, d, s); }
    }
    else
    {
        if (s <= 0.0) return false;     // a static surface behind the target camera
        tuv = tuv_mv;                   // carried along with the camera: keeps its own screen motion
        z = d;
    }
    float2 win = tuv * float2(g_out_size);
    float2 b = win - 0.5;
    base = int2(floor(b));
    f = b - floor(b);
    key = max(asuint(max(z, kSky)), 1u) & 0x7FFFFFFFu;
    return true;
}

// Where source pixel q of the current frame lands in the target camera.
// The warp matrix: from the root constants, or (g_warp == 2) as latched on the GPU from the newest mouse input.
float4x4 warp_m()
{
    if (g_warp == 2) return float4x4(u_latch[0], u_latch[1], u_latch[2], u_latch[3]);
    return g_m;
}

bool target_of(uint2 q, out int2 base, out float2 f, out uint key) { return project(q, depth_at(q), warp_m(), g_obj, true, base, f, key); }

float lpf(uint i) { return asfloat(t_lp.Load(i * 4)); }
float4x4 lpm(uint i)
{
    return float4x4(lpf(i + 0), lpf(i + 1), lpf(i + 2), lpf(i + 3), lpf(i + 4), lpf(i + 5), lpf(i + 6), lpf(i + 7),
                    lpf(i + 8), lpf(i + 9), lpf(i + 10), lpf(i + 11), lpf(i + 12), lpf(i + 13), lpf(i + 14), lpf(i + 15));
}

// 4x4 inverse (gluInvertMatrix; layout-agnostic on the flat array)
float4x4 inverse4(float4x4 M)
{
    float m[16] = { M[0][0], M[0][1], M[0][2], M[0][3], M[1][0], M[1][1], M[1][2], M[1][3],
                    M[2][0], M[2][1], M[2][2], M[2][3], M[3][0], M[3][1], M[3][2], M[3][3] };
    float v[16];
    v[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    v[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    v[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    v[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    v[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    v[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    v[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    v[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    v[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    v[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    v[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    v[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    v[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    v[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    v[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    v[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
    float det = m[0] * v[0] + m[1] * v[4] + m[2] * v[8] + m[3] * v[12];
    float r = abs(det) > 1e-20 ? 1.0 / det : 0.0;
    return float4x4(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]) * r;
}

// Builds the warp matrix on the GPU timeline: from the newest mouse input (g_warp == 2, late latching) or the root
// constants; also its inverse (u_latch[5..8]) for mapping unfillable gaps back to the source image.
// Same construction as YoidgenWarp::mouse_matrix on the CPU, with the mouse read now.
[numthreads(1, 1, 1)]
void latch_cs(uint3 id : SV_DispatchThreadID)
{
    if (g_warp != 2)
    {
        float4x4 Mi = inverse4(g_m);
        u_latch[0] = g_m[0]; u_latch[1] = g_m[1]; u_latch[2] = g_m[2]; u_latch[3] = g_m[3];
        u_latch[5] = Mi[0]; u_latch[6] = Mi[1]; u_latch[7] = Mi[2]; u_latch[8] = Mi[3];
        return;
    }
    float4x4 V = lpm(0), Vi = lpm(16);
    float3 piv = float3(lpf(32), lpf(33), lpf(34));
    float3 q = float3(lpf(36), lpf(37), lpf(38));
    float3x3 B = float3x3(lpf(40), lpf(41), lpf(42), lpf(43), lpf(44), lpf(45), lpf(46), lpf(47), lpf(48));
    float ky = lpf(49), kp = lpf(50);
    int bx = asint(t_lp.Load(51 * 4)), by = asint(t_lp.Load(52 * 4));
    int cx = asint(t_mouse.Load(0)), cy = asint(t_mouse.Load(4));
    float dx = float(cx - bx) - lpf(54), dy = float(cy - by) - lpf(55);   // + fractional part of the base
    const float kDeg = 0.01745329252;
    float yaw = ky * dx * kDeg, pitch = kp * dy * kDeg;
    // reach cap: past lpf(58) output px of turn, only lpf(59) of the rest (soft knee, both axes together)
    if (lpf(58) > 0.0)
    {
        const float r = length(float2(tan(abs(yaw)) * lpf(60), tan(abs(pitch)) * lpf(61)));
        if (r > lpf(58))
        {
            const float s = (lpf(58) + lpf(59) * (r - lpf(58))) / r;
            yaw = atan(tan(yaw) * s); pitch = atan(tan(pitch) * s);
        }
    }
    // never turn further than the overscan margin covers (radians; 0 = no limit)
    if (lpf(56) > 0.0) yaw = clamp(yaw, -lpf(56), lpf(56));
    if (lpf(57) > 0.0) pitch = clamp(pitch, -lpf(57), lpf(57));
    float c1_ = cos(yaw), s1_ = sin(yaw);
    float3x3 Ry = float3x3(c1_, 0, s1_, 0, 1, 0, -s1_, 0, c1_);
    float3x3 Qy = mul(mul(B, Ry), transpose(B));          // Qy[i][j] = b_i . (Ry b_j)
    float c2_ = cos(pitch), s2_ = sin(pitch);
    float3x3 Qp = float3x3(1, 0, 0, 0, c2_, -s2_, 0, s2_, c2_);
    float3x3 Qc = mul(Qy, Qp);
    float3 t = piv - mul(q, Qc);
    float4x4 T = float4x4(float4(Qc[0], 0), float4(Qc[1], 0), float4(Qc[2], 0), float4(t, 1));
    float4x4 M = mul(mul(Vi, T), V);
    // overscan: the source sees a wider view; the output is the centre, i.e. target NDC x/y scaled by os
    float os = lpf(53);
    if (os > 0.0)
    {
        [unroll] for (int r = 0; r < 4; ++r) { M[r].x *= os; M[r].y *= os; }
    }
    u_latch[0] = M[0];
    u_latch[1] = M[1];
    u_latch[2] = M[2];
    u_latch[3] = M[3];
    u_latch[4] = float4(dx, dy, yaw / kDeg, pitch / kDeg);
    float4x4 Mi = inverse4(M);
    u_latch[5] = Mi[0]; u_latch[6] = Mi[1]; u_latch[7] = Mi[2]; u_latch[8] = Mi[3];
}

// Which of a source pixel's 2x2 footprint taps may occlude: the primary one (where it lands), and the others
// when the source neighbour in that direction is on the same surface, i.e. the tap fills a gap INSIDE the surface
// (magnified surfaces: overscan crop, zoom-in). Taps towards a different surface stay weak (crack fill only), so
// silhouettes do not grow. hist: use the background history's depth instead of this frame's.
bool strong_tap(uint2 q, int2 dir, bool hist)
{
    if (all(dir == 0)) return true;
    int2 n = clamp(int2(q) + dir, 0, int2(g_out_size) - 1);
    float d0 = hist ? u_hist_db[q] : depth_at(q);
    float d1 = hist ? u_hist_db[uint2(n)] : depth_at(uint2(n));
    return d0 > 0.0 && abs(d1 - d0) <= d0 * 0.02;
}

[numthreads(8, 8, 1)]
void clear_cs(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= g_out_size)) return;
    u_key[id] = 0;
    u_index[id] = 0;
}

// Black borders the game draws itself (letterbox / pillarbox: the old-tape cutscenes): the widths of the fully black
// columns / rows at each edge of the game's frame, sampled on 24 lines, into u_latch[12] (left, right, top, bottom; 0 =
// none). Inside them the output is the game's frame as drawn, and their black never travels into the picture.
groupshared uint s_bar[4];
static const float kBarBlack = 0.006;   // encoded value: true black only
bool black_at(int2 p) { float3 c = t_game[p].rgb; return max(c.r, max(c.g, c.b)) < kBarBlack; }
[numthreads(64, 1, 1)]
void bars_cs(uint3 gtid : SV_GroupThreadID)
{
    const int W = int(g_out_size.x), H = int(g_out_size.y), t = int(gtid.x);
    if (t == 0) { s_bar[0] = uint(W / 2); s_bar[1] = uint(W / 2); s_bar[2] = uint(H / 2); s_bar[3] = uint(H / 2); }
    GroupMemoryBarrierWithGroupSync();
    [loop] for (int x = t; x < W; x += 64)
    {
        bool lit = false;
        [loop] for (int j = 0; j < 24 && !lit; ++j) lit = !black_at(int2(x, (H * (2 * j + 1)) / 48));
        if (!lit) continue;
        if (x < W / 2) InterlockedMin(s_bar[0], uint(x));
        else InterlockedMin(s_bar[1], uint(W - 1 - x));
    }
    [loop] for (int y = t; y < H; y += 64)
    {
        bool lit = false;
        [loop] for (int j = 0; j < 24 && !lit; ++j) lit = !black_at(int2((W * (2 * j + 1)) / 48, y));
        if (!lit) continue;
        if (y < H / 2) InterlockedMin(s_bar[2], uint(y));
        else InterlockedMin(s_bar[3], uint(H - 1 - y));
    }
    GroupMemoryBarrierWithGroupSync();
    if (t != 0) return;
    float4 b = float4(s_bar[0], s_bar[1], s_bar[2], s_bar[3]);
    // a frame black from edge to middle (a fade) has no borders; a few black lines at an edge are not a border
    if (b.x >= W / 2 - 1 || b.z >= H / 2 - 1) b = 0;
    b *= step(8.0, b);
    u_latch[12] = b;
}
bool in_bar(uint2 p)
{
    if ((g_fill & 32768) == 0) return false;
    const float4 b = u_latch[12];
    return float(p.x) < b.x || float(p.x) >= float(g_out_size.x) - b.y || float(p.y) < b.z || float(p.y) >= float(g_out_size.y) - b.w;
}

// (2026-11-24) strong_tap's answers for a pixel's 8 neighbours, once per real frame: bit (y + 1) * 3 + (x + 1), minus one
// past the centre. Same depths (through depth_at), same test.
RWTexture2D<uint> u_taps : register(u24);
groupshared float s_td[100];
[numthreads(8, 8, 1)]
void tap_bits_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID, uint gi : SV_GroupIndex)
{
    const int2 org = int2(gid.xy) * 8 - 1;
    const int2 hi = int2(g_out_size) - 1;
    [unroll] for (uint k = 0; k < 2; ++k)   // the tile's 10x10 depths, two per thread
    {
        const uint i = gi + k * 64u;
        if (i < 100u) s_td[i] = depth_at(uint2(clamp(org + int2(int(i % 10u), int(i / 10u)), 0, hi)));
    }
    GroupMemoryBarrierWithGroupSync();
    const int2 l = int2(gt.xy) + 1;
    const int2 p = org + l;
    if (any(p > hi)) return;
    const float d0 = s_td[l.y * 10 + l.x];
    uint bits = 0u, b = 0u;
    [unroll] for (int y = -1; y <= 1; ++y)
    [unroll] for (int x = -1; x <= 1; ++x)
    {
        if (x != 0 || y != 0)
        {
            const float d1 = s_td[(l.y + y) * 10 + l.x + x];
            if (d0 > 0.0 && abs(d1 - d0) <= d0 * 0.02) bits |= 1u << b;
            ++b;
        }
    }
    u_taps[p] = bits;
}
bool tap_bit(uint bits, int2 dir)
{
    if (all(dir == 0)) return true;
    int k = (dir.y + 1) * 3 + (dir.x + 1);
    if (k > 4) --k;
    return ((bits >> uint(k)) & 1u) != 0u;
}
// test (timing only, wrong picture; 2026-11-24): 1 = every tap primary (no strong_tap), 2 = also no projection (the pixel
// lands on itself, key from its depth), 3 = also a constant key (no texture reads): what is left is the atomics.
bool target_test(uint2 id, int test, out int2 base, out float2 f, out uint key)
{
    if (test == 2 || test == 3)
    {
        base = int2(id);
        f = 0.25;
        key = test >= 3 ? 0x3F000000u : (max(asuint(max(depth_at(id), kSky)), 1u) & 0x7FFFFFFFu);
        return true;
    }
    return target_of(id, base, f, key);
}
void scatter_px(uint2 id, int test)
{
    if (any(id >= g_out_size) || in_bar(id) || screen_locked(id)) return;   // (a scope overlay: lock_apply_cs)
    int2 base; float2 f; uint key;
    if (!target_test(id, test, base, f, key)) return;
    uint tb = 0u;
    if (test == 4) tb = u_taps[id];   // 4: the neighbour tests from tap_bits_cs
    [unroll] for (int sy = 0; sy < 2; ++sy)
    [unroll] for (int sx = 0; sx < 2; ++sx)
    {
        int2 t = base + int2(sx, sy);
        bool strong = true;
        if (test == 0) strong = strong_tap(id, int2(sx, sy) - int2(f >= 0.5), false);
        else if (test == 4) strong = tap_bit(tb, int2(sx, sy) - int2(f >= 0.5));
        uint pk = key | (strong ? kPrimary : 0u);
        if (in_bounds(t)) InterlockedMax(u_key[t], pk);
    }
}
void index_px(uint2 id, int test)
{
    if (any(id >= g_out_size) || in_bar(id) || screen_locked(id)) return;
    int2 base; float2 f; uint key;
    if (!target_test(id, test, base, f, key)) return;
    uint me = linear_index(int2(id)) + 1;
    uint tb = 0u;
    if (test == 4) tb = u_taps[id];
    [unroll] for (int sy = 0; sy < 2; ++sy)
    [unroll] for (int sx = 0; sx < 2; ++sx)
    {
        int2 t = base + int2(sx, sy);
        bool strong = true;
        if (test == 0) strong = strong_tap(id, int2(sx, sy) - int2(f >= 0.5), false);
        else if (test == 4) strong = tap_bit(tb, int2(sx, sy) - int2(f >= 0.5));
        uint pk = key | (strong ? kPrimary : 0u);
        if (in_bounds(t) && depth_close(u_key[t], pk)) InterlockedMax(u_index[t], proximity(f - float2(sx, sy)) | me);
    }
}
[numthreads(8, 8, 1)]
void scatter_cs(uint2 id : SV_DispatchThreadID) { scatter_px(id, 0); }
[numthreads(8, 8, 1)]
void index_cs(uint2 id : SV_DispatchThreadID) { index_px(id, 0); }
[numthreads(8, 8, 1)]
void scatter_b_cs(uint2 id : SV_DispatchThreadID) { scatter_px(id, 4); }
[numthreads(8, 8, 1)]
void index_b_cs(uint2 id : SV_DispatchThreadID) { index_px(id, 4); }


// Holes (disocclusions, screen edge): background-biased average of the landed pixels around, searched on a
// 9x9 grid with spacing `st` pixels.
bool background_fill_at(int2 p, int st, out float4 c)
{
    c = 0;
    const int R = 4;
    float farthest = 3.4e38;
    [loop] for (int y = -R; y <= R; ++y)
    [loop] for (int x = -R; x <= R; ++x)
    {
        int2 q = p + int2(x, y) * st;
        if (!in_bounds(q) || u_index[q] == 0) continue;
        farthest = min(farthest, key_depth(u_key[q]));
    }
    if (farthest >= 3.4e38) return false;
    float wsum = 0;
    [loop] for (int y2 = -R; y2 <= R; ++y2)
    [loop] for (int x2 = -R; x2 <= R; ++x2)
    {
        int2 q = p + int2(x2, y2) * st;
        if (!in_bounds(q) || u_index[q] == 0) continue;
        if (key_depth(u_key[q]) > farthest * 1.05 + 1e-7) continue;
        float w = 1.0 / (1.0 + x2 * x2 + y2 * y2);
        c += t_hud[from_index(u_index[q] - 1)] * w;
        wsum += w;
    }
    c /= wsum;
    return true;
}

// The farthest landed surface around p (key depth, reversed-Z: smaller = farther), out to ~1000 px; 0 = none
// (port_void_fallback_edit.py: the void fallback's test for "this source pixel is the occluder, not the background")
float farthest_landed(int2 p)
{
    float f = 3.4e38;
    [loop] for (int st = 64; st <= 256; st *= 4)
    {
        [loop] for (int y = -4; y <= 4; ++y)
        [loop] for (int x = -4; x <= 4; ++x)
        {
            const int2 q = p + int2(x, y) * st;
            if (!in_bounds(q) || u_index[q] == 0) continue;
            f = min(f, key_depth(u_key[q]));
        }
        if (f < 3.4e38) return f;
    }
    return 0.0;
}

// Fine first (cracks), then coarser for wide gaps at 4K: reach 4, 16, 64 pixels.
bool background_fill(int2 p, out float4 c)
{
    if (background_fill_at(p, 1, c)) return true;
    if (background_fill_at(p, 4, c)) return true;
    return background_fill_at(p, 16, c);
}

static const float kOcclude = 1.10;     // the visible surface must be 10% nearer than the history to count as covering it
                                        // (re-projected surfaces drift by a few %, which must refresh, not be kept)

// A background pixel that sat next to something nearer in the source frame can carry that thing's colour: hair
// strands and anti-aliased silhouette edges are finer than the render-res depth (hair's dark fringe reaches
// ~10-20 output pixels past it), so they read as background and travel with it. When the warp moves such a pixel
// away from that nearer surface, the fringe shows as a dark outline at the far edge of the gap.
// edge_distance: distance (output px) from source pixel src to the nearest surface 10% nearer, 99 if none in ~30 px.
// Distances (output px) from source pixel src to the nearest surface 10% nearer (d_any) and 1.5x nearer (d_far:
// a character in front of distant background, where hair fringes reach far), 99 if none within ~30 px.
void edge_distances(int2 src, out float d_any, out float d_far)
{
    d_any = 99.0;
    d_far = 99.0;
    float sd = depth_at(uint2(src));
    if (sd <= 0.0) return;
    int2 c = int2(low_of(uint2(src)));
    int2 hi = int2(g_low_size) - 1;
    float px = float(g_out_size.x) / float(g_low_size.x);
    static const int2 dirs[8] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1), int2(1, 1), int2(-1, 1), int2(1, -1), int2(-1, -1) };
    static const float radii[7] = { 1.0, 2.0, 4.0, 6.0, 9.0, 12.0, 16.0 };
    [loop] for (int r = 0; r < 7; ++r)
    {
        [unroll] for (int k = 0; k < 8; ++k)
        {
            float2 o = float2(dirs[k]) * (k < 4 ? radii[r] : radii[r] * 0.7071);
            float t = t_depth[clamp(c + int2(round(o)), 0, hi)];
            if (t > sd * kOcclude) d_any = min(d_any, radii[r] * px);
            if (t > sd * 1.5) d_far = min(d_far, radii[r] * px);
        }
        if (d_far < 99.0) return;
    }
}
float edge_distance(int2 src)
{
    float a, f;
    edge_distances(src, a, f);
    return a;
}

// The history's no-store margin beside a much nearer surface: within 6 px of any nearer surface (blended edge pixels),
// and within g_margin px of one 1.5x nearer - bits 0-15 for a solid edge, bits 16-31 for a ragged one. Ragged: along
// one of the 8 rays the much nearer surface is followed, within two more radii, by this pixel's own surface again:
// strands of hair (or a strap) with background between them, whose fringe reaches 10-20 px past the render-res depth
// edge. A solid edge (a coat) carries little of its colour onto the wall beside it: in a ground-truth dump of a swing
// beside Leon's coat, background 1-28 px from it was stored only 1-2% darker than elsewhere (2026-11-12 053457).
// With both at 28 this is the old test exactly (edge_distances: the same rays and radii up to 16 texels).
bool in_edge_band(int2 src)
{
    const float sd = depth_at(uint2(src));
    if (sd <= 0.0) return false;
    const int2 c = int2(low_of(uint2(src)));
    const int2 hi = int2(g_low_size) - 1;
    const float px = float(g_out_size.x) / float(g_low_size.x);
    static const int2 dirs[8] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1), int2(1, 1), int2(-1, 1), int2(1, -1), int2(-1, -1) };
    static const float radii[9] = { 1.0, 2.0, 4.0, 6.0, 9.0, 12.0, 16.0, 20.0, 24.0 };   // the last two: only to see past a hit
    float d_any = 99.0, d_far = 99.0;
    bool ragged = false;
    uint hit = 0u;
    int first = -1;
    [loop] for (int r = 0; r < 9; ++r)
    {
        if (first >= 0 && r > first + 2) break;
        if (r == 7 && hit == 0u) break;                         // nothing much nearer within 16 texels
        [unroll] for (int k = 0; k < 8; ++k)
        {
            const float2 o = float2(dirs[k]) * (k < 4 ? radii[r] : radii[r] * 0.7071);
            const float t = t_depth[clamp(c + int2(round(o)), 0, hi)];
            if (r < 7 && t > sd * kOcclude) d_any = min(d_any, radii[r] * px);
            if (t > sd * 1.5)
            {
                if (r < 7) d_far = min(d_far, radii[r] * px);
                hit |= 1u << k;
            }
            else if (((hit >> k) & 1u) != 0u && t <= sd * kOcclude) ragged = true;
        }
        if (first < 0 && hit != 0u) first = r;
    }
    const float m = float(ragged ? ((g_margin >> 16) & 0x3Fu) : (g_margin & 0x3Fu));   // (bits 22-31: carry_z)
    return d_far <= m || d_any <= 6.0;
}

// ---------------------------------------------------------------- which surface a pixel belongs to
// Hair (and other fine, partly transparent detail) is drawn with the character's motion vectors but not its depth: in
// the dumps, wall pixels 2-7 px from Leon's head moved with him (~120 px off the wall's own motion during a turn) while
// the depth said "wall". Warped by depth, they travelled with the wall (hair floating at the far edge of the gap) and
// left holes in the hair. The motion vector is the reliable witness: when it fits "moving with the much nearer surface
// next to it" far better than "the surface at its own depth", the pixel takes that nearer surface's depth and motion.
static const float kFgRatio = 1.5;    // much nearer: a character in front of distant background
float2 cam_motion(uint2 p, float d)   // camera-only motion (UV, previous - current) of output pixel p at depth d
{
    float4 pc = mul(clip_of(p, d), g_c2p);
    if (pc.w <= 1e-6) return 0;
    return uv_of_clip(pc) - (float2(p) + 0.5) / float2(g_out_size);
}

// a spinning surface (port_wheel_spin_edit.py): one flat patch (depth within 3 % at +-3 texels) whose motion vectors
// stretch by more than 0.25 px per px across it - a rigid surface cannot (a tyre's face: 0.5)
bool spin_at(int2 t)
{
    const int2 hi = int2(g_low_size) - 1;
    if (any(t < 3) || any(t > hi - 3)) return false;
    const float z = t_depth[t];
    if (z <= 0.0) return false;
    const float lz = log(z);
    const float z0 = t_depth[t - int2(3, 0)], z1 = t_depth[t + int2(3, 0)], z2 = t_depth[t - int2(0, 3)], z3 = t_depth[t + int2(0, 3)];
    if (min(min(z0, z1), min(z2, z3)) <= 0.0) return false;
    if (max(max(abs(log(z0) - lz), abs(log(z1) - lz)), max(abs(log(z2) - lz), abs(log(z3) - lz))) > 0.03) return false;
    const float2 lo = float2(g_low_size);
    const float2 gx = (mv_read(uint2(t + int2(3, 0))) - mv_read(uint2(t - int2(3, 0)))) * lo / 6.0;
    const float2 gy = (mv_read(uint2(t + int2(0, 3))) - mv_read(uint2(t - int2(0, 3)))) * lo / 6.0;
    return max(length(gx), length(gy)) > 0.25;
}
[numthreads(8, 8, 1)]
void fg_near_cs(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= g_low_size)) return;
    float sd = t_depth[id];
    uint best = 0u;
    if (sd > 0.0)
    {
        static const int2 dirs[8] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1), int2(1, 1), int2(-1, 1), int2(1, -1), int2(-1, -1) };
        static const float radii[8] = { 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 13.0 };
        int2 hi = int2(g_low_size) - 1;
        [loop] for (int r = 0; r < 8; ++r)
        {
            float bd = 0.0;
            [unroll] for (int k = 0; k < 8; ++k)
            {
                float2 o = float2(dirs[k]) * (k < 4 ? radii[r] : radii[r] * 0.7071);
                int2 q = clamp(int2(id) + int2(round(o)), 0, hi);
                float t = t_depth[q];
                if (t > sd * kFgRatio && t > bd) { bd = t; best = 1u + (uint(q.x) | (uint(q.y) << 16)); }
            }
            if (best != 0u) break;
        }
    }
    // a red dot sight's window (and the like): a far texel enclosed on all four sides by the first-person weapon (nearer
    // than 0.5 m) belongs to the weapon: its depth and motion. Bit 31 marks it (depth_fix_cs takes it as is).
    static const float kVmDepth = 0.02;   // reversed-Z: near plane 1 cm / 0.5 m
    // (port_scope_layers_edit.py: whatever the search above found - the glass within 13 px of the frame had a nearer
    // texel and was never tested: its border moved with the world)
    if ((g_resample & 134217728u) != 0 && sd > 0.0 && sd < kVmDepth)
    {
        const int2 hi = int2(g_low_size) - 1;
        bool around = false;
        [loop] for (int gy = -2; gy <= 2 && !around; ++gy)
        [loop] for (int gx = -2; gx <= 2 && !around; ++gx)
            around = t_depth[clamp(int2(id) + int2(gx, gy) * 32, 0, hi)] > kVmDepth;
        if (around)
        {
            static const int2 d4[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
            int found = 0, nearest = 999;
            int2 pick = int2(id);
            [loop] for (int k = 0; k < 4; ++k)
            {
                [loop] for (int r = 2; r <= 64; r += 2)
                {
                    const int2 q = int2(id) + d4[k] * r;
                    if (any(q < 0) || any(q > hi)) break;
                    if (t_depth[q] > kVmDepth)
                    {
                        ++found;
                        if (r < nearest) { nearest = r; pick = q; }
                        break;
                    }
                }
            }
            if (found == 4) best = 0x80000000u | (1u + (uint(pick.x) | (uint(pick.y) << 16)));
        }
    }
    // a spinning wheel (port_wheel_spin_edit.py, g_margin bit 6): the depth and motion of what it is mounted on
    if ((g_margin & 64u) != 0 && (best & 0x80000000u) == 0u && sd > 0.0 && spin_at(int2(id)))
    {
        const float2 lo = float2(g_low_size);
        const uint2 fp = min(uint2((float2(id) + 0.5) * float2(g_out_size) / lo), g_out_size - 1);
        const float2 mvc = mv_read(id);
        const float own = length((mvc - cam_motion(fp, sd)) * lo);
        if (own > 8.0)
        {
            static const int2 d8[8] = { int2(0, -1), int2(-1, -1), int2(1, -1), int2(-1, 0), int2(1, 0), int2(-1, 1), int2(1, 1), int2(0, 1) };
            static const float rr[9] = { 4.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0 };
            const int2 hi = int2(g_low_size) - 1;
            const float lz = log(sd);
            bool done = false;
            // above and beside first at every distance (the body it hangs from), then below (the road moves otherwise:
            // burst 224027 b02, the picked motion within +-6 px of the body's this way, -51..+43 px nearest-first)
            [loop] for (int ph = 0; ph < 2 && !done; ++ph)
            [loop] for (int r = 0; r < 9 && !done; ++r)
            {
                [loop] for (int k = (ph == 0 ? 0 : 5); k < (ph == 0 ? 5 : 8) && !done; ++k)
                {
                    const bool axis = k == 0 || k == 3 || k == 4 || k == 7;
                    const int2 q = int2(id) + int2(round(float2(d8[k]) * (axis ? rr[r] : rr[r] * 0.7071)));
                    if (any(q < 0) || any(q > hi)) continue;
                    const float zq = t_depth[q];
                    if (zq <= 0.0 || abs(log(zq) - lz) > 0.15) continue;
                    if (length((mv_read(uint2(q)) - mvc) * lo) < 0.5 * own) continue;   // moving like it: the same wheel
                    if (spin_at(q)) continue;
                    best = 0x80000000u | (1u + (uint(q.x) | (uint(q.y) << 16)));
                    done = true;
                }
            }
        }
    }
    u_fgsel[id] = best;
}

[numthreads(8, 8, 1)]
void depth_fix_cs(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= g_out_size)) return;
    uint2 t = low_texel_raw(id);
    uint sel = 1u + (t.x | (t.y << 16));
    uint f = u_fgsel[low_of(id)];
    if ((f & 0x80000000u) != 0u) { u_sel[id] = f & 0x7FFFFFFFu; return; }   // inside the weapon's sight window
    float dt = t_depth[t];
    if (f != 0u && dt > 0.0)
    {
        f -= 1u;
        uint2 ft = uint2(f & 0xFFFFu, f >> 16);
        float df = t_depth[ft];
        if (df > dt * kFgRatio)
        {
            float2 mvt = mv_read(t);
            uint2 fpix = min(uint2((float2(ft) + 0.5) * float2(g_out_size) / float2(g_low_size)), g_out_size - 1);
            float2 own_f = mv_read(ft) - cam_motion(fpix, df);              // the nearer surface's own motion
            float2 sc = float2(g_out_size);
            float r_wall = length((mvt - cam_motion(id, dt)) * sc);      // px: as a static part of the far surface
            float r_fg = length((mvt - cam_motion(id, df) - own_f) * sc); // px: as part of the nearer surface
            if (r_wall > 1.5 && r_fg < 0.5 * r_wall) sel = 1u + (ft.x | (ft.y << 16));
            else if ((g_fill & 536870912) != 0)
            {
                // colour test: closer in colour to the nearer surface than to the wall further out from it
                const float2 away = float2(id) - float2(fpix);
                const float al = length(away);
                if (al > 0.5 && al < 28.0)
                {
                    const int2 bq = clamp(int2(round(float2(id) + away / al * 6.0)), 0, int2(g_out_size) - 1);
                    const float lp = dot(t_hud[id].rgb, 1.0 / 3.0), lf = dot(t_hud[fpix].rgb, 1.0 / 3.0), lb = dot(t_hud[bq].rgb, 1.0 / 3.0);
                    if (abs(lf - lb) > 0.06 && abs(lp - lf) < 0.5 * abs(lp - lb)) sel = 1u + (ft.x | (ft.y << 16));
                }
            }
        }
    }
    u_sel[id] = sel;
}

// ---------------------------------------------------------------- screen-fixed overlays
// A scope's ring, black surround and crosshair are drawn into the frame without depth or motion vectors: they took the
// street's behind them and travelled with it (doubled, 2026-11-20). u_lock scores each output pixel over real frames:
// while the camera turns (the world here moved >= 4 px since the previous frame), matching the previous frame at its own
// screen position but not where the world came from raises it; changing at its own position lowers it. Pixels the game
// reports as moving (characters) are left as they are.
float lum3(float3 c) { return dot(c, 1.0 / 3.0); }
[numthreads(8, 8, 1)]
void lock_cs(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= g_out_size)) return;
    float s = u_lock[id];
    if (!(s >= 0.0 && s <= 1.0)) s = 0.0;                       // never written yet
    if ((g_fill & 2) == 0) { u_lock[id] = 0.0; return; }        // no previous frame to compare with
    const float d = depth_at(id);
    const float2 sz = float2(g_out_size);
    const float2 cm = cam_motion(id, d) * sz;                    // px: where the world here was in the previous frame
    const float shift = length(cm);
    if (shift >= 4.0 && shift < 600.0 && length(object_motion(id, clip_of(id, d)) * sz) < 3.0)
    {
        const int2 hi = int2(g_out_size) - 1;
        const int2 pw = int2(round(float2(id) + cm));
        if (all(pw >= 0) && all(pw <= hi))
        {
            float es = 0.0, ew = 0.0;
            [unroll] for (int y = -1; y <= 1; ++y)
            [unroll] for (int x = -1; x <= 1; ++x)
            {
                const int2 o = int2(x, y);
                const float c = lum3(t_hud[clamp(int2(id) + o, 0, hi)].rgb);
                es += abs(c - lum3(t_prev[clamp(int2(id) + o, 0, hi)].rgb));
                ew += abs(c - lum3(t_prev[clamp(pw + o, 0, hi)].rgb));
            }
            es /= 9.0;
            ew /= 9.0;
            if (es < 0.008 && ew > 0.03 && ew > 4.0 * es) s = min(s + 0.25, 1.0);
            else if (es > 0.02) s = max(s - 0.5, 0.0);
        }
    }
    u_lock[id] = s;
}

// ---------------------------------------------------------------- background history
// 1) last frame's history (previous camera) is forward-scattered into the current camera (key2 / index2),
// 2) hist_resolve: where the reprojected history lies behind what is visible now (covered by something nearer,
//    moving or not) it is kept, up to kMaxAge frames; otherwise static pixels take the current colour and
//    pixels of moving things are invalid. Alpha holds the age.
// 3) this frame's covered history (age >= 1) is scattered to the warp target, and the warp fills its holes from it.
// The history only holds the static world, so it is moved by the camera matrices alone.

static const float kStaticPx = 1.0;     // own motion below this (output pixels) counts as static
static const float kMaxAge = 240.0;     // frames a covered background is kept

// History alpha: >= 1 covered for n frames, <= -1 visible for n frames (in a row). |a| >= kUntrusted: the colour
// was taken before the surface had stayed visible for g_settle frames, i.e. while the game's own temporal filter
// (DLSS / ray reconstruction) was still blending the character that had just uncovered it.
static const float kUntrusted = 1000.0;

// The history holds linear light (in units of 100 nits; fp16 keeps precision down to ~0.01 nit), not the encoded
// colour: it is resampled every frame while covered, and blending encoded (PQ, ~logarithmic) values darkens -
// measured against the game's frames, copies covered for 10+ frames came out 13-24% too dark.
float3 hist_lin(float3 c) { return ((g_hdr & 1u) != 0 ? pq_to_linear(c) : pow(saturate(c), 2.2)) * 100.0; }
float3 hist_enc(float3 l) { return (g_hdr & 1u) != 0 ? linear_to_pq(max(l, 0.0) * 0.01) : pow(saturate(l * 0.01), 1.0 / 2.2); }
bool  h_covered(float a) { return a >= 0.5; }
bool  h_trusted(float a) { return abs(a) < kUntrusted - 0.5; }
// Marks on a visible copy (2026-11-18; read under g_resample bit 22): +600 an earlier copy kept instead of the frame's
// colour (the edge band, or a surface revealed less than g_settle frames ago), +300 the frame's colour held back by the
// rise limit. Unmarked ("fresh"): the colour the frame showed. h_count strips the marks. The exposure / local-switch
// measurement and band_follow read frame / stored copy as this frame's light change, which only a fresh copy gives.
static const float kKeptMark = 600.0;
static const float kHeldMark = 300.0;
float h_rest(float a) { float m = abs(a); return m >= kUntrusted - 0.5 ? m - kUntrusted : m; }
float h_count(float a) { float m = h_rest(a); return m >= kKeptMark - 0.5 ? m - kKeptMark : (m >= kHeldMark - 0.5 ? m - kHeldMark : m); }
bool  h_fresh(float a) { return a <= -0.5 && h_rest(a) < kHeldMark - 0.5; }
bool  h_kept(float a) { return a <= -0.5 && h_rest(a) >= kKeptMark - 0.5; }
float h_code(bool covered, float n, bool trusted) { float m = n + (trusted ? 0.0 : kUntrusted); return covered ? m : -m; }
float h_code_vis(float n, bool trusted, float mark) { return -(n + mark + (trusted ? 0.0 : kUntrusted)); }

// Last frame's history re-sampled at this pixel: exact source position of the winning history pixel,
// bilinear over the 2x2 history pixels on the same surface (no nearest-pixel drift over many frames).
float4 sample_history(uint2 id, int2 src)
{
    float sd = u_hist_da[src];
    float4 h = u_hist_a[src];
    int2 b; float2 f; uint k;
    if (!project(uint2(src), sd, g_p2c, 0.0, false, b, f, k)) return h;
    float2 landed = float2(b) + f + 0.5;
    float2 pos = float2(src) + 0.5 - (landed - (float2(id) + 0.5));
    float2 p = pos - 0.5;
    int2 i0 = int2(floor(p));
    float2 t = p - floor(p);
    float3 acc = 0;
    float wsum = 0;
    [unroll] for (int y = 0; y < 2; ++y)
    [unroll] for (int x = 0; x < 2; ++x)
    {
        int2 q = i0 + int2(x, y);
        if (!in_bounds(q)) continue;
        float qd = u_hist_da[q];
        if (qd <= 0.0 || abs(qd - sd) > sd * 0.05) continue;
        float w = (x ? t.x : 1.0 - t.x) * (y ? t.y : 1.0 - t.y);
        acc += u_hist_a[q].rgb * w;
        wsum += w;
    }
    if (wsum > 1e-4) h.rgb = acc / wsum;
    return h;
}

// True when a surface at least 10% nearer than depth d lies within ~12 output pixels: colour here is
// contaminated by that surface (DLSS trails behind it, blended edge pixels), so it must not refresh the history.
bool near_occluder(uint2 q, float d)
{
    int2 c = int2(low_of(q));
    int2 hi = int2(g_low_size) - 1;
    [loop] for (int y = -2; y <= 2; ++y)
    [loop] for (int x = -2; x <= 2; ++x)
    {
        if (t_depth[clamp(c + int2(x, y) * 3, 0, hi)] > d * kOcclude) return true;
    }
    return false;
}

float own_motion_px(uint2 q)
{
    float d = depth_at(q);
    if (d <= 0.0) return 0.0;
    return length(object_motion(q, clip_of(q, d)) * float2(g_out_size));
}

[numthreads(8, 8, 1)]
void clear2_cs(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= g_out_size)) return;
    u_key2[id] = 0;
    u_index2[id] = 0;
}

// The history is a background layer, so when its pixels collide during reprojection the FARTHEST one must win
// (nearest-wins let a stored copy of the character overwrite the wall behind him every frame, so the wall was
// gone by the time it reappeared). Keys are inverted depth: larger = farther.
uint far_key(uint k) { return 0x7FFFFFFFu - (k & 0x7FFFFFFFu); }
float far_key_depth(uint k) { return asfloat(0x7FFFFFFFu - (k & 0x7FFFFFFFu)); }
bool far_close(uint winner, uint mine)
{
    return ((winner ^ mine) & kPrimary) == 0 && far_key_depth(mine) <= far_key_depth(winner) * (1.0 + kDepthTol);
}

[numthreads(8, 8, 1)]
void hist_scatter_cs(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= g_out_size) || (g_fill & 2) == 0) return;
    float d = u_hist_da[id];
    if (d <= 0.0) return;
    int2 base; float2 f; uint key;
    if (!project(id, d, g_p2c, 0.0, false, base, f, key)) return;
    key = far_key(key);
    [unroll] for (int sy = 0; sy < 2; ++sy)
    [unroll] for (int sx = 0; sx < 2; ++sx)
    {
        int2 t = base + int2(sx, sy);
        uint pk = key | (all(int2(sx, sy) == int2(f >= 0.5)) ? kPrimary : 0u);
        if (in_bounds(t)) InterlockedMax(u_key2[t], pk);
    }
}

[numthreads(8, 8, 1)]
void hist_index_cs(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= g_out_size) || (g_fill & 2) == 0) return;
    float d = u_hist_da[id];
    if (d <= 0.0) return;
    int2 base; float2 f; uint key;
    if (!project(id, d, g_p2c, 0.0, false, base, f, key)) return;
    key = far_key(key);
    uint me = linear_index(int2(id)) + 1;
    [unroll] for (int sy = 0; sy < 2; ++sy)
    [unroll] for (int sx = 0; sx < 2; ++sx)
    {
        int2 t = base + int2(sx, sy);
        uint pk = key | (all(int2(sx, sy) == int2(f >= 0.5)) ? kPrimary : 0u);
        if (in_bounds(t) && far_close(u_key2[t], pk)) InterlockedMax(u_index2[t], proximity(f - float2(sx, sy)) | me);
    }
}

// ---------------------------------------------------------------- kept-copy relight
// A surface revealed less than g_settle frames ago keeps its earlier copy (the game's frame there may still hold the
// character that uncovered it), and within the edge band next to a nearer surface nothing is stored either. In
// back-and-forth swings a wall is uncovered and covered again within those frames over and over, so its copy stays
// from before the swings began while the game's lighting moves on. Ground-truth dumps of such swings (2026-11-11
// 103059..103105): those copies were 7-13% darker than the frame showed for the same points, and the gap fill made of
// copies covered in the last 1-2 frames was 6-17% too dark - the character-shaped darker patch beside Leon.
// The copy keeps its detail but takes the brightness and colour the frame shows now: per 16x16 block, the ratio of the
// frame's colour to the stored copy's over the kept pixels outside the edge band (the same surface points, so no
// texture is mixed in), applied to every kept copy around it, per channel. On the dumps' kept copies this takes
// |frame - copy| from 0.09-0.16 to 0.03-0.05 (one global gain: 0.08-0.14). At most +15% (as the stored colour's
// rise limit: muzzle flashes) or -22% a frame.
static const uint kRlBlock = 16;
static const float kRlScale = 65536.0;   // colour sums in fixed point (1.0 = 100 nits; one pixel adds at most 64)
uint rl_bx() { return (g_out_size.x + kRlBlock - 1) / kRlBlock; }
uint rl_by() { return (g_out_size.y + kRlBlock - 1) / kRlBlock; }
// 16 uints per block: [0..6] kept copies: frame r g b, copy r g b, count; [8] flash test: long-visible surfaces sampled,
// [9] of those, brightened past the rise limit this frame
uint rl_addr(uint2 b) { return (b.y * rl_bx() + b.x) * 64u; }
// ... [10] exposure: luminance sum of the frame, [11] of the copies, [12] count (long-visible surfaces, every 2nd px)
// After the blocks: a 256-bin histogram of the blocks' log luminance change, then the frame's exposure change g.
uint rl_global() { return rl_bx() * rl_by() * 64u; }
static const float kExpBin = 0.002;
// seam dip buffer layout (moved up 2026-11-17: hair_blob reads the tile marks in the resolve)
static const uint kDipBins = 128u;
static const float kDipW = 0.005;
uint dip_base() { return rl_global() + 1056u; }
uint dip_res() { return dip_base() + 16u * kDipBins * 4u; }   // 16 medians (float), then 16 counts
uint dip_tw() { return (g_out_size.x + 7u) / 8u; }
uint dip_th() { return (g_out_size.y + 7u) / 8u; }
uint dip_tile_addr(int2 t) { return dip_res() + 128u + uint(t.y * int(dip_tw()) + t.x) * 4u; }   // 1: history fill in that 8x8 tile
uint mix_tile_addr(int2 t) { return dip_tile_addr(int2(0, 0)) + (dip_tw() * dip_th() + uint(t.y * int(dip_tw()) + t.x)) * 4u; }   // 1: landed depths span 1.5x
uint kt_n() { return dip_tw() * dip_th(); }
uint kt_base() { return mix_tile_addr(int2(0, 0)) + kt_n() * 4u; }
uint kt_raw_addr(int2 t) { return kt_base() + uint(t.y * int(dip_tw()) + t.x) * 4u; }                  // nearest landed depth
uint kt_dil_addr(int2 t) { return kt_base() + kt_n() * 4u + uint(t.y * int(dip_tw()) + t.x) * 8u; }   // ... over 3x3, 5x5 tiles
// local switch spread, coarse grid (2026-11-17): 8x8-block cells (mean change, count), in the old resolve-gate region
uint rlc_w() { return (rl_bx() + 7u) / 8u; }
uint rlc_h() { return (rl_by() + 7u) / 8u; }
uint rlc_addr(int2 c) { return kt_base() + uint(c.y * int(rlc_w()) + c.x) * 8u; }
uint rlm_addr(int2 c) { return kt_base() + 8192u + uint(c.y * int(rlc_w()) + c.x) * 8u; }   // regional relight: cell median, count (rl_region_cs)
uint dt_w() { return (g_low_size.x + 7u) / 8u; }
uint dt_h() { return (g_low_size.y + 7u) / 8u; }
bool dt_fits() { return dt_w() * dt_h() <= kt_n(); }   // the render-res tiles fit the space (render res <= output)
uint dt_base() { return kt_base() + kt_n() * 12u; }
uint dt_raw_addr(int2 t) { return dt_base() + uint(t.y * int(dt_w()) + t.x) * 8u; }                    // nearest, farthest depth
uint dt_dil_addr(int2 t) { return dt_base() + kt_n() * 8u + uint(t.y * int(dt_w()) + t.x) * 8u; }     // nearest 5x5, farthest 3x3
// edge-band gate (resample bit 30): the nearest depth within at least 16 texels of src (5x5 depth tiles) is not 10%
// nearer than its own, so in_edge_band(src) is false (neither of its tests can find anything) without its 56 depth
// loads. Tested in front of the call, not inside it: inlined into hist_resolve_cs several times it made that shader too
// large for the driver.
bool band_clear(int2 src)
{
    const float sd = depth_at(uint2(src));
    return (g_resample & 1073741824u) != 0 && sd > 0.0 && asfloat(u_rl.Load(dt_dil_addr(int2(low_of(uint2(src))) / 8))) <= sd * kOcclude;
}
// tile skip (2026-11-20): 8x8 tiles with a hole or a 1.5x landed depth span (mix_tiles_cs), then spread by 4 tiles
// (act_tiles_cs): only there can a fill pass change anything
uint act_raw_addr(int2 t) { return dt_base() + kt_n() * 16u + uint(t.y * int(dip_tw()) + t.x) * 4u; }
uint act_bw() { return (g_out_size.x + 31u) / 32u; }   // 32x32 px blocks (4x4 tiles)
uint act_bh() { return (g_out_size.y + 31u) / 32u; }
uint act_addr(int2 b) { return act_raw_addr(int2(0, 0)) + kt_n() * 4u + uint(b.y * int(act_bw()) + b.x) * 4u; }
uint act_count_addr() { return act_raw_addr(int2(0, 0)) + kt_n() * 8u; }   // tiles in the list; then the dispatch arguments (256, rows, 1)
uint act_list_addr(uint i) { return act_count_addr() + 16u + i * 4u; }    // the 8x8 tiles of marked blocks (x | y << 16)
// history -> target on tiles (resample bit 29): 8x8 tiles holding covered history (hist_resolve_cs), their list
uint cov_addr(int2 t) { return act_list_addr(kt_n()) + uint(t.y * int(dip_tw()) + t.x) * 4u; }
uint cov_count_addr() { return cov_addr(int2(0, 0)) + kt_n() * 4u; }
uint cov_list_addr(uint i) { return cov_count_addr() + 4u + i * 4u; }
// the speck pass: tiles where a speck test can fire (spk_tiles_cs), their count, then the list
uint spk_count_addr() { return cov_list_addr(kt_n()); }
uint spk_list_addr(uint i) { return spk_count_addr() + 4u + i * 4u; }
// a target pixel the history may be scattered to: all, or (bits 28 + 29) only the warp's marked blocks
bool tgt_tile(int2 t) { return (g_resample & 805306368u) != 805306368u || u_rl.Load(act_addr(t >> 5)) != 0u; }
bool tile_active(uint2 p) { return (g_resample & 268435456u) == 0 || u_rl.Load(act_addr(int2(p >> 5))) != 0u; }

[numthreads(64, 1, 1)]
void rl_clear_cs(uint3 id : SV_DispatchThreadID)
{
    if (id.x < 66u) u_rl.Store4(rl_global() + id.x * 16u, uint4(0, 0, 0, 0));
    if (id.x >= rl_bx() * rl_by()) return;
    [unroll] for (uint k = 0; k < 4; ++k) u_rl.Store4(id.x * 64u + k * 16u, uint4(0, 0, 0, 0));
}

// Exposure tracking. A covered copy keeps the brightness of the frame it was taken in while the game's exposure moves
// on: in two dumps of swings toward the lit stairs the scene brightened 4-5% a frame and the gap's copies, covered
// 1-3 frames, came out 12-34% darker than the game (7-9% darker than the visible background around them). Each real
// frame: per 16 px block, the luminance change of the surfaces visible the last 4+ frames (ratio of sums, so the
// copies' resampling blur does not bias it), the median over the blocks (a light switched on, a specular glint or the
// edge band only moves a few blocks), and every covered copy takes it. Changes under 0.4% are left out, so noise does
// not walk the copies; at most 10% a frame.
[numthreads(64, 1, 1)]
void exp_hist_cs(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= rl_bx() * rl_by() || (g_fill & 1048576) == 0) return;
    const uint a = id.x * 64u;
    if (u_rl.Load(a + 48u) < 16u) return;
    const float r = log(max(float(u_rl.Load(a + 40u)), 1.0)) - log(max(float(u_rl.Load(a + 44u)), 1.0));
    const int bin = clamp(int(floor(r / kExpBin)) + 128, 0, 255);
    uint o;
    u_rl.InterlockedAdd(rl_global() + uint(bin) * 4u, 1u, o);
}
[numthreads(1, 1, 1)]
void exp_median_cs(uint3 id : SV_DispatchThreadID)
{
    const uint gb = rl_global();
    uint total = 0;
    [loop] for (uint i = 0; i < 256u; ++i) total += u_rl.Load(gb + i * 4u);
    float g = 0.0;
    if (total >= 64u)
    {
        const uint mid = (total + 1u) / 2u;
        uint acc = 0, b = 0;
        [loop] for (b = 0; b < 256u; ++b)
        {
            acc += u_rl.Load(gb + b * 4u);
            if (acc >= mid) break;
        }
        g = (float(int(b) - 128) + 0.5) * kExpBin;
        if (abs(g) < 0.004) g = 0.0;
        g = clamp(g, -0.1, 0.1);
    }
    u_rl.Store(gb + 1024u, asuint(g));
    u_rl.Store(gb + 1028u, total);
}

// Per block, before hist_resolve_cs: (1) the pixels it is about to keep an earlier copy for (same tests, same order),
// outside the edge band: the frame's colour and the copy's, for rl_apply; (2) for the rise limit's flash test, every
// 2nd pixel each way of the surfaces that were on screen the last 4+ frames: how many, and how many of them brightened
// past the limit this frame (flash_near).
void hist_measure_px(uint2 id, uint wgt)   // wgt: what one kept-copy sample counts for (4 when only even pixels are read)
{
    if (any(id >= g_out_size) || (g_fill & (262144 | 524288 | 1048576)) == 0 || in_bar(id)) return;
    const uint idx = (g_fill & 2) != 0 ? u_index2[id] : 0u;
    if (idx == 0) return;
    const float d = max(depth_at(id), kSky);
    const float hd = far_key_depth(u_key2[id]);
    if (hd * kOcclude < d || abs(hd - d) > d * 0.05) return;        // covered now, or not this surface
    const float4 h = sample_history(id, from_index(idx - 1));
    const float3 c = h.rgb;
    const float3 f = hist_lin(t_hud[id].rgb);
    const uint a = rl_addr(id / kRlBlock);
    uint o;
    // (g_resample bit 22, 2026-11-18) Only copies that are last frame's colour say how the light changed: a kept copy (edge
    // band, settling) or one held back by the rise limit is off from the frame by the same amount every frame, and the
    // covered copies took that "change" every frame - beside a character standing still they ran away to white (up to
    // the fp16 limit) or black, the trail when he moved (ladder burst 2026-11-18 115335: 30-57 thousand covered copies
    // above 10000 nits). The flash test leaves out kept copies; the exposure / local-switch sums take fresh, trusted ones.
    const bool fresh_only = (g_resample & 4194304u) != 0;
    if ((g_fill & (524288 | 1048576)) != 0 && all((id & 1u) == 0u) && !h_covered(h.a) && h_count(h.a) >= 4.0 && !(fresh_only && h_kept(h.a)) && own_motion_px(id) < kStaticPx)
    {
        if ((g_fill & 524288) != 0)
        {
            u_rl.InterlockedAdd(a + 32u, 1u, o);
            if (any(f > c * 1.15 + 0.01)) u_rl.InterlockedAdd(a + 36u, 1u, o);
        }
        const float lf = dot(f, float3(0.2627, 0.6780, 0.0593));
        const float lc = dot(c, float3(0.2627, 0.6780, 0.0593));
        if ((g_fill & 1048576) != 0 && lf > 0.003 && lc > 0.003 && (!fresh_only || (h_fresh(h.a) && h_trusted(h.a))))   // exposure tracking (exp_hist_cs)
        {
            u_rl.InterlockedAdd(a + 40u, uint(min(lf, 64.0) * 16384.0), o);
            u_rl.InterlockedAdd(a + 44u, uint(min(lc, 64.0) * 16384.0), o);
            u_rl.InterlockedAdd(a + 48u, 1u, o);
        }
    }
    if ((g_fill & 262144) == 0) return;
    const float streak = h_covered(h.a) ? 1.0 : h_count(h.a) + 1.0;
    if (!h_trusted(h.a) || streak >= g_settle) return;              // not a kept copy
    if (own_motion_px(id) >= kStaticPx) return;
    bool in_band = false;                                            // edge band: the frame may hold the nearer thing
    [branch] if (!band_clear(int2(id))) in_band = in_edge_band(int2(id));
    if (in_band) return;
    if (c.r + c.g + c.b < 0.01 || f.r + f.g + f.b < 0.01) return;    // under ~0.3 nit
    const uint3 fi = uint3(min(clamp(f, c * 0.5, c * 2.0), 64.0) * kRlScale);   // one stray pixel cannot swing a block
    const uint3 ci = uint3(min(c, 64.0) * kRlScale);
    u_rl.InterlockedAdd(a, fi.r * wgt, o);
    u_rl.InterlockedAdd(a + 4u, fi.g * wgt, o);
    u_rl.InterlockedAdd(a + 8u, fi.b * wgt, o);
    u_rl.InterlockedAdd(a + 12u, ci.r * wgt, o);
    u_rl.InterlockedAdd(a + 16u, ci.g * wgt, o);
    u_rl.InterlockedAdd(a + 20u, ci.b * wgt, o);
    u_rl.InterlockedAdd(a + 24u, wgt, o);
}
[numthreads(8, 8, 1)]
void hist_measure_cs(uint2 id : SV_DispatchThreadID) { hist_measure_px(id, 1u); }          // every pixel
[numthreads(8, 8, 1)]
void hist_measure_h_cs(uint2 id : SV_DispatchThreadID) { hist_measure_px(id * 2u, 4u); }   // one thread per 2x2 pixels: the even ones

// A kept copy c at pixel p, relit by the block ratios around it (tent over 1.5 blocks, each block weighted by how many
// kept pixels it measured); faded out where the measurements thin out, unchanged where there are none.
float3 rl_apply(uint2 p, float3 c)
{
    if ((g_fill & 262144) == 0) return c;
    const int2 nb = int2(rl_bx(), rl_by());
    const float2 bp = (float2(p) + 0.5) / float(kRlBlock) - 0.5;
    const int2 b0 = int2(floor(bp));
    float3 lg = 0;
    float wsum = 0;
    [unroll] for (int y = -1; y <= 2; ++y)
    [unroll] for (int x = -1; x <= 2; ++x)
    {
        const int2 b = b0 + int2(x, y);
        const float2 dd = abs(bp - float2(b));
        float wt = max(0.0, 1.0 - dd.x / 1.5) * max(0.0, 1.0 - dd.y / 1.5);
        if (wt <= 0.0 || any(b < 0) || any(b >= nb)) continue;
        const uint a = rl_addr(uint2(b));
        const uint n = u_rl.Load(a + 24u);
        if (n < 8u) continue;
        wt *= min(float(n) / 64.0, 1.0);
        const float3 rf = float3(u_rl.Load3(a)), rc = float3(u_rl.Load3(a + 12u));
        if ((g_resample & 33554432u) != 0)   // one luminance gain: per-channel gains compounded into coloured copies
        {
            const float3 kl = float3(0.2627, 0.6780, 0.0593);
            lg += wt * (log(max(dot(rf, kl), 1.0)) - log(max(dot(rc, kl), 1.0))).xxx;
        }
        else lg += wt * (log(max(rf, 1.0)) - log(max(rc, 1.0)));
        wsum += wt;
    }
    if (wsum < 0.1) return c;
    return c * exp(clamp(lg / wsum, -0.25, 0.14) * saturate(wsum * 2.0));
}

// The rise limit's flash test: of the long-visible surfaces sampled in the 3x3 blocks around p, at least a quarter
// brightened past the limit this frame. Without a flash only a few percent do (specular glints, noise).
bool flash_near(uint2 p)
{
    const int2 nb = int2(rl_bx(), rl_by());
    const int2 b = int2(p / kRlBlock);
    uint n = 0, nbright = 0;
    [unroll] for (int y = -1; y <= 1; ++y)
    [unroll] for (int x = -1; x <= 1; ++x)
    {
        const int2 q = b + int2(x, y);
        if (any(q < 0) || any(q >= nb)) continue;
        const uint2 v = u_rl.Load2(rl_addr(uint2(q)) + 32u);
        n += v.x;
        nbright += v.y;
    }
    return n >= 16u && nbright * 4u >= n;
}

// Band copies follow the light (g_resample bit 21, 2026-11-18). In the edge band the history keeps an older copy (the
// frame there may hold the character's edge); rl_apply relit it from blocks that measure copies just revealed - while
// he stands still there are none (only 21-22 % of the band's blocks had enough in three F4 dumps), so the copy kept
// the lighting of the moment he arrived (the flashlight's brightness...) and the trailing gap and the fringe swap
// showed it as an outline. Now it takes this frame's change of the same surface just outside the band: up to 3 of the
// 8 directions, 16 px out (11 diagonally), whose pixel is this surface, outside the band, not moving and settled (its
// stored copy is last frame's frame): mean frame / mean copy, at most +-0.25 in log per frame. None: rl_apply.
float3 band_follow(int2 p, float d, float3 c)
{
    static const int2 dirs[8] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1), int2(1, 1), int2(-1, 1), int2(1, -1), int2(-1, -1) };
    const float3 kLum = float3(0.2627, 0.6780, 0.0593);
    float sf = 0.0, sc = 0.0;
    int got = 0;
    [loop] for (int k = 0; k < 8 && got < 3; ++k)
    {
        const int2 q = p + dirs[k] * (k < 4 ? 16 : 11);
        if (!in_bounds(q)) continue;
        const float dq = depth_at(uint2(q));
        if (dq <= 0.0 || abs(dq - d) > d * 0.05) continue;          // not this surface
        const uint iq = (g_fill & 2) != 0 ? u_index2[q] : 0u;
        if (iq == 0) continue;
        if (abs(far_key_depth(u_key2[q]) - dq) > dq * 0.05) continue;   // its copy is another surface
        const float4 hh = sample_history(uint2(q), from_index(iq - 1));
        if (h_covered(hh.a) || h_count(hh.a) < g_settle) continue;   // just revealed: its copy may be an older kept one
        if ((g_resample & 4194304u) != 0 && !h_fresh(hh.a)) continue;   // kept or held back: not last frame's colour
        if (own_motion_px(uint2(q)) >= kStaticPx) continue;
        if (in_edge_band(q)) continue;                              // a kept band copy itself
        const float lf = dot(hist_lin(t_hud[q].rgb), kLum), lc = dot(hh.rgb, kLum);
        if (lf < 0.003 || lc < 0.003) continue;                     // under ~0.3 nit
        sf += lf;
        sc += lc;
        ++got;
    }
    if (got == 0) return rl_apply(uint2(p), c);
    return c * exp(clamp(log(sf / sc), -0.25, 0.25));
}

[numthreads(8, 8, 1)]
void hist_resolve_cs(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= g_out_size)) return;
    if (in_bar(id)) { u_hist_b[id] = 0; u_hist_db[id] = 0; return; }   // the border is not background
    float d = max(depth_at(id), kSky);
    uint idx = (g_fill & 2) != 0 ? u_index2[id] : 0u;
    float4 h = 0;
    float hd = 0;
    if (idx != 0)
    {
        hd = far_key_depth(u_key2[id]);
        h = sample_history(id, from_index(idx - 1));
        const float age = h_covered(h.a) ? h_count(h.a) : 0.0;
        if (hd * kOcclude < d && age < kMaxAge)          // reversed-Z: smaller = farther, i.e. covered now
        {
            float eg = (g_fill & 1048576) != 0 ? asfloat(u_rl.Load(rl_global() + 1024u)) : 0.0;   // exp_median_cs
            if ((g_resample & 16777216u) != 0 && (g_fill & 1048576) != 0)   // regional relight (rl_region_cs)
            {
                const int2 rgn = int2(rlc_w(), rlc_h());
                const float2 rgp = (float2(id) + 0.5) / 128.0 - 0.5;
                const int2 rg0 = int2(floor(rgp));
                const float2 rgf = rgp - float2(rg0);
                float rs = 0.0, rw = 0.0;
                [unroll] for (int rj = 0; rj < 4; ++rj)
                {
                    const int2 ro = int2(rj & 1, rj >> 1);
                    const int2 rgc = rg0 + ro;
                    if (any(rgc < 0) || any(rgc >= rgn)) continue;
                    const uint2 rv = u_rl.Load2(rlm_addr(rgc));
                    if (rv.y < 16u) continue;
                    const float rwt = (ro.x != 0 ? rgf.x : 1.0 - rgf.x) * (ro.y != 0 ? rgf.y : 1.0 - rgf.y);
                    rs += rwt * asfloat(rv.x);
                    rw += rwt;
                }
                if (rw > 1e-4)
                {
                    const float rlr = rs / rw;
                    if (abs(rlr - eg) > 0.01) eg = lerp(eg, clamp(rlr, -1.6, 1.6), saturate(rw * 2.0));
                }
            }
            float3 hcv = eg != 0.0 ? h.rgb * exp(eg) : h.rgb;
            if ((g_resample & 4194304u) != 0) hcv = min(hcv, 100.0);   // the frame never holds more than 10000 nits
            u_hist_b[id] = float4(hcv, h_code(true, age + 1.0, h_trusted(h.a)));
            u_hist_db[id] = hd;
            if ((g_resample & 536870912u) != 0) u_rl.Store(cov_addr(int2(id >> 3)), 1u);   // covered history in this tile
            return;
        }
    }
    if (own_motion_px(id) < kStaticPx && !screen_locked(id))   // (a scope overlay is not background)
    {
        const bool same = idx != 0 && abs(hd - d) <= d * 0.05;   // last frame's history here is this same surface
        // streak = frames since this surface was revealed from behind something nearer. Right after that the game's
        // own temporal filter (DLSS / ray reconstruction) still blends in what uncovered it, so for g_settle frames an
        // earlier copy is kept. A surface that comes in from off screen has nothing blended in and settles in 2 frames
        // (with fast turns, 160-500 px a frame, it reaches the character within ~5 frames and must be usable by then).
        float streak;
        if (same) streak = h_covered(h.a) ? 1.0 : h_count(h.a) + 1.0;
        else
        {
            float4 pc = mul(clip_of(id, d), g_c2p);
            float2 puv = pc.w > 1e-6 ? uv_of_clip(pc) : float2(-1, -1);
            const bool was_on_screen = all(puv >= 0.0) && all(puv <= 1.0);
            streak = was_on_screen ? 1.0 : max(g_settle - 1.0, 1.0);
        }
        streak = min(streak, 255.0);
        // Next to something nearer the game's colour may hold that thing: within ~6 px of any nearer surface (blended
        // edge pixels) and within ~28 px of a much nearer one (a character in front of distant background: hair fringes
        // reach 10-20 px past the render-res depth edge; g_margin, see in_edge_band). Never store it there; keep the
        // earlier copy of this surface (taken further away) if there is one, else store nothing (the gap is filled from
        // around it).
        if (!band_clear(int2(id)) && in_edge_band(int2(id)))
        {
            if (same)
            {
                float3 bc = (g_resample & 2097152u) != 0 ? band_follow(int2(id), d, h.rgb) : rl_apply(id, h.rgb);
                if ((g_resample & 4194304u) != 0) bc = min(bc, 100.0);
                u_hist_b[id] = float4(bc, h_code_vis(streak, h_trusted(h.a), kKeptMark));
                u_hist_db[id] = d;
            }
            else
            {
                u_hist_b[id] = 0;
                u_hist_db[id] = 0;
            }
            return;
        }
        // just revealed and the earlier copy is a settled one: keep it until the game's frame here settles too (its
        // detail; its brightness and colour follow the frame: rl_apply)
        const bool keep = same && h_trusted(h.a) && streak < g_settle;
        float3 c = keep ? rl_apply(id, h.rgb) : hist_lin(t_hud[id].rgb);
        // A muzzle flash lights the wall (and its fire, which writes no depth, sits on the wall) for a frame or two; stored
        // as the wall's colour it came back as fire-coloured gaps once the arms settled over it. The stored colour may
        // brighten by at most 15% (+1 nit) per frame, per channel; it darkens freely. (A lamp switched on still arrives,
        // over some frames.) With g_fill 524288 only where a flash lights the area (flash_near). Applied everywhere,
        // the limit held back 17-32% of the surfaces revealed each frame (their copies, from before they were covered,
        // were darker than the frame) and 5-14% of all visible ones; and since darkening is never held back, the copies
        // of a wall uncovered and covered again in back-and-forth swings ratcheted down: copies covered 1-2 frames
        // earlier filled the gap 13-31% too dark (settle 1; ground-truth dumps 2026-11-11 103059..203626).
        bool held = false;
        if ((g_fill & 16384) != 0 && same && !keep && h_trusted(h.a) && any(c > h.rgb * 1.15 + 0.01) &&
            ((g_fill & 524288) == 0 || flash_near(id)))
        {
            c = min(c, h.rgb * 1.15 + 0.01);
            held = true;
        }
        if (keep && (g_resample & 4194304u) != 0) c = min(c, 100.0);
        const bool trusted = keep || streak >= g_settle;
        u_hist_b[id] = float4(c, h_code_vis(streak, trusted, keep ? kKeptMark : (held ? kHeldMark : 0.0)));
        u_hist_db[id] = d;
        return;
    }
    u_hist_b[id] = 0;
    u_hist_db[id] = 0;
}
// ---- history resolve with real branches: BEGIN copy (port_hist_branch_edit.py) ----
// One output of the history resolve; vfy: compare with what hist_resolve_cs stored instead, bright red where it differs.
void hist_out(uint2 id, float4 c, float dd, bool vfy)
{
    if (vfy)
    {
        const float4 w = u_hist_b[id];
        if (u_hist_db[id] != dd || any(abs(w - c) > 0.01 * (abs(c) + 0.5))) u_hist_b[id] = float4(100.0, 0, 0, w.a);
        return;
    }
    u_hist_b[id] = c;
    u_hist_db[id] = dd;
}
void hist_resolve_b(uint2 id, bool vfy)   // COPY of hist_resolve_cs with real branches (port_hist_branch_edit.py)
{
    if (any(id >= g_out_size)) return;
    if (in_bar(id)) { hist_out(id, 0, 0, vfy); return; }   // the border is not background
    float d = max(depth_at(id), kSky);
    uint idx = (g_fill & 2) != 0 ? u_index2[id] : 0u;
    float4 h = 0;
    float hd = 0;
    if (idx != 0)
    {
        hd = far_key_depth(u_key2[id]);
        h = sample_history(id, from_index(idx - 1));
        const float age = h_covered(h.a) ? h_count(h.a) : 0.0;
        if (hd * kOcclude < d && age < kMaxAge)          // reversed-Z: smaller = farther, i.e. covered now
        {
            float eg = (g_fill & 1048576) != 0 ? asfloat(u_rl.Load(rl_global() + 1024u)) : 0.0;   // exp_median_cs
            if ((g_resample & 16777216u) != 0 && (g_fill & 1048576) != 0)   // regional relight (rl_region_cs)
            {
                const int2 rgn = int2(rlc_w(), rlc_h());
                const float2 rgp = (float2(id) + 0.5) / 128.0 - 0.5;
                const int2 rg0 = int2(floor(rgp));
                const float2 rgf = rgp - float2(rg0);
                float rs = 0.0, rw = 0.0;
                [unroll] for (int rj = 0; rj < 4; ++rj)
                {
                    const int2 ro = int2(rj & 1, rj >> 1);
                    const int2 rgc = rg0 + ro;
                    if (any(rgc < 0) || any(rgc >= rgn)) continue;
                    const uint2 rv = u_rl.Load2(rlm_addr(rgc));
                    if (rv.y < 16u) continue;
                    const float rwt = (ro.x != 0 ? rgf.x : 1.0 - rgf.x) * (ro.y != 0 ? rgf.y : 1.0 - rgf.y);
                    rs += rwt * asfloat(rv.x);
                    rw += rwt;
                }
                if (rw > 1e-4)
                {
                    const float rlr = rs / rw;
                    if (abs(rlr - eg) > 0.01) eg = lerp(eg, clamp(rlr, -1.6, 1.6), saturate(rw * 2.0));
                }
            }
            float3 hcv = eg != 0.0 ? h.rgb * exp(eg) : h.rgb;
            if ((g_resample & 4194304u) != 0) hcv = min(hcv, 100.0);   // the frame never holds more than 10000 nits
            hist_out(id, float4(hcv, h_code(true, age + 1.0, h_trusted(h.a))), hd, vfy);
            if ((g_resample & 536870912u) != 0) u_rl.Store(cov_addr(int2(id >> 3)), 1u);   // covered history in this tile
            return;
        }
    }
    if (own_motion_px(id) < kStaticPx && !screen_locked(id))   // (a scope overlay is not background)
    {
        const bool same = idx != 0 && abs(hd - d) <= d * 0.05;   // last frame's history here is this same surface
        // streak = frames since this surface was revealed from behind something nearer. Right after that the game's
        // own temporal filter (DLSS / ray reconstruction) still blends in what uncovered it, so for g_settle frames an
        // earlier copy is kept. A surface that comes in from off screen has nothing blended in and settles in 2 frames
        // (with fast turns, 160-500 px a frame, it reaches the character within ~5 frames and must be usable by then).
        float streak;
        if (same) streak = h_covered(h.a) ? 1.0 : h_count(h.a) + 1.0;
        else
        {
            float4 pc = mul(clip_of(id, d), g_c2p);
            float2 puv = pc.w > 1e-6 ? uv_of_clip(pc) : float2(-1, -1);
            const bool was_on_screen = all(puv >= 0.0) && all(puv <= 1.0);
            streak = was_on_screen ? 1.0 : max(g_settle - 1.0, 1.0);
        }
        streak = min(streak, 255.0);
        // Next to something nearer the game's colour may hold that thing: within ~6 px of any nearer surface (blended
        // edge pixels) and within ~28 px of a much nearer one (a character in front of distant background: hair fringes
        // reach 10-20 px past the render-res depth edge; g_margin, see in_edge_band). Never store it there; keep the
        // earlier copy of this surface (taken further away) if there is one, else store nothing (the gap is filled from
        // around it).
        bool in_band = false;
        [branch] if (!band_clear(int2(id))) in_band = in_edge_band(int2(id));
        [branch] if (in_band)
        {
            if (same)
            {
                float3 bc;
                [branch] if ((g_resample & 2097152u) != 0) bc = band_follow(int2(id), d, h.rgb);
                else bc = rl_apply(id, h.rgb);
                if ((g_resample & 4194304u) != 0) bc = min(bc, 100.0);
                hist_out(id, float4(bc, h_code_vis(streak, h_trusted(h.a), kKeptMark)), d, vfy);
            }
            else
            {
                hist_out(id, 0, 0, vfy);
            }
            return;
        }
        // just revealed and the earlier copy is a settled one: keep it until the game's frame here settles too (its
        // detail; its brightness and colour follow the frame: rl_apply)
        const bool keep = same && h_trusted(h.a) && streak < g_settle;
        float3 c;
        [branch] if (keep) c = rl_apply(id, h.rgb);
        else c = hist_lin(t_hud[id].rgb);
        // A muzzle flash lights the wall (and its fire, which writes no depth, sits on the wall) for a frame or two; stored
        // as the wall's colour it came back as fire-coloured gaps once the arms settled over it. The stored colour may
        // brighten by at most 15% (+1 nit) per frame, per channel; it darkens freely. (A lamp switched on still arrives,
        // over some frames.) With g_fill 524288 only where a flash lights the area (flash_near). Applied everywhere,
        // the limit held back 17-32% of the surfaces revealed each frame (their copies, from before they were covered,
        // were darker than the frame) and 5-14% of all visible ones; and since darkening is never held back, the copies
        // of a wall uncovered and covered again in back-and-forth swings ratcheted down: copies covered 1-2 frames
        // earlier filled the gap 13-31% too dark (settle 1; ground-truth dumps 2026-11-11 103059..203626).
        bool held = false;
        bool hold = (g_fill & 16384) != 0 && same && !keep && h_trusted(h.a) && any(c > h.rgb * 1.15 + 0.01);
        [branch] if (hold && (g_fill & 524288) != 0) hold = flash_near(id);
        if (hold)
        {
            c = min(c, h.rgb * 1.15 + 0.01);
            held = true;
        }
        if (keep && (g_resample & 4194304u) != 0) c = min(c, 100.0);
        const bool trusted = keep || streak >= g_settle;
        hist_out(id, float4(c, h_code_vis(streak, trusted, keep ? kKeptMark : (held ? kHeldMark : 0.0))), d, vfy);
        return;
    }
    hist_out(id, 0, 0, vfy);
}
[numthreads(8, 8, 1)]
void hist_resolve_b_cs(uint2 id : SV_DispatchThreadID) { hist_resolve_b(id, false); }
[numthreads(8, 8, 1)]
void hist_resolve_bv_cs(uint2 id : SV_DispatchThreadID) { hist_resolve_b(id, true); }   // verify against hist_resolve_cs
// ---- history resolve with real branches: END copy ----

void tgt_scatter_px(uint2 id)
{
    if (any(id >= g_out_size)) return;
    float d = u_hist_db[id];
    // Only covered background (age >= 1) may fill holes: a history pixel that is visible this frame was
    // already placed by the warp itself, so a hole where it would land means that surface moved away.
    if (d <= 0.0 || u_hist_b[id].a < 0.5) return;
    int2 base; float2 f; uint key;
    if (!project(id, d, warp_m(), 0.0, false, base, f, key)) return;
    [unroll] for (int sy = 0; sy < 2; ++sy)
    [unroll] for (int sx = 0; sx < 2; ++sx)
    {
        int2 t = base + int2(sx, sy);
        uint pk = key | (strong_tap(id, int2(sx, sy) - int2(f >= 0.5), true) ? kPrimary : 0u);
        if (in_bounds(t) && tgt_tile(t)) InterlockedMax(u_key2[t], pk);
    }
}
[numthreads(8, 8, 1)]
void tgt_scatter_cs(uint2 id : SV_DispatchThreadID) { tgt_scatter_px(id); }   // every history pixel
[numthreads(8, 8, 1)]
void tgt_scatter_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // only the tiles holding covered history (ExecuteIndirect)
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(cov_count_addr())) return;
    const uint t = u_rl.Load(cov_list_addr(i));
    tgt_scatter_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy);
}

void tgt_index_px(uint2 id)
{
    if (any(id >= g_out_size)) return;
    float d = u_hist_db[id];
    // Only covered background (age >= 1) may fill holes: a history pixel that is visible this frame was
    // already placed by the warp itself, so a hole where it would land means that surface moved away.
    if (d <= 0.0 || u_hist_b[id].a < 0.5) return;
    int2 base; float2 f; uint key;
    if (!project(id, d, warp_m(), 0.0, false, base, f, key)) return;
    uint me = linear_index(int2(id)) + 1;
    [unroll] for (int sy = 0; sy < 2; ++sy)
    [unroll] for (int sx = 0; sx < 2; ++sx)
    {
        int2 t = base + int2(sx, sy);
        uint pk = key | (strong_tap(id, int2(sx, sy) - int2(f >= 0.5), true) ? kPrimary : 0u);
        if (in_bounds(t) && tgt_tile(t) && depth_close(u_key2[t], pk)) InterlockedMax(u_index2[t], proximity(f - float2(sx, sy)) | me);
    }
}
[numthreads(8, 8, 1)]
void tgt_index_cs(uint2 id : SV_DispatchThreadID) { tgt_index_px(id); }   // every history pixel
[numthreads(8, 8, 1)]
void tgt_index_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // only the tiles holding covered history (ExecuteIndirect)
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(cov_count_addr())) return;
    const uint t = u_rl.Load(cov_list_addr(i));
    tgt_index_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy);
}

// A wide hole (nothing landed within 8 px) used to take the history whatever was around it. Between two nearer
// surfaces of one character - an arm swung up across the coat uncovers coat the history never held, while the history
// holds the wall far behind him - that showed as a wall-coloured slit across the coat (with a wall-coloured refill
// along its edges). March 8 directions (4..64 px) to the hole's edge: an edge pixel of the history's own surface (not
// 10% nearer) means the hole opens onto that background: history. Edges on two nearer layers close together in depth
// (the nearest 2% to 25% nearer than the farthest: arm and coat; not a character and a prop well behind him): the hole
// reveals the farther one, as history_behind's rule for narrow holes does: no history, the neighbour fill takes it.
// One nearer surface only, or nothing within reach: history, as before.
static const float kSelfLayer = 1.25;
static const int2 kWideDirs[8] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1), int2(1, 1), int2(-1, 1), int2(1, -1), int2(-1, -1) };
bool wide_hole_history(int2 p, float hd)
{
    if ((g_fill & 1024) == 0) return true;
    float nearest = 0, farthest = 3.4e38;
    bool hit[8];
    YG_DIR for (int k = 0; k < 8; ++k)
    {
        hit[k] = false;
        // (g_fill 2097152: reaching 256 px - a fast swing opens gaps 100-300 px wide beside the character)
        [loop] for (int s = 4; s <= ((g_fill & 2097152) != 0 ? 256 : 64); s += (s < 64 ? 4 : 8))
        {
            int2 q = p + kWideDirs[k] * s;
            if (!in_bounds(q)) break;
            if (u_index[q] == 0) continue;
            const float d = key_depth(u_key[q]);
            if (d <= hd * kOcclude) return true;                        // the history's own surface at the edge
            nearest = max(nearest, d);
            farthest = min(farthest, d);
            hit[k] = (g_resample & 131072u) == 0 || s <= 128;   // (bit 17) enclosing parts within 128 px
            break;
        }
    }
    const bool layers = nearest > farthest * 1.02 && nearest <= farthest * kSelfLayer;
    // (resample bit 6) the arm's hole is enclosed by the character: its layers on two opposite sides. A void beside him,
    // open on one side, keeps the history (2026-11-17: the "axe blade" of edge fill beside Leon's coat, black holes)
    if ((g_resample & 64u) != 0)
        return !(layers && ((hit[0] && hit[1]) || (hit[2] && hit[3]) || (hit[4] && hit[7]) || (hit[5] && hit[6])));
    return !layers;
}

// Landed pixels on opposite sides of p within 8 px (along one of 4 axes): p is in a crack inside a surface, not at
// the edge of a wide gap.
bool landed_enclose(int2 p)
{
    bool side[8];
    [unroll] for (int k = 0; k < 8; ++k)
    {
        side[k] = false;
        [unroll] for (int s = 2; s <= 8; s += 2)
        {
            const int2 q = p + kWideDirs[k] * s;
            if (in_bounds(q) && u_index[q] != 0) side[k] = true;
        }
    }
    return (side[0] && side[1]) || (side[2] && side[3]) || (side[4] && side[7]) || (side[5] && side[6]);
}

// A hole next to a depth edge is a disocclusion: only history behind the nearer side may fill it
// (otherwise a stored copy of the occluder itself would show up as a ghost).
bool history_behind(int2 p, float hd)
{
    float nearest = 0, farthest = 3.4e38;
    [loop] for (int y = -4; y <= 4; ++y)
    [loop] for (int x = -4; x <= 4; ++x)
    {
        int2 q = p + int2(x, y) * 2;
        if (!in_bounds(q) || u_index[q] == 0) continue;
        float k = key_depth(u_key[q]);
        nearest = max(nearest, k);
        farthest = min(farthest, k);
    }
    if (nearest <= 0.0) return wide_hole_history(p, hd);               // nothing landed around: wide hole
    // If a surface lies between the occluder and the history (e.g. the shirt between a coat lapel and the wall
    // stored behind Leon), the hole reveals that surface, not the far history: let the neighbour fill take it.
    float near2 = 0, far2 = 3.4e38;
    [loop] for (int y2 = -6; y2 <= 6; ++y2)
    [loop] for (int x2 = -6; x2 <= 6; ++x2)
    {
        int2 q = p + int2(x2, y2) * 4;                                 // ~24 output pixels around
        if (!in_bounds(q) || u_index[q] == 0) continue;
        float k = key_depth(u_key[q]);
        near2 = max(near2, k);
        far2 = min(far2, k);
    }
    if (near2 > far2 * 1.02 && far2 > hd * kOcclude) return false;
    // No depth edge around: a gap in that same surface takes the history; a crack inside a nearer surface (hair, a
    // coat: everything around is far in front of the stored background) must not show the wall behind it.
    // g_fill 2097152: the two tests below are for a crack inside a surface (hair, a coat: everything around it far in front
    // of the stored background), which has that surface on both sides. Within 8 px of a character's outline at the edge
    // of a wide gap the window sees only the character, so they threw away the wall the gap opens onto, and the edge
    // fill there took the character's colours: in two ground-truth dumps of swings beside Leon (2026-11-12 030807 /
    // 030949) the history had the right surface for 89-99% of the edge-filled pixels next to him, which came out 19-36%
    // too dark (history there: -4..-6%). Landed on one side only: keep the history. 100 samples at 120 fps: right
    // history kept 79.1% -> 87.0%, history of a nearer surface kept 5.8% -> 7.7%; in 8 dumps of swings the edge-filled
    // pixels' error 2-21% lower, none higher.
    if ((g_fill & 2097152) != 0 && !landed_enclose(p)) return true;
    if (nearest <= farthest * 1.05) return hd * kOcclude >= farthest;
    return hd < nearest * (1.0 - 4.0 * kDepthTol);                     // must lie behind the occluder
}

// Hole with no history of its own (a gap inside the stored background, e.g. where a silhouette edge moved
// without anything known behind it): average the farthest covered history around it, on a 9x9 grid with
// spacing st. Never uses the current frame's pixels, which next to a character are the character.
bool history_fill_at(int2 p, int st, out float3 c, out float hdep)
{
    c = 0;
    hdep = 0;
    float farthest = 3.4e38;
    [loop] for (int y = -4; y <= 4; ++y)
    [loop] for (int x = -4; x <= 4; ++x)
    {
        int2 q = p + int2(x, y) * st;
        if (!in_bounds(q) || u_index2[q] == 0) continue;
        farthest = min(farthest, key_depth(u_key2[q]));
    }
    if (farthest >= 3.4e38 || !history_behind(p, farthest)) return false;
    hdep = farthest;
    float wsum = 0;
    [loop] for (int y2 = -4; y2 <= 4; ++y2)
    [loop] for (int x2 = -4; x2 <= 4; ++x2)
    {
        int2 q = p + int2(x2, y2) * st;
        if (!in_bounds(q) || u_index2[q] == 0) continue;
        if (key_depth(u_key2[q]) > farthest * 1.05 + 1e-7) continue;
        float w = 1.0 / (1.0 + x2 * x2 + y2 * y2);
        c += u_hist_b[from_index(u_index2[q] - 1)].rgb * w;
        wsum += w;
    }
    c = hist_enc(c / wsum);
    return true;
}
// hdep: depth of the history it was filled from (the farthest around)
bool history_fill(int2 p, out float3 c, out float hdep)
{
    if (history_fill_at(p, 1, c, hdep)) return true;
    return history_fill_at(p, 3, c, hdep);
}

// Catmull-Rom (sharp bicubic) at a position in pixels; 16 loads, edges clamped.
float3 catmull_rom(float2 pos)
{
    float2 p = pos - 0.5;
    float2 i = floor(p);
    float2 t = p - i;
    float2 w0 = t * (-0.5 + t * (1.0 - 0.5 * t));
    float2 w1 = 1.0 + t * t * (-2.5 + 1.5 * t);
    float2 w2 = t * (0.5 + t * (2.0 - 1.5 * t));
    float2 w3 = t * t * (-0.5 + 0.5 * t);
    float wx[4] = { w0.x, w1.x, w2.x, w3.x };
    float wy[4] = { w0.y, w1.y, w2.y, w3.y };
    float3 c = 0;
    int2 hi = int2(g_out_size) - 1;
    [unroll] for (int y = 0; y < 4; ++y)
    [unroll] for (int x = 0; x < 4; ++x)
        c += t_hud[clamp(int2(i) + int2(x - 1, y - 1), 0, hi)].rgb * (wx[x] * wy[y]);
    // Catmull-Rom can overshoot at hard edges; keep within the 2x2 neighbourhood range
    float3 a = t_hud[clamp(int2(i), 0, hi)].rgb, b = t_hud[clamp(int2(i) + int2(1, 0), 0, hi)].rgb;
    float3 e = t_hud[clamp(int2(i) + int2(0, 1), 0, hi)].rgb, g = t_hud[clamp(int2(i) + int2(1, 1), 0, hi)].rgb;
    return clamp(c, min(min(a, b), min(e, g)), max(max(a, b), max(e, g)));
}

// Same, from the source pixel's own surface only: taps more than 10% nearer or farther (the hair next to a wall pixel)
// are left out and the rest re-weighted, so a background pixel taken from beside a character carries none of it.
float3 catmull_rom_surface(float2 pos, float refd)
{
    float2 p = pos - 0.5;
    float2 i = floor(p);
    float2 t = p - i;
    float2 w0 = t * (-0.5 + t * (1.0 - 0.5 * t));
    float2 w1 = 1.0 + t * t * (-2.5 + 1.5 * t);
    float2 w2 = t * (0.5 + t * (2.0 - 1.5 * t));
    float2 w3 = t * t * (-0.5 + 0.5 * t);
    float wx[4] = { w0.x, w1.x, w2.x, w3.x };
    float wy[4] = { w0.y, w1.y, w2.y, w3.y };
    float3 c = 0;
    float wsum = 0;
    float3 lo = 1e9, hi3 = -1e9;
    int2 hi = int2(g_out_size) - 1;
    [unroll] for (int y = 0; y < 4; ++y)
    [unroll] for (int x = 0; x < 4; ++x)
    {
        int2 q = clamp(int2(i) + int2(x - 1, y - 1), 0, hi);
        if (abs(depth_at(uint2(q)) - refd) > refd * 0.1) continue;
        float3 s = t_hud[q].rgb;
        float w = wx[x] * wy[y];
        c += s * w;
        wsum += w;
        if (x >= 1 && x <= 2 && y >= 1 && y <= 2) { lo = min(lo, s); hi3 = max(hi3, s); }
    }
    int2 n = clamp(int2(round(pos - 0.5)), 0, hi);
    if (wsum < 0.25 || lo.x > hi3.x) return t_hud[n].rgb;      // too little of this surface around: nearest pixel
    return clamp(c / wsum, lo, hi3);
}

// A narrow gap with the same surface on both sides along some axis (first landed pixel within 4 px each way, depths
// within 10%): a crack between strands of hair or folds of a coat, not a disocclusion. Fill it from that surface, never
// from what is stored behind it (that showed as specks of wall inside the hair).
bool crack_fill(int2 p, out float3 c)
{
    c = 0;
    static const int2 ax[4] = { int2(1, 0), int2(0, 1), int2(1, 1), int2(1, -1) };
    [unroll] for (int a = 0; a < 4; ++a)
    {
        int k1 = 0, k2 = 0;
        float d1 = 0, d2 = 0;
        uint i1 = 0, i2 = 0;
        [unroll] for (int k = 1; k <= 4; ++k)
        {
            int2 q1 = p + ax[a] * k, q2 = p - ax[a] * k;
            if (k1 == 0 && in_bounds(q1) && u_index[q1] != 0) { k1 = k; d1 = key_depth(u_key[q1]); i1 = u_index[q1]; }
            if (k2 == 0 && in_bounds(q2) && u_index[q2] != 0) { k2 = k; d2 = key_depth(u_key[q2]); i2 = u_index[q2]; }
        }
        if (k1 != 0 && k2 != 0 && abs(d1 - d2) <= max(d1, d2) * 0.1)
        {
            float3 c1 = t_hud[from_index(i1 - 1)].rgb, c2 = t_hud[from_index(i2 - 1)].rgb;
            c = lerp(c1, c2, float(k1) / float(k1 + k2));
            return true;
        }
    }
    return false;
}

// The 8 directions used by the gap marches below: axes first, then diagonals.
int2 dir8(int k)
{
    return k < 4 ? (k < 2 ? int2(k == 0 ? 1 : -1, 0) : int2(0, k == 2 ? 1 : -1))
                 : int2((k & 1) == 0 ? 1 : -1, k < 6 ? 1 : -1);
}

// A landed pixel far behind the pixels around it: the wall seen through a crack in the hair (or between collar and
// coat), carried by the warp into the middle of the strands, where it shows as a bright speck. When most landed
// pixels within 3 px are 1.5x nearer, it takes their colour. Measured against the game's next frame, error on those
// pixels 1.29 -> 0.12, 3.6 -> 0.42, 7.4 -> 0.19 (one dump neutral: 0.63 -> 0.64).
bool through_crack(int2 p, float kd, out float3 c)
{
    c = 0;
    if (kd <= 0.0) return false;
    const float nd = kd * kFgRatio;
    bool near_any = false;     // quick test: a much nearer landed pixel 2 px away along an axis
    [unroll] for (int k = 0; k < 4; ++k)
    {
        int2 q = p + dir8(k) * 2;
        if (in_bounds(q) && u_index[q] != 0 && key_depth(u_key[q]) > nd) near_any = true;
    }
    if (!near_any) return false;
    float n = 0.0, nf = 0.0;
    float3 acc = 0;
    [loop] for (int y = -3; y <= 3; ++y)
    [loop] for (int x = -3; x <= 3; ++x)
    {
        int2 q = p + int2(x, y);
        if ((x == 0 && y == 0) || !in_bounds(q)) continue;
        uint iq = u_index[q];
        if (iq == 0) continue;
        n += 1.0;
        if (key_depth(u_key[q]) > nd)
        {
            nf += 1.0;
            acc += hist_lin(t_hud[from_index(iq - 1)].rgb);
        }
    }
    if (n < 8.0 || nf < 0.6 * n) return false;
    c = hist_enc(acc / nf);
    return true;
}

// Wall blobs up to ~30 px inside the hair (g_resample bit 18, 2026-11-17): a much nearer landed pixel within 16 px in at
// least 6 of the 8 directions, and at least 40 % of the landed pixels within 8 px (stride 2) that much nearer: their
// colour. Only where the 3x3 8x8-tiles around hold landed depths spanning 1.5x (mix_tiles_cs).
bool mix_near(int2 p)
{
    const int2 tp = p / 8, tmax = int2(dip_tw(), dip_th()) - 1;
    [unroll] for (int y = -1; y <= 1; ++y)
    [unroll] for (int x = -1; x <= 1; ++x)
    {
        const int2 t = tp + int2(x, y);
        if (all(t >= 0) && all(t <= tmax) && u_rl.Load(mix_tile_addr(t)) != 0u) return true;
    }
    return false;
}
bool hair_blob(int2 p, float kd, out float3 c)
{
    c = 0;
    if (kd <= 0.0 || !mix_near(p)) return false;
    const float nd = kd * kFgRatio;
    int around = 0, missed = 0;
    [loop] for (int k = 0; k < 8; ++k)
    {
        const int2 dir = dir8(k);
        bool hit = false;
        [loop] for (int s = 1; s <= 16; ++s)
        {
            const int2 q = p + dir * s;
            if (!in_bounds(q)) break;
            if (u_index[q] != 0 && key_depth(u_key[q]) > nd) { hit = true; break; }
        }
        if (hit) ++around; else if (++missed > 2) return false;
    }
    if (around < 6) return false;
    float n = 0.0, nf = 0.0;
    float3 acc = 0;
    [loop] for (int y = -8; y <= 8; y += 2)
    [loop] for (int x = -8; x <= 8; x += 2)
    {
        const int2 q = p + int2(x, y);
        if ((x == 0 && y == 0) || !in_bounds(q)) continue;
        const uint iq = u_index[q];
        if (iq == 0) continue;
        n += 1.0;
        if (key_depth(u_key[q]) > nd) { nf += 1.0; acc += hist_lin(t_hud[from_index(iq - 1)].rgb); }
    }
    // enclosed on all 8 sides: a large blob fills much of the window, so 25 % (else 40 %)
    if (nf < (around == 8 ? 0.25 : 0.4) * n || nf < 4.0) return false;
    c = hist_enc(acc / nf);
    return true;
}
[numthreads(8, 8, 1)]
void mix_tiles_cs(uint2 id : SV_DispatchThreadID)
{
    if (id.x >= dip_tw() || id.y >= dip_th()) return;
    float lo = 3.4e38, hi = 0.0;
    bool hole = false;
    [loop] for (int y = 0; y < 8; ++y)
    [loop] for (int x = 0; x < 8; ++x)
    {
        const int2 q = int2(id) * 8 + int2(x, y);
        if (!in_bounds(q)) continue;
        const uint kq = u_key[q];
        if (kq == 0u) { hole = true; continue; }   // nothing landed (index_cs writes wherever a key's winner landed)
        const float k = key_depth(kq);
        lo = min(lo, k); hi = max(hi, k);
    }
    const bool span = hi > 0.0 && hi > lo * kFgRatio;
    u_rl.Store(mix_tile_addr(int2(id)), span ? 1u : 0u);
    u_rl.Store2(kt_dil_addr(int2(id)), uint2(asuint(lo), asuint(hi)));   // farthest / nearest landed depth (spk_tile)
    u_rl.Store(act_raw_addr(int2(id)), ((span || hole) ? 1u : 0u) | (hi > 0.0 ? 2u : 0u));   // bit 1: something landed in this tile (heal_cs)
}
[numthreads(8, 8, 1)]
void act_tiles_cs(uint2 id : SV_DispatchThreadID)   // one thread per 32x32 px block: a hole or depth span in it or within 4 tiles
{
    if (id.x >= act_bw() || id.y >= act_bh()) return;
    if (id.x == 0u && id.y == 0u)   // the tile list starts empty (act_list_cs fills it)
    {
        u_rl.Store(act_count_addr(), 0u);
        u_ind.Store3(0u, uint3(256u, 0u, 1u));
        u_rl.Store(spk_count_addr(), 0u);              // (the speck tiles' list too: spk_tiles_cs)
        u_ind.Store3(32u, uint3(256u, 0u, 1u));
    }
    const int2 tmax = int2(dip_tw(), dip_th()) - 1;
    uint a = 0u;
    [loop] for (int y = -4; y < 8; ++y)
    [loop] for (int x = -4; x < 8; ++x)
    {
        const int2 t = int2(id) * 4 + int2(x, y);
        if (all(t >= 0) && all(t <= tmax)) a |= u_rl.Load(act_raw_addr(t)) & 1u;
    }
    u_rl.Store(act_addr(int2(id)), a);
}
[numthreads(8, 8, 1)]
void act_list_cs(uint2 id : SV_DispatchThreadID)   // one thread per 8x8 tile: the tiles of marked blocks, compacted
{
    if (id.x >= dip_tw() || id.y >= dip_th()) return;
    if (u_rl.Load(act_addr(int2(id >> 2))) == 0u) return;
    uint i, o;
    u_rl.InterlockedAdd(act_count_addr(), 1u, i);
    u_rl.Store(act_list_addr(i), id.x | (id.y << 16));
    u_ind.InterlockedMax(4u, i / 256u + 1u, o);   // rows of 256 thread groups to dispatch
}
[numthreads(8, 8, 1)]
void clear2_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // the history -> target maps, in the marked tiles only
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    const uint2 id = uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy;
    if (any(id >= g_out_size)) return;
    u_key2[id] = 0;
    u_index2[id] = 0;
}
[numthreads(8, 8, 1)]
void cov_clear_cs(uint2 id : SV_DispatchThreadID)   // one thread per 8x8 tile, before hist_resolve_cs marks them
{
    if (id.x >= dip_tw() || id.y >= dip_th()) return;
    u_rl.Store(cov_addr(int2(id)), 0u);
    if (id.x == 0u && id.y == 0u)
    {
        u_rl.Store(cov_count_addr(), 0u);
        u_ind.Store3(16u, uint3(256u, 0u, 1u));
    }
}
[numthreads(8, 8, 1)]
void cov_list_cs(uint2 id : SV_DispatchThreadID)   // one thread per 8x8 tile: those holding covered history, compacted
{
    if (id.x >= dip_tw() || id.y >= dip_th()) return;
    if (u_rl.Load(cov_addr(int2(id))) == 0u) return;
    uint i, o;
    u_rl.InterlockedAdd(cov_count_addr(), 1u, i);
    u_rl.Store(cov_list_addr(i), id.x | (id.y << 16));
    u_ind.InterlockedMax(20u, i / 256u + 1u, o);
}

// Resolve gates (g_resample bit 19): per-tile depth summaries; resolve skips a test only where they prove it cannot fire.
[numthreads(8, 8, 1)]
void ktile_cs(uint2 id : SV_DispatchThreadID)   // one thread per 8x8 output tile: the nearest landed depth
{
    if (id.x >= dip_tw() || id.y >= dip_th()) return;
    float hi = 0.0;
    [loop] for (int y = 0; y < 8; ++y)
    [loop] for (int x = 0; x < 8; ++x)
    {
        const int2 q = int2(id) * 8 + int2(x, y);
        if (in_bounds(q) && u_index[q] != 0) hi = max(hi, key_depth(u_key[q]));
    }
    u_rl.Store(kt_raw_addr(int2(id)), asuint(hi));
}
[numthreads(8, 8, 1)]
void dtile_cs(uint2 id : SV_DispatchThreadID)   // one thread per 8x8 render-res tile: the nearest and farthest depth
{
    if (id.x >= dt_w() || id.y >= dt_h() || !dt_fits()) return;
    float hi = 0.0, lo = 3.4e38;
    [loop] for (int y = 0; y < 8; ++y)
    [loop] for (int x = 0; x < 8; ++x)
    {
        const float d = t_depth[min(int2(id) * 8 + int2(x, y), int2(g_low_size) - 1)];
        hi = max(hi, d);
        lo = min(lo, d);
    }
    u_rl.Store2(dt_raw_addr(int2(id)), uint2(asuint(hi), asuint(lo)));
}
[numthreads(8, 8, 1)]
void ktdil_cs(uint2 id : SV_DispatchThreadID)   // output tiles: the nearest landed depth over 3x3 and 5x5 tiles
{
    if (id.x >= dip_tw() || id.y >= dip_th()) return;
    const int2 tmax = int2(dip_tw(), dip_th()) - 1;
    float m3 = 0.0, m5 = 0.0;
    [unroll] for (int y = -2; y <= 2; ++y)
    [unroll] for (int x = -2; x <= 2; ++x)
    {
        const float v = asfloat(u_rl.Load(kt_raw_addr(clamp(int2(id) + int2(x, y), int2(0, 0), tmax))));
        m5 = max(m5, v);
        if (abs(x) <= 1 && abs(y) <= 1) m3 = max(m3, v);
    }
    u_rl.Store2(kt_dil_addr(int2(id)), uint2(asuint(m3), asuint(m5)));
}
[numthreads(8, 8, 1)]
void dtdil_cs(uint2 id : SV_DispatchThreadID)   // render-res tiles: the nearest depth over 5x5, the farthest over 3x3
{
    if (id.x >= dt_w() || id.y >= dt_h() || !dt_fits()) return;
    const int2 tmax = int2(dt_w(), dt_h()) - 1;
    float m5 = 0.0, l3 = 3.4e38;
    [unroll] for (int y = -2; y <= 2; ++y)
    [unroll] for (int x = -2; x <= 2; ++x)
    {
        const uint2 v = u_rl.Load2(dt_raw_addr(clamp(int2(id) + int2(x, y), int2(0, 0), tmax)));
        m5 = max(m5, asfloat(v.x));
        if (abs(x) <= 1 && abs(y) <= 1) l3 = min(l3, asfloat(v.y));
    }
    u_rl.Store2(dt_dil_addr(int2(id)), uint2(asuint(m5), asuint(l3)));
}
bool gates_on() { return (g_resample & 524288u) != 0 && dt_fits(); }
// fringe clean's edge search (16 texels around texel c) cannot find a surface 10 % nearer than sd
bool no_edge_near(int2 c, float sd) { return gates_on() && sd > 0.0 && asfloat(u_rl.Load(dt_dil_addr(c / 8))) <= sd * kOcclude; }
// every tap of the surface-aware Catmull-Rom around pos is within 10 % of refd: the plain one gives the same colour
bool one_surface(float2 pos, float refd)
{
    if (!gates_on() || refd <= 0.0) return false;
    const int2 c = int2(low_of(uint2(clamp(int2(floor(pos)), int2(0, 0), int2(g_out_size) - 1))));
    const uint2 v = u_rl.Load2(dt_dil_addr(c / 8));
    return asfloat(v.x) <= refd * 1.099 && asfloat(v.y) >= refd * 0.901;
}
// the nearest landed depth over the 3x3 and 5x5 output tiles around p (speck tests: a 1.5x nearer pixel within reach)
float2 near_landed(int2 p)
{
    if (!gates_on()) return float2(3.4e38, 3.4e38);
    const uint2 v = u_rl.Load2(kt_dil_addr(p / 8));
    return float2(asfloat(v.x), asfloat(v.y));
}

// Clusters of wall specks inside the hair (g_fill 268435456): through_crack misses them (a cluster 2-5 px wide fails its
// 2 px axis test and pulls its 60 % share down). Enclosed: a much nearer (1.5x) landed pixel within 6 px in at least 6 of
// the 8 directions, and at least 40 % of the landed pixels within 4 px that much nearer; then their mean colour.
bool enclosed_speck(int2 p, float kd, out float3 c)
{
    c = 0;
    if (kd <= 0.0) return false;
    const float nd = kd * kFgRatio;
    int pre = 0;               // quick test: much nearer pixels 3 px away in the 8 directions
    [unroll] for (int k = 0; k < 8; ++k)
    {
        const int2 q = p + dir8(k) * 3;
        if (in_bounds(q) && u_index[q] != 0 && key_depth(u_key[q]) > nd) ++pre;
    }
    if (pre < 3) return false;
    int around = 0;
    [unroll] for (int k2 = 0; k2 < 8; ++k2)
    {
        const int2 dir = dir8(k2);
        [loop] for (int s = 1; s <= 6; ++s)
        {
            const int2 q = p + dir * s;
            if (!in_bounds(q)) break;
            if (u_index[q] != 0 && key_depth(u_key[q]) > nd) { ++around; break; }
        }
    }
    if (around < 6) return false;
    float n = 0.0, nf = 0.0;
    float3 acc = 0;
    [loop] for (int y = -4; y <= 4; ++y)
    [loop] for (int x = -4; x <= 4; ++x)
    {
        const int2 q = p + int2(x, y);
        if ((x == 0 && y == 0) || !in_bounds(q)) continue;
        const uint iq = u_index[q];
        if (iq == 0) continue;
        n += 1.0;
        if (key_depth(u_key[q]) > nd) { nf += 1.0; acc += hist_lin(t_hud[from_index(iq - 1)].rgb); }
    }
    if (nf < 0.4 * n || nf < 4.0) return false;
    c = hist_enc(acc / nf);
    return true;
}

// A gap with landed pixels all around it (the first one within 24 px in at least 6 of 8 directions) whose history
// lies more than 10% behind even the farthest of them is a gap inside a character - between collar and coat, between
// strands - where the history holds the wall far behind it. Fill it from the farther side around it instead.
// Measured, error on those pixels: own history 1.13 -> 0.19, 0.81 -> 0.19, 5.4 -> 0.15, 1.7 -> 0.21; history fill
// 2.0 -> 0.18, 0.22 -> 0.14, 1.4 -> 0.19 (four dumps).
static const int kEncloseReach = 24;
bool enclosed_fill(int2 p, float hd, out float3 c)
{
    c = 0;
    if (hd <= 0.0) return false;
    float dk[8];
    uint ik[8];
    int misses = 0;
    float farside = 3.4e38;
    YG_DIR for (int k = 0; k < 8; ++k)
    {
        const int2 dir = dir8(k);
        dk[k] = 0.0;
        ik[k] = 0u;
        [loop] for (int s = 1; s <= kEncloseReach; ++s)
        {
            int2 q = p + dir * s;
            if (!in_bounds(q)) break;
            uint iq = u_index[q];
            if (iq != 0) { ik[k] = iq; dk[k] = key_depth(u_key[q]); break; }
        }
        if (ik[k] == 0u) { if (++misses > 2) return false; }
        else farside = min(farside, dk[k]);
    }
    if (hd * kOcclude >= farside) return false;
    float3 acc = 0;
    float n = 0.0;
    YG_DIR for (int j = 0; j < 8; ++j)
    {
        if (ik[j] == 0u || dk[j] > farside * 1.1) continue;
        acc += hist_lin(t_hud[from_index(ik[j] - 1)].rgb);
        n += 1.0;
    }
    c = hist_enc(acc / max(n, 1.0));
    return true;
}

// Neighbour fill from the gap's own edges: the first landed pixel in each of 8 directions (up to 96 px). The nearest of
// them is what moved over the gap; the gap shows what lay behind it, i.e. the edges farther than that one (all of them
// if none is), weighted by 1 / distance: the coat right under an arm's gap counts, the street 80 px away beyond the coat
// hardly. (The plain fill averaged the farthest surface anywhere within 16-64 px: the street, across the coat.)
// near_d: depth of the nearest (by distance) of the edges used: the surface this gap pixel most likely belongs to.
// (g_resample bit 23, 2026-11-18) averaged as the frame stores them (PQ / gamma), not in linear light: in linear light a
// flashlit wall 60 px out, 20-40x brighter, outweighed the coat 15 px away at a quarter of its weight (ladder dump
// 2026-11-18 125411 b05: fill 9.3 nits where the game shows 0.5). 7 dumps of flashlight / explosion bursts: error 0.547
// -> 0.503 log nits, fill > 4x too bright 10.4% -> 7.9% of the edge-filled pixels (edge_fill_weights.py).
bool edge_fill2(int2 p, out float3 c, out float near_d)
{
    c = 0;
    near_d = 0.0;
    float dk[8], sk[8];
    float3 ck[8];
    float dn = 0.0;
    int found = 0;
    YG_DIR for (int k = 0; k < 8; ++k)
    {
        dk[k] = 0.0;
        sk[k] = 1.0;
        ck[k] = 0;
        const int2 dir = dir8(k);
        [loop] for (int s = 1; s <= 96; s += (s < 8 ? 1 : 2))
        {
            int2 q = p + dir * s;
            if (!in_bounds(q)) break;
            uint iq = u_index[q];
            if (iq != 0)
            {
                dk[k] = key_depth(u_key[q]);
                ck[k] = (g_resample & 8388608u) != 0 ? t_hud[from_index(iq - 1)].rgb : hist_lin(t_hud[from_index(iq - 1)].rgb);
                sk[k] = float(s) * (k < 4 ? 1.0 : 1.41421356);
                ++found;
                break;
            }
        }
        dn = max(dn, dk[k]);
    }
    if (found == 0) return false;
    int behind = 0;
    YG_DIR for (int i = 0; i < 8; ++i) if (dk[i] > 0.0 && dk[i] * 1.02 < dn) ++behind;
    float3 acc = 0;
    float wsum = 0.0, best = 1e9;
    YG_DIR for (int j = 0; j < 8; ++j)
    {
        if (dk[j] <= 0.0) continue;
        if (behind > 0 && dk[j] * 1.02 >= dn) continue;   // the occluder's own edge
        const float w = 1.0 / sk[j];
        acc += ck[j] * w;
        wsum += w;
        if (sk[j] < best) { best = sk[j]; near_d = dk[j]; }
    }
    c = (g_resample & 8388608u) != 0 ? acc / wsum : hist_enc(acc / wsum);
    return true;
}
bool edge_fill(int2 p, out float3 c)
{
    float nd;
    return edge_fill2(p, c, nd);
}
// History only where it is the surface the gap belongs to: the history holds the farthest layer (the street behind
// Leon); a gap pixel whose nearest edge (not counting what moved over it) is a nearer surface - the coat under an arm -
// is more likely that surface continuing. Then the edge fill instead (0.52).
// The visible background running on into the gap: along the same 8 rays, the first landed pixel is a "continuation"
// when the surface showing there IS the history's surface (its depth matches the history depth stored under it).
// history_not_here drops the history only when an edge of a nearer surface (not the occluder) is closer than every
// continuation. Next to Leon during a fast camera swing the gap is wide, the floor at his feet or a part of him is the
// nearest "nearer surface" within reach, and the old rule threw away history that was right (ground-truth dumps of
// flicks: right-surface history kept 62% -> 89%, 50% -> 78%, 60% -> 81%; 120 fps samples overall: 78% -> 79%, wrong
// history kept 5% -> 6%).
bool nearer_edge_first(int2 p, float hd)
{
    float dk[8], sk[8];
    bool ct[8];
    float dn = 0.0;
    YG_DIR for (int k = 0; k < 8; ++k)
    {
        dk[k] = 0.0;
        sk[k] = 1e9;
        ct[k] = false;
        const int2 dir = dir8(k);
        [loop] for (int s = 1; s <= 96; s += (s < 8 ? 1 : 2))
        {
            int2 q = p + dir * s;
            if (!in_bounds(q)) break;
            if (u_index[q] != 0)
            {
                dk[k] = key_depth(u_key[q]);
                sk[k] = float(s) * (k < 4 ? 1.0 : 1.41421356);
                const float h2 = u_index2[q] != 0 ? key_depth(u_key2[q]) : 0.0;
                ct[k] = h2 > 0.0 && abs(dk[k] - h2) < 0.05 * h2;
                break;
            }
        }
        dn = max(dn, dk[k]);
    }
    float d_near = 1e9, d_cont = 1e9;
    // (resample bit 16) a gap beside the character, not enclosed by nearer surfaces on two opposite sides: every part of
    // him (within 25 % of his nearest) is the occluder, as with the all-parts option (2026-11-17: the floating patch of
    // edge fill beside Leon's coat)
    bool open_side = false;
    if ((g_resample & 65536u) != 0)
    {
        bool nr[8];
        YG_DIR for (int i = 0; i < 8; ++i) nr[i] = dk[i] > hd * kOcclude;
        open_side = !((nr[0] && nr[1]) || (nr[2] && nr[3]) || (nr[4] && nr[7]) || (nr[5] && nr[6]));
    }
    YG_DIR for (int j = 0; j < 8; ++j)
    {
        if (dk[j] <= 0.0) continue;
        if (open_side && dk[j] * 1.25 >= dn && dk[j] > hd * kOcclude) continue;
        // the occluder's own edge: its nearest 2%
        if (dk[j] * 1.02 >= dn) continue;
        if (dk[j] > hd * kOcclude) d_near = min(d_near, sk[j]);
        if (ct[j]) d_cont = min(d_cont, sk[j]);
    }
    return d_near < d_cont;
}
// Is a landed pixel nearer than depth hd (by > 15 %) within reach px along the 8 rays? (Every landed pixel on the ray
// counts, not just the first: a nearer surface behind the background's edge still says the character is close.)
bool nearer_within(int2 p, float hd, int reach)
{
    [unroll] for (int k = 0; k < 8; ++k)
    {
        const int2 dir = dir8(k);
        [loop] for (int s = 1; s <= reach; s += (s < 8 ? 1 : 2))
        {
            const int2 q = p + dir * s;
            if (!in_bounds(q)) break;
            if (u_index[q] != 0 && key_depth(u_key[q]) > hd * 1.15) return true;
        }
    }
    return false;
}
bool history_not_here(int2 p, float hd, out float3 c, int stop)   // stop (timing only): 6 gives up after the edge fill's depth test, 7 after nearer_edge_first
{
    float nd;
    if ((g_fill & 8192) == 0 || !edge_fill2(p, c, nd)) return false;
    if (nd <= hd * kOcclude) return false;
    if (stop == 6) return false;
    if ((g_fill & 131072) != 0 && !nearer_edge_first(p, hd)) return false;
    if (stop == 7) return false;
    // the seam fix (g_fill 67108864): nothing nearer than the copy within 64 px, so no nearer surface can be continuing
    // here; the edge fill would only show the wrong brightness beside the history fill
    if ((g_fill & 67108864) != 0 && !nearer_within(p, hd, 64)) return false;
    return true;
}

// edge_fill2's and nearer_edge_first's march, once: along each of the 8 rays the first landed pixel (steps of 1 to 8 px,
// then 2, to 96 px): its depth, its step, its source index; dn = the nearest of them, found = how many rays hit.
void edge_march(int2 p, out float dk[8], out int si[8], out uint ik[8], out float dn, out int found)
{
    dn = 0.0;
    found = 0;
    YG_DIR for (int k = 0; k < 8; ++k)
    {
        dk[k] = 0.0;
        si[k] = 0;
        ik[k] = 0u;
        const int2 dir = dir8(k);
        [loop] for (int s = 1; s <= 96; s += (s < 8 ? 1 : 2))
        {
            const int2 q = p + dir * s;
            if (!in_bounds(q)) break;
            const uint iq = u_index[q];
            if (iq != 0) { dk[k] = key_depth(u_key[q]); si[k] = s; ik[k] = iq; ++found; break; }
        }
        dn = max(dn, dk[k]);
    }
}
// edge_fill2 from the march (its second half, term for term)
bool edge_eval(float dk[8], int si[8], uint ik[8], float dn, int found, out float3 c, out float near_d)
{
    c = 0;
    near_d = 0.0;
    if (found == 0) return false;
    int behind = 0;
    YG_DIR for (int i = 0; i < 8; ++i) if (dk[i] > 0.0 && dk[i] * 1.02 < dn) ++behind;
    float3 acc = 0;
    float wsum = 0.0, best = 1e9;
    YG_DIR for (int j = 0; j < 8; ++j)
    {
        if (dk[j] <= 0.0) continue;
        if (behind > 0 && dk[j] * 1.02 >= dn) continue;   // the occluder's own edge
        const float sj = float(si[j]) * (j < 4 ? 1.0 : 1.41421356);
        const float w = 1.0 / sj;
        const float3 cj = (g_resample & 8388608u) != 0 ? t_hud[from_index(ik[j] - 1)].rgb : hist_lin(t_hud[from_index(ik[j] - 1)].rgb);
        acc += cj * w;
        wsum += w;
        if (sj < best) { best = sj; near_d = dk[j]; }
    }
    c = (g_resample & 8388608u) != 0 ? acc / wsum : hist_enc(acc / wsum);
    return true;
}
// nearer_edge_first from the march (the history match of each ray's pixel is read here)
bool nearer_eval(int2 p, float hd, float dk[8], int si[8], float dn)
{
    float d_near = 1e9, d_cont = 1e9;
    bool open_side = false;
    if ((g_resample & 65536u) != 0)
    {
        bool nr[8];
        YG_DIR for (int i = 0; i < 8; ++i) nr[i] = dk[i] > hd * kOcclude;
        open_side = !((nr[0] && nr[1]) || (nr[2] && nr[3]) || (nr[4] && nr[7]) || (nr[5] && nr[6]));
    }
    YG_DIR for (int j = 0; j < 8; ++j)
    {
        if (dk[j] <= 0.0) continue;
        if (open_side && dk[j] * 1.25 >= dn && dk[j] > hd * kOcclude) continue;
        if (dk[j] * 1.02 >= dn) continue;
        const float sj = float(si[j]) * (j < 4 ? 1.0 : 1.41421356);
        if (dk[j] > hd * kOcclude) d_near = min(d_near, sj);
        const int2 q = p + dir8(j) * si[j];
        const float h2 = u_index2[q] != 0 ? key_depth(u_key2[q]) : 0.0;
        if (h2 > 0.0 && abs(dk[j] - h2) < 0.05 * h2) d_cont = min(d_cont, sj);
    }
    return d_near < d_cont;
}
bool history_not_here2(int2 p, float hd, out float3 c)   // history_not_here on one march
{
    c = 0;
    if ((g_fill & 8192) == 0) return false;
    float dk[8], dn, nd;
    int si[8], found;
    uint ik[8];
    edge_march(p, dk, si, ik, dn, found);
    if (!edge_eval(dk, si, ik, dn, found, c, nd)) return false;
    if (nd <= hd * kOcclude) return false;
    if ((g_fill & 131072) != 0 && !nearer_eval(p, hd, dk, si, dn)) return false;
    if ((g_fill & 67108864) != 0 && !nearer_within(p, hd, 64)) return false;
    return true;
}

// A hole (no warped pixel landed) within reach px along the 8 rays: the pixel sits at the edge of a gap.
bool hole_within(int2 p, int reach)
{
    [unroll] for (int k = 0; k < 8; ++k)
    {
        const int2 dir = dir8(k);
        [loop] for (int s = 1; s <= reach; ++s)
        {
            const int2 q = p + dir * s;
            if (!in_bounds(q)) break;
            if (u_index[q] == 0) return true;
        }
    }
    return false;
}
// Same, in the warp target: distance from target pixel tgt (depth td) to a landed surface 10% nearer.
float target_edge_distance(int2 tgt, float td)
{
    static const int2 dirs[8] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1), int2(1, 1), int2(-1, 1), int2(1, -1), int2(-1, -1) };
    static const float radii[7] = { 2.0, 4.0, 6.0, 9.0, 13.0, 18.0, 24.0 };
    [loop] for (int r = 0; r < 7; ++r)
    {
        [unroll] for (int k = 0; k < 8; ++k)
        {
            float2 o = float2(dirs[k]) * (k < 4 ? radii[r] : radii[r] * 0.7071);
            int2 q = tgt + int2(round(o));
            if (!in_bounds(q) || u_index[q] == 0) continue;
            if (key_depth(u_key[q]) > td * kOcclude) return radii[r];
        }
    }
    return 99.0;
}

// ---------------------------------------------------------------- the speck tests as their own pass (2026-11-23)
// Could a speck test fire in 8x8 tile t? A landed pixel 1.5x nearer within 3 px of one of its pixels (through_crack,
// enclosed_speck): the nearest landed depth over the 3x3 tiles against the tile's farthest; or a depth-span tile among
// the 3x3 (hair_blob's mix_near). (mix_tiles_cs: farthest / nearest per tile at kt_dil_addr.)
bool spk_tile(int2 t)
{
    const int2 tmax = int2(dip_tw(), dip_th()) - 1;
    const float lo = asfloat(u_rl.Load(kt_dil_addr(t)));
    float hi3 = 0.0;
    uint mix = 0u;
    [unroll] for (int y = -1; y <= 1; ++y)
    [unroll] for (int x = -1; x <= 1; ++x)
    {
        const int2 n = t + int2(x, y);
        if (any(n < 0) || any(n > tmax)) continue;
        hi3 = max(hi3, asfloat(u_rl.Load(kt_dil_addr(n) + 4u)));
        mix |= u_rl.Load(mix_tile_addr(n));
    }
    return mix != 0u || hi3 > lo * kFgRatio;
}
[numthreads(8, 8, 1)]
void spk_tiles_cs(uint2 id : SV_DispatchThreadID)   // one thread per tile: the tiles where a speck test can fire, listed
{
    if (id.x >= dip_tw() || id.y >= dip_th()) return;
    if (!spk_tile(int2(id))) return;
    uint i, o;
    u_rl.InterlockedAdd(spk_count_addr(), 1u, i);
    u_rl.Store(spk_list_addr(i), id.x | (id.y << 16));
    u_ind.InterlockedMax(36u, i / 256u + 1u, o);
}
[numthreads(8, 8, 1)]
void spk_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // resolve_main's speck tests, on the listed tiles
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(spk_count_addr())) return;
    const uint t = u_rl.Load(spk_list_addr(i));
    const uint2 id = uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy;
    if (any(id >= g_out_size) || (g_fill & 256) == 0) return;
    if (u_warped[id].a < 0.99 || u_index[id] == 0) return;   // a landed pixel the resolve resampled (not a gap, not history)
    const float kdp = key_depth(u_key[id]);
    float3 tc;
    if (through_crack(int2(id), kdp, tc)) { u_warped[id] = float4(tc, 0.4); return; }
    if ((g_fill & 268435456) != 0 && enclosed_speck(int2(id), kdp, tc)) { u_warped[id] = float4(tc, 0.4); return; }
    if ((g_fill & 268435456) != 0 && (g_resample & 262144u) != 0 && hair_blob(int2(id), kdp, tc)) { u_warped[id] = float4(tc, 0.4); return; }
}
[numthreads(8, 8, 1)]
void spk_verify_cs(uint2 id : SV_DispatchThreadID)   // after the OLD resolve: a speck pixel outside the listed tiles = red
{
    if (any(id >= g_out_size)) return;
    if (abs(u_warped[id].a - 0.4) < 0.01 && !spk_tile(int2(id) / 8)) u_warped[id] = float4(0.75, 0, 0, 0.4);
}

void resolve_main(uint2 id, uint gm)   // gm: resolve gates compiled in (1 edge search, 2 specks, 4 surface resample)
{
    if (any(id >= g_out_size)) return;
    if (g_warp == 0) { u_warped[id] = float4(t_hud[id].rgb, 1); return; }
    if (g_warp == 3)   // crop only: the centre 1/g_os of the game's frame, resampled as the warp does (no gaps)
    {
        const float2 pos = (((float2(id) + 0.5) / float2(g_out_size) - 0.5) / g_os) * float2(g_out_size) + 0.5 * float2(g_out_size);
        const int2 pn = clamp(int2(floor(pos)), int2(0, 0), int2(g_out_size) - 1);
        u_warped[id] = float4((g_resample & 1u) != 0 ? catmull_rom(pos) : t_hud[pn].rgb, 1);
        return;
    }
    uint idx = u_index[id];
    if (idx != 0 && (g_fill & (16u | 134217728u)) != 0 && g_warp != 0)
    {
        int2 src = from_index(idx - 1);
        float ds = 99.0, ds_far = 99.0;   // (none within reach: what the search would return)
        if ((gm & 1u) == 0 || !no_edge_near(int2(low_of(uint2(src))), depth_at(uint2(src)))) edge_distances(src, ds, ds_far);
        bool carried;
        if ((g_fill & 16) != 0)   // old edge clean: beside any nearer surface, moved away from it
            carried = ds < 99.0 && target_edge_distance(int2(id), key_depth(u_key[id])) > ds + 4.0;
        else                      // fringe clean: beside the character in frame t, now far from anything nearer, at a hole
        {
            ds = ds_far;
            carried = ds_far < 99.0 && target_edge_distance(int2(id), key_depth(u_key[id])) >= 99.0 && hole_within(int2(id), 8);
        }
        if (carried)
        {
            // the history's settled copy of this same background spot, taken before the fringe was over it
            float hd = u_hist_db[src];
            float4 h = u_hist_b[src];
            float sd = depth_at(uint2(src));
            if ((g_fill & 4) != 0 && hd > 0.0 && abs(hd - sd) <= sd * 0.05)
            {
                u_warped[id] = float4(hist_enc(h.rgb), 0.75);
                return;
            }
            if (ds <= 6.0) idx = 0;   // no clean copy: next to the edge, treat as a gap (filled below)
        }
    }
    if (idx != 0)
    {
        int2 src = from_index(idx - 1);
        if ((g_fill & 256) != 0)
        {
            float3 tc;
            const float kdp = key_depth(u_key[id]);
            const float2 nl = (gm & 2u) != 0 ? near_landed(int2(id)) : float2(3.4e38, 3.4e38);   // no 1.5x nearer landed pixel within reach: the tests can't fire
            if (nl.x > kdp * kFgRatio)
            {
                if (through_crack(int2(id), kdp, tc)) { u_warped[id] = float4(tc, 0.4); return; }
                if ((g_fill & 268435456) != 0 && enclosed_speck(int2(id), kdp, tc)) { u_warped[id] = float4(tc, 0.4); return; }
            }
            if (nl.y > kdp * kFgRatio && (g_fill & 268435456) != 0 && (g_resample & 262144u) != 0 && hair_blob(int2(id), kdp, tc)) { u_warped[id] = float4(tc, 0.4); return; }
        }
        if ((g_resample & 1u) == 0) { u_warped[id] = float4(t_hud[src].rgb, 1); return; }
        // Exact source position for this target pixel centre: where the winner landed vs. where we are.
        int2 base; float2 f; uint key;
        target_of(uint2(src), base, f, key);
        float2 landed = float2(base) + f + 0.5;
        float2 pos = float2(src) + 0.5 - (landed - (float2(id) + 0.5));
        const float refd = depth_at(uint2(src));
        u_warped[id] = float4((g_fill & 64) != 0 && ((gm & 4u) == 0 || !one_surface(pos, refd)) ? catmull_rom_surface(pos, refd) : catmull_rom(pos), 1);
        return;
    }
    u_warped[id] = float4(0, 0, 0, -1.0);   // a gap: resolve_gap_cs fills it
}
// A scope overlay is not warped (scatter / index skip it): drawn here at its own screen position, in front of whatever
// the warp and the fills put there. Kept out of resolve_cs, which is at the driver's size limit.
[numthreads(8, 8, 1)]
void lock_apply_cs(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= g_out_size)) return;
    const float2 c = float2(g_out_size) * 0.5;
    const float2 pos = (float2(id) + 0.5 - c) / g_os + c;     // the source position this screen position shows
    const int2 q = clamp(int2(floor(pos)), 0, int2(g_out_size) - 1);
    if (!screen_locked(uint2(q))) return;
    u_warped[id] = float4(catmull_rom(pos), 1);
}

// The landed path of resolve_main alone (fringe clean off, speck tests in their own pass): the winner's source pixel,
// where it landed, the colour at the exact source position. mode 1 / 2: timing variants (wrong picture).
void resolve_lite(uint2 id, uint mode)   // 0 lean, 1 / 2 timing variants, 3 verify against what resolve_cs wrote
{
    if (any(id >= g_out_size)) return;
    const uint idx = u_index[id];
    float4 o = float4(0, 0, 0, -1.0);                                  // a gap: resolve_gap_cs fills it
    if (idx != 0)
    {
        const int2 src = from_index(idx - 1);
        if ((g_resample & 1u) == 0) o = float4(t_hud[src].rgb, 1);
        else
        {
            float2 pos = float2(src) + 0.5;
            if (mode != 1u)
            {
                int2 base; float2 f; uint key;
                target_of(uint2(src), base, f, key);
                const float2 landed = float2(base) + f + 0.5;
                pos = float2(src) + 0.5 - (landed - (float2(id) + 0.5));
            }
            float3 col;
            if (mode == 2u) col = t_hud[clamp(int2(floor(pos)), int2(0, 0), int2(g_out_size) - 1)].rgb;
            else
            {
                // one filter, by a real branch ("a ? f() : g()" runs both: the surface version's 16 depth selections too)
                [branch] if ((g_fill & 64) != 0) col = catmull_rom_surface(pos, depth_at(uint2(src)));
                else col = catmull_rom(pos);
            }
            o = float4(col, 1);
        }
    }
    if (mode == 3u)
    {
        const float4 w = u_warped[id];
        if (abs(w.a - o.a) > 0.01 || any(abs(w.rgb - o.rgb) > 0.002)) u_warped[id] = float4(0.75, 0, 0, w.a);
        return;
    }
    u_warped[id] = o;
}
[numthreads(8, 8, 1)]
void resolve_l3_cs(uint2 id : SV_DispatchThreadID) { resolve_lite(id, 3u); }   // verify: red where lean differs from resolve_cs
[numthreads(8, 8, 1)]
void resolve_l0_cs(uint2 id : SV_DispatchThreadID) { resolve_lite(id, 0u); }
[numthreads(8, 8, 1)]
void resolve_l1_cs(uint2 id : SV_DispatchThreadID) { resolve_lite(id, 1u); }   // timing: no re-projection
[numthreads(8, 8, 1)]
void resolve_l2_cs(uint2 id : SV_DispatchThreadID) { resolve_lite(id, 2u); }   // timing: one fetch
[numthreads(8, 8, 1)]
void resolve_cs(uint2 id : SV_DispatchThreadID) { resolve_main(id, 0u); }   // (gm 0: the resolve gates, removed, compiled out)

// The gap half of the resolve (split off 2026-11-17: as one shader the driver refused to build it). Runs right after
// resolve_cs, on the pixels it marked (alpha -1); reads nothing resolve_cs writes.
void resolve_gap_px(uint2 id, int stop)   // stop (timing only): flat fill after 1 the gate, 2 the crack fill, 3 the history decision, 4 its tests
{
    if (any(id >= g_out_size) || u_warped[id].a > -0.5) return;
    if (stop == 1) { u_warped[id] = float4(0, 0, 0, 0.5); return; }
    // a < 1 marks a hole: 0.75 filled from history, 0.5 from neighbours (0.45 a crack, 0.43 an enclosed gap),
    // 0 unfilled; 0.4 is a landed speck of background inside a nearer surface (through_crack)
    if ((g_fill & 128) != 0)
    {
        float3 cc;
        if (crack_fill(int2(id), cc)) { u_warped[id] = float4(cc, 0.45); return; }
    }
    if (stop == 2) { u_warped[id] = float4(0, 0, 0, 0.5); return; }
    // history for this gap pixel: its own copy if the history lies behind what is around it, else (no copy of its own)
    // the farthest copies around it; then the same tests decide between that history and the neighbour fills
    // (one shared block: inlined once, the shader stays small enough for the driver)
    float3 hcol = 0;
    float hfar = 0.0;
    bool have = false;
    if ((g_fill & 4) != 0 && u_index2[id] != 0)
    {
        hfar = key_depth(u_key2[id]);
        if (history_behind(int2(id), hfar)) { have = true; hcol = hist_enc(u_hist_b[from_index(u_index2[id] - 1)].rgb); }
    }
    else if ((g_fill & 4) != 0 && history_fill(int2(id), hcol, hfar)) have = true;
    if (stop == 3) { u_warped[id] = float4(0, 0, 0, 0.5); return; }
    if (have)
    {
        float3 ec;
        if ((g_fill & 512) != 0 && stop != 10 && enclosed_fill(int2(id), hfar, ec)) { u_warped[id] = float4(ec, 0.43); return; }
        if (stop == 5) { u_warped[id] = float4(0, 0, 0, 0.5); return; }
        if (stop == 9)   // verify: the old tests and the shared march side by side; red where they differ
        {
            float3 e1, e2;
            const bool r1 = history_not_here(int2(id), hfar, e1, 0);
            const bool r2 = history_not_here2(int2(id), hfar, e2);
            if (r1 != r2) { u_warped[id] = float4(0.75, 0, 0, 0.52); return; }                                // red: a different decision
            if (r1 && any(abs(e1 - e2) > 0.002)) { u_warped[id] = float4(0, 0.3, 0.75, 0.52); return; }      // blue: same decision, another colour
            if (r1) { u_warped[id] = float4(e1, 0.52); return; }
        }
        else if (stop >= 5 && stop <= 8)   // the old tests (8), and their timing stops
        {
            if (history_not_here(int2(id), hfar, ec, stop)) { u_warped[id] = float4(ec, 0.52); return; }
        }
        else if (history_not_here2(int2(id), hfar, ec)) { u_warped[id] = float4(ec, 0.52); return; }
        u_warped[id] = float4(hcol, 0.75);
        return;
    }
    if (stop == 4) { u_warped[id] = float4(0, 0, 0, 0.5); return; }
    float4 c;
    float3 efc;   // 0.52: filled from its own edges (marked apart from 0.5 so the refill leaves it alone)
    if ((g_fill & 4096) != 0 && edge_fill(int2(id), efc)) { u_warped[id] = float4(efc, 0.52); return; }
    if ((g_fill & 1) != 0 && background_fill(int2(id), c)) { u_warped[id] = float4(c.rgb, 0.5); return; }
    // Out of every fill's reach (deep in a wide void whose rays met only the character's own layers, so the history was
    // turned down): the pixel's own history after all, rather than the stretched source (2026-11-17, resample bit 5).
    if ((g_resample & 32u) != 0 && (g_fill & 4) != 0 && u_index2[id] != 0)
    {
        u_warped[id] = float4(hist_enc(u_hist_b[from_index(u_index2[id] - 1)].rgb), 0.75);
        return;
    }
    // Nothing to fill from: map this target pixel back through the inverse warp (as a distant surface) and take the
    // nearest pixel of the source image, i.e. stretch its edge. Never the source pixel at the same position, which
    // after a turn (and with overscan, always) shows a different part of the scene.
    {
        float4x4 Mi = float4x4(u_latch[5], u_latch[6], u_latch[7], u_latch[8]);
        float2 uv = (float2(id) + 0.5) / float2(g_out_size);
        float4 cs = mul(float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.001, 1.0), Mi);
        float2 suv = cs.w > 1e-6 ? float2(cs.x / cs.w * 0.5 + 0.5, 0.5 - cs.y / cs.w * 0.5) : uv;
        int2 sp = clamp(int2(suv * float2(g_out_size)), 0, int2(g_out_size) - 1);
        // (2026-11-27, port_void_fallback_edit.py) not the character who stood here in the source: when the source pixel
        // is much nearer than the background landed around the gap, stretch the nearest source pixel at that depth
        const float bg = farthest_landed(int2(id));
        const float sd0 = depth_at(uint2(sp));
        if (bg > 0.0 && sd0 > bg * 1.5)
        {
            float2 dir = float2(sp) - float2(id);
            dir = dot(dir, dir) > 4.0 ? normalize(dir) : float2(1.0, 0.0);
            bool found = false;
            [loop] for (int s = 1; s <= 64 && !found; ++s)
            {
                [unroll] for (int k = 0; k < 2; ++k)
                {
                    const int2 q = clamp(int2(round(float2(sp) + dir * ((k == 0 ? 24.0 : -24.0) * float(s)))), 0, int2(g_out_size) - 1);
                    const float qd = depth_at(uint2(q));
                    if (!found && qd > 0.0 && qd * 1.5 < sd0) { sp = q; found = true; }   // well behind the occluder
                }
            }
        }
        u_warped[id] = float4(t_hud[sp].rgb, 0);
    }
}
[numthreads(8, 8, 1)]
void resolve_gap_cs(uint2 id : SV_DispatchThreadID) { resolve_gap_px(id, 0); }   // the whole screen, one thread per pixel
[numthreads(8, 8, 1)]
void resolve_gap_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // one thread group per listed 8x8 tile (ExecuteIndirect)
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    resolve_gap_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 0);
}
[numthreads(8, 8, 1)]
void resolve_gap_s1_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // timing test: stops after stage 1
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    resolve_gap_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 1);
}
[numthreads(8, 8, 1)]
void resolve_gap_s2_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // timing test: stops after stage 2
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    resolve_gap_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 2);
}
[numthreads(8, 8, 1)]
void resolve_gap_s3_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // timing test: stops after stage 3
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    resolve_gap_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 3);
}
[numthreads(8, 8, 1)]
void resolve_gap_s4_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // timing test: stops after stage 4
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    resolve_gap_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 4);
}
[numthreads(8, 8, 1)]
void resolve_gap_s5_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // timing test: stops after stage 5
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    resolve_gap_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 5);
}
[numthreads(8, 8, 1)]
void resolve_gap_s6_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // timing test: stops after stage 6
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    resolve_gap_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 6);
}
[numthreads(8, 8, 1)]
void resolve_gap_s7_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // timing test: stops after stage 7
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    resolve_gap_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 7);
}
[numthreads(8, 8, 1)]
void resolve_gap_s8_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // the old tests (two marches)
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    resolve_gap_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 8);
}
[numthreads(8, 8, 1)]
void resolve_gap_s9_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // verify: old and shared march, red where they differ
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    resolve_gap_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 9);
}
[numthreads(8, 8, 1)]
void resolve_gap_s10_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // timing test: enclosed_fill skipped
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    resolve_gap_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 10);
}

// An edge-filled pixel (0.52) inside a history-filled gap: the ray tests of history_behind / history_not_here flip from
// pixel to pixel as a ray hits or misses a speck within reach, which left stripes and specks of neighbour fill across
// the history fill (hatched magenta in the F6 view), coloured from edges up to 96 px away. Where the pixel has history
// of its own, no landed pixel lies within 3 px (at the gap's edge the neighbour fill matches the background beside it,
// and does better there than the history) and at least 4 of its 8 neighbours took history of the same surface (depth
// within 5%), it takes its history too. Marked 0.745: every later pass counts it as history (a > 0.74, |a - 0.75| <
// 0.01), this vote does not (|a - 0.75| <= 0.004), so the result does not depend on the order the threads run in.
// Six ground-truth dumps of swings (2026-11-12): error of those pixels 0.76 -> 0.55, 0.25 -> 0.24, 0.34 -> 0.06,
// 0.29 -> 0.09, 0.91 -> 0.37, 0.37 -> 0.29 (log1p nits); the whole fill never worse (stripe_rule.py).
// Wedges (g_fill 33554432, 2026-11-15): the same rays flip whole wedges and X shapes far from Leon when one catches a
// nearer bit (hair, collar) first. An edge-filled pixel with a copy under it also takes the copy when at least 5% of
// the filled pixels around it (9x9 samples, stride 4: a 33 px window) took history. Nine ground-truth dumps: of those
// pixels the copy is the surface the game shows in 91%, and their error falls 0.483 -> 0.365 (wedge_rule2.py).
void stripe_px(uint2 id)
{
    if (any(id >= g_out_size)) return;
    if (abs(u_warped[id].a - 0.52) > 0.004 || u_index2[id] == 0) return;
    const float hd = key_depth(u_key2[id]);
    if (hd <= 0.0) return;
    int n = 0;
    [unroll] for (int k = 0; k < 8; ++k)
    {
        const int2 q = int2(id) + dir8(k);
        if (!in_bounds(q) || u_index2[q] == 0 || abs(u_warped[q].a - 0.75) > 0.004) continue;
        if (abs(key_depth(u_key2[q]) - hd) <= hd * 0.05) ++n;
    }
    bool take = (g_fill & 8388608) != 0 && n >= 4;
    if (!take && (g_fill & 33554432) != 0)
    {
        float nh = 0.0, nf = 0.0;
        [loop] for (int yy = -16; yy <= 16; yy += 4)
        [loop] for (int xx = -16; xx <= 16; xx += 4)
        {
            const int2 q = int2(id) + int2(xx, yy);
            if (!in_bounds(q)) continue;
            const float qa = u_warped[q].a;
            if (qa <= 0.0 || qa >= 0.99) continue;
            nf += 1.0;
            if (abs(qa - 0.75) <= 0.004) nh += 1.0;
        }
        take = nh > 0.0 && nh >= 0.05 * nf;
    }
    if (!take) return;
    [loop] for (int y = -3; y <= 3; ++y)
    [loop] for (int x = -3; x <= 3; ++x)
    {
        const int2 q = int2(id) + int2(x, y);
        if (in_bounds(q) && u_index[q] != 0) return;             // a landed pixel within 3 px: the gap's edge
    }
    u_warped[id] = float4(hist_enc(u_hist_b[from_index(u_index2[id] - 1)].rgb), 0.745);
}
[numthreads(8, 8, 1)]
void stripe_cs(uint2 id : SV_DispatchThreadID) { stripe_px(id); }   // the whole screen, one thread per pixel
[numthreads(8, 8, 1)]
void stripe_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // one thread group per listed 8x8 tile (ExecuteIndirect)
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    stripe_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy);
}

// Pinched strips (g_resample bit 20, 2026-11-17): a history-filled pixel squeezed between two nearer parts of the
// character on opposite sides (the strip between the back of the head and the collar as he turns): the game shows him
// there, the history only ever held the wall. Along one of the 4 opposite direction pairs both sides reach a landed
// pixel at least 1.3x nearer than the history's surface within 24 px (diagonals 17 steps), the two agreeing within
// 25 %: the inverse-distance mix of those two. pinch_sim.py, 8 truth dumps: where the game shows the nearer surface
// |log err| ~0.5 -> ~0.2 on ~65k px; where it shows the history's surface (~8.6k px) 0.2 -> ~0.7.
bool pinch_side(int2 p, int2 dir, int steps, float nd, out float dist, out float dep, out float3 col)
{
    dist = 0.0; dep = 0.0; col = 0;
    [loop] for (int s = 1; s <= steps; ++s)
    {
        const int2 q = p + dir * s;
        if (!in_bounds(q)) return false;
        if (u_index[q] == 0) continue;
        const float kq = key_depth(u_key[q]);
        if (kq <= nd) continue;   // the history's own surface (or farther), landed: look on
        dist = float(s) * (dir.x != 0 && dir.y != 0 ? 1.414 : 1.0);
        dep = kq;
        col = hist_lin(u_warped[q].rgb);
        return true;
    }
    return false;
}
void pinch_px(uint2 id)
{
    if (any(id >= g_out_size)) return;
    if (abs(u_warped[id].a - 0.75) > 0.004 || u_index2[id] == 0) return;
    const float hd = key_depth(u_key2[id]);
    if (hd <= 0.0) return;
    const float nd = hd * 1.3;
    float3 acc = 0;
    float wsum = 0.0;
    [loop] for (int k = 0; k < 4; ++k)
    {
        const int2 dir = k == 0 ? int2(1, 0) : (k == 1 ? int2(0, 1) : (k == 2 ? int2(1, 1) : int2(1, -1)));
        const int steps = k < 2 ? 24 : 17;
        float d0, e0, d1, e1;
        float3 c0, c1;
        if (!pinch_side(int2(id), dir, steps, nd, d0, e0, c0)) continue;
        if (!pinch_side(int2(id), -dir, steps, nd, d1, e1, c1)) continue;
        if (abs(e0 - e1) >= 0.25 * max(e0, e1)) continue;
        const float w0 = 1.0 / max(d0, 1.0), w1 = 1.0 / max(d1, 1.0);
        acc += w0 * c0 + w1 * c1;
        wsum += w0 + w1;
    }
    if (wsum <= 0.0) return;
    u_warped[id] = float4(hist_enc(acc / wsum), 0.4);
}
[numthreads(8, 8, 1)]
void pinch_cs(uint2 id : SV_DispatchThreadID) { pinch_px(id); }   // the whole screen, one thread per pixel
[numthreads(8, 8, 1)]
void pinch_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // one thread group per listed 8x8 tile (ExecuteIndirect)
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    pinch_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy);
}

// Second fill, after the history is in place: gaps that only had warped pixels to average from (next to a
// character those are mostly the character, which left coat-coloured strips at the edge of history-filled
// gaps) are refilled from the farthest surface around them, now including the history-filled pixels. Only
// pixels marked 0.5 are rewritten (to 0.55) and only pixels >= 0.75 are read, so the pass needs no second buffer.
void refill_px(uint2 id)
{
    if (any(id >= g_out_size)) return;
    if (abs(u_warped[id].a - 0.5) > 0.01) return;
    [loop] for (int s = 0; s < 3; ++s)
    {
        int st = s == 0 ? 1 : (s == 1 ? 3 : 9);
        float farthest = 3.4e38;
        [loop] for (int y = -4; y <= 4; ++y)
        [loop] for (int x = -4; x <= 4; ++x)
        {
            int2 q = int2(id) + int2(x, y) * st;
            if (!in_bounds(q)) continue;
            float a = u_warped[q].a;
            float dq = a > 0.99 ? (u_index[q] != 0 ? key_depth(u_key[q]) : 0.0) : (a > 0.74 && u_index2[q] != 0 ? key_depth(u_key2[q]) : 0.0);
            if (dq > 0.0) farthest = min(farthest, dq);
        }
        if (farthest >= 3.4e38) continue;
        float3 c = 0;
        float wsum = 0;
        [loop] for (int y2 = -4; y2 <= 4; ++y2)
        [loop] for (int x2 = -4; x2 <= 4; ++x2)
        {
            int2 q = int2(id) + int2(x2, y2) * st;
            if (!in_bounds(q)) continue;
            float4 wq = u_warped[q];
            float dq = wq.a > 0.99 ? (u_index[q] != 0 ? key_depth(u_key[q]) : 0.0) : (wq.a > 0.74 && u_index2[q] != 0 ? key_depth(u_key2[q]) : 0.0);
            if (dq <= 0.0 || dq > farthest * 1.05 + 1e-7) continue;
            float w = 1.0 / (1.0 + float(x2 * x2 + y2 * y2));
            c += hist_lin(wq.rgb) * w;
            wsum += w;
        }
        if (wsum > 0.0)
        {
            u_warped[id] = float4(hist_enc(c / wsum), 0.55);
            return;
        }
    }
}
[numthreads(8, 8, 1)]
void refill_cs(uint2 id : SV_DispatchThreadID) { refill_px(id); }   // the whole screen, one thread per pixel
[numthreads(8, 8, 1)]
void refill_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // one thread group per listed 8x8 tile (ExecuteIndirect)
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    refill_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy);
}

// Half-resolution copy of the output for the recorder (2x2 average of the encoded output).
RWTexture2D<float4> u_thumb : register(u11);
[numthreads(8, 8, 1)]
void thumb_cs(uint2 id : SV_DispatchThreadID)
{
    // left half: our output; right half: the game's own frame (for comparison; wider view when overscanning)
    uint2 ts = g_out_size / 2;
    if (id.y >= ts.y || id.x >= ts.x * 2) return;
    bool game = id.x >= ts.x;
    uint2 p = uint2(game ? id.x - ts.x : id.x, id.y) * 2;
    float4 c = game ? (t_game[p] + t_game[p + uint2(1, 0)] + t_game[p + uint2(0, 1)] + t_game[p + uint2(1, 1)]) * 0.25
                    : (u_out[p] + u_out[p + uint2(1, 0)] + u_out[p + uint2(0, 1)] + u_out[p + uint2(1, 1)]) * 0.25;
    u_thumb[id] = float4(c.rgb, 1);
}

// final = scene*(1-a) + C  ->  ours = final + (warped - hudless)*(1-a), in linear light (see stage 1)
// the game's scope replaced (port_scope_replace_edit.py, g_hdr bit 12): black outside a fixed circle (radius of the
// height x 256 in bits 4-11) and a red dot at the screen centre, over the scene
float3 scope_ring(uint2 id, float3 c)
{
    const float h = float(g_out_size.y);
    const float r = length(float2(id) + 0.5 - float2(g_out_size) * 0.5) / h;
    const float R = float((g_hdr >> 4) & 0xFFu) / 256.0;
    c *= 1.0 - smoothstep(R - 0.006, R + 0.006, r);
    const float a = 1.0 - smoothstep(0.0023, 0.0047, r);
    return lerp(c, encode_vis(float3(1.0, 0.04, 0.02) * 2.0).rgb, a);
}
float4 recompose(uint2 p, float3 warped)
{
    float a = t_ui[p].a;
    float4 hud = t_hud[p];
    float4 fin = t_game[p];
    if ((g_hdr & 4096u) != 0)   // the scope ring (port_scope_tail_hud_edit.py): the UI's own light, the world's precision leak dropped
    {
        const bool pq = (g_hdr & 1u) != 0;
        const float3 fl = pq ? pq_to_linear(fin.rgb) : pow(saturate(fin.rgb), 2.2);
        const float3 hl = pq ? pq_to_linear(hud.rgb) : pow(saturate(hud.rgb), 2.2);
        const float3 wl = pq ? pq_to_linear(warped) : pow(saturate(warped), 2.2);
        const float3 lin = max(fl - hl * (1.0 - a) - hl * 0.02, 0.0) + wl * (1.0 - a);
        return float4(pq ? linear_to_pq(lin) : pow(saturate(lin), 1.0 / 2.2), fin.a);
    }
    if ((g_hdr & 1u) != 0)
    {
        float3 lin = pq_to_linear(fin.rgb) + (pq_to_linear(warped) - pq_to_linear(hud.rgb)) * (1.0 - a);
        return float4(linear_to_pq(max(lin, 0.0)), fin.a);
    }
    return float4(saturate(fin.rgb + (warped - hud.rgb) * (1.0 - a)), fin.a);
}

float3 apply_gain(float3 c, float g)
{
    if ((g_hdr & 1u) != 0) return linear_to_pq(pq_to_linear(c) * g);
    return pow(saturate(pow(saturate(c), 2.2) * g), 1.0 / 2.2);
}

// ---------------------------------------------------------------- seam heal
// A history-filled gap shows the background as it looked when it was last seen; where its brightness no longer
// matches the same surface visible around the gap, the gap shows as a differently lit patch with a seam at its edge.
// (Until 2026-11-15 each 4x4 block marched 8 rays to the gap's edge and averaged the steps they found there: that drew
// a diamond lattice. Now: read at the rim, spread smoothly - heal_cs, heal_pull_*_cs, heal_resolve_cs below.) The ray version, measured against the game's next frame, error of the history fill (where it shows
// the right surface) 0.236 -> 0.202, 0.159 -> 0.109, 0.103 -> 0.092, 0.156 -> 0.144 in four dumps.
static const float kHealMaxLog = 0.47000363;   // log(1.6)
bool is_gap(int2 q) { return abs(u_warped[q].a - 0.75) < 0.01; }
// gap fill 2 or 3 px away in one of the 8 directions (the seam's line sits in the first few px of background)
bool gap_close(int2 p, bool fast)   // fast: the 2 px ring only
{
    bool hit = false;
    [loop] for (int s = 2; s <= (fast ? 2 : 3) && !hit; ++s)   // the 3 px ring only where the 2 px ring found nothing
    {
        [unroll] for (int k = 0; k < 8; ++k)
        {
            const int2 q = p + dir8(k) * s;
            if (in_bounds(q) && is_gap(q)) hit = true;
        }
    }
    return hit;
}
float heal_lum(float3 c) { float3 l = hist_lin(c); return (l.r + l.g + l.b) * (1.0 / 3.0); }

// heal_tex is an atlas, in 4x4 blocks: [0, qw) the final gain per block (log gain, weight: what heal_apply and the
// learned-heal features read) | [qw, 2qw) rim readings (log step, weight) | [2qw, 3qw) far weight (factor, 1 = gap
// block) | [3qw, ..) the rim readings' levels 1-6 stacked downwards (mean step, mean weight).
// Why: reading the step per block along 8 rays drew a diamond lattice (neighbouring blocks hit different rim points).
// Read only at the rim and spread smoothly, as train_tools/nm_two_anchor.py scored it (2026-11-14: distance-weighted
// mismatch -27% on 29 gameplay dumps far-weighted, -21% uniform).
int2 heal_q() { return int2((g_out_size + 3) / 4); }
int2 heal_lsize(int L) { const int2 q = heal_q(); return (q + (1 << L) - 1) >> L; }
int2 heal_lorg(int L)
{
    int y = 0;
    [loop] for (int l = 1; l < L; ++l) y += heal_lsize(l).y;
    return int2(3 * heal_q().x, y);
}

// Per 4x4 block: the rim reading (where the block's 18 px window holds both gap fill and the same surface visible
// beside it: mean log luminance of that surface minus the fill's) and the far weight d_occ / (d_occ + d_rim) (g_fill
// 16777216; d_rim = distance along 8 rays to the same surface past the gap, at most 256 px; d_occ = to the object that
// uncovered it, a landed pixel >= 15% nearer, marching on through other fills; none within 256 px = 512).

// Self-calibrated seam dip (g_resample bit 2): in our own generated frame, landed background's mean log brightness at
// distance d (1..15 px, along the 8 rays) from history fill, minus the same surface (depth within 15 %) 16-24 px from
// the fill, over the whole seam: per distance a 128-bin histogram (0.005 wide, -0.32..+0.32; rl buffer after the
// exposure result), its median (dip_median_cs; the mean was dragged up by bright outliers), and landed background at
// distance d brightened by the median dip (never darkened, at most +0.3 log).
float dip_L(float3 c) { return log(heal_lum(c) + 0.01); }
bool dip_probe(int2 p, bool want_l, out int d, out float lref)
{
    d = 0; lref = 0.0;
    if (u_warped[p].a < 0.99 || u_index[p] == 0) return false;
    const float kd = key_depth(u_key[p]);
    if (kd <= 0.0) return false;
    bool near = false;
    const int2 tp = p / 8, tmax = int2(dip_tw(), dip_th()) - 1;
    [unroll] for (int y = -2; y <= 2; ++y)
    [unroll] for (int x = -2; x <= 2; ++x)
    {
        const int2 t = tp + int2(x, y);
        if (all(t >= 0) && all(t <= tmax) && u_rl.Load(dip_tile_addr(t)) != 0u) near = true;
    }
    if (!near) return false;
    int kb = -1, sb = 99;
    [loop] for (int k = 0; k < 8; ++k)
    {
        const int2 dir = dir8(k);
        [loop] for (int s = 1; s <= 15; ++s)
        {
            if (s >= sb) break;
            const int2 q = p + dir * s;
            if (!in_bounds(q)) break;
            if (is_gap(q)) { sb = s; kb = k; break; }
        }
    }
    if (kb < 0) return false;
    const int2 away = -dir8(kb), perp = int2(-away.y, away.x);
    float zs = 0.0, zn = 0.0;
    float dq[9]; float lq[9];
    [unroll] for (int i = 0; i < 9; ++i)
    {
        dq[i] = 0.0; lq[i] = 0.0;
        const int2 q = p + away * (16 - sb + (i / 3) * 4) + perp * ((i % 3) * 6 - 6);
        if (!in_bounds(q) || u_index[q] == 0 || u_warped[q].a < 0.99) continue;
        dq[i] = key_depth(u_key[q]);
        if (dq[i] <= 0.0) continue;
        if (want_l) lq[i] = dip_L(u_warped[q].rgb);
        zs += dq[i]; zn += 1.0;
    }
    if (zn < 4.0) return false;
    const float kz = zs / zn;
    if (abs(kd - kz) > 0.15 * kz) return false;
    float ls = 0.0, ln = 0.0;
    [unroll] for (int j = 0; j < 9; ++j)
        if (dq[j] > 0.0 && abs(dq[j] - kz) < 0.15 * kz) { ls += lq[j]; ln += 1.0; }
    if (ln < 4.0) return false;
    d = sb; lref = ls / ln;
    return true;
}
// per 8x8 tile: 1 if it holds history fill (the probe's quick test, 5x5 tiles around it)
[numthreads(8, 8, 1)]
void dip_tiles_cs(uint2 id : SV_DispatchThreadID)
{
    if (id.x >= dip_tw() || id.y >= dip_th() || (g_resample & 4u) == 0) return;
    if (!tile_active(id * 8u)) { u_rl.Store(dip_tile_addr(int2(id)), 0u); return; }
    uint any_gap = 0u;
    [loop] for (int y = 0; y < 8; ++y)
    [loop] for (int x = 0; x < 8; ++x)
    {
        const int2 q = int2(id) * 8 + int2(x, y);
        if (in_bounds(q) && is_gap(q)) { any_gap = 1u; break; }
    }
    u_rl.Store(dip_tile_addr(int2(id)), any_gap);
}
[numthreads(64, 1, 1)]
void dip_clear_cs(uint3 id : SV_DispatchThreadID)
{
    if (id.x < 16u * kDipBins + 32u) u_rl.Store(dip_base() + id.x * 4u, 0u);
}
[numthreads(8, 8, 1)]
void dip_measure_cs(uint2 id : SV_DispatchThreadID)
{
    const uint2 p = id * 2u;   // one thread per 2x2 pixels (dispatched at half size)
    if (any(p >= g_out_size) || (g_resample & 4u) == 0 || !tile_active(p)) return;
    int d; float lref;
    if (!dip_probe(int2(p), true, d, lref)) return;
    const float e = dip_L(u_warped[p].rgb) - lref;
    const uint bin = uint(clamp(floor(e / kDipW) + float(kDipBins / 2u), 0.0, float(kDipBins - 1u)));
    uint o;
    u_rl.InterlockedAdd(dip_base() + (uint(d) * kDipBins + bin) * 4u, 1u, o);
}
[numthreads(16, 1, 1)]
void dip_median_cs(uint3 id : SV_DispatchThreadID)
{
    const uint d = id.x;
    if (d >= 16u) return;
    uint n = 0u;
    [loop] for (uint b = 0u; b < kDipBins; ++b) n += u_rl.Load(dip_base() + (d * kDipBins + b) * 4u);
    float med = 0.0;
    if (n > 0u) {
        const float half_n = 0.5 * float(n);
        uint c = 0u;
        [loop] for (uint b2 = 0u; b2 < kDipBins; ++b2)
        {
            const uint h = u_rl.Load(dip_base() + (d * kDipBins + b2) * 4u);
            if (float(c + h) >= half_n) {
                med = (float(b2) - float(kDipBins / 2u) + (half_n - float(c)) / float(max(h, 1u))) * kDipW;
                break;
            }
            c += h;
        }
    }
    u_rl.Store(dip_res() + d * 4u, asuint(med));
    u_rl.Store(dip_res() + 64u + d * 4u, n);
}
void dip_apply_px(uint2 id)
{
    if (any(id >= g_out_size) || (g_resample & 4u) == 0) return;
    int d; float lref;
    if (!dip_probe(int2(id), false, d, lref)) return;
    const uint n = u_rl.Load(dip_res() + 64u + uint(d) * 4u);
    if (n < 50u) return;
    const float D = asfloat(u_rl.Load(dip_res() + uint(d) * 4u));
    const float g = clamp(-D * float((g_resample >> 8) & 255u) * 0.01, 0.0, 0.3);
    if (g < 0.002) return;
    const float4 wv = u_warped[id];
    u_warped[id] = float4(apply_gain(wv.rgb, exp(g)), wv.a);
}
[numthreads(8, 8, 1)]
void dip_apply_cs(uint2 id : SV_DispatchThreadID) { dip_apply_px(id); }   // the whole screen, one thread per pixel
[numthreads(8, 8, 1)]
void dip_apply_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // one thread group per listed 8x8 tile (ExecuteIndirect)
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    dip_apply_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy);
}

// Regional relight (g_resample bit 24, 2026-11-18): covered copies follow the change of a whole area, not of a block.
// Per 8x8-block cell (128 px): the median of its blocks' change - frame / fresh copy summed over the steady surfaces
// (hist_measure_cs, +40 / +44), blocks with 16+ samples - stored where 16+ of its 64 blocks measured. A moving shadow or
// flashlight edge changes a few blocks of a cell, each point once (median ~0); an explosion fading or a flashlight
// switched off changes most of them. (In the old resolve-gate region; the warp's
// tile pass overwrites it later in the frame, after hist_resolve_cs has read it.)
[numthreads(64, 1, 1)]
void rl_region_cs(uint3 id : SV_DispatchThreadID)
{
    const uint cw = rlc_w(), ch = rlc_h();
    if (id.x >= cw * ch) return;
    const int2 c = int2(id.x % cw, id.x / cw), nb = int2(rl_bx(), rl_by());
    float v[64];
    uint n = 0u;
    [loop] for (int y = 0; y < 8; ++y)
    [loop] for (int x = 0; x < 8; ++x)
    {
        const int2 b = c * 8 + int2(x, y);
        if (any(b >= nb)) continue;
        const uint a = rl_addr(uint2(b));
        if (u_rl.Load(a + 48u) < 16u) continue;
        const float sf = float(u_rl.Load(a + 40u)), sc = float(u_rl.Load(a + 44u));
        if (sf <= 0.0 || sc <= 0.0) continue;
        v[n] = clamp(log(sf) - log(sc), -1.6, 1.6);
        ++n;
    }
    float med = 0.0;
    if (n >= 16u)
    {
        // The median by rank: the smallest value with more than k values at or below it. (2026-11-24) By bisection on the
        // value (lo always has <= k values at or below it), then the smallest value above lo: 21 passes over the values
        // instead of up to 64 (the compare-everything loop was 0.5 ms from DXC). Equal to 3e-6.
        const uint k = n / 2u;
        float lo = -1.7, hi = 1.6;
        [loop] for (uint s = 0u; s < 20u; ++s)
        {
            const float mid = 0.5 * (lo + hi);
            uint le = 0u;
            [loop] for (uint j = 0u; j < n; ++j) le += v[j] <= mid ? 1u : 0u;
            if (le > k) hi = mid; else lo = mid;
        }
        med = 1.6;
        [loop] for (uint i = 0u; i < n; ++i) med = min(med, v[i] > lo ? v[i] : 1.6);
    }
    u_rl.Store2(rlm_addr(c), uint2(asuint(med), n));
}

void heal_px(uint2 id, int test)   // test (timing only): 1 = stop after the gap test, 2 = no far-weight walk
{
    const int2 q = heal_q();
    if (any(int2(id) >= q)) return;
    const int2 pr = int2(q.x, 0) + int2(id), pf = int2(2 * q.x, 0) + int2(id);
    u_heal[int2(id)] = float2(0, 0);                      // the final gain: heal_resolve_cs
    if (!tile_active(id * 4u)) { u_heal[pr] = float2(0, 0); u_heal[pf] = float2(1, 0); return; }   // no gap in an unmarked block
    int2 o = int2(-1, -1);
    float best = 1e9;
    [unroll] for (int y = 0; y < 4; ++y)
    [unroll] for (int x = 0; x < 4; ++x)
    {
        int2 p = int2(id) * 4 + int2(x, y);
        float dd = (x - 1.5) * (x - 1.5) + (y - 1.5) * (y - 1.5);
        if (dd < best && in_bounds(p) && is_gap(p)) { best = dd; o = p; }
    }
    if (o.x < 0) { u_heal[pr] = float2(0, 0); u_heal[pf] = float2(1, 0); return; }
    if (test == 1) { u_heal[pr] = float2(0, 0); u_heal[pf] = float2(1, 1); return; }
    // rim reading
    const int2 ctr = int2(id) * 4 + 2;
    bool rim_near = true;   // could a landed pixel be within the +-8 px the readings cover? (the 8x8 tiles' landed bits)
    if ((g_resample & 268435456u) != 0)   // (with the tile skip: mix_tiles_cs wrote the bits)
    {
        const int2 t0 = max(ctr - 8, int2(0, 0)) >> 3, t1 = min(ctr + 8, int2(g_out_size) - 1) >> 3;
        uint lm = 0u;
        [loop] for (int ty = t0.y; ty <= t1.y; ++ty)
        [loop] for (int tx = t0.x; tx <= t1.x; ++tx) lm |= u_rl.Load(act_raw_addr(int2(tx, ty)));
        rim_near = (lm & 2u) != 0u;
    }
    float gz = 0.0, gzn = 0.0;
    const bool need_d = rim_near || u_index2[o] == 0;   // (deep in a gap with a copy of its own: gd is that copy, the readings stay 0)
    [loop] for (int yy = need_d ? -8 : 9; yy <= 8; yy += 2)
    [loop] for (int xx = -8; xx <= 8; xx += 2)
    {
        const int2 p = ctr + int2(xx, yy);
        if (in_bounds(p) && is_gap(p) && u_index2[p] != 0) { gz += key_depth(u_key2[p]); gzn += 1.0; }
    }
    const float hd = gz / max(gzn, 1.0);
    // the copy depth here: the block's own copy, or (borrowed history fill only, no copy of its own) the copies around it
    const float gd = u_index2[o] != 0 ? key_depth(u_key2[o]) : (gzn > 0.0 ? hd : 0.0);
    if (gd <= 0.0) { u_heal[pr] = float2(0, 0); u_heal[pf] = float2(1, 0); return; }
    float gl = 0.0, gn = 0.0, ll = 0.0, ln = 0.0;
    const int st = test == 4 ? 4 : 2;            // candidate 4: every 4th pixel (25 samples), each counted for 3.24
    const float wq = test == 4 ? 3.24 : 1.0;
    [loop] for (int y2 = rim_near ? -8 : 9; y2 <= 8; y2 += st)
    [loop] for (int x2 = -8; x2 <= 8; x2 += st)
    {
        const int2 p = ctr + int2(x2, y2);
        if (!in_bounds(p)) continue;
        const float4 wp = u_warped[p];
        if (abs(wp.a - 0.75) < 0.01) { gl += wq * log(heal_lum(wp.rgb) + 0.01); gn += wq; }
        else
        {
            // (FXC evaluates every operand of && and ||: gap_close behind a real branch, only for landed samples of this depth)
            bool land = wp.a > 0.99 && u_index[p] != 0 && abs(key_depth(u_key[p]) - hd) < 0.15 * hd;
            [branch] if (land && (g_fill & 2147483648u) != 0) land = !gap_close(p, test >= 3);
            if (land) { ll += wq * log(heal_lum(wp.rgb) + 0.01); ln += wq; }
        }
    }
    const bool rim = gn >= 4.0 && ln >= 8.0;
    u_heal[pr] = rim ? float2(clamp(ll / ln - gl / gn, -kHealMaxLog, kHealMaxLog), saturate(ln / 16.0) * saturate(gn / 8.0)) : float2(0, 0);
    // far weight
    float factor = 1.0;
    if ((g_fill & 16777216) != 0 && test != 2)
    {
        float d_rim = 256.0, d_occ = 512.0;
        const bool coarse = (g_resample & 2147483648u) != 0;   // 4 px steps to 32 px, 8 to 96, 16 to 256
        [unroll] for (int k = 0; k < 8; ++k)
        {
            const int2 dir = dir8(k);
            const float dl = k < 4 ? 1.0 : 1.41421356;
            bool past = false;                            // past the gap, through other fills
            [loop] for (int s = 4; s <= 256; s += (coarse && s >= 32) ? (s >= 96 ? 16 : 8) : 4)
            {
                const int2 p = o + dir * s;
                if (!in_bounds(p)) break;
                const float pa = u_warped[p].a;
                if (abs(pa - 0.75) < 0.01) continue;
                if (pa > 0.99 && u_index[p] != 0)
                {
                    const float kd = key_depth(u_key[p]);
                    if (kd > gd * 1.15) d_occ = min(d_occ, float(s) * dl);
                    else if (!past && abs(kd - gd) <= gd * 0.15) d_rim = min(d_rim, float(s) * dl);
                    break;
                }
                if (pa <= 0.0) break;
                past = true;
            }
        }
        factor = d_occ / (d_occ + d_rim);
    }
    u_heal[pf] = float2(factor, 1.0);
}
[numthreads(8, 8, 1)]
void heal_cs(uint2 id : SV_DispatchThreadID) { heal_px(id, 0); }
[numthreads(8, 8, 1)]
void heal_t1_cs(uint2 id : SV_DispatchThreadID) { heal_px(id, 1); }   // timing test: the gate only
[numthreads(8, 8, 1)]
void heal_t2_cs(uint2 id : SV_DispatchThreadID) { heal_px(id, 2); }   // timing test: no walk
[numthreads(8, 8, 1)]
void heal_t3_cs(uint2 id : SV_DispatchThreadID) { heal_px(id, 3); }   // candidate: 2 px seam-line test
[numthreads(8, 8, 1)]
void heal_t4_cs(uint2 id : SV_DispatchThreadID) { heal_px(id, 4); }   // candidate: that + sparse readings

// Levels L0..L1 of the rim readings' pyramid, each texel from a 2^n x 2^n footprint of level src (0 = the readings).
void heal_pull(uint2 id, int L0, int L1, int srcL)
{
    const int2 q = heal_q();
    [loop] for (int L = L0; L <= L1; ++L)
    {
        const int2 org = heal_lorg(L), sz = heal_lsize(L);
        if (int(id.x) >= sz.x || int(id.y) < org.y || int(id.y) >= org.y + sz.y) continue;
        const int2 t = int2(int(id.x), int(id.y) - org.y);
        const int f = 1 << (L - srcL);
        const int2 so = srcL == 0 ? int2(q.x, 0) : heal_lorg(srcL);
        const int2 ss = srcL == 0 ? q : heal_lsize(srcL);
        float vw = 0.0, ws = 0.0, n = 0.0;
        [loop] for (int y = 0; y < f; ++y)
        [loop] for (int x = 0; x < f; ++x)
        {
            const int2 sp = t * f + int2(x, y);
            if (any(sp >= ss)) continue;
            const float2 h = u_heal[so + sp];
            vw += h.x * h.y; ws += h.y; n += 1.0;
        }
        u_heal[org + t] = float2(ws > 1e-6 ? vw / ws : 0.0, n > 0.0 ? ws / n : 0.0);
        return;
    }
}
[numthreads(8, 8, 1)]
void heal_pull_lo_cs(uint2 id : SV_DispatchThreadID) { heal_pull(id, 1, 3, 0); }
[numthreads(8, 8, 1)]
void heal_pull_hi_cs(uint2 id : SV_DispatchThreadID) { heal_pull(id, 4, 6, 3); }

// Per gap block: the rim readings spread to it (its own reading plus each level sampled bilinearly at the block,
// weighted by coverage and by 0.5^level, so the nearest readings dominate and nothing steps between blocks), times
// the far weight averaged over the 5x5 blocks around it.
[numthreads(8, 8, 1)]
void heal_resolve_cs(uint2 id : SV_DispatchThreadID)
{
    const int2 q = heal_q();
    const int2 bk = int2(id);
    if (any(bk >= q)) return;
    if (u_heal[int2(2 * q.x, 0) + bk].y <= 0.0) { u_heal[bk] = float2(0, 0); return; }
    const float2 r0 = u_heal[int2(q.x, 0) + bk];
    float num = r0.x * r0.y, den = r0.y, cov = r0.y;
    [loop] for (int L = 1; L <= 6; ++L)
    {
        const float sL = exp2(-float(L));
        const int2 org = heal_lorg(L), sz = heal_lsize(L);
        const float2 fp = (float2(bk) + 0.5) / float(1 << L) - 0.5;
        const int2 i0 = int2(floor(fp));
        const float2 tt = fp - floor(fp);
        [unroll] for (int y = 0; y < 2; ++y)
        [unroll] for (int x = 0; x < 2; ++x)
        {
            const int2 sp = clamp(i0 + int2(x, y), int2(0, 0), sz - 1);
            const float bw = (x != 0 ? tt.x : 1.0 - tt.x) * (y != 0 ? tt.y : 1.0 - tt.y);
            const float2 h = u_heal[org + sp];
            num += sL * bw * h.x * h.y;
            den += sL * bw * h.y;
            cov += bw * h.y;
        }
    }
    if (den < 1e-9) { u_heal[bk] = float2(0, 0); u_heal[int2(q.x, 0) + bk] = float2(0, 0); return; }
    float fs = 0.0, fn = 0.0;
    [unroll] for (int y3 = -2; y3 <= 2; ++y3)
    [unroll] for (int x3 = -2; x3 <= 2; ++x3)
    {
        const int2 p = clamp(bk + int2(x3, y3), int2(0, 0), q - 1);
        const float2 f2 = u_heal[int2(2 * q.x, 0) + p];
        if (f2.y > 0.0) { fs += f2.x; fn += 1.0; }
    }
    // into this block's rim-reading texel (only this thread reads it); heal_blur_cs writes the final gain
    u_heal[int2(q.x, 0) + bk] = float2(clamp(num / den, -kHealMaxLog, kHealMaxLog) * fs / max(fn, 1.0), saturate(cov / 0.01));
}

// The spread gain blurred over 9x9 blocks of the gap (weighted by coverage), so no soft step shows where the finest
// level holding readings changes. Final gain per block -> [0, qw).
[numthreads(8, 8, 1)]
void heal_blur_cs(uint2 id : SV_DispatchThreadID)
{
    const int2 q = heal_q();
    const int2 bk = int2(id);
    if (any(bk >= q)) return;
    if (u_heal[int2(2 * q.x, 0) + bk].y <= 0.0) { u_heal[bk] = float2(0, 0); return; }
    float gs = 0.0, ws = 0.0, n = 0.0;
    [loop] for (int y = -4; y <= 4; ++y)
    [loop] for (int x = -4; x <= 4; ++x)
    {
        const int2 p = clamp(bk + int2(x, y), int2(0, 0), q - 1);
        if (u_heal[int2(2 * q.x, 0) + p].y <= 0.0) continue;
        const float2 h = u_heal[int2(q.x, 0) + p];
        gs += h.y * h.x; ws += h.y; n += 1.0;
    }
    u_heal[bk] = ws > 1e-6 ? float2(gs / ws, ws / max(n, 1.0)) : float2(0, 0);
}

// ---------------------------------------------------------------- learned heal
// A small U-Net (train_tools/train.py) predicts, per 8x8 block, an RGB brightness correction for the history fill from
// what is visible around it. Held-out samples: void error 0.186 -> 0.153 (4 px version), badly-off voids 0.555 -> 0.340.
// Runs after the seam heal and the refill, as trained. Layer parameters arrive in the g_p2c root constants (unused by
// these passes, restored afterwards): nnp(0..15).
uint nnp(uint i) { return asuint(g_p2c[i >> 2][i & 3]); }

// inputs per 8x8 block, exactly as common.py features() (pooled to 8 px): nnp 0,1 = blocks wide / high
[numthreads(8, 8, 1)]
void nn_feat_cs(uint2 id : SV_DispatchThreadID)
{
    const uint W0 = nnp(0), H0 = nnp(1);
    if (id.x >= W0 || id.y >= H0) return;
    float3 sl = 0, sh = 0;
    float nl = 0, nh = 0, no = 0, dl = 0, dh = 0;
    [loop] for (int y = 0; y < 8; ++y)
    [loop] for (int x = 0; x < 8; ++x)
    {
        const int2 p = int2(id) * 8 + int2(x, y);
        const float4 w = u_warped[p];
        if (abs(w.a - 1.0) < 0.01)
        {
            sl += log(1.0 + max(hist_lin(w.rgb) * 100.0, 0.0));
            nl += 1.0;
            dl += log(max(key_depth(u_key[p]), 1e-7) * 1000.0);
        }
        else if (abs(w.a - 0.75) < 0.01)
        {
            sh += log(1.0 + max(hist_lin(w.rgb) * 100.0, 0.0));
            nh += 1.0;
            dh += log(max(key_depth(u_key2[p]), 1e-7) * 1000.0);
        }
        if (w.a < 0.6) no += 1.0;
    }
    float f[13];
    const float3 ml = nl > 0.0 ? sl / nl : 0.0, mh = nh > 0.0 ? sh / nh : 0.0;
    f[0] = ml.r; f[1] = ml.g; f[2] = ml.b; f[3] = nl / 64.0;
    f[4] = mh.r; f[5] = mh.g; f[6] = mh.b; f[7] = nh / 64.0;
    f[8] = no / 64.0;
    f[9] = nl > 0.0 ? dl / nl : 0.0;
    f[10] = nh > 0.0 ? dh / nh : 0.0;
    const int2 qmax = int2((g_out_size + 3) / 4) - 1;
    float2 hs = 0;
    [unroll] for (int j = 0; j < 4; ++j) hs += u_heal[min(int2(id) * 2 + int2(j & 1, j >> 1), qmax)];
    f[11] = hs.x * 0.25; f[12] = hs.y * 0.25;
    const uint N0 = W0 * H0, i0 = id.y * W0 + id.x;
    [unroll] for (int c = 0; c < 13; ++c) u_nn[c * N0 + i0] = f[c];
}

// one convolution: out[co] = act(bias + sum over (A then B) channels of a k x k window). A is read at this level from
// its own size: 0 = same size, 1 = 2x2 max pool of a larger tensor, 2 = nearest upsampling of a smaller one.
// nnp: 0 A offset, 1 Ca, 2 A mode, 3 A width, 4 A height, 5 B offset, 6 Cb, 7 out offset, 8 Cout, 9 W, 10 H,
//      11 weight offset (floats, block layout), 12 kernel size (1 or 3), 13 activation (0 none, 1 ReLU,
//      2 0.7*tanh*strength), 14 strength (float)
// A group makes 8 output channels (z = which 8) of an 8x8 tile of positions. Input channels go in chunks of 8: the
// group loads their 10x10 tile and their weights into groupshared memory once, then every thread works from there.
// Weights are stored per layer as [Cout/8][Cin][k*k][8], then biases [Cout/8][8] (reordered from train.py's layout
// when the model is loaded). (One thread per output value re-reading everything from memory: 8 ms per generated
// frame; one thread per 8 outputs still reading from memory: 4.6 ms.)
groupshared float s_nn_in[8 * 100];
// nnp(15) = 1: the learned judge's buffers (u_jn, u_jw) instead of the heal's
float nn_rd(bool j, uint i) { [branch] if (j) return u_jn[i]; return u_nn[i]; }
float4 nn_w4(bool j, uint b) { [branch] if (j) return asfloat(u_jw.Load4(b)); return asfloat(u_nnw.Load4(b)); }
groupshared float4 s_nn_w[8 * 9 * 2];

float nn_in(bool j, uint ci, uint Ca, uint aoff, uint amode, int Wa, int Ha, uint boff, int W, int H, int x, int y)
{
    if (x < 0 || y < 0 || x >= W || y >= H) return 0.0;
    if (ci < Ca)
    {
        const uint base = aoff + ci * uint(Wa * Ha);
        if (amode == 0) return nn_rd(j, base + uint(y * Wa + x));
        if (amode == 1)
        {
            const uint q = base + uint((2 * y) * Wa + 2 * x);
            return max(max(nn_rd(j, q), nn_rd(j, q + 1)), max(nn_rd(j, q + uint(Wa)), nn_rd(j, q + uint(Wa) + 1)));
        }
        return nn_rd(j, base + uint(((y * Ha) / H) * Wa + (x * Wa) / W));
    }
    return nn_rd(j, boff + (ci - Ca) * uint(W * H) + uint(y * W + x));
}

[numthreads(8, 8, 1)]
void nn_conv_cs(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const int W = int(nnp(9)), H = int(nnp(10));
    const uint aoff = nnp(0), Ca = nnp(1), amode = nnp(2), boff = nnp(5), Cb = nnp(6);
    const int Wa = int(nnp(3)), Ha = int(nnp(4));
    const uint Cin = Ca + Cb, k = nnp(12), woff = nnp(11), cout = nnp(8), blk = gid.z;
    const uint kk = k * k, nblk = (cout + 7) / 8;
    const int r = int(k) / 2;
    const uint tid = gtid.y * 8 + gtid.x;
    const bool jd = nnp(15) != 0;   // (j is a loop variable below)
    const int x0 = int(gid.x) * 8, y0 = int(gid.y) * 8;
    const uint bo = (woff + nblk * Cin * kk * 8 + blk * 8) * 4;
    float4 acc0 = nn_w4(jd, bo), acc1 = nn_w4(jd, bo + 16);
    [loop] for (uint ci0 = 0; ci0 < Cin; ci0 += 8)
    {
        // this chunk's inputs: up to 8 channels x the 10x10 tile around the group's 8x8 positions
        [loop] for (uint i = tid; i < 800; i += 64)
        {
            const uint c = i / 100, rem = i % 100, ci = ci0 + c;
            s_nn_in[i] = ci < Cin ? nn_in(jd, ci, Ca, aoff, amode, Wa, Ha, boff, W, H, x0 + int(rem % 10) - 1, y0 + int(rem / 10) - 1) : 0.0;
        }
        // and their weights for this block of 8 outputs (float4 pairs)
        const uint nw = 8 * kk * 2;
        [loop] for (uint j = tid; j < nw; j += 64)
        {
            const uint c = j / (kk * 2), rest = j % (kk * 2), ci = ci0 + c;
            s_nn_w[j] = ci < Cin ? nn_w4(jd, (woff + (blk * Cin * kk + ci * kk) * 8) * 4 + rest * 16) : float4(0, 0, 0, 0);
        }
        GroupMemoryBarrierWithGroupSync();
        const uint cn = min(8u, Cin - ci0);
        [loop] for (uint c = 0; c < cn; ++c)
        {
            [unroll] for (int t = 0; t < 9; ++t)
            {
                if (uint(t) < kk)
                {
                    const int dx = int(uint(t) % k) - r, dy = int(uint(t) / k) - r;
                    const float v = s_nn_in[c * 100 + uint((int(gtid.y) + 1 + dy) * 10 + int(gtid.x) + 1 + dx)];
                    const uint wi = (c * kk + uint(t)) * 2;
                    acc0 += v * s_nn_w[wi];
                    acc1 += v * s_nn_w[wi + 1];
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    const int px = x0 + int(gtid.x), py = y0 + int(gtid.y);
    if (px >= W || py >= H) return;
    const uint act = nnp(13);
    if (act == 1)
    {
        acc0 = max(acc0, 0.0);
        acc1 = max(acc1, 0.0);
    }
    else if (act == 2)
    {
        const float s = asfloat(nnp(14)) * 0.7;
        acc0 = s * tanh(acc0);
        acc1 = s * tanh(acc1);
    }
    const uint NB = uint(W * H), ob = nnp(7) + uint(py) * uint(W) + uint(px);
    const float o[8] = {acc0.x, acc0.y, acc0.z, acc0.w, acc1.x, acc1.y, acc1.z, acc1.w};
    [unroll] for (uint q = 0; q < 8; ++q)
    {
        const uint co = blk * 8 + q;
        if (co < cout) { if (jd) u_jn[ob + co * NB] = o[q]; else u_nn[ob + co * NB] = o[q]; }
    }
}

// apply the predicted log gain (bilinear between block centres) to history-filled pixels: nnp 0,1 = blocks, 2 = offset
[numthreads(8, 8, 1)]
void nn_apply_cs(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= g_out_size)) return;
    const float4 w = u_warped[id];
    if (abs(w.a - 0.75) > 0.01) return;
    const int W0 = int(nnp(0)), H0 = int(nnp(1));
    const uint off = nnp(2), N0 = uint(W0 * H0);
    const float2 f = (float2(id) + 0.5) / 8.0 - 0.5;
    const int2 b = int2(floor(f));
    const float2 t = f - floor(f);
    float3 g = 0;
    [unroll] for (int j = 0; j < 4; ++j)
    {
        const int2 q = clamp(b + int2(j & 1, j >> 1), int2(0, 0), int2(W0 - 1, H0 - 1));
        const float wt = ((j & 1) ? t.x : 1.0 - t.x) * ((j >> 1) ? t.y : 1.0 - t.y);
        const uint i = uint(q.y * W0 + q.x);
        g += wt * float3(u_nn[off + i], u_nn[off + N0 + i], u_nn[off + 2 * N0 + i]);
    }
    const float3 nits = max(hist_lin(w.rgb) * 100.0, 0.0);
    const float3 corr = max((nits + 1.0) * exp(g) - 1.0, 0.0);
    u_warped[id] = float4(hist_enc(corr / 100.0), 0.75);
}

// ---------------------------------------------------------------- learned judge
// train_tools/train_judge.py: per 8x8 block, the probability that the history filling the gaps there shows the wrong
// surface (the street behind Leon where his coat continues). Held-out samples (120 fps set): colour error on
// history-filled pixels 0.200 -> 0.150 at threshold 0.5 (the edge fill everywhere: 0.174, a perfect judge: 0.127).
// Runs after the seam heal and the refill, on the image the training samples show (they are saved without it).

// inputs per 8x8 block, exactly as judge_common.py features_targets(): nnp 0,1 = blocks wide / high, 2 = seam heal ran
[numthreads(8, 8, 1)]
void judge_feat_cs(uint2 id : SV_DispatchThreadID)
{
    const uint W0 = nnp(0), H0 = nnp(1);
    if (id.x >= W0 || id.y >= H0) return;
    float3 sl = 0, sh = 0, so = 0;
    float nl = 0, nh = 0, no = 0, dl = 0, dh = 0, dmin = 1e9, dmax = -1e9;
    [loop] for (int y = 0; y < 8; ++y)
    [loop] for (int x = 0; x < 8; ++x)
    {
        const int2 p = int2(id) * 8 + int2(x, y);
        const float4 w = u_warped[p];
        const float3 lc = log(1.0 + max(hist_lin(w.rgb) * 100.0, 0.0));
        if (abs(w.a - 1.0) < 0.01)
        {
            const float ld = log(max(key_depth(u_key[p]), 1e-7) * 1000.0);
            sl += lc; nl += 1.0; dl += ld;
            dmin = min(dmin, ld); dmax = max(dmax, ld);
        }
        else if (abs(w.a - 0.75) < 0.01)
        {
            sh += lc; nh += 1.0;
            dh += log(max(key_depth(u_key2[p]), 1e-7) * 1000.0);
        }
        else if (w.a < 0.6 && w.a > 0.0)
        {
            so += lc; no += 1.0;
        }
    }
    float f[18];
    const bool has = nl > 0.0;
    const float3 ml = has ? sl / nl : 0.0, mh = nh > 0.0 ? sh / nh : 0.0, mo = no > 0.0 ? so / no : 0.0;
    f[0] = ml.r; f[1] = ml.g; f[2] = ml.b; f[3] = nl / 64.0;
    f[4] = has ? dl / nl : 0.0; f[5] = has ? dmin : 0.0; f[6] = has ? dmax : 0.0;
    f[7] = mh.r; f[8] = mh.g; f[9] = mh.b; f[10] = nh / 64.0;
    f[11] = nh > 0.0 ? dh / nh : 0.0;
    f[12] = mo.r; f[13] = mo.g; f[14] = mo.b; f[15] = no / 64.0;
    float2 hs = 0;
    if (nnp(2) != 0)
    {
        const int2 qmax = int2((g_out_size + 3) / 4) - 1;
        [unroll] for (int j = 0; j < 4; ++j) hs += u_heal[min(int2(id) * 2 + int2(j & 1, j >> 1), qmax)];
    }
    f[16] = hs.x * 0.25; f[17] = hs.y * 0.25;
    const uint N0 = W0 * H0, i0 = id.y * W0 + id.x;
    [unroll] for (int c = 0; c < 18; ++c) u_jn[c * N0 + i0] = f[c];
}

// history-filled pixels whose judge logit (bilinear between block centres, so the boundary follows no 8 px grid) is
// above the threshold take the edge fill (0.52): nnp 0,1 = blocks, 2 = output offset, 3 = threshold as a logit (float)
[numthreads(8, 8, 1)]
void judge_apply_cs(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= g_out_size)) return;
    const float4 w = u_warped[id];
    if (abs(w.a - 0.75) > 0.01) return;
    const int W0 = int(nnp(0)), H0 = int(nnp(1));
    const uint off = nnp(2);
    const float2 f = (float2(id) + 0.5) / 8.0 - 0.5;
    const int2 b = int2(floor(f));
    const float2 t = f - floor(f);
    float l = 0.0;
    [unroll] for (int j = 0; j < 4; ++j)
    {
        const int2 q = clamp(b + int2(j & 1, j >> 1), int2(0, 0), int2(W0 - 1, H0 - 1));
        const float wt = ((j & 1) ? t.x : 1.0 - t.x) * ((j >> 1) ? t.y : 1.0 - t.y);
        l += wt * u_jn[off + uint(q.y * W0 + q.x)];
    }
    if (l <= asfloat(nnp(3))) return;
    float3 c;
    if (edge_fill(int2(id), c)) u_warped[id] = float4(c, 0.52);
}

// ---------------------------------------------------------------- smoothing the neighbour fills inside gaps
// The edge fill takes the first landed pixel in 8 directions, so a wide gap shows diagonal streaks and diamonds. Each
// neighbour-filled pixel (0 < alpha < 0.6) becomes the mean (log nits) of the neighbour-filled pixels around it: 9x9
// next to the gap's edge, wider grids farther in (below). Against the game's next frame (120 fps samples)
// this is slightly more accurate than the streaks at every distance from the edge (9x9: 0.194 -> 0.191 near the edge,
// 0.229 -> 0.222 at 8-32 px, 0.234 -> 0.226 beyond; 25x25 there: 0.221). Pass 1 writes u_out (compose overwrites it
// later), pass 2 copies the gap pixels back.
float3 smooth_log(float3 c) { return log(1.0 + max(hist_lin(c) * 100.0, 0.0)); }
float3 smooth_val(float3 c, int test) { return test == 2 ? c : smooth_log(c); }   // (test 2: no colour maths)
void fill_smooth_px(uint2 id, int test)   // test (timing only): 1 the gate, 2 no colour maths, 3 the 9x9 only
{
    if (any(id >= g_out_size)) return;
    const float4 w = u_warped[id];
    if (!(w.a < 0.6 && w.a > 0.0)) return;   // u_out is only read back on fill pixels (fill_smooth_copy_px): no write elsewhere
    u_out[id] = w;
    if (test == 1) return;
    float3 s = 0;
    float n = 0.0;
    bool edge = false;
    [loop] for (int y = -4; y <= 4; ++y)
    [loop] for (int x = -4; x <= 4; ++x)
    {
        const int2 q = int2(id) + int2(x, y);
        if (!in_bounds(q)) continue;
        const float4 v = u_warped[q];
        if (v.a < 0.6 && v.a > 0.0) { s += smooth_val(v.rgb, test); n += 1.0; }
        else if (v.a > 0.99) edge = true;
    }
    // farther in, a 9x9 grid at 3 px steps (25x25); where that grid sees no landed pixel either (deep inside a wide
    // gap: the wall uncovered beside Leon in a fast swing, which no frame has shown), at 8 px steps (65x65): the
    // 8-direction fill's star pattern is wider there than 25 px
    [loop] for (int lv = 0; lv < 2 && !edge && test != 3; ++lv)
    {
        const int st = lv == 0 ? 3 : 8;
        float3 s2 = 0;
        float n2 = 0.0;
        bool edge2 = false;
        [loop] for (int y = -4; y <= 4; ++y)
        [loop] for (int x = -4; x <= 4; ++x)
        {
            const int2 q = int2(id) + int2(x, y) * st;
            if (!in_bounds(q)) continue;
            const float4 v = u_warped[q];
            if (v.a < 0.6 && v.a > 0.0) { s2 += smooth_val(v.rgb, test); n2 += 1.0; }
            else if (v.a > 0.99) edge2 = true;
        }
        if (n2 >= 1.0) { s = s2; n = n2; }
        edge = edge2;
    }
    if (n < 1.0) return;
    u_out[id] = float4(test == 2 ? s / n : hist_enc((exp(s / n) - 1.0) * 0.01), w.a);
}
[numthreads(8, 8, 1)]
void fill_smooth_cs(uint2 id : SV_DispatchThreadID) { fill_smooth_px(id, 0); }   // the whole screen, one thread per pixel
[numthreads(8, 8, 1)]
void fill_smooth_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // one thread group per listed 8x8 tile (ExecuteIndirect)
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    fill_smooth_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 0);
}
[numthreads(8, 8, 1)]
void fill_smooth_t1_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // timing test: the gate only
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    fill_smooth_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 1);
}
[numthreads(8, 8, 1)]
void fill_smooth_t2_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // timing test: no colour maths
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    fill_smooth_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 2);
}
[numthreads(8, 8, 1)]
void fill_smooth_t3_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // timing test: the 9x9 only
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    fill_smooth_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy, 3);
}
void fill_smooth_copy_px(uint2 id)
{
    if (any(id >= g_out_size)) return;
    const float a = u_warped[id].a;
    if (a < 0.6 && a > 0.0) u_warped[id] = float4(u_out[id].rgb, a);   // u_out keeps 2 bits of alpha: the mark stays ours
}
[numthreads(8, 8, 1)]
void fill_smooth_copy_cs(uint2 id : SV_DispatchThreadID) { fill_smooth_copy_px(id); }   // the whole screen, one thread per pixel
[numthreads(8, 8, 1)]
void fill_smooth_copy_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // one thread group per listed 8x8 tile (ExecuteIndirect)
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    fill_smooth_copy_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy);
}

// GPU spin (present thread): one wave of dependent math for nnp(0) iterations, right before a real frame's Present, so
// the GPU is busy up to the flip. Never writes (the value can't reach 12345.678), the test only keeps the loop.
[numthreads(32, 1, 1)]
void spin_cs(uint3 id : SV_DispatchThreadID)
{
    float a = 1.0 + float(id.x) * 1e-3;
    const uint n = nnp(0);
    [loop] for (uint i = 0; i < n; ++i) a = mad(a, 1.0000001, 1e-7);
    if (a == 12345.678) u_nn[id.x] = a;
}

void heal_apply_px(uint2 id)
{
    if (any(id >= g_out_size)) return;
    const float4 w = u_warped[id];
    if (abs(w.a - 0.75) > 0.01) return;
    const float2 f = (float2(id) - 1.5) * 0.25;   // block centres at 4q + 1.5
    const int2 b = int2(floor(f));
    const float2 t = f - floor(f);
    const int2 hi = int2((g_out_size + 3) / 4) - 1;
    float num = 0.0, den = 0.0;
    [unroll] for (int y = 0; y < 2; ++y)
    [unroll] for (int x = 0; x < 2; ++x)
    {
        const float2 h = u_heal[clamp(b + int2(x, y), 0, hi)];
        const float wt = (x != 0 ? t.x : 1.0 - t.x) * (y != 0 ? t.y : 1.0 - t.y) * h.y;
        num += wt * h.x;
        den += wt;
    }
    if (den <= 1e-6) return;
    // faded out where fewer than half of the surrounding blocks have a gain (no hard edge inside the gap)
    u_warped[id] = float4(apply_gain(w.rgb, exp(num / den * saturate(den * 2.0))), 0.75);
}
[numthreads(8, 8, 1)]
void heal_apply_cs(uint2 id : SV_DispatchThreadID) { heal_apply_px(id); }   // the whole screen, one thread per pixel
[numthreads(8, 8, 1)]
void heal_apply_ti_cs(uint3 gid : SV_GroupID, uint3 gt : SV_GroupThreadID)   // one thread group per listed 8x8 tile (ExecuteIndirect)
{
    const uint i = gid.y * 256u + gid.x;
    if (i >= u_rl.Load(act_count_addr())) return;
    const uint t = u_rl.Load(act_list_addr(i));
    heal_apply_px(uint2(t & 0xFFFFu, t >> 16) * 8u + gt.xy);
}

// Latency readout (2026-11-24): "A nnn.n" (actions) and "C nnn.n" (camera) in ms, top left, from LatchParams 62 / 63.
static const uint kLatGlyph[15] = { 0x7B6Fu, 0x2C97u, 0x73E7u, 0x73CFu, 0x5BC9u, 0x79CFu, 0x79EFu, 0x7249u, 0x7BEFu, 0x7BCFu, 0x0002u, 0x2BEDu, 0x7927u, 0x0000u, 0x5FEDu };   // 0-9 . A C blank M, 3x5
float4 lat_overlay(uint2 id, float4 o)
{
    const uint S = max(2u, g_out_size.y / 360u);
    const uint2 org = uint2(4u * S, 4u * S);
    const uint2 box = uint2(30u * S, 20u * S);   // 7 characters of 4 px, 3 lines of 6 px, 1 px around (M: port_lat_move_edit.py)
    if (any(id < org) || any(id >= org + box)) return o;
    const float act = lpf(62), cam_s = lpf(63), cam = abs(cam_s), mv = lpf(39);   // (39: movement -> shown)   // (camera < 0: late warp on, but the last real frame was not warped)
    if (!(act > 0.0)) return o;
    const uint2 q = id - org;
    float4 bg = encode_vis(float3(0.015, 0.015, 0.015));
    if (any(q < S)) return bg;
    const uint2 fp = (q - S) / S;
    const uint2 cell = uint2(fp.x / 4u, fp.y / 6u), sub = uint2(fp.x % 4u, fp.y % 6u);
    if (cell.x > 6u || cell.y > 2u || sub.x > 2u || sub.y > 4u) return bg;
    if (cell.y == 2u && !(mv > 0.0)) return bg;
    const uint t = uint(clamp(cell.y == 0u ? act : cell.y == 1u ? cam : mv, 0.0, 999.9) * 10.0 + 0.5);
    uint gl = 13u;
    if (cell.x == 0u) gl = cell.y == 0u ? 11u : cell.y == 1u ? 12u : 14u;
    else if (cell.x == 2u) gl = t >= 1000u ? (t / 1000u) % 10u : 13u;
    else if (cell.x == 3u) gl = t >= 100u ? (t / 100u) % 10u : 13u;
    else if (cell.x == 4u) gl = (t / 10u) % 10u;
    else if (cell.x == 5u) gl = 10u;
    else if (cell.x == 6u) gl = t % 10u;
    const uint bit = (kLatGlyph[gl] >> ((4u - sub.y) * 3u + (2u - sub.x))) & 1u;
    if (bit == 0u) return bg;
    return encode_vis(cell.y == 0u ? float3(1.0, 1.0, 1.0) : cell.y == 2u ? float3(0.45, 0.75, 1.0) : (cam_s < 0.0 ? float3(1.0, 0.45, 0.1) : float3(0.35, 1.0, 0.45)));
}
[numthreads(8, 8, 1)]
void compose_cs(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= g_out_size)) return;
    if (in_bar(id)) { u_out[id] = t_game[id]; return; }
    uint2 low = low_of(id);
    float4 w = u_warped[id];
    float4 o;
    if ((g_hdr & 4096u) != 0 && g_view == 0) w.rgb = scope_ring(id, w.rgb);   // port_scope_replace_edit.py
    if (g_view == 0)      o = recompose(id, w.rgb);
    else if (g_view == 1) o = t_hud[id];
    else if (g_view == 2) o = encode_vis(t_ui[id].aaa);
    else if (g_view == 3) o = encode_vis(pow(saturate(t_depth[low] * 20.0), 0.5).xxx);
    else if (g_view == 4) { float2 m = t_mv[low] * float2(g_low_size) * 0.05; o = encode_vis(saturate(float3(0.5 + m.x, 0.5 + m.y, 0.5))); }
    else if (g_view == 5) o = float4(abs(recompose(id, w.rgb).rgb - t_game[id].rgb) * g_diff_gain, 1);
    else if (g_view == 6)   // history-filled holes tinted green, neighbour-filled magenta, unfilled solid magenta
    {
        if (w.a >= 1.0) o = float4(w.rgb, 1);
        else if (w.a > 0.6) o = lerp(float4(w.rgb, 1), float4(0, 0.5, 0, 1), 0.5);
        else if (w.a > 0.0) o = lerp(float4(w.rgb, 1), float4(0.5, 0, 0.5, 1), 0.5);
        else o = float4(0.6, 0, 0.6, 1);
    }
    else if (g_view == 7) o = w.a >= 1.0 ? float4(abs(w.rgb - t_prev[id].rgb) * g_diff_gain, 1) : float4(0, 0, 0.3, 1);
    else if (g_view == 9) o = u_hist_db[id] > 0.0 ? float4(hist_enc(u_hist_b[id].rgb), 1) : float4(0.6, 0, 0.6, 1);
    else if (g_view == 10)
    {
        float own = own_motion_px(id);
        float3 tint = own < kStaticPx ? float3(0, 1, 0) : float3(1, 0, 0);
        o = encode_vis(lerp(pq_to_linear(t_hud[id].rgb) * 10000.0 / g_paper_white, tint, own < kStaticPx ? 0.15 : saturate(0.4 + own / 16.0)));
    }
    else if (g_view == 11)
    {
        float a = u_hist_b[id].a;
        float3 lin = u_hist_b[id].rgb * 100.0 / g_paper_white;
        float3 tint = h_trusted(a) ? (h_covered(a) ? float3(0.2, 0.4, 1) : lin) : float3(1, 0.1, 0.1);
        o = u_hist_db[id] > 0.0 ? encode_vis(lerp(lin, tint, h_trusted(a) && !h_covered(a) ? 0.0 : 0.35)) : float4(0.6, 0, 0.6, 1);
    }
    else                  o = t_game[id];
    u_out[id] = lat_overlay(id, o);
}
)HLSL";

// Learned heal network layout (must match train_tools/train.py UNet, width 24, 8 px blocks): tensors at 1/8, 1/16,
// 1/32, 1/64 of the output, channel-major in one float buffer; layers in the order train.py exports their weights.
struct NnLayer { uint32_t a, ca, amode, aw, ah, b, cb, out, cout, w, h, woff, k, act, woff8; };
struct NnPlan {
    uint32_t W[4]{}, H[4]{};
    uint32_t total{0}, out_off{0}, weights{0};
    uint32_t weights8{0};   // the GPU copy: per layer [Cout/8][Cin][k*k][8] + biases [Cout/8][8] (zero-padded)
    std::vector<NnLayer> layers;
};
// heal: width 24, 13 inputs, 3 outputs (0.7 tanh); judge: width 12, 18 inputs, 1 output (a logit, no activation)
NnPlan nn_plan(uint32_t out_w, uint32_t out_h, uint32_t c = 24, uint32_t nin = 13, uint32_t nout = 3, uint32_t head_act = 2) {
    NnPlan p{};
    p.W[0] = out_w / 8; p.H[0] = out_h / 8;
    for (int l = 1; l < 4; ++l) { p.W[l] = p.W[l - 1] / 2; p.H[l] = p.H[l - 1] / 2; }
    uint32_t off = 0;
    auto T = [&](uint32_t ch, int l) { const uint32_t o = off; off += ch * p.W[l] * p.H[l]; return o; };
    const uint32_t c1 = c, c2 = 2 * c, c3 = 3 * c;
    const uint32_t X = T(nin, 0), e0a = T(c1, 0), e0 = T(c1, 0), e1a = T(c2, 1), e1 = T(c2, 1), e2a = T(c2, 2), e2 = T(c2, 2),
                   e3a = T(c3, 3), e3 = T(c3, 3), d2a = T(c2, 2), d2 = T(c2, 2), d1a = T(c2, 1), d1 = T(c2, 1), d0a = T(c1, 0),
                   d0 = T(c1, 0), out = T(nout, 0);
    uint32_t wo = 0;
    auto L = [&](uint32_t a, uint32_t ca, uint32_t mode, int la, uint32_t b, uint32_t cb, uint32_t o, uint32_t cout, int l, uint32_t k, uint32_t act) {
        p.layers.push_back({a, ca, mode, p.W[la], p.H[la], b, cb, o, cout, p.W[l], p.H[l], wo, k, act, 0});
        wo += cout * (ca + cb) * k * k + cout;
    };
    L(X, nin, 0, 0, 0, 0, e0a, c1, 0, 3, 1);   L(e0a, c1, 0, 0, 0, 0, e0, c1, 0, 3, 1);
    L(e0, c1, 1, 0, 0, 0, e1a, c2, 1, 3, 1);   L(e1a, c2, 0, 1, 0, 0, e1, c2, 1, 3, 1);
    L(e1, c2, 1, 1, 0, 0, e2a, c2, 2, 3, 1);   L(e2a, c2, 0, 2, 0, 0, e2, c2, 2, 3, 1);
    L(e2, c2, 1, 2, 0, 0, e3a, c3, 3, 3, 1);   L(e3a, c3, 0, 3, 0, 0, e3, c3, 3, 3, 1);
    L(e3, c3, 2, 3, e2, c2, d2a, c2, 2, 3, 1); L(d2a, c2, 0, 2, 0, 0, d2, c2, 2, 3, 1);
    L(d2, c2, 2, 2, e1, c2, d1a, c2, 1, 3, 1); L(d1a, c2, 0, 1, 0, 0, d1, c2, 1, 3, 1);
    L(d1, c2, 2, 1, e0, c1, d0a, c1, 0, 3, 1); L(d0a, c1, 0, 0, 0, 0, d0, c1, 0, 3, 1);
    L(d0, c1, 0, 0, 0, 0, out, nout, 0, 1, head_act);
    p.total = off; p.out_off = out; p.weights = wo;
    uint32_t w8 = 0;
    for (auto& ly : p.layers) {
        const uint32_t nb = (ly.cout + 7) / 8;
        ly.woff8 = w8;
        w8 += nb * (ly.ca + ly.cb) * ly.k * ly.k * 8 + nb * 8;
    }
    p.weights8 = w8;
    return p;
}

// train.py's weights ([Cout][Cin][k][k] then [Cout] biases, per layer) -> the shader's block layout
std::vector<float> nn_reorder(const NnPlan& p, const float* src) {
    std::vector<float> dst(p.weights8, 0.f);
    for (const auto& ly : p.layers) {
        const uint32_t cin = ly.ca + ly.cb, kk = ly.k * ly.k, nb = (ly.cout + 7) / 8;
        for (uint32_t co = 0; co < ly.cout; ++co) {
            for (uint32_t ci = 0; ci < cin; ++ci) {
                for (uint32_t t = 0; t < kk; ++t) {
                    dst[ly.woff8 + ((co / 8) * cin * kk + ci * kk + t) * 8 + co % 8] = src[ly.woff + (co * cin + ci) * kk + t];
                }
            }
            dst[ly.woff8 + nb * cin * kk * 8 + co] = src[ly.woff + ly.cout * cin * kk + co];
        }
    }
    return dst;
}

struct Root {
    uint32_t out_w, out_h, low_w, low_h, view;
    float paper_white, diff_gain;
    uint32_t hdr, warp, fill;
    float obj;
    uint32_t resample;
    float m[16];
    float c2p[16];
    float p2c[16];
    float settle;
    float os;
    uint32_t margin;   // history no-store margin, output px: bits 0-15 solid edges, 16-31 ragged ones (hair)
};
static_assert(sizeof(Root) == 63 * 4);   // + 1 descriptor table = all 64 root DWORDs

DXGI_FORMAT srv_format(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R32G8X24_TYPELESS: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    case DXGI_FORMAT_R32_TYPELESS: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_D32_FLOAT: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R24G8_TYPELESS: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R16G16_TYPELESS: return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    default: return f;
    }
}

D3D12_RESOURCE_BARRIER transition(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    D3D12_RESOURCE_BARRIER x{};
    x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    x.Transition.pResource = r;
    x.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    x.Transition.StateBefore = a;
    x.Transition.StateAfter = b;
    return x;
}

D3D12_RESOURCE_BARRIER uav_barrier(ID3D12Resource* r) {
    D3D12_RESOURCE_BARRIER x{};
    x.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    x.UAV.pResource = r;
    return x;
}

// 4x4 inverse (row-major), from the MESA gluInvertMatrix formulation
bool invert4(const float m[16], float out[16]) {
    float inv[16];
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
    float det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if (det == 0.f) return false;
    det = 1.f / det;
    for (int i = 0; i < 16; ++i) out[i] = inv[i] * det;
    return true;
}

} // namespace

// ------------------------------------------------------------------------------------------------ recorder
// Logs every shown frame (real and generated) to a CSV and saves a half-resolution image of every Nth one, with
// the turn the GPU actually latched. GPU -> readback copies are written out by a worker thread once each frame's
// fence has passed, so recording barely slows the game down.

struct YoidgenWarp::Recorder {
    struct Slot { ID3D12Resource* rb{}; bool busy{}; };
    struct Job { int slot; uint64_t fence; uint64_t image; std::string line; };

    std::string dir;
    std::ofstream csv;
    std::atomic<bool> active{false};
    std::atomic<bool> done{false};
    double until{0};
    int every{1};
    uint64_t frames{0}, images{0}, dropped{0}, game_frames{0};
    std::vector<Slot> slots;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    UINT64 latch_offset{0};
    UINT tw{0}, th{0};
    ID3D12Fence* fence{};
    std::mutex m;
    std::condition_variable cv;
    std::deque<Job> q;
    bool stop{false};
    std::thread worker;

    ~Recorder() {
        {
            std::scoped_lock _{m};
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    int acquire_slot() {
        std::scoped_lock _{m};
        for (int i = 0; i < (int)slots.size(); ++i) {
            if (!slots[i].busy) { slots[i].busy = true; return i; }
        }
        return -1;
    }

    static void write_dds_rgba8(const std::string& path, uint32_t w, uint32_t h, const uint8_t* data, uint32_t pitch) {
        std::ofstream f(path, std::ios::binary);
        if (!f) return;
        uint32_t magic = 0x20534444, hdr[31]{};
        hdr[0] = 124; hdr[1] = 0x1 | 0x2 | 0x4 | 0x1000 | 0x8; hdr[2] = h; hdr[3] = w; hdr[4] = w * 4; hdr[6] = 1;
        hdr[18] = 32; hdr[19] = 0x4; hdr[20] = 0x30315844; hdr[26] = 0x1000;
        uint32_t dx10[5]{(uint32_t)DXGI_FORMAT_R8G8B8A8_UNORM, 3, 0, 1, 0};
        f.write((const char*)&magic, 4);
        f.write((const char*)hdr, sizeof(hdr));
        f.write((const char*)dx10, sizeof(dx10));
        for (uint32_t y = 0; y < h; ++y) f.write((const char*)(data + size_t(y) * pitch), w * 4);
    }

    void run() {
        for (;;) {
            Job j;
            {
                std::unique_lock l{m};
                cv.wait(l, [&] { return stop || !q.empty(); });
                if (q.empty()) break;
                j = std::move(q.front());
                q.pop_front();
            }
            std::string extra = ",,,,";
            if (j.slot >= 0) {
                while (fence->GetCompletedValue() < j.fence) Sleep(1);
                void* p = nullptr;
                auto rb = slots[j.slot].rb;
                if (SUCCEEDED(rb->Map(0, nullptr, &p)) && p) {
                    char name[64];
                    snprintf(name, sizeof(name), "/img_%06llu.dds", (unsigned long long)j.image);
                    write_dds_rgba8(dir + name, tw, th, (const uint8_t*)p + fp.Offset, fp.Footprint.RowPitch);
                    const float* lt = (const float*)((const uint8_t*)p + latch_offset);
                    char b[160];
                    snprintf(b, sizeof(b), ",%.3f,%.3f,%.5f,%.5f", lt[16], lt[17], lt[18], lt[19]);   // u_latch[4]
                    extra = b;
                    D3D12_RANGE none{0, 0};
                    rb->Unmap(0, &none);
                }
                std::scoped_lock _{m};
                slots[j.slot].busy = false;
            }
            csv << j.line << extra << "\n";
        }
        csv.flush();
        done = true;
    }
};

// ------------------------------------------------------------------------------------------------ GPU objects

struct YoidgenWarp::Gpu {
    static constexpr int kSlots = 8;   // real frame + up to 3 generated frames, in flight
    static constexpr int kSrv = 8;   // t0..t7
    static constexpr int kUav = 25;  // u0..u24
    static constexpr int kLatchParams = 256;   // bytes per slot
    static constexpr int kDescPerSlot = kSrv + kUav;

    ID3D12Device* device{};
    ID3D12CommandQueue* queue{};
    ID3D12CommandAllocator* alloc[kSlots]{};
    ID3D12GraphicsCommandList* cl{};
    ID3D12Fence* fence{};
    HANDLE fence_event{};
    uint64_t fence_values[kSlots]{};
    uint64_t next_fence{1};
    int slot{0};

    ID3D12DescriptorHeap* heap{};
    UINT desc_size{};
    ID3D12DescriptorHeap* clr_heap{};   // CPU-only views of key / index / key2 / index2, for the driver's clears
    ID3D12RootSignature* root{};
    ID3D12PipelineState *clear{}, *scatter{}, *index{}, *resolve{}, *compose{}, *refill{}, *fg_near{}, *depth_fix{};
    ID3D12PipelineState *clear2{}, *hist_scatter{}, *hist_index{}, *hist_resolve{}, *tgt_scatter{}, *tgt_index{};
    ID3D12PipelineState *heal{}, *heal_apply{}, *stripe{}, *heal_pull_lo{}, *heal_pull_hi{}, *heal_resolve{}, *heal_blur{}, *resolve_gap{}, *dip_clear{}, *dip_measure{}, *dip_apply{}, *dip_median{}, *dip_tiles{}, *mix_tiles{}, *pinch{}, *rl_region{}, *lock_pso{}, *lock_apply{}, *act_tiles{}, *act_list{};
    ID3D12PipelineState *resolve_gap_ti{}, *stripe_ti{}, *pinch_ti{}, *dip_apply_ti{}, *heal_apply_ti{}, *refill_ti{}, *fsmooth_ti{}, *fsmooth_copy_ti{};   // the fill passes over the listed tiles only
    ID3D12CommandSignature* ind_sig{};   // one indirect dispatch
    ID3D12Resource* ind_buf{};           // its arguments (copied from u_rl once the list is built)
    uint32_t rl_args_off{};              // where act_list_cs leaves them in rl_buf
    ID3D12PipelineState *clear2_ti{}, *cov_clear{}, *cov_list{}, *tgt_scatter_ti{}, *tgt_index_ti{}, *dtile{}, *dtdil{}, *hist_measure_h{}, *heal_t1{}, *heal_t2{}, *heal_t3{}, *heal_t4{}, *rg_s[10]{}, *fs_t[3]{}, *spk_tiles{}, *spk_ti{}, *spk_verify{}, *resolve_l[4]{}, *hist_resolve_b{}, *hist_resolve_bv{};   // history -> target on tiles
    bool cov_valid{false};               // the covered-history tile list matches u_hist_b (built with the last history resolve)
    // learned heal (train_tools/train.py U-Net): activations, weights (default heap) and their upload copy
    ID3D12PipelineState *nn_feat{}, *nn_conv{}, *nn_apply{};
    ID3D12Resource *nn_act{}, *nn_w{}, *nn_up{};
    uint32_t nn_act_floats{0}, nn_w_floats{0};
    bool nn_upload_pending{false}, nn_ready{false}, nn_bound{false};
    // learned judge (train_tools/train_judge.py, same network shape): its own activations and weights (u18, u19)
    ID3D12PipelineState *jn_feat{}, *jn_apply{}, *fsmooth{}, *fsmooth_copy{};
    ID3D12PipelineState *rl_clear{}, *hist_measure{}, *exp_hist{}, *exp_median{};
    ID3D12Resource* rl_buf{};   // kept-copy relight: per 16x16 block sums (u20)
    uint32_t rl_bytes{0};
    ID3D12Resource *jn_act{}, *jn_w{}, *jn_up{};
    uint32_t jn_act_floats{0}, jn_w_floats{0}, jn_width{12};
    bool jn_upload_pending{false}, jn_ready{false}, jn_bound{false};
    bool nn_early_ok{false};   // the heal's output tensor holds an early (two-stage) result for the next generated warp
    ID3D12PipelineState* latch_pso{};
    ID3D12PipelineState* bars_pso{};
    ID3D12PipelineState* thumb_pso{};
    // GPU spin before real frames' presents (own allocators, timestamps to calibrate its length)
    ID3D12PipelineState* spin{};
    ID3D12CommandAllocator* spin_alloc[4]{};
    ID3D12GraphicsCommandList* spin_cl{};
    ID3D12QueryHeap* spin_qh{};
    ID3D12Resource* spin_rb{};
    uint64_t* spin_ptr{};
    uint64_t spin_fence[4]{};
    uint32_t spin_iters[4]{};
    int spin_i{0};
    UINT64 spin_freq{0};
    double spin_ns{2.5};   // per iteration, calibrated
    ID3D12Resource* thumb{};               // half-resolution output copy (recorder)
    // late latching
    ID3D12Resource* mouse_buf{};          // upload, persistently mapped, written by the input hook
    volatile int32_t* mouse_ptr{};
    ID3D12Resource* lp_buf{};             // upload, kSlots * kLatchParams
    uint8_t* lp_ptr{};
    ID3D12Resource* latch{};              // default heap, 8 float4
    ID3D12QueryHeap* qheap{};             // one timestamp per slot (when the GPU latched the mouse)
    // per-pass GPU timing: up to kStamps timestamps per slot, named by the pass that ends at each
    static constexpr int kStamps = 32;
    ID3D12QueryHeap* pq{};
    ID3D12Resource* pq_rb{};
    uint64_t* pq_ptr{};
    int pq_n[kSlots]{};
    const char* pq_name[kSlots][kStamps]{};
    bool pq_real[kSlots]{};
    bool pq_early[kSlots]{};
    ID3D12Resource* ts_rb{};              // readback
    uint64_t* ts_ptr{};
    double slot_input_time[kSlots]{};
    bool slot_has_ts[kSlots]{};
    bool slot_has_end[kSlots]{};        // real frame: timestamp at the end of our work (game frame + warp done)
    double slot_call_time[kSlots]{};    // when the frame was handed over (CPU)
    bool slot_real[kSlots]{};

    // present thread: snapshots of the game's inputs, taken at its Present (the tags are only valid until then)
    static constexpr int kSnaps = 3;
    ID3D12Resource* snap[kSnaps][6]{};   // hudless, ui, depth, mv, albedo, specular albedo
    bool snap_srv[kSnaps][6]{};          // in NON_PIXEL_SHADER_RESOURCE (else COPY_DEST)
    bool snap_pending[kSnaps]{};         // taken, not yet used by the present thread
    ID3D12CommandAllocator* snap_alloc[kSnaps]{};
    uint64_t snap_fence[kSnaps]{};
    // own present queue: snapshot copies on the game's queue (their fence), and the last warp that read each snapshot
    ID3D12Fence* gfence{};
    uint64_t gfence_value{0};
    uint64_t snap_gfence[kSnaps]{};
    uint64_t snap_read[kSnaps]{};
    ID3D12GraphicsCommandList* snap_cl{};
    int snap_next{0};

    ID3D12Resource* game_copy{};   // the game's final frame (back buffer copy)
    ID3D12Resource* gt_target{};   // ground-truth test output (never presented)
    ID3D12Resource* prev_hud{};    // previous frame's HUD-less colour
    ID3D12Resource* out{};         // our result, copied to the back buffer
    ID3D12Resource* key{};
    ID3D12Resource* taps{};                  // output res R8_UINT: strong_tap's answers per pixel (tap_bits_cs, once per real frame)
    bool taps_valid{false};                  // written for the real frame the warps now read
    ID3D12PipelineState *tap_bits{}, *scatter_b{}, *index_b{};
    ID3D12Resource* index_tex{};
    ID3D12Resource* warped{};
    ID3D12Resource* hist_c[2]{};   // background history colour (ping-pong)
    ID3D12Resource* hist_d[2]{};   // its depth (0 = invalid)
    ID3D12Resource* key2{};
    ID3D12Resource* sel{};         // output res R32_UINT: depth/motion texel per pixel (hair follows its character)
    ID3D12Resource* lock{};        // output res R16_FLOAT: "drawn fixed to the screen" score (scope overlays)
    ID3D12Resource* fgsel{};       // render res R32_UINT: nearest much-nearer texel
    ID3D12Resource* mvprev{};      // render res R16G16_FLOAT: the previous game frame's motion vectors
    ID3D12PipelineState* mvkeep{};
    ID3D12Resource* index2{};
    ID3D12Resource* heal_tex{};    // quarter res R16G16_FLOAT: seam-heal gain per 4x4 block
    int hist_cur{0};               // written this frame; the other one is last frame's
    bool hist_valid{false};
    bool prev_wanted{false};   // prev_hud + lock exist (screen lock on, or view 7) as of when these objects were made
    bool nn_wanted{false}, jn_wanted{false};   // learned heal / judge on when these objects were made (their activation buffers)
    int compiler_wanted{0};          // "Shader compiler" as it was when these objects were made (0 FXC, 1 DXC 2021, 2 DXC 2018)
    int n_dxc{0}, n_fxc{0}, n_dxc_back{0};   // pipelines from DXIL, from FXC bytecode, and DXIL the driver refused
    bool prev_valid{false};
    UINT64 width{};
    UINT height{};
    DXGI_FORMAT format{};

    void release_targets() {
        auto rel = [](auto*& p) { if (p) { p->Release(); p = nullptr; } };
        rel(out); rel(game_copy); rel(gt_target); rel(prev_hud); rel(key); rel(taps); rel(index_tex); rel(warped);
        rel(hist_c[0]); rel(hist_c[1]); rel(hist_d[0]); rel(hist_d[1]); rel(key2); rel(index2); rel(thumb); rel(sel); rel(lock); rel(fgsel); rel(mvprev); rel(heal_tex); rel(nn_act); rel(jn_act); rel(rl_buf);
        prev_valid = false;
        hist_valid = false;
    }

    ~Gpu() {
        if (fence && queue && fence_event) {
            const uint64_t v = next_fence++;
            queue->Signal(fence, v);
            fence->SetEventOnCompletion(v, fence_event);
            WaitForSingleObject(fence_event, 2000);
        }
        release_targets();
        auto rel = [](auto*& p) { if (p) { p->Release(); p = nullptr; } };
        rel(tap_bits); rel(scatter_b); rel(index_b);
        rel(clear); rel(scatter); rel(index); rel(resolve); rel(compose); rel(refill); rel(fg_near); rel(depth_fix); rel(root); rel(heap); rel(clr_heap); rel(cl);
        rel(clear2); rel(hist_scatter); rel(hist_index); rel(hist_resolve); rel(tgt_scatter); rel(tgt_index); rel(heal); rel(heal_apply); rel(stripe); rel(heal_pull_lo); rel(heal_pull_hi); rel(heal_resolve); rel(heal_blur); rel(resolve_gap); rel(dip_clear); rel(dip_measure); rel(dip_apply); rel(dip_median); rel(dip_tiles); rel(mix_tiles); rel(pinch); rel(rl_region);
        rel(nn_feat); rel(nn_conv); rel(nn_apply); rel(nn_w); rel(nn_up);
        rel(jn_feat); rel(jn_apply); rel(jn_w); rel(jn_up); rel(fsmooth); rel(fsmooth_copy); rel(rl_clear); rel(hist_measure); rel(mvkeep); rel(exp_hist); rel(exp_median);
        rel(spin); rel(spin_cl); rel(spin_qh); rel(spin_rb);
        rel(act_tiles); rel(act_list); rel(resolve_gap_ti); rel(stripe_ti); rel(pinch_ti); rel(dip_apply_ti); rel(heal_apply_ti); rel(refill_ti); rel(fsmooth_ti); rel(fsmooth_copy_ti); rel(ind_sig); rel(ind_buf); rel(clear2_ti); rel(cov_clear); rel(cov_list); rel(tgt_scatter_ti); rel(tgt_index_ti);
        for (auto& a : spin_alloc) rel(a);
        yoidgen_sl::set_mouse_mirror(nullptr);
        rel(latch_pso); rel(bars_pso); rel(thumb_pso); rel(mouse_buf); rel(lp_buf); rel(latch); rel(qheap); rel(ts_rb); rel(pq); rel(pq_rb);
        for (auto& a : alloc) rel(a);
        for (auto& s : snap) for (auto& r : s) rel(r);
        for (auto& a : snap_alloc) rel(a);
        rel(snap_cl);
        rel(fence);
        rel(gfence);
        if (fence_event) CloseHandle(fence_event);
    }
};

std::shared_ptr<YoidgenWarp>& YoidgenWarp::get() {
    static auto instance = std::make_shared<YoidgenWarp>();
    return instance;
}

// per-pass GPU times recorded for a while -> yoidgen_pass_times_HHMMSS.txt (frames, mean, median, p90, p99, max)
static std::string write_pass_times(std::map<std::string, std::vector<float>>& rec, double secs, const std::string& note) {
    SYSTEMTIME lt{};
    GetLocalTime(&lt);
    char name[64]{}, full[MAX_PATH]{};
    snprintf(name, sizeof(name), "yoidgen_pass_times_%02u%02u%02u.txt", (unsigned)lt.wHour, (unsigned)lt.wMinute, (unsigned)lt.wSecond);
    if (GetFullPathNameA(name, MAX_PATH, full, nullptr) == 0) strcpy_s(full, name);
    std::ofstream f(full);
    if (!f) return std::string("could not write ") + full;
    char line[256];
    snprintf(line, sizeof(line), "# per-pass GPU time over %.0f s of gameplay, ms (a pass's time = from the previous stamp to its own)\n", secs);
    f << line;
    f << "# settings: " << note << "\n";
    snprintf(line, sizeof(line), "%-44s %7s %7s %7s %7s %7s %7s\n", "pass", "frames", "mean", "median", "p90", "p99", "max");
    f << line;
    for (auto& [k, v] : rec) {
        if (v.empty()) continue;
        std::sort(v.begin(), v.end());
        double sum = 0;
        for (float x : v) sum += x;
        auto at = [&](double q) { return v[std::min(v.size() - 1, size_t(q * double(v.size())))]; };
        snprintf(line, sizeof(line), "%-44s %7zu %7.3f %7.3f %7.3f %7.3f %7.3f\n", k.c_str(), v.size(), sum / double(v.size()), at(0.5), at(0.9),
                 at(0.99), v.back());
        f << line;
    }
    return std::string("wrote ") + full;
}

// ------------------------------------------------------------------------------------------------ settings baselines
// The developer's baseline: what a fresh install starts with, and what "Revert to the developer baseline" restores.
static const char* const kDevBaseline = R"YB(
Yoidgen_AimCarry=true
Yoidgen_AimCarryM=3.000000
Yoidgen_AnchorBeat=true
Yoidgen_AutoAdsKeepTps=false
Yoidgen_AutoMode=false
Yoidgen_AutoModeFps=1
Yoidgen_AutoModeTps=2
Yoidgen_AutoResize=true
Yoidgen_BandFollow=true
Yoidgen_BandGate2=true
Yoidgen_BeatCreep=true
Yoidgen_Borders=true
Yoidgen_CapReach=1.500000
Yoidgen_CapVector=true
Yoidgen_CarriedMouse=true
Yoidgen_Compiler=3
Yoidgen_CrackFill=true
Yoidgen_CutGuard=true
Yoidgen_DotAuto=true
Yoidgen_DumpAge=true
Yoidgen_Diagnostics=false
Yoidgen_DumpAlbedo=false
Yoidgen_DynCap=true
Yoidgen_DynCapFloor=40.000000
Yoidgen_EdgeClean2=false
Yoidgen_EdgeFill=true
Yoidgen_EdgeFillPQ=true
Yoidgen_EdgeMarch=true
Yoidgen_EnclosedGap=true
Yoidgen_EnclosedSpecks=true
Yoidgen_EvenAgeMs=10.000000
Yoidgen_EvenPacing=true
Yoidgen_FgMult=2
Yoidgen_FillFarCopy=true
Yoidgen_FillSmooth=true
Yoidgen_FillStripes=true
Yoidgen_FillWedges=true
Yoidgen_FlipFirst=true
Yoidgen_FrameCap=true
Yoidgen_FrameCapAuto=true
Yoidgen_FrameCapFps=120.000000
Yoidgen_FrameGen=true
Yoidgen_FreshMeasure=true
Yoidgen_FringeClean=false
Yoidgen_FringeColour=true
Yoidgen_FrontEdge3=true
Yoidgen_FrontEdgeTargetMs=0.400000
Yoidgen_GapEdgeHistory=true
Yoidgen_GenLeadMs=3.000000
Yoidgen_GenNewer=false
Yoidgen_GenNewerMs=0.000000
Yoidgen_GpuHoldMs=0.000000
Yoidgen_HairBlobs=true
Yoidgen_HealSparse=true
Yoidgen_HealWalk=true
Yoidgen_HistBranch=true
Yoidgen_HistExposure=true
Yoidgen_HistRelight=true
Yoidgen_HistTiles=true
Yoidgen_HistoryContinues=true
Yoidgen_HistoryEdge=true
Yoidgen_HistoryRiseLimit=true
Yoidgen_HistorySettle=8
Yoidgen_HnhOpenSide=true
Yoidgen_HoleHistory=true
Yoidgen_Judge=false
Yoidgen_JudgeThreshold=0.100000
Yoidgen_LateWarp=false
Yoidgen_LateWarpAgeMs=10.000000
Yoidgen_LatencyOverlay=true
Yoidgen_Limiter=true
Yoidgen_LimiterFollow2=false
Yoidgen_LimiterMarginMs=9.000000
Yoidgen_MarginHair=10
Yoidgen_MarginSolid=10
Yoidgen_MeasureHalf=true
Yoidgen_MotionSurface=true
Yoidgen_MotionTrust=true
Yoidgen_MouseGen=true
Yoidgen_MovingByMV=true
Yoidgen_NN=false
Yoidgen_NativeClear=true
Yoidgen_NeutralRelight=true
Yoidgen_Overscan=true
Yoidgen_OverscanAim=25.000000
Yoidgen_OverscanDynamic=false
Yoidgen_OverscanFloor=2.000000
Yoidgen_OverscanGain=0.500000
Yoidgen_OverscanPct=10.000000
Yoidgen_OverscanView=true
Yoidgen_PadInput=true
Yoidgen_PairConstants=true
Yoidgen_PinchStrips=true
Yoidgen_PresentAheadGen=false
Yoidgen_PresentAheadMs=0.000000
Yoidgen_PresentThread=true
Yoidgen_RealAfterDone=true
Yoidgen_RealFlipDelayMs=0.100000
Yoidgen_RealSpinMs=0.000000
Yoidgen_Refill=true
Yoidgen_ReflexOffWithFG=true
Yoidgen_RefreshGuard=true
Yoidgen_RegionRelight=true
Yoidgen_ResolveLean=true
Yoidgen_RiseFlashOnly=true
Yoidgen_SLGate=true
Yoidgen_ScopeAuto=true
Yoidgen_ScopeLayerOff=true
Yoidgen_ScopeLensK=1.050000
Yoidgen_ScopeReplace=true
Yoidgen_ScopeRingR2=0.550000
Yoidgen_ScreenLock2=false
Yoidgen_SeamDip=true
Yoidgen_SeamDipStrength=1.000000
Yoidgen_SeamHeal=true
Yoidgen_SeamHealFar=true
Yoidgen_SeamHealSkip=true
Yoidgen_SightFollow=false
Yoidgen_SmoothPlain=true
Yoidgen_SpeckPass=true
Yoidgen_SurfaceResample=false
Yoidgen_TapBits=true
Yoidgen_ThroughCrack=true
Yoidgen_TileSkip=true
Yoidgen_TrainEvery=5.000000
Yoidgen_TrainMax=2000
Yoidgen_TwoStage2=false
Yoidgen_Uncapped=false
Yoidgen_WheelFix=true
Yoidgen_WideGap=true
Yoidgen_WideOpenSide=true
Yoidgen_WideReach128=true)YB";
static utility::Config dev_baseline() {
    utility::Config c{};
    std::istringstream ss{kDevBaseline};
    for (std::string l; std::getline(ss, l);) {
        const auto eq = l.find('=');
        if (eq != std::string::npos && eq > 0) c.set(l.substr(0, eq), l.substr(eq + 1));
    }
    return c;
}
static const char* const kBaselineFile = "yoidgen_baseline.txt";   // the user's own baseline, beside the game

void YoidgenWarp::on_config_load(const utility::Config& cfg) {
    // first start with this build (no marker): the developer baseline under whatever the config already holds
    if (!cfg.get("Yoidgen_BaselineVersion")) load_settings(dev_baseline());
    load_settings(cfg);
    for (auto& k : m_keys) {   // keys: not part of the baselines
        if (auto v = cfg.get(std::string("Yoidgen_Key_") + k.id)) {
            int vk = 0, md = 0;
            if (sscanf_s(v->c_str(), "%d,%d", &vk, &md) >= 1) { k.vk = std::clamp(vk, 0, 255); k.mods = md & 7; }
        }
    }
}

void YoidgenWarp::load_settings(const utility::Config& cfg) {
    if (auto v = cfg.get<bool>("Yoidgen_FrameCap")) m_cap_on = *v;
    if (auto v = cfg.get<bool>("Yoidgen_DynCap")) m_dyn_cap = *v;
    if (auto v = cfg.get<float>("Yoidgen_DynCapFloor")) m_dyn_floor_game = *v;
    if (auto v = cfg.get<bool>("Yoidgen_FrameCapAuto")) m_cap_auto = *v;
    if (auto v = cfg.get<float>("Yoidgen_FrameCapFps")) m_cap_fps = std::clamp(*v, 20.f, 1000.f);
    if (auto v = cfg.get<bool>("Yoidgen_RefreshGuard")) m_refresh_guard = *v;
    if (auto v = cfg.get<bool>("Yoidgen_Uncapped")) m_uncapped = *v;
    if (auto v = cfg.get<bool>("Yoidgen_EvenPacing")) m_even_pacing = *v;
    if (auto v = cfg.get<int>("Yoidgen_HistorySettle")) m_settle = std::clamp(*v, 1, 30);
    if (auto v = cfg.get<int>("Yoidgen_MarginSolid")) m_margin_solid = std::clamp(*v, 2, 32);
    if (auto v = cfg.get<int>("Yoidgen_MarginHair")) m_margin_hair = std::clamp(*v, 2, 32);
    if (auto v = cfg.get<bool>("Yoidgen_Refill")) m_refill = *v;
    if (auto v = cfg.get<bool>("Yoidgen_EdgeClean2")) m_edge_clean = *v;
    if (auto v = cfg.get<bool>("Yoidgen_FringeClean")) m_fringe_clean = *v;
    if (auto v = cfg.get<bool>("Yoidgen_EnclosedSpecks")) m_enclosed_specks = *v;
    if (auto v = cfg.get<bool>("Yoidgen_FringeColour")) m_fringe_colour = *v;
    if (auto v = cfg.get<bool>("Yoidgen_MotionSurface")) m_mv_fix = *v;
    if (auto v = cfg.get<bool>("Yoidgen_SurfaceResample")) m_surface_resample = *v;
    if (auto v = cfg.get<bool>("Yoidgen_CrackFill")) m_crack_fill = *v;
    if (auto v = cfg.get<bool>("Yoidgen_ThroughCrack")) m_through_crack = *v;
    if (auto v = cfg.get<bool>("Yoidgen_EnclosedGap")) m_enclosed_gap = *v;
    if (auto v = cfg.get<bool>("Yoidgen_WideGap")) m_wide_gap = *v;
    if (auto v = cfg.get<bool>("Yoidgen_GapEdgeHistory")) m_gap_edge_history = *v;
    if (auto v = cfg.get<bool>("Yoidgen_HistExposure")) m_hist_exposure = *v;
    if (auto v = cfg.get<bool>("Yoidgen_FillStripes")) m_fill_stripes = *v;
    if (auto v = cfg.get<bool>("Yoidgen_FillWedges")) m_fill_wedges = *v;
    if (auto v = cfg.get<bool>("Yoidgen_FillFarCopy")) m_fill_far_copy = *v;
    if (auto v = cfg.get<bool>("Yoidgen_EdgeFill")) m_edge_fill = *v;
    if (auto v = cfg.get<bool>("Yoidgen_FillSmooth")) m_fill_smooth = *v;
    if (auto v = cfg.get<bool>("Yoidgen_HistoryEdge")) m_history_edge = *v;
    if (auto v = cfg.get<bool>("Yoidgen_HistoryContinues")) m_history_continues = *v;
    if (auto v = cfg.get<bool>("Yoidgen_PairConstants")) m_pair_constants = *v;
    if (auto v = cfg.get<bool>("Yoidgen_HistRelight")) m_hist_relight = *v;
    yoidgen_sl::set_pair_constants(m_pair_constants);
    if (auto v = cfg.get<bool>("Yoidgen_HistoryRiseLimit")) m_hist_rise_limit = *v;
    if (auto v = cfg.get<bool>("Yoidgen_BandFollow")) m_band_follow = *v;
    if (auto v = cfg.get<bool>("Yoidgen_FreshMeasure")) m_fresh_measure = *v;
    if (auto v = cfg.get<bool>("Yoidgen_NeutralRelight")) m_neutral_relight = *v;
    if (auto v = cfg.get<bool>("Yoidgen_ScreenLock2")) m_screen_lock = *v;
    if (auto v = cfg.get<bool>("Yoidgen_SightFollow")) m_sight_follow = *v;
    if (auto v = cfg.get<bool>("Yoidgen_DotAuto")) m_dot_auto = *v;
    if (auto v = cfg.get<bool>("Yoidgen_ScopeAuto")) m_scope_auto = *v;
    if (auto v = cfg.get<bool>("Yoidgen_ScopeReplace")) m_scope_replace = *v;
    if (auto v = cfg.get<bool>("Yoidgen_ScopeLayerOff")) m_scope_layer_off = *v;
    if (auto v = cfg.get<float>("Yoidgen_ScopeRingR2")) m_scope_ring_r = *v;   // (renamed: 0.55 default)
    if (auto v = cfg.get<bool>("Yoidgen_WheelFix")) m_wheel_fix = *v;
    if (auto v = cfg.get<float>("Yoidgen_ScopeLensK")) m_scope_lens_k = *v;
    if (auto v = cfg.get<bool>("Yoidgen_TileSkip")) m_tile_skip = *v;
    if (auto v = cfg.get<bool>("Yoidgen_HistTiles")) m_hist_tiles = *v;
    if (auto v = cfg.get<bool>("Yoidgen_MeasureHalf")) m_measure_half = *v;
    if (auto v = cfg.get<bool>("Yoidgen_NativeClear")) m_native_clear = *v;
    if (auto v = cfg.get<bool>("Yoidgen_HealWalk")) m_heal_walk = *v;
    if (auto v = cfg.get<bool>("Yoidgen_HealSparse")) m_heal_sparse = *v;
    if (auto v = cfg.get<bool>("Yoidgen_EdgeMarch")) m_edge_march = *v;
    if (auto v = cfg.get<bool>("Yoidgen_SmoothPlain")) m_smooth_plain = *v;
    if (auto v = cfg.get<bool>("Yoidgen_SpeckPass")) m_speck_pass = *v;
    if (auto v = cfg.get<bool>("Yoidgen_ResolveLean")) m_resolve_lean = *v;
    if (auto v = cfg.get<bool>("Yoidgen_HistBranch")) m_hist_branch = *v;
    if (auto v = cfg.get<bool>("Yoidgen_TapBits")) m_tap_bits = *v;
    if (auto v = cfg.get<bool>("Yoidgen_LatencyOverlay")) m_lat_overlay = *v;
    if (auto v = cfg.get<float>("Yoidgen_EvenAgeMs")) m_even_age_ms = std::clamp(*v, 1.f, 16.f);
    if (auto v = cfg.get<int>("Yoidgen_Compiler")) m_compiler = std::clamp(*v, 0, 3);
    if (auto v = cfg.get<bool>("Yoidgen_BandGate2")) m_band_gate = *v;
    if (auto v = cfg.get<bool>("Yoidgen_EdgeFillPQ")) m_fill_pq = *v;
    if (auto v = cfg.get<bool>("Yoidgen_RegionRelight")) m_region_relight = *v;
    if (auto v = cfg.get<bool>("Yoidgen_RiseFlashOnly")) m_rise_flash_only = *v;
    if (auto v = cfg.get<bool>("Yoidgen_Borders")) m_bars = *v;
    if (auto v = cfg.get<bool>("Yoidgen_MotionTrust")) m_motion_trust = *v;
    if (auto v = cfg.get<bool>("Yoidgen_Limiter")) m_limiter_on = *v;
    if (auto v = cfg.get<bool>("Yoidgen_LimiterFollow2")) m_limiter_follow = *v;
    if (auto v = cfg.get<bool>("Yoidgen_BeatCreep")) m_beat_creep = *v;
    if (auto v = cfg.get<bool>("Yoidgen_PadInput")) m_pad_input = *v;
    yoidgen_sl::set_pad_input(m_pad_input);
    if (auto v = cfg.get<float>("Yoidgen_GpuHoldMs")) m_gpu_hold_ms = std::clamp(*v, 0.f, 4.f);
    if (auto v = cfg.get<float>("Yoidgen_LimiterMarginMs")) m_limiter_margin_ms = std::clamp(*v, 0.2f, 14.f);
    if (auto v = cfg.get<bool>("Yoidgen_OverscanView")) m_os_view = *v;
    if (auto v = cfg.get<float>("Yoidgen_OverscanAim")) m_os_aim_pct = std::clamp(*v, 0.f, 25.f);
    if (auto v = cfg.get<bool>("Yoidgen_OverscanDynamic")) m_os_dynamic = *v;
    if (auto v = cfg.get<float>("Yoidgen_OverscanGain")) m_os_gain = std::clamp(*v, 0.5f, 4.f);
    if (auto v = cfg.get<float>("Yoidgen_OverscanFloor")) m_os_floor_pct = std::clamp(*v, 0.f, 25.f);
    if (auto v = cfg.get<bool>("Yoidgen_SeamHeal")) m_seam_heal = *v;
    if (auto v = cfg.get<bool>("Yoidgen_SeamHealFar")) m_seam_far = *v;
    if (auto v = cfg.get<bool>("Yoidgen_SeamHealSkip")) m_seam_skip = *v;
    if (auto v = cfg.get<bool>("Yoidgen_SeamDip")) m_seam_dip = *v;
    if (auto v = cfg.get<bool>("Yoidgen_HoleHistory")) m_hole_history = *v;
    if (auto v = cfg.get<bool>("Yoidgen_WideOpenSide")) m_wide_open = *v;
    if (auto v = cfg.get<bool>("Yoidgen_HnhOpenSide")) m_hnh_open = *v;
    if (auto v = cfg.get<bool>("Yoidgen_WideReach128")) m_wide_reach = *v;
    if (auto v = cfg.get<bool>("Yoidgen_HairBlobs")) m_hair_blobs = *v;
    if (auto v = cfg.get<bool>("Yoidgen_PinchStrips")) m_pinch = *v;
    if (auto v = cfg.get<float>("Yoidgen_SeamDipStrength")) m_seam_dip_strength = std::clamp(*v, 0.f, 2.5f);
    if (auto v = cfg.get<bool>("Yoidgen_MovingByMV")) m_moving_by_mv = *v;
    if (auto v = cfg.get<bool>("Yoidgen_CarriedMouse")) m_carried_mouse = *v;
    if (auto v = cfg.get<bool>("Yoidgen_CapVector")) m_cap_vector = *v;
    if (auto v = cfg.get<bool>("Yoidgen_CutGuard")) m_cut_guard = *v;
    if (auto v = cfg.get<bool>("Yoidgen_SLGate")) m_sl_gate = *v;
    if (auto v = cfg.get<bool>("Yoidgen_FlipFirst")) m_flip_first = *v;
    if (auto v = cfg.get<bool>("Yoidgen_AnchorBeat")) m_anchor_beat = *v;
    if (auto v = cfg.get<bool>("Yoidgen_TwoStage2")) m_two_stage = *v;
    if (auto v = cfg.get<float>("Yoidgen_PresentAheadMs")) m_present_ahead_ms = std::clamp(*v, 0.f, 4.f);
    if (auto v = cfg.get<bool>("Yoidgen_PresentAheadGen")) m_ahead_gen = *v;
    if (auto v = cfg.get<float>("Yoidgen_RealSpinMs")) m_real_spin_ms = std::clamp(*v, 0.f, 2.f);
    if (auto v = cfg.get<float>("Yoidgen_RealFlipDelayMs")) m_real_flip_delay_ms = std::clamp(*v, 0.f, 3.f);
    if (auto v = cfg.get<bool>("Yoidgen_FrontEdge3")) m_front_edge = *v;
    if (auto v = cfg.get<float>("Yoidgen_FrontEdgeTargetMs")) m_fe_target_ms = std::clamp(*v, 0.f, 4.f);
    if (auto v = cfg.get<float>("Yoidgen_GenLeadMs")) m_gpu_lead_ms = *v;
    if (auto v = cfg.get<bool>("Yoidgen_GenNewer")) m_gen_newer_on = *v;
    if (auto v = cfg.get<float>("Yoidgen_GenNewerMs")) m_gen_newer_ms = std::clamp(*v, 0.f, 8.f);
    if (auto v = cfg.get<bool>("Yoidgen_RealAfterDone")) m_real_after_done = *v;
    if (auto v = cfg.get<bool>("Yoidgen_NN")) m_nn_on = *v;
    if (auto v = cfg.get<std::string>("Yoidgen_NNDir"); v && !v->empty()) std::snprintf(m_nn_dir, sizeof(m_nn_dir), "%s", v->c_str());
    if (auto v = cfg.get<std::string>("Yoidgen_RecRoot"); v && !v->empty()) std::snprintf(m_rec_root, sizeof(m_rec_root), "%s", v->c_str());
    if (auto v = cfg.get<bool>("Yoidgen_Judge")) m_judge_on = *v;
    if (auto v = cfg.get<std::string>("Yoidgen_JudgeDir"); v && !v->empty()) std::snprintf(m_judge_dir, sizeof(m_judge_dir), "%s", v->c_str());
    if (auto v = cfg.get<float>("Yoidgen_JudgeThreshold")) m_judge_threshold = *v;
    if (auto v = cfg.get<float>("Yoidgen_TrainEvery")) m_train_every_s = std::clamp(*v, 1.f, 30.f);
    if (auto v = cfg.get<bool>("Yoidgen_DumpAlbedo")) m_dump_albedo = *v;
    if (auto v = cfg.get<bool>("Yoidgen_DumpAge")) m_dump_age = *v;
    if (auto v = cfg.get<int>("Yoidgen_TrainMax")) m_train_max = std::clamp(*v, 10, 2000);
    if (auto v = cfg.get<std::string>("Yoidgen_TrainDir"); v && !v->empty()) std::snprintf(m_train_dir, sizeof(m_train_dir), "%s", v->c_str());
    if (auto v = cfg.get<bool>("Yoidgen_ReflexOffWithFG")) m_reflex_off_with_fg = *v;
    // (saved since beta P2)
    if (auto v = cfg.get<bool>("Yoidgen_AutoResize")) m_auto_resize = *v;
    if (auto v = cfg.get<bool>("Yoidgen_PresentThread"); v && *v != m_present_thread) {
        m_present_thread = *v;
        yoidgen_present::set_wanted(m_present_thread);   // armed: switches over at the next window mode / resolution change
    }
    if (auto v = cfg.get<bool>("Yoidgen_Overscan")) m_overscan = *v;
    if (auto v = cfg.get<float>("Yoidgen_OverscanPct")) { m_overscan_pct = std::clamp(*v, 0.f, 25.f); m_os_applied_pct = m_overscan_pct; }
    if (auto v = cfg.get<float>("Yoidgen_CapReach")) m_cap_reach = std::clamp(*v, 1.f, 4.f);
    if (auto v = cfg.get<bool>("Yoidgen_LateWarp")) m_late_warp = *v;
    if (auto v = cfg.get<bool>("Yoidgen_AutoMode")) m_auto_mode = *v;
    if (auto v = cfg.get<bool>("Yoidgen_Diagnostics")) m_diag = *v;
    if (auto v = cfg.get<int>("Yoidgen_AutoModeTps")) m_auto_mode_tps = std::clamp(*v, 0, 5);
    if (auto v = cfg.get<int>("Yoidgen_AutoModeFps")) m_auto_mode_fps = std::clamp(*v, 0, 5);
    if (auto v = cfg.get<bool>("Yoidgen_AutoAdsKeepTps")) m_auto_ads_keep_tps = *v;
    if (auto v = cfg.get<float>("Yoidgen_LateWarpAgeMs")) m_lw_age_ms = std::clamp(*v, 1.f, 16.f);
    if (auto v = cfg.get<bool>("Yoidgen_FrameGen")) m_fg = *v;
    if (auto v = cfg.get<bool>("Yoidgen_MouseGen")) m_mouse_gen = *v;
    if (auto v = cfg.get<int>("Yoidgen_FgMult")) m_fg_mult = std::clamp(*v, 2, 4);
    if (auto v = cfg.get<bool>("Yoidgen_AimCarry")) m_aim_carry = *v;
    if (auto v = cfg.get<float>("Yoidgen_AimCarryM")) m_aim_carry_m = std::clamp(*v, 1.f, 4.f);
}

void YoidgenWarp::on_config_save(utility::Config& cfg) {
    cfg.set<bool>("Yoidgen_FrameCap", m_cap_on);
    cfg.set<bool>("Yoidgen_DynCap", m_dyn_cap);
    cfg.set<float>("Yoidgen_DynCapFloor", m_dyn_floor_game);
    cfg.set<bool>("Yoidgen_FrameCapAuto", m_cap_auto);
    cfg.set<float>("Yoidgen_FrameCapFps", m_cap_fps);
    cfg.set<bool>("Yoidgen_RefreshGuard", m_refresh_guard);
    cfg.set<bool>("Yoidgen_Uncapped", m_uncapped);
    cfg.set<bool>("Yoidgen_EvenPacing", m_even_pacing);
    cfg.set<int>("Yoidgen_HistorySettle", m_settle);
    cfg.set<int>("Yoidgen_MarginSolid", m_margin_solid);
    cfg.set<int>("Yoidgen_MarginHair", m_margin_hair);
    cfg.set<bool>("Yoidgen_Refill", m_refill);
    cfg.set<bool>("Yoidgen_EdgeClean2", m_edge_clean);
    cfg.set<bool>("Yoidgen_FringeClean", m_fringe_clean);
    cfg.set<bool>("Yoidgen_EnclosedSpecks", m_enclosed_specks);
    cfg.set<bool>("Yoidgen_FringeColour", m_fringe_colour);
    cfg.set<bool>("Yoidgen_MotionSurface", m_mv_fix);
    cfg.set<bool>("Yoidgen_SurfaceResample", m_surface_resample);
    cfg.set<bool>("Yoidgen_CrackFill", m_crack_fill);
    cfg.set<bool>("Yoidgen_ThroughCrack", m_through_crack);
    cfg.set<bool>("Yoidgen_EnclosedGap", m_enclosed_gap);
    cfg.set<bool>("Yoidgen_WideGap", m_wide_gap);
    cfg.set<bool>("Yoidgen_GapEdgeHistory", m_gap_edge_history);
    cfg.set<bool>("Yoidgen_HistExposure", m_hist_exposure);
    cfg.set<bool>("Yoidgen_FillStripes", m_fill_stripes);
    cfg.set<bool>("Yoidgen_FillWedges", m_fill_wedges);
    cfg.set<bool>("Yoidgen_FillFarCopy", m_fill_far_copy);
    cfg.set<bool>("Yoidgen_EdgeFill", m_edge_fill);
    cfg.set<bool>("Yoidgen_FillSmooth", m_fill_smooth);
    cfg.set<bool>("Yoidgen_HistoryEdge", m_history_edge);
    cfg.set<bool>("Yoidgen_HistoryContinues", m_history_continues);
    cfg.set<bool>("Yoidgen_PairConstants", m_pair_constants);
    cfg.set<bool>("Yoidgen_HistRelight", m_hist_relight);
    cfg.set<bool>("Yoidgen_HistoryRiseLimit", m_hist_rise_limit);
    cfg.set<bool>("Yoidgen_BandFollow", m_band_follow);
    cfg.set<bool>("Yoidgen_FreshMeasure", m_fresh_measure);
    cfg.set<bool>("Yoidgen_NeutralRelight", m_neutral_relight);
    cfg.set<bool>("Yoidgen_ScreenLock2", m_screen_lock);
    cfg.set<bool>("Yoidgen_SightFollow", m_sight_follow);
    cfg.set<bool>("Yoidgen_DotAuto", m_dot_auto);
    cfg.set<bool>("Yoidgen_ScopeAuto", m_scope_auto);
    cfg.set<bool>("Yoidgen_ScopeReplace", m_scope_replace);
    cfg.set<bool>("Yoidgen_ScopeLayerOff", m_scope_layer_off);
    cfg.set<float>("Yoidgen_ScopeRingR2", m_scope_ring_r);
    cfg.set<bool>("Yoidgen_WheelFix", m_wheel_fix);
    cfg.set<float>("Yoidgen_ScopeLensK", m_scope_lens_k);
    cfg.set<bool>("Yoidgen_TileSkip", m_tile_skip);
    cfg.set<bool>("Yoidgen_HistTiles", m_hist_tiles);
    cfg.set<bool>("Yoidgen_MeasureHalf", m_measure_half);
    cfg.set<bool>("Yoidgen_NativeClear", m_native_clear);
    cfg.set<bool>("Yoidgen_HealWalk", m_heal_walk);
    cfg.set<bool>("Yoidgen_HealSparse", m_heal_sparse);
    cfg.set<bool>("Yoidgen_EdgeMarch", m_edge_march);
    cfg.set<bool>("Yoidgen_SmoothPlain", m_smooth_plain);
    cfg.set<bool>("Yoidgen_SpeckPass", m_speck_pass);
    cfg.set<bool>("Yoidgen_ResolveLean", m_resolve_lean);
    cfg.set<bool>("Yoidgen_HistBranch", m_hist_branch);
    cfg.set<int>("Yoidgen_Compiler", m_compiler);
    cfg.set<bool>("Yoidgen_TapBits", m_tap_bits);
    cfg.set<bool>("Yoidgen_LatencyOverlay", m_lat_overlay);
    cfg.set<float>("Yoidgen_EvenAgeMs", m_even_age_ms);
    cfg.set<bool>("Yoidgen_BandGate2", m_band_gate);
    cfg.set<bool>("Yoidgen_EdgeFillPQ", m_fill_pq);
    cfg.set<bool>("Yoidgen_RegionRelight", m_region_relight);
    cfg.set<bool>("Yoidgen_RiseFlashOnly", m_rise_flash_only);
    cfg.set<bool>("Yoidgen_Borders", m_bars);
    cfg.set<bool>("Yoidgen_MotionTrust", m_motion_trust);
    cfg.set<bool>("Yoidgen_Limiter", m_limiter_on);
    cfg.set<bool>("Yoidgen_LimiterFollow2", m_limiter_follow);
    cfg.set<bool>("Yoidgen_BeatCreep", m_beat_creep);
    cfg.set<bool>("Yoidgen_PadInput", m_pad_input);
    cfg.set<float>("Yoidgen_GpuHoldMs", m_gpu_hold_ms);
    cfg.set<float>("Yoidgen_LimiterMarginMs", m_limiter_margin_ms);
    cfg.set<bool>("Yoidgen_OverscanView", m_os_view);
    cfg.set<float>("Yoidgen_OverscanAim", m_os_aim_pct);
    cfg.set<bool>("Yoidgen_OverscanDynamic", m_os_dynamic);
    cfg.set<float>("Yoidgen_OverscanGain", m_os_gain);
    cfg.set<float>("Yoidgen_OverscanFloor", m_os_floor_pct);
    cfg.set<bool>("Yoidgen_SeamHeal", m_seam_heal);
    cfg.set<bool>("Yoidgen_SeamHealFar", m_seam_far);
    cfg.set<bool>("Yoidgen_SeamHealSkip", m_seam_skip);
    cfg.set<bool>("Yoidgen_SeamDip", m_seam_dip);
    cfg.set<bool>("Yoidgen_HoleHistory", m_hole_history);
    cfg.set<bool>("Yoidgen_WideOpenSide", m_wide_open);
    cfg.set<bool>("Yoidgen_HnhOpenSide", m_hnh_open);
    cfg.set<bool>("Yoidgen_WideReach128", m_wide_reach);
    cfg.set<bool>("Yoidgen_HairBlobs", m_hair_blobs);
    cfg.set<bool>("Yoidgen_PinchStrips", m_pinch);
    cfg.set<float>("Yoidgen_SeamDipStrength", m_seam_dip_strength);
    cfg.set<bool>("Yoidgen_MovingByMV", m_moving_by_mv);
    cfg.set<bool>("Yoidgen_CarriedMouse", m_carried_mouse);
    cfg.set<bool>("Yoidgen_CapVector", m_cap_vector);
    cfg.set<bool>("Yoidgen_CutGuard", m_cut_guard);
    cfg.set<bool>("Yoidgen_SLGate", m_sl_gate);
    cfg.set<bool>("Yoidgen_FlipFirst", m_flip_first);
    cfg.set<bool>("Yoidgen_AnchorBeat", m_anchor_beat);
    cfg.set<bool>("Yoidgen_TwoStage2", m_two_stage);
    cfg.set<float>("Yoidgen_PresentAheadMs", m_present_ahead_ms);
    cfg.set<bool>("Yoidgen_PresentAheadGen", m_ahead_gen);
    cfg.set<float>("Yoidgen_RealSpinMs", m_real_spin_ms);
    cfg.set<float>("Yoidgen_RealFlipDelayMs", m_real_flip_delay_ms);
    cfg.set<bool>("Yoidgen_FrontEdge3", m_front_edge);
    cfg.set<float>("Yoidgen_FrontEdgeTargetMs", m_fe_target_ms);
    cfg.set<float>("Yoidgen_GenLeadMs", m_gpu_lead_ms);
    cfg.set<bool>("Yoidgen_GenNewer", m_gen_newer_on);
    cfg.set<float>("Yoidgen_GenNewerMs", m_gen_newer_ms);
    cfg.set<bool>("Yoidgen_RealAfterDone", m_real_after_done);
    cfg.set<bool>("Yoidgen_NN", m_nn_on);
    cfg.set<std::string>("Yoidgen_NNDir", std::string(m_nn_dir));
    cfg.set<std::string>("Yoidgen_RecRoot", std::string(m_rec_root));
    cfg.set<bool>("Yoidgen_Judge", m_judge_on);
    cfg.set<std::string>("Yoidgen_JudgeDir", std::string(m_judge_dir));
    cfg.set<float>("Yoidgen_JudgeThreshold", m_judge_threshold);
    cfg.set<float>("Yoidgen_TrainEvery", m_train_every_s);
    cfg.set<bool>("Yoidgen_DumpAlbedo", m_dump_albedo);
    cfg.set<bool>("Yoidgen_DumpAge", m_dump_age);
    cfg.set<int>("Yoidgen_TrainMax", m_train_max);
    cfg.set<std::string>("Yoidgen_TrainDir", std::string(m_train_dir));
    cfg.set<bool>("Yoidgen_ReflexOffWithFG", m_reflex_off_with_fg);
    cfg.set<bool>("Yoidgen_PresentThread", m_present_thread);
    cfg.set<bool>("Yoidgen_AutoResize", m_auto_resize);
    cfg.set<bool>("Yoidgen_Overscan", m_overscan);
    cfg.set<float>("Yoidgen_OverscanPct", m_overscan_pct);
    cfg.set<float>("Yoidgen_CapReach", m_cap_reach);
    cfg.set<bool>("Yoidgen_LateWarp", m_late_warp);
    cfg.set<bool>("Yoidgen_AutoMode", m_auto_mode);
    cfg.set<bool>("Yoidgen_Diagnostics", m_diag);
    cfg.set<int>("Yoidgen_AutoModeTps", m_auto_mode_tps);
    cfg.set<int>("Yoidgen_AutoModeFps", m_auto_mode_fps);
    cfg.set<bool>("Yoidgen_AutoAdsKeepTps", m_auto_ads_keep_tps);
    cfg.set<float>("Yoidgen_LateWarpAgeMs", m_lw_age_ms);
    cfg.set<bool>("Yoidgen_FrameGen", m_fg);
    cfg.set<bool>("Yoidgen_MouseGen", m_mouse_gen);
    cfg.set<int>("Yoidgen_FgMult", m_fg_mult);
    cfg.set<bool>("Yoidgen_AimCarry", m_aim_carry);
    cfg.set<float>("Yoidgen_AimCarryM", m_aim_carry_m);
    cfg.set<int>("Yoidgen_BaselineVersion", 1);
    for (const auto& k : m_keys) cfg.set(std::string("Yoidgen_Key_") + k.id, std::to_string(k.vk) + "," + std::to_string(k.mods));
}

void YoidgenWarp::auto_mode_tick() {
    if (!m_auto_mode) { m_auto_view = 0; return; }
    const int t = yoidgen_sl::cam_type();
    m_auto_cam = t;
    if (t == 1 || t == 2) m_auto_base = t;
    int view = t == 1 ? 1 : t == 2 ? 2 : 0;
    if (t == 3) view = m_auto_ads_keep_tps && m_auto_base == 1 ? 1 : 2;   // aiming: a first-person view (unless kept)
    if (view == 0 || view == m_auto_view) return;   // other cameras (cutscenes, menus, the bike): the mode stays
    m_auto_view = view;
    set_mode(std::clamp(view == 1 ? m_auto_mode_tps : m_auto_mode_fps, 0, 5));
}

int YoidgenWarp::mode_now() const {
    if (!m_fg) return m_late_warp ? 3 : 0;
    if (m_late_warp) return m_mouse_gen ? 1 : 4;
    return m_mouse_gen ? 2 : 5;
}
void YoidgenWarp::set_mode(int m) {
    m_late_warp = m == 1 || m == 3 || m == 4;
    m_fg = m == 1 || m == 2 || m == 4 || m == 5;
    if (m_fg) m_mouse_gen = m == 1 || m == 2;
}

// ------------------------------------------------------------------------------------------------ keys
static int key_mods_now() {
    return ((GetAsyncKeyState(VK_CONTROL) & 0x8000) != 0 ? 1 : 0) | ((GetAsyncKeyState(VK_SHIFT) & 0x8000) != 0 ? 2 : 0) |
           ((GetAsyncKeyState(VK_MENU) & 0x8000) != 0 ? 4 : 0);
}
bool YoidgenWarp::key_hit(KeyBind& k) {   // pressed now (with exactly its modifiers), not held from before
    bool down = k.vk != 0 && m_key_capture < 0 && (GetAsyncKeyState(k.vk) & 0x8000) != 0;
    if (down) down = key_mods_now() == k.mods;
    const bool hit = down && !k.was;
    k.was = down;
    return hit;
}
std::string YoidgenWarp::key_name(const KeyBind& k) const {
    if (k.vk == 0) return "none";
    std::string s = (k.mods & 1) ? "Ctrl+" : "";
    if (k.mods & 2) s += "Shift+";
    if (k.mods & 4) s += "Alt+";
    if (k.vk >= VK_F1 && k.vk <= VK_F24) return s + "F" + std::to_string(k.vk - VK_F1 + 1);
    const bool ext = (k.vk >= VK_PRIOR && k.vk <= VK_DOWN) || k.vk == VK_INSERT || k.vk == VK_DELETE || k.vk == VK_DIVIDE || k.vk == VK_NUMLOCK;
    char name[64]{};
    const LONG lp = LONG(MapVirtualKeyA(UINT(k.vk), MAPVK_VK_TO_VSC) << 16) | (ext ? (1L << 24) : 0L);
    if (GetKeyNameTextA(lp, name, sizeof(name)) > 0) return s + name;
    char hex[16];
    snprintf(hex, sizeof(hex), "key 0x%02X", k.vk);
    return s + hex;
}
void YoidgenWarp::capture_key() {   // Keys node: the next key pressed (with its modifiers) becomes the bind
    if (m_key_capture < 0 || m_key_capture >= kKeyCount) { m_key_capture = -1; return; }
    auto& k = m_keys[m_key_capture];
    for (int vk = 0x08; vk <= 0xFE; ++vk) {
        if (vk == VK_SHIFT || vk == VK_CONTROL || vk == VK_MENU || (vk >= VK_LSHIFT && vk <= VK_RMENU) || vk == VK_LWIN || vk == VK_RWIN ||
            vk == VK_CAPITAL)
            continue;
        if ((GetAsyncKeyState(vk) & 0x8000) == 0) continue;
        if (vk == VK_ESCAPE) { m_key_capture = -1; return; }   // cancel
        if (vk == VK_BACK || vk == VK_DELETE) { k.vk = 0; k.mods = 0; }   // unbind
        else { k.vk = vk; k.mods = key_mods_now(); }
        k.was = true;   // the press that set it does not also fire it
        m_key_capture = -1;
        g_framework->request_save_config();
        return;
    }
}

// Reflex's own cap is about refresh - refresh^2 / 3600 (e.g. 160 Hz -> 153, 320 Hz -> 292): a near-constant ~0.3 ms
// of frame time under the refresh period.
float YoidgenWarp::dyn_cap(float user, int mult) {
    m_dyn_out = user;
    if (!m_dyn_cap || user <= 0.f || !m_enabled || m_uncapped || mult < 1) {
        m_dyn_game_fps = 0;
        return user;
    }
    const double now = yoidgen_sl::now_seconds();
    const int top = (std::max)(1, int(std::floor(double(user) / double(mult) + 1e-3)));
    const int floor_fps = std::clamp(int(m_dyn_floor_game), 10, top);
    const auto pst = yoidgen_present::stats();
    // (metered: frames are presented before their GPU work is done by design: "unready" is no trouble then)
    const bool metered = yoidgen_present::flip_meter() == 2;
    // (2026-11-27) late real frames are the front edge's probing (~2 / s at any rate): counted on their own, high bar
    const uint64_t ev = pst.gen_skipped + pst.caught_up + (metered ? 0 : pst.real_unready + pst.gen_unready);
    const uint64_t late_now = pst.pace_late;
    static uint64_t s_late_prev = 0;
    {   // per-counter rates for the panel
        const uint64_t c[5]{pst.pace_late, pst.real_unready, pst.gen_unready, pst.gen_skipped, pst.caught_up};
        if (m_dyn_c_t <= 0.0) { for (int i = 0; i < 5; ++i) m_dyn_c_prev[i] = c[i]; m_dyn_c_t = now; }
        else if (now - m_dyn_c_t >= 1.0) {
            for (int i = 0; i < 5; ++i) { m_dyn_c_rate[i] = double(c[i] - m_dyn_c_prev[i]) / (now - m_dyn_c_t); m_dyn_c_prev[i] = c[i]; }
            m_dyn_c_t = now;
        }
    }
    if (m_dyn_game_fps <= 0 || mult != m_dyn_mult || top != m_dyn_top) {   // start (again) from the top
        m_dyn_game_fps = top;
        m_dyn_mult = mult;
        m_dyn_top = top;
        m_dyn_good_since = now;
        m_dyn_ceiling_until = 0.0;
        m_dyn_ev_prev = ev;
        m_dyn_events.clear();
        m_dyn_late.clear();
        s_late_prev = late_now;
        m_dyn_slow_since = 0.0;
        m_dyn_nopace_since = 0.0;
        m_dyn_why = "start";
        m_dyn_good_rate = 0;
        m_dyn_fail_rate = 0;
        m_dyn_fail_until = 0.0;
        m_dyn_backoff = 15.0;
        m_dyn_rate_since = now;
    }
    if (g_framework->is_drawing_ui()) {   // menu open: generated frames are off, the counts mean nothing
        m_dyn_ev_prev = ev;
        s_late_prev = late_now;
        m_dyn_good_since = now;
        m_dyn_out = float(m_dyn_game_fps * mult);
        return m_dyn_out;
    }
    for (uint64_t i = m_dyn_ev_prev; i < ev && m_dyn_events.size() < 256; ++i) m_dyn_events.push_back(now);
    m_dyn_ev_prev = ev;
    while (!m_dyn_events.empty() && now - m_dyn_events.front() > 1.0) m_dyn_events.pop_front();
    for (uint64_t i = s_late_prev; i < late_now && m_dyn_late.size() < 256; ++i) m_dyn_late.push_back(now);
    s_late_prev = late_now;
    while (!m_dyn_late.empty() && now - m_dyn_late.front() > 1.0) m_dyn_late.pop_front();
    const auto lim = yoidgen_sl::limiter_info();
    const double slow = lim.slow_pct;
    const bool settling = now - (std::max)(m_dyn_last_up, m_dyn_last_down) < 2.0;   // the late-start share lags a rate change
    // GPU utilization (port_dyn_cap6_edit.py): NVAPI's graphics load, the number PresentMon shows. Ceiling 95 % at x2,
    // 90 % at x3 / x4 (user); averaged over the last second, from 1 s after the last rate change (the driver's average lags)
    yoidgen_sl::gpu_util_start();
    const double ceil_u = mult >= 3 ? 90.0 : 95.0;
    const double aim_u = ceil_u - 5.0;   // where an estimate aims: room for its error, +1 probes go on from there (v7: was - 7)
    double util = -1.0, util_span = 0.0;
    const bool util_ok = yoidgen_sl::gpu_util_avg((std::max)(now - 1.0, m_dyn_rate_since + 1.0), util, util_span) && util_span >= 0.5 && util > 1.0;
    m_dyn_util = util_ok ? util : -1.0;
    m_dyn_util_ceil = ceil_u;
    // late / slow-start counts are soft: with the GPU known to have room they only count when the game clearly cannot
    // keep the rate itself (most frames late), not as GPU overload (they fired at ~90 % and pulled the rate down)
    // (v7) judged on the raw last second: right after a step the settled average is not known yet
    double util_raw = -1.0, raw_span = 0.0;
    const bool raw_ok = yoidgen_sl::gpu_util_avg(now - 1.0, util_raw, raw_span) && raw_span >= 0.5 && util_raw > 1.0;
    const bool gpu_near = raw_ok && util_raw >= ceil_u - 5.0;
    const bool soft_counts = !raw_ok || gpu_near || slow > 50.0;
    if (slow > 25.0 && !settling) { if (m_dyn_slow_since <= 0.0) m_dyn_slow_since = now; }
    else m_dyn_slow_since = 0.0;
    if (pst.pacing) m_dyn_nopace_since = 0.0;
    else if (m_dyn_nopace_since <= 0.0) m_dyn_nopace_since = now;
    const bool slow_1s = m_dyn_slow_since > 0.0 && now - m_dyn_slow_since > 1.0;
    const bool nopace = m_dyn_nopace_since > 0.0 && now - m_dyn_nopace_since > 1.0;
    const bool hard = m_dyn_events.size() >= 2 || nopace;
    const bool util_over = util_ok && util > ceil_u + 1.0;
    // (2026-11-29, user) 95 % or more: back off at once - the newest 0.3 s, read after the last step down took effect
    double util_hot = -1.0, hot_span = 0.0;
    const bool hot = yoidgen_sl::gpu_util_avg((std::max)(now - 0.3, m_dyn_last_down + 0.3), util_hot, hot_span) && hot_span >= 0.2 && util_hot >= 95.0;
    const bool overloaded = hard || util_over || hot || (soft_counts && (m_dyn_late.size() >= 6 || slow_1s));
    const int rate_before = m_dyn_game_fps;
    // the highest rate held clean for 5 s
    if (m_dyn_events.empty() && m_dyn_late.size() < 4 && !overloaded && now - m_dyn_rate_since > 5.0 && now - m_dyn_good_since > 5.0 &&
        m_dyn_game_fps > m_dyn_good_rate) {
        m_dyn_good_rate = m_dyn_game_fps;
        m_dyn_backoff = 15.0;   // a probe held
    }
    char ub[48];
    if (util_ok) snprintf(ub, sizeof(ub), " (GPU %.0f %%)", util);
    else snprintf(ub, sizeof(ub), " (GPU ?)");
    if (overloaded) {
        m_dyn_good_since = now;
        if ((hot || now - m_dyn_last_down > 1.0) && m_dyn_game_fps > floor_fps) {
            const bool probe = now - m_dyn_last_up < 3.0 && m_dyn_prev_rate > 0 && m_dyn_prev_rate < m_dyn_game_fps;
            const bool by_util = (util_over || hot) && !hard;
            if (!by_util) m_dyn_fail_rate = m_dyn_game_fps;
            if (by_util) {   // the GPU past its ceiling (or at 95 %+): straight to the rate the estimate says fits
                const int est = int(std::floor(double(m_dyn_game_fps) * (ceil_u - 4.0) / (hot ? (std::max)(util_hot, util) : util)));
                m_dyn_game_fps = (std::max)(floor_fps, (std::min)(m_dyn_game_fps - 1, est));
                if (m_dyn_good_rate > m_dyn_game_fps) m_dyn_good_rate = m_dyn_game_fps;
                // (v7) no failure rate: the utilization estimate guards the way back up, also in a lighter scene
            } else if (probe) {   // probe failed within 3 s: straight back, and not again for a while (doubling)
                m_dyn_game_fps = m_dyn_prev_rate;
                m_dyn_fail_until = now + m_dyn_backoff;
                m_dyn_backoff = (std::min)(m_dyn_backoff * 2.0, 120.0);
            } else {   // the scene got heavier
                m_dyn_game_fps = (std::max)(floor_fps, m_dyn_game_fps - (std::max)(1, int(std::lround(m_dyn_game_fps * 0.05))));
                m_dyn_good_rate = m_dyn_game_fps;
                m_dyn_fail_until = now + 15.0;
                m_dyn_backoff = 15.0;
            }
            m_dyn_last_down = now;
            ++m_dyn_downs;
            m_dyn_why = std::string(probe ? "probe failed, back" : "down") + (!pst.pacing ? ": pacing lost" : m_dyn_events.size() >= 2 ? ": frames dropped / caught up" :
                        hot ? ": GPU at 95 % or more" : util_over ? ": GPU past its ceiling" : slow_1s ? ": the game is slower than the cap" : ": many late frames") + ub;
            m_dyn_events.clear();
            m_dyn_late.clear();
            m_dyn_slow_since = 0.0;
            m_dyn_nopace_since = 0.0;
        }
    } else if (!m_dyn_events.empty() || (soft_counts && (m_dyn_late.size() >= 4 || (slow > 10.0 && !settling)))) {
        m_dyn_good_since = now;
    } else if (now - m_dyn_good_since > 1.0 && now - m_dyn_last_up > 1.0 && now - m_dyn_last_down > 1.0 && m_dyn_game_fps < top) {
        const bool fail_known = now < m_dyn_fail_until && m_dyn_fail_rate > 0;
        int want = m_dyn_game_fps;
        if (util_ok && util < aim_u - 2.0 && now - m_dyn_rate_since > 2.0) {
            // spare GPU: straight to the rate the utilization says fits (rate x aim / now, at most +50 % per step)
            want = (std::max)(m_dyn_game_fps + 1, int(std::floor(double(m_dyn_game_fps) * aim_u / util)));
            want = (std::min)(want, int(std::floor(double(m_dyn_game_fps) * 1.5)));
            if (fail_known) want = (std::min)(want, m_dyn_fail_rate - 1);
            m_dyn_why = std::string("up: GPU estimate") + ub;
        } else if (m_dyn_good_rate > m_dyn_game_fps) {
            want = m_dyn_good_rate;   // back to the rate known to hold
            m_dyn_why = std::string("up: back to the known good rate") + ub;
        } else if (util_ok && util >= ceil_u - 2.0) {
            // at the ceiling: hold
        } else if (!fail_known || m_dyn_game_fps + 1 < m_dyn_fail_rate) {
            want = m_dyn_game_fps + 1;
            if (!util_ok && !fail_known && m_dyn_good_rate <= 0) {   // no utilization: sized by the game's spare time
                const double iv_ms = 1000.0 / double(m_dyn_game_fps);
                const double grow = 0.5 * std::clamp(lim.wait_ms / iv_ms, 0.0, 0.5);
                want = (std::max)(want, int(std::floor(double(m_dyn_game_fps) * (1.0 + grow))));
            }
            if (fail_known) want = (std::min)(want, m_dyn_fail_rate - 1);
            m_dyn_why = std::string("up: probe") + ub;
        }
        want = (std::min)(want, top);
        if (want > m_dyn_game_fps) {
            m_dyn_prev_rate = m_dyn_game_fps;
            m_dyn_game_fps = want;
            m_dyn_last_up = now;
            ++m_dyn_ups;
        }
    }
    if (m_dyn_game_fps != rate_before) m_dyn_rate_since = now;
    m_dyn_game_fps = std::clamp(m_dyn_game_fps, floor_fps, top);
    m_dyn_out = float(m_dyn_game_fps * mult);
    return m_dyn_out;
}

float YoidgenWarp::cap_output_fps() const {
    if (!m_cap_on) return 0.f;
    if (!m_cap_auto) return m_cap_fps;
    if (m_refresh_hz <= 0.0) return 0.f;
    return float(m_refresh_hz - m_refresh_hz * m_refresh_hz / 3600.0);
}

// (2026-11-27) refresh rate asked off the game's thread: the old every-2-s query there made a real frame 1.5-5 ms late
static std::atomic<double> g_refresh_bg_hz{0.0};
static std::atomic<bool> g_refresh_bg_started{false};
static double refresh_hz_of_window(HWND w) {
    if (w == nullptr) return 0.0;
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (!GetMonitorInfoW(MonitorFromWindow(w, MONITOR_DEFAULTTONEAREST), &mi)) return 0.0;
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    if (!EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &dm) || dm.dmDisplayFrequency <= 1) return 0.0;
    return double(dm.dmDisplayFrequency);
}
static void refresh_bg_start() {
    if (g_refresh_bg_started.exchange(true)) return;
    std::thread([] {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        for (;;) {
            const double hz = refresh_hz_of_window(g_framework != nullptr ? g_framework->get_window() : nullptr);
            if (hz > 0.0) g_refresh_bg_hz = hz;
            Sleep(2000);
        }
    }).detach();
}
static double query_refresh_hz(IDXGISwapChain* sc) {
    if (sc == nullptr) return 0.0;
    IDXGIOutput* out = nullptr;
    if (FAILED(sc->GetContainingOutput(&out)) || out == nullptr) return 0.0;
    DXGI_OUTPUT_DESC d{};
    const bool ok = SUCCEEDED(out->GetDesc(&d));
    out->Release();
    if (!ok) return 0.0;
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (!GetMonitorInfoW(d.Monitor, &mi)) return 0.0;
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    if (!EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &dm) || dm.dmDisplayFrequency <= 1) return 0.0;
    return double(dm.dmDisplayFrequency);
}

// ---------------------------------------------------------------- shader bytecode, made once
// Compiling the shaders (FXC -O3: 30 entry points of a ~95k-character source) took ~20 s on the thread that presents,
// at the first F10 and again after every swapchain reset (each alt+enter re-creates the GPU objects): the game stood
// still that long (log: reset -> "GPU objects ready" 19.3-22 s; on a slower CPU about a minute). Now they are compiled
// once per session, in the background on several threads, starting when the mod loads, and saved next to the game
// (yoidgen_shaders.bin, keyed by a hash of the source, so a new build compiles again); later sessions only read that
// file. Until the bytecode is ready Yoidgen waits ("compiling shaders") instead of the game.
namespace yoidgen_shaders {
const char* const kEntries[] = {
    "tap_bits_cs", "scatter_b_cs", "index_b_cs",
    "clear_cs", "scatter_cs", "index_cs", "resolve_cs", "compose_cs", "clear2_cs", "hist_scatter_cs", "hist_index_cs",
    "hist_resolve_cs", "tgt_scatter_cs", "tgt_index_cs", "latch_cs", "thumb_cs", "refill_cs", "fg_near_cs",
    "depth_fix_cs", "heal_cs", "heal_apply_cs", "nn_feat_cs", "nn_conv_cs", "nn_apply_cs", "spin_cs", "bars_cs",
    "mvkeep_cs", "judge_feat_cs", "judge_apply_cs", "fill_smooth_cs", "fill_smooth_copy_cs", "rl_clear_cs",
    "hist_measure_cs", "exp_hist_cs", "exp_median_cs", "stripe_cs", "heal_pull_lo_cs", "heal_pull_hi_cs", "heal_resolve_cs", "heal_blur_cs",
    "resolve_gap_cs", "dip_clear_cs", "dip_measure_cs", "dip_apply_cs", "dip_median_cs", "dip_tiles_cs", "mix_tiles_cs", "pinch_cs", "rl_region_cs", "lock_cs", "lock_apply_cs", "act_tiles_cs", "act_list_cs",
    "resolve_gap_ti_cs", "stripe_ti_cs", "pinch_ti_cs", "dip_apply_ti_cs", "heal_apply_ti_cs", "refill_ti_cs", "fill_smooth_ti_cs", "fill_smooth_copy_ti_cs",
    "clear2_ti_cs", "cov_clear_cs", "cov_list_cs", "tgt_scatter_ti_cs", "tgt_index_ti_cs", "dtile_cs", "dtdil_cs", "hist_measure_h_cs", "heal_t1_cs", "heal_t2_cs", "heal_t3_cs", "heal_t4_cs", "resolve_gap_s1_ti_cs", "resolve_gap_s2_ti_cs", "resolve_gap_s3_ti_cs", "resolve_gap_s4_ti_cs", "resolve_gap_s5_ti_cs", "resolve_gap_s6_ti_cs", "resolve_gap_s7_ti_cs", "resolve_gap_s8_ti_cs", "resolve_gap_s9_ti_cs", "resolve_gap_s10_ti_cs", "fill_smooth_t1_ti_cs", "fill_smooth_t2_ti_cs", "fill_smooth_t3_ti_cs", "spk_tiles_cs", "spk_ti_cs", "spk_verify_cs", "resolve_l0_cs", "resolve_l1_cs", "resolve_l2_cs", "resolve_l3_cs", "hist_resolve_b_cs", "hist_resolve_bv_cs",
};
constexpr int kCount = int(sizeof(kEntries) / sizeof(kEntries[0]));
constexpr uint64_t kMagic = 0x3153444748534459ull;   // file format 1
const char* const kFile = "yoidgen_shaders.bin";

struct Cache {
    std::mutex mtx;
    std::atomic<int> state{0};   // 0 not started, 1 working, 2 ready, 3 failed
    std::atomic<int> done{0};
    std::vector<std::vector<uint8_t>> code = std::vector<std::vector<uint8_t>>(kCount);
    std::string error;
    std::string optional_note;   // why an optional entry (mesh_*) did not compile
};
// Entries that are not compute shaders, by their ending; optional ones may fail without stopping everything.
static const char* fxc_target(const char* e) { const size_t n = strlen(e); return n > 3 && strcmp(e + n - 3, "_vs") == 0 ? "vs_5_1" : n > 3 && strcmp(e + n - 3, "_ps") == 0 ? "ps_5_1" : "cs_5_1"; }
static const wchar_t* dxc_target(const char* e) { const size_t n = strlen(e); return n > 3 && strcmp(e + n - 3, "_vs") == 0 ? L"vs_6_6" : n > 3 && strcmp(e + n - 3, "_ps") == 0 ? L"ps_6_6" : L"cs_6_6"; }
static bool optional_entry(const char* e) { return strncmp(e, "mesh_", 5) == 0; }
Cache& cache() {
    static Cache* c = new Cache();   // never destroyed: the worker may still be running when the game exits
    return *c;
}
// "Mixed" compiler choice: the pipelines measured faster from DXC (2026-11-24: warp scatter 0.278 -> 0.257 ms, history
// resolve 0.257 -> 0.239, resolve 0.118 -> 0.111); everything else stays FXC's.
bool dxc_faster(const char* entry) {
    static const char* const kPrefix[] = {"scatter_b", "index_b", "scatter_cs", "index_cs", "tgt_scatter", "tgt_index", "hist_resolve", "resolve_cs", "resolve_l"};
    for (auto pfx : kPrefix) {
        if (strncmp(entry, pfx, strlen(pfx)) == 0) return true;
    }
    return false;
}
int index_of(const char* entry) {
    for (int i = 0; i < kCount; ++i) {
        if (strcmp(kEntries[i], entry) == 0) return i;
    }
    return -1;
}
uint64_t key() {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const char* s) {
        for (; *s != 0; ++s) { h ^= (uint8_t)*s; h *= 1099511628211ull; }
        h ^= 0xFFu;
        h *= 1099511628211ull;
    };
    mix(kShader);
    mix("cs_5_1 O3");
    for (auto e : kEntries) mix(e);
    return h;
}
bool load(uint64_t k) {
    std::ifstream f(kFile, std::ios::binary);
    if (!f) return false;
    uint64_t magic = 0, fk = 0;
    uint32_t n = 0;
    f.read((char*)&magic, 8);
    f.read((char*)&fk, 8);
    f.read((char*)&n, 4);
    if (!f || magic != kMagic || fk != k || n != (uint32_t)kCount) return false;
    std::vector<std::vector<uint8_t>> code(kCount);
    for (auto& v : code) {
        uint32_t len = 0;
        f.read((char*)&len, 4);
        if (!f || len == 0 || len > (16u << 20)) return false;
        v.resize(len);
        f.read((char*)v.data(), len);
        if (!f) return false;
    }
    auto& c = cache();
    std::scoped_lock _{c.mtx};
    c.code = std::move(code);
    return true;
}
void save(uint64_t k) {
    auto& c = cache();
    const std::string tmp = std::string(kFile) + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return;
        const uint32_t n = (uint32_t)kCount;
        f.write((const char*)&kMagic, 8);
        f.write((const char*)&k, 8);
        f.write((const char*)&n, 4);
        std::scoped_lock _{c.mtx};
        for (auto& v : c.code) {
            const uint32_t len = (uint32_t)v.size();
            f.write((const char*)&len, 4);
            f.write((const char*)v.data(), len);
        }
        if (!f) return;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, kFile, ec);
    if (ec) spdlog::warn("[Yoidgen] shaders: could not save {}: {}", kFile, ec.message());
}
void work() {
    auto& c = cache();
    const auto t0 = std::chrono::steady_clock::now();
    auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    const uint64_t k = key();
    if (load(k)) {
        c.done = kCount;
        c.state = 2;
        spdlog::info("[Yoidgen] shaders: {} loaded from {} in {:.0f} ms", kCount, kFile, since() * 1000.0);
        return;
    }
    HMODULE dc = LoadLibraryW(L"d3dcompiler_47.dll");
    const auto compile = dc ? (pD3DCompile)GetProcAddress(dc, "D3DCompile") : nullptr;
    if (compile == nullptr) {
        {
            std::scoped_lock _{c.mtx};
            c.error = "d3dcompiler_47.dll / D3DCompile not found";
        }
        c.state = 3;
        return;
    }
    const size_t len = strlen(kShader);
    auto one = [&](int i) {
        ID3DBlob* cs = nullptr;
        ID3DBlob* e = nullptr;
        const char* const target = fxc_target(kEntries[i]);
        const D3D_SHADER_MACRO gfx[] = {{"YG_GFX", "1"}, {nullptr, nullptr}};
        const HRESULT hr = compile(kShader, len, "yoidgen", target[0] == 'c' ? nullptr : gfx, nullptr, kEntries[i], target, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &cs, &e);
        bool ok = SUCCEEDED(hr) && cs != nullptr && cs->GetBufferSize() > 0;
        {
            std::scoped_lock _{c.mtx};
            if (ok) c.code[i].assign((const uint8_t*)cs->GetBufferPointer(), (const uint8_t*)cs->GetBufferPointer() + cs->GetBufferSize());
            else if (optional_entry(kEntries[i])) {   // a 1-byte placeholder: the rest works without it
                c.optional_note = std::string(kEntries[i]) + ": " + (e ? std::string((const char*)e->GetBufferPointer()).substr(0, 600) : std::string("compile failed"));
                spdlog::warn("[Yoidgen] optional shader {}", c.optional_note);
                c.code[i].assign(1, 0);
                ok = true;
            }
            else c.error = std::string("shader ") + kEntries[i] + ": " + (e ? (const char*)e->GetBufferPointer() : "compile failed");
        }
        if (cs) cs->Release();
        if (e) e->Release();
        return ok;
    };
    const int nt = std::clamp((int)std::thread::hardware_concurrency() / 2, 1, 8);
    std::atomic<int> next{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        ts.emplace_back([&] {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            for (int i = next++; i < kCount; i = next++) {
                one(i);
                ++c.done;
            }
        });
    }
    for (auto& t : ts) t.join();
    // anything that failed on a worker is tried once more here, alone (in case the compiler minds running in parallel)
    bool ok = true;
    for (int i = 0; i < kCount; ++i) {
        bool empty = false;
        {
            std::scoped_lock _{c.mtx};
            empty = c.code[i].empty();
        }
        if (empty && !one(i)) ok = false;
    }
    if (!ok) {
        {
            std::scoped_lock _{c.mtx};
            spdlog::error("[Yoidgen] {}", c.error);
        }
        c.state = 3;
        return;
    }
    const double s = since();
    save(k);
    spdlog::info("[Yoidgen] shaders: {} compiled in {:.1f} s on {} threads, saved to {}", kCount, s, nt, kFile);
    c.state = 2;
}
// ---------------------------------------------------------------- DXC (DirectX Shader Compiler) beside FXC
// The same source compiled as cs_6_6 with HLSL 2021 (&&, || and ?: stop at the deciding operand). A second background
// job; FXC's bytecode stays the fallback for every pipeline.
static const char* dxc_file(int set) { return set == 0 ? "yoidgen_shaders_dxc.bin" : "yoidgen_shaders_dxc2018.bin"; }   // set 0: -HV 2021, set 1: -HV 2018
constexpr uint64_t kMagicDxc = 0x3243444748534459ull;
const char* const kDxcArgsNote = "cs_6_6 -HV 2021 -O3 -D YG_DXC=1";
struct DxcCache {
    std::mutex mtx;
    std::atomic<int> state{0};   // 0 not started, 1 working, 2 done (code[] holds what compiled), 3 not available
    std::atomic<int> done{0};
    std::vector<std::vector<uint8_t>> code = std::vector<std::vector<uint8_t>>(kCount);
    std::string note;            // where the compiler came from, or why there is none
    std::string version;
    int ok{0};
};
DxcCache& dxc(int set) {
    static DxcCache* c = new DxcCache[2]();   // never destroyed (the worker may outlive the game's exit)
    return c[set != 0 ? 1 : 0];
}
static std::string dxc_narrow(const std::wstring& w) {
    std::string s;
    s.reserve(w.size());
    for (wchar_t ch : w) s.push_back(ch < 128 ? (char)ch : '?');
    return s;
}
// the folder holding dxcompiler.dll and dxil.dll: <game>\yoidgen_dxc, <game>, else the newest Windows SDK's bin
static std::wstring dxc_dir() {
    auto has = [](const std::wstring& d) {
        return GetFileAttributesW((d + L"\\dxcompiler.dll").c_str()) != INVALID_FILE_ATTRIBUTES &&
               GetFileAttributesW((d + L"\\dxil.dll").c_str()) != INVALID_FILE_ATTRIBUTES;
    };
    wchar_t exe[MAX_PATH]{};
    if (GetModuleFileNameW(nullptr, exe, MAX_PATH) > 0) {
        std::wstring d = exe;
        const auto p = d.find_last_of(L"\\/");
        if (p != std::wstring::npos) {
            d.resize(p);
            if (has(d + L"\\yoidgen_dxc")) return d + L"\\yoidgen_dxc";
            if (has(d)) return d;
        }
    }
    wchar_t pf[MAX_PATH]{};
    std::wstring best;
    if (GetEnvironmentVariableW(L"ProgramFiles(x86)", pf, MAX_PATH) > 0) {
        const std::wstring base = std::wstring(pf) + L"\\Windows Kits\\10\\bin\\";
        WIN32_FIND_DATAW fd{};
        const HANDLE h = FindFirstFileW((base + L"10.*").c_str(), &fd);
        if (h != INVALID_HANDLE_VALUE) {
            do {
                if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) continue;
                const std::wstring d = base + fd.cFileName + L"\\x64";
                if (has(d) && (best.empty() || d > best)) best = d;
            } while (FindNextFileW(h, &fd));
            FindClose(h);
        }
    }
    return best;
}
// Extra arguments for the HLSL 2018 set, from <game>\yoidgen_dxc_args.txt (first line, space separated): experiments
// with the compiler's options without a rebuild. Read once.
static const std::vector<std::string>& dxc_extra() {
    static const std::vector<std::string>* v = [] {
        auto* r = new std::vector<std::string>();
        std::ifstream f("yoidgen_dxc_args.txt");
        std::string line, tok;
        if (f && std::getline(f, line)) {
            std::istringstream is(line);
            while (is >> tok && r->size() < 16) r->push_back(tok);
        }
        return r;
    }();
    return *v;
}
static uint64_t dxc_key(const std::string& version, int set) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const char* s) {
        for (; *s != 0; ++s) { h ^= (uint8_t)*s; h *= 1099511628211ull; }
        h ^= 0xFFu;
        h *= 1099511628211ull;
    };
    mix(kShader);
    mix(kDxcArgsNote);
    mix(set == 0 ? "HV 2021" : "HV 2018");
    if (set != 0) for (const auto& a : dxc_extra()) mix(a.c_str());
    (void)version;   // (not keyed: the bytecode does not depend on the compiler's version - port_dxc_cache_edit.py)
    for (auto e : kEntries) mix(e);
    return h;
}
static bool dxc_load(uint64_t k, int set) {
    std::ifstream f(dxc_file(set), std::ios::binary);
    if (!f) return false;
    uint64_t magic = 0, fk = 0;
    uint32_t n = 0;
    f.read((char*)&magic, 8);
    f.read((char*)&fk, 8);
    f.read((char*)&n, 4);
    if (!f || magic != kMagicDxc || fk != k || n != (uint32_t)kCount) return false;
    std::vector<std::vector<uint8_t>> code(kCount);
    for (auto& v : code) {
        uint32_t len = 0;
        f.read((char*)&len, 4);
        if (!f || len == 0 || len > (16u << 20)) return false;
        v.resize(len);
        f.read((char*)v.data(), len);
        if (!f) return false;
    }
    auto& c = dxc(set);
    std::scoped_lock _{c.mtx};
    c.code = std::move(code);
    return true;
}
static void dxc_save(uint64_t k, int set) {
    auto& c = dxc(set);
    const std::string tmp = std::string(dxc_file(set)) + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return;
        const uint32_t n = (uint32_t)kCount;
        f.write((const char*)&kMagicDxc, 8);
        f.write((const char*)&k, 8);
        f.write((const char*)&n, 4);
        std::scoped_lock _{c.mtx};
        for (auto& v : c.code) {
            const uint32_t len = (uint32_t)v.size();
            f.write((const char*)&len, 4);
            f.write((const char*)v.data(), len);
        }
        if (!f) return;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, dxc_file(set), ec);
    if (ec) spdlog::warn("[Yoidgen] DXC shaders: could not save {}: {}", dxc_file(set), ec.message());
}
void dxc_work(int set) {   // set 0: -HV 2021, set 1: -HV 2018
    auto& c = dxc(set);
    const auto t0 = std::chrono::steady_clock::now();
    auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    auto fail = [&](const std::string& why) {
        {
            std::scoped_lock _{c.mtx};
            c.note = why;
        }
        spdlog::info("[Yoidgen] DXC not used: {}", why);
        c.state = 3;
    };
    if (dxc_load(dxc_key("", set), set)) {   // saved bytecode first: no compiler needed (players without the Windows SDK)
        {
            std::scoped_lock _{c.mtx};
            c.version = "saved";
            c.note = std::string("DXC bytecode (") + (set == 0 ? "HLSL 2021" : "HLSL 2018") + ") from " + dxc_file(set);
        }
        c.done = kCount;
        c.ok = kCount;
        c.state = 2;
        spdlog::info("[Yoidgen] DXC shaders: {} loaded from {} in {:.0f} ms (no compiler needed)", kCount, dxc_file(set), since() * 1000.0);
        return;
    }
    const std::wstring dir = dxc_dir();
    if (dir.empty()) {
        fail("dxcompiler.dll + dxil.dll not found (game folder\\yoidgen_dxc, game folder, Windows Kits\\10\\bin)");
        return;
    }
    // dxil.dll first, by full path: dxcompiler.dll then finds it by name and signs what it compiles
    const HMODULE hdxil = LoadLibraryExW((dir + L"\\dxil.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    const HMODULE hdxc = LoadLibraryExW((dir + L"\\dxcompiler.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    const auto create = hdxc ? (DxcCreateInstanceProc)GetProcAddress(hdxc, "DxcCreateInstance") : nullptr;
    if (hdxil == nullptr || create == nullptr) {
        fail("could not load dxil.dll / dxcompiler.dll from " + dxc_narrow(dir));
        return;
    }
    std::string version = "?";
    {
        IDxcCompiler3* cp = nullptr;
        if (FAILED(create(CLSID_DxcCompiler, IID_PPV_ARGS(&cp))) || cp == nullptr) {
            fail("DxcCreateInstance(IDxcCompiler3) failed");
            return;
        }
        IDxcVersionInfo* vi = nullptr;
        if (SUCCEEDED(cp->QueryInterface(IID_PPV_ARGS(&vi))) && vi != nullptr) {
            UINT32 a = 0, b = 0;
            if (SUCCEEDED(vi->GetVersion(&a, &b))) version = std::to_string(a) + "." + std::to_string(b);
            vi->Release();
        }
        cp->Release();
    }
    {
        std::scoped_lock _{c.mtx};
        c.version = version;
        c.note = "DXC " + version + (set == 0 ? " HLSL 2021" : " HLSL 2018") + " from " + dxc_narrow(dir);
        if (set != 0 && !dxc_extra().empty()) {
            c.note += ", extra arguments:";
            for (const auto& a : dxc_extra()) c.note += " " + a;
        }
    }
    std::vector<std::wstring> extra_w;
    if (set != 0) for (const auto& a : dxc_extra()) extra_w.emplace_back(a.begin(), a.end());
    const uint64_t k = dxc_key(version, set);
    if (dxc_load(k, set)) {
        c.done = kCount;
        c.ok = kCount;
        c.state = 2;
        spdlog::info("[Yoidgen] DXC shaders: {} loaded from {} in {:.0f} ms ({})", kCount, dxc_file(set), since() * 1000.0, c.note);
        return;
    }
    const size_t len = strlen(kShader);
    std::mutex err_mtx;
    std::string first_error;
    std::atomic<int> ok_count{0};
    auto one = [&](IDxcCompiler3* cp, int i) {
        wchar_t wentry[128]{};
        for (int j = 0; j < 127 && kEntries[i][j] != 0; ++j) wentry[j] = (wchar_t)kEntries[i][j];
        std::vector<LPCWSTR> args = {L"yoidgen.hlsl", L"-E", wentry, L"-T", dxc_target(kEntries[i]), L"-HV", set == 0 ? L"2021" : L"2018", L"-O3", L"-D", L"YG_DXC=1"};
        if (dxc_target(kEntries[i])[0] != L'c') { args.push_back(L"-D"); args.push_back(L"YG_GFX=1"); }
        for (const auto& a : extra_w) args.push_back(a.c_str());
        DxcBuffer src{};
        src.Ptr = kShader;
        src.Size = len;
        src.Encoding = DXC_CP_UTF8;
        IDxcResult* r = nullptr;
        const HRESULT hr = cp->Compile(&src, args.data(), (UINT32)args.size(), nullptr, IID_PPV_ARGS(&r));
        HRESULT st = E_FAIL;
        if (SUCCEEDED(hr) && r != nullptr) r->GetStatus(&st);
        bool ok = false;
        if (SUCCEEDED(hr) && SUCCEEDED(st) && r != nullptr) {
            IDxcBlob* obj = nullptr;
            if (SUCCEEDED(r->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&obj), nullptr)) && obj != nullptr && obj->GetBufferSize() > 0) {
                std::scoped_lock _{c.mtx};
                c.code[i].assign((const uint8_t*)obj->GetBufferPointer(), (const uint8_t*)obj->GetBufferPointer() + obj->GetBufferSize());
                ok = true;
            }
            if (obj) obj->Release();
        }
        if (!ok) {
            std::string msg = "compile failed";
            if (r != nullptr) {
                IDxcBlobUtf8* e = nullptr;
                if (SUCCEEDED(r->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&e), nullptr)) && e != nullptr && e->GetStringLength() > 0)
                    msg.assign(e->GetStringPointer(), e->GetStringLength());
                if (e) e->Release();
            }
            if (msg.size() > 1500) msg.resize(1500);
            spdlog::warn("[Yoidgen] DXC: {} did not compile (FXC's bytecode is used for it): {}", kEntries[i], msg);
            std::scoped_lock _{err_mtx};
            if (first_error.empty()) first_error = std::string(kEntries[i]) + ": " + msg;
        } else {
            ++ok_count;
        }
        if (r) r->Release();
    };
    const int nt = std::clamp((int)std::thread::hardware_concurrency() / 2, 1, 8);
    std::atomic<int> next{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        ts.emplace_back([&] {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            IDxcCompiler3* cp = nullptr;   // one compiler per thread
            if (FAILED(create(CLSID_DxcCompiler, IID_PPV_ARGS(&cp))) || cp == nullptr) return;
            for (int i = next++; i < kCount; i = next++) {
                one(cp, i);
                ++c.done;
            }
            cp->Release();
        });
    }
    for (auto& t : ts) t.join();
    c.ok = ok_count.load();
    const double s = since();
    if (c.ok == kCount) dxc_save(k, set);
    spdlog::info("[Yoidgen] DXC shaders: {} of {} compiled in {:.1f} s on {} threads ({}){}", c.ok, kCount, s, nt, c.note,
                 c.ok == kCount ? std::string(", saved to ") + dxc_file(set) : std::string(""));
    c.state = c.ok > 0 ? 2 : 3;
    if (c.ok == 0) {
        std::scoped_lock _{c.mtx};
        c.note += "; nothing compiled: " + first_error;
    }
}
void start() {
    int expected = 0;
    if (cache().state.compare_exchange_strong(expected, 1)) std::thread(work).detach();
    int expected2 = 0;
    if (dxc(0).state.compare_exchange_strong(expected2, 1)) {   // both language versions, one after the other
        dxc(1).state = 1;
        std::thread([] { dxc_work(0); dxc_work(1); }).detach();
    }
}
}  // namespace yoidgen_shaders

std::optional<std::string> YoidgenWarp::on_initialize() {
    spdlog::info("[Yoidgen] loaded; F10 = on/off, F6 = next view, F5 = next warp test");
    yoidgen_present::set_frame_handler(this);
    yoidgen_shaders::start();   // in the background; ready (or read from yoidgen_shaders.bin) long before F10, usually
    return Mod::on_initialize();
}

void YoidgenWarp::on_device_reset() {
    std::scoped_lock _{m_gpu_mtx};
    release_gpu();
}

void YoidgenWarp::release_gpu() {
    finish_recording(true);
    m_gpu.reset();
    for (auto& f : m_pt) f.valid = false;
    for (auto& f : m_pt_shown) f.valid = false;
}

bool YoidgenWarp::init_gpu() {
    auto& hook = g_framework->get_d3d12_hook();
    if (hook == nullptr || hook->get_device() == nullptr || hook->get_command_queue() == nullptr) {
        m_status = "no D3D12 device / queue yet";
        return false;
    }
    // the shaders' bytecode is made once per session in the background (yoidgen_shaders): wait for it, never compile here
    yoidgen_shaders::start();
    {
        auto& sc = yoidgen_shaders::cache();
        const int st = sc.state.load();
        if (st == 3) {
            std::scoped_lock _{sc.mtx};
            m_status = "shaders failed: " + sc.error;
            return false;
        }
        if (st != 2) {
            m_status = "compiling shaders in the background: " + std::to_string(sc.done.load()) + " of " + std::to_string(yoidgen_shaders::kCount);
            return false;
        }
    }
    if (m_compiler != 0 && yoidgen_shaders::dxc(m_compiler >= 2 ? 1 : 0).state.load() < 2) {   // (3 = no DXC: FXC's bytecode is used)
        m_status = "compiling shaders with DXC in the background: " + std::to_string(yoidgen_shaders::dxc(m_compiler >= 2 ? 1 : 0).done.load()) + " of " + std::to_string(yoidgen_shaders::kCount);
        return false;
    }
    const auto t_init = std::chrono::steady_clock::now();
    auto g = std::make_unique<Gpu>();
    g->device = hook->get_device();
    g->queue = hook->get_command_queue();
    auto d = g->device;

    for (auto& a : g->alloc) {
        if (FAILED(d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)))) { m_status = "allocator failed"; return false; }
    }
    if (FAILED(d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g->alloc[0], nullptr, IID_PPV_ARGS(&g->cl)))) { m_status = "command list failed"; return false; }
    g->cl->Close();
    if (FAILED(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g->fence)))) { m_status = "fence failed"; return false; }
    if (FAILED(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g->gfence)))) g->gfence = nullptr;   // (own queue: copies on the game's queue)
    g->fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);

    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = Gpu::kSlots * Gpu::kDescPerSlot;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g->heap)))) { m_status = "descriptor heap failed"; return false; }
    g->desc_size = d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    {
        D3D12_DESCRIPTOR_HEAP_DESC ch{};
        ch.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        ch.NumDescriptors = 5;
        if (FAILED(d->CreateDescriptorHeap(&ch, IID_PPV_ARGS(&g->clr_heap)))) g->clr_heap = nullptr;   // without it: the compute clears
    }

    D3D12_DESCRIPTOR_RANGE ranges[2]{};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = Gpu::kSrv;
    ranges[0].OffsetInDescriptorsFromTableStart = 0;
    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    ranges[1].NumDescriptors = Gpu::kUav;
    ranges[1].OffsetInDescriptorsFromTableStart = Gpu::kSrv;
    D3D12_ROOT_PARAMETER params[2]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.Num32BitValues = sizeof(Root) / 4;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 2;
    params[1].DescriptorTable.pDescriptorRanges = ranges;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_STATIC_SAMPLER_DESC ss{};   // s0: linear, clamp (the 9-sample Catmull-Rom)
    ss.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    ss.AddressU = ss.AddressV = ss.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    ss.MaxLOD = D3D12_FLOAT32_MAX;
    ss.ShaderRegister = 0;
    ss.RegisterSpace = 0;
    ss.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rd{};
    rd.NumParameters = 2;
    rd.pParameters = params;
    rd.NumStaticSamplers = 1;
    rd.pStaticSamplers = &ss;

    using SerializeFn = HRESULT(WINAPI*)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**, ID3DBlob**);
    auto serialize = (SerializeFn)GetProcAddress(GetModuleHandleW(L"d3d12.dll"), "D3D12SerializeRootSignature");
    if (serialize == nullptr) { m_status = "d3d12 entry point D3D12SerializeRootSignature not found"; return false; }

    ID3DBlob* blob = nullptr;
    ID3DBlob* err = nullptr;
    if (FAILED(serialize(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err))) {
        m_status = "root signature: " + std::string(err ? (const char*)err->GetBufferPointer() : "?");
        if (err) err->Release();
        return false;
    }
    const auto hr_root = d->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&g->root));
    blob->Release();
    if (FAILED(hr_root)) { m_status = "CreateRootSignature failed"; return false; }
    {
        // tile skip: one indirect dispatch, its 12 bytes of arguments in a buffer of their own (optional: without them the
        // fill passes run over the whole screen)
        D3D12_INDIRECT_ARGUMENT_DESC ia{};
        ia.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
        D3D12_COMMAND_SIGNATURE_DESC sd{};
        sd.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
        sd.NumArgumentDescs = 1;
        sd.pArgumentDescs = &ia;
        if (FAILED(d->CreateCommandSignature(&sd, nullptr, IID_PPV_ARGS(&g->ind_sig)))) g->ind_sig = nullptr;
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC bd{};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width = 64;
        bd.Height = 1;
        bd.DepthOrArraySize = 1;
        bd.MipLevels = 1;
        bd.SampleDesc.Count = 1;
        bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;   // written by act_tiles_cs / act_list_cs (u_ind)
        if (FAILED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, nullptr, IID_PPV_ARGS(&g->ind_buf)))) g->ind_buf = nullptr;
    }

    // pipelines from the session's bytecode (yoidgen_shaders), created on several threads
    struct PsoSpec { const char* entry; ID3D12PipelineState** pso; };
    const PsoSpec psos[] = {
        {"tap_bits_cs", &g->tap_bits}, {"scatter_b_cs", &g->scatter_b}, {"index_b_cs", &g->index_b},
        {"clear_cs", &g->clear}, {"scatter_cs", &g->scatter}, {"index_cs", &g->index}, {"resolve_cs", &g->resolve},
        {"compose_cs", &g->compose}, {"clear2_cs", &g->clear2}, {"hist_scatter_cs", &g->hist_scatter},
        {"hist_index_cs", &g->hist_index}, {"hist_resolve_cs", &g->hist_resolve}, {"tgt_scatter_cs", &g->tgt_scatter},
        {"tgt_index_cs", &g->tgt_index}, {"latch_cs", &g->latch_pso}, {"thumb_cs", &g->thumb_pso}, {"refill_cs", &g->refill},
        {"fg_near_cs", &g->fg_near}, {"depth_fix_cs", &g->depth_fix}, {"heal_cs", &g->heal}, {"heal_apply_cs", &g->heal_apply}, {"resolve_gap_cs", &g->resolve_gap}, {"dip_clear_cs", &g->dip_clear}, {"dip_measure_cs", &g->dip_measure}, {"dip_apply_cs", &g->dip_apply}, {"dip_median_cs", &g->dip_median}, {"dip_tiles_cs", &g->dip_tiles}, {"mix_tiles_cs", &g->mix_tiles}, {"pinch_cs", &g->pinch}, {"rl_region_cs", &g->rl_region}, {"lock_cs", &g->lock_pso}, {"lock_apply_cs", &g->lock_apply}, {"act_tiles_cs", &g->act_tiles}, {"act_list_cs", &g->act_list},
        {"resolve_gap_ti_cs", &g->resolve_gap_ti}, {"stripe_ti_cs", &g->stripe_ti}, {"pinch_ti_cs", &g->pinch_ti}, {"dip_apply_ti_cs", &g->dip_apply_ti},
        {"heal_apply_ti_cs", &g->heal_apply_ti}, {"refill_ti_cs", &g->refill_ti}, {"fill_smooth_ti_cs", &g->fsmooth_ti}, {"fill_smooth_copy_ti_cs", &g->fsmooth_copy_ti},
        {"clear2_ti_cs", &g->clear2_ti}, {"cov_clear_cs", &g->cov_clear}, {"cov_list_cs", &g->cov_list}, {"tgt_scatter_ti_cs", &g->tgt_scatter_ti}, {"tgt_index_ti_cs", &g->tgt_index_ti}, {"dtile_cs", &g->dtile}, {"dtdil_cs", &g->dtdil}, {"hist_measure_h_cs", &g->hist_measure_h}, {"heal_t1_cs", &g->heal_t1}, {"heal_t2_cs", &g->heal_t2}, {"heal_t3_cs", &g->heal_t3}, {"heal_t4_cs", &g->heal_t4}, {"resolve_gap_s1_ti_cs", &g->rg_s[0]}, {"resolve_gap_s2_ti_cs", &g->rg_s[1]}, {"resolve_gap_s3_ti_cs", &g->rg_s[2]}, {"resolve_gap_s4_ti_cs", &g->rg_s[3]}, {"resolve_gap_s5_ti_cs", &g->rg_s[4]}, {"resolve_gap_s6_ti_cs", &g->rg_s[5]}, {"resolve_gap_s7_ti_cs", &g->rg_s[6]}, {"resolve_gap_s8_ti_cs", &g->rg_s[7]}, {"resolve_gap_s9_ti_cs", &g->rg_s[8]}, {"resolve_gap_s10_ti_cs", &g->rg_s[9]}, {"fill_smooth_t1_ti_cs", &g->fs_t[0]}, {"fill_smooth_t2_ti_cs", &g->fs_t[1]}, {"fill_smooth_t3_ti_cs", &g->fs_t[2]}, {"spk_tiles_cs", &g->spk_tiles}, {"spk_ti_cs", &g->spk_ti}, {"spk_verify_cs", &g->spk_verify}, {"resolve_l0_cs", &g->resolve_l[0]}, {"resolve_l1_cs", &g->resolve_l[1]}, {"resolve_l2_cs", &g->resolve_l[2]}, {"resolve_l3_cs", &g->resolve_l[3]}, {"hist_resolve_b_cs", &g->hist_resolve_b}, {"hist_resolve_bv_cs", &g->hist_resolve_bv},
        {"nn_feat_cs", &g->nn_feat}, {"nn_conv_cs", &g->nn_conv}, {"nn_apply_cs", &g->nn_apply}, {"spin_cs", &g->spin},
        {"bars_cs", &g->bars_pso}, {"mvkeep_cs", &g->mvkeep}, {"judge_feat_cs", &g->jn_feat}, {"judge_apply_cs", &g->jn_apply},
        {"fill_smooth_cs", &g->fsmooth}, {"fill_smooth_copy_cs", &g->fsmooth_copy}, {"rl_clear_cs", &g->rl_clear},
        {"hist_measure_cs", &g->hist_measure}, {"exp_hist_cs", &g->exp_hist}, {"exp_median_cs", &g->exp_median},
        {"stripe_cs", &g->stripe}, {"heal_pull_lo_cs", &g->heal_pull_lo}, {"heal_pull_hi_cs", &g->heal_pull_hi},
        {"heal_resolve_cs", &g->heal_resolve}, {"heal_blur_cs", &g->heal_blur},
    };
    constexpr int kPsos = int(sizeof(psos) / sizeof(psos[0]));
    {
        auto& shaders = yoidgen_shaders::cache();
        // DXC's DXIL where wanted and possible (Shader Model 6.6), pipeline by pipeline; FXC's bytecode otherwise
        auto& dx = yoidgen_shaders::dxc(m_compiler >= 2 ? 1 : 0);
        bool sm66 = false, a64_typed = false, a64_heap = false;
        {
            D3D12_FEATURE_DATA_SHADER_MODEL sm{};
            sm.HighestShaderModel = (D3D_SHADER_MODEL)0x66;
            if (SUCCEEDED(d->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)))) sm66 = (int)sm.HighestShaderModel >= 0x66;
            D3D12_FEATURE_DATA_D3D12_OPTIONS9 o9{};
            if (SUCCEEDED(d->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, &o9, sizeof(o9)))) a64_typed = o9.AtomicInt64OnTypedResourceSupported != 0;
            D3D12_FEATURE_DATA_D3D12_OPTIONS11 o11{};
            if (SUCCEEDED(d->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS11, &o11, sizeof(o11)))) a64_heap = o11.AtomicInt64OnDescriptorHeapResourceSupported != 0;
        }
        g->compiler_wanted = m_compiler;
        g->prev_wanted = m_screen_lock || m_view == 7;
        g->nn_wanted = m_nn_on;
        g->jn_wanted = m_judge_on;
        const bool use_dxc = m_compiler != 0 && sm66 && dx.state.load() == 2;
        std::atomic<int> n_dxc{0}, n_fxc{0}, n_back{0};
        std::atomic<int> next_pso{0};
        std::atomic<int> bad_pso{-1};
        auto make_some = [&] {
            for (int i = next_pso++; i < kPsos; i = next_pso++) {
                const int k = yoidgen_shaders::index_of(psos[i].entry);
                const std::vector<uint8_t>* code = k >= 0 ? &shaders.code[k] : nullptr;
                bool ok = false;
                if (use_dxc && k >= 0 && !dx.code[k].empty() && (m_compiler != 3 || yoidgen_shaders::dxc_faster(psos[i].entry))) {   // (dx.code is final once its state is 2)
                    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
                    pd.pRootSignature = g->root;
                    pd.CS = {dx.code[k].data(), dx.code[k].size()};
                    const HRESULT hr = d->CreateComputePipelineState(&pd, IID_PPV_ARGS(psos[i].pso));
                    ok = SUCCEEDED(hr);
                    if (ok) ++n_dxc;
                    else {
                        ++n_back;
                        *psos[i].pso = nullptr;
                        spdlog::warn("[Yoidgen] pipeline {} from DXC: HRESULT {:#010x}, DXIL {} bytes; using FXC's", psos[i].entry, (uint32_t)hr, dx.code[k].size());
                    }
                }
                if (!ok) {
                    ok = code != nullptr && !code->empty();
                    if (ok) {
                        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
                        pd.pRootSignature = g->root;
                        pd.CS = {code->data(), code->size()};
                        const HRESULT hr = d->CreateComputePipelineState(&pd, IID_PPV_ARGS(psos[i].pso));
                        ok = SUCCEEDED(hr);
                        if (ok) ++n_fxc;
                        else spdlog::error("[Yoidgen] pipeline {}: HRESULT {:#010x}, bytecode {} bytes", psos[i].entry, (uint32_t)hr, code->size());
                    }
                }
                if (!ok && strncmp(psos[i].entry, "hist_resolve_b", 14) == 0) {   // optional: hist_resolve_cs stays in use
                    spdlog::warn("[Yoidgen] optional pipeline {} not available", psos[i].entry);
                } else if (!ok) {
                    int none = -1;
                    bad_pso.compare_exchange_strong(none, i);
                }
            }
        };
        const int nt = std::clamp((int)std::thread::hardware_concurrency() / 2, 1, 8);
        std::vector<std::thread> ts;
        for (int t = 1; t < nt; ++t) ts.emplace_back(make_some);
        make_some();
        for (auto& t : ts) t.join();
        if (bad_pso >= 0) {
            m_status = std::string("PSO ") + psos[bad_pso.load()].entry + " failed";
            spdlog::error("[Yoidgen] {}", m_status);
            return false;
        }
        g->n_dxc = n_dxc.load();
        g->n_fxc = n_fxc.load();
        g->n_dxc_back = n_back.load();
        {
            std::string note;
            {
                std::scoped_lock _{dx.mtx};
                note = dx.note;
            }
            const int dst = dx.state.load();
            m_compiler_status = "pipelines: " + std::to_string(g->n_dxc) + " from DXC, " + std::to_string(g->n_fxc) + " from FXC" +
                                (g->n_dxc_back > 0 ? " (" + std::to_string(g->n_dxc_back) + " DXC ones refused by the driver)" : std::string("")) +
                                "; " + (dst == 2 ? note + ", " + std::to_string(dx.ok) + " compiled" : dst == 3 ? "no DXC: " + note : std::string("DXC still compiling")) +
                                "; Shader Model 6.6 " + (sm66 ? "yes" : "NO") + ", 64-bit atomics: typed " + (a64_typed ? "yes" : "no") + ", heap " + (a64_heap ? "yes" : "no");
            spdlog::info("[Yoidgen] {}", m_compiler_status);
        }
    }

    // late latching buffers + timestamps
    {
        auto buffer = [&](D3D12_HEAP_TYPE type, UINT64 size, bool uav, D3D12_RESOURCE_STATES st, ID3D12Resource*& r) {
            D3D12_HEAP_PROPERTIES hp{};
            hp.Type = type;
            D3D12_RESOURCE_DESC bd{};
            bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            bd.Width = size;
            bd.Height = 1;
            bd.DepthOrArraySize = 1;
            bd.MipLevels = 1;
            bd.SampleDesc.Count = 1;
            bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            bd.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
            return SUCCEEDED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, st, nullptr, IID_PPV_ARGS(&r)));
        };
        D3D12_QUERY_HEAP_DESC qd{};
        qd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qd.Count = Gpu::kSlots * 2;   // per slot: mouse latch, end of the frame's work
        const bool ok = buffer(D3D12_HEAP_TYPE_UPLOAD, 256, false, D3D12_RESOURCE_STATE_GENERIC_READ, g->mouse_buf) &&
                        buffer(D3D12_HEAP_TYPE_UPLOAD, Gpu::kSlots * Gpu::kLatchParams, false, D3D12_RESOURCE_STATE_GENERIC_READ, g->lp_buf) &&
                        buffer(D3D12_HEAP_TYPE_DEFAULT, 16 * 16, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, g->latch) &&
                        buffer(D3D12_HEAP_TYPE_READBACK, Gpu::kSlots * 16, false, D3D12_RESOURCE_STATE_COPY_DEST, g->ts_rb) &&
                        SUCCEEDED(d->CreateQueryHeap(&qd, IID_PPV_ARGS(&g->qheap)));
        void* p = nullptr;
        if (!ok || FAILED(g->mouse_buf->Map(0, nullptr, &p))) { m_status = "late-latch buffers failed"; return false; }
        g->mouse_ptr = (volatile int32_t*)p;
        memset(p, 0, 256);
        if (FAILED(g->lp_buf->Map(0, nullptr, &p))) { m_status = "late-latch buffers failed"; return false; }
        g->lp_ptr = (uint8_t*)p;
        if (FAILED(g->ts_rb->Map(0, nullptr, &p))) { m_status = "timestamp readback failed"; return false; }
        g->ts_ptr = (uint64_t*)p;
        // per-pass timing (optional: without it the panel just shows nothing)
        D3D12_QUERY_HEAP_DESC pd{};
        pd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        pd.Count = Gpu::kSlots * Gpu::kStamps;
        if (SUCCEEDED(d->CreateQueryHeap(&pd, IID_PPV_ARGS(&g->pq))) &&
            buffer(D3D12_HEAP_TYPE_READBACK, Gpu::kSlots * Gpu::kStamps * 8, false, D3D12_RESOURCE_STATE_COPY_DEST, g->pq_rb) &&
            SUCCEEDED(g->pq_rb->Map(0, nullptr, &p))) {
            g->pq_ptr = (uint64_t*)p;
        }
        // GPU spin (optional: without it real frames are presented normally)
        {
            D3D12_QUERY_HEAP_DESC sd{};
            sd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
            sd.Count = 8;
            bool sok = SUCCEEDED(d->CreateQueryHeap(&sd, IID_PPV_ARGS(&g->spin_qh))) &&
                       buffer(D3D12_HEAP_TYPE_READBACK, 8 * 8, false, D3D12_RESOURCE_STATE_COPY_DEST, g->spin_rb) &&
                       SUCCEEDED(g->spin_rb->Map(0, nullptr, &p));
            if (sok) g->spin_ptr = (uint64_t*)p;
            for (auto& a : g->spin_alloc) sok = sok && SUCCEEDED(d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)));
            sok = sok && SUCCEEDED(d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g->spin_alloc[0], nullptr, IID_PPV_ARGS(&g->spin_cl)));
            if (sok) g->spin_cl->Close();
            else if (g->spin_cl) { g->spin_cl->Release(); g->spin_cl = nullptr; }
            if (FAILED(g->queue->GetTimestampFrequency(&g->spin_freq))) g->spin_freq = 0;
        }
        yoidgen_sl::set_mouse_mirror(g->mouse_ptr);
    }

    m_gpu = std::move(g);
    m_nn_reload = true;   // the model's buffers went with the old GPU objects
    m_judge_reload = true;
    spdlog::info("[Yoidgen] GPU objects ready in {:.0f} ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_init).count());
    return true;
}

// ------------------------------------------------------------------------------------------------ present

namespace {
double now_s() {
    static LARGE_INTEGER f{};
    if (f.QuadPart == 0) QueryPerformanceFrequency(&f);
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return double(c.QuadPart) / double(f.QuadPart);
}
// Camera-only screen motion this frame at the screen centre (output px), the larger of a far surface's and one ~2 m away.
double camera_motion_px(const float c2p[16], double w, double h) {
    double best = 0.0;
    for (const float d : {1e-5f, 0.05f}) {
        const float c[4]{0.f, 0.f, d, 1.f};
        float o[4]{};
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i) o[j] += c[i] * c2p[i * 4 + j];
        if (o[3] <= 1e-6f) continue;
        const double dx = o[0] / o[3] * 0.5 * w, dy = o[1] / o[3] * 0.5 * h;
        best = std::max(best, std::sqrt(dx * dx + dy * dy));
    }
    return best;
}
// A camera cut: the game's reset flag, or a camera jump no real turn produces (over a third of the screen in one frame).
bool is_cut(const yoidgen_sl::FrameInputs& in) {
    return in.reset || camera_motion_px(in.clip_to_prev_clip, 1.0, 1.0) > 0.33;
}
// High-resolution waitable timer for the bulk of the wait, then spin (Windows Sleep is ~1 ms granular at best).
void wait_until(double t) {
    static HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    for (;;) {
        const double left = t - now_s();
        if (left <= 0.0) return;
        if (left > 0.0012 && timer) {
            LARGE_INTEGER due;
            due.QuadPart = -(LONGLONG)((left - 0.001) * 1e7);   // relative, 100 ns units
            if (SetWaitableTimerEx(timer, &due, 0, nullptr, nullptr, nullptr, 0)) WaitForSingleObject(timer, 100);
            continue;
        }
        YieldProcessor();
    }
}
}

namespace {
void mul4(const float a[16], const float b[16], float o[16]) {
    float r[16];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            float acc = 0;
            for (int k = 0; k < 4; ++k) acc += a[i * 4 + k] * b[k * 4 + j];
            r[i * 4 + j] = acc;
        }
    memcpy(o, r, sizeof(r));
}
}

// Middle ground (late warp on, mouse-driven generated frames off): each late-warped real frame keeps its mouse sample and
// the running totals; a generated frame k/N later shows that same turn plus k/N of the turn the last real-frame
// interval brought (the motion continued from the late-warped view, no new input).
void YoidgenWarp::mid_store(const yoidgen_sl::MouseFrame& mf, bool ok) {
    if (!ok) { m_mid_ok = m_mid_prev_ok = false; return; }
    m_mid_prev_ok = m_mid_ok;
    m_mid_prev_total[0] = m_mid_total[0];
    m_mid_prev_total[1] = m_mid_total[1];
    m_mid_mf = mf;
    m_mid_total[0] = mf.base_x + mf.dx;
    m_mid_total[1] = mf.base_y + mf.dy;
    m_mid_ok = true;
}
bool YoidgenWarp::mid_matrix(const yoidgen_sl::FrameInputs& in, float fwd, float out[16]) {
    if (!m_mid_ok) return false;
    auto mf = m_mid_mf;
    if (m_mid_prev_ok) {
        mf.dx += fwd * (m_mid_total[0] - m_mid_prev_total[0]);
        mf.dy += fwd * (m_mid_total[1] - m_mid_prev_total[1]);
    }
    return mouse_matrix(in, mf, fwd * camera_trust(in), out, nullptr);
}

// Matched input age (late warp off, mouse-driven generated frames): generated frame k/N after a real frame takes the
// mouse total at that real frame's input sample + k/N of the interval between the real frames' input samples, from
// the input hook's timestamped history. Every frame shown is then equally old and the samples evenly spaced.
void YoidgenWarp::note_input_time(double t) {
    if (t <= 0.0) return;
    if (m_in_last > 0.0) {
        const double d = t - m_in_last;
        if (d > 0.002 && d < 0.1) m_in_interval = m_in_interval <= 0.0 ? d : m_in_interval * 0.9 + d * 0.1;
    }
    m_in_last = t;
}
bool YoidgenWarp::matched_matrix(const yoidgen_sl::FrameInputs& in, float fwd, float out[16]) {
    if (in.input_time <= 0.0 || m_in_interval <= 0.0) return false;
    auto mf = yoidgen_sl::mouse_frame(in.frame);
    if (!mf.ok) return false;
    // the turn since the real frame's input sample, both ends from the same timestamped history (mouse_frame's base is
    // anchored to the camera's yaw fit: lagging and noisy in third person - an offset the real frame doesn't have)
    int64_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    yoidgen_sl::mouse_total_at(in.input_time, x0, y0);
    double t1 = in.input_time + double(fwd) * m_in_interval;   // matched: the same input age as the real frames
    if (m_gen_newer_on && m_gen_newer_ms > 0.f) {   // test: newer than matched, short of the next real frame's input time (and of now)
        const double room = (std::max)(0.0, (std::min)(in.input_time + m_in_interval - 0.0005, yoidgen_sl::now_seconds()) - t1);
        const double add = (std::min)(double(m_gen_newer_ms) * 0.001, room);
        m_gen_newer_used_ms = add * 1000.0;
        m_gen_newer_room_ms = room * 1000.0;
        t1 += add;
    } else {
        m_gen_newer_used_ms = 0.0;
    }
    yoidgen_sl::mouse_total_at(t1, x1, y1);
    m_matched_off[0] = double(x0) - mf.base_x;
    m_matched_off[1] = double(y0) - mf.base_y;
    mf.dx = double(x1 - x0);
    mf.dy = double(y1 - y0);
    return mouse_matrix(in, mf, fwd * camera_trust(in), out, nullptr);
}

// Camera warp from the newest mouse input (Reflex 2 style), for the frame described by `in`:
//   - the game's own per-frame camera motion (clip -> prev clip) is split into an orbit rotation about the
//     pivot near the character and the pivot's own movement (the character walking),
//   - the rotation is replaced by the mouse turn since the game sampled input (calibrated counts -> degrees),
//   - the pivot movement is continued by `alpha` frames (0 for the game's own frame, k/N for generated ones).
// All matrices row-vector (v * M), row-major, as Streamline's.
bool YoidgenWarp::mouse_matrix(const yoidgen_sl::FrameInputs& in, const yoidgen_sl::MouseFrame& mf, float alpha, float out[16], LatchParams* lp) {
    m_last_mf = mf;
    if (!mf.ok) return false;
    const double k_yaw = mf.k_yaw, k_pitch = mf.k_pitch;
    const double dx = mf.dx, dy = mf.dy;
    m_k_yaw = k_yaw;
    m_k_pitch = k_pitch;

    float V[16], Vi[16], X[16], Y[16];
    memcpy(V, in.view_to_clip, sizeof(V));
    if (!invert4(V, Vi)) return false;
    // current view -> previous view, and its inverse: current view -> next view (constant motion)
    float c2p_same[16];
    same_view_c2p(in, c2p_same);   // (a change of the overscan view between the two frames is not camera motion)
    mul4(V, c2p_same, X);
    mul4(X, Vi, X);
    if (!invert4(X, Y)) return false;

    // pivot in view coordinates (x right, y up, z = -forward)
    double piv[3]{0, 0, 0};
    if (m_use_pivot && m_pivot_manual) {
        piv[0] = m_pivot[1];
        piv[1] = m_pivot[2];
        piv[2] = -m_pivot[0];
    } else if (m_use_pivot && mf.pivot_ok && mf.pivot_d > 0.0 && mf.pivot_d < 10.0) {
        piv[0] = mf.pivot_s;
        piv[1] = mf.pivot_h;
        piv[2] = -mf.pivot_d;
    }
    // pivot movement per frame: w = (p - ty) Q^T - p
    double Q[3][3], ty[3], w[3];
    for (int i = 0; i < 3; ++i) {
        ty[i] = Y[12 + i];
        for (int j = 0; j < 3; ++j) Q[i][j] = Y[i * 4 + j];
    }
    for (int j = 0; j < 3; ++j) {
        double acc = 0;
        for (int i = 0; i < 3; ++i) acc += (piv[i] - ty[i]) * Q[j][i];
        w[j] = acc - piv[j];
    }

    if (lp != nullptr) {
        // everything except the mouse turn itself, which the GPU adds from the newest input (latch_cs)
        memset(lp, 0, sizeof(*lp));
        memcpy(lp->V, V, sizeof(V));
        memcpy(lp->Vi, Vi, sizeof(Vi));
        for (int i = 0; i < 3; ++i) {
            lp->piv[i] = (float)piv[i];
            lp->q[i] = (float)(piv[i] + alpha * w[i]);
        }
        const float* bs[3]{in.cam_right, in.cam_up, in.cam_fwd};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) lp->B[i * 3 + j] = i == 2 ? -bs[i][j] : bs[i][j];
        lp->k_yaw = (float)k_yaw;
        lp->k_pitch = (float)k_pitch;
        // counts the game consumed for this frame: the GPU turns by (newest total - these)
        const double fx = std::floor(mf.base_x), fy = std::floor(mf.base_y);
        lp->base_x = (int32_t)(int64_t)fx;
        lp->base_y = (int32_t)(int64_t)fy;
        lp->base_fx = (float)(mf.base_x - fx);
        lp->base_fy = (float)(mf.base_y - fy);
    }

    // mouse turn: yaw about world up (expressed in view coordinates via the camera basis), pitch about view x
    const double deg = 3.14159265358979 / 180.0;
    // never turn further than the overscan margin covers: the wide source spans +-os of the shown view's NDC
    double cap_yaw = 0, cap_pitch = 0;
    {
        const double os = frame_os(in);
        if (os > 1.0 && in.view_to_clip[0] > 0 && in.view_to_clip[5] > 0) {
            cap_yaw = std::atan((os - 1.0) / (in.view_to_clip[0] * os));
            cap_pitch = std::atan((os - 1.0) / (in.view_to_clip[5] * os));
        }
    }
    double yaw = k_yaw * dx * deg, pitch = k_pitch * dy * deg;
    if (mf.pitch_lim > 0.0) {   // the game's view range: never show an angle the game cannot reach (port_cam_ctx_edit.py)
        const double cur = mf.pitch_deg, d = pitch / deg;
        pitch = (std::clamp(cur + d, (std::min)(mf.pitch_lo, cur), (std::max)(mf.pitch_hi, cur)) - cur) * deg;
    }
    if (mf.yaw_lim) {   // ladders etc.: a yaw range around the player's facing
        double cur = mf.yaw_deg - mf.body_yaw;
        while (cur > 180.0) cur -= 360.0;
        while (cur < -180.0) cur += 360.0;
        const double d = yaw / deg;
        yaw = (std::clamp(cur + d, (std::min)(mf.yaw_lo, cur), (std::max)(mf.yaw_hi, cur)) - cur) * deg;
    }
    // reach cap (plan step 6): past m_reach_cap_px of turn in output px, only m_reach_keep of the rest
    double px_yaw = 0, px_pitch = 0;
    {
        const double os = (std::max)((double)frame_os(in), 1.0);
        const double W = m_bb_w > 0 ? m_bb_w : 3840.0, H = m_bb_h > 0 ? m_bb_h : 2160.0;
        px_yaw = in.view_to_clip[0] * os * W * 0.5;
        px_pitch = in.view_to_clip[5] * os * H * 0.5;
        if (m_reach_cap_px > 0.f && px_yaw > 0 && px_pitch > 0) {
            const double r = std::hypot(std::tan(std::abs(yaw)) * px_yaw, std::tan(std::abs(pitch)) * px_pitch);
            if (r > m_reach_cap_px) {
                const double s = (m_reach_cap_px + m_reach_keep * (r - m_reach_cap_px)) / r;
                yaw = std::atan(std::tan(yaw) * s);
                pitch = std::atan(std::tan(pitch) * s);
            }
        }
    }
    cap_yaw *= double((std::max)(m_cap_reach, 0.1f));
    cap_pitch *= double((std::max)(m_cap_reach, 0.1f));
    ++m_cap_calls;
    if (m_cap_vector && cap_yaw > 0 && cap_pitch > 0) {
        // (2026-11-27) scale the whole turn: clamping each axis alone changed its direction (sideways steps in circles)
        const double r = std::hypot(yaw / cap_yaw, pitch / cap_pitch);
        if (r > 1.0) { yaw /= r; pitch /= r; ++m_cap_hits; }
    } else {
        if (cap_yaw > 0 && std::abs(yaw) > cap_yaw) ++m_cap_hits;
        if (cap_yaw > 0) yaw = std::clamp(yaw, -cap_yaw, cap_yaw);
        if (cap_pitch > 0) pitch = std::clamp(pitch, -cap_pitch, cap_pitch);
    }
    if (lp != nullptr) {
        lp->cap_yaw = (float)cap_yaw;
        lp->cap_yaw_neg = 0.f;   // (unused since the off-axis margin went)
        lp->cap_pitch = (float)cap_pitch;
        lp->reach_cap = m_reach_cap_px > 0.f ? m_reach_cap_px : 0.f;
        lp->reach_keep = m_reach_keep;
        lp->px_yaw = (float)px_yaw;
        lp->px_pitch = (float)px_pitch;
    }
    const double b[3][3]{{in.cam_right[0], in.cam_right[1], in.cam_right[2]},
                         {in.cam_up[0], in.cam_up[1], in.cam_up[2]},
                         {-in.cam_fwd[0], -in.cam_fwd[1], -in.cam_fwd[2]}};
    const double cy = std::cos(yaw), sy = std::sin(yaw);
    const double Ry[3][3]{{cy, 0, sy}, {0, 1, 0}, {-sy, 0, cy}};   // world: atan2(fwd.x, fwd.z) grows by yaw
    double Qy[3][3];   // B^T Ry B: Qy[i][j] = b_i . (Ry b_j)
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double rb[3];
            for (int r = 0; r < 3; ++r) rb[r] = Ry[r][0] * b[j][0] + Ry[r][1] * b[j][1] + Ry[r][2] * b[j][2];
            Qy[i][j] = b[i][0] * rb[0] + b[i][1] * rb[1] + b[i][2] * rb[2];
        }
    const double cp = std::cos(pitch), sp = std::sin(pitch);
    const double Qp[3][3]{{1, 0, 0}, {0, cp, -sp}, {0, sp, cp}};   // tilts forward (-z) towards up (+y)
    double Qc[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) Qc[i][j] = Qy[i][0] * Qp[0][j] + Qy[i][1] * Qp[1][j] + Qy[i][2] * Qp[2][j];

    // v' = (v - p - alpha w) Qc + p
    float T[16]{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) T[i * 4 + j] = (float)Qc[i][j];
    double q[3];
    for (int i = 0; i < 3; ++i) q[i] = piv[i] + alpha * w[i];
    for (int j = 0; j < 3; ++j) T[12 + j] = (float)(piv[j] - (q[0] * Qc[0][j] + q[1] * Qc[1][j] + q[2] * Qc[2][j]));
    T[15] = 1.f;

    mul4(Vi, T, out);
    mul4(out, V, out);
    m_last_mouse_deg[0] = yaw / deg;
    m_last_mouse_deg[1] = pitch / deg;
    return true;
}

// One pass over the GPU work for a frame shown on the current back buffer.
//   real:     the game's own frame: copy it (game_copy), update the background history, keep the HUD-less copy
//   write_bb: compose our result and copy it to the back buffer (a generated frame, or the warp tests)
//   warp:     0 none, 1 to the previous camera (test), 2 forward by `forward` frames
bool YoidgenWarp::submit(const yoidgen_sl::FrameInputs& in, bool real, bool write_bb, int warp, float forward, bool dump, const float* mat,
                         const LatchParams* lp, ID3D12Resource* src_bb, ID3D12Resource* dst_bb) {
    // src_bb/dst_bb (present thread): the game's frame is read from src_bb (a proxy back buffer) and the result
    // goes to dst_bb (the swapchain's buffer); otherwise both are the swapchain's current back buffer.
    // dst_bb alone (generated frame on the present thread): the result goes to dst_bb.
    const bool split = dst_bb != nullptr && src_bb != nullptr;
    if (split && !real) return false;
    auto& g = *m_gpu;
    if (m_vram_req.exchange(false)) {   // "Measure VRAM now": what DXGI reports for the process, and what we hold
        std::string r;
        char line[256];
        {
            using Fn = HRESULT(WINAPI*)(REFIID, void**);
            const HMODULE dx = GetModuleHandleW(L"dxgi.dll");
            const Fn mk = dx != nullptr ? (Fn)GetProcAddress(dx, "CreateDXGIFactory1") : nullptr;
            IDXGIFactory4* f = nullptr;
            IDXGIAdapter1* a = nullptr;
            IDXGIAdapter3* a3 = nullptr;
            DXGI_QUERY_VIDEO_MEMORY_INFO vi{};
            if (mk != nullptr && SUCCEEDED(mk(IID_PPV_ARGS(&f))) && f != nullptr && SUCCEEDED(f->EnumAdapterByLuid(g.device->GetAdapterLuid(), IID_PPV_ARGS(&a))) &&
                a != nullptr && SUCCEEDED(a->QueryInterface(IID_PPV_ARGS(&a3))) && a3 != nullptr &&
                SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vi))) {
                snprintf(line, sizeof(line), "process video memory (DXGI): %.0f MB in use, budget %.0f MB\n", double(vi.CurrentUsage) / 1048576.0, double(vi.Budget) / 1048576.0);
            } else {
                snprintf(line, sizeof(line), "process video memory: could not be read\n");
            }
            r += line;
            if (a3) a3->Release();
            if (a) a->Release();
            if (f) f->Release();
        }
        double total = 0.0, sys = 0.0;
        auto add_desc = [&](const char* name, const D3D12_RESOURCE_DESC& d, int n, bool vram) {
            const auto ai = g.device->GetResourceAllocationInfo(0, 1, &d);
            const double mb = double(ai.SizeInBytes) * n / 1048576.0;
            (vram ? total : sys) += mb;
            if (mb < 0.5) return;   // (small ones are only in the sums)
            snprintf(line, sizeof(line), "  %-32s %d x %5llu x %-5u format %3d  %7.1f MB%s\n", name, n, (unsigned long long)d.Width, d.Height, (int)d.Format, mb, vram ? "" : "  (system memory)");
            r += line;
        };
        auto add = [&](const char* name, ID3D12Resource* res) {
            if (res == nullptr) return;
            D3D12_HEAP_PROPERTIES hp{};
            D3D12_HEAP_FLAGS hf{};
            const bool vram = FAILED(res->GetHeapProperties(&hp, &hf)) || hp.Type == D3D12_HEAP_TYPE_DEFAULT;
            add_desc(name, res->GetDesc(), 1, vram);
        };
        add("out (our result)", g.out); add("game_copy (game's final frame)", g.game_copy); add("prev_hud", g.prev_hud); add("gt_target (truth test)", g.gt_target);
        add("key", g.key); add("index", g.index_tex); add("key2", g.key2); add("index2", g.index2);
        add("warped", g.warped); add("history colour 0", g.hist_c[0]); add("history colour 1", g.hist_c[1]);
        add("history depth 0", g.hist_d[0]); add("history depth 1", g.hist_d[1]);
        add("sel", g.sel); add("lock", g.lock); add("fgsel", g.fgsel); add("mvprev", g.mvprev); add("heal", g.heal_tex); add("thumb", g.thumb);
        add("learned heal activations", g.nn_act); add("learned heal weights", g.nn_w); add("learned heal upload", g.nn_up);
        add("judge activations", g.jn_act); add("judge weights", g.jn_w); add("judge upload", g.jn_up);
        add("relight / tile lists", g.rl_buf); add("indirect arguments", g.ind_buf);
        add("latch", g.latch); add("mouse", g.mouse_buf); add("latch params", g.lp_buf); add("readback: timestamps", g.ts_rb); add("readback: pass times", g.pq_rb); add("readback: spin", g.spin_rb);
        static const char* const kIn[6] = {"hudless", "ui", "depth", "motion", "albedo", "specular albedo"};
        for (int sn = 0; sn < Gpu::kSnaps; ++sn) {
            for (int i = 0; i < 6; ++i) {
                char nm[64];
                snprintf(nm, sizeof(nm), "snapshot %d: %s", sn, kIn[i]);
                add(nm, g.snap[sn][i]);
            }
        }
        {
            uint32_t pc = 0, ph = 0, pf = 0;
            uint64_t pw = 0;
            yoidgen_present::proxy_info(pc, pw, ph, pf);
            if (pc > 0 && pw > 0 && ph > 0) {
                D3D12_RESOURCE_DESC d{};
                d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
                d.Width = pw;
                d.Height = ph;
                d.DepthOrArraySize = 1;
                d.MipLevels = 1;
                d.Format = (DXGI_FORMAT)pf;
                d.SampleDesc.Count = 1;
                add_desc("present thread: proxy back buffers", d, (int)pc, true);
            }
        }
        snprintf(line, sizeof(line), "Yoidgen's resources: %.0f MB of video memory (+ %.0f MB system memory); small ones are not listed\n", total, sys);
        r += line;
        spdlog::info("[Yoidgen] VRAM\n{}", r);
        std::scoped_lock _{m_vram_mx};
        m_vram_report = std::move(r);
    }
    auto& hook = g_framework->get_d3d12_hook();
    auto sc = hook->get_swap_chain();
    if (sc == nullptr) { m_status = "no swapchain"; return false; }

    ID3D12Resource* bb = nullptr;
    if (split) {
        bb = src_bb;
        bb->AddRef();
    } else if (dst_bb != nullptr) {
        bb = dst_bb;
        bb->AddRef();
    } else if (FAILED(sc->GetBuffer(sc->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&bb))) || bb == nullptr) {
        m_status = "GetBuffer failed";
        return false;
    }
    const auto bbd = bb->GetDesc();
    const auto hud_d = in.hudless->GetDesc();
    if (hud_d.Width != bbd.Width || hud_d.Height != bbd.Height) {
        m_status = "HUD-less colour size differs from the back buffer";
        bb->Release();
        return false;
    }

    // (re)create our textures when the back buffer changes
    if (g.out == nullptr || g.width != bbd.Width || g.height != bbd.Height || g.format != bbd.Format) {
        if (!real) { bb->Release(); return false; }
        g.release_targets();
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        auto make_tex = [&](DXGI_FORMAT f, bool uav, D3D12_RESOURCE_STATES st, ID3D12Resource*& r) {
            D3D12_RESOURCE_DESC td{};
            td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            td.Width = bbd.Width;
            td.Height = bbd.Height;
            td.DepthOrArraySize = 1;
            td.MipLevels = 1;
            td.Format = f;
            td.SampleDesc.Count = 1;
            td.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
            return SUCCEEDED(g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, st, nullptr, IID_PPV_ARGS(&r)));
        };
        auto make_tex2 = [&](DXGI_FORMAT f, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st, ID3D12Resource*& r) {
            D3D12_RESOURCE_DESC td{};
            td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            td.Width = bbd.Width;
            td.Height = bbd.Height;
            td.DepthOrArraySize = 1;
            td.MipLevels = 1;
            td.Format = f;
            td.SampleDesc.Count = 1;
            td.Flags = fl;
            return SUCCEEDED(g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, st, nullptr, IID_PPV_ARGS(&r)));
        };
        const D3D12_RESOURCE_FLAGS map_flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        const bool ok = make_tex(srv_format(bbd.Format), true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, g.out) &&
                        make_tex(bbd.Format, false, D3D12_RESOURCE_STATE_COPY_DEST, g.game_copy) &&
                        (!g.prev_wanted || make_tex(hud_d.Format, false, D3D12_RESOURCE_STATE_COPY_DEST, g.prev_hud)) &&
                        make_tex2(DXGI_FORMAT_R32_UINT, map_flags, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, g.key) &&
                        make_tex2(DXGI_FORMAT_R32_UINT, map_flags, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, g.index_tex) &&
                        make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, g.warped) &&
                        make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, g.hist_c[0]) &&
                        make_tex(DXGI_FORMAT_R16G16B16A16_FLOAT, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, g.hist_c[1]) &&
                        make_tex(DXGI_FORMAT_R32_FLOAT, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, g.hist_d[0]) &&
                        make_tex(DXGI_FORMAT_R32_FLOAT, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, g.hist_d[1]) &&
                        make_tex(DXGI_FORMAT_R32_UINT, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, g.key2) &&
                        make_tex(DXGI_FORMAT_R32_UINT, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, g.index2) &&
                        make_tex(DXGI_FORMAT_R32_UINT, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, g.sel) &&
                        (!g.prev_wanted || make_tex(DXGI_FORMAT_R16_FLOAT, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, g.lock));
        if (ok) {   // optional: without it the scatter asks strong_tap itself
            if (!make_tex(DXGI_FORMAT_R8_UINT, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, g.taps)) g.taps = nullptr;
            g.taps_valid = false;
        }
        if (ok) {
            D3D12_RESOURCE_DESC td{};
            td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            // seam-heal atlas (heal_cs): final gain | rim readings | far weight | pyramid levels 1-6, in 4x4 blocks
            const UINT64 qw = (bbd.Width + 3) / 4;
            td.Width = 3 * qw + (qw + 1) / 2;
            td.Height = (bbd.Height + 3) / 4 + 8;
            td.DepthOrArraySize = 1;
            td.MipLevels = 1;
            td.Format = DXGI_FORMAT_R16G16_FLOAT;
            td.SampleDesc.Count = 1;
            td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g.heal_tex));
        }
        if (ok) {
            D3D12_RESOURCE_DESC td{};
            td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            td.Width = bbd.Width;          // two half-resolution images side by side
            td.Height = bbd.Height / 2;
            td.DepthOrArraySize = 1;
            td.MipLevels = 1;
            td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g.thumb));
        }
        if (!ok || bbd.Width * bbd.Height >= (1u << 24)) {
            m_status = "could not create working textures";
            g.release_targets();
            bb->Release();
            return false;
        }
        g.width = bbd.Width;
        g.height = bbd.Height;
        g.format = bbd.Format;
    }

    // (no upkeep while nothing can use the history: no generated frames, no late warp, no warp test, no dump, no history view)
    const bool history_wanted = m_history && (m_fg || m_late_warp || m_warp != 0 || m_gt_dump || m_view == 9 || m_view == 11);
    if (real && history_wanted) {
        g.hist_cur = 1 - g.hist_cur;   // write the other buffer; generated frames then read the one written here
    }

    // frame slot
    const int s = g.slot;
    g.slot = (g.slot + 1) % Gpu::kSlots;
    if (g.fence->GetCompletedValue() < g.fence_values[s]) {
        g.fence->SetEventOnCompletion(g.fence_values[s], g.fence_event);
        WaitForSingleObject(g.fence_event, 1000);
    }
    // this slot's per-pass timestamps are ready (not taken while REFramework's menu is open: generated frames stop
    // and real frames take a different path then, so the averages keep their gameplay values for reading)
    if (g.pq_ptr != nullptr && g.pq_n[s] > 1 && !g_framework->is_drawing_ui()) {
        UINT64 freq = 0;
        if (SUCCEEDED(g.queue->GetTimestampFrequency(&freq)) && freq > 0) {
            const uint64_t* t = g.pq_ptr + size_t(s) * Gpu::kStamps;
            const std::string pre = g.pq_real[s] ? "real  " : (g.pq_early[s] ? "early " : "gen   ");
            const double tnow = yoidgen_sl::now_seconds();
            const bool rec = m_pass_rec_until > 0.0 && tnow >= m_pass_rec_from && tnow <= m_pass_rec_until;
            double total = 0;
            for (int i = 1; i < g.pq_n[s]; ++i) {
                const double ms = double((int64_t)(t[i] - t[i - 1])) * 1000.0 / double(freq);
                if (ms < 0.0 || ms > 100.0) continue;
                total += ms;
                auto& v = m_pass_ms[pre + g.pq_name[s][i]];
                v = v == 0.0 ? ms : v * 0.95 + ms * 0.05;
                if (rec) m_pass_rec[pre + g.pq_name[s][i]].push_back(float(ms));
            }
            auto& v = m_pass_ms[pre + "99 total"];
            v = v == 0.0 ? total : v * 0.95 + total * 0.05;
            if (rec) m_pass_rec[pre + "99 total"].push_back(float(total));
            if (rec && m_pass_rec_status.rfind("starts", 0) == 0) m_pass_rec_status = "recording";
            if (m_pass_rec_until > 0.0 && tnow > m_pass_rec_until) {
                char note[512];
                snprintf(note, sizeof(note), "resample %08X fill %08X | tile skip %d, history tiles %d, measure half %d, driver clears %d, heal walk %d, band gate %d, heal sparse %d, edge march %d, smooth plain %d, speck pass %d, lean %d, hist branch %d, compiler dxc %d fxc %d mode %d, tap bits %d",
                         m_rec_resample, m_rec_fill, int(m_tile_skip), int(m_hist_tiles), int(m_measure_half), int(m_native_clear), int(m_heal_walk), int(m_band_gate), int(m_heal_sparse), int(m_edge_march), int(m_smooth_plain), int(m_speck_pass), int(m_resolve_lean), m_hist_branch_used, m_gpu ? m_gpu->n_dxc : 0, m_gpu ? m_gpu->n_fxc : 0, m_compiler, m_tap_bits_used);
                m_pass_rec_status = write_pass_times(m_pass_rec, m_pass_rec_until - m_pass_rec_from, note);
                m_pass_rec.clear();
                m_pass_rec_until = 0.0;
            }
        }
    }
    g.pq_n[s] = 0;
    // this slot's previous timestamp is ready: when did the GPU read the mouse, relative to the game's input sample?
    if (g.slot_has_end[s]) {
        // a real frame's work finished at t: how long after it was handed to Present does it reach the screen?
        g.slot_has_end[s] = false;
        UINT64 freq = 0, gpu0 = 0, cpu0 = 0;
        LARGE_INTEGER qf;
        QueryPerformanceFrequency(&qf);
        if (SUCCEEDED(g.queue->GetTimestampFrequency(&freq)) && SUCCEEDED(g.queue->GetClockCalibration(&gpu0, &cpu0)) && freq > 0) {
            const double t = double(cpu0) / double(qf.QuadPart) + (double((int64_t)(g.ts_ptr[s * 2 + 1] - gpu0)) / double(freq));
            const double lag = t - g.slot_call_time[s];
            if (g.slot_has_ts[s]) {   // latency readout: mouse read on the GPU -> this frame shown (generated frames wait for their slot)
                const double tl = double(cpu0) / double(qf.QuadPart) + (double((int64_t)(g.ts_ptr[s * 2] - gpu0)) / double(freq));
                const double shown = (std::max)(t, g.slot_call_time[s] + (g.slot_real[s] ? 0.0 : gen_lead_s()));
                const double cam = (shown - tl) * 1000.0;
                lat_event(tl, shown);   // readout M
                if (cam > 0.0 && cam < 100.0) {
                    double& v = g.slot_real[s] ? m_lat_cam_real_ms : m_lat_cam_gen_ms;
                    v = v <= 0.0 ? cam : v * 0.9 + cam * 0.1;
                    (g.slot_real[s] ? m_lat_cam_real_t : m_lat_cam_gen_t) = now_s();
                }
            }
            if (lag > -0.002 && lag < 0.1) {
                if (g.slot_real[s]) {
                    m_real_lag = m_real_lag_n == 0 ? lag : m_real_lag * 0.9 + lag * 0.1;
                    ++m_real_lag_n;
                } else {
                    m_gen_lag = m_gen_lag_n == 0 ? lag : m_gen_lag * 0.9 + lag * 0.1;
                    if (lag > m_gen_lag_max) m_gen_lag_max = lag;
                    ++m_gen_lag_n;
                }
            }
        }
    }
    if (g.slot_has_ts[s]) {
        g.slot_has_ts[s] = false;
        UINT64 freq = 0, gpu0 = 0, cpu0 = 0;
        LARGE_INTEGER qf;
        QueryPerformanceFrequency(&qf);
        if (SUCCEEDED(g.queue->GetTimestampFrequency(&freq)) && SUCCEEDED(g.queue->GetClockCalibration(&gpu0, &cpu0)) && freq > 0) {
            const double t = double(cpu0) / double(qf.QuadPart) + (double((int64_t)(g.ts_ptr[s * 2] - gpu0)) / double(freq));
            const double age = (t - g.slot_input_time[s]) * 1000.0;
            if (age > 0.0 && age < 200.0) {
                m_latch_age_ms = m_latch_age_n == 0 ? age : m_latch_age_ms * 0.95 + age * 0.05;
                ++m_latch_age_n;
            }
        }
    }

    auto cpu = g.heap->GetCPUDescriptorHandleForHeapStart();
    auto gpu = g.heap->GetGPUDescriptorHandleForHeapStart();
    cpu.ptr += SIZE_T(s) * Gpu::kDescPerSlot * g.desc_size;
    gpu.ptr += UINT64(s) * Gpu::kDescPerSlot * g.desc_size;
    auto srv = [&](int i, ID3D12Resource* r, DXGI_FORMAT fallback) {
        D3D12_SHADER_RESOURCE_VIEW_DESC v{};
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        v.Texture2D.MipLevels = 1;
        v.Format = r ? srv_format(r->GetDesc().Format) : fallback;
        g.device->CreateShaderResourceView(r, &v, D3D12_CPU_DESCRIPTOR_HANDLE{cpu.ptr + SIZE_T(i) * g.desc_size});
    };
    auto uav = [&](int i, ID3D12Resource* r) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
        u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        u.Format = r->GetDesc().Format;
        g.device->CreateUnorderedAccessView(r, nullptr, &u, D3D12_CPU_DESCRIPTOR_HANDLE{cpu.ptr + SIZE_T(Gpu::kSrv + i) * g.desc_size});
    };
    srv(0, in.hudless, DXGI_FORMAT_R10G10B10A2_UNORM);
    srv(1, in.ui, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
    srv(2, in.depth, DXGI_FORMAT_R32_FLOAT);
    srv(3, in.mv, DXGI_FORMAT_R16G16_FLOAT);
    srv(4, g.game_copy, DXGI_FORMAT_R10G10B10A2_UNORM);
    srv(5, g.prev_hud, DXGI_FORMAT_R10G10B10A2_UNORM);
    auto raw_srv = [&](int i, ID3D12Resource* r, UINT first, UINT count) {
        D3D12_SHADER_RESOURCE_VIEW_DESC v{};
        v.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        v.Format = DXGI_FORMAT_R32_TYPELESS;
        v.Buffer.FirstElement = first;
        v.Buffer.NumElements = count;
        v.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        g.device->CreateShaderResourceView(r, &v, D3D12_CPU_DESCRIPTOR_HANDLE{cpu.ptr + SIZE_T(i) * g.desc_size});
    };
    raw_srv(6, g.mouse_buf, 0, 64);
    raw_srv(7, g.lp_buf, UINT(s) * Gpu::kLatchParams / 4, Gpu::kLatchParams / 4);
    {
        D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
        u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        u.Format = DXGI_FORMAT_UNKNOWN;
        u.Buffer.NumElements = 16;
        u.Buffer.StructureByteStride = 16;
        g.device->CreateUnorderedAccessView(g.latch, nullptr, &u, D3D12_CPU_DESCRIPTOR_HANDLE{cpu.ptr + SIZE_T(Gpu::kSrv + 10) * g.desc_size});
    }
    if (lp != nullptr) {
        LatchParams p = *lp;
        p.os = m_os_override > 0.f ? m_os_override : frame_os(in);
        p.os_c = 0.f;   // (unused since the off-axis margin went)
        memcpy(g.lp_ptr + size_t(s) * Gpu::kLatchParams, &p, sizeof(p));
    }
    {   // latency readout: LatchParams 62 (actions, 0 = no overlay) / 63 (camera), ms; written for every frame
        float ov[2] = {0.f, 0.f};
        if (m_lat_overlay) {
            const double tn = now_s();
            const double act = yoidgen_present::live() && m_pt_age_n > 0 && tn - m_pt_age_t < 1.0 ? m_pt_age_ms : (tn - m_diag_age_t < 1.0 ? m_diag_age_ms : 0.0);
            const double cam_r = tn - m_lat_cam_real_t < 1.0 ? m_lat_cam_real_ms : act;   // no mouse-driven warp on that kind of frame: as old as the game's sample
            const double cam_g = tn - m_lat_cam_gen_t < 1.0 ? m_lat_cam_gen_ms : act;
            const int ng = m_fg ? std::clamp(m_fg_mult, 2, 4) - 1 : 0;
            ov[0] = (float)(std::max)(act, 0.1);
            ov[1] = (float)((cam_r + ng * cam_g) / double(1 + ng));
            if (m_late_warp && !m_mouse_active) ov[1] = -(std::max)(ov[1], 0.1f);   // drawn orange: the late warp did not act on the last real frame
            m_lat_shown[0] = ov[0];
            m_lat_shown[1] = std::abs(ov[1]);
        }
        memcpy(g.lp_ptr + size_t(s) * Gpu::kLatchParams + 62 * 4, ov, sizeof(ov));
        const float mv = m_lat_overlay ? (float)lat_move_ms() : 0.f;   // 39 (free since the off-axis margin went): movement -> shown
        memcpy(g.lp_ptr + size_t(s) * Gpu::kLatchParams + 39 * 4, &mv, sizeof(mv));
    }
    uav(0, g.out);
    uav(1, g.key);
    uav(2, g.index_tex);
    {   // u24: the tap bits, or an empty view
        D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
        u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        u.Format = DXGI_FORMAT_R8_UINT;
        g.device->CreateUnorderedAccessView(g.taps, nullptr, &u, D3D12_CPU_DESCRIPTOR_HANDLE{cpu.ptr + SIZE_T(Gpu::kSrv + 24) * g.desc_size});
    }
    {   // u23: unused since the one-pass scatter went - an empty view (the root signature's range still covers it)
        D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
        u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        u.Format = DXGI_FORMAT_R32G32_UINT;
        g.device->CreateUnorderedAccessView(nullptr, nullptr, &u, D3D12_CPU_DESCRIPTOR_HANDLE{cpu.ptr + SIZE_T(Gpu::kSrv + 23) * g.desc_size});
    }
    uav(3, g.warped);
    const int hb = g.hist_cur, ha = 1 - g.hist_cur;
    uav(4, g.hist_c[ha]);
    uav(5, g.hist_d[ha]);
    uav(6, g.hist_c[hb]);
    uav(7, g.hist_d[hb]);
    uav(8, g.key2);
    uav(9, g.index2);
    if (g.clr_heap != nullptr) {   // the same four maps again, in the CPU-only heap
        ID3D12Resource* const maps[4] = {g.key, g.index_tex, g.key2, g.index2};
        auto ch = g.clr_heap->GetCPUDescriptorHandleForHeapStart();
        for (int i = 0; i < 4; ++i) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
            u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            u.Format = maps[i]->GetDesc().Format;
            g.device->CreateUnorderedAccessView(maps[i], nullptr, &u, D3D12_CPU_DESCRIPTOR_HANDLE{ch.ptr + SIZE_T(i) * g.desc_size});
        }
    }
    if (g.thumb) uav(11, g.thumb);
    {
        // render-res selection texture follows the depth size (changes with the overscan render size)
        const auto ldd = in.depth->GetDesc();
        if (g.fgsel != nullptr && (g.fgsel->GetDesc().Width != ldd.Width || g.fgsel->GetDesc().Height != ldd.Height)) {
            g.fgsel->Release();
            g.fgsel = nullptr;
        }
        if (g.fgsel == nullptr) {
            D3D12_HEAP_PROPERTIES hp{};
            hp.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC td{};
            td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            td.Width = ldd.Width;
            td.Height = ldd.Height;
            td.DepthOrArraySize = 1;
            td.MipLevels = 1;
            td.Format = DXGI_FORMAT_R32_UINT;
            td.SampleDesc.Count = 1;
            td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g.fgsel));
        }
        if (g.mvprev != nullptr && (g.mvprev->GetDesc().Width != ldd.Width || g.mvprev->GetDesc().Height != ldd.Height)) {
            g.mvprev->Release();
            g.mvprev = nullptr;
        }
        if (g.mvprev == nullptr) {
            m_mvprev_frame = 0;
            D3D12_HEAP_PROPERTIES hp{};
            hp.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC td{};
            td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            td.Width = ldd.Width;
            td.Height = ldd.Height;
            td.DepthOrArraySize = 1;
            td.MipLevels = 1;
            td.Format = DXGI_FORMAT_R16G16_FLOAT;
            td.SampleDesc.Count = 1;
            td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&g.mvprev));
        }
        if (g.fgsel == nullptr || g.sel == nullptr || g.heal_tex == nullptr || g.mvprev == nullptr) { bb->Release(); m_status = "could not create the selection textures"; return false; }
        uav(17, g.mvprev);
        uav(12, g.fgsel);
        uav(13, g.sel);
        if (g.lock != nullptr) uav(21, g.lock);
        else {   // no screen lock: an empty view
            D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
            u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            u.Format = DXGI_FORMAT_R16_FLOAT;
            g.device->CreateUnorderedAccessView(nullptr, nullptr, &u, D3D12_CPU_DESCRIPTOR_HANDLE{cpu.ptr + SIZE_T(Gpu::kSrv + 21) * g.desc_size});
        }
        uav(14, g.heal_tex);
    }
    {
        // learned heal buffers: activations sized for this output, weights once loaded (else the activations stand in)
        const auto plan = nn_plan(uint32_t(bbd.Width), bbd.Height);
        const uint32_t nn_floats = g.nn_wanted ? plan.total : 1024u;   // (off: a 4 KB stand-in; 86 MB at 4K otherwise)
        if (g.nn_act == nullptr || g.nn_act_floats != nn_floats) {
            if (g.nn_act != nullptr) { g.nn_act->Release(); g.nn_act = nullptr; }
            D3D12_HEAP_PROPERTIES hp{};
            hp.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC bd{};
            bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            bd.Width = UINT64(nn_floats) * 4;
            bd.Height = 1;
            bd.DepthOrArraySize = 1;
            bd.MipLevels = 1;
            bd.SampleDesc.Count = 1;
            bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            if (nn_floats > 0 && SUCCEEDED(g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                                              nullptr, IID_PPV_ARGS(&g.nn_act)))) {
                g.nn_act_floats = nn_floats;
            }
        }
        auto buf_uav = [&](int i, ID3D12Resource* r, uint32_t n) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
            u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            u.Format = DXGI_FORMAT_UNKNOWN;
            u.Buffer.NumElements = n;
            u.Buffer.StructureByteStride = 4;
            g.device->CreateUnorderedAccessView(r, nullptr, &u, D3D12_CPU_DESCRIPTOR_HANDLE{cpu.ptr + SIZE_T(Gpu::kSrv + i) * g.desc_size});
        };
        auto raw_uav = [&](int i, ID3D12Resource* r, uint32_t n) {   // u16 is a ByteAddressBuffer (float4 weight loads)
            D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
            u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            u.Format = DXGI_FORMAT_R32_TYPELESS;
            u.Buffer.NumElements = n;
            u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            g.device->CreateUnorderedAccessView(r, nullptr, &u, D3D12_CPU_DESCRIPTOR_HANDLE{cpu.ptr + SIZE_T(Gpu::kSrv + i) * g.desc_size});
        };
        if (g.nn_act != nullptr) {
            buf_uav(15, g.nn_act, g.nn_act_floats);
            if (g.nn_w != nullptr) raw_uav(16, g.nn_w, g.nn_w_floats);
            else raw_uav(16, g.nn_act, g.nn_act_floats);
            g.nn_bound = g.nn_w != nullptr;
        }
        // learned judge: the same, in u18 / u19
        const auto jplan = nn_plan(uint32_t(bbd.Width), bbd.Height, g.jn_width, 18, 1, 0);
        const uint32_t jn_floats = g.jn_wanted ? jplan.total : 1024u;   // (off: a stand-in; 48 MB at 4K otherwise)
        if (g.jn_act == nullptr || g.jn_act_floats != jn_floats) {
            if (g.jn_act != nullptr) { g.jn_act->Release(); g.jn_act = nullptr; }
            g.jn_act_floats = 0;
            D3D12_HEAP_PROPERTIES hp{};
            hp.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC bd{};
            bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            bd.Width = UINT64(jn_floats) * 4;
            bd.Height = 1;
            bd.DepthOrArraySize = 1;
            bd.MipLevels = 1;
            bd.SampleDesc.Count = 1;
            bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            if (jn_floats > 0 && SUCCEEDED(g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                                               nullptr, IID_PPV_ARGS(&g.jn_act)))) {
                g.jn_act_floats = jn_floats;
            }
        }
        if (g.jn_act != nullptr) {
            buf_uav(18, g.jn_act, g.jn_act_floats);
            if (g.jn_w != nullptr) raw_uav(19, g.jn_w, g.jn_w_floats);
            else raw_uav(19, g.jn_act, g.jn_act_floats);
            g.jn_bound = g.jn_w != nullptr;
        } else if (g.nn_act != nullptr) {   // never leave the slots empty
            buf_uav(18, g.nn_act, g.nn_act_floats);
            raw_uav(19, g.nn_act, g.nn_act_floats);
            g.jn_bound = false;
        }
        // kept-copy relight and the rise limit's flash test (u20): 64 bytes per 16x16 block
        {
            const uint32_t nb = ((uint32_t(bbd.Width) + 15) / 16) * ((bbd.Height + 15) / 16);
            const uint32_t nt8 = ((uint32_t(bbd.Width) + 7) / 8) * ((bbd.Height + 7) / 8);
            const uint32_t bytes = nb * 64 + 1056 + 8320 + nt8 * 60 + 48;   // ... + resolve gate tiles (output and render-res)   // + exposure histogram and result, + the seam dip's histograms, medians, 8x8 tile marks
            g.rl_args_off = nb * 64 + 1056 + 8320 + nt8 * 44 + 4;   // act_count_addr() + 4
            if (g.rl_buf == nullptr || g.rl_bytes != bytes) {
                if (g.rl_buf != nullptr) { g.rl_buf->Release(); g.rl_buf = nullptr; }
                g.rl_bytes = 0;
                D3D12_HEAP_PROPERTIES hp{};
                hp.Type = D3D12_HEAP_TYPE_DEFAULT;
                D3D12_RESOURCE_DESC bd{};
                bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                bd.Width = bytes;
                bd.Height = 1;
                bd.DepthOrArraySize = 1;
                bd.MipLevels = 1;
                bd.SampleDesc.Count = 1;
                bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                if (bytes > 0 && SUCCEEDED(g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                                                             nullptr, IID_PPV_ARGS(&g.rl_buf)))) {
                    g.rl_bytes = bytes;
                }
            }
            if (g.rl_buf != nullptr) raw_uav(20, g.rl_buf, g.rl_bytes / 4);
            else if (g.nn_act != nullptr) raw_uav(20, g.nn_act, g.nn_act_floats);   // never leave the slot empty (unused then)
            if (g.ind_buf != nullptr) raw_uav(22, g.ind_buf, 16);
            else if (g.rl_buf != nullptr) raw_uav(22, g.rl_buf, g.rl_bytes / 4);
            else if (g.nn_act != nullptr) raw_uav(22, g.nn_act, g.nn_act_floats);
        }
    }

    // warp matrix: current clip -> target clip (row-vector convention, as Streamline's matrices)
    const auto dd = in.depth->GetDesc();
    Root rc{};
    rc.out_w = (uint32_t)bbd.Width;
    rc.out_h = bbd.Height;
    rc.low_w = (uint32_t)dd.Width;
    rc.low_h = dd.Height;
    rc.view = (uint32_t)m_view;
    rc.paper_white = m_paper_white;
    rc.diff_gain = m_diff_gain;
    rc.hdr = bbd.Format == DXGI_FORMAT_R10G10B10A2_UNORM || bbd.Format == DXGI_FORMAT_R10G10B10A2_TYPELESS ? 1u : 0u;
    m_dot_now = m_dot_auto && m_mv_fix && yoidgen_sl::dot_sight_ads();   // port_scope_sight_edit.py
    if (m_dot_now) rc.hdr |= 4u;
    rc.fill = (m_fill ? 1u : 0u) | (m_edge_clean ? 16u : 0u) | (m_fringe_clean ? 134217728u : 0u) | (m_enclosed_specks ? 268435456u : 0u) | (m_fringe_colour ? 536870912u : 0u) | (m_mv_fix ? 32u : 0u) |
              (m_surface_resample ? 64u : 0u) | (m_crack_fill ? 128u : 0u) | (m_through_crack ? 256u : 0u) |
              (m_enclosed_gap ? 512u : 0u) | (m_wide_gap ? 1024u : 0u) | (m_fill && m_edge_fill ? 4096u : 0u) |
              (m_history_edge ? 8192u : 0u) | (m_hist_rise_limit ? 16384u : 0u) | (m_bars ? 32768u : 0u) |
              (m_history_edge && m_history_continues ? 131072u : 0u) | (m_hist_relight && g.rl_buf != nullptr ? 262144u : 0u) |
              (m_hist_rise_limit && m_rise_flash_only && g.rl_buf != nullptr ? 524288u : 0u) |
              (m_hist_exposure && g.rl_buf != nullptr ? 1048576u : 0u) | (m_gap_edge_history ? 2097152u : 0u) |
              (m_fill_stripes ? 8388608u : 0u) | (m_seam_far ? 16777216u : 0u) | (m_fill_wedges ? 33554432u : 0u) | (m_fill_far_copy ? 67108864u : 0u) | (m_seam_skip ? 2147483648u : 0u);
    rc.warp = 0;
    rc.resample = (m_resample ? 1u : 0u) | (m_seam_dip ? 4u : 0u) | (m_hole_history ? 32u : 0u) | (m_wide_open ? 64u : 0u) | (m_hnh_open ? 65536u : 0u) | (m_wide_reach ? 131072u : 0u) | (m_hair_blobs && g.mix_tiles != nullptr ? 262144u : 0u) | (m_pinch && g.pinch != nullptr ? 1048576u : 0u) | (m_band_follow ? 2097152u : 0u) | (m_fresh_measure ? 4194304u : 0u) | (m_fill_pq ? 8388608u : 0u) | (m_region_relight && g.rl_region != nullptr ? 16777216u : 0u) | (m_neutral_relight ? 33554432u : 0u) | (m_screen_lock ? 67108864u : 0u) | ((m_sight_follow || m_dot_now) && m_mv_fix ? 134217728u : 0u) |
                  (uint32_t(std::clamp(m_seam_dip_strength, 0.f, 2.5f) * 100.f + 0.5f) << 8);
    rc.obj = 0.f;
    {
        float same[16];
        same_view_c2p(in, same, rc.c2p);   // (rc.c2p: between the frames as rendered, margin change included)
    }
    rc.settle = float(std::clamp(m_settle, 1, 60));
    rc.margin = uint32_t(std::clamp(m_margin_solid, 2, 32)) | (uint32_t(std::clamp(m_margin_hair, 2, 32)) << 16);
    if (m_wheel_fix) rc.margin |= 64u;   // spinning wheels (port_wheel_spin_edit.py)
    if (m_aim_carry && m_aim_carry_m > 0.1f && yoidgen_sl::cam_aim_3p()) {   // the character's depth limit (port_aim_carry_edit.py)
        const double D = m_aim_carry_m;
        const double zt = ((double)in.view_to_clip[14] - D * (double)in.view_to_clip[10]) / D;   // reversed-Z device depth at D
        if (zt > 0.0) rc.margin |= uint32_t(std::clamp((int)std::lround(zt / 0.25 * 1023.0), 1, 1023)) << 22;
    }
    const bool history = history_wanted && invert4(rc.c2p, rc.p2c);
    const bool hist_valid_before = g.hist_valid;
    if (history) rc.fill |= (g.hist_valid ? 2u : 0u) | 4u;
    if (!real && m_motion_trust && m_mvprev_frame != 0 && m_mvprev_frame + 1 == in.frame) rc.fill |= 65536u;
    if (real && in.frame != m_c2p_cur_frame) {   // the camera's last two frame-to-frame motions, for camera_trust()
        memcpy(m_c2p_prev, m_c2p_cur, sizeof(m_c2p_prev));
        m_c2p_prev_frame = m_c2p_cur_frame;
        same_view_c2p(in, m_c2p_cur);
        m_c2p_cur_frame = in.frame;
    }
    static const float identity[16]{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    memcpy(rc.m, identity, sizeof(rc.m));
    if (mat != nullptr) {
        memcpy(rc.m, mat, sizeof(rc.m));          // mouse-driven camera
        rc.warp = lp != nullptr ? 2u : 1u;        // 2: the GPU latches the newest mouse input itself
        rc.obj = m_objects ? -forward : 0.f;
    } else if (warp == 1) {
        same_view_c2p(in, rc.m);
        rc.warp = 1;
        rc.obj = m_objects ? 1.f : 0.f;          // previous position = current + motion
    } else if (warp == 2) {
        rc.obj = m_objects ? -forward : 0.f;     // continue the motion forward
        // forward by `forward` frames: linear blend between identity and the inverse of clip->prev clip
        float fwd[16], c2p_same[16];
        same_view_c2p(in, c2p_same);   // a change of the overscan view is not camera motion: it must not be continued
        const float kc = camera_trust(in);   // (a scripted lean easing in or out: not continued past where it stops)
        if (invert4(c2p_same, fwd)) {
            for (int i = 0; i < 16; ++i) rc.m[i] = identity[i] + (fwd[i] - identity[i]) * forward * kc;
            rc.warp = 1;
        }
    }

    // overscan: crop the centre (scale the target NDC); without a warp this becomes a pure crop
    const float osf = m_os_override > 0.f ? m_os_override : frame_os(in);
    if (real) {   // how fast the camera moves, for the view overscan's width (fraction of the frame's width per frame)
        // of a far point at the screen centre: only turning counts. Walking, a start or stop, the follow camera's
        // lurch with each step move near things, not the view's direction, and need no margin.
        float cs[16];
        same_view_c2p(in, cs);
        const float fx = 1e-5f * cs[8] + cs[12], fy = 1e-5f * cs[9] + cs[13], fw = 1e-5f * cs[11] + cs[15];
        m_os_motion = fw > 1e-6f ? std::min(0.5f * std::sqrt(fx * fx + fy * fy) / fw, 1.f) : 0.f;
    }
    if (osf > 1.f && write_bb) {
        if (rc.warp == 0) {
            memcpy(rc.m, identity, sizeof(rc.m));
            rc.warp = 1;
            rc.obj = 0.f;
        }
        for (int r = 0; r < 4; ++r) { rc.m[r * 4 + 0] *= osf; rc.m[r * 4 + 1] *= osf; }
    }
    if (m_scope_ring_now && write_bb && rc.warp == 0) {   // the replaced scope's ring is drawn by compose (port_scope_replace_edit.py)
        memcpy(rc.m, identity, sizeof(rc.m));
        rc.warp = 1;
        rc.obj = 0.f;
    }
    rc.os = (osf > 1.f && write_bb) ? osf : 1.f;
    if (m_scope_ring_now) rc.hdr |= 4096u | (uint32_t(std::clamp((int)std::lround(m_scope_ring_r * 256.f), 16, 255)) << 4);   // port_scope_replace_edit.py
    // a real frame whose only warp is the overscan crop: crop-only mode (no scatter, no fills)
    if (real && mat == nullptr && warp == 0 && osf > 1.f && write_bb && rc.warp == 1 && !m_gt_dump) rc.warp = 3;
    // the game's own camera (not the mouse): moving pixels continue their motion vectors
    // with the mouse (real frames' late warp and generated frames alike): they also keep out of the mouse turn
    const bool game_camera = mat == nullptr || m_gt_dump;
    if (rc.warp != 0 && (game_camera ? (rc.obj != 0.f && m_moving_by_mv) : m_carried_mouse)) rc.fill |= 2048u;
    // tile skip: the fill passes leave 8x8 tiles with nothing to fill (marks: mix_tiles_cs, act_tiles_cs)
    const bool tile_skip = m_tile_skip && !m_edge_clean && write_bb && rc.warp != 0 && rc.warp != 3 && g.mix_tiles != nullptr &&
                           g.act_tiles != nullptr && g.rl_buf != nullptr && g.act_list != nullptr && g.ind_sig != nullptr && g.ind_buf != nullptr &&
                           g.resolve_gap_ti != nullptr && g.stripe_ti != nullptr && g.pinch_ti != nullptr && g.dip_apply_ti != nullptr &&
                           g.heal_apply_ti != nullptr && g.refill_ti != nullptr && g.fsmooth_ti != nullptr && g.fsmooth_copy_ti != nullptr;
    if (tile_skip) rc.resample |= 268435456u;
    if (m_heal_walk) rc.resample |= 2147483648u;   // heal_cs: the far-weight walk in growing steps
    // history -> target on tiles: covered-history tiles are marked by every history resolve (their list serves this real
    // frame and its generated frames); not with the learned heal / judge (their features read the maps everywhere)
    // the speck tests as their own pass on listed tiles (the resolve then runs without them)
    const bool spk_on = tile_skip && m_speck_pass && (rc.fill & 256u) != 0 && g.spk_tiles != nullptr && g.spk_ti != nullptr;
    const bool cov_on = m_tile_skip && m_hist_tiles && !m_edge_clean && !m_nn_on && !m_judge_on && g.rl_buf != nullptr && g.ind_sig != nullptr && g.ind_buf != nullptr &&
                        g.clear2_ti != nullptr && g.cov_clear != nullptr && g.cov_list != nullptr && g.tgt_scatter_ti != nullptr && g.tgt_index_ti != nullptr;
    if (cov_on) rc.resample |= 536870912u;
    // edge-band gate: render-res depth tiles for in_edge_band (history measure / resolve, real frames)
    const bool band_gate = m_band_gate && real && g.dtile != nullptr && g.dtdil != nullptr && g.rl_buf != nullptr && rc.low_w <= rc.out_w && rc.low_h <= rc.out_h;
    if (band_gate) rc.resample |= 1073741824u;
    m_rec_resample = rc.resample; m_rec_fill = rc.fill;   // for the pass-time recording's settings line

    // record
    auto a = g.alloc[s];
    auto cl = g.cl;
    a->Reset();
    cl->Reset(a, nullptr);

    if (real) {
        D3D12_RESOURCE_BARRIER b[] = {transition(bb, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE)};
        cl->ResourceBarrier(1, b);
        cl->CopyResource(g.game_copy, bb);
    }
    {
        D3D12_RESOURCE_BARRIER b[2] = {
            transition(g.game_copy, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        };
        if (g.prev_hud != nullptr) b[1] = transition(g.prev_hud, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        cl->ResourceBarrier(g.prev_hud != nullptr ? 2 : 1, b);
    }

    ID3D12DescriptorHeap* heaps[] = {g.heap};
    cl->SetDescriptorHeaps(1, heaps);
    cl->SetComputeRootSignature(g.root);
    cl->SetComputeRoot32BitConstants(0, sizeof(Root) / 4, &rc, 0);
    cl->SetComputeRootDescriptorTable(1, gpu);
    g.pq_real[s] = real;
    g.pq_early[s] = m_stage == 1;
    auto stamp = [&](const char* name) {
        if (!m_diag || g.pq == nullptr || g.pq_n[s] >= Gpu::kStamps) return;   // pass timings: extra diagnostics only
        cl->EndQuery(g.pq, D3D12_QUERY_TYPE_TIMESTAMP, UINT(s * Gpu::kStamps + g.pq_n[s]));
        g.pq_name[s][g.pq_n[s]++] = name;
    };
    stamp("00 start");
    const UINT gx = (rc.out_w + 7) / 8, gy = (rc.out_h + 7) / 8;
    auto pass = [&](ID3D12PipelineState* pso) {
        cl->SetPipelineState(pso);
        cl->Dispatch(gx, gy, 1);
        auto b = uav_barrier(nullptr);   // all UAV accesses (passes read what earlier ones wrote, and vice versa)
        cl->ResourceBarrier(1, &b);
    };
    // full-screen clear of a map pair (0: key / index, 1: key2 / index2): the driver's clear, else the compute pass
    auto clear_maps = [&](int pair, ID3D12PipelineState* fallback) {
        if (!m_native_clear || g.clr_heap == nullptr) { pass(fallback); return; }
        ID3D12Resource* const maps[4] = {g.key, g.index_tex, g.key2, g.index2};
        const int slot[4] = {1, 2, 8, 9};
        const UINT zero[4] = {0, 0, 0, 0};
        const auto ch = g.clr_heap->GetCPUDescriptorHandleForHeapStart();
        for (int i = pair * 2; i < pair * 2 + 2; ++i) {
            cl->ClearUnorderedAccessViewUint(D3D12_GPU_DESCRIPTOR_HANDLE{gpu.ptr + UINT64(Gpu::kSrv + slot[i]) * g.desc_size},
                                             D3D12_CPU_DESCRIPTOR_HANDLE{ch.ptr + SIZE_T(i) * g.desc_size}, maps[i], zero, 0, nullptr);
        }
        auto b = uav_barrier(nullptr);
        cl->ResourceBarrier(1, &b);
    };
    auto fill_pass = [&](ID3D12PipelineState* whole, ID3D12PipelineState* tiles) {   // a fill pass: only the listed tiles (tile skip), else the whole screen
        if (!tile_skip) { pass(whole); return; }
        cl->SetPipelineState(tiles);
        cl->ExecuteIndirect(g.ind_sig, 1, g.ind_buf, 0, nullptr, 0);
        auto b = uav_barrier(nullptr);
        cl->ResourceBarrier(1, &b);
    };
    if (real) {
        // last frame's background history -> current camera, merged with this frame's static pixels
        if (history) {
            clear_maps(1, g.clear2);
            pass(g.hist_scatter);
            pass(g.hist_index);
            stamp("01 history: last frame -> now");
        }
        // which surface each pixel belongs to (hair follows its character); kept for this frame's generated frames
        if (m_mv_fix) {
            cl->SetPipelineState(g.fg_near);
            cl->Dispatch((rc.low_w + 7) / 8, (rc.low_h + 7) / 8, 1);
            auto b = uav_barrier(nullptr);
            cl->ResourceBarrier(1, &b);
            pass(g.depth_fix);
            stamp("02 motion surface fix");
        }
        // strong_tap's answers for this frame's depth, for every warp of it (the late warp below, the generated frames)
        g.taps_valid = false;
        // (the pass costs about one warp's saving, 0.06 ms: only when this frame is warped at least twice)
        const int tap_warps = (m_fg ? std::clamp(m_fg_mult, 2, 4) - 1 : 0) + (rc.warp != 0 && rc.warp != 3 ? 1 : 0);   // (+ this real frame's own late warp)
        if (m_tap_bits && g.taps != nullptr && g.tap_bits != nullptr && tap_warps >= 2) {
            pass(g.tap_bits);
            g.taps_valid = true;
            stamp("02s tap bits");
        }
        if (m_screen_lock && g.lock_pso != nullptr && g.lock != nullptr) { pass(g.lock_pso); stamp("02b screen-fixed overlays"); }
        if (history) {
            if (band_gate) {   // depth tiles: per 8x8 render texels the nearest depth, then over 5x5 tiles
                const UINT tx = ((rc.low_w + 7) / 8 + 7) / 8, ty = ((rc.low_h + 7) / 8 + 7) / 8;
                auto db = uav_barrier(nullptr);
                cl->SetPipelineState(g.dtile);
                cl->Dispatch(tx, ty, 1);
                cl->ResourceBarrier(1, &db);
                cl->SetPipelineState(g.dtdil);
                cl->Dispatch(tx, ty, 1);
                cl->ResourceBarrier(1, &db);
                stamp("02t depth tiles");
            }
            if ((rc.fill & (262144u | 524288u | 1048576u)) != 0) {   // kept-copy relight / flash test / exposure: per-block sums first
                const UINT blocks = ((rc.out_w + 15) / 16) * ((rc.out_h + 15) / 16);
                cl->SetPipelineState(g.rl_clear);
                cl->Dispatch((blocks + 63) / 64, 1, 1);
                auto b = uav_barrier(nullptr);
                cl->ResourceBarrier(1, &b);
                if (m_measure_half && g.hist_measure_h != nullptr) {   // one thread per 2x2 pixels (its sums use the even pixels)
                    cl->SetPipelineState(g.hist_measure_h);
                    cl->Dispatch((rc.out_w + 15) / 16, (rc.out_h + 15) / 16, 1);
                    auto mb = uav_barrier(nullptr);
                    cl->ResourceBarrier(1, &mb);
                } else {
                    pass(g.hist_measure);
                }
                stamp("03a1 block sums");
                if ((rc.fill & 1048576u) != 0) {   // the frame's exposure change: median over the blocks
                    cl->SetPipelineState(g.exp_hist);
                    cl->Dispatch((blocks + 63) / 64, 1, 1);
                    cl->ResourceBarrier(1, &b);
                    cl->SetPipelineState(g.exp_median);
                    cl->Dispatch(1, 1, 1);
                    cl->ResourceBarrier(1, &b);
                    stamp("03a2 exposure median");
                    if ((rc.resample & 16777216u) != 0 && g.rl_region != nullptr) {   // regional relight: the median per 128 px cell
                        const UINT cells = (((rc.out_w + 15) / 16 + 7) / 8) * (((rc.out_h + 15) / 16 + 7) / 8);
                        cl->SetPipelineState(g.rl_region);
                        cl->Dispatch((cells + 63) / 64, 1, 1);
                        cl->ResourceBarrier(1, &b);
                        stamp("03a3 regional median");
                    }
                }
            }
            stamp("03a exposure / relight measure");
            if (cov_on) {   // tiles holding covered history: cleared here, marked by the resolve, listed after it
                D3D12_RESOURCE_BARRIER c0[] = {transition(g.ind_buf, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
                cl->ResourceBarrier(1, c0);
                cl->SetPipelineState(g.cov_clear);
                cl->Dispatch((rc.out_w + 63) / 64, (rc.out_h + 63) / 64, 1);
                auto cb = uav_barrier(nullptr);
                cl->ResourceBarrier(1, &cb);
            }
            {
                const bool hb = m_hist_branch && g.hist_resolve_b != nullptr;
                pass(hb ? g.hist_resolve_b : g.hist_resolve);
                m_hist_branch_used = hb ? 1 : (m_hist_branch && g.hist_resolve_b == nullptr ? -1 : 0);
            }
            if (cov_on) {
                cl->SetPipelineState(g.cov_list);
                cl->Dispatch((rc.out_w + 63) / 64, (rc.out_h + 63) / 64, 1);
                auto cb = uav_barrier(nullptr);
                cl->ResourceBarrier(1, &cb);
                D3D12_RESOURCE_BARRIER c1[] = {transition(g.ind_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)};
                cl->ResourceBarrier(1, c1);
            }
            g.cov_valid = cov_on;
            stamp("03 history resolve");
        }
    }
    if (write_bb && rc.warp != 0) {
        // the warp matrix (+ inverse) on the GPU timeline; with late latching it reads the mouse now
        const bool latched = rc.warp == 2;
        if (latched) cl->EndQuery(g.qheap, D3D12_QUERY_TYPE_TIMESTAMP, (UINT)s * 2);
        cl->SetPipelineState(g.latch_pso);
        cl->Dispatch(1, 1, 1);
        if (m_bars) {   // the game's own black borders, for this frame's warp and compose
            cl->SetPipelineState(g.bars_pso);
            cl->Dispatch(1, 1, 1);
        }
        auto b = uav_barrier(nullptr);
        cl->ResourceBarrier(1, &b);
        if (latched && m_stage != 1) {
            cl->ResolveQueryData(g.qheap, D3D12_QUERY_TYPE_TIMESTAMP, (UINT)s * 2, 1, g.ts_rb, UINT64(s) * 16);
            g.slot_input_time[s] = in.input_time;
            g.slot_has_ts[s] = true;
        }
    }
    const bool warp_on = rc.warp != 0 && rc.warp != 3;   // 3: crop only (a real frame without a warp: no gaps)
    if (write_bb) {
        if (warp_on) {
            stamp("04 latch");
            {
                const bool tb = m_tap_bits && g.taps_valid && g.taps != nullptr && g.scatter_b != nullptr && g.index_b != nullptr;
                m_tap_bits_used = tb ? 1 : 0;
                clear_maps(0, g.clear);
                pass(tb ? g.scatter_b : g.scatter);
                pass(tb ? g.index_b : g.index);
            }
            stamp("05 warp scatter");
            if ((m_hair_blobs || tile_skip) && g.mix_tiles != nullptr && g.rl_buf != nullptr && warp_on) {   // tiles where landed depths span 1.5x (hair_blob), or hold a hole (tile skip)
                cl->SetPipelineState(g.mix_tiles);
                cl->Dispatch((rc.out_w + 63) / 64, (rc.out_h + 63) / 64, 1);
                auto bm = uav_barrier(nullptr);
                cl->ResourceBarrier(1, &bm);
                stamp("05m1 depth-span tiles");
                if (tile_skip) {
                    D3D12_RESOURCE_BARRIER ti0[] = {transition(g.ind_buf, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
                    cl->ResourceBarrier(1, ti0);
                    cl->SetPipelineState(g.act_tiles);
                    cl->Dispatch(((rc.out_w + 31) / 32 + 7) / 8, ((rc.out_h + 31) / 32 + 7) / 8, 1);
                    cl->ResourceBarrier(1, &bm);
                    stamp("05m2 block marks");
                    cl->SetPipelineState(g.act_list);   // the marked blocks' tiles, compacted; then its dispatch arguments to their buffer
                    cl->Dispatch((rc.out_w + 63) / 64, (rc.out_h + 63) / 64, 1);
                    cl->ResourceBarrier(1, &bm);
                    stamp("05m3 tile list");
                    if (spk_on) {
                        cl->SetPipelineState(g.spk_tiles);
                        cl->Dispatch((rc.out_w + 63) / 64, (rc.out_h + 63) / 64, 1);
                        cl->ResourceBarrier(1, &bm);
                        stamp("05m3s speck tiles");
                    }
                    D3D12_RESOURCE_BARRIER ti1[] = {transition(g.ind_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)};
                    cl->ResourceBarrier(1, ti1);   // the arguments are in their buffer (written there by the shaders: no copy)
                    stamp("05m4 arguments ready");
                }
            }
            if (history) {
                // this frame's history -> warp target (fills the warp's holes)
                if (cov_on && tile_skip && g.cov_valid) {   // only the marked tiles are cleared, only covered-history tiles scattered
                    const auto ind = [&](ID3D12PipelineState* pso, UINT64 args) {
                        cl->SetPipelineState(pso);
                        cl->ExecuteIndirect(g.ind_sig, 1, g.ind_buf, args, nullptr, 0);
                        auto b = uav_barrier(nullptr);
                        cl->ResourceBarrier(1, &b);
                    };
                    ind(g.clear2_ti, 0);
                    ind(g.tgt_scatter_ti, 16);
                    ind(g.tgt_index_ti, 16);
                } else {
                    clear_maps(1, g.clear2);
                    pass(g.tgt_scatter);
                    pass(g.tgt_index);
                }
                stamp("06 history -> target");
            }
        } else if (history) {
            clear_maps(1, g.clear2);              // no warp: nothing is a hole
        }
        const uint32_t fill_no_specks = rc.fill & ~256u;
        if (spk_on) cl->SetComputeRoot32BitConstants(0, 1, &fill_no_specks, 9);   // Root::fill, for this pass only
        {
            // the lean resolve: only where resolve_cs would do nothing else (no fringe / edge clean; specks off or in their own pass)
            const bool lean_ok = warp_on && rc.warp != 3 && (rc.fill & (16u | 134217728u)) == 0 && (((rc.fill & 256u) == 0) || spk_on);
            ID3D12PipelineState* rp = g.resolve;
            if (lean_ok && m_resolve_lean && g.resolve_l[0] != nullptr) rp = g.resolve_l[0];
            pass(rp);
        }
        if (spk_on) cl->SetComputeRoot32BitConstants(0, 1, &rc.fill, 9);
        stamp(warp_on ? "07 resolve: warped pixels" : "07 resolve (crop / no warp)");
        if (spk_on) {
            cl->SetPipelineState(g.spk_ti);
            cl->ExecuteIndirect(g.ind_sig, 1, g.ind_buf, 32, nullptr, 0);
            auto sb = uav_barrier(nullptr);
            cl->ResourceBarrier(1, &sb);
            stamp("07s speck tests");
        }
        if (warp_on && g.resolve_gap != nullptr) {
            const int gt = m_edge_march ? 0 : 8;   // 8: the old tests (rg_s[7])
            fill_pass(g.resolve_gap, gt >= 1 && g.rg_s[gt - 1] != nullptr ? g.rg_s[gt - 1] : g.resolve_gap_ti); stamp("07g resolve: gaps"); }   // the gaps resolve_cs marked
        if (warp_on && history && (rc.fill & (8388608u | 33554432u)) != 0) { fill_pass(g.stripe, g.stripe_ti); stamp("07a fill stripes / wedges"); }
        if (warp_on && history && m_pinch && g.pinch != nullptr) { fill_pass(g.pinch, g.pinch_ti); stamp("07p pinched strips"); }
        if (warp_on && history && m_seam_dip && g.rl_buf != nullptr && g.dip_clear != nullptr && g.dip_measure != nullptr && g.dip_apply != nullptr && g.dip_median != nullptr && g.dip_tiles != nullptr) {
            // seam dip: clear the 16 bins, measure the dip by distance from the gap over the whole seam, undo it
            cl->SetPipelineState(g.dip_clear);
            cl->Dispatch((16 * 128 + 32 + 63) / 64, 1, 1);
            auto b = uav_barrier(nullptr);
            cl->ResourceBarrier(1, &b);
            cl->SetPipelineState(g.dip_tiles);   // 8x8 tile marks (one thread per tile)
            cl->Dispatch((rc.out_w + 63) / 64, (rc.out_h + 63) / 64, 1);
            cl->ResourceBarrier(1, &b);
            cl->SetPipelineState(g.dip_measure);   // one thread per 2x2 pixels
            cl->Dispatch((rc.out_w + 15) / 16, (rc.out_h + 15) / 16, 1);
            cl->ResourceBarrier(1, &b);
            stamp("07c1 seam dip: tiles + measure");
            cl->SetPipelineState(g.dip_median);
            cl->Dispatch(1, 1, 1);
            cl->ResourceBarrier(1, &b);
            fill_pass(g.dip_apply, g.dip_apply_ti);
            stamp("07c seam dip");
        }
        if (warp_on && history && m_seam_heal) {
            // seam heal: rim readings + far weight per 4x4 block, their pyramid, the spread gain per block, then applied
            // to the history fill (before the refill reads it)
            const uint32_t qw = (rc.out_w + 3) / 4, qh = (rc.out_h + 3) / 4;
            auto hb = uav_barrier(nullptr);
            {
                ID3D12PipelineState* const hv[5] = {g.heal, g.heal_t1, g.heal_t2, g.heal_t3, g.heal_t4};
                const int hi = m_heal_sparse ? 4 : 0;   // 4: sparse rim readings (heal_t4)
                cl->SetPipelineState(hv[hi] != nullptr ? hv[hi] : g.heal);
            }
            cl->Dispatch((qw + 7) / 8, (qh + 7) / 8, 1);
            cl->ResourceBarrier(1, &hb);
            stamp("08a seam heal: rim readings");
            cl->SetPipelineState(g.heal_pull_lo);
            cl->Dispatch(((qw + 1) / 2 + 7) / 8, (qh + 8 + 7) / 8, 1);
            cl->ResourceBarrier(1, &hb);
            cl->SetPipelineState(g.heal_pull_hi);
            cl->Dispatch(((qw + 1) / 2 + 7) / 8, (qh + 8 + 7) / 8, 1);
            cl->ResourceBarrier(1, &hb);
            cl->SetPipelineState(g.heal_resolve);
            cl->Dispatch((qw + 7) / 8, (qh + 7) / 8, 1);
            cl->ResourceBarrier(1, &hb);
            cl->SetPipelineState(g.heal_blur);
            cl->Dispatch((qw + 7) / 8, (qh + 7) / 8, 1);
            cl->ResourceBarrier(1, &hb);
            fill_pass(g.heal_apply, g.heal_apply_ti);
            stamp("08 seam heal");
        }
        if (warp_on && history && m_refill) { fill_pass(g.refill, g.refill_ti); stamp("09 refill"); }
        if (m_judge_on && m_judge_reload) {
            // (re)load the learned judge: weights.bin + model.json from train_judge.py
            m_judge_reload = false;
            g.jn_ready = false;
            g.jn_upload_pending = false;
            g.jn_bound = false;
            if (g.jn_w != nullptr) { g.jn_w->Release(); g.jn_w = nullptr; }
            if (g.jn_up != nullptr) { g.jn_up->Release(); g.jn_up = nullptr; }
            const std::string dir = m_judge_dir;
            std::ifstream wf(dir + "/weights.bin", std::ios::binary | std::ios::ate);
            std::ifstream jf(dir + "/model.json");
            if (!wf || !jf) {
                m_judge_status = "no model in " + dir;
            } else {
                const std::string js((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
                auto num = [&](const char* key, double def) {
                    auto at = js.find(key);
                    if (at == std::string::npos) return def;
                    at = js.find(':', at);
                    return at == std::string::npos ? def : std::atof(js.c_str() + at + 1);
                };
                const auto bytes = size_t(wf.tellg());
                const uint32_t width = uint32_t(num("\"width\"", 12.0));
                const auto plan = nn_plan(rc.out_w, rc.out_h, width, 18, 1, 0);
                if (js.find("\"judge\"") == std::string::npos || int(num("\"inputs\"", 0.0)) != 18) {
                    m_judge_status = "not a judge model (train_judge.py) in " + dir;
                } else if (bytes != size_t(plan.weights) * 4) {
                    m_judge_status = "weights.bin does not match this network (" + std::to_string(bytes / 4) + " floats, expected " + std::to_string(plan.weights) + ")";
                } else {
                    std::vector<float> raw(bytes / 4);
                    wf.seekg(0);
                    wf.read(reinterpret_cast<char*>(raw.data()), std::streamsize(bytes));
                    const std::vector<float> w8 = nn_reorder(plan, raw.data());
                    const size_t bytes8 = w8.size() * 4;
                    D3D12_HEAP_PROPERTIES hp{};
                    D3D12_RESOURCE_DESC bd{};
                    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                    bd.Width = bytes8;
                    bd.Height = 1;
                    bd.DepthOrArraySize = 1;
                    bd.MipLevels = 1;
                    bd.SampleDesc.Count = 1;
                    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                    hp.Type = D3D12_HEAP_TYPE_UPLOAD;
                    void* mp = nullptr;
                    bool ok = SUCCEEDED(g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&g.jn_up))) &&
                              SUCCEEDED(g.jn_up->Map(0, nullptr, &mp));
                    if (ok) {
                        memcpy(mp, w8.data(), bytes8);
                        g.jn_up->Unmap(0, nullptr);
                        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
                        bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                        ok = SUCCEEDED(g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&g.jn_w)));
                    }
                    if (ok) {
                        g.jn_w_floats = plan.weights8;
                        g.jn_width = width;   // the activations follow at the next frame's binding
                        g.jn_upload_pending = true;
                        m_judge_status = "loaded from " + dir;
                    } else {
                        m_judge_status = "could not create the judge's GPU buffers";
                    }
                }
            }
        }
        if (m_judge_on && g.jn_w != nullptr && g.jn_upload_pending) {
            cl->CopyBufferRegion(g.jn_w, 0, g.jn_up, 0, UINT64(g.jn_w_floats) * 4);
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = g.jn_w;
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            cl->ResourceBarrier(1, &b);
            g.jn_upload_pending = false;
            g.jn_ready = true;
        }
        // learned judge (not on training samples: they must show the rules' fills): wrong-surface history -> edge fill
        if (warp_on && history && m_judge_on && m_stage != 1 && g.jn_ready && g.jn_bound && g.jn_act != nullptr && !m_train_dump) {
            const auto plan = nn_plan(rc.out_w, rc.out_h, g.jn_width, 18, 1, 0);
            if (plan.total == g.jn_act_floats && plan.weights8 == g.jn_w_floats) {
                auto params = [&](std::initializer_list<uint32_t> v) {
                    uint32_t p[16]{};
                    int i = 0;
                    for (const auto x : v) p[i++] = x;
                    cl->SetComputeRoot32BitConstants(0, 16, p, 44);   // over g_p2c (unused here), restored below
                };
                auto bar = [&] {
                    auto b = uav_barrier(nullptr);
                    cl->ResourceBarrier(1, &b);
                };
                params({plan.W[0], plan.H[0], m_seam_heal ? 1u : 0u});
                cl->SetPipelineState(g.jn_feat);
                cl->Dispatch((plan.W[0] + 7) / 8, (plan.H[0] + 7) / 8, 1);
                bar();
                stamp("09a judge features");
                cl->SetPipelineState(g.nn_conv);
                for (const auto& L : plan.layers) {
                    params({L.a, L.ca, L.amode, L.aw, L.ah, L.b, L.cb, L.out, L.cout, L.w, L.h, L.woff8, L.k, L.act, 0u, 1u});
                    cl->Dispatch((L.w + 7) / 8, (L.h + 7) / 8, (L.cout + 7) / 8);
                    bar();
                }
                stamp("09a judge network");
                const float th = std::clamp(m_judge_threshold, 0.01f, 0.99f);
                const float lt = std::log(th / (1.f - th));
                uint32_t lbits = 0;
                memcpy(&lbits, &lt, 4);
                params({plan.W[0], plan.H[0], plan.out_off, lbits});
                pass(g.jn_apply);
                stamp("09a judge apply");
                cl->SetComputeRoot32BitConstants(0, 16, rc.p2c, 44);
            }
        }
        if (warp_on && m_fill && m_fill_smooth && m_stage != 1) {
            const int sv = m_smooth_plain ? 2 : 0;   // 2: the mean in the stored encoding (fs_t[1])
            fill_pass(g.fsmooth, sv >= 1 && g.fs_t[sv - 1] != nullptr ? g.fs_t[sv - 1] : g.fsmooth_ti);
            fill_pass(g.fsmooth_copy, g.fsmooth_copy_ti);
            stamp("09a smooth fills");
        }
        if (m_nn_on && m_nn_reload) {
            // (re)load the trained model: weights.bin + model.json from train.py
            m_nn_reload = false;
            g.nn_ready = false;
            g.nn_upload_pending = false;
            g.nn_bound = false;
            if (g.nn_w != nullptr) { g.nn_w->Release(); g.nn_w = nullptr; }
            if (g.nn_up != nullptr) { g.nn_up->Release(); g.nn_up = nullptr; }
            const std::string dir = m_nn_dir;
            const auto plan = nn_plan(rc.out_w, rc.out_h);
            std::ifstream wf(dir + "/weights.bin", std::ios::binary | std::ios::ate);
            std::ifstream jf(dir + "/model.json");
            if (!wf || !jf) {
                m_nn_status = "no model in " + dir;
            } else {
                const std::string js((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
                auto num = [&](const char* key, double def) {
                    auto at = js.find(key);
                    if (at == std::string::npos) return def;
                    at = js.find(':', at);
                    return at == std::string::npos ? def : std::atof(js.c_str() + at + 1);
                };
                const auto bytes = size_t(wf.tellg());
                m_nn_strength = float(num("\"strength\"", 1.0));
                if (int(num("\"block_px\"", 4.0)) != 8) {
                    m_nn_status = "this model was trained at 4 px blocks: retrain with the current train.py";
                } else if (bytes != size_t(plan.weights) * 4) {
                    m_nn_status = "weights.bin does not match this network (" + std::to_string(bytes / 4) + " floats, expected " + std::to_string(plan.weights) + ")";
                } else {
                    std::vector<float> raw(bytes / 4);
                    wf.seekg(0);
                    wf.read(reinterpret_cast<char*>(raw.data()), std::streamsize(bytes));
                    const std::vector<float> w8 = nn_reorder(plan, raw.data());
                    const size_t bytes8 = w8.size() * 4;
                    D3D12_HEAP_PROPERTIES hp{};
                    D3D12_RESOURCE_DESC bd{};
                    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                    bd.Width = bytes8;
                    bd.Height = 1;
                    bd.DepthOrArraySize = 1;
                    bd.MipLevels = 1;
                    bd.SampleDesc.Count = 1;
                    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                    hp.Type = D3D12_HEAP_TYPE_UPLOAD;
                    void* mp = nullptr;
                    bool ok = SUCCEEDED(g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&g.nn_up))) &&
                              SUCCEEDED(g.nn_up->Map(0, nullptr, &mp));
                    if (ok) {
                        memcpy(mp, w8.data(), bytes8);
                        g.nn_up->Unmap(0, nullptr);
                        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
                        bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                        ok = SUCCEEDED(g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&g.nn_w)));
                    }
                    if (ok) {
                        g.nn_w_floats = plan.weights8;
                        g.nn_upload_pending = true;
                        char t[64];
                        std::snprintf(t, sizeof(t), " (strength %.2f)", m_nn_strength);
                        m_nn_status = "loaded from " + dir + t;
                    } else {
                        m_nn_status = "could not create the model's GPU buffers";
                    }
                }
            }
        }
        if (m_nn_on && g.nn_w != nullptr && g.nn_upload_pending) {
            cl->CopyBufferRegion(g.nn_w, 0, g.nn_up, 0, UINT64(g.nn_w_floats) * 4);
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = g.nn_w;
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            cl->ResourceBarrier(1, &b);
            g.nn_upload_pending = false;
            g.nn_ready = true;
        }
        // learned heal (not on training samples: they must show the gaps as the model sees them)
        if (warp_on && history && m_nn_on && (!real || m_nn_real) && g.nn_ready && g.nn_bound && g.nn_act != nullptr && !m_train_dump) {
            const auto plan = nn_plan(rc.out_w, rc.out_h);
            if (plan.total == g.nn_act_floats && plan.weights8 == g.nn_w_floats) {
                auto params = [&](std::initializer_list<uint32_t> v) {
                    uint32_t p[16]{};
                    int i = 0;
                    for (const auto x : v) p[i++] = x;
                    cl->SetComputeRoot32BitConstants(0, 16, p, 44);   // over g_p2c (unused here), restored below
                };
                auto bar = [&] {
                    auto b = uav_barrier(nullptr);
                    cl->ResourceBarrier(1, &b);
                };
                // two-stage: the early half (m_stage 1) runs the network and keeps its output; the warp (2) only applies it
                const bool compute = m_stage != 2 || !g.nn_early_ok;
                const bool apply = m_stage != 1;
                if (compute) {
                    params({plan.W[0], plan.H[0]});
                    cl->SetPipelineState(g.nn_feat);
                    cl->Dispatch((plan.W[0] + 7) / 8, (plan.H[0] + 7) / 8, 1);
                    bar();
                    stamp("09b nn a features");
                    uint32_t sbits = 0;
                    memcpy(&sbits, &m_nn_strength, 4);
                    cl->SetPipelineState(g.nn_conv);
                    // where the time goes: one timestamp per level (layers come in pairs, the last level up has three)
                    static const char* const kNnStamps[] = {nullptr, "09b nn b level 0 down", nullptr, "09b nn c level 1 down", nullptr,
                                                            "09b nn d level 2 down", nullptr, "09b nn e level 3", nullptr,
                                                            "09b nn f level 2 up", nullptr, "09b nn g level 1 up", nullptr, nullptr,
                                                            "09b nn h level 0 up + out"};
                    for (size_t li = 0; li < plan.layers.size(); ++li) {
                        const auto& L = plan.layers[li];
                        params({L.a, L.ca, L.amode, L.aw, L.ah, L.b, L.cb, L.out, L.cout, L.w, L.h, L.woff8, L.k, L.act, sbits});
                        cl->Dispatch((L.w + 7) / 8, (L.h + 7) / 8, (L.cout + 7) / 8);
                        bar();
                        if (li < std::size(kNnStamps) && kNnStamps[li] != nullptr) stamp(kNnStamps[li]);
                    }
                }
                if (apply) {
                    params({plan.W[0], plan.H[0], plan.out_off});
                    pass(g.nn_apply);
                    stamp("09b nn i apply");
                }
                cl->SetComputeRoot32BitConstants(0, 16, rc.p2c, 44);
                g.nn_early_ok = m_stage == 1;   // anything else used or overwrote the output tensor
            }
        }
        if (m_stage != 1) {
            if (warp_on && ((m_screen_lock && g.lock != nullptr) || m_dot_now) && g.lock_apply != nullptr) { pass(g.lock_apply); stamp("09c screen-fixed overlays"); }
            pass(g.compose);
            stamp("10 compose");
        }
        // after the last generated frame of this game frame: its motion vectors become "the previous frame's"
        if (!real && m_keep_mv && g.mvkeep != nullptr && g.mvprev != nullptr) {
            const auto ldd = in.depth->GetDesc();
            cl->SetPipelineState(g.mvkeep);
            cl->Dispatch((UINT(ldd.Width) + 7) / 8, (ldd.Height + 7) / 8, 1);
            auto b = uav_barrier(nullptr);
            cl->ResourceBarrier(1, &b);
            m_mvprev_frame = in.frame;
        }
    }

    // recorder: this frame's log line, and (every Nth) a half-resolution image + the GPU's latched turn
    int rec_slot = -1;
    if (m_rec && m_rec->active && m_stage != 1) {
        auto& R = *m_rec;
        // images per game frame: with frame generation, a saved real frame comes with its generated frames
        if (real) ++R.game_frames;
        const bool want_img = write_bb && g.thumb && ((R.game_frames - 1) % (uint64_t)std::max(1, R.every)) == 0;
        if (want_img) rec_slot = R.acquire_slot();
        if (want_img && rec_slot < 0) ++R.dropped;
        if (rec_slot >= 0) {
            cl->SetPipelineState(g.thumb_pso);
            cl->Dispatch((rc.out_w + 7) / 8, (rc.out_h / 2 + 7) / 8, 1);
            D3D12_RESOURCE_BARRIER b1[] = {
                transition(g.thumb, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(g.latch, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            };
            cl->ResourceBarrier(2, b1);
            D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
            dst.pResource = R.slots[rec_slot].rb;
            dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            dst.PlacedFootprint = R.fp;
            src.pResource = g.thumb;
            src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            src.SubresourceIndex = 0;
            cl->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            cl->CopyBufferRegion(R.slots[rec_slot].rb, R.latch_offset, g.latch, 0, 16 * 16);
            for (auto& b : b1) std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
            cl->ResourceBarrier(2, b1);
        }
    }

    const bool show_game = !write_bb || (real && m_compare && ((GetTickCount64() / 1000) & 1) == 0);
    std::vector<D3D12_RESOURCE_BARRIER> pre, post;
    const bool use_out = write_bb && !show_game;
    if (split) {
        if (use_out) {
            pre.push_back(transition(g.out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE));
            post.push_back(transition(g.out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        }
        pre.push_back(transition(dst_bb, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST));
        post.push_back(transition(dst_bb, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT));
        post.push_back(transition(bb, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT));
    } else if (write_bb && m_stage != 1) {
        pre.push_back(transition(g.out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE));
        pre.push_back(transition(bb, real ? D3D12_RESOURCE_STATE_COPY_SOURCE : D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST));
        post.push_back(transition(g.out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        post.push_back(transition(bb, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT));
    } else if (real) {
        post.push_back(transition(bb, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT));
    }
    if (g.prev_hud != nullptr) pre.push_back(transition(g.prev_hud, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST));
    post.push_back(transition(g.game_copy, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST));
    if (real && g.prev_hud != nullptr) {   // (only for the copy below)
        pre.push_back(transition(in.hudless, (D3D12_RESOURCE_STATES)in.hudless_state, D3D12_RESOURCE_STATE_COPY_SOURCE));
        post.push_back(transition(in.hudless, D3D12_RESOURCE_STATE_COPY_SOURCE, (D3D12_RESOURCE_STATES)in.hudless_state));
    }
    cl->ResourceBarrier((UINT)pre.size(), pre.data());
    if (split) {
        cl->CopyResource(dst_bb, use_out ? g.out : bb);
    } else if (use_out && m_stage != 1) {
        cl->CopyResource(bb, g.out);
    }
    if (real && g.prev_hud != nullptr) {
        cl->CopyResource(g.prev_hud, in.hudless);   // becomes "previous frame" next time
    }
    cl->ResourceBarrier((UINT)post.size(), post.data());
    {
        if (g.pq != nullptr && g.pq_n[s] > 0)
            cl->ResolveQueryData(g.pq, D3D12_QUERY_TYPE_TIMESTAMP, UINT(s * Gpu::kStamps), UINT(g.pq_n[s]), g.pq_rb, UINT64(s) * Gpu::kStamps * 8);
        // when the GPU gets here, the frame (game's work + ours) is done and can reach the screen
        cl->EndQuery(g.qheap, D3D12_QUERY_TYPE_TIMESTAMP, (UINT)s * 2 + 1);
        cl->ResolveQueryData(g.qheap, D3D12_QUERY_TYPE_TIMESTAMP, (UINT)s * 2 + 1, 1, g.ts_rb, UINT64(s) * 16 + 8);
        g.slot_has_end[s] = m_stage != 1;
        g.slot_real[s] = real;
        g.slot_call_time[s] = now_s();
        if (real) m_last_real_call = g.slot_call_time[s];
    }
    cl->Close();

    ID3D12CommandList* lists[] = {cl};
    g.queue->ExecuteCommandLists(1, lists);
    g.fence_values[s] = g.next_fence++;
    g.queue->Signal(g.fence, g.fence_values[s]);
    for (int kk = 0; kk < Gpu::kSnaps; ++kk)   // which snapshot this warp read (own queue: the game's queue waits before reusing it)
        if (in.hudless != nullptr && in.hudless == g.snap[kk][0]) g.snap_read[kk] = g.fence_values[s];
    bb->Release();
    if (m_rec && m_rec->active && m_stage != 1) record_frame(in, rc.warp, rc.obj, real, write_bb, forward, mat != nullptr, lp != nullptr, rec_slot, g.fence_values[s]);
    if (real) {
        g.prev_valid = true;
        g.hist_valid = history;
    }

    if (dump) {
        // wait for this frame's passes, then read everything back in its current state
        g.fence->SetEventOnCompletion(g.fence_values[s], g.fence_event);
        WaitForSingleObject(g.fence_event, 5000);
        char stamp[64];
        const std::time_t now = std::time(nullptr);
        std::tm tmv{};
        localtime_s(&tmv, &now);
        std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &tmv);
        std::string dir = std::string(m_gt_dump ? "yoidgen_truthdump_" : "yoidgen_warpdump_") + stamp;
        if (m_gt_dump && m_burst_left > 0) {   // a burst: several dumps a second, each its own folder
            const auto bms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count() % 1000;
            char btail[32];
            std::snprintf(btail, sizeof(btail), "_%03d_b%02d", (int)bms, m_burst_frames - m_burst_left + 1);
            dir += btail;
        }
        if (m_train_dump) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count() % 1000;
            char tail[16];
            std::snprintf(tail, sizeof(tail), "_%03d", (int)ms);
            dir = std::string(m_train_dir) + "/s_" + stamp + tail;
        }
        m_last_dump_dir = dir;
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        int ok = 0, total = 0;
        std::string notes;
        auto dumpt = [&](ID3D12Resource* r, uint32_t st, const char* name) {
            ++total;
            std::string note;
            if (r && yoidgen_sl::dump_texture(r, st, dir + "/" + name + ".dds", note)) ++ok;
            else notes += std::string(" ") + name + ":" + note;
        };
        const uint32_t uav_st = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        // a raw buffer (u_rl: per 16 px block lighting sums of the last real frame, see hist_measure_cs) -> <name>
        auto dumpbuf = [&](ID3D12Resource* r, uint32_t bytes, const char* name) {
            ++total;
            if (r == nullptr || bytes == 0) { notes += std::string(" ") + name + ":none"; return; }
            D3D12_HEAP_PROPERTIES rh{};
            rh.Type = D3D12_HEAP_TYPE_READBACK;
            D3D12_RESOURCE_DESC bd{};
            bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            bd.Width = bytes;
            bd.Height = 1;
            bd.DepthOrArraySize = 1;
            bd.MipLevels = 1;
            bd.SampleDesc.Count = 1;
            bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            ID3D12Resource* rb = nullptr;
            ID3D12CommandAllocator* al = nullptr;
            ID3D12GraphicsCommandList* l = nullptr;
            bool good = SUCCEEDED(g.device->CreateCommittedResource(&rh, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb))) &&
                        SUCCEEDED(g.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al))) &&
                        SUCCEEDED(g.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al, nullptr, IID_PPV_ARGS(&l)));
            if (good) {
                auto b0 = transition(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                l->ResourceBarrier(1, &b0);
                l->CopyBufferRegion(rb, 0, r, 0, bytes);
                auto b1 = transition(r, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                l->ResourceBarrier(1, &b1);
                l->Close();
                ID3D12CommandList* ls[] = {l};
                g.queue->ExecuteCommandLists(1, ls);
                const uint64_t v = g.next_fence++;
                g.queue->Signal(g.fence, v);
                g.fence->SetEventOnCompletion(v, g.fence_event);
                WaitForSingleObject(g.fence_event, 5000);
                void* p = nullptr;
                D3D12_RANGE rr{0, bytes};
                if (SUCCEEDED(rb->Map(0, &rr, &p)) && p != nullptr) {
                    std::ofstream(dir + "/" + name, std::ios::binary).write((const char*)p, bytes);
                    D3D12_RANGE wr{0, 0};
                    rb->Unmap(0, &wr);
                    ++ok;
                } else {
                    good = false;
                }
            }
            if (!good) notes += std::string(" ") + name + ":failed";
            if (l) l->Release();
            if (al) al->Release();
            if (rb) rb->Release();
        };
        if (m_dump_albedo) dumpbuf(g.rl_buf, g.rl_bytes, "rl.bin");
        if (m_train_dump) {
            // training sample: what a gap fill sees and what the game then showed (truth files added by the caller)
            dumpt(g.warped, uav_st, "warped");
            dumpt(g.key, uav_st, "key");
            dumpt(g.key2, uav_st, "key2");
            dumpt(in.depth, in.depth_state, "depth");
            dumpt(in.mv, in.mv_state, "mv");
            dumpt(g.heal_tex, uav_st, "heal");
            if (m_dump_age) {   // which history pixel filled each gap pixel, and that copy's code (age, settled) in its alpha
                dumpt(g.index2, uav_st, "index2");
                dumpt(g.hist_c[hb], uav_st, "hist_color");
            }
        } else {
            dumpt(in.hudless, in.hudless_state, "hudless");
            dumpt(in.ui, in.ui_state, "ui");
            dumpt(in.depth, in.depth_state, "depth");
            dumpt(in.mv, in.mv_state, "mv");
            dumpt(g.game_copy, D3D12_RESOURCE_STATE_COPY_DEST, "game");
            if (g.prev_hud != nullptr) dumpt(g.prev_hud, D3D12_RESOURCE_STATE_COPY_DEST, "hudless_this_frame_copy");
            else dumpt(in.hudless, in.hudless_state, "hudless_this_frame_copy");   // (no copy kept: the same picture)
            dumpt(g.warped, uav_st, "warped");
            dumpt(g.out, uav_st, "out");
            dumpt(g.hist_c[ha], uav_st, "hist_prev_color");
            dumpt(g.hist_d[ha], uav_st, "hist_prev_depth");
            dumpt(g.hist_c[hb], uav_st, "hist_color");
            dumpt(g.hist_d[hb], uav_st, "hist_depth");
            dumpt(g.key2, uav_st, "key2");
            dumpt(g.index2, uav_st, "index2");
            dumpt(g.key, uav_st, "key");
            dumpt(g.index_tex, uav_st, "index");
            dumpt(g.sel, uav_st, "sel");
            dumpt(g.fgsel, uav_st, "fgsel");
            dumpt(g.heal_tex, uav_st, "heal");
        }
        std::ofstream f(dir + "/constants.txt");
        auto mat = [&](const char* n, const float* m) {
            f << n;
            for (int i = 0; i < 16; ++i) f << " " << m[i];
            f << "\n";
        };
        f.precision(9);
        f << "frame " << in.frame << "\n";
        f << "out " << rc.out_w << " " << rc.out_h << "\nlow " << rc.low_w << " " << rc.low_h << "\n";
        f << "margin " << (rc.margin & 0xFFFFu) << " " << (rc.margin >> 16) << "\n";
        f << "swing_round " << m_swing_round << "\n";
        f << "learned_heal " << ((m_nn_on && g.nn_ready) ? 1 : 0) << "\n";
        f << "seam_heal " << (m_seam_heal ? ((rc.fill & 16777216u) != 0 ? 2 : 1) : 0) << "\n";
        f << "heal_variant " << (m_heal_sparse ? 4 : 0) << "\n";   // 0 full readings, 3 two-px seam line, 4 that + sparse; 1 / 2 timing tests
        f << "edge_march " << (m_edge_march ? 1 : 0) << "\n";
        f << "smooth_variant " << (m_smooth_plain ? 2 : 0) << "\n";   // 0 log-nits mean, 2 mean in the stored encoding; 1 / 3 timing tests
        f << "warp " << rc.warp << "\nfill " << rc.fill << "\nobj " << rc.obj << "\nresample " << rc.resample << "\nos " << rc.os << "\n";
        f << "forward " << forward << "\nhist_valid_before " << (hist_valid_before ? 1 : 0) << "\n";
        f << "generated " << (real ? 0 : 1) << "\n";
        f << "jitter " << in.jitter[0] << " " << in.jitter[1] << "\nmv_scale " << in.mv_scale[0] << " " << in.mv_scale[1] << "\n";
        f << "near " << in.cam_near << "\nfar " << in.cam_far << "\nfov " << in.cam_fov << "\n";
        {   // the game's scope / dot sight state (port_scope_sight_edit.py): newest push and the one before
            float sp[16], spp[16];
            yoidgen_sl::scope_params(sp, spp);
            f << "scope_visible " << (yoidgen_sl::scope_visible() ? 1 : 0) << "\ndot_ads " << (yoidgen_sl::dot_sight_ads() ? 1 : 0) << "\nscope_params";
            for (float v : sp) f << " " << v;
            f << "\nscope_params_prev";
            for (float v : spp) f << " " << v;
            f << "\n";
            f << "scope_now " << (m_scope_now ? 1 : 0) << "\ndot_now " << (m_dot_now ? 1 : 0) << "\n";
        }
        mat("m", rc.m);
        mat("c2p", rc.c2p);
        mat("p2c", rc.p2c);
        mat("view_to_clip", in.view_to_clip);
        m_dump_status = "dumped " + std::to_string(ok) + "/" + std::to_string(total) + " to " + dir + notes;
        spdlog::info("[Yoidgen] {}", m_dump_status);
    }

    char buf[200];
    snprintf(buf, sizeof(buf), "%s: %llux%u from %ux%u depth", show_game && write_bb ? "comparing (game frame)" : "running",
             (unsigned long long)bbd.Width, bbd.Height, rc.low_w, rc.low_h);
    m_status = buf;
    return true;
}

// ------------------------------------------------------------------------------------------------ overscan experiment
// A: make the engine render the main scene view larger than the window; B: widen the main camera's projection
// by the same factor. Which combination gives a centre crop at full sharpness is what this experiment finds out.

float YoidgenWarp::overscan_factor() const {
    return m_enabled && m_overscan && !m_os_view && m_os_applied_pct > 0.f ? 1.f + 2.f * m_os_applied_pct * 0.01f : 1.f;
}

// View overscan: the margin comes from a wider view at the SAME render size (no extra pixels to path trace; the
// visible centre has fewer pixels instead), and only as wide as the camera's current speed needs - none at rest.
// The factor therefore changes from frame to frame, and every frame is warped with the factor it was rendered with.
// Game thread, once per game frame (on_present): the factor for the next frame the game renders.
void YoidgenWarp::update_view_overscan() {
    {   // the game's scope replaced (port_scope_replace_edit.py)
        yoidgen_sl::set_scope_replace(m_enabled && m_scope_replace ? (1 | (m_scope_layer_off ? 2 : 0)) : 0);   // 2: layer off (port_scope_transition_edit.py)
        const bool up = m_enabled && m_scope_replace && yoidgen_sl::scope_visible();
        const float ls = up ? yoidgen_sl::scope_lens_scale() : 0.f;
        m_scope_zoom = ls > 0.1f ? std::clamp(ls * m_scope_lens_k, 1.f, 8.f) : 1.f;
        m_scope_ring_now = up;
    }
    // The new factor is handed to the game at the start of its next frame (on_pre_application_entry), never in the
    // middle of one: a frame whose parts saw two different views showed as a one-frame zoom.
    const bool latched = yoidgen_sl::now_seconds() - m_os_latch_t.load() < 0.5;
    if (!(m_enabled && m_overscan && m_os_view)) {
        m_os_next = 1.f;
        if (!latched) m_os_cur = 1.f;
        m_os_hold = 0;
        return;
    }
    // third-person aiming: its own (larger) cap - the wall that ends up behind Leon's shoulder comes in from the left
    // edge, and only a wide margin sees it first (port_aim_margin_edit.py)
    // a scope up (game state, port_scope_sight_edit.py): no margin - its picture is drawn to the rendered frame's size
    // and the crop magnified it
    m_scope_now = m_scope_auto && yoidgen_sl::scope_visible();
    if (m_scope_now) {
        m_os_next = 1.f;
        if (!latched) m_os_cur = 1.f;
        m_os_hold = 0;
        return;
    }
    const bool aim3p = m_os_aim_pct > 0.f && yoidgen_sl::cam_aim_3p();
    m_os_aim_now = aim3p;
    const float pmax = std::clamp(aim3p ? (std::max)(m_os_aim_pct, m_overscan_pct) : m_overscan_pct, 0.f, 25.f) * 0.01f;
    float p = pmax;
    if (m_os_dynamic) {
        // margin per side = m_os_gain frames of camera motion, in steps of 0.5% (few distinct views for DLSS, and
        // each step is told apart by its projection); up at once, down one step at a time after 20 calm frames
        const float floor_p = std::clamp(std::round(m_os_floor_pct * 0.01f / 0.005f) * 0.005f, 0.f, pmax);   // the margin at rest
        float want = std::clamp(std::ceil(m_os_gain * m_os_motion.load() / 0.005f - 0.5f) * 0.005f, floor_p, pmax);
        const float cur = (m_os_next.load() - 1.f) * 0.5f;
        // at rest a margin only starts for a real turn (1% or more): idle sway and a walking camera's bob stay without
        if (cur < floor_p + 0.0025f && want < floor_p + 0.01f) want = floor_p;
        if (want >= cur - 1e-5f) {
            p = std::max(want, 0.f);
            m_os_hold = 0;
        } else if (++m_os_hold > 20) {
            p = std::max(cur - 0.005f, want);
        } else {
            p = cur;
        }
    }
    p = std::round(p / 0.005f) * 0.005f;
    m_os_next = 1.f + 2.f * p;
    if (!latched) m_os_cur = m_os_next.load();   // (the frame-start callback is not coming: apply it here, as before)
}

// Game's main thread, start of its frame (before it builds the frame's camera): the frame's overscan factor.
void YoidgenWarp::on_pre_application_entry(void* entry, const char* name, size_t hash) {
    if (name == nullptr || strcmp(name, "UpdateHID") != 0) return;
    m_os_cur = m_os_next.load();
    m_os_latch_t = yoidgen_sl::now_seconds();
    yoidgen_sl::limiter_frame_start();   // (only when Reflex's sleep could not be hooked: the cap's wait, before input is read)
}

// The overscan factor the frame `in` was rendered with (and the frame before it, for prev). Pixel overscan: the fixed
// factor. View overscan: found by the frame's own projection, which the projection hook noted with its factor.
float YoidgenWarp::frame_os(const yoidgen_sl::FrameInputs& in, float* prev) {
    if (!m_os_view) {
        const float f = overscan_factor();
        if (prev != nullptr) *prev = f;
        return f;
    }
    std::scoped_lock _{m_os_mtx};
    float f = 0.f;
    for (auto& e : m_os_frames) if (e.f > 0.f && e.frame == in.frame) f = e.f;
    if (f <= 0.f) {
        const float key = in.view_to_clip[0];
        const int n = (int)m_os_keys.size();
        for (int i = 0; i < n && f <= 0.f; ++i) {
            const auto& e = m_os_keys[(m_os_key_n + n - 1 - i) % n];   // newest first
            if (e.f > 0.f && std::abs(e.key - key) <= 2e-4f * std::abs(key)) f = e.f;
        }
        if (f > 0.f) ++m_os_hits;
        else { ++m_os_misses; f = m_enabled && m_overscan ? m_os_cur.load() : 1.f; }
        m_os_frames[m_os_frame_n] = {in.frame, f};
        m_os_frame_n = (m_os_frame_n + 1) % (int)m_os_frames.size();
    }
    if (prev != nullptr) {
        *prev = f;
        for (auto& e : m_os_frames) if (e.f > 0.f && e.frame + 1 == in.frame) *prev = e.f;
    }
    return f;
}

// Camera counterpart of the shader's motion_trust: from the camera's last two frame-to-frame motions (18 points at two
// depths), how far its motion may be continued: 1 while it keeps or gains speed, the speed ratio while it slows, 0 when
// it turns back. A scripted lean (picking someone up) eases in and out; continued at full speed it overshot.
float YoidgenWarp::camera_trust(const yoidgen_sl::FrameInputs& in) {
    float k = 1.f;
    if (m_motion_trust && m_c2p_prev_frame != 0 && m_c2p_prev_frame + 1 == in.frame && m_c2p_cur_frame == in.frame) {
        double sd = 0, sp = 0, sn = 0;
        auto disp = [](const float* m, float x, float y, float z, double& dx, double& dy) {
            const float c[4]{x, y, z, 1.f};
            float o[4]{};
            for (int j = 0; j < 4; ++j)
                for (int i = 0; i < 4; ++i) o[j] += c[i] * m[i * 4 + j];
            if (o[3] <= 1e-6f) return false;
            dx = o[0] / o[3] - x;
            dy = o[1] / o[3] - y;
            return true;
        };
        for (const float x : {-0.6f, 0.f, 0.6f})
            for (const float y : {-0.6f, 0.f, 0.6f})
                for (const float z : {1e-5f, 0.05f}) {
                    double nx, ny, px, py;
                    if (!disp(m_c2p_cur, x, y, z, nx, ny) || !disp(m_c2p_prev, x, y, z, px, py)) continue;
                    sd += nx * px + ny * py;
                    sp += px * px + py * py;
                    sn += nx * nx + ny * ny;
                }
        if (sn > 3e-7 && sp > 3e-7) k = (float)std::clamp(sd / (std::max)(sp, std::sqrt(sp * sn)), 0.0, 1.0);
    }
    m_cam_trust_shown = k;
    return k;
}

// clip -> previous clip as if both frames had been rendered with this frame's view: a change of the overscan factor
// between them shows up in the game's matrix as a zoom, which is neither camera motion to continue nor to split.
// Whether the game's matrix contains that zoom at all is read off the matrix itself (its x/y scale is f/fp with the
// zoom, 1 without; a real turn changes it by far less than one margin step). true_out: the matrix between the two
// frames as they were actually rendered (for the history, which lives in the frames' own views).
void YoidgenWarp::same_view_c2p(const yoidgen_sl::FrameInputs& in, float out[16], float* true_out) {
    memcpy(out, in.clip_to_prev_clip, sizeof(float) * 16);
    if (true_out != nullptr) memcpy(true_out, in.clip_to_prev_clip, sizeof(float) * 16);
    float fp = 1.f;
    const float f = frame_os(in, &fp);
    if (f > 0.f && fp > 0.f && std::abs(fp - f) > 1e-5f) {
        const float r = fp / f;
        const float s = 0.5f * (out[0] + out[5]);
        const bool has_zoom = std::abs(s * r - 1.f) < std::abs(s - 1.f);
        if (has_zoom) {
            for (int i = 0; i < 4; ++i) { out[i * 4 + 0] *= r; out[i * 4 + 1] *= r; }
        } else if (true_out != nullptr) {
            for (int i = 0; i < 4; ++i) { true_out[i * 4 + 0] /= r; true_out[i * 4 + 1] /= r; }
        }
        if (in.frame != m_os_zoom_frame) {
            m_os_zoom_frame = in.frame;
            ++(has_zoom ? m_os_zoom_yes : m_os_zoom_no);
        }
    }
}

void YoidgenWarp::on_view_get_size(REManagedObject* scene_view, float* result) {
    if (overscan_factor() <= 1.f || scene_view == nullptr || scene_view != sdk::get_main_view()) return;
    const float w = (float)m_bb_w, h = (float)m_bb_h;   // the window's back buffer (measured at present)
    if (w < 64.f || h < 64.f) return;
    const float f = overscan_factor();
    sdk::via::sv_size_w(scene_view) = std::round(w * f);
    sdk::via::sv_size_h(scene_view) = std::round(h * f);
    if (result != nullptr) {
        result[0] = std::round(w * f);
        result[1] = std::round(h * f);
    }
}

void YoidgenWarp::on_camera_get_projection_matrix(REManagedObject* camera, Matrix4x4f* result) {
    if (result == nullptr || camera == nullptr) return;
    if (const float z = m_scope_zoom.load(); z > 1.f && camera == (REManagedObject*)sdk::get_primary_camera()) {
        (*result)[0][0] *= z;   // the game's scope replaced: its lens magnification, rendered (port_scope_replace_edit.py)
        (*result)[1][1] *= z;
    }
    const bool view = m_os_view && m_enabled && m_overscan;
    const float f = view ? m_os_cur.load() : overscan_factor();
    if ((f <= 1.f && !view) || camera != (REManagedObject*)sdk::get_primary_camera()) return;
    (*result)[0][0] /= f;
    (*result)[1][1] /= f;
    if (view) {   // which factor belongs to this projection (the frame is warped later, by another thread)
        std::scoped_lock _{m_os_mtx};
        const float key = (*result)[0][0];
        const int n = (int)m_os_keys.size();
        const auto& last = m_os_keys[(m_os_key_n + n - 1) % n];
        if (last.f != f || last.key != key) {
            m_os_keys[m_os_key_n] = {key, f};
            m_os_key_n = (m_os_key_n + 1) % n;
        }
    }
}

void YoidgenWarp::start_recording() {
    if (m_rec || !m_gpu || m_gpu->thumb == nullptr) {
        m_rec_status = m_gpu && m_gpu->thumb ? "already recording" : "start Yoidgen first (no output yet)";
        return;
    }
    auto R = std::make_unique<Recorder>();
    char stamp[64];
    const std::time_t now = std::time(nullptr);
    std::tm tmv{};
    localtime_s(&tmv, &now);
    std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &tmv);
    R->dir = std::string(m_rec_root) + "/yoidgen_rec_" + stamp;
    std::error_code ec;
    std::filesystem::create_directories(R->dir, ec);
    R->csv.open(R->dir + "/frames.csv");
    if (!R->csv) { m_rec_status = "cannot write to " + R->dir; return; }
    R->csv << "t_ms,kind,gen,frame,input_age_ms,write_bb,warp_mode,mouse,latched,fov,mouse_ok,why,anchored,k_yaw,k_pitch,base_x,base_y,"
              "dx,dy,turn_yaw_deg,turn_pitch_deg,pivot_d,pivot_s,pivot_h,alpha,obj,cam_px,cam_py,cam_pz,cam_yaw,cam_pitch,"
              "total_x,total_y,overscan,image,gpu_dx,gpu_dy,gpu_yaw_deg,gpu_pitch_deg\n";
    {
        std::ofstream meta(R->dir + "/settings.txt");
        const auto p = yoidgen_sl::input_probe();
        meta << "overscan_pct " << m_os_applied_pct << "\nmouse " << m_late_warp << "\nmouse_gen " << m_mouse_gen << "\ngen_sample " << 1 << "\nlate_latch " << m_late_latch << "\nfg " << m_fg
             << "\nfg_mult " << m_fg_mult << "\nobjects " << m_objects << "\nhistory " << m_history << "\npivot_manual " << m_pivot_manual
             << "\ntiming_delta_ms " << p.fit_delta_ms << "\nfit_k_yaw " << p.fit_k_yaw << "\nfit_k_pitch " << p.fit_k_pitch
             << "\nimage_every " << m_rec_every << "\nimage_size " << m_gpu->width << "x" << (m_gpu->height / 2)
             << " (left: output, right: game frame)\n";
    }
    auto& g = *m_gpu;
    const auto td = g.thumb->GetDesc();
    UINT rows = 0;
    UINT64 row_size = 0, total = 0;
    g.device->GetCopyableFootprints(&td, 0, 1, 0, &R->fp, &rows, &row_size, &total);
    R->tw = (UINT)td.Width;
    R->th = td.Height;
    R->latch_offset = (total + 511) & ~UINT64(511);
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = R->latch_offset + 256;
    bd.Height = 1;
    bd.DepthOrArraySize = 1;
    bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    R->slots.resize(24);
    for (auto& sl : R->slots) {
        if (FAILED(g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&sl.rb)))) {
            m_rec_status = "could not allocate readback buffers";
            for (auto& x : R->slots) if (x.rb) x.rb->Release();
            return;
        }
    }
    R->fence = g.fence;
    R->every = std::max(1, m_rec_every);
    R->until = yoidgen_sl::now_seconds() + m_rec_seconds;
    m_rec_t0 = yoidgen_sl::now_seconds();
    R->active = true;
    auto* raw = R.get();
    R->worker = std::thread([raw] { raw->run(); });
    m_rec_status = "recording to " + R->dir;
    m_rec = std::move(R);
}

void YoidgenWarp::finish_recording(bool wait) {
    if (!m_rec) return;
    auto& R = *m_rec;
    R.active = false;
    {
        std::scoped_lock _{R.m};
        R.stop = true;
    }
    R.cv.notify_all();
    if (!wait && !R.done) return;   // check again next frame
    if (R.worker.joinable()) R.worker.join();
    char b[300];
    snprintf(b, sizeof(b), "saved %llu frames, %llu images (%llu dropped) to %s", (unsigned long long)R.frames, (unsigned long long)R.images,
             (unsigned long long)R.dropped, R.dir.c_str());
    m_rec_status = b;
    spdlog::info("[Yoidgen] recorder: {}", m_rec_status);
    for (auto& sl : R.slots) if (sl.rb) sl.rb->Release();
    m_rec.reset();
}

void YoidgenWarp::record_frame(const yoidgen_sl::FrameInputs& in, uint32_t warp_mode, float obj, bool real, bool write_bb, float forward,
                               bool mouse, bool latched, int slot, uint64_t fence) {
    auto& R = *m_rec;
    const double now = yoidgen_sl::now_seconds();
    int64_t tx = 0, ty = 0;
    yoidgen_sl::mouse_totals(tx, ty);
    const auto& mf = m_last_mf;
    const double cam_yaw = std::atan2((double)in.cam_fwd[0], (double)in.cam_fwd[2]) * 57.29577951;
    const double cam_pitch = std::asin(std::clamp((double)in.cam_fwd[1], -1.0, 1.0)) * 57.29577951;
    char b[1200];
    snprintf(b, sizeof(b),
             "%.3f,%s,%.3f,%u,%.3f,%d,%u,%d,%d,%.2f,%d,%s,%d,%.7f,%.7f,%.3f,%.3f,%.3f,%.3f,%.5f,%.5f,%.4f,%.4f,%.4f,%.3f,%.3f,"
             "%.4f,%.4f,%.4f,%.5f,%.5f,%lld,%lld,%.3f,%lld",
             (now - m_rec_t0) * 1000.0, real ? "real" : "gen", forward, in.frame, in.input_time > 0 ? (now - in.input_time) * 1000.0 : -1.0,
             write_bb ? 1 : 0, warp_mode, mouse ? 1 : 0, latched ? 1 : 0, mf.fov_deg, mf.ok ? 1 : 0, mf.ok ? "" : mf.why, mf.anchored ? 1 : 0,
             mf.k_yaw, mf.k_pitch, mf.base_x, mf.base_y, mf.dx, mf.dy, m_last_mouse_deg[0], m_last_mouse_deg[1], mf.pivot_d, mf.pivot_s,
             mf.pivot_h, forward, obj, in.cam_pos[0], in.cam_pos[1], in.cam_pos[2], cam_yaw, cam_pitch, (long long)tx, (long long)ty,
             frame_os(in), slot >= 0 ? (long long)R.images : -1LL);
    Recorder::Job j{slot, fence, slot >= 0 ? R.images : 0, b};
    if (slot >= 0) ++R.images;
    ++R.frames;
    {
        std::scoped_lock _{R.m};
        R.q.push_back(std::move(j));
    }
    R.cv.notify_one();
}

void YoidgenWarp::note_lock_wait(double s) {   // with m_gpu_mtx held
    const double t = yoidgen_sl::now_seconds();
    m_lockw_ema = m_lockw_ema * 0.95 + s * 0.05;
    if (s > m_lockw_max) m_lockw_max = s;
    if (t - m_lockw_t > 1.0) { m_lockw_max_shown = m_lockw_max; m_lockw_max = 0.0; m_lockw_t = t; }
}

void YoidgenWarp::note_game_hold(double s) {   // with m_gpu_mtx held
    const double t = yoidgen_sl::now_seconds();
    m_hold_ema = m_hold_ema * 0.95 + s * 0.05;
    if (s > m_hold_max) m_hold_max = s;
    if (t - m_hold_t > 1.0) { m_hold_max_shown = m_hold_max; m_hold_max = 0.0; m_hold_t = t; }
}

void YoidgenWarp::lat_event(double t_sample, double t_shown) {   // readout M (port_lat_move_edit.py)
    if (!m_lat_overlay || t_sample <= 0.0 || t_shown <= t_sample || t_shown - t_sample > 0.3) return;
    std::scoped_lock _{m_lat_mtx};
    m_lat_ev.emplace_back(t_sample, t_shown);
    while (!m_lat_ev.empty() && (m_lat_ev.size() > 4096 || t_sample - m_lat_ev.front().first > 3.0)) m_lat_ev.pop_front();
}
// a movement -> the first frame that sampled it, shown; averaged over when the movement happens (last 2 s, every 0.25 s)
double YoidgenWarp::lat_move_ms() {
    const double tn = yoidgen_sl::now_seconds();
    if (tn - m_lat_move_calc_t < 0.25) return m_lat_move_ms;
    m_lat_move_calc_t = tn;
    std::vector<std::pair<double, double>> v;
    {
        std::scoped_lock _{m_lat_mtx};
        for (const auto& e : m_lat_ev) if (tn - e.first < 2.0) v.push_back(e);
    }
    std::sort(v.begin(), v.end());
    // one entry per sample (frames sharing a sample: the first shown), samples strictly later than the previous
    std::vector<std::pair<double, double>> s;
    for (const auto& e : v) {
        if (!s.empty() && e.first - s.back().first < 0.0002) { s.back().second = (std::min)(s.back().second, e.second); continue; }
        s.push_back(e);
    }
    double num = 0.0, den = 0.0;
    for (size_t i = 1; i < s.size(); ++i) {
        const double gap = s[i].first - s[i - 1].first, age = s[i].second - s[i].first;
        if (gap <= 0.0 || gap > 0.1) continue;   // (a pause or the menu: not a frame gap)
        num += gap * gap * 0.5 + gap * age;
        den += gap;
    }
    m_lat_move_ms = den > 0.05 ? num / den * 1000.0 : 0.0;
    return m_lat_move_ms;
}

void YoidgenWarp::rx_tick() {   // Reflex A/B (port_reflex_ab_edit.py): a 10 s measurement ends
    if (m_rx_until <= 0.0 || yoidgen_sl::now_seconds() < m_rx_until) return;
    std::vector<double> v;
    {
        std::scoped_lock _{m_rx_mtx};
        for (const auto& [t, a] : m_rx_age) if (t >= m_rx_from && t <= m_rx_until) v.push_back(a);
    }
    const double span = m_rx_until - m_rx_from;
    double gpu = -1.0, gspan = 0.0;
    yoidgen_sl::gpu_util_avg(m_rx_from, gpu, gspan);
    m_rx_from = m_rx_until = 0.0;
    if (v.size() < 10) { m_rx_last = "too few real frames (is Yoidgen on and the present thread live?)"; return; }
    std::sort(v.begin(), v.end());
    double sum = 0.0;
    for (double a : v) sum += a;
    const auto rx = yoidgen_sl::reflex_info();
    static const char* rmodes[] = {"off", "on", "on+boost"};
    char b[400];
    snprintf(b, sizeof(b), "mode %d, generation %s x%d, game %.1f fps, GPU %.0f %%, Reflex: game set %s, Yoidgen %s | input sample -> real frame presented: mean %.2f, median %.2f, p95 %.2f, max %.2f ms (%zu frames)",
             mode_now(), m_fg ? "on" : "off", m_fg ? m_fg_mult : 1, v.size() / span, gpu, rx.mode < 3 ? rmodes[rx.mode] : "?",
             m_reflex_auto_off ? "switched it off" : "left it as set", sum / v.size(), v[v.size() / 2], v[(v.size() * 95) / 100], v.back(), v.size());
    m_rx_last = b;
    spdlog::info("[Yoidgen] Reflex A/B: {}", m_rx_last);
}

void YoidgenWarp::on_present() {
    std::scoped_lock gpu_lock{m_gpu_mtx};
    update_view_overscan();
    rx_tick();
    struct HoldTimer {
        YoidgenWarp* w;
        double t0;
        ~HoldTimer() { w->note_game_hold(yoidgen_sl::now_seconds() - t0); }
    } hold_timer{this, yoidgen_sl::now_seconds()};
    {
        // keys (Keys list; port_beta_ui_edit.py): from kKeyDiagFirst on only while extra diagnostics is on
        const bool dg = m_diag;
        auto dkey = [&](int i) { const bool h = key_hit(m_keys[i]); return h && dg; };   // (always read: no stale press later)
        if (dkey(kKeyFlightLog)) yoidgen_present::dump_flight_log();
        if (dkey(kKeyDump)) m_dump_request = true;
        if (key_hit(m_keys[kKeyModeGen])) press_mode(2);
        if (key_hit(m_keys[kKeyModeLate])) press_mode(3);
        if (dkey(kKeyRecord)) {
            if (m_rec) finish_recording(false);
            else start_recording();
        }
        if (key_hit(m_keys[kKeyModeLateGen])) press_mode(1);
        if (key_hit(m_keys[kKeyEnable])) m_enabled = !m_enabled;
        auto_mode_tick();
        if (dkey(kKeyView)) m_view = (m_view + 1) % kViewCount;
        if (dkey(kKeyWarpTest)) m_warp = (m_warp + 1) % kWarpCount;
        yoidgen_sl::probe_key((dkey(kKeyProbeDump) ? 1 : 0) | (dkey(kKeyProbeCapture) ? 2 : 0) | (dkey(kKeyProbeTrace) ? 4 : 0));
        // ground-truth dump / burst (while recording a swing: mark a dump there instead)
        if (dkey(kKeyBurst)) {
            if (yoidgen_sl::swing_recording()) yoidgen_sl::swing_mark();
            else { m_burst_left = m_burst_frames; m_gt_request = true; }   // burst: this frame and the next ones in a row
        }
        if (dkey(kKeyGtDump)) {
            if (yoidgen_sl::swing_recording()) yoidgen_sl::swing_mark();
            else m_gt_request = true;
        }
        if (dkey(kKeySwingMark) && yoidgen_sl::swing_recording()) yoidgen_sl::swing_mark();
        // repeatable swings: record the mouse start / stop, run / stop the A/B rounds
        const bool scr_hit = dkey(kKeySwingRecord), pause_hit = dkey(kKeySwingRounds);
        if (scr_hit && m_swing_round < 0 && !yoidgen_sl::swing_replaying()) {
            if (yoidgen_sl::swing_recording()) {
                yoidgen_sl::swing_record(false);
                const auto si = yoidgen_sl::swing_info();
                const bool saved = yoidgen_sl::swing_save("yoidgen_swing.bin");
                m_swing_status = "recorded " + std::to_string(si.length).substr(0, 5) + " s, " + std::to_string(si.events) + " mouse moves, " +
                                 std::to_string(si.marks) + " dump marks" + (saved ? " (saved to yoidgen_swing.bin)" : " (could not save)");
            } else {
                yoidgen_sl::swing_record(true);
                m_swing_status = "recording the mouse (starts at the first move): swing, End to mark a dump, Page Up to stop";
            }
        }
        if (pause_hit) {
            if (m_swing_round >= 0) {
                m_swing_round = -1;
                yoidgen_sl::swing_replay_stop();
                m_swing_status = "rounds stopped";
            } else if (!yoidgen_sl::swing_recording()) {
                if (yoidgen_sl::swing_info().events == 0) yoidgen_sl::swing_load("yoidgen_swing.bin");
                if (yoidgen_sl::swing_info().events == 0) {
                    m_swing_status = "nothing recorded yet (Page Up)";
                } else {
                    m_swing_round = 0;
                    m_swing_phase = 0;
                    m_swing_t = yoidgen_sl::now_seconds() + m_swing_delay;
                    swing_round_settings(0);
                }
            }
        }
        if (yoidgen_sl::swing_take_marks() > 0) m_gt_request = true;   // the replay reached a dump mark
        if (m_swing_round >= 0) {
            const double now = yoidgen_sl::now_seconds();
            if (m_swing_phase == 0 && now >= m_swing_t) {
                if (yoidgen_sl::swing_replay_start()) m_swing_phase = 1;
                else { m_swing_round = -1; m_swing_status = "replay could not start"; }
            } else if (m_swing_phase == 1 && !yoidgen_sl::swing_replaying() && m_swing_return) {
                m_swing_phase = 2;                           // a moment for the last dump, then the way back
                m_swing_t = now + 0.5;
            } else if (m_swing_phase == 2 && now >= m_swing_t) {
                if (yoidgen_sl::swing_replay_start(true)) m_swing_phase = 3;
                else { m_swing_round = -1; m_swing_status = "replay back could not start"; }
            } else if ((m_swing_phase == 1 || m_swing_phase == 3) && !yoidgen_sl::swing_replaying()) {
                if (++m_swing_round >= m_swing_rounds) {
                    m_swing_round = -1;
                    m_swing_status = "rounds done";
                } else {
                    swing_round_settings(m_swing_round);
                    m_swing_phase = 0;
                    m_swing_t = now + m_swing_delay;
                }
            }
            if (m_swing_round >= 0 && m_swing_what == 4)
                m_swing_status = "round " + std::to_string(m_swing_round + 1) + " of " + std::to_string(m_swing_rounds) + " (plain repeat): " +
                                 (m_swing_phase == 0 ? "starting" : m_swing_phase == 1 ? "replaying" : "going back to the start");
            else if (m_swing_round >= 0)
                m_swing_status = "round " + std::to_string(m_swing_round + 1) + " of " + std::to_string(m_swing_rounds) + " (" +
                                 (m_swing_round % 2 == 0 ? "A" : "B") + (m_swing_what == 1 ? std::string(", learned heal ") + (m_nn_on ? "on" : "off") + ", margins " : m_swing_what == 2 ? std::string(", seam heal ") + (m_seam_heal ? "on" : "off") + ", margins " : m_swing_what == 3 ? std::string(", seam heal ") + (m_seam_far ? "far-weighted" : "uniform") + ", margins " : std::string(", margins ")) + std::to_string(m_margin_solid) + "/" +
                                 std::to_string(m_margin_hair) + "): " + (m_swing_phase == 0 ? "starting" : m_swing_phase == 1 ? "replaying" : "going back to the start");
        }
    }
    // Reflex's low-latency pacing slows the game (60 -> ~51 fps) when it sees the generated frames' presents
    {
        const bool gen_active = m_enabled && yoidgen_present::live() && m_fg;
        // also without generated frames: Reflex held the game near 90 fps with the GPU at 60% (training samples; late
        // warp only, PresentMon 261129-234106: 13 ms cadence, GPU busy 7.1 ms + waiting 6 ms) - whenever our thread
        // presents the game's frames (port_lw_reflex_resize_edit.py)
        m_reflex_auto_off = m_reflex_off_with_fg && ((m_enabled && yoidgen_present::live()) || (m_train && m_enabled));
        const int mode = m_reflex_auto_off ? 0 : m_test_reflex_mode - 1;
        yoidgen_sl::set_reflex_override(mode, m_test_reflex_limit == 1 ? 0 : -1);   // no-op unless it changed

        // frame cap: output cap / frames per game frame = the game's pace; the display's refresh (checked every 2 s)
        const double now = yoidgen_sl::now_seconds();
        if (now - m_refresh_checked > 2.0) {
            m_refresh_checked = now;
            refresh_bg_start();
            double hz = g_refresh_bg_hz.load();
            if (hz <= 0.0 && m_refresh_hz <= 0.0) hz = query_refresh_hz(g_framework->get_d3d12_hook()->get_swap_chain());   // first time only
            if (hz > 0.0) m_refresh_hz = hz;
        }
        // Pacing cleanup build: what measured as no help is off, what is structural is on; neither has a control.
        m_ahead_gen = m_two_stage = false;
        m_present_ahead_ms = m_real_spin_ms = 0.f;
        m_test_reflex_mode = m_test_reflex_limit = 0;
        m_even_pacing = m_real_after_done = m_refresh_guard = true;
        // one schedule (A/B on 2026-11-10: with front edge on, the other switches made no measurable difference)
        m_limiter_on = m_sl_gate = m_flip_first = m_anchor_beat = m_beat_creep = m_front_edge = true;
        m_reflex_off_with_fg = !(m_diag && m_rx_keep);   // (Reflex A/B test: port_reflex_ab_edit.py)
        m_limiter_follow = false;
        m_gpu_hold_ms = 0.f;      // (holding the game's GPU work around the flip measured worse: 10.4% vs 3.2% at 2 ms)
        m_fe_target_ms = 0.4f;    // front edge as measured in the A/B (0.4 / 0.6 / 1.0 made no difference)
        yoidgen_present::set_gpu_hold(m_gpu_hold_ms);
        yoidgen_present::set_beat_creep(m_beat_creep);
        yoidgen_present::set_refresh_period(m_refresh_hz > 0.0 ? 1.0 / m_refresh_hz : 0.0);
        yoidgen_present::set_refresh_guard(m_refresh_guard && !m_uncapped);
        yoidgen_present::set_uncapped(m_uncapped);
        yoidgen_present::set_sl_gate(m_sl_gate);
        yoidgen_present::set_flip_first(m_flip_first);
        yoidgen_present::set_anchor_beat(m_anchor_beat);
        yoidgen_present::set_limiter_follow(m_limiter_on && m_limiter_follow, double(m_limiter_margin_ms) * 0.001);
        yoidgen_present::set_two_stage(m_two_stage && m_nn_on);
        yoidgen_present::set_present_ahead(m_present_ahead_ms);
        yoidgen_present::set_present_ahead_gen(m_ahead_gen);
        yoidgen_present::set_real_spin(m_real_spin_ms, m_real_flip_delay_ms);
        yoidgen_present::set_real_after_done(m_real_after_done);
        if (!std::exchange(m_meter_init, true)) yoidgen_present::set_flip_meter(2);   // flip metering on by default (RTX 50)
        if (m_diag_applied != int(m_diag)) {   // extra diagnostics: the flight recorder runs and the probe shows only with it
            m_diag_applied = int(m_diag);
            yoidgen_present::set_flight(m_diag);
            yoidgen_sl::set_diag(m_diag);
        }
        // Yoidgen off = vanilla (2026-11-29): the game's DLSS-G runs (it is held off only while Yoidgen is on), gets its
        // own flip metering back, and the present thread passes frames straight through. This is the DLSS-G compare.
        if (!m_vanilla_set || m_enabled != m_vanilla_prev) {
            m_vanilla_set = true;
            m_vanilla_prev = m_enabled;
            yoidgen_sl::set_force_fg_off(m_enabled || m_dlssg_hold);
            if (!m_enabled) {
                if (const int fm = yoidgen_present::flip_meter(); fm != 0) m_meter_back = fm;
                yoidgen_present::set_flip_meter(0);
            } else if (m_meter_back != 0) {
                yoidgen_present::set_flip_meter(m_meter_back);
            }
        }
        if (m_dlssg_hold != m_dlssg_hold_prev) {   // diagnostics: DLSS-G held off with Yoidgen off as well
            m_dlssg_hold_prev = m_dlssg_hold;
            yoidgen_sl::set_force_fg_off(m_enabled || m_dlssg_hold);
        }
        yoidgen_present::set_passthrough(!m_enabled);   // Yoidgen off: real frames straight through, as vanilla (DLSS-G or not)
        {   // auto resize: Alt+Enter twice, as the user would, once the game has run a while (port_auto_resize_edit.py)
            const double now = yoidgen_sl::now_seconds();
            if ((m_ar_step == 1 || m_ar_step == 3) && (!m_auto_resize || !m_present_thread)) {
                INPUT up[2]{};   // a press in progress: release it before stopping
                for (auto& i : up) { i.type = INPUT_KEYBOARD; i.ki.dwFlags = KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP; }
                up[0].ki.wScan = 0x1C;
                up[1].ki.wScan = 0x38;
                SendInput(2, up, sizeof(INPUT));
                m_ar_step = 0;
            }
            if (!m_auto_resize || !m_present_thread || (yoidgen_present::live() && m_ar_step == 0)) {   // (a started sequence finishes)
                m_ar_first = 0.0;
                m_ar_step = 0;
                m_ar_tries = 0;
                if (yoidgen_present::live() && !m_ar_status.empty() && m_ar_status.rfind("switched on", 0) != 0) m_ar_status = "switched on";
            } else if (m_auto_resize && (m_ar_step != 0 || !g_framework->is_drawing_ui())) {   // (the menu only blocks a new press)
                if (m_ar_first <= 0.0) m_ar_first = now;
                DWORD pid = 0;
                HWND fg = GetForegroundWindow();
                if (fg != nullptr) GetWindowThreadProcessId(fg, &pid);
                const bool focused = fg != nullptr && pid == GetCurrentProcessId();
                auto keys = [](bool down) {   // Alt + Enter by scan code (raw input readers need it), press or release
                    INPUT in[2]{};
                    for (auto& i : in) {
                        i.type = INPUT_KEYBOARD;
                        i.ki.dwFlags = KEYEVENTF_SCANCODE | (down ? 0u : KEYEVENTF_KEYUP);
                    }
                    in[0].ki.wScan = down ? 0x38 : 0x1C;   // down: Alt then Enter; up: Enter then Alt
                    in[1].ki.wScan = down ? 0x1C : 0x38;
                    SendInput(2, in, sizeof(INPUT));
                };
                // the window mode (RE9: borderless window or windowed): title bar, covers its monitor, client size
                auto window_mode = [&]() -> uint64_t {
                    if (fg == nullptr) return 0;
                    const LONG st = GetWindowLongW(fg, GWL_STYLE);
                    RECT wr{}, cr{};
                    GetWindowRect(fg, &wr);
                    GetClientRect(fg, &cr);
                    MONITORINFO mi{sizeof(mi)};
                    GetMonitorInfoW(MonitorFromWindow(fg, MONITOR_DEFAULTTONEAREST), &mi);
                    const bool covers = wr.left <= mi.rcMonitor.left && wr.top <= mi.rcMonitor.top && wr.right >= mi.rcMonitor.right && wr.bottom >= mi.rcMonitor.bottom;
                    return uint64_t((st & WS_CAPTION) == WS_CAPTION) | (uint64_t(covers) << 1) |
                           (uint64_t(uint32_t(cr.right - cr.left) & 0xFFFFu) << 8) | (uint64_t(uint32_t(cr.bottom - cr.top) & 0xFFFFu) << 24);
                };
                auto borderless = [](uint64_t m) { return (m & 1u) == 0 && (m & 2u) != 0; };   // no title bar, covers its monitor
                // steps: 0 waiting, 1 first press held, 2 settling, 3 second (or third) press held, 4 settling -> back to 0
                if (m_ar_step == 0 && m_ar_tries < 2 && focused && !yoidgen_present::live() && now - m_ar_first > 10.0 && now >= m_ar_next) {
                    m_ar_mode0 = window_mode();
                    keys(true);
                    m_ar_step = 1;
                    m_ar_t = now;
                    ++m_ar_tries;
                    m_ar_status = "Alt+Enter (attempt " + std::to_string(m_ar_tries) + ")";
                } else if (m_ar_step == 1 && now - m_ar_t > 0.15) {
                    keys(false);
                    m_ar_step = 2;
                    m_ar_t = now;
                } else if (m_ar_step == 2 && now - m_ar_t > 1.5) {
                    if (yoidgen_present::live() && borderless(window_mode())) {
                        m_ar_step = 0;   // running in borderless: one press was enough
                        m_ar_status = "switched on with one Alt+Enter (borderless)";
                    } else if (focused) {   // the mode changed (or still not running): the second press puts it back
                        keys(true);
                        m_ar_step = 3;
                        m_ar_t = now;
                    }
                } else if (m_ar_step == 3 && now - m_ar_t > 0.15) {
                    keys(false);
                    m_ar_step = 4;
                    m_ar_t = now;
                } else if (m_ar_step == 4 && now - m_ar_t > 1.5 && yoidgen_present::live() && !borderless(window_mode()) && !m_ar_third && focused) {
                    m_ar_third = true;   // live, but windowed (the game had started windowed): one more press to borderless
                    keys(true);
                    m_ar_step = 3;
                    m_ar_t = now;
                } else if (m_ar_step == 4 && now - m_ar_t > 1.5) {
                    m_ar_step = 0;
                    m_ar_next = now + 6.0;
                    if (yoidgen_present::live()) m_ar_status = borderless(window_mode()) ? (m_ar_third ? "switched on with three Alt+Enters (borderless)" : "switched on with two Alt+Enters (borderless)") : "switched on, but still windowed";
                    else m_ar_status = m_ar_tries < 2 ? "Alt+Enter twice: not switched yet, one more try" : "Alt+Enter twice, twice: switch by hand (the game may ignore it)";
                } else if (m_ar_step == 0 && m_ar_tries == 0) {
                    m_ar_status = focused ? "starts " + std::to_string(int((std::max)(0.0, 10.0 - (now - m_ar_first)) + 0.99)) + " s after the game started"
                                          : "waiting for the game's window to have focus";
                }
            }
        }
        // Hardware flip metering needs RTX 50 (and its driver). Where our calls fail, metered presenting would hand every
        // generated frame over unpaced: back to software flip pacing for the rest of the session.
        if (!m_meter_failed && yoidgen_present::flip_meter() == 2) {
            uint64_t fm_calls = 0, fm_failed = 0;
            yoidgen_sl::flip_meter_counts(fm_calls, fm_failed);
            if (fm_calls >= 30 && fm_failed * 2 > fm_calls) {
                m_meter_failed = true;
                m_meter_back = 0;
                yoidgen_present::set_flip_meter(0);
                spdlog::warn("[Yoidgen] hardware flip metering refused ({} of {} calls failed): software flip pacing", fm_failed, fm_calls);
            }
        }
        const int mult = gen_active ? std::clamp(m_fg_mult, 2, 4) : 1;
        const float cap = dyn_cap(cap_output_fps(), mult);   // the dynamic cap (off: the cap as set)
        const double game_iv = m_enabled && cap > 0.f ? double(mult) / double(cap) : 0.0;
        yoidgen_sl::set_frame_limit(m_limiter_on ? game_iv : 0.0);
        // Even pacing needs the game's frames to come at the cap's rate. Our limiter's count of late frame starts said
        // "slow" while the game ran at exactly that rate (its starts came a little after our slots, the cadence set
        // elsewhere): pacing stayed off and real frames went out the moment they were ready. PresentMon, same build:
        // 25% of gaps off by > 1.5 ms with pacing off, 2.2% with it on. So also accept the game's measured rate.
        const auto pst = yoidgen_present::stats();
        const double want_ms = game_iv * 1000.0;
        const bool rate_ok = want_ms > 0.0 && pst.game_interval_ms > 0.0 && std::abs(pst.game_interval_ms - want_ms) < want_ms * 0.03;
        const bool keeps_up = yoidgen_sl::limiter_info().slow_pct < 20.0 || rate_ok;
        yoidgen_present::set_pacing(m_even_pacing && game_iv > 0.0 && keeps_up ? game_iv : 0.0);
        // Front edge: the game should wait at the start of its frame (before it reads input), not in the gate after it
        // rendered (PresentMon/panel: held there ~3 ms per frame, every millisecond of it input latency). And when its
        // frame was ready early, its GPU work ran into the generated frame's present (the stretches where generated
        // frames reached the screen ~1.8 ms late). Move the limiter's schedule later while the gate still holds the
        // game; move it back at once when a real frame misses its beat.
        if (m_front_edge && game_iv > 0.0 && pst.pacing && gen_active && !g_framework->is_drawing_ui()) {
            const double hold = pst.sl_gate_recent_ms;
            double dt_ms = 0.0;
            if (pst.pace_late > m_fe_last_late) dt_ms = -0.2 * double(std::min<uint64_t>(pst.pace_late - m_fe_last_late, 5));
            else if (hold > double(m_fe_target_ms)) dt_ms = std::min((hold - double(m_fe_target_ms)) * 0.1, 0.05);
            if (dt_ms != 0.0) {
                yoidgen_sl::shift_frame_limit(dt_ms * 0.001);
                m_fe_shift_ms += dt_ms;
            }
        }
        m_fe_last_late = pst.pace_late;
    }

    m_fg_pending = false;
    if (m_rec) {
        if (m_rec->active && yoidgen_sl::now_seconds() > m_rec->until) finish_recording(false);
        else if (!m_rec->active) finish_recording(false);
    }
    if (!m_enabled) {
        m_status = "off";
        if (m_gpu) { m_gpu->prev_valid = false; m_gpu->hist_valid = false; }
        return;
    }

    yoidgen_sl::FrameInputs in{};
    if (!yoidgen_sl::get_frame_inputs(in)) {
        m_status = "waiting for Streamline inputs (enable Frame Generation in the game + 'Force DLSS FG off')";
        ++m_skipped;
        return;
    }
    {
        auto sz = [](ID3D12Resource* r) {
            if (r == nullptr) return std::string("-");
            const auto d = r->GetDesc();
            return std::to_string(d.Width) + "x" + std::to_string(d.Height);
        };
        ID3D12Resource* bb = nullptr;
        auto sc = g_framework->get_d3d12_hook()->get_swap_chain();
        if (sc) sc->GetBuffer(sc->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&bb));
        char b[300];
        snprintf(b, sizeof(b), "back buffer %s, HUD-less %s, UI %s, depth %s, motion %s, projection x %.4f y %.4f",
                 sz(bb).c_str(), sz(in.hudless).c_str(), sz(in.ui).c_str(), sz(in.depth).c_str(), sz(in.mv).c_str(), in.view_to_clip[0],
                 in.view_to_clip[5]);
        m_sizes = b;
        if (bb) {
            const auto d = bb->GetDesc();
            m_bb_w = (uint32_t)d.Width;
            m_bb_h = d.Height;
            bb->Release();
        }
    }
    if (m_gpu && (m_gpu->compiler_wanted != m_compiler || m_gpu->prev_wanted != (m_screen_lock || m_view == 7) || m_gpu->nn_wanted != m_nn_on || m_gpu->jn_wanted != m_judge_on)) release_gpu();   // the compiler switch changed: pipelines are made again
    if (!m_gpu && !init_gpu()) {
        ++m_skipped;
        return;
    }

    // With REFramework's menu open, keep doing the frame here (warp + overscan crop into the proxy) so the menu,
    // drawn after this, stays on top; the present thread then shows the proxy as it is.
    if (yoidgen_present::live() && g_framework->is_drawing_ui()) {
        const uint32_t slot = yoidgen_present::current_slot();
        if (slot < m_pt.size()) {
            auto& f = m_pt[slot];
            if (f.valid && f.snap >= 0) m_gpu->snap_pending[f.snap] = false;
            f.valid = false;
            f.why = 30;   // REFramework's UI drawing (port_nogen2_edit.py)
        }
    } else if (yoidgen_present::live()) {
        // Present thread: this frame is warped and presented there once its GPU work is done. The game's inputs are
        // only valid until it moves on, so copy them now (behind the frame's own work on the queue).
        const uint32_t slot = yoidgen_present::current_slot();
        if (slot < m_pt.size()) {
            auto& f = m_pt[slot];
            if (f.valid && f.snap >= 0) m_gpu->snap_pending[f.snap] = false;   // never used (should not happen)
            int k = -1;
            const uint64_t busy0 = m_pt_snap_busy;
            f.valid = snapshot(in, k);
            f.why = f.valid ? 0 : (m_pt_snap_busy != busy0 ? 31 : 32);   // (port_nogen2_edit.py)
            f.snap = k;
            f.in = in;
        }
        m_marker_in = in;
        ++m_frames;
        return;
    }

    // Mouse-driven camera: the game's own frame is also turned to the newest input before it is shown.
    float mm[16];
    bool mouse = false;
    // diagnostics (always): is the game's input sample time known, how old is it at present, what came since
    m_diag_presents += 1;
    if (in.input_time > 0.0) {
        double dx = 0, dy = 0;
        yoidgen_sl::mouse_since(in.input_time, dx, dy);
        const double age = (yoidgen_sl::now_seconds() - in.input_time) * 1000.0;
        m_diag_age_ms = m_diag_frames == 0 ? age : m_diag_age_ms * 0.95 + age * 0.05;
        m_diag_age_t = yoidgen_sl::now_seconds();
        m_diag_frames += 1;
        if (dx != 0 || dy != 0) m_diag_frames_with_motion += 1;
        m_diag_abs_counts += std::abs(dx) + std::abs(dy);
    }
    note_input_time(in.input_time);   // matched input age: spacing of the real frames' input samples
    // middle ground: the real frame latches on the CPU, so the generated frames continue exactly the view it shows
    const bool mid = m_late_warp && m_fg && !m_mouse_gen;
    if (m_late_warp && in.input_time > 0.0) {
        marker(17, in);   // camera constructed (from new input)
        const auto mf = yoidgen_sl::mouse_frame(in.frame);
        m_anchored = mf.anchored;
        mouse = mouse_matrix(in, mf, 0.f, mm, m_late_latch && !mid ? &m_lp : nullptr);
        mid_store(mf, mouse);
    } else {
        mid_store(yoidgen_sl::MouseFrame{}, false);
    }
    m_mouse_active = mouse;
    const LatchParams* lpp = mouse && m_late_latch && !mid ? &m_lp : nullptr;

    const bool dump = !m_fg && std::exchange(m_dump_request, false);
    if (mouse) marker(18, in);   // late-warp render submit start
    bool ok;
    if (m_fg) {
        // Frame generation: the game's frame (warped to the newest mouse input, or as it is), plus the history
        // update; the generated frames follow in on_post_present, once it has been presented.
        ok = submit(in, true, mouse || frame_os(in) > 1.f || m_scope_ring_now, 0, 0.f, dump, mouse ? mm : nullptr, lpp);   // (+ port_scope_replace_edit.py)
    } else {
        // with the mouse warp, the game's own frame is only turned to the newest input: no forward extrapolation
        // (the warp-test setting must not leak in, or moving characters get pushed a frame ahead every frame)
        ok = submit(in, true, true, mouse ? 0 : m_warp, mouse ? 0.f : m_forward, dump, mouse ? mm : nullptr, lpp);
    }
    if (mouse) {
        marker(19, in);   // late-warp render submit end
        marker(15, in);   // late-warp present start (REFramework presents right after this)
        m_marker_present_end = true;
    }
    if (ok && m_fg) {
        m_fg_in = in;
        m_fg_pending = true;
    }
    m_marker_in = in;
    ++m_frames;
}

void YoidgenWarp::marker(uint32_t type, const yoidgen_sl::FrameInputs& in) {
    if (m_markers && m_diag) yoidgen_sl::pcl_marker(type, in.frame_token);   // (FrameView: extra diagnostics only)
}

void YoidgenWarp::record_event(const char* kind) {
    if (!m_rec || !m_rec->active) return;
    auto& R = *m_rec;
    char b[96];
    snprintf(b, sizeof(b), "%.3f,%s", (yoidgen_sl::now_seconds() - m_rec_t0) * 1000.0, kind);
    Recorder::Job j{-1, 0, 0, b};
    {
        std::scoped_lock _{R.m};
        R.q.push_back(std::move(j));
    }
    R.cv.notify_one();
}

void YoidgenWarp::on_post_present() {
    std::scoped_lock gpu_lock{m_gpu_mtx};
    if (yoidgen_present::live()) { m_fg_pending = false; return; }   // the present thread owns presenting (no in-thread FG)
    record_event("presented_real");   // the game's own Present has just returned
    if (std::exchange(m_marker_present_end, false)) marker(16, m_marker_in);   // late-warp present end
    if (!m_fg_pending || !m_gpu) return;
    m_fg_pending = false;

    // pace from the moment the real frame went out; game frame interval from the real presents
    const double t0 = now_s();
    if (m_last_real > 0.0) {
        const double dt = t0 - m_last_real;
        if (dt > 0.0 && dt < 0.25) m_game_interval = m_game_interval <= 0.0 ? dt : m_game_interval * 0.9 + dt * 0.1;
    }
    m_last_real = t0;
    if (m_game_interval <= 0.0) return;

    auto& hook = g_framework->get_d3d12_hook();
    const UINT sync = hook->get_last_sync_interval();
    const UINT flags = hook->get_last_present_flags();
    const int mult = std::clamp(m_fg_mult, 2, 4);
    for (int k = 1; k < mult; ++k) {
        const float fwd = float(k) / float(mult);
        // Space generated frames from when the real frame actually reaches the screen (its GPU work finishes
        // m_real_lag after it was handed over; with Reflex the game submits just before Present), not from the
        // Present call, or they appear right behind it. Keep 1 ms before the game's next frame.
        double target = t0 + m_game_interval * fwd;
        if (m_display_pacing && m_real_lag_n > 4 && m_last_real_call > 0.0) {
            const double base = m_last_real_call + std::max(0.0, m_real_lag);
            target = std::min(base + m_game_interval * fwd, m_last_real_call + m_game_interval - 0.001);
            m_pacing_capped = base + m_game_interval * fwd > target + 1e-4;
        }
        const bool dump = k == 1 && std::exchange(m_dump_request, false);
        float mm[16];
        bool mouse = false;
        bool gen_latch = false;
        if (m_mouse_gen && !m_late_warp && m_fg_in.input_time > 0.0) {
            mouse = matched_matrix(m_fg_in, fwd, mm);   // matched input age (the sample is in the past: no wait)
        } else if (m_mouse_gen && m_fg_in.input_time > 0.0) {
            // sample the mouse as late as possible: just early enough for the warp to finish on the GPU
            wait_until(target - m_gpu_lead_ms * 0.001);
            marker(17, m_fg_in);
            const auto mf = yoidgen_sl::mouse_frame(m_fg_in.frame);
            mouse = mouse_matrix(m_fg_in, mf, fwd, mm, m_late_latch ? &m_lp : nullptr);
            gen_latch = mouse && m_late_latch;
            if (mouse) marker(18, m_fg_in);
        } else if (m_late_warp && m_fg_in.input_time > 0.0) {
            mouse = mid_matrix(m_fg_in, fwd, mm);   // middle ground: continue the late-warped real frame's view
        }
        if (!submit(m_fg_in, false, true, 2, fwd, dump, mouse ? mm : nullptr, gen_latch ? &m_lp : nullptr)) break;
        if (mouse) marker(19, m_fg_in);
        wait_until(target);
        if (mouse) marker(15, m_fg_in);
        const HRESULT hr = hook->present_original(sync, flags);
        record_event("presented_gen");
        if (mouse) marker(16, m_fg_in);
        if (FAILED(hr)) {
            spdlog::error("[Yoidgen] generated frame present failed: {:x}", (uint32_t)hr);
            break;
        }
        ++m_generated;
    }
}

// ------------------------------------------------------------------------------------------------ present thread

// Copy the game's inputs (HUD-less colour, UI, depth, motion vectors) into snapshot k, behind the frame's own work
// on the queue, and point `in` at the copies. Game thread, inside its Present.
bool YoidgenWarp::snapshot(yoidgen_sl::FrameInputs& in, int& k_out) {
    auto& g = *m_gpu;
    const int k = g.snap_next;
    if (g.snap_pending[k]) {   // the present thread is still behind by kSnaps frames: show this one unwarped
        ++m_pt_snap_busy;
        return false;
    }
    if (g.snap_alloc[k] == nullptr &&
        FAILED(g.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g.snap_alloc[k])))) {
        return false;
    }
    if (g.snap_cl == nullptr) {
        if (FAILED(g.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g.snap_alloc[k], nullptr, IID_PPV_ARGS(&g.snap_cl)))) {
            return false;
        }
        g.snap_cl->Close();
        g.snap_cl->SetName(L"Yoidgen input snapshot");
    }

    // (the albedo only for dumps / training samples: it is not used to warp)
    ID3D12Resource* src[6] = {in.hudless, in.ui, in.depth, in.mv, m_dump_albedo ? in.albedo : nullptr, m_dump_albedo ? in.spec_albedo : nullptr};
    const uint32_t st[6] = {in.hudless_state, in.ui_state, in.depth_state, in.mv_state, in.albedo_state, in.spec_albedo_state};
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    for (int i = 0; i < 6; ++i) {
        if (src[i] == nullptr) continue;
        auto d = src[i]->GetDesc();
        d.Alignment = 0;
        d.Flags = (D3D12_RESOURCE_FLAGS)(d.Flags & ~D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
        auto*& r = g.snap[k][i];
        if (r != nullptr) {
            const auto c = r->GetDesc();
            if (c.Width != d.Width || c.Height != d.Height || c.Format != d.Format || c.MipLevels != d.MipLevels ||
                c.DepthOrArraySize != d.DepthOrArraySize || c.Flags != d.Flags) {
                r->Release();
                r = nullptr;
            }
        }
        if (r == nullptr) {
            if (FAILED(g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                         IID_PPV_ARGS(&r)))) {
                m_status = "could not create the input snapshots";
                r = nullptr;
                return false;
            }
            r->SetName(L"Yoidgen input snapshot");
            g.snap_srv[k][i] = false;
        }
    }

    if (g.fence->GetCompletedValue() < g.snap_fence[k]) {
        g.fence->SetEventOnCompletion(g.snap_fence[k], g.fence_event);
        WaitForSingleObject(g.fence_event, 1000);
    }
    if (g.gfence != nullptr && g.gfence->GetCompletedValue() < g.snap_gfence[k]) {
        g.gfence->SetEventOnCompletion(g.snap_gfence[k], g.fence_event);
        WaitForSingleObject(g.fence_event, 1000);
    }
    for (int i = 4; i < 6; ++i) {   // albedo copies no longer wanted ("dump albedo" unticked): free them (the GPU is done with this snapshot)
        if (src[i] == nullptr && g.snap[k][i] != nullptr) {
            g.snap[k][i]->Release();
            g.snap[k][i] = nullptr;
            g.snap_srv[k][i] = false;
        }
    }
    auto* a = g.snap_alloc[k];
    auto* cl = g.snap_cl;
    a->Reset();
    cl->Reset(a, nullptr);
    std::vector<D3D12_RESOURCE_BARRIER> pre, post;
    for (int i = 0; i < 6; ++i) {
        if (src[i] == nullptr) continue;
        const auto s = (D3D12_RESOURCE_STATES)st[i];
        if (s != D3D12_RESOURCE_STATE_COPY_SOURCE) {
            pre.push_back(transition(src[i], s, D3D12_RESOURCE_STATE_COPY_SOURCE));
            post.push_back(transition(src[i], D3D12_RESOURCE_STATE_COPY_SOURCE, s));
        }
        if (g.snap_srv[k][i]) pre.push_back(transition(g.snap[k][i], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST));
        post.push_back(transition(g.snap[k][i], D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
    }
    if (!pre.empty()) cl->ResourceBarrier((UINT)pre.size(), pre.data());
    for (int i = 0; i < 6; ++i) {
        if (src[i] != nullptr) cl->CopyResource(g.snap[k][i], src[i]);
    }
    cl->ResourceBarrier((UINT)post.size(), post.data());
    cl->Close();
    ID3D12CommandList* lists[] = {cl};
    g.queue->ExecuteCommandLists(1, lists);
    g.snap_fence[k] = g.next_fence++;
    g.queue->Signal(g.fence, g.snap_fence[k]);

    const auto srv_state = (uint32_t)D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    for (int i = 0; i < 6; ++i) {
        if (src[i] != nullptr) g.snap_srv[k][i] = true;
    }
    in.hudless = g.snap[k][0];
    in.hudless_state = srv_state;
    in.ui = src[1] ? g.snap[k][1] : nullptr;
    in.ui_state = srv_state;
    in.depth = g.snap[k][2];
    in.depth_state = srv_state;
    in.mv = g.snap[k][3];
    in.mv_state = srv_state;
    in.albedo = src[4] ? g.snap[k][4] : nullptr;
    in.albedo_state = srv_state;
    in.spec_albedo = src[5] ? g.snap[k][5] : nullptr;
    in.spec_albedo_state = srv_state;
    g.snap_pending[k] = true;
    g.snap_next = (k + 1) % Gpu::kSnaps;
    k_out = k;
    return true;
}

// Present thread: the game's frame in `proxy` is finished on the GPU. Turn it to the newest mouse input (and crop
// the overscan) straight into the swapchain's buffer.
bool YoidgenWarp::present_frame(uint32_t slot, ID3D12Resource* proxy, ID3D12Resource* real_bb) {
    const double lw0 = yoidgen_sl::now_seconds();
    std::scoped_lock gpu_lock{m_gpu_mtx};
    note_lock_wait(yoidgen_sl::now_seconds() - lw0);
    m_early_k = 0;   // a new real frame: an early heal still waiting belongs to the previous one
    if (slot >= m_pt.size()) return false;
    const PtFrame f = m_pt[slot];
    m_pt[slot].valid = false;
    m_pt[slot].why = 0;   // (a slot the game thread does not fill again reads as 35: nothing captured)
    m_pt_shown[slot] = PtFrame{};
    // a new real frame: the previous one is only needed until this function returns (ground-truth test), then its
    // snapshot is free again
    const PtFrame prev = m_gen_src;
    m_gen_src = PtFrame{};
    struct ReleasePrev {
        YoidgenWarp* w;
        int snap;
        ~ReleasePrev() { if (snap >= 0 && w->m_gpu) w->m_gpu->snap_pending[snap] = false; }
    } release_prev{this, prev.valid ? prev.snap : -1};
    if (!f.valid || !m_gpu || f.snap < 0) {
        m_gen_src_why = !m_gpu ? 4 : !f.valid ? (f.why != 0 ? f.why : 35) : 32;   // (port_nogen2_edit.py)
        ++m_pt_plain;
        return false;
    }
    auto release_snap = [&] { if (m_gpu) m_gpu->snap_pending[f.snap] = false; };
    if (!m_enabled) {
        m_gen_src_why = 1;
        release_snap();
        ++m_pt_plain;
        return false;
    }
    const auto& in = f.in;
    const bool menu = false;   // with the menu open, the frame was done in the game's Present (no snapshot)
    float mm[16];
    bool mouse = false;
    note_input_time(in.input_time);   // matched input age: spacing of the real frames' input samples
    const bool mid = m_late_warp && m_fg && !m_mouse_gen;   // middle ground: CPU latch (see mid_matrix)
    const bool even = m_late_warp && yoidgen_present::live();   // timed mouse sample (every late warp on the present thread)
    if (m_late_warp && in.input_time > 0.0 && !menu) {
        marker(17, in);   // camera constructed (from new input)
        auto mf = yoidgen_sl::mouse_frame(in.frame);
        m_anchored = mf.anchored;
        m_even_ok = false;
        if (even && mf.ok) {
            // even input age: the mouse as it was `age` before this frame is expected on screen (its warp takes about
            // m_real_lag from here), from the timestamped history; the generated frames continue from this sample
            const double tn = yoidgen_sl::now_seconds();
            // floor: mouse-driven generated frames need their input when they are handed over (the lead); alone, the warp's own time
            const double floor_s = m_fg && m_mouse_gen ? gen_lead_s() + 0.0005 : std::clamp(m_real_lag, 0.0005, 0.004) + 0.0003;
            const double age = (std::max)(age_ms() * 0.001, floor_s);
            m_even_age_used_ms = age * 1000.0;
            double shown = tn + std::clamp(m_real_lag, 0.0005, 0.004);
            // with pacing the present thread holds this frame to its beat after the warp: that is when it is shown
            if (const double slot = yoidgen_present::next_real_slot(); slot > shown && slot - tn < 0.05) shown = slot;
            const double tr = std::clamp(shown - age, in.input_time, tn);
            int64_t xr = 0, yr = 0;
            yoidgen_sl::mouse_total_raw(tr, xr, yr);
            mf.dx = double(xr) - mf.base_x;
            mf.dy = double(yr) - mf.base_y;
            m_even_t = tr;
            m_even_frame = in.frame;
            yoidgen_sl::timed_log_add(in.frame, tn, in.input_time, shown, tr, mf.base_x, mf.base_y, double(xr), double(yr), mf.k_yaw, mf.k_pitch);
        }
        mouse = mouse_matrix(in, mf, 0.f, mm, m_late_latch && !mid && !even ? &m_lp : nullptr);
        m_real_yaw_deg_log = mouse ? m_last_mouse_deg[0] : 0.0;
        m_even_ok = even && mouse;
        if (m_even_ok) m_even_used_t = yoidgen_sl::now_seconds();
        else m_even_why = !yoidgen_present::live() ? "present thread not running" : !mf.ok ? mf.why : "no camera matrix";
        mid_store(mf, mouse);
    } else {
        mid_store(yoidgen_sl::MouseFrame{}, false);
    }
    m_mouse_active = mouse;
    const LatchParams* lpp = mouse && m_late_latch && !mid && !m_even_ok ? &m_lp : nullptr;
    const bool dump = std::exchange(m_dump_request, false);
    if (mouse) marker(18, in);   // late-warp render submit start
    // Ground-truth test [F7]: warp the previous real frame to this frame's exact camera (the way a generated frame
    // is made) and dump it next to this frame as the game rendered it; their difference is the true error.
    if (std::exchange(m_gt_request, false)) {
        const double gt0 = yoidgen_sl::now_seconds();
        if (prev.valid && prev.snap >= 0 && prev.snap != f.snap) run_ground_truth(prev, f);
        else m_dump_status = "ground truth: no previous frame kept (needs two warped frames in a row on the present thread)";
        yoidgen_sl::swing_cut(gt0, yoidgen_sl::now_seconds());   // recording a swing: the dump's hang is not part of it
        if (m_burst_left > 0 && --m_burst_left > 0) m_gt_request = true;   // burst: the next real frame too
    }
    // training samples: the same test, taken automatically while the camera turns (so there are gaps to learn from)
    if (m_train && m_train_count < m_train_max && prev.valid && prev.snap >= 0 && prev.snap != f.snap &&
        now_s() - m_train_last >= double(m_train_every_s) &&
        (m_train_still || camera_motion_px(in.clip_to_prev_clip, m_bb_w > 0 ? m_bb_w : 3840.0, m_bb_h > 0 ? m_bb_h : 2160.0) >= 16.0)) {
        m_train_last = now_s();
        m_train_dump = true;
        run_ground_truth(prev, f);
        m_train_dump = false;
    }
    const bool fg = m_fg;
    const bool ok = submit(in, true, !menu, (mouse || fg) ? 0 : m_warp, (mouse || fg) ? 0.f : m_forward, dump, mouse ? mm : nullptr, lpp,
                           proxy, real_bb);
    if (mouse) {
        marker(19, in);   // late-warp render submit end
        marker(15, in);   // late-warp present start
    }
    if (ok) {
        m_gen_src = f;   // keeps the snapshot until the next real frame (generated frames, ground-truth test)
        m_gen_src_why = 0;
    } else {
        m_gen_src_why = 33;
        release_snap();
    }
    if (!ok) {
        ++m_pt_plain;
        return false;
    }
    ++m_pt_warped;
    m_pt_shown[slot] = f;
    m_pt_shown[slot].valid = mouse;
    return true;
}

void YoidgenWarp::run_ground_truth(const PtFrame& prev, const PtFrame& cur) {
    auto& g = *m_gpu;
    if (g.out == nullptr) return;
    float m[16];
    if (!invert4(cur.in.clip_to_prev_clip, m)) {   // current clip -> previous clip, inverted: previous -> current camera
        m_dump_status = "ground truth: camera matrix not invertible";
        return;
    }
    if (g.gt_target == nullptr) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC td{};
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        td.Width = g.width;
        td.Height = g.height;
        td.DepthOrArraySize = 1;
        td.MipLevels = 1;
        td.Format = g.format;
        td.SampleDesc.Count = 1;
        if (FAILED(g.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                     IID_PPV_ARGS(&g.gt_target)))) {
            m_dump_status = "ground truth: could not create the target";
            return;
        }
    }
    m_gt_dump = true;
    m_last_dump_dir.clear();
    // previous frame's inputs, moved by the exact camera change and one frame of object motion
    m_os_override = frame_os(cur.in);   // the result is compared with the current frame: cropped like it
    submit(prev.in, false, true, 1, 1.f, true, m, nullptr, nullptr, g.gt_target);
    m_os_override = 0.f;
    m_gt_dump = false;
    if (m_last_dump_dir.empty()) return;
    std::string note;
    const bool t1 = yoidgen_sl::dump_texture(cur.in.hudless, cur.in.hudless_state, m_last_dump_dir + "/truth_hudless.dds", note);
    const bool t2 = yoidgen_sl::dump_texture(cur.in.depth, cur.in.depth_state, m_last_dump_dir + "/truth_depth.dds", note);
    if (m_dump_albedo) {
        // the game's albedo (render res) of the frame the warp started from and of the frame it is compared with: the
        // gap's colour divided by it is its lighting alone (the same surface has the same albedo in both frames)
        std::string an;
        if (prev.in.albedo) yoidgen_sl::dump_texture(prev.in.albedo, prev.in.albedo_state, m_last_dump_dir + "/albedo.dds", an);
        if (prev.in.spec_albedo) yoidgen_sl::dump_texture(prev.in.spec_albedo, prev.in.spec_albedo_state, m_last_dump_dir + "/spec_albedo.dds", an);
        if (cur.in.albedo) yoidgen_sl::dump_texture(cur.in.albedo, cur.in.albedo_state, m_last_dump_dir + "/truth_albedo.dds", an);
        if (cur.in.spec_albedo) yoidgen_sl::dump_texture(cur.in.spec_albedo, cur.in.spec_albedo_state, m_last_dump_dir + "/truth_spec_albedo.dds", an);
        if (!prev.in.albedo || !cur.in.albedo) note += " (no albedo tagged: path tracing / ray reconstruction off?)";
    }
    std::ofstream f(m_last_dump_dir + "/groundtruth.txt");
    f << "overscan " << frame_os(cur.in) << "\nprev_frame " << prev.in.frame << "\ncur_frame " << cur.in.frame << "\n";
    m_dump_status = "ground truth dumped to " + m_last_dump_dir + (t1 && t2 ? "" : " (truth copy failed: " + note + ")");
    if (m_train_dump) {
        ++m_train_count;
        m_dump_status = "training sample " + std::to_string(m_train_count) + " saved to " + m_last_dump_dir + (t1 && t2 ? "" : " (truth copy failed: " + note + ")");
    }
    spdlog::info("[Yoidgen] {}", m_dump_status);
}

int YoidgenWarp::generated_frames() {
    std::scoped_lock gpu_lock{m_gpu_mtx};
    m_nogen_reason = !m_enabled ? 1 : !m_fg ? 2 : !m_gen_src.valid ? (m_gen_src_why != 0 ? m_gen_src_why : 3) : !m_gpu ? 4 : 0;
    if (m_nogen_reason.load() != 0) return 0;
    // camera cut: this frame's motion (and its motion vectors) point back into a different shot, so extrapolating it
    // shatters the image. Show the real frame alone; generation resumes with the next frame.
    if (m_cut_guard && is_cut(m_gen_src.in)) { ++m_cuts; m_nogen_reason = m_gen_src.in.reset ? 5 : 6; return 0; }
    return std::clamp(m_fg_mult, 2, 4) - 1;
}

// Timed mouse sample: how long before its beat a real frame's warp should start (present thread; no lock: plain reads).
double YoidgenWarp::real_lead_s() {
    if (!m_enabled || !m_late_warp) return 0.0;
    const double warp = std::clamp(m_real_lag, 0.0005, 0.004) + 0.001;
    return (std::max)((std::max)(age_ms() * 0.001, m_fg && m_mouse_gen ? double(m_gpu_lead_ms) * 0.001 + 0.0005 : 0.0), warp);
}
double YoidgenWarp::gen_lead_s() {
    return double(m_gpu_lead_ms) * 0.001;
}

bool YoidgenWarp::present_generated(int k, int mult, ID3D12Resource* real_bb) {
    const double lw0 = yoidgen_sl::now_seconds();
    std::scoped_lock gpu_lock{m_gpu_mtx};
    note_lock_wait(yoidgen_sl::now_seconds() - lw0);
    if (!m_enabled || !m_fg || !m_gen_src.valid || !m_gpu) return false;
    const auto& in = m_gen_src.in;
    const float fwd = float(k) / float(mult);
    float mm[16];
    bool mouse = false;
    bool gen_latch = false;
    bool even_gen = false;
    double even_t = 0.0;
    int glog_path = 0;
    yoidgen_sl::MouseFrame glog_mf{};
    if (m_even_ok && m_even_frame == in.frame && m_mouse_gen && m_in_interval > 0.0) {
        // even input age: the real frame's sample time + this frame's share of the game's frame interval
        auto mf = yoidgen_sl::mouse_frame(in.frame);
        if (mf.ok) {
            even_t = (std::min)(m_even_t + double(fwd) * m_in_interval, yoidgen_sl::now_seconds());
            int64_t xe = 0, ye = 0;
            yoidgen_sl::mouse_total_raw(even_t, xe, ye);
            mf.dx = double(xe) - mf.base_x;
            mf.dy = double(ye) - mf.base_y;
            mouse = mouse_matrix(in, mf, fwd * camera_trust(in), mm, nullptr);
            even_gen = mouse;
            glog_mf = mf;
        }
    }
    if (even_gen) {
        glog_path = 1;
    } else if (m_mouse_gen && !m_late_warp && in.input_time > 0.0) {
        mouse = matched_matrix(in, fwd, mm);   // matched input age
        glog_path = mouse ? 2 : 0;
    } else if (m_mouse_gen && in.input_time > 0.0) {
        glog_path = 3;
        marker(17, in);
        const auto mf = yoidgen_sl::mouse_frame(in.frame);
        mouse = mouse_matrix(in, mf, fwd * camera_trust(in), mm, m_late_latch ? &m_lp : nullptr);
        gen_latch = mouse && m_late_latch;
        if (mouse) marker(18, in);
    } else if (m_late_warp && in.input_time > 0.0) {
        mouse = mid_matrix(in, fwd, mm);   // middle ground: continue the late-warped real frame's view
        glog_path = mouse ? 4 : 0;
    }
    if (glog_path == 3 && !mouse) glog_path = 0;
    {
        const double tn = yoidgen_sl::now_seconds();
        yoidgen_sl::gen_log_add(in.frame, k, mult, glog_path, tn, tn + (yoidgen_present::live() ? gen_lead_s() : 0.0), even_t, glog_mf.base_x, glog_mf.base_y,
                                glog_mf.base_x + glog_mf.dx, glog_mf.base_y + glog_mf.dy, glog_mf.k_yaw, mouse ? m_last_mouse_deg[0] : 0.0,
                                mouse ? m_last_mouse_deg[1] : 0.0, m_real_yaw_deg_log, m_in_interval);
    }
    if (m_lat_overlay && in.input_time > 0.0 && !gen_latch) {   // latency readout: this frame's camera figure (GPU-latched ones: by timestamp)
        const double tn = yoidgen_sl::now_seconds();
        double t_in = in.input_time;   // no mouse in this frame: nothing newer than the game's sample
        if (even_gen) t_in = even_t;
        else if (mouse && m_mouse_gen && !m_late_warp) t_in += double(fwd) * m_in_interval + m_gen_newer_used_ms * 0.001;   // aged inputs (+ the newer-input test)
        else if (mouse && m_mouse_gen) t_in = tn;                                                            // newest input, read now
        else if (mouse && tn - m_lat_cam_real_t < 1.0 && tn - m_pt_age_t < 1.0) t_in += (std::max)(0.0, m_pt_age_ms - m_lat_cam_real_ms) * 0.001;   // the real frame's mouse read
        double shown = tn + (yoidgen_present::live() ? gen_lead_s() : 0.0);
        if (even_gen && yoidgen_present::flip_meter() == 2)   // metered: shown at its slot, not at Present + lead
            shown = (std::max)(shown, m_even_t + m_even_age_used_ms * 0.001 + double(fwd) * m_in_interval);
        const double cam = (shown - t_in) * 1000.0;
        lat_event(t_in, shown);   // readout M
        if (cam > 0.0 && cam < 300.0) {
            m_lat_cam_gen_ms = tn - m_lat_cam_gen_t < 1.0 && m_lat_cam_gen_ms > 0.0 ? m_lat_cam_gen_ms * 0.9 + cam * 0.1 : cam;
            m_lat_cam_gen_t = tn;
        }
    }
    m_stage = m_early_k == k ? 2 : 0;
    m_keep_mv = k == mult - 1;
    if (m_stage == 2) ++m_early_used;
    const bool ok = submit(in, false, true, 2, fwd, false, mouse ? mm : nullptr, gen_latch ? &m_lp : nullptr, nullptr, real_bb);
    m_keep_mv = false;
    m_stage = 0;
    m_early_k = 0;
    if (mouse) {
        marker(19, in);
        marker(15, in);
    }
    m_gen_mouse = ok && mouse;
    return ok;
}

// Two-stage generated frames, first half (present thread, right after the real frame's Present): the whole warp of
// generated frame k with the mouse as it is now, but only its learned heal is kept (no output). present_generated
// then warps again with the newest mouse and applies that heal: the network runs while the GPU is otherwise idle
// instead of stalling behind the game's next frame. The heal is a smooth per-8-px brightness correction, so the few
// pixels the view moves in between hardly change it.
// Present thread, right before a real frame's Present: a short GPU spin on the swapchain's queue, so the present waits
// behind it and the GPU is busy up to the flip (see real_spin_present). Never waits for the game thread's lock.
double YoidgenWarp::gpu_spin(double seconds) {
    std::unique_lock lk{m_gpu_mtx, std::try_to_lock};
    if (!lk.owns_lock() || !m_gpu || seconds <= 0.0) return -1.0;
    auto& g = *m_gpu;
    if (g.spin == nullptr || g.spin_cl == nullptr || g.spin_qh == nullptr || g.spin_ptr == nullptr) return -1.0;
    const int i = g.spin_i;
    if (g.spin_fence[i] != 0 && g.fence->GetCompletedValue() < g.spin_fence[i]) return -1.0;   // still in flight
    g.spin_i = (i + 1) % 4;
    // calibrate from this allocator's previous spin
    if (g.spin_fence[i] != 0 && g.spin_freq > 0 && g.spin_iters[i] >= 1000) {
        const uint64_t t0 = g.spin_ptr[i * 2], t1 = g.spin_ptr[i * 2 + 1];
        if (t1 > t0) {
            const double s = double(t1 - t0) / double(g.spin_freq);
            const double ns = s * 1e9 / double(g.spin_iters[i]);
            if (ns > 0.05 && ns < 100.0) g.spin_ns = g.spin_ns * 0.8 + ns * 0.2;
            m_spin_last_ms = s * 1000.0;
            m_spin_ns = g.spin_ns;
        }
    }
    const uint32_t iters = (uint32_t)std::clamp(seconds * 1e9 / g.spin_ns, 1000.0, 20000000.0);
    auto* a = g.spin_alloc[i];
    auto* cl = g.spin_cl;
    if (FAILED(a->Reset()) || FAILED(cl->Reset(a, nullptr))) return -1.0;
    ID3D12DescriptorHeap* heaps[] = {g.heap};
    cl->SetDescriptorHeaps(1, heaps);
    cl->SetComputeRootSignature(g.root);
    cl->SetComputeRootDescriptorTable(1, g.heap->GetGPUDescriptorHandleForHeapStart());
    cl->SetComputeRoot32BitConstants(0, 1, &iters, 44);   // nnp(0)
    cl->SetPipelineState(g.spin);
    cl->EndQuery(g.spin_qh, D3D12_QUERY_TYPE_TIMESTAMP, UINT(i * 2));
    cl->Dispatch(1, 1, 1);
    cl->EndQuery(g.spin_qh, D3D12_QUERY_TYPE_TIMESTAMP, UINT(i * 2 + 1));
    cl->ResolveQueryData(g.spin_qh, D3D12_QUERY_TYPE_TIMESTAMP, UINT(i * 2), 2, g.spin_rb, UINT64(i) * 16);
    if (FAILED(cl->Close())) return -1.0;
    ID3D12CommandList* lists[] = {cl};
    g.queue->ExecuteCommandLists(1, lists);
    g.spin_fence[i] = g.next_fence++;
    g.queue->Signal(g.fence, g.spin_fence[i]);
    g.spin_iters[i] = iters;
    ++m_spins;
    return double(iters) * g.spin_ns * 1e-9;
}

bool YoidgenWarp::prepare_generated(int k, int mult, ID3D12Resource* real_bb) {
    const double lw0 = yoidgen_sl::now_seconds();
    std::scoped_lock gpu_lock{m_gpu_mtx};
    note_lock_wait(yoidgen_sl::now_seconds() - lw0);
    m_early_k = 0;
    if (!m_two_stage || !m_enabled || !m_fg || !m_gen_src.valid || !m_gpu || !m_nn_on || !m_gpu->nn_ready || !m_history) return false;
    const auto& in = m_gen_src.in;
    const float fwd = float(k) / float(mult);
    float mm[16];
    bool mouse = false;
    bool gen_latch = false;
    if (m_mouse_gen && !m_late_warp && in.input_time > 0.0) {
        mouse = matched_matrix(in, fwd, mm);   // matched input age
    } else if (m_mouse_gen && in.input_time > 0.0) {
        const auto mf = yoidgen_sl::mouse_frame(in.frame);
        mouse = mouse_matrix(in, mf, fwd, mm, m_late_latch ? &m_lp : nullptr);
        gen_latch = mouse && m_late_latch;
    } else if (m_late_warp && in.input_time > 0.0) {
        mouse = mid_matrix(in, fwd, mm);
    }
    m_stage = 1;
    const bool ok = submit(in, false, true, 2, fwd, false, mouse ? mm : nullptr, gen_latch ? &m_lp : nullptr, nullptr, real_bb);
    m_stage = 0;
    if (ok && m_gpu->nn_early_ok) {
        m_early_k = k;
        ++m_early_done;
    }
    return m_early_k == k;
}

void YoidgenWarp::after_generated(int k, double t_present) {
    std::unique_lock gpu_lock{m_gpu_mtx, std::try_to_lock};   // present thread: don't wait for the game thread here
    if (!gpu_lock.owns_lock()) return;
    record_event("presented_gen");
    if (m_gen_mouse && m_gen_src.valid) marker(16, m_gen_src.in);
    ++m_generated;
}

void YoidgenWarp::after_present(uint32_t slot, double t_present) {
    std::unique_lock gpu_lock{m_gpu_mtx, std::try_to_lock};   // present thread: don't wait for the game thread here
    if (!gpu_lock.owns_lock()) { ++m_marker_skips; return; }
    record_event("presented_real");
    if (slot >= m_pt_shown.size()) return;
    const auto& f = m_pt_shown[slot];
    if (f.valid) marker(16, f.in);   // late-warp present end
    if (f.in.input_time > 0.0) {
        const double age = (t_present - f.in.input_time) * 1000.0;
        if (age > 0.0 && age < 200.0) {
            m_pt_age_ms = m_pt_age_n == 0 ? age : m_pt_age_ms * 0.95 + age * 0.05;
            ++m_pt_age_n;
            if (m_diag) {   // Reflex A/B (port_reflex_ab_edit.py)
                std::scoped_lock _{m_rx_mtx};
                m_rx_age.emplace_back(t_present, age);
                while (!m_rx_age.empty() && t_present - m_rx_age.front().first > 15.0) m_rx_age.pop_front();
            }
            m_pt_age_t = t_present;
            lat_event(m_even_ok && m_even_frame == f.in.frame ? m_even_t : f.in.input_time, t_present);   // readout M (port_lat_move_edit.py)
            if (m_even_ok && m_even_frame == f.in.frame) {   // even input age: shown - the mouse sample this frame used
                const double cam = (t_present - m_even_t) * 1000.0;
                if (cam > 0.0 && cam < 100.0) {
                    m_lat_cam_real_ms = t_present - m_lat_cam_real_t < 1.0 && m_lat_cam_real_ms > 0.0 ? m_lat_cam_real_ms * 0.9 + cam * 0.1 : cam;
                    m_lat_cam_real_t = t_present;
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ UI

void YoidgenWarp::on_draw_ui() {
    std::scoped_lock gpu_lock{m_gpu_mtx};
    ImGui::SetNextItemOpen(true, ImGuiCond_::ImGuiCond_FirstUseEver);
    if (!ImGui::CollapsingHeader("Yoidgen")) {
        return;
    }
    {
        char en[96];
        snprintf(en, sizeof(en), "Enabled [%s]###yg_enabled", key_name(m_keys[kKeyEnable]).c_str());
        ImGui::Checkbox(en, &m_enabled);
    }
    if (ImGui::TreeNode("Settings baseline (also saves quality and performance settings)###yg_baseline")) {
        ImGui::TextWrapped("A baseline is a full set of Yoidgen settings. Save yours once you like how it plays; reset to it after "
                           "trying things. The developer baseline is what a fresh install starts with.");
        if (ImGui::Button("Save current settings as my baseline")) {
            utility::Config c{};
            on_config_save(c);
            m_baseline_status = c.save(kBaselineFile) ? std::string("saved to ") + kBaselineFile : std::string("could not write ") + kBaselineFile;
        }
        const bool have_mine = std::filesystem::exists(kBaselineFile);
        ImGui::SameLine();
        ImGui::BeginDisabled(!have_mine);
        if (ImGui::Button("Reset to my baseline")) {
            utility::Config c{kBaselineFile};
            load_settings(c);
            g_framework->request_save_config();
            m_baseline_status = "your baseline restored";
        }
        ImGui::EndDisabled();
        if (ImGui::Button("Revert to the developer baseline")) {
            load_settings(dev_baseline());
            g_framework->request_save_config();
            m_baseline_status = "developer baseline restored";
        }
        if (!have_mine) ImGui::TextDisabled("  (no baseline of yours saved yet)");
        if (!m_baseline_status.empty()) ImGui::TextDisabled("  %s", m_baseline_status.c_str());
        if (m_present_thread && !yoidgen_present::live())
            ImGui::TextDisabled("  present thread: armed, switches on at the next window mode / resolution change");
        ImGui::TreePop();
    }
    const bool mode_open = ImGui::TreeNodeEx("Mode", ImGuiTreeNodeFlags_DefaultOpen);
    ImGui::SameLine();
    ImGui::TextDisabled("(?)");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Late warp and frame generation are separate costs that stack: each one warps and fills,\n"
                          "and both grow with the size of the area the warp has to fill (faster turns, wider overscan).");
    if (mode_open) {
        auto tip = [](const char* t) {   // a wrapped, dimmed explanation
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyle().Colors[ImGuiCol_TextDisabled]);
            ImGui::TextWrapped("%s", t);
            ImGui::PopStyleColor();
        };
        struct ModeRow { int m; const char* name; const char* tip; int key; };
        static const ModeRow rows[] = {
            {3, "Late warp only", "Real frames turn toward newer inputs during render.", kKeyModeLate},
            {2, "Input-driven generation (recommended)", "Generated frames carry camera inputs: low latency and high quality.", kKeyModeGen},
            {1, "Late warp + input-driven generation (experimental)", "The most responsive mode Yoidgen has.", kKeyModeLateGen},
            {4, "Late warp + motion-continuation generation (experimental)", "The same benefit as late warp, at a higher output frame rate.", -1},
            {5, "Motion-continuation generation (fallback)", "More responsive than DLSS-G and the highest image quality Yoidgen has "
                                                             "(generated frames continue the last motion: more latency than input-driven generation).", -1},
        };
        const int md = mode_now();
        char lb[220];
        for (const auto& r : rows) {
            if (md != 0 && md != r.m) continue;   // a mode on: only its own row, then its settings
            bool on = md == r.m;
            if (r.key >= 0 && m_keys[r.key].vk != 0) snprintf(lb, sizeof(lb), "%s  [%s]###mode%d", r.name, key_name(m_keys[r.key]).c_str(), r.m);
            else snprintf(lb, sizeof(lb), "%s###mode%d", r.name, r.m);
            if (ImGui::Checkbox(lb, &on)) { m_auto_mode = false; set_mode(on ? r.m : 0); }   // by hand: auto mode off
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", r.tip);
            if (md == r.m) tip(r.tip);
        }
        if (md == 0) tip("No mode on: real frames only, as the game made them.");
        if (md == 1 || md == 3 || md == 4) {
            if (md == 3) ImGui::SliderFloat("  Input age (ms)###lw_age", &m_lw_age_ms, 1.f, 16.f, "%.1f");
            else ImGui::SliderFloat("  Input age (ms)###gen_age", &m_even_age_ms, 1.f, 16.f, "%.1f");
            tip("How old mouse inputs are when a frame is shown. Lower values mean lower latency and bigger errors to fill. "
                "Values too low can cause the appearance of low FPS (see the overscan section).");
            {
                const double ago = yoidgen_sl::now_seconds() - m_even_used_t;
                const bool menu_path = yoidgen_present::live() && g_framework->is_drawing_ui();
                char st[320];
                if (m_even_used_t > 0.0 && ago < 0.5) snprintf(st, sizeof(st), "in use");
                else if (m_even_used_t > 0.0 && menu_path) snprintf(st, sizeof(st), "paused while this menu is open (frames are then made on the game's thread, with the newest input); last used %.1f s ago%s%s", ago, m_even_why[0] ? "; last reason it was skipped: " : "", m_even_why);
                else if (m_even_used_t > 0.0) snprintf(st, sizeof(st), "NOT in use for %.1f s (%s)", ago, m_even_why);
                else snprintf(st, sizeof(st), "not used yet%s%s", m_even_why[0] ? ": " : " (needs late warp on and the present thread running; close this menu)", m_even_why);
                ImGui::TextWrapped("    %s; age %.1f ms after its floor (with mouse-driven generated frames: the mouse sample lead + 0.5; else the warp's own time)", st, m_even_age_used_ms);
            }
        } else if (md == 2) {
            tip("Input age: generated frames have the same camera input age as the real frame they accompany.");
            ImGui::Checkbox("  Generated frames: newer input than matched (test - makes motion vibrate)", &m_gen_newer_on);
            if (m_gen_newer_on) {
                ImGui::TextColored(ImVec4(1.f, 0.6f, 0.2f, 1.f), "    Warning: tested and failed - steady turns get a vibrating look. Left in for experiments: judge for yourself.");
                ImGui::SliderFloat("    Newer by (ms)", &m_gen_newer_ms, 0.f, 8.f, "%.1f");
                tip("The generated frames read the mouse this much later than matched: newer input in every generated frame, "
                    "but the real frames stay as old as the game made them, so in a steady turn the camera moves more into each generated "
                    "frame and less into the real frame after it. Never later than the next real frame's input.");
            }
            if (m_gen_newer_on && m_gen_newer_ms > 0.f)
                ImGui::TextDisabled("    applied %.1f ms (room before the next real frame's input: %.1f ms)", m_gen_newer_used_ms, m_gen_newer_room_ms);
        }
        if (md == 1 || md == 2 || md == 4 || md == 5) {
            ImGui::SliderInt("  Output frames per game frame", &m_fg_mult, 2, 4);
            ImGui::SliderFloat("  Mouse sample lead (ms)", &m_gpu_lead_ms, 0.5f, 8.f, "%.1f");
            tip(md == 1 ? "Each generated frame is handed to the GPU this long before its turn on screen, so its warp is done in time. "
                          "Too short: frames miss their slot (stutter); longer: more time for the GPU, but the mouse is read earlier. "
                          "In this mode it is also the input age's floor: the age never goes below the lead + 0.5 ms."
                        : "Each generated frame is handed to the GPU this long before its turn on screen, so its warp is done in time. "
                          "Too short: frames miss their slot (stutter); longer: more time for the GPU. It does not change the input age in this mode.");
        }
        ImGui::Separator();
        if (ImGui::Checkbox("Auto mode by camera: one mode for third person, one for first person", &m_auto_mode)) m_auto_view = 0;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Picking a mode by hand (mode keys or the boxes above) switches this off.");
        if (m_auto_mode) {
            static const char* const kModeNames = "Off\0Late warp + input-driven generation\0Input-driven generation\0Late warp only\0"
                                                  "Late warp + motion-continuation generation\0Motion-continuation generation\0";
            if (ImGui::Combo("  Third person", &m_auto_mode_tps, kModeNames)) m_auto_view = 0;
            if (ImGui::Combo("  First person", &m_auto_mode_fps, kModeNames)) m_auto_view = 0;
            if (ImGui::Checkbox("  Aiming from third person keeps the third-person mode", &m_auto_ads_keep_tps)) m_auto_view = 0;
            tip("Aiming down a dot sight or scope is a first-person view from either camera: by default it takes the first-person mode.");
            static const char* const kCamNames[] = {"other (the mode stays)", "third person", "first person", "aiming"};
            ImGui::TextDisabled("  camera now: %s", kCamNames[std::clamp(m_auto_cam, 0, 3)]);
        }
        if (!m_enabled) ImGui::TextColored(ImVec4(1.f, 0.8f, 0.3f, 1.f), "  Yoidgen is off: %s switches it on", key_name(m_keys[kKeyEnable]).c_str());
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Keys")) {
        ImGui::TextDisabled("Click a key to change it, then press the new key (with Ctrl / Shift / Alt if wanted). Esc: cancel, Backspace: none.");
        for (int i = 0; i < kKeyCount; ++i) {
            auto& k = m_keys[i];
            if (i == kKeyDiagFirst) {
                ImGui::Separator();
                ImGui::TextDisabled(m_diag ? "Extra diagnostics:" : "Extra diagnostics (these act only while extra diagnostics is on, at the bottom):");
            }
            ImGui::PushID(i);
            const std::string nm = m_key_capture == i ? std::string("press a key...") : key_name(k);
            if (ImGui::Button(nm.c_str(), ImVec2(150.f, 0.f))) m_key_capture = m_key_capture == i ? -1 : i;
            ImGui::SameLine();
            ImGui::TextUnformatted(k.what);
            if (k.vk != k.def_vk || k.mods != k.def_mods) {
                ImGui::SameLine();
                if (ImGui::SmallButton("default")) { k.vk = k.def_vk; k.mods = k.def_mods; k.was = true; g_framework->request_save_config(); }
            }
            ImGui::PopID();
        }
        ImGui::TreePop();
    }
    if (m_key_capture >= 0) capture_key();
    if (ImGui::TreeNode("Compare with DLSS-G")) {
        auto step = [](const char* t) {
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyle().Colors[ImGuiCol_TextDisabled]);
            ImGui::TextWrapped("%s", t);
            ImGui::PopStyleColor();
        };
        step("1. Choose the Yoidgen mode you want to compare and set a matching multiplier for DLSS-G (in the game's settings; "
             "DLSS Frame Generation must be on there).");
        step("2. Set an in-game frame rate cap to the input frame rate you want to multiply (make sure Yoidgen's cap is input x "
             "multiplier or higher).");
        char s3[200];
        snprintf(s3, sizeof(s3), "3. Flip the compare toggle on / off to compare them in a single press (it is Yoidgen's on / off: %s). "
                                 "While Yoidgen is off the game's own DLSS-G runs.", key_name(m_keys[kKeyEnable]).c_str());
        step(s3);
        bool c = !m_enabled;
        if (ImGui::Checkbox("Compare: DLSS-G running instead of Yoidgen###cmp", &c)) m_enabled = !c;
        const auto gm = yoidgen_sl::game_fg_mode();
        if (gm == 0u || gm == UINT32_MAX)
            ImGui::TextColored(ImVec4(1.f, 0.6f, 0.2f, 1.f), "  The game's DLSS Frame Generation is off: turn it on in the game's settings (step 1).");
        ImGui::Text("  Now: %s", m_enabled ? "Yoidgen (DLSS-G held off)" : "the game's DLSS-G (Yoidgen off)");
        if (!m_enabled && yoidgen_present::live())
            step("  DLSS-G's frames pass straight through Yoidgen's present thread (no pacing of ours). If DLSS-G looks less even "
                 "than with Yoidgen not loaded, tell the developer: pass-through is new.");
        ImGui::TreePop();
    }
    ImGui::Separator();
    ImGui::Checkbox("Overscan: render a margin around the screen for the warp", &m_overscan);
    ImGui::SliderFloat("Overscan per side (%)", &m_overscan_pct, 0.f, 25.f, "%.1f");
    ImGui::SameLine();
    if (ImGui::Button("Apply")) m_os_applied_pct = m_overscan_pct;
    ImGui::Text("Applied: %.1f%% per side (the engine's render size changes only on Apply)", m_os_applied_pct);
    ImGui::Checkbox("  Margin cap keeps the turn's direction (scales yaw and pitch together)", &m_cap_vector);
    ImGui::SliderFloat("  Turn allowed past the overscan margin (x margin; above 1 the edge fill covers the rest)", &m_cap_reach, 1.f, 4.f, "%.2f");
    ImGui::TextDisabled("    frames held at the margin: %llu of %llu warps", (unsigned long long)m_cap_hits, (unsigned long long)m_cap_calls);
    if (m_os_view) {
        ImGui::SliderFloat("  Third-person aiming: margin up to (% per side; 0 = the slider above)", &m_os_aim_pct, 0.f, 25.f, "%.1f");
        ImGui::Text("    aiming in third person now: %s", m_os_aim_now ? "yes (this cap)" : "no");
        ImGui::Checkbox("  Third-person aiming fix (addresses Leon's guns moving out of sync with the camera while aiming in 3rd person; default is 3.0, adjust to your liking)", &m_aim_carry);
        if (m_aim_carry) ImGui::SliderFloat("    distance (m)", &m_aim_carry_m, 1.f, 4.f, "%.1f");
    }
    if (m_os_view) {
        ImGui::Checkbox("    Dynamic: a small margin at rest, growing with camera motion (sharper at rest)", &m_os_dynamic);
        if (m_os_dynamic) {
            ImGui::SliderFloat("    Margin at rest (% per side; the overscan slider above is the ceiling)", &m_os_floor_pct, 0.f, 25.f, "%.1f");
            if (m_os_floor_pct > m_overscan_pct) ImGui::TextDisabled("      (above the ceiling: the ceiling is used)");
        }
        ImGui::Text("    margin now %.1f%% per side (up to the slider above, no Apply needed); camera motion %.2f%% of the view per frame",
                    (m_os_cur.load() - 1.f) * 50.f, m_os_motion.load() * 100.f);
        if (m_diag) {
        ImGui::Text("    frames matched to their margin: %llu, not matched: %llu (should stay near 0)",
                    (unsigned long long)m_os_hits, (unsigned long long)m_os_misses);
        ImGui::Text("    margin changes seen in the game's camera matrix: %llu, not seen: %llu",
                    (unsigned long long)m_os_zoom_yes, (unsigned long long)m_os_zoom_no);
        ImGui::Text("    margin changes applied at the start of the game's frame: %s",
                    yoidgen_sl::now_seconds() - m_os_latch_t.load() < 0.5 ? "yes" : "NO (frame-start callback not seen: applied mid-frame, can blip)");
        }
    }
    if (m_diag) {
    ImGui::TextWrapped("The game renders a %.0f%% wider view at a matching internal resolution; the warp shows the centre. "
                       "DLSS output stays at window size, so the visible centre is upscaled by %.2fx.",
                       (overscan_factor() - 1.f) * 100.f, overscan_factor());
    ImGui::TextWrapped("Sizes: %s", m_sizes.c_str());
    }
    ImGui::Separator();
    {
        if (ImGui::Checkbox("Present from Yoidgen's own thread (generated frames and even pacing need it)", &m_present_thread))
            yoidgen_present::set_wanted(m_present_thread);
        if (m_present_thread) {
            ImGui::Checkbox("  Switch it on by itself (Alt+Enter twice, 10 s after the game starts, while its window has focus)", &m_auto_resize);
            if (m_auto_resize && !m_ar_status.empty()) ImGui::TextDisabled("    %s", m_ar_status.c_str());
        }
        const auto ps = yoidgen_present::stats();
        ImGui::TextWrapped("  Status: %s%s", ps.status.c_str(), ps.live ? "" : "  (takes effect at the next window mode / resolution change: Alt+Enter twice)");
        if (m_meter_failed) ImGui::TextDisabled("  Hardware flip metering is not available on this GPU (RTX 50 series only): software flip pacing.");
        if (m_enabled && ps.live && m_fg && !(yoidgen_present::flip_meter() == 2 && yoidgen_sl::flip_meter_working()))
            ImGui::TextColored(ImVec4(1.f, 0.6f, 0.2f, 1.f), "  Software flip pacing (no hardware flip metering: before RTX 50): tuned specifically for 60 fps x2; other rates may pace less evenly.");
    }
        if (ImGui::TreeNodeEx("Frame cap", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Checkbox("Cap the output (Reflex-style: the game waits at the start of its frame, before it reads input)", &m_cap_on);
            const double auto_fps = m_refresh_hz > 0.0 ? m_refresh_hz - m_refresh_hz * m_refresh_hz / 3600.0 : 0.0;
            ImGui::Text("Display %.0f Hz (refresh %.3f ms). Automatic cap %.1f fps (refresh - refresh^2/3600, as Reflex)", m_refresh_hz,
                        m_refresh_hz > 0.0 ? 1000.0 / m_refresh_hz : 0.0, auto_fps);
            ImGui::Checkbox("Use the automatic value", &m_cap_auto);
            if (m_diag) ImGui::Checkbox("Uncapped output (testing: above the display's refresh, e.g. 60x3 / 90x2; no V-Sync, tears; set the cap yourself)", &m_uncapped);
            if (m_cap_auto) ImGui::BeginDisabled();
            ImGui::SetNextItemWidth(160.f);
            if (ImGui::InputFloat("Output cap (fps)", &m_cap_fps, 1.f, 10.f, "%.1f")) m_cap_fps = std::clamp(m_cap_fps, 20.f, 1000.f);
            if (m_cap_auto) ImGui::EndDisabled();
            ImGui::Checkbox("Dynamic cap (experiment): lower the game's rate when frames miss the schedule, raise it slowly again", &m_dyn_cap);
            if (m_dyn_cap) {
                ImGui::SetNextItemWidth(160.f);
                ImGui::SliderFloat("  Lowest game fps", &m_dyn_floor_game, 20.f, 120.f, "%.0f");
                const auto dps = yoidgen_present::stats();
                ImGui::Text("  Now: game %d fps x %d = %.0f output (top %d)   last: %s   down %llu / up %llu   events in the last second %d",
                            m_dyn_game_fps, m_dyn_mult, m_dyn_out, m_dyn_top, m_dyn_why.c_str(), (unsigned long long)m_dyn_downs,
                            (unsigned long long)m_dyn_ups, (int)m_dyn_events.size());
                if (m_diag) {
                ImGui::Text("  Known good %d, last failure %d (retry in %.0f s, back-off %.0f s)", m_dyn_good_rate, m_dyn_fail_rate,
                            (std::max)(0.0, m_dyn_fail_until - yoidgen_sl::now_seconds()), m_dyn_backoff);
                ImGui::Text("  Slack (real frames ready before their beat, 5th pct) %.2f ms; per second: late %.1f, unready R %.1f / G %.1f%s, dropped G %.1f, caught up %.1f",
                            dps.pace_slack_ms, m_dyn_c_rate[0], m_dyn_c_rate[1], m_dyn_c_rate[2],
                            yoidgen_present::flip_meter() == 2 ? " (not counted: metering)" : "", m_dyn_c_rate[3], m_dyn_c_rate[4]);
                ImGui::Text("  Limiter: game frames starting late for their slot %.1f %% (overload above 25 %% for 1 s); hold per frame %.2f ms (spare); late real frames count from 6 / s",
                            yoidgen_sl::limiter_info().slow_pct, yoidgen_sl::limiter_info().wait_ms);
                ImGui::Text("  GPU utilization (last second, settled) %s; ceiling %.0f %%, estimates aim at %.0f %% | %s",
                            m_dyn_util >= 0.0 ? (std::to_string(int(m_dyn_util + 0.5)) + " %").c_str() : "unknown", m_dyn_util_ceil, m_dyn_util_ceil - 5.0,
                            yoidgen_sl::gpu_util_status().c_str());
                }
            }
            const float cap = m_dyn_cap && m_dyn_out > 0.f ? m_dyn_out : cap_output_fps();
            if (cap > 0.f) {
                const bool gen = m_enabled && yoidgen_present::live() && m_fg;
                const int mult = gen ? std::clamp(m_fg_mult, 2, 4) : 1;
                const double ft = 1000.0 / cap, rf = m_refresh_hz > 0.0 ? 1000.0 / m_refresh_hz : 0.0;
                ImGui::Text("In use: output %.1f fps = game %.1f fps x %d; output frame time %.3f ms, margin to the refresh %.3f ms", cap,
                            cap / mult, mult, ft, rf > 0.0 ? ft - rf : 0.0);
                if (rf > 0.0 && ft < rf && !m_uncapped) ImGui::TextColored(ImVec4(1, 0.5f, 0.3f, 1), "The cap is above the refresh rate: frames will meet V-Sync.");
                if (rf > 0.0 && ft < rf && m_uncapped) ImGui::TextColored(ImVec4(1, 0.8f, 0.3f, 1), "Above the refresh rate: uncapped, frames tear (measure with PresentMon).");
            }
            ImGui::TreePop();
        }
    {
        const auto p = yoidgen_sl::input_probe();
        if ((m_late_warp || m_mouse_gen) && !m_mouse_active) ImGui::TextWrapped("Mouse warp waiting for calibration: move the mouse around (needs a clean yaw fit).");
        if (ImGui::Checkbox("Controller right stick turns the warp like the mouse (XInput; use one device at a time)", &m_pad_input)) yoidgen_sl::set_pad_input(m_pad_input);
        ImGui::SameLine();
        if (p.pad_index >= 0) ImGui::TextDisabled("pad %d, %llu updates", p.pad_index, (unsigned long long)p.pad_events);
        else ImGui::TextDisabled("no controller");
    }
    ImGui::Checkbox("Latency readout on the frames (top left): A = game's input sample -> our Present, C = newest input in a frame -> frame shown (average over real + generated), M = a movement -> the first frame showing it (average; includes the wait for a frame to sample the mouse); ms", &m_lat_overlay);
    if (m_lat_overlay) {
        ImGui::TextDisabled("  now: actions %.1f ms, camera %.1f ms (without the mouse, the display, and the wait for the game's next input sample)", m_lat_shown[0], m_lat_shown[1]);
        ImGui::TextDisabled("  movement -> screen %.1f ms (M: the wait for the next frame that samples the mouse + that frame's age; without the mouse and the display)", m_lat_move_ms);
        const double tn = now_s();
        ImGui::TextDisabled("  camera by kind of frame: real %.1f ms (measured %.0f s ago), generated %.1f ms (%.0f s ago)  - equal = even steps; they stop updating while this menu is open",
                            m_lat_cam_real_ms, m_lat_cam_real_t > 0.0 ? tn - m_lat_cam_real_t : -1.0, m_lat_cam_gen_ms, m_lat_cam_gen_t > 0.0 ? tn - m_lat_cam_gen_t : -1.0);
    }
    ImGui::Text("Status: %s", m_status.c_str());
    ImGui::Separator();
    if (ImGui::TreeNode("Quality & performance (some of these are outright necessary, others you can judge for yourself). Revert settings with baseline profiles at the top of Yoidgen.###yg_quality")) {
    if (ImGui::TreeNode("History")) {
    ImGui::Checkbox("Background history (fill gaps with what was behind moving things)", &m_history);
    ImGui::SliderInt("  Frames an uncovered surface must stay visible before the history trusts its colour", &m_settle, 1, 30);
    ImGui::SliderInt("  Px beside a character's solid edge (coat) where the history stores nothing (28 = as before)", &m_margin_solid, 2, 32);
    ImGui::SliderInt("  Px beside ragged edges (hair, straps) where the history stores nothing (28 = as before)", &m_margin_hair, 2, 32);
    ImGui::Checkbox("  ... meanwhile its earlier copy keeps its detail but takes the brightness and colour the game shows now", &m_hist_relight);
    ImGui::Checkbox("  Refill gap edges from the background around them (incl. history), not the character", &m_refill);
    ImGui::Checkbox("  Limit how fast the history may brighten (a muzzle flash is not stored as the wall's colour)", &m_hist_rise_limit);
    ImGui::Checkbox("  Copies kept beside the character follow the light of the wall just outside them (band fix)", &m_band_follow);
    ImGui::Checkbox("    ... only where a flash lights the area (elsewhere the stored colour follows the frame at once)", &m_rise_flash_only);
    ImGui::Checkbox("  Covered background follows the game's exposure (median brightness change of the steady scene, each frame)", &m_hist_exposure);
    ImGui::Checkbox("    ...and an area's change (median of 128 px cells: an explosion fading, the flashlight switched off; not a moving shadow)", &m_region_relight);
    ImGui::Checkbox("    Measure the change only on copies the frame refreshed (fix: white / black trails behind things that stood still)", &m_fresh_measure);
    ImGui::Checkbox("    Kept copies follow the light's brightness only (fix: coloured specks behind branches and wire)", &m_neutral_relight);
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Gap fills")) {
    ImGui::Checkbox("Fill remaining holes from neighbours", &m_fill);
    ImGui::Checkbox("Fill cracks inside a surface from that surface (not the wall behind it)", &m_crack_fill);
    ImGui::Checkbox("Background specks inside hair / a coat take the colour of the surface around them", &m_through_crack);
    ImGui::Checkbox("  ...also clusters of specks (wall showing through the hair in patches)", &m_enclosed_specks);
    ImGui::Checkbox("Experiment: hair-coloured pixels beside the character move with it (soft hair top)", &m_fringe_colour);
    ImGui::Checkbox("Gaps enclosed by a character never show the wall far behind it (collar / coat gaps)", &m_enclosed_gap);
    ImGui::Checkbox("Wide gaps between two parts of a character (an arm swung across the coat) show the coat, not the wall far behind", &m_wide_gap);
    ImGui::Checkbox("  At the edge of a wide gap (the character on one side only) keep the history (no dark band along his outline)", &m_gap_edge_history);
    ImGui::Checkbox("Neighbour fill from the gap's own edges (the coat under an arm, not the street beyond the coat)", &m_edge_fill);
    ImGui::Checkbox("  ...averaged as the frame stores it, not in linear light (a bright wall far out no longer outweighs the coat beside the gap)", &m_fill_pq);
    ImGui::Checkbox("  Smooth the neighbour fill inside gaps (no diagonal streaks / diamonds in wide gaps)", &m_fill_smooth);
    ImGui::Checkbox("  History only where its surface is the gap's nearest edge (no street across the coat's edge)", &m_history_edge);
    if (m_history_edge)
        ImGui::Checkbox("    ...unless the visible background runs on into the gap at least as close (keeps history beside Leon in fast swings)", &m_history_continues);
    ImGui::Checkbox("  Specks / stripes of neighbour fill inside a history-filled gap take the history like the pixels around them", &m_fill_stripes);
    ImGui::Checkbox("  Wedges of neighbour fill inside a history-filled gap take the copy under them (history nearby)", &m_fill_wedges);
    ImGui::Checkbox("  Keep the copy instead of edge fill when nothing nearer is within 64 px (edge-fill seam fix)", &m_fill_far_copy);
    ImGui::Checkbox("  Holes no fill reaches take their own history (instead of black / stretched source)", &m_hole_history);
    ImGui::Checkbox("  Wall blobs up to ~30 px seen through the hair take the hair's colour", &m_hair_blobs);
    ImGui::Checkbox("  Strips pinched between two nearer parts of him (head / collar) take their colour", &m_pinch);
    ImGui::Checkbox("  Wide gaps beside a character keep history unless he encloses them (axe-blade fix)", &m_wide_open);
    ImGui::Checkbox("    Only his parts within 128 px count as enclosing (bulge fix)", &m_wide_reach);
    ImGui::Checkbox("  ...and his own parts don't count as a nearer surface there (floating edge-fill patches)", &m_hnh_open);
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Seam heal")) {
    ImGui::Checkbox("  Seam heal: match history-filled gaps' brightness to the same surface at their edges", &m_seam_heal);
    ImGui::Checkbox("    Far-weighted: full strength at the gap's far edge, fading toward the object that uncovered it", &m_seam_far);
    ImGui::Checkbox("    Read the background past the seam's line (skip the first 3 px beside the gap)", &m_seam_skip);
    ImGui::Checkbox("    Seam dip: undo the darkening measured beside the gap in this frame (the game's AO ring)", &m_seam_dip);
    if (m_seam_dip) ImGui::SliderFloat("      Seam dip strength (1 = undo all of it)", &m_seam_dip_strength, 0.f, 1.5f, "%.2f");
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Motion")) {
    ImGui::Checkbox("Object motion (from the game's motion vectors)", &m_objects);
    ImGui::Checkbox("  Continue motion only as far as its last two frames agree (no overshoot when a hand or the camera stops or turns back)", &m_motion_trust);
    ImGui::SameLine();
    ImGui::Text("camera %.2f", m_cam_trust_shown);
    ImGui::Checkbox("  Moving things continue their own screen motion (things carried with the camera, e.g. a car's interior)", &m_moving_by_mv);
    ImGui::Checkbox("  ...and with the mouse warp they don't take the mouse turn (first-person arms / weapon)", &m_carried_mouse);
    ImGui::Checkbox("Sharp resampling (Catmull-Rom from exact source position)", &m_resample);
    ImGui::Checkbox("Hair follows its character (motion vectors decide which surface a pixel belongs to)", &m_mv_fix);
    ImGui::Checkbox("    ...and a sight's window follows the weapon (fix: doubled red dot)", &m_sight_follow);
    ImGui::Checkbox("    ...and a spinning wheel moves with its vehicle (fix: tyre judder)", &m_wheel_fix);
    if (ImGui::Checkbox("Camera data from the frame being shown (not the newest: in fast swings that was often the next frame's)", &m_pair_constants))
        yoidgen_sl::set_pair_constants(m_pair_constants);
    ImGui::Checkbox("  No generated frames right after a camera cut", &m_cut_guard);
    ImGui::SameLine();
    ImGui::Text("(%llu cuts)", (unsigned long long)m_cuts);
    ImGui::Checkbox("Keep the game's own black borders (letterbox / pillarbox cutscenes) as it draws them", &m_bars);
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Weapons and scopes")) {
    ImGui::Checkbox("Dot sight aimed (the game says so): its window follows the gun, the dot stays at the screen centre (fix)", &m_dot_auto);
    ImGui::Checkbox("Scope up (the game says so): no overscan margin (fix: the scope looked bigger)", &m_scope_auto);
    ImGui::Text("    now: dot sight %s, scope %s", m_dot_now ? "aimed" : "-", m_scope_now ? "up" : "-");
    ImGui::Checkbox("Scope up: the game's scope replaced - zoom rendered, a fixed ring and a red dot (fix)", &m_scope_replace);
    ImGui::Checkbox("    also while raising / lowering: the game's scope layer off (fix: the old scope showed in ADS transitions)", &m_scope_layer_off);
    ImGui::SliderFloat("    ring radius (of the screen height)", &m_scope_ring_r, 0.2f, 0.95f, "%.2f");
    ImGui::Text("    now: %s, zoom x%.2f", m_scope_ring_now ? "replaced" : "-", m_scope_zoom.load());
    ImGui::SliderFloat("    lens magnification = the game's x", &m_scope_lens_k, 0.8f, 1.3f, "%.2f");
    ImGui::TextUnformatted(("    " + yoidgen_sl::sight_status()).c_str());
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Performance switches (same picture, faster)")) {
    ImGui::Checkbox("Fill passes skip 8x8 tiles with nothing to fill (faster, same picture; not with the old edge clean)", &m_tile_skip);
    ImGui::Checkbox("    ...and history -> target runs on tiles only (needs the option above; off with the learned heal / judge)", &m_hist_tiles);
    ImGui::Checkbox("Seam heal: coarser far-weight walk (faster; far distances read to 8 / 16 px)", &m_heal_walk);
    ImGui::Checkbox("Seam heal: sparse rim readings (faster: 2 px seam line, every 4th pixel)", &m_heal_sparse);
    ImGui::Checkbox("History resolve: real branches (faster; same result)", &m_hist_branch);
    if (m_hist_branch_used < 0) { ImGui::SameLine(); ImGui::TextDisabled("(the driver refused it: old shader in use)"); }
    ImGui::Checkbox("Lean resolve (faster; same result; needs fringe clean off and the speck pass)", &m_resolve_lean);
    ImGui::Checkbox("Speck tests as their own pass (faster; same result; needs the tile skip)", &m_speck_pass);
    ImGui::Checkbox("Smooth fills: mean in the stored encoding (faster; as accurate as the log-nits mean)", &m_smooth_plain);
    ImGui::Checkbox("Resolve gaps: shared edge march (faster; same result; needs the tile skip)", &m_edge_march);
    ImGui::Checkbox("Driver clears for the warp maps (faster; same result)", &m_native_clear);
    ImGui::Checkbox("History measure on every other pixel (faster; exposure sums unchanged, kept-copy relight from a quarter of the samples)", &m_measure_half);
    ImGui::Checkbox("History upkeep skips the edge search where no nearer surface is in reach (faster; same result)", &m_band_gate);
    ImGui::Checkbox("Warp scatter: neighbour depth tests once per real frame (faster with more generated frames; same result)", &m_tap_bits);
    if (m_tap_bits) {
        ImGui::SameLine();
        ImGui::TextDisabled(m_tap_bits_used == 1 ? "(in use)" : "(not running: fewer than two warps per real frame, where it would not pay)");
    }
    ImGui::Combo("Shader compiler (re-creates the GPU objects; DXC needs Shader Model 6.6)", &m_compiler, "FXC (as before)\0DXC, HLSL 2021 (&& || ?: stop early)\0DXC, HLSL 2018 (as FXC: everything evaluated)\0Mixed: DXC (HLSL 2018) for the scatters and resolves, FXC for the rest\0");
    ImGui::TextWrapped("%s", m_compiler_status.c_str());
        ImGui::TreePop();
    }
        ImGui::TreePop();
    }
    ImGui::Checkbox("Extra diagnostics (tests, dumps, logs, experiments; logging and the diagnostic keys work only while this is on)", &m_diag);
    if (m_diag) {
    if (ImGui::TreeNode("Views and tests")) {
    ImGui::Checkbox("Keep the game's DLSS-G off while Yoidgen is off too (real frames through Yoidgen's present thread; off again at every start)", &m_dlssg_hold);
    ImGui::Combo("View", &m_view, kViewNames, kViewCount);
    ImGui::Combo("Warp test", &m_warp, kWarpNames, kWarpCount);
    if (m_warp == 2) {
        ImGui::SliderFloat("Extrapolate (frames)", &m_forward, 0.f, 3.f, "%.2f");
    }
    ImGui::SliderFloat("Difference gain", &m_diff_gain, 1.f, 256.f, "%.0f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("Visualisation paper white (nits)", &m_paper_white, 80.f, 500.f, "%.0f");
    ImGui::Checkbox("Compare: alternate game / Yoidgen every second", &m_compare);
    {
        const auto ps = yoidgen_sl::pair_stats();
        ImGui::Text("    frames %llu: newest camera data was a frame ahead %llu, behind %llu; not found %llu",
                    (unsigned long long)ps.frames, (unsigned long long)ps.ahead, (unsigned long long)ps.behind, (unsigned long long)ps.missing);
    }
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Dumps, recordings and logs")) {
    if (ImGui::Button("Dump this frame's warp buffers")) m_dump_request = true;
    if (!m_dump_status.empty()) ImGui::TextWrapped("%s", m_dump_status.c_str());
    if (ImGui::Button("Ground-truth dump")) m_gt_request = true;
    ImGui::SameLine();
    if (ImGui::Button("Burst")) { m_burst_left = m_burst_frames; m_gt_request = true; }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(120.f);
    ImGui::SliderInt("frames in a row", &m_burst_frames, 2, 40);
    if (ImGui::TreeNode("Repeatable swings (plain repeats or A/B tests of a setting at the same moments)")) {
        ImGui::TextWrapped("Page Up: start / stop recording the mouse. While recording, End (or Ctrl+F4) marks where a dump is taken (no dump then; "
                           "the idle time before the first and after the last mouse move is thrown away when you stop). "
                           "Page Down: run the rounds - each replays the swing (do not touch the mouse) and dumps at the marks, alternating "
                           "the history margins A, B, A, B..., then replays it backwards to where it started.");
        ImGui::Checkbox("After each round, replay the swing backwards (back to the start)", &m_swing_return);
        const auto si = yoidgen_sl::swing_info();
        ImGui::Text("Recorded: %.1f s, %zu mouse moves, %zu dump marks%s", si.length, si.events, si.marks, si.replaying ? "  (replaying)" : "");
        ImGui::SliderInt("Rounds", &m_swing_rounds, 1, 40);
        ImGui::InputInt2("A: margins solid / ragged", m_swing_a);
        ImGui::InputInt2("B: margins solid / ragged", m_swing_b);
        ImGui::Combo("Rounds alternate", &m_swing_what, "history margins (A / B above)\0learned heal (A off, B on)\0seam heal (A off, B on)\0seam heal far weighting (A uniform, B far)\0nothing (plain repeats)\0");
        ImGui::SliderFloat("Seconds before each round", &m_swing_delay, 0.f, 10.f, "%.1f");
        if (!m_swing_status.empty()) ImGui::TextWrapped("%s", m_swing_status.c_str());
        ImGui::TreePop();
    }
    ImGui::SameLine();
    ImGui::TextWrapped("warps the previous real frame to this frame's camera and saves it next to the game's frame (present thread only)");
    ImGui::InputText("Recording folder (relative to the game folder, or a full path)", m_rec_root, sizeof(m_rec_root));
    ImGui::SliderFloat("Recording length (s)", &m_rec_seconds, 1.f, 20.f, "%.0f");
    ImGui::SliderInt("Save an image every N frames", &m_rec_every, 1, 8);
    if (ImGui::Button(m_rec ? "Stop recording" : "Record")) {
        if (m_rec) finish_recording(false);
        else start_recording();
    }
    if (m_rec && m_rec->active)
        ImGui::Text("Recording: %llu frames, %llu images, %llu dropped", (unsigned long long)m_rec->frames, (unsigned long long)m_rec->images,
                    (unsigned long long)m_rec->dropped);
    if (!m_rec_status.empty()) ImGui::TextWrapped("%s", m_rec_status.c_str());
    if (!m_pass_ms.empty() && ImGui::TreeNode("GPU time per pass (ms, averaged)")) {
        for (const auto& [name, ms] : m_pass_ms) ImGui::Text("%-40s %6.3f", name.c_str(), ms);
        if (ImGui::Button("Reset")) m_pass_ms.clear();
        ImGui::SameLine();
        if (ImGui::Button("Record 20 s to a file (starts 3 s after the click: close the menu)")) {
            m_pass_rec.clear();
            m_pass_rec_from = yoidgen_sl::now_seconds() + 3.0;
            m_pass_rec_until = m_pass_rec_from + 20.0;
            m_pass_rec_status = "starts in 3 s";
        }
        if (!m_pass_rec_status.empty()) ImGui::Text("    %s", m_pass_rec_status.c_str());
        ImGui::TreePop();
    }
    ImGui::Checkbox("Collect training samples (the same test, automatically while the camera turns; ~200 MB each, brief hitch)", &m_train);
    if (m_train) {
        ImGui::SliderFloat("  Seconds between samples", &m_train_every_s, 1.f, 30.f, "%.0f");
        ImGui::Checkbox("  ...also while the camera is still (characters, hands and weapons moving)", &m_train_still);
        ImGui::SliderInt("  Stop after (samples)", &m_train_max, 10, 2000);
        ImGui::InputText("  Folder (relative to the game folder, or a full path)", m_train_dir, sizeof(m_train_dir));
        ImGui::Text("  %d samples saved this session", m_train_count);
    }
    ImGui::Checkbox("Dumps and training samples also keep the game's albedo of both frames and the per-block lighting change (~20 MB more)", &m_dump_albedo);
    ImGui::Checkbox("Training samples also keep each gap copy's age and whether it settled (~100 MB more)", &m_dump_age);
        ImGui::TextDisabled("Flight log: the present thread's last 60 s, written with its key (Keys list).");
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Experiments (off for a reason)")) {
    ImGui::Checkbox("Overlays drawn fixed to the screen stay put (test: scope ring and crosshair; poor on the sniper scope)", &m_screen_lock);
    ImGui::Checkbox("Resample each pixel from its own surface only (no hair blended into the wall beside it)", &m_surface_resample);
    ImGui::Checkbox("Clean silhouette-edge pixels (hair, outlines) that the warp carries away from the character", &m_edge_clean);
    ImGui::Checkbox("Clean the hair fringe outline left at the gap's far edge (only beside the character; old option above overrides)", &m_fringe_clean);
    ImGui::Checkbox("  Learned judge: the trained model finds history fill showing the wrong surface; the edge fill goes there instead", &m_judge_on);
    if (m_judge_on) {
        ImGui::InputText("    Judge folder", m_judge_dir, sizeof(m_judge_dir));
        ImGui::SameLine();
        if (ImGui::Button("Load##judge")) m_judge_reload = true;
        ImGui::SliderFloat("    Judge threshold (lower replaces more)", &m_judge_threshold, 0.1f, 0.9f, "%.2f");
        ImGui::Text("    %s", m_judge_status.empty() ? "(loads when frames are warped)" : m_judge_status.c_str());
    }
    ImGui::Checkbox("  Learned heal: the trained model corrects the history fill's brightness (after the seam heal)", &m_nn_on);
    if (m_nn_on) {
        ImGui::InputText("    Model folder", m_nn_dir, sizeof(m_nn_dir));
        ImGui::SameLine();
        if (ImGui::Button("Load")) m_nn_reload = true;
        ImGui::Checkbox("  ...on real frames too (their late warp leaves few gaps; costs time on the critical path)", &m_nn_real);
        ImGui::Text("    early heals made %llu, used %llu (with this on, the mouse sample lead can go back to ~4 ms)",
                    (unsigned long long)m_early_done, (unsigned long long)m_early_used);
        ImGui::Text("    %s", m_nn_status.empty() ? "(loads when frames are warped)" : m_nn_status.c_str());
    }
    ImGui::Checkbox("Time generated frames from when the real frame reaches the screen", &m_display_pacing);
    ImGui::Checkbox("Wider view instead of more pixels (off: pixel overscan - costs frame rate)", &m_os_view);
    if (m_os_view && m_os_dynamic) ImGui::SliderFloat("Dynamic overscan: margin per side = this many frames of camera motion", &m_os_gain, 0.5f, 4.f, "%.1f");
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Mouse warp internals")) {
    ImGui::Text("Mouse warp settings (late warp and mouse-driven generated frames; switched in Mode at the top):");
    ImGui::Checkbox("  Orbit around the character (calibrated pivot)", &m_use_pivot);
    ImGui::Checkbox("  Set the pivot by hand (tune until the character holds still while you turn)", &m_pivot_manual);
    if (m_pivot_manual) {
        ImGui::SliderFloat("  Pivot ahead (m)", &m_pivot[0], 0.f, 5.f, "%.2f");
        ImGui::SliderFloat("  Pivot right (m)", &m_pivot[1], -2.f, 2.f, "%.2f");
        ImGui::SliderFloat("  Pivot up (m)", &m_pivot[2], -1.f, 1.f, "%.2f");
    }
    ImGui::Checkbox("  Late latching: the GPU reads the mouse when it runs the warp", &m_late_latch);
    ImGui::Checkbox("  Report late-warp latency markers (for FrameView)", &m_markers);
    ImGui::SliderFloat("  Reach cap: turn per generated frame (px, 0 = off)", &m_reach_cap_px, 0.f, 3000.f, "%.0f");
    if (m_reach_cap_px > 0.f) ImGui::SliderFloat("    Part of the turn beyond the cap still warped", &m_reach_keep, 0.f, 1.f, "%.2f");
    {
        const auto p = yoidgen_sl::input_probe();
        ImGui::Text("Calibration: yaw %.5f, pitch %.5f deg/count   last turn %.3f, %.3f deg", m_k_yaw, m_k_pitch, m_last_mouse_deg[0],
                    m_last_mouse_deg[1]);
        if (p.pivot_ok) ImGui::Text("Pivot: %.2f m ahead, %.2f m right, %.2f m up (median of %.0f turns)", p.pivot_d, p.pivot_s, p.pivot_h, p.pivot_frames);
        else ImGui::Text("Pivot: not calibrated yet (%.0f turns)", p.pivot_frames);
        ImGui::Text("Diag: mouse warp %s; input sample time known on %.0f of %.0f presents", (m_late_warp || m_mouse_gen) ? (m_mouse_active ? "ACTIVE" : "on, not active") : "OFF",
                    m_diag_frames, m_diag_presents);
        if (p.fit_frames > 0) {
            const double px_per_deg = m_bb_w > 0 ? m_bb_w / 66.0 : 58.0;
            ImGui::Text("Timing fit: game takes input %+.2f ms after its marker (%s); yaw R^2 %.4f (%.4f at 0 ms), pitch R^2 %.3f, %.0f frames",
                        p.fit_delta_ms, p.fit_valid ? "in use" : "not used yet", p.fit_r2_yaw, p.fit_r2_yaw_at0, p.fit_r2_pitch, p.fit_frames);
            const auto& mf = m_last_mf;
            ImGui::Text("This frame: field of view %.1f deg, %s; yaw %.5f deg/count (R^2 %.4f), pitch %.5f (R^2 %.3f), %.0f frames, anchor %s",
                        mf.fov_deg, mf.ok ? "turning" : mf.why, mf.k_yaw, mf.r2_yaw, mf.k_pitch, mf.r2_pitch, mf.frames,
                        mf.anchored ? "in use" : "not yet");
            if (mf.pivot_ok) ImGui::Text("  pivot for this field of view: %.2f m ahead, %.2f m right, %.2f m up (%.0f walking frames left out)",
                                         mf.pivot_d, mf.pivot_s, mf.pivot_h, mf.pivot_rejected);
            ImGui::Text("Mismatch per frame: %.3f deg (~%.1f px); with smoothing model %.3f deg; smoothing weights %.3f / %.3f / %.3f",
                        p.fit_resid_deg, p.fit_resid_deg * px_per_deg, p.fit_resid_lag_deg, p.fit_lag[0], p.fit_lag[1], p.fit_lag[2]);
        }
        ImGui::Text("Latency: the game's input sample is %.1f ms old when the frame is handed to Present, %.1f ms old when the GPU "
                    "read the mouse for the warp (%s)", m_diag_age_ms, m_latch_age_ms, m_late_latch ? "late latching" : "late latching off");
        ImGui::Text("Diag: input sample is %.1f ms old at present; frames with new mouse since then %.0f / %.0f; avg %.1f counts",
                    m_diag_age_ms, m_diag_frames_with_motion, m_diag_frames, m_diag_frames > 0 ? m_diag_abs_counts / m_diag_frames : 0.0);
        if (p.phase_events > 0)
            ImGui::Text("Diag: game processes mouse events %.2f ms before its input sample on average; %.0f%% within 2 ms",
                        p.phase_sum_ms / p.phase_events, 100.0 * p.phase_within_2ms / p.phase_events);
        if (ImGui::Button("Reset diagnostics")) { m_diag_frames = m_diag_frames_with_motion = m_diag_abs_counts = m_diag_presents = 0; }
    }
    if (ImGui::TreeNode("Input probe (for the mouse-driven warp)")) {
        const auto p = yoidgen_sl::input_probe();
        ImGui::TextWrapped("Hooks: %s", p.hooks.c_str());
        ImGui::Text("GetRawInputData: %llu calls, %llu mouse moves", (unsigned long long)p.data_calls, (unsigned long long)p.data_mouse);
        ImGui::Text("GetRawInputBuffer: %llu calls, %llu mouse moves", (unsigned long long)p.buffer_calls, (unsigned long long)p.buffer_mouse);
        ImGui::Text("Absolute-position mouse events: %llu   total counts: %lld, %lld", (unsigned long long)p.absolute_events,
                    (long long)p.total_dx, (long long)p.total_dy);
        ImGui::Text("Threads: input %u, input-sample marker %u, present marker %u, Present call %u", p.input_thread, p.sim_thread,
                    p.present_marker_thread, p.present_thread);
        ImGui::Text("Latency markers: %llu   last frame token %u   frame interval %.2f ms", (unsigned long long)p.pcl_markers,
                    p.last_frame_token, p.frame_dt_ms);
        if (p.n > 0 && p.sxx > 0) {
            const double k = p.sxy / p.sxx;
            const double r2 = p.syy > 0 ? (p.sxy * p.sxy) / (p.sxx * p.syy) : 0;
            ImGui::Text("Yaw:   %.5f deg/count (%.1f counts/deg)  fit R^2 %.3f  from %.0f frames", k, k != 0 ? 1.0 / k : 0.0, r2, p.n);
        }
        if (p.n > 0 && p.pxx > 0) {
            const double k = p.pxy / p.pxx;
            const double r2 = p.pyy > 0 ? (p.pxy * p.pxy) / (p.pxx * p.pyy) : 0;
            ImGui::Text("Pitch: %.5f deg/count (%.1f counts/deg)  fit R^2 %.3f", k, k != 0 ? 1.0 / k : 0.0, r2);
        }
        ImGui::Text("Last frame: %.0f counts x -> %.3f deg yaw, %.0f counts y -> %.3f deg pitch", p.last_dx, p.last_dyaw, p.last_dy, p.last_dpitch);
        if (ImGui::Button("Reset calibration")) yoidgen_sl::reset_calibration();
        ImGui::TreePop();
    }
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Reflex A/B test")) {   // port_reflex_ab_edit.py
        ImGui::Checkbox("Keep the game's Reflex on while Yoidgen runs (test; normally Yoidgen switches it off)", &m_rx_keep);
        ImGui::TextDisabled("  Reflex now: %s", m_reflex_auto_off ? "switched off by Yoidgen" : "as the game set it (graphics menu)");
        if (m_rx_until > 0.0) ImGui::Text("measuring... %.0f s left (close this menu: generation pauses while it is open)", m_rx_until - yoidgen_sl::now_seconds());
        else if (ImGui::Button("Measure 10 s (starts in 3 s)")) { m_rx_from = yoidgen_sl::now_seconds() + 3.0; m_rx_until = m_rx_from + 10.0; }
        if (!m_rx_last.empty()) ImGui::TextWrapped("last: %s", m_rx_last.c_str());
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Present thread and pacing")) {
    {
        if (ImGui::Checkbox("  Wait for the frame's GPU work before presenting", &m_present_wait_gpu))
            yoidgen_present::set_wait_for_gpu(m_present_wait_gpu);
        const auto ps = yoidgen_present::stats();
        ImGui::TextWrapped("Status: %s%s", ps.status.c_str(), ps.live ? "" : "  (takes effect at the next window mode / resolution change)");
        if (ps.live || ps.presented > 0) {
            ImGui::Text("Proxy back buffers: %u (format %u)   presented %llu   dropped %llu   failures %llu", ps.buffers, ps.format,
                        (unsigned long long)ps.presented, (unsigned long long)ps.dropped, (unsigned long long)ps.failures);
            ImGui::Text("Game Present -> GPU done %.2f ms   -> our Present %.2f ms   Present call %.2f ms", ps.gpu_ms, ps.handoff_ms,
                        ps.present_call_ms);
            ImGui::Text("Present interval %.2f ms (%.1f fps), worst in last second %.2f ms", ps.interval_ms,
                        ps.interval_ms > 0 ? 1000.0 / ps.interval_ms : 0.0, ps.interval_max_ms);
            ImGui::Text("Game waited for a free buffer: %llu times (%.3f ms per frame), timeouts %llu", (unsigned long long)ps.game_waits,
                        ps.game_wait_ms, (unsigned long long)ps.wait_timeouts);
        }
        ImGui::Text("Frames warped on this thread %llu, shown as the game made them %llu, snapshot still in use %llu",
                    (unsigned long long)m_pt_warped, (unsigned long long)m_pt_plain, (unsigned long long)m_pt_snap_busy);
        ImGui::Text("Game input sample -> our Present %.2f ms   (mouse read on the GPU %.2f ms after the input sample)", m_pt_age_ms,
                    m_latch_age_ms);
        ImGui::Text("Generated frames presented %llu, dropped %llu (the next real frame was ready first)", (unsigned long long)ps.gen_presented,
                    (unsigned long long)ps.gen_skipped);
        ImGui::Text("Real frames every %.2f ms   real -> generated %.2f ms   generated -> next real %.2f ms   generated late by %.2f ms",
                    ps.real_interval_ms, ps.rg_ms, ps.gr_ms, ps.gen_late_ms);
        ImGui::Text("Generated frame's warp done on the GPU %.2f ms after submit (worst %.2f ms; large = queued behind the game's next frame)",
                    m_gen_lag * 1000.0, m_gen_lag_max * 1000.0);
        ImGui::SameLine();
        if (ImGui::SmallButton("reset worst")) m_gen_lag_max = 0.0;
        ImGui::Text("Game Present calls every %.2f ms (%.1f fps), worst in last second %.2f ms", ps.game_interval_ms,
                    ps.game_interval_ms > 0 ? 1000.0 / ps.game_interval_ms : 0.0, ps.game_interval_max_ms);
        ImGui::Text("Swapchain flags 0x%X%s, max frame latency %u", ps.sc_flags, (ps.sc_flags & 0x40) ? " (waitable)" : "", ps.max_latency);
        if (ImGui::TreeNodeEx("Pacing", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::TextWrapped("One schedule, nothing to set: the limiter holds the game at the start of its frame, the gate keeps the "
                               "game's Present behind the generated frame's flip, front edge moves the limiter as late as the beat "
                               "allows, and real frames are shown on a steady beat with generated frames evenly between.");
            const auto li = yoidgen_sl::limiter_info();
            ImGui::Text("Limiter: game held %.2f ms per frame, started on its slot within %.3f ms%s", li.wait_ms, li.start_err_ms,
                        yoidgen_sl::reflex_sleep_hooked() ? "" : "   [Reflex NOT hooked this launch: the limiter runs from the frame start]");
            ImGui::Text("Gate: holds the game %.2f ms per frame (flip-first %.3f ms); front edge has moved the limiter %.2f ms later",
                        ps.sl_gate_recent_ms, ps.flip_first_ms, m_fe_shift_ms);
            ImGui::Text("Beat: %s, %.3f ms; 5%% of frames had < %.3f ms to spare; missed the beat %llu; caught up %llu",
                        ps.pacing ? "active" : "waiting (needs the cap active and the game keeping up with it)", ps.pace_interval_ms,
                        ps.pace_slack_ms, (unsigned long long)ps.pace_late, (unsigned long long)ps.caught_up);
            ImGui::Text("Present ran on the GPU after the call: real %.2f ms (90%% within %.2f), generated %.2f ms (90%% within %.2f)", ps.pj_real_ms,
                        ps.pj_real_p90, ps.pj_gen_ms, ps.pj_gen_p90);
            ImGui::Text("Not finished at their Present: real %llu, generated %llu", (unsigned long long)ps.real_unready, (unsigned long long)ps.gen_unready);
            ImGui::Text("Output gaps: shortest in last second %.3f ms (refresh %.3f ms); held by the refresh guard %llu", ps.min_gap_ms, ps.refresh_ms,
                        (unsigned long long)ps.held);
            ImGui::Separator();
            if (ImGui::Button("Log every present for 40 s, starting in 5 s (start a PresentMon capture right after closing the menu)")) {
                yoidgen_present::start_present_log(5.0, 40.0);
                if (m_log_gpu_timeline) D3D12Hook::yg_gpu_timeline(5.0, 15.0);
            }
            ImGui::SameLine();
            ImGui::Checkbox("+ GPU timeline (first 15 s)", &m_log_gpu_timeline);
            {
                const auto st = yoidgen_present::present_log_status();
                if (!st.empty()) ImGui::Text("    present log: %s", st.c_str());
                const auto gt = D3D12Hook::yg_gpu_timeline_status();
                if (!gt.empty()) ImGui::Text("    GPU timeline: %s", gt.c_str());
            }
            ImGui::TreePop();
        }
    }
        {
            const auto rx = yoidgen_sl::reflex_info();
            static const char* modes[] = {"off", "low latency", "low latency + boost"};
            if (!rx.hooked_options) {
                ImGui::Text("Reflex: options not hooked (sl.reflex not found)");
            } else if (!rx.have_options) {
                ImGui::TextWrapped("Reflex: the game has not set options since the hook (change a graphics setting once to see them)");
            } else {
                ImGui::Text("Reflex (as the game set it): %s, frame limit %u us%s%s", rx.mode < 3 ? modes[rx.mode] : "?", rx.frame_limit_us,
                            rx.frame_limit_us ? "" : " (none)", rx.markers_optimize ? ", markers optimize" : "");
            }
            ImGui::Text("Reflex sleep per frame: %.2f ms average, worst in last second %.2f ms (%llu sleeps)%s", rx.sleep_ms, rx.sleep_max_ms,
                        (unsigned long long)rx.sleeps, rx.hooked_sleep ? "" : "  [sleep not hooked]");
        }
    ImGui::Text("Real frame finishes on the GPU %.2f ms after Present%s", m_real_lag * 1000.0,
                m_pacing_capped ? " (generated frames held back to stay ahead of the game's next frame)" : "");
    if (m_game_interval > 0.0) {
        ImGui::Text("Game: %.1f fps   output: %.1f fps", 1.0 / m_game_interval, (m_fg ? m_fg_mult : 1) / m_game_interval);
    }
    ImGui::Text("Generated frames: %llu", (unsigned long long)m_generated);
        ImGui::TextWrapped("Fixed pacing values (no controls): limiter, Streamline gate, flip first, anchor beat, beat creep, front edge "
                           "(target 0.4 ms), even pacing, real frames presented after their warp is done, refresh guard, Reflex off while "
                           "Yoidgen runs - on; present ahead, real-frame GPU spin, GPU hold, two-stage, limiter follow - off. "
                           "Software flip pacing was tuned for 60 fps x2.");
        ImGui::TreePop();
    }
    if (ImGui::Button("Measure VRAM now")) m_vram_req = true;
    {
        std::scoped_lock _{m_vram_mx};
        if (!m_vram_report.empty() && ImGui::TreeNode("VRAM: the process and what Yoidgen holds")) {
            ImGui::TextUnformatted(m_vram_report.c_str());
            ImGui::TreePop();
        }
    }
    ImGui::Text("Frames: %llu   skipped: %llu", (unsigned long long)m_frames, (unsigned long long)m_skipped);
    }
}
