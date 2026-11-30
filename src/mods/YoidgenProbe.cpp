// Yoidgen probe v2. See YoidgenProbe.hpp.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <sstream>
#include <filesystem>

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>

#include <spdlog/spdlog.h>
#include <imgui.h>

#include <sdk/ReClass.hpp>
#include <sdk/Renderer.hpp>
#include <sdk/REType.hpp>
#include <sdk/REManagedObject.hpp>
#include <sdk/RETypeDefinition.hpp>
#include <sdk/GameIdentity.hpp>

#include "REFramework.hpp"
#include "YoidgenProbe.hpp"
#include "YoidgenSL.hpp"
#include "YoidgenPresent.hpp"

using namespace utility::re_type_accessor;

std::shared_ptr<YoidgenProbe>& YoidgenProbe::get() {
    static auto instance = std::make_shared<YoidgenProbe>();
    return instance;
}

std::optional<std::string> YoidgenProbe::on_initialize() {
    spdlog::info("[YoidgenProbe] v2 loaded");
    return Mod::on_initialize();
}

// ------------------------------------------------------------------------------------------------ helpers

static std::string format_name(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R32G32B32A32_FLOAT: return "R32G32B32A32_FLOAT";
    case DXGI_FORMAT_R16G16B16A16_FLOAT: return "R16G16B16A16_FLOAT";
    case DXGI_FORMAT_R16G16B16A16_UNORM: return "R16G16B16A16_UNORM";
    case DXGI_FORMAT_R16G16B16A16_SNORM: return "R16G16B16A16_SNORM";
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return "R16G16B16A16_TYPELESS";
    case DXGI_FORMAT_R11G11B10_FLOAT: return "R11G11B10_FLOAT";
    case DXGI_FORMAT_R10G10B10A2_UNORM: return "R10G10B10A2_UNORM";
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return "R10G10B10A2_TYPELESS";
    case DXGI_FORMAT_R8G8B8A8_UNORM: return "R8G8B8A8_UNORM";
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return "R8G8B8A8_UNORM_SRGB";
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: return "R8G8B8A8_TYPELESS";
    case DXGI_FORMAT_B8G8R8A8_UNORM: return "B8G8R8A8_UNORM";
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return "B8G8R8A8_TYPELESS";
    case DXGI_FORMAT_R16G16_FLOAT: return "R16G16_FLOAT";
    case DXGI_FORMAT_R16G16_SNORM: return "R16G16_SNORM";
    case DXGI_FORMAT_R16G16_TYPELESS: return "R16G16_TYPELESS";
    case DXGI_FORMAT_R32G32_FLOAT: return "R32G32_FLOAT";
    case DXGI_FORMAT_R32_FLOAT: return "R32_FLOAT";
    case DXGI_FORMAT_R32_TYPELESS: return "R32_TYPELESS";
    case DXGI_FORMAT_D32_FLOAT: return "D32_FLOAT";
    case DXGI_FORMAT_R32G8X24_TYPELESS: return "R32G8X24_TYPELESS";
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return "D32_FLOAT_S8X24_UINT";
    case DXGI_FORMAT_R24G8_TYPELESS: return "R24G8_TYPELESS";
    case DXGI_FORMAT_D24_UNORM_S8_UINT: return "D24_UNORM_S8_UINT";
    case DXGI_FORMAT_R16_FLOAT: return "R16_FLOAT";
    case DXGI_FORMAT_R16_UNORM: return "R16_UNORM";
    case DXGI_FORMAT_R8_UNORM: return "R8_UNORM";
    case DXGI_FORMAT_R8G8_UNORM: return "R8G8_UNORM";
    case DXGI_FORMAT_R32_UINT: return "R32_UINT";
    case DXGI_FORMAT_R32G32_UINT: return "R32G32_UINT";
    default: return "fmt" + std::to_string((int)f);
    }
}

static std::string describe_resource(ID3D12Resource* res) {
    if (res == nullptr) {
        return "(no D3D12 resource)";
    }
    const auto d = res->GetDesc();
    char buf[256];
    snprintf(buf, sizeof(buf), "%llux%u %s mips=%u arr=%u flags=0x%x%s%s%s",
        (unsigned long long)d.Width, d.Height, format_name(d.Format).c_str(), d.MipLevels, d.DepthOrArraySize, (unsigned)d.Flags,
        (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ? " RT" : "",
        (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ? " DS" : "",
        (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ? " UAV" : "");
    return buf;
}

static std::string layer_type_name(sdk::renderer::RenderLayer* layer) {
    if (layer == nullptr) {
        return "(null)";
    }
    try {
        auto t = ((REManagedObject*)layer)->get_type_definition();
        return t != nullptr ? t->get_full_name() : std::string{"(unknown type)"};
    } catch (...) {
        return "(type read failed)";
    }
}

static bool is_scene_layer(sdk::renderer::RenderLayer* layer) {
    return layer_type_name(layer) == "via.render.layer.Scene";
}

static sdk::renderer::TargetState* target_state(sdk::renderer::RenderLayer* layer, const char* name) {
    try {
        return layer != nullptr ? layer->get_target_state(name) : nullptr;
    } catch (...) {
        return nullptr;
    }
}

static ID3D12Resource* native_of(sdk::renderer::Texture* tex) {
    if (tex == nullptr) {
        return nullptr;
    }
    try {
        auto c = tex->get_d3d12_resource_container();
        return c != nullptr ? c->get_native_resource() : nullptr;
    } catch (...) {
        return nullptr;
    }
}

std::string YoidgenProbe::file_stem() const {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_s(&tm, &t);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%H%M%S", &tm);
    std::string label = m_label;
    for (auto& c : label) {
        if (!isalnum((unsigned char)c) && c != '-' && c != '_') c = '_';
    }
    return std::string(buf) + "_" + (label.empty() ? "dump" : label);
}

// Every reflection property on the layer (and its base types) whose type is a TargetState.
std::string YoidgenProbe::describe_layer_targets(sdk::renderer::RenderLayer* layer, const std::string& indent) {
    std::string out;
    if (layer == nullptr) {
        return out;
    }
    for (::REType* t = ((REManagedObject*)layer)->get_type(); t != nullptr; t = get_super(t)) {
        auto vars = utility::re_type::get_variables(t);
        if (vars == nullptr || vars->data == nullptr) {
            continue;
        }
        for (auto i = 0; i < vars->get_num(); ++i) {
            auto var = vars->data->descriptors[i];
            if (var == nullptr || var->get_name() == nullptr || var->get_typeName() == nullptr) {
                continue;
            }
            const std::string type_name = var->get_typeName();
            if (type_name.find("TargetState") == std::string::npos) {
                continue;
            }
            sdk::renderer::TargetState* state = nullptr;
            ID3D12Resource* res = nullptr;
            try {
                state = ((REManagedObject*)layer)->get_reflection_property<sdk::renderer::TargetState*>(var);
                res = state != nullptr ? state->get_native_resource_d3d12() : nullptr;
            } catch (...) {
            }
            out += indent + var->get_name() + " [" + type_name + "]: " + (state ? describe_resource(res) : "(null)") + "\n";
        }
    }
    return out;
}

void YoidgenProbe::walk_layers(sdk::renderer::RenderLayer* layer, int depth, std::string& out, std::vector<sdk::renderer::layer::Scene*>* scenes) {
    if (layer == nullptr || depth > 12) {
        return;
    }
    const std::string indent(size_t(depth) * 2, ' ');
    const auto type = layer_type_name(layer);
    if (type == "via.render.layer.ShadowCast") {
        return;   // dozens of these, nothing useful
    }
    char buf[160];
    snprintf(buf, sizeof(buf), " @%p prio=%u", (void*)layer, layer->m_priority);
    out += indent + type + buf + "\n";
    out += describe_layer_targets(layer, indent + "    . ");

    if (type == "via.render.layer.Scene" && scenes != nullptr) {
        scenes->push_back((sdk::renderer::layer::Scene*)layer);
    }
    if (type == "via.render.layer.PrepareOutput") {
        try {
            auto st = ((sdk::renderer::layer::PrepareOutput*)layer)->get_output_state();
            out += indent + "    . (output state): " + (st ? describe_resource(st->get_native_resource_d3d12()) : "(null)") + "\n";
        } catch (...) {
            out += indent + "    . (output state): read failed\n";
        }
    }

    auto& children = layer->get_layers();
    for (auto child : children) {
        walk_layers(child, depth + 1, out, scenes);
    }
}

std::string YoidgenProbe::describe_scene(sdk::renderer::layer::Scene* s) {
    std::string out;
    char buf[640];
    try {
        snprintf(buf, sizeof(buf), "Scene @%p: enabled=%d fully_rendered=%d mirror=%p camera=%p view_id=%u\n",
            (void*)s, (int)s->is_enabled(), (int)s->is_fully_rendered(), (void*)s->get_mirror(), (void*)s->get_main_camera_if_possible(),
            s->get_view_id());
        out += buf;
        auto hdr = target_state(s, "HDRTarget");
        out += "  HDRTarget: " + (hdr ? describe_resource(hdr->get_native_resource_d3d12()) : std::string("(null)")) + "\n";
        if (auto ds = s->get_depth_stencil_d3d12()) {
            out += "  depth: " + describe_resource(ds) + "\n";
        }
        if (auto info = s->get_scene_info()) {
            const auto& p = info->projection_matrix;
            const auto& v = info->inverse_view_matrix;
            snprintf(buf, sizeof(buf),
                "  projection rows [%.5f %.5f %.5f %.5f] [%.5f %.5f %.5f %.5f] [%.5f %.5f %.5f %.5f] [%.5f %.5f %.5f %.5f]\n"
                "  camera position [%.3f %.3f %.3f]  vertical FOV %.2f deg\n",
                p[0][0], p[1][0], p[2][0], p[3][0], p[0][1], p[1][1], p[2][1], p[3][1],
                p[0][2], p[1][2], p[2][2], p[3][2], p[0][3], p[1][3], p[2][3], p[3][3],
                v[3][0], v[3][1], v[3][2], p[1][1] != 0.f ? 2.0 * std::atan(1.0 / p[1][1]) * 57.29578 : 0.0);
            out += buf;
        }
    } catch (...) {
        out += "  (read failed)\n";
    }
    return out;
}

std::string YoidgenProbe::describe_present_chain() {
    std::string out;
    const char* modules[] = {
        "dxgi.dll", "d3d12.dll", "d3d12core.dll", "sl.interposer.dll", "sl.common.dll", "sl.dlss.dll", "sl.dlss_d.dll",
        "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll", "sl.latewarp.dll", "nvngx_dlss.dll", "nvngx_dlssd.dll",
        "nvngx_dlssg.dll", "_nvngx.dll", "nvngx.dll", "amd_fidelityfx_framegeneration_dx12.dll", "libxess_fg.dll",
        "ReShade64.dll", "renodx-re9requiem.addon64", "GameOverlayRenderer64.dll", "RTSSHooks64.dll",
    };
    for (auto m : modules) {
        HMODULE h = GetModuleHandleA(m);
        if (h == nullptr) {
            continue;
        }
        char path[MAX_PATH]{};
        GetModuleFileNameA(h, path, MAX_PATH);
        out += std::string("  loaded: ") + m + "  (" + path + ")\n";
    }
    auto& hook = g_framework->get_d3d12_hook();
    if (hook != nullptr && hook->get_swap_chain() != nullptr) {
        DXGI_SWAP_CHAIN_DESC1 d{};
        if (SUCCEEDED(hook->get_swap_chain()->GetDesc1(&d))) {
            char buf[256];
            snprintf(buf, sizeof(buf), "  swapchain: %ux%u %s buffers=%u swap_effect=%d flags=0x%x\n",
                d.Width, d.Height, format_name(d.Format).c_str(), d.BufferCount, (int)d.SwapEffect, d.Flags);
            out += buf;
        }
    }
    return out;
}

void YoidgenProbe::track_camera(sdk::renderer::layer::Scene* scene) {
    auto info = scene->get_scene_info();
    if (info == nullptr) {
        return;
    }
    const auto& p = info->projection_matrix;
    CamSample c{};
    c.jitter_x = p[2][0];
    c.jitter_y = p[2][1];
    c.m00 = p[0][0];
    c.m11 = p[1][1];
    c.m22 = p[2][2];
    c.m32 = p[3][2];
    c.m23 = p[2][3];
    c.reversed_z = std::abs(p[2][2]) < 1e-4f || p[3][2] > 0.f;
    std::scoped_lock _{m_mtx};
    m_cam = c;
}

// ------------------------------------------------------------------------------------------------ trace

void YoidgenProbe::trace(const char* what, const void* layer) {
    std::scoped_lock _{m_mtx};
    if (m_trace_frames_left <= 0) {
        return;
    }
    if (m_trace.empty()) {
        m_trace_t0 = clock::now();
    }
    const double ms = std::chrono::duration<double, std::milli>(clock::now() - m_trace_t0).count();
    m_trace.push_back({ms, (uint32_t)GetCurrentThreadId(), what, layer});
}

// ------------------------------------------------------------------------------------------------ capture

YoidgenProbe::Slot& YoidgenProbe::slot(const std::string& name) {
    for (auto& s : m_slots) {
        if (s.name == name) return s;
    }
    m_slots.push_back(Slot{name});
    return m_slots.back();
}

sdk::renderer::Texture* YoidgenProbe::texture_of(sdk::renderer::TargetState* state) {
    if (state == nullptr) {
        return nullptr;
    }
    try {
        auto rtv = state->get_rtv(0);
        if (rtv.get() == nullptr) {
            return nullptr;
        }
        return rtv->get_texture_d3d12().get();
    } catch (...) {
        return nullptr;
    }
}

// Called from render-layer callbacks (worker threads, while the engine records its commands).
void YoidgenProbe::capture_point(const std::string& name, sdk::renderer::Texture* src, void* render_context) {
    if (src == nullptr) {
        return;
    }
    std::scoped_lock _{m_mtx};
    if (m_cap_state == CapState::Arming) {
        slot(name).src = src;
        return;
    }
    if (m_cap_state != CapState::Copying) {
        return;
    }
    auto& s = slot(name);
    if (s.copied || s.clone == nullptr) {
        return;
    }
    if (s.src != src) {
        s.note = "source texture changed between frames";
        return;
    }
    try {
        ((sdk::renderer::RenderContext*)render_context)->copy_texture(s.clone, src);
        s.copied = true;
    } catch (...) {
        s.note = "copy_texture threw";
    }
}

bool YoidgenProbe::on_pre_scene_layer_draw(sdk::renderer::layer::Scene* layer, void*) {
    trace("scene draw begin", layer);
    return true;
}

void YoidgenProbe::on_scene_layer_draw(sdk::renderer::layer::Scene* layer, void* ctx) {
    const bool main = layer->is_fully_rendered();
    trace(main ? "scene draw end (main)" : "scene draw end (other)", layer);

    char name[64];
    if (main) {
        m_main_scene = layer;
        capture_point("main_hdr_after_scene", texture_of(target_state(layer, "HDRTarget")), ctx);
    } else if (layer->is_enabled()) {
        // secondary scenes: weapon scope, item viewer, mirrors, ...
        snprintf(name, sizeof(name), "scene_%p_hdr", (void*)layer);
        capture_point(name, texture_of(target_state(layer, "HDRTarget")), ctx);
        snprintf(name, sizeof(name), "scene_%p_depth", (void*)layer);
        sdk::renderer::Texture* ds = nullptr;
        try { ds = layer->get_depth_stencil(); } catch (...) {}
        capture_point(name, ds, ctx);
    }

    if (!main) {
        return;
    }
    ++m_scene_draws;
    track_camera(layer);

    bool do_dump = false;
    {
        std::scoped_lock _{m_mtx};
        if (!m_auto_dumped && clock::now() - m_start > std::chrono::seconds(20)) {
            m_auto_dumped = true;
            m_dump_requested = true;
        }
        if (m_dump_requested) {
            m_dump_requested = false;
            do_dump = true;
        }
    }
    if (do_dump) {
        dump(layer);
    }
}

bool YoidgenProbe::on_pre_post_effect_layer_draw(sdk::renderer::layer::PostEffect* layer, void* ctx) {
    trace("post-effect draw begin", layer);
    auto parent = layer->get_parent();
    if (parent != nullptr && parent == (sdk::renderer::RenderLayer*)m_main_scene) {
        auto scene = (sdk::renderer::layer::Scene*)parent;
        capture_point("main_hdr_before_post", texture_of(target_state(scene, "HDRTarget")), ctx);
        capture_point("main_velocity", texture_of(target_state(scene, "VelocityTarget")), ctx);
        sdk::renderer::Texture* ds = nullptr;
        try { ds = scene->get_depth_stencil(); } catch (...) {}
        capture_point("main_depth", ds, ctx);
    }
    return true;
}

void YoidgenProbe::on_post_effect_layer_draw(sdk::renderer::layer::PostEffect* layer, void* ctx) {
    trace("post-effect draw end", layer);
    auto parent = layer->get_parent();
    if (parent != nullptr && parent == (sdk::renderer::RenderLayer*)m_main_scene) {
        capture_point("main_hdr_after_post", texture_of(target_state(parent, "HDRTarget")), ctx);
    }
}

bool YoidgenProbe::on_pre_overlay_layer_draw(sdk::renderer::layer::Overlay* layer, void* ctx) {
    trace("overlay draw begin", layer);
    auto parent = layer->get_parent();
    if (parent != nullptr && parent == (sdk::renderer::RenderLayer*)m_main_scene) {
        capture_point("overlay_uitarget_before_ui", texture_of(target_state(layer, "UITarget")), ctx);
        capture_point("overlay_uibuffer_before_ui", texture_of(target_state(layer, "UIBufferTarget")), ctx);
    }
    return true;
}

void YoidgenProbe::on_overlay_layer_draw(sdk::renderer::layer::Overlay* layer, void* ctx) {
    trace("overlay draw end", layer);
    auto parent = layer->get_parent();
    if (parent != nullptr && parent == (sdk::renderer::RenderLayer*)m_main_scene) {
        capture_point("overlay_uitarget_after_ui", texture_of(target_state(layer, "UITarget")), ctx);
        capture_point("overlay_uibuffer_after_ui", texture_of(target_state(layer, "UIBufferTarget")), ctx);
    }
}

// DDS (DX10 header) writer for the raw texture data
static bool write_dds(const std::string& path, DXGI_FORMAT fmt, uint32_t w, uint32_t h, uint32_t row_bytes,
                      const uint8_t* data, uint32_t src_pitch) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t magic = 0x20534444;   // "DDS "
    uint32_t hdr[31]{};
    hdr[0] = 124;                                  // size
    hdr[1] = 0x1 | 0x2 | 0x4 | 0x1000 | 0x8;       // caps|height|width|pixelformat|pitch
    hdr[2] = h;
    hdr[3] = w;
    hdr[4] = row_bytes;                            // pitch
    hdr[6] = 1;                                    // mip count
    // pixel format at dword 18
    hdr[18] = 32;                                  // pf size
    hdr[19] = 0x4;                                 // DDPF_FOURCC
    hdr[20] = 0x30315844;                          // "DX10"
    hdr[26] = 0x1000;                              // caps: texture
    uint32_t dx10[5]{ (uint32_t)fmt, 3 /*TEXTURE2D*/, 0, 1, 0 };
    f.write((const char*)&magic, 4);
    f.write((const char*)hdr, sizeof(hdr));
    f.write((const char*)dx10, sizeof(dx10));
    for (uint32_t y = 0; y < h; ++y) {
        f.write((const char*)(data + size_t(y) * src_pitch), row_bytes);
    }
    return true;
}

static DXGI_FORMAT typed_format(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R32_TYPELESS: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_D32_FLOAT: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R32G8X24_TYPELESS: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R16G16_TYPELESS: return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R24G8_TYPELESS: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    default: return f;
    }
}

bool YoidgenProbe::readback_one(Slot& s, ID3D12Resource* res, const std::string& dir, std::string& note, int state_before, const std::string& prefix) {
    auto& hook = g_framework->get_d3d12_hook();
    auto device = hook->get_device();
    auto queue = hook->get_command_queue();
    if (device == nullptr || queue == nullptr || res == nullptr) {
        note = "no device/queue/resource";
        return false;
    }
    const auto desc = res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    UINT rows = 0;
    UINT64 row_size = 0, total = 0;
    device->GetCopyableFootprints(&desc, 0, 1, 0, &fp, &rows, &row_size, &total);   // subresource 0 (depth plane for D/S)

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
        note = "readback buffer creation failed";
        return false;
    }
    ID3D12CommandAllocator* alloc = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Fence* fence = nullptr;
    bool ok = SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)))
           && SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, IID_PPV_ARGS(&cl)))
           && SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
    if (ok) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = res;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = (D3D12_RESOURCE_STATES)state_before;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        cl->ResourceBarrier(1, &b);
        D3D12_TEXTURE_COPY_LOCATION dst{}, srcl{};
        dst.pResource = rb;
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = fp;
        srcl.pResource = res;
        srcl.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        srcl.SubresourceIndex = 0;
        cl->CopyTextureRegion(&dst, 0, 0, 0, &srcl, nullptr);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        cl->ResourceBarrier(1, &b);
        cl->Close();
        ID3D12CommandList* lists[] = { cl };
        queue->ExecuteCommandLists(1, lists);
        queue->Signal(fence, 1);
        HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        fence->SetEventOnCompletion(1, ev);
        ok = WaitForSingleObject(ev, 5000) == WAIT_OBJECT_0;
        CloseHandle(ev);
        if (!ok) note = "GPU readback timed out";
    } else {
        note = "command list creation failed";
    }
    if (ok) {
        void* p = nullptr;
        D3D12_RANGE r{0, (SIZE_T)total};
        if (SUCCEEDED(rb->Map(0, &r, &p)) && p != nullptr) {
            const auto fmt = typed_format(fp.Footprint.Format);
            const std::string path = dir + "/" + prefix + s.name + ".dds";
            ok = write_dds(path, fmt, fp.Footprint.Width, fp.Footprint.Height, (uint32_t)row_size,
                           (const uint8_t*)p + fp.Offset, fp.Footprint.RowPitch);
            D3D12_RANGE none{0, 0};
            rb->Unmap(0, &none);
            char buf[160];
            snprintf(buf, sizeof(buf), "%ux%u %s", fp.Footprint.Width, fp.Footprint.Height, format_name(fmt).c_str());
            note = buf;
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

void YoidgenProbe::readback_all() {
    std::vector<Slot> slots;
    std::string dir;
    {
        std::scoped_lock _{m_mtx};
        slots = m_slots;
        dir = m_cap_dir;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::ostringstream os;
    os << "Capture " << dir << "\n";
    for (auto& s : slots) {
        std::string note = s.note;
        bool ok = false;
        if (s.clone != nullptr && s.copied) {
            ok = readback_one(s, native_of(s.clone), dir, note, D3D12_RESOURCE_STATE_COPY_DEST, "enginecopy_");
        } else if (s.clone == nullptr) {
            note = note.empty() ? "not cloned (source not seen while arming)" : note;
        } else {
            note = note.empty() ? "engine copy never ran" : note;
        }
        os << "  " << (ok ? "saved  " : "FAILED ") << "enginecopy_" << s.name << "  " << note
           << "  (source " << describe_resource(native_of(s.src)) << ")\n";

        // Direct copy of the engine's own texture at Present: its contents at the end of the frame.
        // The resource state is not known here, so declare the state that forces decompression
        // (render target / depth write); a wrong guess only matters to the debug layer.
        if (auto src = native_of(s.src)) {
            const auto flags = src->GetDesc().Flags;
            const int before = (flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ? D3D12_RESOURCE_STATE_DEPTH_WRITE
                             : (flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ? D3D12_RESOURCE_STATE_RENDER_TARGET
                             : D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            std::string dnote;
            const bool dok = readback_one(s, src, dir, dnote, before, "direct_");
            os << "  " << (dok ? "saved  " : "FAILED ") << "direct_" << s.name << "  " << dnote << "\n";
        }
    }
    os << "Main scene camera at capture:\n";
    if (m_main_scene != nullptr) {
        os << describe_scene(m_main_scene);
    }
    const auto text = os.str();
    try {
        std::ofstream f(dir + "/capture.txt");
        f << text;
    } catch (...) {
    }
    spdlog::info("[YoidgenProbe] {}", text);
    std::scoped_lock _{m_mtx};
    m_cap_result = text;
}

// ------------------------------------------------------------------------------------------------ present

void YoidgenProbe::on_present() {
    const auto now = clock::now();
    if (m_last_present != clock::time_point{}) {
        m_present_dt[m_present_i++ % m_present_dt.size()] = std::chrono::duration<double, std::milli>(now - m_last_present).count();
    }
    m_last_present = now;
    ++m_presents;
    trace("present (REFramework hook, before Present)");

    // hotkeys, usable in gameplay (e.g. while aiming down a scope): F7 = dump, F8 = capture images
    {
        const int pk = yoidgen_sl::probe_key_take();   // from Yoidgen's key table (extra diagnostics on)
        const bool f7 = (pk & 1) != 0, f8 = (pk & 2) != 0;
        if (f7) {
            std::scoped_lock _{m_mtx};
            m_dump_requested = true;
        }
        if (f8) {
            std::scoped_lock _{m_mtx};
            if (m_cap_state == CapState::Idle || m_cap_state == CapState::Done) {
                m_slots.clear();
                m_cap_result.clear();
                m_cap_dir = "yoidgen_capture_" + file_stem();
                m_cap_state = CapState::Arming;
                m_cap_wait = 3;
            }
        }
        const bool f9 = (pk & 4) != 0;
        if (f9) {
            yoidgen_sl::request_trace(3, "yoidgen_sltrace_" + file_stem() + ".txt");
        }
        if (f8) {
            yoidgen_sl::request_capture("yoidgen_slcapture_" + file_stem());
            yoidgen_sl::request_present_capture("yoidgen_slcapture_" + file_stem() + "/at_present");
        }
    }
    yoidgen_sl::on_present();

    // capture state machine (present thread)
    CapState st;
    {
        std::scoped_lock _{m_mtx};
        st = m_cap_state;
    }
    if (st == CapState::Arming) {
        std::scoped_lock _{m_mtx};
        if (--m_cap_wait <= 0) {
            // create one engine texture per seen source, same description
            for (auto& s : m_slots) {
                if (s.src != nullptr && s.clone == nullptr) {
                    try {
                        s.clone = s.src->clone();
                    } catch (...) {
                        s.clone = nullptr;
                        s.note = "clone failed";
                    }
                }
            }
            m_cap_state = CapState::Copying;
            m_cap_wait = 3;
        }
    } else if (st == CapState::Copying) {
        std::scoped_lock _{m_mtx};
        if (--m_cap_wait <= 0) {
            m_cap_state = CapState::Waiting;
            m_cap_wait = 4;   // let the GPU finish the frames that contain the copies
        }
    } else if (st == CapState::Waiting) {
        bool go = false;
        {
            std::scoped_lock _{m_mtx};
            go = --m_cap_wait <= 0;
        }
        if (go) {
            readback_all();
            std::scoped_lock _{m_mtx};
            m_cap_state = CapState::Done;
        }
    }
}

void YoidgenProbe::on_post_present() {
    trace("present returned");
    std::string file;
    std::string text;
    {
        std::scoped_lock _{m_mtx};
        if (m_trace_frames_left > 0 && --m_trace_frames_left == 0) {
            std::ostringstream os;
            os << "Frame-order trace (ms from first event, thread id, layer):\n";
            for (const auto& e : m_trace) {
                char buf[64];
                snprintf(buf, sizeof(buf), "  %8.3f  tid %6u  ", e.ms, e.tid);
                os << buf << e.what;
                if (e.layer) os << "  @" << e.layer;
                os << "\n";
            }
            m_trace_text = os.str();
            m_trace.clear();
            file = m_pending_dump_file;
            text = m_report + "\n" + m_trace_text;
        }
    }
    if (!file.empty()) {
        try {
            std::ofstream f(file, std::ios::trunc);
            f << text;
        } catch (...) {
        }
    }
}

// ------------------------------------------------------------------------------------------------ dump

void YoidgenProbe::dump(sdk::renderer::layer::Scene* scene) {
    std::string out;
    out += "==== Yoidgen probe v2 ====  label: " + std::string(m_label) + "\n\n";
    out += "Present chain:\n" + describe_present_chain() + "\n";

    std::string tree;
    std::vector<sdk::renderer::layer::Scene*> scenes;
    if (auto root = sdk::renderer::get_root_layer()) {
        walk_layers(root, 0, tree, &scenes);
    } else {
        tree = "  (root layer not found)\n";
    }

    out += "Scene layers (" + std::to_string(scenes.size()) + "), main = @" + std::to_string((uintptr_t)scene) + ":\n";
    for (auto s : scenes) {
        out += describe_scene(s);
    }
    out += "\nRender layer tree (type, address, priority, TargetState properties; ShadowCast layers omitted):\n" + tree;

    const auto file = "yoidgen_probe_" + file_stem() + ".txt";
    {
        std::scoped_lock _{m_mtx};
        m_report = out;
        m_trace_frames_left = 3;
        m_trace.clear();
        m_pending_dump_file = file;
        m_last_file = file;
    }
    try {
        std::ofstream f(file, std::ios::trunc);
        f << out;   // rewritten with the frame-order trace appended after 3 frames
    } catch (...) {
    }
    spdlog::info("[YoidgenProbe] dump -> {}", file);
}

// ------------------------------------------------------------------------------------------------ UI

// The game's own camera-input values (2026-11-26): a small script in REFramework's Lua engine hooks the game's camera
// operate controller and hands its numbers to yoidgen_sl::cam_push() once per game frame.
void YoidgenProbe::on_lua_state_created(sol::state& lua) {
    lua.set_function("yoidgen_cam_ctx", [](double kind, double inop, double ys, double yw, double ps, double pw, double body, double body_ok, double lim_ok,
                                           sol::optional<double> aim3p) {
        yoidgen_sl::cam_ctx_push(kind, inop, ys, yw, ps, pw, body, body_ok, lim_ok, aim3p.value_or(0.0));   // port_cam_ctx_edit.py, port_aim_margin_edit.py
    });
    lua.set_function("yoidgen_cam_type", [](double t) { yoidgen_sl::cam_type_push(int(t)); });   // port_auto_mode_edit.py
    lua.set_function("yoidgen_scope_replace", []() { return yoidgen_sl::scope_replace(); });   // port_scope_replace_edit.py
    lua.set_function("yoidgen_sight_ctx", [](double scope_vis, double dot_ads, sol::table p) {   // port_scope_sight_edit.py
        float v[16]{};
        for (int i = 0; i < 16; ++i) v[i] = (float)p.get_or(i + 1, 0.0);
        yoidgen_sl::sight_ctx_push(scope_vis, dot_ads, v, 16);
    });
    lua.set_function("yoidgen_cam_push", [](double is_mouse, double yaw_speed, double pitch_speed, double yaw_max, double pitch_max, double acc_s, double dec_s,
                                            double raw_x, double raw_y, double intensity, double op, double mouse_x, double mouse_y) {
        yoidgen_sl::cam_push(is_mouse, yaw_speed, pitch_speed, yaw_max, pitch_max, acc_s, dec_s, raw_x, raw_y, intensity, op, mouse_x, mouse_y);
    });
    try {
        lua.do_string(R"--yoidgen--(
local op = nil
local op_n, op_idle_run = 0, 0   -- operate controller calls since the last frame; frames in a row without one (port_cam_ctx2_edit.py)
local function try(f, d) local ok, v = pcall(f) if ok and v ~= nil then return v end return d end
local function fld(o, n, d) if o == nil then return d end return try(function() return o:get_field(n) end, d) end
local function call(o, n, d) if o == nil then return d end return try(function() return o:call(n) end, d) end
local function push()
    if op == nil then return end
    local cs = try(function() return sdk.get_managed_singleton("app.CameraSystem") end)
    local inp = fld(cs, "_InputSubSystem")
    local raw = fld(inp, "_CameraVecRaw")
    local mv = fld(inp, "_MouseVec2")
    local acc_r, dec_r = call(op, "get_AccelerationRateYaw", 1.0), call(op, "get_DeccelerateRateYaw", 1.0)
    if acc_r <= 0 then acc_r = 1.0 end
    if dec_r <= 0 then dec_r = 1.0 end
    yoidgen_cam_push(try(function() return op:call("isMouse") and 1 or 0 end, 0), fld(op, "_YawSpeed", 0.0), fld(op, "_PitchSpeed", 0.0),
        call(op, "get_YawSpeedMax", 0.0), call(op, "get_PitchSpeedMax", 0.0), call(op, "get_AccelerateTimeYaw", 0.0) / acc_r,
        call(op, "get_DeccelerateTimeYaw", 0.0) / dec_r, raw and raw.x or 0.0, raw and raw.y or 0.0, fld(inp, "_CameraVecIntensity", 0.0),
        try(function() return op:get_address() end, 0) + 0.0, mv and mv.x or 0.0, mv and mv.y or 0.0)
end
pcall(function()
    local m = sdk.find_type_definition("app.CameraOperateController"):get_method("updateOperateRotation")
    sdk.hook(m, function(args) op = sdk.to_managed_object(args[2]); op_n = op_n + 1 end, function(ret) pcall(push) return ret end)
end)
-- camera context (port_cam_ctx_edit.py): who owns the camera, locked input, the live turn range, the body's facing
-- the game's own cameras (seen in play: cutscenes, papers / item box, inspect, scripted pickups, grabs, windows); any
-- other controller (PlayerFPS / PlayerTPS / ADS / Bike / one not seen yet) keeps the input turn
local game_kinds = { ["app.EventCameraController"] = true, ["app.FixedCameraController"] = true, ["app.DetailSearchCameraController"] = true,
                     ["app.ConstTargetCameraController"] = true, ["app.GrappleCameraController"] = true, ["app.GimmickCameraController"] = true,
                     ["app.ActionCameraController"] = true, ["app.InactiveCameraController"] = true, ["app.PhotoModeCameraController"] = true }
local last_busy, last_kind, last_name = -1, 2, ""
local function rv(v, n)
    local x = try(function() return v[n] end, nil)
    if type(x) ~= "number" then x = fld(v, n, 0) end
    return type(x) == "number" and x or 0
end
local function ctx_push()
    local cs = try(function() return sdk.get_managed_singleton("app.CameraSystem") end)
    if cs == nil then return end
    local inp = fld(cs, "_InputSubSystem")
    local inop = try(function() return inp:call("isInoperable") and 1 or 0 end, 0)
    -- the game not running its camera operation (ladder climb-on): it takes no camera input either
    if op_n == 0 then op_idle_run = op_idle_run + 1 else op_idle_run = 0 end
    op_n = 0
    if op_idle_run >= 2 then inop = 1 end
    local bls = fld(cs, "_CameraBlenders")
    local bl = try(function() return bls[0] end)
    if bl == nil then bl = try(function() return bls:get_element(0) end) end
    local busy = call(bl, "get_BusyCameraController", nil)
    local kind = 2
    if busy ~= nil then
        local a = try(function() return busy:get_address() end, 0)
        if a ~= last_busy then
            last_busy = a
            local nm = try(function() return busy:get_type_definition():get_full_name() end, "")
            last_kind = game_kinds[nm] and 1 or 0
            last_name = nm
        end
        kind = last_kind
    else
        last_busy = -1
    end
    local ys, yw, ps, pw, lim_ok = -180, 360, -60, 120, 0
    if op ~= nil then
        local yr, pr = call(op, "get_YawRangeDeg", nil), call(op, "get_PitchRangeDeg", nil)
        if yr ~= nil and pr ~= nil then ys, yw, ps, pw, lim_ok = rv(yr, "s"), rv(yr, "r"), rv(pr, "s"), rv(pr, "r"), 1 end
    end
    local body, body_ok = 0, 0
    local cm = try(function() return sdk.get_managed_singleton("app.CharacterManager") end)
    local pc = fld(cm, "<PlayerContextFast>k__BackingField", nil) or call(cm, "get_PlayerContextFast", nil)
    local q = call(pc, "get_Rotation", nil)
    if q ~= nil and q.w ~= nil then
        body = math.deg(math.atan(2 * (q.x * q.z + q.w * q.y), 1 - 2 * (q.x * q.x + q.y * q.y)))   -- the body's +Z (forward)
        body_ok = 1
    end
    -- third-person aiming (port_aim_margin_edit.py): the shoulder camera in one of its Hold states
    local aim3p = 0
    if busy ~= nil and last_name == "app.PlayerTPSCameraController" then
        local st = fld(busy, "_CurrentPlayerCameraState", nil)
        local sn = st ~= nil and try(function() return st:call("ToString") end, "") or ""
        if type(sn) == "string" and sn:find("Hold", 1, true) then aim3p = 1 end
    end
    yoidgen_cam_ctx(kind, inop, ys, yw, ps, pw, body, body_ok, lim_ok, aim3p)
    -- camera type for auto mode (port_auto_mode_edit.py): 1 third person, 2 first person, 3 aiming (dot sight / scope), 0 other
    local ct = 0
    if busy ~= nil then
        if last_name == "app.PlayerTPSCameraController" then ct = 1
        elseif last_name == "app.PlayerFPSCameraController" then ct = 2
        elseif last_name == "app.ADSCameraController" then ct = 3 end
    end
    yoidgen_cam_type(ct)
end
re.on_frame(function() pcall(ctx_push) end)
-- scopes and dot sights (port_scope_sight_edit.py; port_scope_layers_edit.py: the scope is read in its own late
-- update, with the camera direction it was made for, so the warp can pair it with the frame it was drawn into)
local ys_scope, ys_dots, ys_dot, ys_hooked = nil, {}, 0, false
-- the game's scope replaced (port_scope_replace_edit.py): while it is up its filter is made neutral right after the game set
-- it (circles pushed off screen, no reticle, no blur, no 2x lens image - the zoom is rendered by Yoidgen instead)
local ys_neutral, ys_lens = false, 0
-- (port_scope_transition_edit.py) mode bit 2: the scope's post-effect manual layer off while Yoidgen replaces the scope,
-- raise / lower included; every object switched off is switched back on at its first update with the scope up after that
local ys_pe = {}
local function scope_layer(s, vis)
    if ((yoidgen_scope_replace() or 0) & 2) ~= 0 then
        pcall(function() s:call("setEnablePostEffectManualLayer", false) end)
        ys_pe[s:get_address()] = s
    elseif vis == 1 and next(ys_pe) ~= nil then
        for a, o in pairs(ys_pe) do
            pcall(function() o:call("setEnablePostEffectManualLayer", true) end)
            ys_pe[a] = nil
        end
    end
end
local ys_tail = 0   -- (port_scope_tail_hud_edit.py) scope updates left to keep it neutral after it was last visible
local function scope_hide(s, vis)
    ys_neutral = false
    if (yoidgen_scope_replace() or 0) == 0 then ys_tail = 0; return end
    -- raise: the controller is active before the scope counts as visible; lower: visible drops while it still fades out
    if vis == 1 then ys_tail = 90 elseif ys_tail > 0 then ys_tail = ys_tail - 1 end
    if vis ~= 1 and ys_tail == 0 and fld(s, "_IsActive", false) ~= true then return end
    local cf = fld(s, "_ScopeCustomFilter", nil)
    if cf == nil then return end
    pcall(function() cf:call("set_ScopeScale", 50.0) end)
    pcall(function() cf:call("set_FrontRingRadius", 50.0) end)
    pcall(function() cf:call("set_VignettingRadius", 50.0) end)
    pcall(function() cf:call("set_LensImageScale", 1.0) end)
    pcall(function() cf:call("set_ReticleScale", 0.0) end)
    pcall(function() cf:call("set_OutOfLensBlurRate", 0.0) end)
    pcall(function() cf:call("set_VignettingBlur", 0.0) end)
    ys_neutral = true
end
local function num(x) return type(x) == "number" and x or 0 end
local function scope_read(s)
    local p = {}
    for i = 1, 16 do p[i] = 0 end
    local vis = (fld(s, "_IsActive", false) == true and fld(s, "_IsVisible", false) == true) and 1 or 0
    if vis == 1 then
        local cf = fld(s, "_ScopeCustomFilter", nil)
        if cf ~= nil then
            local v = call(cf, "get_ScopeOffset", nil); if v ~= nil then p[1], p[2] = rv(v, "x"), rv(v, "y") end
            p[3] = num(call(cf, "get_ScopeScale", 0))
            v = call(cf, "get_ReticleOffset", nil); if v ~= nil then p[4], p[5] = rv(v, "x"), rv(v, "y") end
            p[6] = num(call(cf, "get_ReticleScale", 0))
            v = call(cf, "get_FrontRingOffset", nil); if v ~= nil then p[7], p[8] = rv(v, "x"), rv(v, "y") end
            p[9] = num(call(cf, "get_FrontRingRadius", 0))
            v = call(cf, "get_VignettingOffset", nil); if v ~= nil then p[10], p[11] = rv(v, "x"), rv(v, "y") end
            p[12] = num(call(cf, "get_VignettingRadius", 0))
            p[13] = num(call(cf, "get_LensImageScale", 0))
            -- (port_scope_hide_edit.py) our own neutral 1 read back: the game did not set it this frame - the last real value
            if ys_neutral and p[13] == 1.0 and ys_lens > 0 then p[13] = ys_lens else ys_lens = p[13] end
        end
        -- the zoom (port_scope_zoom_edit.py)
        p[14] = num(fld(s, "_ZoomIndex", -1))
        p[15] = num(call(s, "getZoomRatio", -1))
        p[16] = num(call(s, "getZoomRate", -1))
    end
    return vis, p
end
pcall(function()
    local m = sdk.find_type_definition("app.ScopeCameraControllerV3"):get_method("onLateUpdate")
    sdk.hook(m, function(args)
        local o = sdk.to_managed_object(args[2])
        if o ~= nil then pcall(function() o:add_ref() end); ys_scope = o end
    end, function(r)
        pcall(function()
            if ys_scope ~= nil then
                local vis, p = scope_read(ys_scope)
                pcall(scope_hide, ys_scope, vis)
                pcall(scope_layer, ys_scope, vis)
                ys_hooked = true
                yoidgen_sight_ctx(vis, ys_dot, p)
            end
        end)
        return r
    end)
end)
pcall(function()
    local m = sdk.find_type_definition("app.DotSightViewController"):get_method("lateUpdate")
    sdk.hook(m, function(args)
        local o = sdk.to_managed_object(args[2])
        if o ~= nil then pcall(function() o:add_ref() end); ys_dots[o:get_address()] = o end
    end, function(r) return r end)
end)
local function sight_push()
    local dot = 0
    for _, o in pairs(ys_dots) do
        if fld(o, "_IsActive", false) == true and fld(o, "_IsADSMode", false) == true and fld(o, "_IsHold", false) == true then dot = 1 end
    end
    ys_dot = dot
    if not ys_hooked then   -- no scope update this frame: none up
        local p = {}
        for i = 1, 16 do p[i] = 0 end
        yoidgen_sight_ctx(0, dot, p)
    end
    ys_hooked = false
end
re.on_frame(function() pcall(sight_push) end)
)--yoidgen--");
    } catch (...) {
        spdlog::error("[YoidgenProbe] camera reader script failed");
    }
}

void YoidgenProbe::on_draw_ui() {
    if (!yoidgen_sl::diag_on()) return;   // with Yoidgen's "extra diagnostics" only
    ImGui::SetNextItemOpen(false, ImGuiCond_::ImGuiCond_FirstUseEver);
    if (!ImGui::CollapsingHeader("Yoidgen Probe")) {
        return;
    }

    double sum = 0, mx = 0;
    size_t n = std::min<size_t>(m_present_i, m_present_dt.size());
    for (size_t i = 0; i < n; ++i) {
        sum += m_present_dt[i];
        mx = std::max(mx, m_present_dt[i]);
    }
    const double avg = n ? sum / n : 0.0;
    ImGui::Text("Presents: %llu   avg %.2f ms (%.1f fps)   max %.2f ms", (unsigned long long)m_presents, avg, avg > 0 ? 1000.0 / avg : 0.0, mx);
    ImGui::Text("Main scene draws: %llu", (unsigned long long)m_scene_draws);

    CamSample c;
    std::string report, trace_text, cap_result, last_file;
    CapState cap_state;
    {
        std::scoped_lock _{m_mtx};
        c = m_cam;
        report = m_report;
        trace_text = m_trace_text;
        cap_result = m_cap_result;
        cap_state = m_cap_state;
        last_file = m_last_file;
    }
    ImGui::Text("Projection: m00 %.4f m11 %.4f m22 %.6f m32 %.6f  jitter (%.6f, %.6f)  %s",
        c.m00, c.m11, c.m22, c.m32, c.jitter_x, c.jitter_y, c.reversed_z ? "reversed-Z" : "standard Z");

    ImGui::InputText("Label (used in file names)", m_label, sizeof(m_label));
    if (ImGui::Button("Dump renderer info")) {
        std::scoped_lock _{m_mtx};
        m_dump_requested = true;
    }
    ImGui::SameLine();
    const bool busy = cap_state == CapState::Arming || cap_state == CapState::Copying || cap_state == CapState::Waiting;
    if (busy) {
        ImGui::TextDisabled("capturing...");
    } else if (ImGui::Button("Capture images (DDS)")) {
        std::scoped_lock _{m_mtx};
        m_slots.clear();
        m_cap_result.clear();
        m_cap_dir = "yoidgen_capture_" + file_stem();
        m_cap_state = CapState::Arming;
        m_cap_wait = 3;
    }
    if (!last_file.empty()) {
        ImGui::TextDisabled("Last dump: %s", last_file.c_str());
    }
    ImGui::TextDisabled("Hotkeys in gameplay: F7 = dump renderer info, F8 = capture images (layer + Streamline), F9 = Streamline trace.");

    ImGui::Text("Streamline tap: %s", yoidgen_sl::status().c_str());
    {
        int fm = yoidgen_present::flip_meter();
        if (ImGui::Combo("Flip metering (experiment)", &fm, "off\0batch of 1 before every present (our timing)\0batch = multiplier per real frame, generated frames at once (hardware spaces them)\0"))
            yoidgen_present::set_flip_meter(fm);
        bool fw = yoidgen_present::flip_watch();
        if (ImGui::Checkbox("Flip watcher for Ctrl+F1 (diagnostic: polls what reached the screen ~1 ms)", &fw)) yoidgen_present::set_flip_watch(fw);
        bool cg = yoidgen_sl::cam_gate(), cc = yoidgen_sl::cam_clamp();
        if (ImGui::Checkbox("Zero input while the game owns the camera (cutscenes, menus, inspect, grabs, locked input, ladder climb-on); late warp stays on", &cg)) yoidgen_sl::set_cam_gate(cg);
        if (ImGui::Checkbox("Keep the warp inside the game's view range (ladders, pitch limit)", &cc)) yoidgen_sl::set_cam_clamp(cc);
        ImGui::TextUnformatted(yoidgen_sl::cam_ctx_status().c_str());
    }
    if (ImGui::TreeNode("Flip metering spy (DLSS-G's calls to the driver; logging only)")) {
        ImGui::TextUnformatted(yoidgen_sl::flip_spy_status().c_str());
        ImGui::TreePop();
    }
    {
        bool force = yoidgen_sl::force_fg_off();
        if (ImGui::Checkbox("Force DLSS Frame Generation off (keep game's FG inputs)", &force)) {
            yoidgen_sl::set_force_fg_off(force);
        }
        const auto m = yoidgen_sl::game_fg_mode();
        ImGui::SameLine();
        ImGui::TextDisabled(m == UINT32_MAX ? "(game has not set FG options)" : "(game FG mode %u)", m);
        bool rel = yoidgen_sl::fg_release();
        if (ImGui::Checkbox("While forced off: let DLSS-G free its memory (about 0.6 GB; waits while the present thread switches)", &rel)) yoidgen_sl::set_fg_release(rel);
        const auto fl = yoidgen_sl::game_fg_flags();
        ImGui::SameLine();
        ImGui::TextDisabled("(game's FG flags %u: %s)", fl, (fl & 8u) != 0 ? "the game asks DLSS-G to KEEP its memory when off" : "the game does not ask DLSS-G to keep its memory when off");
    }
    {
        int mm = yoidgen_sl::mouse_model() >= 3 ? 0 : yoidgen_sl::mouse_model() == 2 ? 1 : 2;
        if (ImGui::Combo("Mouse / camera model", &mm, "game values: speeds, ramps and stick curve read from the game (no calibration)\0fitted: learned sensitivity / stick table (2026-11-24/25)\0old (before 2026-11-24)\0")) {
            yoidgen_sl::set_mouse_model(mm == 0 ? 3 : mm == 1 ? 2 : 1);
        }
        ImGui::TextDisabled("%s", yoidgen_sl::cam_status().c_str());
    }
    {
        bool ck = yoidgen_sl::cal_keep();
        if (ImGui::Checkbox("Keep the calibration between sessions (yoidgen_calibration.txt next to the game)", &ck)) yoidgen_sl::set_cal_keep(ck);
        ImGui::TextDisabled("%s", yoidgen_sl::cal_keep_status().c_str());
    }
    {
        bool pc = yoidgen_sl::pad_curve();
        if (ImGui::Checkbox("Controller: learn the game's stick response (turn rate by deflection) instead of one fixed rate", &pc)) yoidgen_sl::set_pad_curve(pc);
        bool pcn = yoidgen_sl::pad_cont();
        if (ImGui::Checkbox("Controller: read the stick's counts continuously (experiment 2026-11-26: user found it worse)", &pcn)) yoidgen_sl::set_pad_cont(pcn);
        bool ptk = yoidgen_sl::pad_track();
        if (ImGui::Checkbox("Controller: the warp follows the game's own frame steps (trajectory; replaces the lead below)", &ptk)) yoidgen_sl::set_pad_track(ptk);
        float pl = yoidgen_sl::pad_lead();
        if (ImGui::SliderFloat("Controller: a game frame holds the stick's turn up to (x its frame time) past its input", &pl, 0.f, 1.5f, "%.2f")) yoidgen_sl::set_pad_lead(pl);
        bool pr = yoidgen_sl::pad_ramp();
        if (pc && ImGui::Checkbox("Controller: follow the game's ramp (the camera speeds up / slows down over a few frames)", &pr)) yoidgen_sl::set_pad_ramp(pr);
        if (pc) ImGui::TextDisabled("%s", yoidgen_sl::pad_curve_status().c_str());
    }
    if (ImGui::Button("Log the mouse / camera model for 30 s (csv, one row per game frame)")) {
        yoidgen_sl::start_mouse_log(30.0, "yoidgen_mouse_log_" + file_stem() + ".csv");
    }
    if (const auto ms = yoidgen_sl::mouse_log_status(); !ms.empty()) { ImGui::SameLine(); ImGui::TextDisabled("%s", ms.c_str()); }
    if (ImGui::Button("Trace Streamline calls (3 frames) [F9]")) {
        yoidgen_sl::request_trace(3, "yoidgen_sltrace_" + file_stem() + ".txt");
    }
    if (auto r = yoidgen_sl::last_capture_result(); !r.empty() && ImGui::TreeNode("Last Streamline capture")) {
        ImGui::TextUnformatted(r.c_str());
        ImGui::TreePop();
    }
    if (!cap_result.empty() && ImGui::TreeNode("Last capture")) {
        ImGui::TextUnformatted(cap_result.c_str());
        ImGui::TreePop();
    }
    if (!report.empty() && ImGui::TreeNode("Last dump")) {
        ImGui::TextUnformatted(report.c_str());
        ImGui::TreePop();
    }
    if (!trace_text.empty() && ImGui::TreeNode("Frame order")) {
        ImGui::TextUnformatted(trace_text.c_str());
        ImGui::TreePop();
    }
}
