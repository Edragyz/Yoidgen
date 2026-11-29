#pragma once

// Yoidgen probe v2 (read-only for the game; writes files only).
//   Dump:    render layer tree + every TargetState with size/format, every Scene layer's camera,
//            PrepareOutput/Output targets, present chain, frame-order trace.
//            Each dump goes to its own file: yoidgen_probe_<time>_<label>.txt
//   Capture: copies candidate images at exact points in the frame with the engine's own
//            RenderContext::copy_texture, then reads them back and writes DDS files to
//            yoidgen_capture_<time>_<label>/ : scene colour, depth and motion vectors before
//            post-processing, the overlay targets before/after the UI is drawn, and the colour of
//            every secondary scene layer (weapon scope, item viewer, ...).
// Output: REFramework UI ("Yoidgen Probe"), files in the game folder.

#include <array>
#include <chrono>
#include <mutex>
#include <string>
#include <vector>

#include "Mod.hpp"

struct ID3D12Resource;

class YoidgenProbe : public Mod {
public:
    static std::shared_ptr<YoidgenProbe>& get();

    std::string_view get_name() const override { return "YoidgenProbe"; }

    std::optional<std::string> on_initialize() override;
    void on_draw_ui() override;
    void on_lua_state_created(sol::state& lua) override;
    void on_present() override;
    void on_post_present() override;

    void on_scene_layer_draw(sdk::renderer::layer::Scene* layer, void* render_context) override;
    bool on_pre_scene_layer_draw(sdk::renderer::layer::Scene* layer, void* render_context) override;
    void on_post_effect_layer_draw(sdk::renderer::layer::PostEffect* layer, void* render_context) override;
    bool on_pre_post_effect_layer_draw(sdk::renderer::layer::PostEffect* layer, void* render_context) override;
    void on_overlay_layer_draw(sdk::renderer::layer::Overlay* layer, void* render_context) override;
    bool on_pre_overlay_layer_draw(sdk::renderer::layer::Overlay* layer, void* render_context) override;

private:
    using clock = std::chrono::steady_clock;

    // ---- dump
    void trace(const char* what, const void* layer = nullptr);
    void dump(sdk::renderer::layer::Scene* scene);
    std::string describe_layer_targets(sdk::renderer::RenderLayer* layer, const std::string& indent);
    void walk_layers(sdk::renderer::RenderLayer* layer, int depth, std::string& out, std::vector<sdk::renderer::layer::Scene*>* scenes);
    std::string describe_scene(sdk::renderer::layer::Scene* scene);
    std::string describe_present_chain();
    void track_camera(sdk::renderer::layer::Scene* scene);
    std::string file_stem() const;

    std::mutex m_mtx;
    std::string m_report;
    std::string m_trace_text;
    std::string m_last_file;
    bool m_dump_requested{false};
    bool m_auto_dumped{false};
    char m_label[64]{"gameplay"};
    clock::time_point m_start{clock::now()};

    struct TraceEvent { double ms; uint32_t tid; std::string what; const void* layer; };
    std::vector<TraceEvent> m_trace;
    int m_trace_frames_left{0};
    clock::time_point m_trace_t0{};
    std::string m_pending_dump_file;

    clock::time_point m_last_present{};
    std::array<double, 240> m_present_dt{};
    size_t m_present_i{0};
    uint64_t m_presents{0};

    struct CamSample { float jitter_x, jitter_y; float m00, m11, m22, m32, m23; bool reversed_z; };
    CamSample m_cam{};
    uint64_t m_scene_draws{0};
    sdk::renderer::layer::Scene* m_main_scene{nullptr};   // last fully rendered scene layer seen

    // ---- capture
    enum class CapState { Idle, Arming, Copying, Waiting, Done };
    struct Slot {
        std::string name;                         // file name
        sdk::renderer::Texture* src{nullptr};     // seen this frame
        sdk::renderer::Texture* clone{nullptr};   // engine texture we copy into
        bool copied{false};
        std::string note;
    };
    Slot& slot(const std::string& name);
    void capture_point(const std::string& name, sdk::renderer::Texture* src, void* render_context);
    sdk::renderer::Texture* texture_of(sdk::renderer::TargetState* state);
    void readback_all();
    bool readback_one(Slot& s, ID3D12Resource* res, const std::string& dir, std::string& note, int state_before, const std::string& prefix);

    CapState m_cap_state{CapState::Idle};
    std::vector<Slot> m_slots;
    int m_cap_wait{0};
    std::string m_cap_dir;
    std::string m_cap_result;
    int m_secondary_scene_index{0};   // per-frame counter for naming secondary scenes
};
