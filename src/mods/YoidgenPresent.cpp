#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <spdlog/spdlog.h>

#include "REFramework.hpp"
#include "D3D12Hook.hpp"
#include "YoidgenPresent.hpp"
#include "YoidgenSL.hpp"

using Microsoft::WRL::ComPtr;

namespace yoidgen_present {
namespace {
double now_s() {
    static const double inv = [] {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        return 1.0 / double(f.QuadPart);
    }();
    LARGE_INTEGER c{};
    QueryPerformanceCounter(&c);
    return double(c.QuadPart) * inv;
}

double ema(double old, double v, uint64_t n) {
    return n <= 1 ? v : old * 0.95 + v * 0.05;
}

class PresentThread final : public D3D12Hook::SwapRedirect {
public:
    static PresentThread& get() {
        static PresentThread* p = new PresentThread();   // never destroyed: the hook may call it until exit
        return *p;
    }

    void set_wanted(bool on) {
        m_wanted = on;
        auto& hook = g_framework->get_d3d12_hook();
        if (on && hook) hook->set_swap_redirect(this);
        std::scoped_lock _{m_mutex};
        if (on && !m_live) m_stats.status = "armed: change the window mode or resolution once to switch over";
        if (!on && m_live) m_stats.status = "running until the next window mode / resolution change";
    }

    void set_wait_gpu(bool on) { m_wait_gpu = on; }
    void set_passthrough(bool on) { m_passthrough = on; }
    void set_handler(FrameHandler* h) { m_handler = h; }
    void set_skip_gen(bool on) { m_skip_gen_present = on; }
    void set_meter(int mode) {
        m_meter = mode;
        yoidgen_sl::set_flip_meter_active(mode != 0);
    }
    int meter() const { return m_meter.load(); }
    std::atomic<int> m_meter{0};
    std::atomic<bool> m_cur_real{false};   // present thread: the next present_now() is the real frame's
    void set_refresh(double s) { m_refresh_period = s; }
    void set_guard(bool on) { m_guard = on; }
    void set_uncapped(bool on) { m_uncapped = on; }
    void set_sl_gate(bool on) { m_sl_gate = on; }
    void set_flip_first(bool on) { m_flip_first = on; }
    void set_anchor_beat(bool on) { m_anchor_beat = on; }
    void set_beat_creep(bool on) { m_creep = on; }
    void set_gpu_hold(double ms) { m_gpu_hold = ms > 0.0 ? (ms < 6.0 ? ms : 6.0) * 0.001 : 0.0; }
    void set_limiter_follow(bool on, double margin_s) { m_follow = on; m_follow_margin = margin_s; }
    void set_two_stage(bool on) { m_two_stage = on; }
    void set_real_after_done(bool on) { m_real_after_done = on; }
    void set_present_ahead(double ms) { m_present_ahead = ms > 0.0 ? (std::min)(ms, 4.0) * 0.001 : 0.0; }
    void set_present_ahead_gen(bool on) { m_ahead_gen = on; }
    void set_real_spin(double spin_ms, double delay_ms) {
        m_real_spin = spin_ms > 0.0 ? (std::min)(spin_ms, 2.0) * 0.001 : 0.0;
        m_real_spin_delay = (std::max)(0.0, (std::min)(delay_ms, 3.0)) * 0.001;
    }
    // present log: one line per present from `delay` s on, for `secs` s, to line up with a PresentMon capture
    void request_flight_dump() { m_ring_dump = true; }
    void set_flip_watch(bool on) { m_fw_on = on; }
    void set_flight(bool on) { m_ring_on = on; m_fw_on = on; }   // Ctrl+F1's recorders (extra diagnostics)
    bool flip_watch() const { return m_fw_on.load(); }
    void start_present_log(double delay, double secs) {
        const double t = now_s() + delay;
        m_plog_from = t;
        m_plog_until = t + secs;
        m_plog_req = true;
        std::scoped_lock _{m_mutex};
        m_plog_status = "starts in " + std::to_string((int)delay) + " s (close the menu, start the PresentMon capture)";
    }
    std::string present_log_status() {
        std::scoped_lock _{m_mutex};
        return m_plog_status;
    }
    void set_pace(double s) { m_pace_interval = s; }
    void set_max_latency(uint32_t n) {
        auto& hook = g_framework->get_d3d12_hook();
        auto* sc = hook ? hook->get_swap_chain() : nullptr;
        if (sc == nullptr) return;
        ComPtr<IDXGISwapChain2> sc2;
        UINT now = 0;
        if (SUCCEEDED(sc->QueryInterface(IID_PPV_ARGS(&sc2))) && SUCCEEDED(sc2->SetMaximumFrameLatency(n)) &&
            SUCCEEDED(sc2->GetMaximumFrameLatency(&now))) {
            std::scoped_lock _{m_mutex};
            m_stats.max_latency = now;
        }
    }
    uint32_t current_slot() const { return m_index; }
    uint32_t slot_count() {
        std::scoped_lock _{m_mutex};
        return m_count;
    }
    bool live() const { return m_live; }
    // DLSS-G must hold its resources at the ResizeBuffers that switches this thread on (released there, frame pacing was
    // broken until the game was restarted: 2026-11-24). Releasing once it runs is fine.
    double next_real_slot() const {   // (called from the handler on this thread, before pace_real)
        const double T = m_pace_interval;
        if (T <= 0.0 || !m_wait_gpu || m_base <= 0.0) return 0.0;
        return m_base + T;
    }
    bool fg_release_ok() const {
        const bool w = m_wanted, l = m_live;
        if (!w && !l) return true;
        return w && l && now_s() - m_live_since.load() > 3.0;
    }
    void proxy_info(uint32_t& count, uint64_t& width, uint32_t& height, uint32_t& format) {
        std::scoped_lock _{m_mutex};
        count = (uint32_t)m_proxy.size();
        width = m_desc.Width;
        height = m_desc.Height;
        format = (uint32_t)m_desc.Format;
    }

    Stats stats() {
        std::scoped_lock _{m_mutex};
        Stats s = m_stats;
        s.wanted = m_wanted;
        s.live = m_live;
        s.wait_gpu = m_wait_gpu;
        s.skip_gen_present = m_skip_gen_present;
        s.refresh_ms = m_refresh_period.load() * 1000.0;
        s.guard = m_guard;
        s.sl_gate = m_sl_gate;
        s.sl_gate_ms = s.sl_gate_waits > 0 ? m_sl_gate_total * 1000.0 / double(s.sl_gate_waits) : 0.0;
        s.pace_interval_ms = m_pace_interval.load() * 1000.0;
        s.pacing = s.pace_interval_ms > 0.0;
        s.buffers = m_count;
        s.format = (uint32_t)m_desc.Format;
        s.game_wait_ms = m_game_frames > 0 ? m_game_wait_total * 1000.0 / double(m_game_frames) : 0.0;
        s.held_presents = m_held_n.load();
        s.rel_late_ms = m_rel_late_ema.load();
        s.rel_late_over = m_rel_over.load();
        s.real_spun = m_spun.load();
        return s;
    }

    // ---- SwapRedirect (game thread) ----

    bool on_game_present(D3D12Hook& hook, UINT sync_interval, UINT flags) override {
        if (!m_live) return false;
        std::unique_lock lk{m_mutex};
        if (!m_live || m_count == 0 || m_draining) return false;
        auto* queue = hook.get_command_queue();
        if (queue == nullptr) return false;
        m_queue = queue;

        const double t = now_s();
        // REFramework's menu switches generated frames off: keep the timing figures to gameplay
        const bool measure = !g_framework->is_drawing_ui();
        if (m_last_call > 0.0 && measure) {
            const double dt = (t - m_last_call) * 1000.0;
            if (dt < 250.0) {
                m_stats.game_interval_ms = ema(m_stats.game_interval_ms, dt, ++m_call_n);
                if (dt > m_call_max) m_call_max = dt;
            }
        }
        if (t - m_call_window > 1.0) {
            m_stats.game_interval_max_ms = m_call_max;
            m_call_max = 0.0;
            m_call_window = t;
        }
        m_last_call = t;
        ID3D12CommandQueue* fq = queue;
        ++m_frame_value;
        if (FAILED(fq->Signal(m_frame_fence.Get(), m_frame_value))) {
            ++m_stats.failures;
            return false;
        }
        const UINT slot = m_index;
        m_busy[slot] = true;
        m_jobs.push_back(Job{slot, m_frame_value, sync_interval, flags, t, m_generation});
        ++m_jobs_pushed;
        m_index = (slot + 1) % m_count;
        m_cv.notify_all();

        // The game is about to render into the next proxy: its previous copy must be on the queue first.
        ++m_game_frames;
        const UINT next = m_index;
        if (m_busy[next]) {
            ++m_stats.game_waits;
            const double w0 = now_s();
            if (!m_cv.wait_for(lk, std::chrono::milliseconds(250), [&] { return !m_busy[next] || !m_live; })) {
                ++m_stats.wait_timeouts;
                spdlog::warn("[Yoidgen present] proxy {} still in use after 250 ms", next);
            }
            m_game_wait_total += now_s() - w0;
        }
        // two queues: the game renders into that proxy only once our queue has read it (normally long done)
        if (fq != queue && next < m_slot_done.size() && m_slot_done[next] != 0 && m_copy_fence) fq->Wait(m_copy_fence.Get(), m_slot_done[next]);
        return true;
    }

    // Game thread, inside DLSS-G's present, just before it queues its GPU wait for this frame on the swapchain's queue.
    // Anything queued after that wait runs only once the frame is rendered: generated frames for the previous interval
    // would flip late (7-9 ms after their Present; the monitor read 95/160 Hz at 120 fps). Hold the game until the
    // present thread has queued them.
    void before_sl_present() override {
        if (!m_live || !m_sl_gate || !m_wait_gpu) return;
        auto* const h = m_handler.load();
        // late warp only too (port_lw_gate_edit.py): without the hold the game's wait for its next frame was queued ahead
        // of this frame's warp + present, and every real frame waited for the next one to render (13 ms instead of 6.5)
        if (h == nullptr || m_passthrough.load()) return;
        std::unique_lock lk{m_mutex};
        if (!m_live || m_draining) return;
        if (m_jobs_finished >= m_jobs_pushed) {   // arrived after the present thread's work: no hold
            m_stats.sl_gate_recent_ms *= 0.9;
            return;
        }
        const double ri = m_real_interval > 0.0 ? m_real_interval : 1.0 / 60.0;
        const double limit = (std::min)(0.04, (std::max)(0.005, ri * 1.5));
        const double w0 = now_s();
        const bool ok = m_cv.wait_for(lk, std::chrono::microseconds((long long)(limit * 1e6)),
                                      [&] { return m_jobs_finished >= m_jobs_pushed || !m_live || m_draining; });
        ++m_stats.sl_gate_waits;
        if (!ok) ++m_stats.sl_gate_timeouts;
        const double held = now_s() - w0;
        m_sl_gate_total += held;
        m_stats.sl_gate_recent_ms = m_stats.sl_gate_recent_ms * 0.9 + held * 1000.0 * 0.1;
    }

    bool get_buffer(UINT index, REFIID riid, void** out, HRESULT& hr) override {
        if (!m_live) return false;
        std::scoped_lock _{m_mutex};
        if (!m_live) return false;
        if (index >= m_count || out == nullptr) {
            hr = DXGI_ERROR_INVALID_CALL;
            return true;
        }
        hr = m_proxy[index]->QueryInterface(riid, out);
        return true;
    }

    bool get_index(UINT& index) override {
        if (!m_live) return false;
        index = m_index;
        return true;
    }

    void before_resize() override {
        fw_drop();   // flip watcher: let go of the swapchain (port_flight_flips_edit.py)
        D3D12Hook::yg_gpu_hold(nullptr, 0, 0.0, 0.0);
        if (m_hold_fence && m_hold_value != 0) m_hold_fence->Signal(m_hold_value);
        std::unique_lock lk{m_mutex};
        m_was_live = m_live.load() || !m_proxy.empty();   // (after_create: carry over only a running present thread)
        if (!m_live && m_proxy.empty()) return;
        m_draining = true;
        if (!m_cv.wait_for(lk, std::chrono::seconds(2), [&] { return m_jobs.empty() && !m_worker_busy; })) {
            spdlog::warn("[Yoidgen present] present thread did not drain before ResizeBuffers");
        }
        m_stats.dropped += m_jobs.size();
        m_jobs.clear();
        m_jobs_finished = m_jobs_pushed;
        m_live = false;
        fw_drop();   // again, now that the present thread is drained (it may have fed the watcher meanwhile)
        ++m_generation;
        if (m_queue != nullptr && m_copy_fence) {
            // the game flushes before resizing; make sure our copies are done as well
            ++m_copy_value;
            m_queue->Signal(m_copy_fence.Get(), m_copy_value);
            wait_fence(m_copy_fence.Get(), m_copy_event, m_copy_value, 1000);
        }
        m_proxy.clear();
        m_busy.clear();
        m_slot_done.clear();
        m_count = 0;
        m_index = 0;
    }

    void after_create(IDXGISwapChain* sc) override {   // a new swapchain (DLSS-G toggled): its buffers, before the game fetches them
        std::scoped_lock _{m_mutex};
        m_draining = false;
        if (!m_wanted) return;
        if (!m_was_live) {   // the game's first swapchain (start): switching on inside it removed the device
            m_stats.status = "armed: change the window mode or resolution once to switch over";
            return;
        }
        if (sc == nullptr) {
            m_stats.status = "swapchain creation failed; staying off";
            return;
        }
        if (!create_proxies(sc)) {
            m_proxy.clear();
            m_busy.clear();
            m_count = 0;
            return;
        }
        ++m_generation;
        m_index = 0;
        m_live = true;
        m_live_since = now_s();
        m_stats.status = "running";
        spdlog::info("[Yoidgen present] live on a new swapchain: {} proxy back buffers {}x{} format {}", m_count, m_desc.Width, m_desc.Height,
                     (uint32_t)m_desc.Format);
    }

    void after_resize(HRESULT hr) override {
        std::scoped_lock _{m_mutex};
        m_draining = false;
        if (!m_wanted) {
            m_stats.status = "off";
            return;
        }
        if (FAILED(hr)) {
            m_stats.status = "ResizeBuffers failed; staying off";
            return;
        }
        if (!create_proxies()) {
            m_proxy.clear();
            m_busy.clear();
            m_count = 0;
            return;
        }
        ++m_generation;
        m_index = 0;
        m_live = true;
        m_live_since = now_s();
        m_stats.status = "running";
        spdlog::info("[Yoidgen present] live: {} proxy back buffers {}x{} format {}", m_count, m_desc.Width, m_desc.Height,
                     (uint32_t)m_desc.Format);
    }

private:
    struct Job {
        UINT slot;
        uint64_t fence_value;
        UINT sync;
        UINT flags;
        double t_call;
        uint64_t generation;
    };
    static constexpr uint32_t kAllocators = 8;

    PresentThread() = default;

    static bool wait_fence(ID3D12Fence* f, HANDLE ev, uint64_t v, DWORD ms) {
        if (f->GetCompletedValue() >= v) return true;
        if (FAILED(f->SetEventOnCompletion(v, ev))) return false;
        // the event is shared: a wait that timed out earlier can leave it signalled for an older value. Re-check.
        const ULONGLONG end = GetTickCount64() + ms;
        for (;;) {
            const ULONGLONG now = GetTickCount64();
            const DWORD r = WaitForSingleObject(ev, now >= end ? 0 : (DWORD)(end - now));
            if (f->GetCompletedValue() >= v) return true;
            if (r != WAIT_OBJECT_0) return false;
        }
    }

    // with m_mutex held
    bool create_proxies(IDXGISwapChain* sc_new = nullptr) {   // sc_new: a swapchain just created (the hook has not seen it yet)
        auto& hook = g_framework->get_d3d12_hook();
        ComPtr<IDXGISwapChain3> sc3;
        if (sc_new != nullptr && FAILED(sc_new->QueryInterface(IID_PPV_ARGS(&sc3)))) sc3.Reset();
        if (sc_new != nullptr && !sc3) {
            m_stats.status = "new swapchain: no IDXGISwapChain3";
            return false;
        }
        IDXGISwapChain3* const sc = sc3 ? sc3.Get() : (hook ? hook->get_swap_chain() : nullptr);
        ComPtr<ID3D12Resource> real0;
        if (sc3) {
            if (FAILED(sc3->GetBuffer(0, IID_PPV_ARGS(&real0)))) real0.Reset();
        } else if (hook && sc != nullptr) {
            if (FAILED(hook->get_buffer_original(0, IID_PPV_ARGS(&real0)))) real0.Reset();
        }
        ComPtr<ID3D12Device> dev;
        ID3D12Device* device = sc3 ? nullptr : (hook ? hook->get_device() : nullptr);
        if (device == nullptr && real0 && SUCCEEDED(real0->GetDevice(IID_PPV_ARGS(&dev)))) device = dev.Get();
        if (device == nullptr || sc == nullptr) {
            m_stats.status = "no device / swapchain yet";
            return false;
        }
        if (!init_device(device)) return false;

        DXGI_SWAP_CHAIN_DESC1 scd{};
        if (FAILED(sc->GetDesc1(&scd)) || scd.BufferCount == 0) {
            m_stats.status = "GetDesc1 failed";
            return false;
        }
        if (!real0) {
            m_stats.status = "could not read the real back buffer";
            return false;
        }
        m_desc = real0->GetDesc();

        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        m_proxy.clear();
        for (UINT i = 0; i < scd.BufferCount; ++i) {
            ComPtr<ID3D12Resource> r;
            const auto chr = device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &m_desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                             IID_PPV_ARGS(&r));
            if (FAILED(chr)) {
                m_stats.status = "could not create proxy back buffers";
                spdlog::error("[Yoidgen present] CreateCommittedResource failed: {:x}", (uint32_t)chr);
                return false;
            }
            r->SetName(L"Yoidgen proxy back buffer");
            m_proxy.push_back(r);
        }
        m_count = scd.BufferCount;
        m_stats.sc_flags = scd.Flags;
        m_stats.max_latency = 0;
        {
            ComPtr<IDXGISwapChain2> sc2;
            UINT lat = 0;
            if ((scd.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) && SUCCEEDED(sc->QueryInterface(IID_PPV_ARGS(&sc2))) &&
                SUCCEEDED(sc2->GetMaximumFrameLatency(&lat))) {
                m_stats.max_latency = lat;
            }
        }
        spdlog::info("[Yoidgen present] swapchain flags {:x}, buffers {}, max frame latency {}", scd.Flags, scd.BufferCount, m_stats.max_latency);
        m_busy.assign(m_count, false);
        m_slot_done.assign(m_count, 0);
        return true;
    }

    bool init_device(ID3D12Device* device) {
        if (m_device == device && m_cl) return true;
        m_frame_fence.Reset();
        m_copy_fence.Reset();
        m_release_fence.Reset();   // (m_rel_value keeps counting: a new fence starts at 0, below it)
        D3D12Hook::yg_gpu_hold(nullptr, 0, 0.0, 0.0);
        if (m_hold_fence) m_hold_fence->Signal(~0ull);   // nothing of the game's may stay waiting on the old one
        m_hold_fence.Reset();
        m_cl.Reset();
        for (auto& a : m_alloc) a.Reset();
        if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_frame_fence))) ||
            FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_copy_fence))) ||
            FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_release_fence))) ||
            FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_hold_fence)))) {
            m_stats.status = "CreateFence failed";
            return false;
        }
        m_frame_value = 0;
        m_copy_value = 0;
        m_hold_value = 0;
        for (uint32_t i = 0; i < kAllocators; ++i) {
            if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&m_alloc[i])))) {
                m_stats.status = "CreateCommandAllocator failed";
                return false;
            }
            m_alloc_value[i] = 0;
        }
        if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, m_alloc[0].Get(), nullptr, IID_PPV_ARGS(&m_cl)))) {
            m_stats.status = "CreateCommandList failed";
            return false;
        }
        m_cl->Close();
        m_cl->SetName(L"Yoidgen present copy");
        if (m_frame_event == nullptr) m_frame_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (m_copy_event == nullptr) m_copy_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (m_timer == nullptr) {
            m_timer = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION */, TIMER_ALL_ACCESS);
            if (m_timer == nullptr) m_timer = CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS);
        }
        m_device = device;
        if (!m_thread.joinable()) {
            m_thread = std::thread([this] { run(); });
            SetThreadPriority(m_thread.native_handle(), THREAD_PRIORITY_HIGHEST);
            SetThreadDescription(m_thread.native_handle(), L"Yoidgen present");
        }
        if (m_rel_timer == nullptr) {
            m_rel_timer = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* CREATE_WAITABLE_TIMER_HIGH_RESOLUTION */, TIMER_ALL_ACCESS);
            if (m_rel_timer == nullptr) m_rel_timer = CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS);
        }
        if (!m_rel_thread.joinable()) {
            m_rel_thread = std::thread([this] { release_run(); });
            SetThreadPriority(m_rel_thread.native_handle(), THREAD_PRIORITY_TIME_CRITICAL);
            SetThreadDescription(m_rel_thread.native_handle(), L"Yoidgen present release");
        }
        return true;
    }

    void run() {
        for (;;) {
            Job j{};
            ComPtr<ID3D12Resource> proxy;
            ID3D12CommandQueue* queue = nullptr;
            {
                std::unique_lock lk{m_mutex};
                m_cv.wait(lk, [&] { return !m_jobs.empty(); });
                j = m_jobs.front();
                m_jobs.pop_front();
                if (j.generation != m_generation || j.slot >= m_proxy.size()) {
                    ++m_stats.dropped;
                    ++m_jobs_finished;
                    m_cv.notify_all();
                    continue;
                }
                proxy = m_proxy[j.slot];
                queue = m_queue;
                m_worker_busy = true;
            }

            // 1. the game's GPU work for this frame is done
            // (pass-through, Yoidgen off: no CPU wait - vanilla queues its Present at once; our copy runs behind the frame on this queue)
            if (m_wait_gpu && !m_passthrough.load()) wait_fence(m_frame_fence.Get(), m_frame_event, j.fence_value, 500);
            const double t_gpu = now_s();

            // 2. copy the proxy into the swapchain's current back buffer
            auto& hook = g_framework->get_d3d12_hook();
            bool ok = false;
            ComPtr<ID3D12Resource> real;
            const bool have_real = SUCCEEDED(hook->get_buffer_original(hook->get_index_original(), IID_PPV_ARGS(&real))) && real;
            auto* const handler = m_handler.load();
            if (have_real && handler != nullptr && !m_passthrough.load()) {
                // timed mouse sample: the warp reads the mouse as it was a set age before the frame is shown; started now
                // and then held to the beat, its input would be as old as the hold. Wait here instead (not when behind).
                const double rl = handler->real_lead_s();
                const double beat = next_real_slot();
                if (rl > 0.0 && beat > 0.0 && !real_ready()) {
                    const double t = beat - rl;
                    for (;;) {
                        const double rem = t - now_s();
                        if (rem <= 0.0 || rem > 0.05) break;
                        if (rem > 0.0015) sleep_s(rem - 0.001 < 0.0005 ? rem - 0.001 : 0.0005);
                        else std::this_thread::yield();
                    }
                    std::scoped_lock _{m_mutex};
                    ++m_stats.real_lead_waits;
                }
            }
            if (have_real && handler != nullptr && !m_passthrough.load() && handler->present_frame(j.slot, proxy.Get(), real.Get())) {
                ok = true;
                D3D12Hook::yg_queue_note("real warp submitted");
            } else if (have_real) {
                const uint32_t a = m_alloc_i;
                m_alloc_i = (a + 1) % kAllocators;
                wait_fence(m_copy_fence.Get(), m_copy_event, m_alloc_value[a], 1000);
                if (SUCCEEDED(m_alloc[a]->Reset()) && SUCCEEDED(m_cl->Reset(m_alloc[a].Get(), nullptr))) {
                    D3D12_RESOURCE_BARRIER b[2]{};
                    auto tr = [](D3D12_RESOURCE_BARRIER& x, ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
                        x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                        x.Transition.pResource = r;
                        x.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                        x.Transition.StateBefore = from;
                        x.Transition.StateAfter = to;
                    };
                    tr(b[0], proxy.Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
                    tr(b[1], real.Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
                    m_cl->ResourceBarrier(2, b);
                    m_cl->CopyResource(real.Get(), proxy.Get());
                    tr(b[0], proxy.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT);
                    tr(b[1], real.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
                    m_cl->ResourceBarrier(2, b);
                    if (SUCCEEDED(m_cl->Close())) {
                        ID3D12CommandList* lists[] = {m_cl.Get()};
                        queue->ExecuteCommandLists(1, lists);
                        ++m_copy_value;
                        queue->Signal(m_copy_fence.Get(), m_copy_value);
                        m_alloc_value[a] = m_copy_value;
                        ok = true;
                    }
                }
            }

            // when this frame's GPU work (our warp of it, or the copy) is done, i.e. when it can actually flip
            uint64_t real_done = 0;
            if (ok && queue != nullptr && m_copy_fence) {
                ++m_copy_value;
                queue->Signal(m_copy_fence.Get(), m_copy_value);
                real_done = m_copy_value;
            }
            // the copy is on the queue, so the game may render into this proxy again
            {
                std::scoped_lock _{m_mutex};
                if (j.slot < m_busy.size()) m_busy[j.slot] = false;
                if (j.slot < m_slot_done.size()) m_slot_done[j.slot] = real_done;   // (our queue has read it once this passes)
                m_cv.notify_all();
            }
            // Present the real frame only once its warp is done, like generated frames (rendered ahead): then both flip
            // at their Present and the beat spaces them evenly. Presented straight away it flipped ~1.5 ms later than
            // its Present while generated frames flipped at theirs (monitor 109-144 at 120 fps).
            if (m_real_after_done && real_done != 0 && !m_passthrough.load()) wait_fence(m_copy_fence.Get(), m_copy_event, real_done, 50);

            // 3. present
            // Behind: the next real frame is already finished. After a long stall (a ground-truth / training sample
            // write) the game stayed a frame ahead for good: every generated frame found the next real frame ready and
            // was skipped (output stuck at the game's rate until frame generation was toggled). Catch up instead: show
            // this one at once, no beat hold and no generated frames, and re-lock the beat afterwards.
            const bool behind = ok && real_ready();
            if (behind) {
                m_base = 0.0;
                std::scoped_lock _{m_mutex};
                ++m_stats.caught_up;
            }
            HRESULT hr = E_FAIL;
            double slot = 0.0;
            const double ahead = m_passthrough.load() ? 0.0 : m_present_ahead.load();
            const double spin = ahead > 0.0 || m_passthrough.load() ? 0.0 : m_real_spin.load();
            // with the spin ending sooner after the slot than it lasts, it starts before the slot: return that early
            const double spin_early = spin > 0.0 ? (std::max)(0.0, spin - m_real_spin_delay.load()) : 0.0;
            m_cur_real = true;
            if (ok && !behind) slot = pace_real(ahead > 0.0 ? ahead : spin_early);   // present ahead: returns that long before the slot
            double held = 0.0;
            double t_present = now_s();
            bool ready_at_present = !ok || real_done == 0 || m_copy_fence->GetCompletedValue() >= real_done;
            if (ok && ahead > 0.0 && slot > 0.0 && slot - t_present > 0.0002) {
                hr = present_held(j, slot, t_present, held);   // t_present: when it was released
                ready_at_present = real_done == 0 || m_copy_fence->GetCompletedValue() >= real_done;
            } else if (ok && spin > 0.0 && slot > 0.0 && handler != nullptr && real_spin_present(j, handler, slot, spin, t_present, hr)) {
                // presented behind a GPU spin: flips when the spin ends (t_present = then)
                ready_at_present = real_done == 0 || m_copy_fence->GetCompletedValue() >= real_done;
            } else if (ok) {
                held = hold_for_refresh();
                t_present = now_s();
                m_last_call_t = t_present;
                ready_at_present = real_done == 0 || m_copy_fence->GetCompletedValue() >= real_done;
                hr = present_now(j);
            }
            if (ok) m_last_any = t_present;
            if (ok && SUCCEEDED(hr)) {
                note_present(false, t_present);
                // the generated frame's heal goes straight behind this Present, before the waits below (measured after it,
                // generate() submitted it ~0.3-1.1 ms later, and with the real frame behind a GPU spin later still: it
                // then ran into the generated frame's warp and present)
                const uint64_t mark = present_job_mark();
                if (!behind) early_heal();
                const double d_job = present_job_wait(mark, t_present);
                note_present_job(false, d_job);
                plog('R', slot > 0.0 ? slot : t_present, t_present, d_job);
            }
            // How long after its Present this frame could flip: 0 when its GPU work was done (it is, with "present real
            // frames once their warp is done"). Measured here, not after after_present(): that takes YoidgenWarp's lock
            // and waiting for the game thread there read as a 1.3 ms lag (and shifted generated frames by it).
            if (ok && SUCCEEDED(hr) && real_done != 0) {
                double lag = 0.0;
                if (!ready_at_present) {
                    wait_fence(m_copy_fence.Get(), m_copy_event, real_done, 50);
                    lag = now_s() - t_present;
                    std::scoped_lock _{m_mutex};
                    ++m_stats.real_unready;
                }
                if (lag >= 0.0 && lag < 0.03) m_lag_real = m_lag_real * 0.9 + lag * 0.1;
            }
            if (held > 0.0) note_held(held);
            const double t_done = now_s();
            if (t_done - t_present > m_call_max_w) m_call_max_w = t_done - t_present;
            if (auto* const h = m_handler.load(); ok && h != nullptr) h->after_present(j.slot, t_present);
            real.Reset();

            {
                std::scoped_lock _{m_mutex};
                if (!ok || FAILED(hr)) {
                    ++m_stats.failures;
                    if (m_stats.failures < 20) spdlog::error("[Yoidgen present] copy {} / present {:x}", ok, (uint32_t)hr);
                } else {
                    const uint64_t n = ++m_stats.presented;
                    m_stats.gpu_ms = ema(m_stats.gpu_ms, (t_gpu - j.t_call) * 1000.0, n);
                    m_stats.handoff_ms = ema(m_stats.handoff_ms, (t_present - j.t_call) * 1000.0, n);
                    m_stats.present_call_ms = ema(m_stats.present_call_ms, (t_done - t_present) * 1000.0, n);
                    const bool measure = !g_framework->is_drawing_ui();
                    if (measure) note_interval(t_present);
                    else m_last_present = 0.0;
                    if (m_last_real > 0.0 && measure) {
                        const double dt = t_present - m_last_real;
                        if (dt > 0.004 && dt < 0.1) {
                            m_real_interval = m_real_interval <= 0.0 ? dt : m_real_interval * 0.9 + dt * 0.1;
                            m_stats.real_interval_ms = m_real_interval * 1000.0;
                        }
                    }
                    if (m_last_gen > m_last_real && m_last_real > 0.0) {
                        m_stats.gr_ms = ema(m_stats.gr_ms, (t_present - m_last_gen) * 1000.0, m_stats.gen_presented);
                    }
                    m_last_real = t_present;
                }
                m_cv.notify_all();
            }

            // 4. generated frames, spaced evenly until the next real frame (which always goes first)
            // A real frame that missed its beat (the game's frame finished late) keeps its generated frames on the beat:
            // spaced from the late Present they were pushed into the game's next frame on the GPU (PresentMon: the
            // generated frame after a late real one reached the screen 2-3.6 ms late, then the next gap was squeezed).
            // The refresh guard still keeps them at least one refresh after the real frame.
            const double anchor = m_anchor_beat && slot > 0.0 && slot < t_present ? slot : t_present;
            if (ok && SUCCEEDED(hr) && !behind) generate(j, anchor, real_done);
            else plog('X', !ok || FAILED(hr) ? 10.0 : 11.0, now_s(), -1e9);   // no generated frames: why (port_nogen_log_edit.py)

            {
                std::scoped_lock _{m_mutex};
                m_worker_busy = false;
                ++m_jobs_finished;
                m_cv.notify_all();
            }
        }
    }

    // Even pacing: hold the real frame to its beat. The beat advances by the game's (limiter) interval; it moves
    // later at once when a frame misses it and creeps earlier while even the earliest 5% of frames have spare time.
    // (A 1 ms margin with a full move on a miss was much worse: the gate ties the game's next frame to the generated
    //  frame's Present, so a later beat only made everything later and generated frames ran into the game's rendering.)
    // Returns this frame's beat (its slot; 0 without pacing). ahead: return that long before the slot (present ahead:
    // the present is held on the GPU until the slot).
    double pace_real(double ahead = 0.0) {
        static constexpr double kSlack = 0.0003;
        const double T = m_pace_interval;
        const double now = now_s();
        if (T <= 0.0 || !m_wait_gpu || m_passthrough.load()) {
            m_base = 0.0;
            return 0.0;
        }
        if (m_base <= 0.0 || now - (m_base + T) > 1.5 * T || (m_base + T) - now > 1.5 * T) {
            m_base = now + kSlack;   // (re)lock the beat to this frame
            m_floor = m_base;
            m_early_n = 0;
        } else {
            m_base += T;
            m_floor += T;
        }
        const double slot = m_base;
        const double e = m_base - now;
        m_early[m_early_i] = e;
        m_early_i = (m_early_i + 1) % m_early.size();
        if (m_early_n < m_early.size()) ++m_early_n;
        double hold = 0.0;
        bool late = false;
        if (e > 0.0) {
            hold = e;
            for (;;) {
                const double rem = slot - ahead - now_s();
                if (rem <= 0.0) break;
                if (rem > 0.0015) sleep_s(rem - 0.001 < 0.0005 ? rem - 0.001 : 0.0005);
                else YieldProcessor();
            }
        } else {
            late = true;
            m_base += -e * 0.5;   // present now; move the beat later
        }
        double p5 = 0.0;
        if (m_early_n >= 32) {
            std::vector<double> v(m_early.begin(), m_early.begin() + m_early_n);
            std::nth_element(v.begin(), v.begin() + v.size() / 20, v.end());
            p5 = v[v.size() / 20];
            if (p5 > kSlack && m_creep.load()) m_base -= (p5 - kSlack) * 0.1 < 0.0001 ? (p5 - kSlack) * 0.1 : 0.0001;
        }
        // The beat never runs ahead of the cap: it may creep back after a late frame pushed it later, but not past the
        // schedule it was locked to. (Without a limiter holding the game, the creep above never stopped: the game
        // follows the beat through the gate, so there was always spare time, and the output ran 0.6% fast.)
        if (m_base < m_floor) m_base = m_floor;
        // The limiter follows the beat: frames start `lead` before their beat, and the lead is steered so that even the
        // earliest-needed 5% of frames are ready `margin` before it. Up at once when a frame is late, down slowly.
        // (A limiter on its own schedule left frames about no spare time: 2% of gaps off by > 1 ms; no limiter at all
        // left a whole frame of it: 0.1%, but a whole frame more latency.)
        double lead = 0.0;
        if (m_follow.load()) {
            if (m_lead <= 0.0 || m_lead > T) m_lead = 0.6 * T;
            const double margin = m_follow_margin.load();
            if (late) m_lead += (-e < 0.002 ? -e : 0.002) * 0.5 + 0.0002;
            else if (m_early_n >= 32) m_lead += std::clamp((margin - p5) * 0.02, -0.00005, 0.00005);
            m_lead = std::clamp(m_lead, 0.0, T);
            lead = m_lead;
            yoidgen_sl::set_limiter_phase(m_base - m_lead);
        } else {
            m_lead = 0.0;
            yoidgen_sl::set_limiter_phase(0.0);
        }
        std::scoped_lock _{m_mutex};
        const uint64_t n = ++m_pace_n;
        m_stats.pace_hold_ms = ema(m_stats.pace_hold_ms, hold * 1000.0, n);
        m_stats.pace_slack_ms = p5 * 1000.0;
        m_stats.limiter_lead_ms = lead * 1000.0;
        if (late) ++m_stats.pace_late;
        return slot;
    }

    // Hold a present that would come sooner than one refresh after the previous one (it would meet V-Sync and
    // wait a whole refresh, or tear). The wait is at most the cap's margin, a fraction of a millisecond.
    double hold_for_refresh() {
        const double p = m_refresh_period;
        if (!m_guard || p <= 0.0 || m_last_any <= 0.0 || m_passthrough.load()) return 0.0;
        const double due = m_last_any + p;
        const double now = now_s();
        if (now >= due || due - now > p) return 0.0;
        while (now_s() < due) YieldProcessor();
        return due - now;
    }

    void note_held(double s) {
        std::scoped_lock _{m_mutex};
        const uint64_t n = ++m_stats.held;
        m_stats.held_ms = ema(m_stats.held_ms, s * 1000.0, n);
    }

    // with m_mutex held
    void note_interval(double t) {
        if (t - m_gap_window > 1.0) {
            m_stats.present_call_max_ms = m_call_max_w * 1000.0;
            m_call_max_w = 0.0;
            m_stats.min_gap_ms = m_gap_min < 1e9 ? m_gap_min : 0.0;
            m_stats.fast_last_s = m_fast_window;
            m_gap_min = 1e18;
            m_fast_window = 0;
            m_gap_window = t;
        }
        if (m_last_present > 0.0) {
            const double dt = (t - m_last_present) * 1000.0;
            if (dt < 250.0) {
                if (dt < m_gap_min) m_gap_min = dt;
                const double p = m_refresh_period * 1000.0;
                if (p > 0.0 && dt < p - 0.02) {   // 0.02 ms: timer resolution, not a real early frame
                    ++m_stats.fast_total;
                    ++m_fast_window;
                }
                m_stats.interval_ms = ema(m_stats.interval_ms, dt, ++m_interval_n);
                if (dt > m_max_window) m_max_window = dt;
            }
        }
        if (t - m_max_window_start > 1.0) {
            m_stats.interval_max_ms = m_max_window;
            m_max_window = 0.0;
            m_max_window_start = t;
        }
        m_last_present = t;
    }

    // the next real frame is queued and finished on the GPU (or a resize is waiting)
    bool real_ready() {
        std::scoped_lock _{m_mutex};
        if (m_draining) return true;
        if (m_jobs.empty()) return false;
        return m_frame_fence->GetCompletedValue() >= m_jobs.front().fence_value;
    }

    void sleep_s(double s) { sleep_on(m_timer, s); }
    static void sleep_on(HANDLE timer, double s) {
        if (timer == nullptr) {
            Sleep(1);
            return;
        }
        LARGE_INTEGER due{};
        due.QuadPart = -(LONGLONG)(s * 1e7);
        if (SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(timer, 20);
        else Sleep(1);
    }

    // false: the next real frame became ready first
    bool wait_until(double t) {
        for (;;) {
            const double now = now_s();
            if (now >= t) return true;
            if (real_ready()) return false;
            const double rem = t - now;
            if (rem > 0.0015) sleep_s(rem - 0.001 < 0.0005 ? rem - 0.001 : 0.0005);
            else std::this_thread::yield();
        }
    }

    // Present ahead: call Present now, but let the GPU run it (and so the flip) only at t, behind a GPU wait on a fence
    // that the releaser thread signals at t. Called once the frame's GPU work was done, a Present reached the screen
    // 0.6-0.9 ms later, varying by +-0.5 ms: the OS's own present work (PresentMon: generated frames' present ran on
    // the GPU 0.27 ms after the call, yet they reached the screen 0.6 ms after that; real frames' present ran 0.9 ms
    // after it, sd 0.57). The game presents ~5 ms before its GPU work is done, which hides that work: its frames
    // reached the screen 0.16 ms after the GPU finished (display sd 0.39 ms at 120 fps native, ours ~0.7). Held, the
    // OS's work is done before t and only the fence release is left to time.
    // t_out: when it was released. The refresh guard applies to the release (never sooner than a refresh after the last).
    HRESULT present_held(const Job& j, double t, double& t_out, double& held_out) {
        auto& hook = g_framework->get_d3d12_hook();
        held_out = 0.0;
        const double p = m_refresh_period;
        if (m_guard && p > 0.0 && m_last_any > 0.0) {
            const double due = m_last_any + p;
            if (t < due && due - t <= p) {
                held_out = due - t;
                t = due;
            }
        }
        const uint64_t v = ++m_rel_value;
        if (m_queue == nullptr || !m_release_fence || FAILED(m_queue->Wait(m_release_fence.Get(), v))) {
            while (now_s() < t) YieldProcessor();
            t_out = now_s();
            m_last_call_t = t_out;
            return present_now(j);
        }
        {
            std::scoped_lock lk{m_rel_mx};
            m_rel_fence_due = m_release_fence;
            m_rel_due_value = v;
            m_rel_due = t;
        }
        m_rel_cv.notify_all();
        m_last_call_t = now_s();
        const HRESULT hr = present_now(j);
        ++m_held_n;
        // the releaser lets it go at t, even if Present waited on the GPU meanwhile
        std::unique_lock lk{m_rel_mx};
        if (!m_rel_cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return m_rel_done_value >= v; })) {
            // never leave the swapchain's queue held (the releaser skips a value that is already signalled)
            if (m_release_fence->GetCompletedValue() < v) m_release_fence->Signal(v);
            spdlog::warn("[Yoidgen present] present ahead: release {} not signalled in time", v);
        }
        t_out = m_rel_done_value >= v ? m_rel_done_t : now_s();
        return hr;
    }

    // The releaser: signals each held present's fence at its time. Its own thread, so a Present that waits on the GPU
    // can't keep its own hold from being released.
    void release_run() {
        uint64_t n = 0;
        for (;;) {
            ComPtr<ID3D12Fence> f;
            uint64_t v = 0;
            double due = 0.0;
            {
                std::unique_lock lk{m_rel_mx};
                m_rel_cv.wait(lk, [&] { return m_rel_due_value > m_rel_done_value; });
                f = m_rel_fence_due;
                v = m_rel_due_value;
                due = m_rel_due;
            }
            for (;;) {
                const double rem = due - now_s();
                if (rem <= 0.0) break;
                if (rem > 0.0015) sleep_on(m_rel_timer, rem - 0.001 < 0.0005 ? rem - 0.001 : 0.0005);
                else YieldProcessor();
            }
            if (f && f->GetCompletedValue() < v) f->Signal(v);
            const double t = now_s();
            const double late = (t - due) * 1000.0;
            ++n;
            m_rel_late_ema = m_rel_late_ema.load() + (late - m_rel_late_ema.load()) / double(n < 64 ? n : 64);
            if (late > 0.1) ++m_rel_over;
            {
                std::scoped_lock lk{m_rel_mx};
                if (v > m_rel_done_value) {
                    m_rel_done_value = v;
                    m_rel_done_t = t;
                }
            }
            m_rel_cv.notify_all();
        }
    }

    // Flip watcher (port_flight_flips_edit.py). Present thread: hand the watcher the live swapchain and fence, start it.
    void fw_feed() {
        if (!m_fw_on.load()) return;
        auto& hook = g_framework->get_d3d12_hook();
        IDXGISwapChain3* const sc = hook ? hook->get_swap_chain() : nullptr;
        if (sc != m_fw_sc_raw || m_fw_fence.Get() != m_copy_fence.Get()) {
            std::scoped_lock _{m_fw_mutex};
            m_fw_sc = sc;
            m_fw_sc_raw = sc;
            m_fw_fence = m_copy_fence;
        }
        if (!m_fw_thread.joinable()) {
            m_fw_thread = std::thread([this] { fw_run(); });
            SetThreadDescription(m_fw_thread.native_handle(), L"Yoidgen flip watcher");
        }
    }
    void fw_drop() {   // before ResizeBuffers / a new swapchain: never keep the old one alive
        std::scoped_lock _{m_fw_mutex};
        m_fw_sc.Reset();
        m_fw_sc_raw = nullptr;
    }
    void fw_run() {
        HANDLE tm = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* HIGH_RESOLUTION */, TIMER_ALL_ACCESS);
        static const double inv = [] {
            LARGE_INTEGER f{};
            QueryPerformanceFrequency(&f);
            return 1.0 / double(f.QuadPart);
        }();
        UINT last_pc = ~0u, last_sr = ~0u;
        uint64_t last_fv = ~0ull;
        for (;;) {
            if (tm != nullptr) {
                LARGE_INTEGER due{};
                due.QuadPart = m_fw_on.load() ? -10000 : -1000000;   // 1 ms (switched off: 100 ms)
                SetWaitableTimer(tm, &due, 0, nullptr, nullptr, FALSE);
                WaitForSingleObject(tm, m_fw_on.load() ? 5 : 150);
            } else {
                Sleep(m_fw_on.load() ? 1 : 100);
            }
            if (!m_fw_on.load()) {
                std::scoped_lock _{m_fw_mutex};
                m_fw_sc.Reset();
                m_fw_sc_raw = nullptr;   // (fw_feed takes it again once switched back on)
                continue;
            }
            DXGI_FRAME_STATISTICS fs{};
            uint64_t fv = 0;
            {
                std::scoped_lock _{m_fw_mutex};
                if (!m_fw_sc || FAILED(m_fw_sc->GetFrameStatistics(&fs))) fs = DXGI_FRAME_STATISTICS{};
                if (m_fw_fence) fv = m_fw_fence->GetCompletedValue();
            }
            if (fs.PresentCount == last_pc && fs.SyncRefreshCount == last_sr && fv == last_fv) continue;
            last_pc = fs.PresentCount;
            last_sr = fs.SyncRefreshCount;
            last_fv = fv;
            const double t = now_s();
            std::scoped_lock _{m_fw_ring_mutex};
            m_fw_ring.push_back(FlipRec{t, fs.PresentCount, fs.PresentRefreshCount, fs.SyncRefreshCount, double(fs.SyncQPCTime.QuadPart) * inv, fv});
            while (!m_fw_ring.empty() && t - m_fw_ring.front().t > 62.0) m_fw_ring.pop_front();
        }
    }
    // Present log (present thread): when each present was due, called, released (= called unless presented ahead) and
    // ran on the GPU (-1 = not measured). Written to the game's folder once the time is up, from another thread.
    void plog(char type, double target, double release, double d_job) {
        if (m_ring_on.load()) {
            m_ring.push_back(PLog{type, target, m_last_call_t, release, d_job > -1e8 ? release + d_job : -1.0, m_last_mark, m_last_pc});
            while (!m_ring.empty() && release - m_ring.front().release > 60.0) m_ring.pop_front();
        }
        if (type != 'X') fw_feed();   // after a present that went through: the hook's swapchain is the live one
        if (m_ring_dump.exchange(false)) {
            std::vector<FlipRec> fl;
            {
                std::scoped_lock _{m_fw_ring_mutex};
                fl.assign(m_fw_ring.begin(), m_fw_ring.end());
            }
            std::thread([v = std::vector<PLog>(m_ring.begin(), m_ring.end()), fl = std::move(fl)] {
                SYSTEMTIME lt{};
                GetLocalTime(&lt);
                char name[64]{};
                snprintf(name, sizeof(name), "yoidgen_flight_log_%02u%02u%02u.csv", (unsigned)lt.wHour, (unsigned)lt.wMinute, (unsigned)lt.wSecond);
                FILE* f = nullptr;
                if (fopen_s(&f, name, "w") == 0 && f != nullptr) {
                    fprintf(f, "type,target_s,call_s,release_s,ran_s,mark,pc\n");
                    for (const auto& e : v)
                        fprintf(f, "%c,%.7f,%.7f,%.7f,%.7f,%llu,%u\n", e.type, e.target, e.call, e.release, e.ran, (unsigned long long)e.mark, e.pc);
                    fclose(f);
                    spdlog::info("[Yoidgen present] flight log: {} rows to {}", v.size(), name);
                }
                snprintf(name, sizeof(name), "yoidgen_flight_flips_%02u%02u%02u.csv", (unsigned)lt.wHour, (unsigned)lt.wMinute, (unsigned)lt.wSecond);
                f = nullptr;
                if (!fl.empty() && fopen_s(&f, name, "w") == 0 && f != nullptr) {
                    fprintf(f, "t_s,present_count,present_refresh,sync_refresh,sync_s,fence_done\n");
                    for (const auto& e : fl)
                        fprintf(f, "%.7f,%u,%u,%u,%.7f,%llu\n", e.t, e.pcount, e.prefresh, e.srefresh, e.sync, (unsigned long long)e.fence);
                    fclose(f);
                    spdlog::info("[Yoidgen present] flip watcher: {} rows to {}", fl.size(), name);
                }
            }).detach();
        }
        if (m_plog_req.exchange(false)) {
            m_plog.clear();
            m_plog.reserve(8192);
            m_plog_active = true;
        }
        if (!m_plog_active || release < m_plog_from) return;
        if (release <= m_plog_until) {
            if (m_plog.empty()) {
                std::scoped_lock _{m_mutex};
                m_plog_status = "recording";
            }
            m_plog.push_back(PLog{type, target, m_last_call_t, release, d_job > -1e8 ? release + d_job : -1.0});
            return;
        }
        m_plog_active = false;
        std::thread([this, v = std::move(m_plog)] {
            char full[MAX_PATH]{};
            SYSTEMTIME lt{};
            GetLocalTime(&lt);
            char name[64]{};
            snprintf(name, sizeof(name), "yoidgen_present_log_%02u%02u%02u.csv", (unsigned)lt.wHour, (unsigned)lt.wMinute, (unsigned)lt.wSecond);   // one file per log
            if (GetFullPathNameA(name, MAX_PATH, full, nullptr) == 0) strcpy_s(full, name);
            FILE* f = nullptr;
            std::string st;
            if (fopen_s(&f, full, "w") == 0 && f != nullptr) {
                fprintf(f, "type,target_s,call_s,release_s,ran_s\n");
                for (const auto& e : v) fprintf(f, "%c,%.7f,%.7f,%.7f,%.7f\n", e.type, e.target, e.call, e.release, e.ran);
                fclose(f);
                st = "wrote " + std::to_string(v.size()) + " presents to " + full;
            } else {
                st = std::string("could not write ") + full;
            }
            std::scoped_lock _{m_mutex};
            m_plog_status = st;
        }).detach();
        m_plog = {};
    }

    // Real frame behind a GPU spin: the frame flips when the spin ends, at slot + delay. A Present made once the GPU had
    // gone idle (the real frame's warp done, then waiting for its slot) reached the screen 0.67 ms later on average,
    // spread 0.1-1.0 ms, although its own GPU work ran within 0.3 ms; generated frames, presented while the game's
    // frame was rendering, flipped within 0.02 ms of theirs, and so do native frames (presented behind their GPU work).
    // False: nothing presented (no time left or the spin could not be submitted), present normally.
    bool real_spin_present(const Job& j, FrameHandler* h, double slot, double spin, double& t_flip, HRESULT& hr) {
        const double flip = slot + m_real_spin_delay.load();
        const double start = flip - spin;
        for (;;) {   // pace_real returned at the slot; wait until the spin should start
            const double rem = start - now_s();
            if (rem <= 0.0) break;
            if (rem > 0.0015) sleep_s(rem - 0.001 < 0.0005 ? rem - 0.001 : 0.0005);
            else YieldProcessor();
        }
        const double left = flip - now_s();
        if (left < 0.00005) return false;
        if (h->gpu_spin(left) <= 0.0) return false;
        auto& hook = g_framework->get_d3d12_hook();
        m_last_call_t = now_s();
        hr = present_now(j);
        t_flip = flip;
        ++m_spun;
        return true;
    }


    // How long after its Present call the present's own GPU work (DXGI's command list) ran: a fence signalled right
    // behind it. -1 if it took longer than 4 ms.
    double present_job_delay(double t_call) { return present_job_wait(present_job_mark(), t_call); }   // -1e9: not measured
    uint64_t present_job_mark() {   // a fence signalled right behind the Present just made
        if (m_queue == nullptr || !m_copy_fence) return 0;
        ++m_copy_value;
        m_queue->Signal(m_copy_fence.Get(), m_copy_value);
        m_last_mark = m_copy_value;   // flight log v2
        return m_copy_value;
    }
    double present_job_wait(uint64_t v, double t_call) {   // negative when it ran before t_call
        if (v == 0 || !wait_fence(m_copy_fence.Get(), m_copy_event, v, 4)) return -1e9;
        return now_s() - t_call;
    }

    // Two-stage: the first generated frame's heavy part (the learned heal), right behind the real frame's Present
    bool early_heal() {
        auto* const h = m_handler.load();
        if (!m_two_stage || h == nullptr || !m_wait_gpu || m_real_interval <= 0.0) return false;
        const int n = h->generated_frames();
        if (n <= 0) return false;
        auto& hook = g_framework->get_d3d12_hook();
        ComPtr<ID3D12Resource> bb0;
        if (FAILED(hook->get_buffer_original(hook->get_index_original(), IID_PPV_ARGS(&bb0))) || !bb0) return false;
        if (!h->prepare_generated(1, n + 1, bb0.Get())) return false;
        std::scoped_lock _{m_mutex};
        ++m_stats.two_stage_early;
        return true;
    }

    void note_present_job(bool gen, double d) {
        if (d < 0.0) return;
        auto& ring = gen ? m_pj_gen : m_pj_real;
        auto& n = gen ? m_pj_gen_n : m_pj_real_n;
        ring[n % ring.size()] = float(d * 1000.0);
        ++n;
        if (n % 32 != 0) return;
        const size_t m = n < ring.size() ? size_t(n) : ring.size();
        std::vector<float> v(ring.begin(), ring.begin() + m);
        double sum = 0.0;
        for (float x : v) sum += x;
        std::nth_element(v.begin(), v.begin() + m * 9 / 10, v.end());
        std::scoped_lock _{m_mutex};
        (gen ? m_stats.pj_gen_ms : m_stats.pj_real_ms) = sum / double(m);
        (gen ? m_stats.pj_gen_p90 : m_stats.pj_real_p90) = v[m * 9 / 10];
    }

    // Right after one of our Presents: remember its present count, to match it to the frame statistics later.
    void note_present(bool gen, double t) {
        auto& hook = g_framework->get_d3d12_hook();
        auto* sc = hook ? hook->get_swap_chain() : nullptr;
        UINT pc = 0;
        if (sc == nullptr || FAILED(sc->GetLastPresentCount(&pc))) return;
        m_last_pc = pc;   // flight log v2
        m_pr[m_pr_i] = PresRec{pc, gen, t, false};
        m_pr_i = (m_pr_i + 1) % m_pr.size();
        char b[96];
        snprintf(b, sizeof(b), "presented %s #%u (call at %.3f)", gen ? "gen" : "real", pc, t * 1000.0);
        D3D12Hook::yg_queue_note(b);
    }

    // The swapchain's frame statistics name the present that was last put on screen and when. Polled a few times per
    // output frame: each of our presents is on screen before the next one is made, so most get matched.
    void poll_flips() {
        auto& hook = g_framework->get_d3d12_hook();
        auto* sc = hook ? hook->get_swap_chain() : nullptr;
        if (sc == nullptr) return;
        DXGI_FRAME_STATISTICS fs{};
        if (FAILED(sc->GetFrameStatistics(&fs)) || fs.SyncQPCTime.QuadPart == 0) return;
        for (auto& r : m_pr) {
            if (r.done || r.count != fs.PresentCount) continue;
            r.done = true;
            static const double inv = [] {
                LARGE_INTEGER f{};
                QueryPerformanceFrequency(&f);
                return 1.0 / double(f.QuadPart);
            }();
            const double ts = double(fs.SyncQPCTime.QuadPart) * inv;
            const double late = ts - r.t;
            char b[112];
            snprintf(b, sizeof(b), "flip of %s #%u at %.3f (Present +%.3f ms)", r.gen ? "gen" : "real", r.count, ts * 1000.0, late * 1000.0);
            D3D12Hook::yg_queue_note(b);
            std::scoped_lock _{m_mutex};
            ++m_stats.flip_samples;
            if (late > -0.002 && late < 0.05) {
                if (r.gen) m_stats.flip_gen_ms = ema(m_stats.flip_gen_ms, late * 1000.0, ++m_flip_n_gen);
                else m_stats.flip_real_ms = ema(m_stats.flip_real_ms, late * 1000.0, ++m_flip_n_real);
                if (late > 0.0015) ++(r.gen ? m_stats.flip_late_gen : m_stats.flip_late_real);
            }
            if (m_flip_prev_count != 0 && r.count == m_flip_prev_count + 1 && r.gen != m_flip_prev_gen) {
                const double gap = (ts - m_flip_prev_t) * 1000.0;
                if (gap > 0.0 && gap < 50.0) {
                    if (r.gen) {
                        m_stats.gap_rg_ms = ema(m_stats.gap_rg_ms, gap, ++m_gap_n_rg);
                        const double d = gap > m_stats.gap_rg_ms ? gap - m_stats.gap_rg_ms : m_stats.gap_rg_ms - gap;
                        m_stats.gap_rg_dev = ema(m_stats.gap_rg_dev, d, m_gap_n_rg);
                    } else {
                        m_stats.gap_gr_ms = ema(m_stats.gap_gr_ms, gap, ++m_gap_n_gr);
                        const double d = gap > m_stats.gap_gr_ms ? gap - m_stats.gap_gr_ms : m_stats.gap_gr_ms - gap;
                        m_stats.gap_gr_dev = ema(m_stats.gap_gr_dev, d, m_gap_n_gr);
                    }
                }
            }
            m_flip_prev_t = ts;
            m_flip_prev_count = r.count;
            m_flip_prev_gen = r.gen;
            break;
        }
    }

    void generate(const Job& j, double t_real, uint64_t real_done) {
        auto* const h = m_handler.load();
        if (h == nullptr || !m_wait_gpu || m_real_interval <= 0.0) { plog('X', h == nullptr ? 13.0 : 12.0, now_s(), -1e9); return; }
        const int n = h->generated_frames();
        if (n <= 0) { plog('X', double(h->nogen_reason()), now_s(), -1e9); return; }
        auto& hook = g_framework->get_d3d12_hook();
        const double paced = m_pace_interval;
        const double interval = paced > 0.0 ? paced : m_real_interval;
        // A frame reaches the screen when its GPU work is done, not when Present is called. The real frame's warp only
        // starts once the game's frame is finished, so it flips ~1.5-2 ms after its Present; generated frames are rendered
        // ahead and flip on time. Spaced by Present times alone the screen alternated ~6.3 / ~10.4 ms (monitor read
        // 160 / 95 Hz at 120 fps). Measure both lags and move the generated frames later by the difference.
        // Generated frames are rendered ahead and flip at their Present; real frames are presented once their warp is
        // done. (Moving generated frames later or earlier to even out the difference measured as no help: removed.)
        {
            std::scoped_lock _{m_mutex};
            m_stats.lag_real_ms = m_lag_real * 1000.0;
            m_stats.lag_gen_ms = m_lag_gen * 1000.0;
        }
        m_cur_real = false;
        const bool metered = m_meter.load() == 2;   // the display engine spaces the batch: present as soon as rendered
        for (int k = 1; k <= n; ++k) {
            const double slot_k = t_real + interval * double(k) / double(n + 1);
            // metered: rendered at its own input time (slot - the input age), presented at once; the hardware spaces the flip
            const double target = metered ? (std::max)(now_s(), slot_k - (std::max)(h->real_lead_s(), h->gen_lead_s()) + h->gen_lead_s()) : slot_k;
            uint64_t hold_v = 0;   // experiment: the game's new GPU work waits for this generated frame's flip
            auto release_hold = [&] {
                if (hold_v != 0 && m_hold_fence && m_hold_fence->GetCompletedValue() < hold_v) m_hold_fence->Signal(hold_v);
            };
            auto skip = [&] {
                release_hold();
                std::scoped_lock _{m_mutex};
                m_stats.gen_skipped += uint64_t(n + 1 - k);
            };
            if (!wait_until(target - h->gen_lead_s())) return skip();
            uint64_t gen_done = 0;
            {
                ComPtr<ID3D12Resource> bb;
                if (FAILED(hook->get_buffer_original(hook->get_index_original(), IID_PPV_ARGS(&bb))) || !bb) return skip();
                if (!h->present_generated(k, n + 1, bb.Get())) return skip();
                D3D12Hook::yg_queue_note("gen warp submitted");
                if (m_queue != nullptr && m_copy_fence) {
                    ++m_copy_value;
                    m_queue->Signal(m_copy_fence.Get(), m_copy_value);
                    gen_done = m_copy_value;
                }
            }
            if (const double hs = m_gpu_hold.load(); hs > 0.0 && m_hold_fence && !m_skip_gen_present) {
                hold_v = ++m_hold_value;
                D3D12Hook::yg_gpu_hold(m_hold_fence.Get(), hold_v, target - hs, target + 0.004);
                std::scoped_lock _{m_mutex};
                ++m_stats.gpu_hold_windows;
            }
            const double ahead = m_skip_gen_present || !m_ahead_gen ? 0.0 : m_present_ahead.load();
            if (!metered && !wait_until(target - ahead)) return skip();   // already rendered; the real frame overwrites it
            double held = 0.0;
            double tp = now_s();
            bool gen_ready = gen_done == 0 || m_copy_fence->GetCompletedValue() >= gen_done;
            HRESULT hr = S_OK;
            if (!metered && ahead > 0.0 && target - tp > 0.0002) {
                hr = present_held(j, target, tp, held);   // tp: when it was released
                gen_ready = gen_done == 0 || m_copy_fence->GetCompletedValue() >= gen_done;
            } else if (!m_skip_gen_present) {
                held = metered ? 0.0 : hold_for_refresh();   // metered: the display engine spaces the flips
                gen_ready = gen_done == 0 || m_copy_fence->GetCompletedValue() >= gen_done;
                tp = now_s();
                m_last_call_t = tp;
                hr = present_now(j);
            }
            if (hold_v != 0) {   // released on the GPU right behind this present (or at once if there was none)
                if (SUCCEEDED(hr) && !m_skip_gen_present && m_queue != nullptr) m_queue->Signal(m_hold_fence.Get(), hold_v);
                else release_hold();
            }
            if (!m_skip_gen_present) m_last_any = tp;
            if (!m_skip_gen_present && SUCCEEDED(hr)) note_present(true, tp);
            // The gate lets the game go when this job finishes, and the game's frame then starts on the GPU straight
            // away. Presented just before, this frame's present work (DXGI's own command list, then the flip) waited
            // behind it: PresentMon had generated frames finishing 2.5 ms after their Present (real frames 0.8) and
            // reaching the screen 2.7 ms late. Let the present run on the GPU first.
            double d_job = -1e9;
            if (m_flip_first && !m_skip_gen_present && SUCCEEDED(hr)) {
                const double w0 = now_s();
                d_job = present_job_delay(tp);
                note_present_job(true, d_job);
                std::scoped_lock _{m_mutex};
                m_stats.flip_first_ms = ema(m_stats.flip_first_ms, (now_s() - w0) * 1000.0, ++m_flip_first_n);
            }
            if (!m_skip_gen_present && SUCCEEDED(hr)) plog('G', target, tp, d_job);
            if (hold_v != 0 && m_flip_first) release_hold();   // (the present has run on the GPU by now: a safety net only)
            if (held > 0.0) note_held(held);
            if (gen_done != 0) {   // rendered ahead, so normally done at its Present; if not, how late
                double lag = 0.0;
                if (!gen_ready) {
                    wait_fence(m_copy_fence.Get(), m_copy_event, gen_done, 20);
                    lag = now_s() - tp;
                    std::scoped_lock _{m_mutex};
                    ++m_stats.gen_unready;
                }
                if (lag >= 0.0 && lag < 0.03) m_lag_gen = m_lag_gen * 0.9 + lag * 0.1;
            }
            h->after_generated(k, tp);
            std::scoped_lock _{m_mutex};
            if (FAILED(hr)) {
                ++m_stats.failures;
                if (m_stats.failures < 20) spdlog::error("[Yoidgen present] generated present {:x}", (uint32_t)hr);
                return;
            }
            const uint64_t g = ++m_stats.gen_presented;
            m_stats.gen_late_ms = ema(m_stats.gen_late_ms, (tp - target) * 1000.0, g);
            if (k == 1) m_stats.rg_ms = ema(m_stats.rg_ms, (tp - t_real) * 1000.0, g);
            note_interval(tp);
            m_last_gen = tp;
        }
    }

    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::deque<Job> m_jobs;
    std::vector<ComPtr<ID3D12Resource>> m_proxy;
    std::vector<bool> m_busy;
    std::vector<uint64_t> m_slot_done;   // per proxy: m_copy_fence value once our queue has read it (two-queue mode)
    D3D12_RESOURCE_DESC m_desc{};
    UINT m_count{0};
    std::atomic<UINT> m_index{0};
    std::atomic<bool> m_wanted{false};
    std::atomic<bool> m_live{false};
    bool m_was_live{false};   // the present thread ran on the swapchain before this creation
    std::atomic<double> m_live_since{0.0};
    std::atomic<bool> m_wait_gpu{true};
    std::atomic<FrameHandler*> m_handler{nullptr};
    std::atomic<bool> m_skip_gen_present{false};
    std::atomic<double> m_refresh_period{0.0};
    std::atomic<double> m_pace_interval{0.0};
    double m_base{0.0};
    double m_floor{0.0};   // the beat as locked, advancing by exactly the interval: m_base never goes before it
    double m_lead{0.0};    // limiter following the beat: how long before its beat a frame starts
    std::atomic<bool> m_follow{false};
    std::atomic<bool> m_creep{true};
    std::atomic<double> m_follow_margin{0.001};
    std::atomic<double> m_gpu_hold{0.0};   // s before a generated frame's flip from which the game's new GPU work waits (0 = off)
    ComPtr<ID3D12Fence> m_hold_fence;
    uint64_t m_hold_value{0};              // present thread
    std::array<double, 128> m_early{};
    size_t m_early_i{0}, m_early_n{0};
    uint64_t m_pace_n{0};
    double m_call_max_w{0.0};
    std::atomic<bool> m_guard{true};
    std::atomic<bool> m_passthrough{false};   // DLSS-G compare: present each game frame at once, unpaced
    std::atomic<bool> m_uncapped{false};   // testing: sync interval 0 + tearing (beyond the display's refresh)
    // the game's Present call, or (uncapped) without V-Sync and with tearing when the swapchain allows it
    HRESULT present_now(const Job& j) {
        auto& hook = g_framework->get_d3d12_hook();
        if (const int mm = m_meter.load(); mm != 0) {   // flip metering experiment (see port_flip_meter_edit.py)
            auto* const h = m_handler.load();
            const int n = h != nullptr ? h->generated_frames() : 0;
            if (mm == 1) yoidgen_sl::flip_config(m_queue, 1);
            else if (m_cur_real.load()) yoidgen_sl::flip_config(m_queue, uint32_t(n + 1));
        }
        if (!m_uncapped) return hook->present_original(j.sync, j.flags);
        const UINT tear = (m_stats.sc_flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) != 0 ? DXGI_PRESENT_ALLOW_TEARING : 0u;
        return hook->present_original(0, j.flags | tear);
    }
    std::atomic<bool> m_sl_gate{true};
    std::atomic<bool> m_flip_first{true};
    std::atomic<bool> m_anchor_beat{true};
    std::atomic<bool> m_two_stage{true};
    std::array<float, 256> m_pj_real{}, m_pj_gen{};   // present thread
    uint64_t m_pj_real_n{0}, m_pj_gen_n{0};
    uint64_t m_flip_first_n{0};
    std::atomic<bool> m_real_after_done{true};
    // present ahead: presents held on the GPU until their time, the releaser thread lets them go
    std::atomic<double> m_present_ahead{0.0};   // seconds, 0 = off
    ComPtr<ID3D12Fence> m_release_fence;
    uint64_t m_rel_value{0};                    // present thread: last hold queued
    std::thread m_rel_thread;
    HANDLE m_rel_timer{nullptr};
    std::mutex m_rel_mx;
    std::condition_variable m_rel_cv;
    ComPtr<ID3D12Fence> m_rel_fence_due;        // m_rel_mx: the next release, its value and time
    uint64_t m_rel_due_value{0};
    double m_rel_due{0.0};
    uint64_t m_rel_done_value{0};               // m_rel_mx: the last release signalled, and when
    double m_rel_done_t{0.0};
    std::atomic<uint64_t> m_held_n{0}, m_rel_over{0};
    std::atomic<double> m_rel_late_ema{0.0};
    std::atomic<bool> m_ahead_gen{false};       // present ahead for generated frames too (worse in the first test)
    std::atomic<double> m_real_spin{0.0}, m_real_spin_delay{0.0};   // s: real frames behind a GPU spin, flip at slot + delay
    std::atomic<uint64_t> m_spun{0};
    double m_last_call_t{0.0};                  // present thread: when the last Present call was made
    struct PLog {
        char type;
        double target, call, release, ran;
        uint64_t mark{0};   // copy-fence value signalled behind this present (flight log v2)
        UINT pc{0};         // its present count (GetLastPresentCount)
    };
    // flip watcher (port_flight_flips_edit.py): the swapchain's frame statistics and our copy fence, polled ~1 ms
    struct FlipRec {
        double t;            // when polled
        UINT pcount, prefresh, srefresh;   // last present on screen, its refresh, the refresh of the sample
        double sync;         // QPC time of that refresh (s)
        uint64_t fence;      // copy fence completed value
    };
    std::mutex m_fw_mutex;                 // guards m_fw_sc / m_fw_fence (the watcher calls them under it)
    ComPtr<IDXGISwapChain3> m_fw_sc;
    IDXGISwapChain3* m_fw_sc_raw{nullptr}; // present thread: what m_fw_sc was set from
    ComPtr<ID3D12Fence> m_fw_fence;
    std::mutex m_fw_ring_mutex;
    std::deque<FlipRec> m_fw_ring;
    std::thread m_fw_thread;
    std::atomic<bool> m_fw_on{false};
    std::atomic<bool> m_ring_on{false};   // flight recorder ring (extra diagnostics)
    uint64_t m_last_mark{0};               // present thread
    UINT m_last_pc{0};                     // present thread
    std::deque<PLog> m_ring;   // flight recorder: the last 60 s of rows (present thread)
    std::atomic<bool> m_ring_dump{false};
    std::vector<PLog> m_plog;                   // present thread
    bool m_plog_active{false};                  // present thread
    std::atomic<bool> m_plog_req{false};
    std::atomic<double> m_plog_from{0.0}, m_plog_until{0.0};
    std::string m_plog_status;                  // m_mutex
    uint64_t m_jobs_pushed{0}, m_jobs_finished{0};   // m_mutex
    double m_sl_gate_total{0.0};                      // m_mutex
    double m_last_any{0.0};   // present thread only
    double m_gap_window{0.0}, m_gap_min{1e18};
    uint64_t m_fast_window{0};
    double m_last_call{0.0}, m_call_max{0.0}, m_call_window{0.0};
    uint64_t m_call_n{0};
    bool m_draining{false};
    bool m_worker_busy{false};
    uint64_t m_generation{0};

    ID3D12Device* m_device{nullptr};
    ID3D12CommandQueue* m_queue{nullptr};
    ComPtr<ID3D12Fence> m_frame_fence;
    uint64_t m_frame_value{0};
    HANDLE m_frame_event{nullptr};
    ComPtr<ID3D12Fence> m_copy_fence;
    uint64_t m_copy_value{0};
    HANDLE m_copy_event{nullptr};
    ComPtr<ID3D12CommandAllocator> m_alloc[kAllocators];
    uint64_t m_alloc_value[kAllocators]{};
    uint32_t m_alloc_i{0};
    ComPtr<ID3D12GraphicsCommandList> m_cl;
    std::thread m_thread;
    HANDLE m_timer{nullptr};
    double m_real_interval{0.0};
    double m_lag_real{0.0}, m_lag_gen{0.0};   // Present -> GPU work done (flip possible), real / generated
    // flip timing (DXGI frame statistics): which of our presents reached the screen when (present thread only)
    struct PresRec {
        UINT count{0};
        bool gen{false};
        double t{0.0};
        bool done{true};
    };
    std::array<PresRec, 32> m_pr{};
    size_t m_pr_i{0};
    double m_flip_prev_t{0.0};
    UINT m_flip_prev_count{0};
    bool m_flip_prev_gen{false};
    uint64_t m_flip_n_real{0}, m_flip_n_gen{0}, m_gap_n_rg{0}, m_gap_n_gr{0};
    double m_last_real{0.0}, m_last_gen{0.0}, m_last_present{0.0};
    double m_max_window{0.0}, m_max_window_start{0.0};
    uint64_t m_interval_n{0};

    uint64_t m_game_frames{0};
    double m_game_wait_total{0.0};
    Stats m_stats{};
};
}   // namespace

void set_wanted(bool on) { PresentThread::get().set_wanted(on); }
void set_frame_handler(FrameHandler* h) { PresentThread::get().set_handler(h); }
uint32_t current_slot() { return PresentThread::get().current_slot(); }
uint32_t slot_count() { return PresentThread::get().slot_count(); }
void set_refresh_period(double s) { PresentThread::get().set_refresh(s); }
void set_pacing(double real_interval_s) { PresentThread::get().set_pace(real_interval_s); }
void set_refresh_guard(bool on) { PresentThread::get().set_guard(on); }
void set_passthrough(bool on) { PresentThread::get().set_passthrough(on); }
void set_uncapped(bool on) { PresentThread::get().set_uncapped(on); }
void set_sl_gate(bool on) { PresentThread::get().set_sl_gate(on); }
void set_flip_first(bool on) { PresentThread::get().set_flip_first(on); }
void set_anchor_beat(bool on) { PresentThread::get().set_anchor_beat(on); }
void set_beat_creep(bool on) { PresentThread::get().set_beat_creep(on); }
void set_gpu_hold(double ms) { PresentThread::get().set_gpu_hold(ms); }
void set_limiter_follow(bool on, double margin_s) { PresentThread::get().set_limiter_follow(on, margin_s); }
void set_two_stage(bool on) { PresentThread::get().set_two_stage(on); }
void set_real_after_done(bool on) { PresentThread::get().set_real_after_done(on); }
void set_present_ahead(double ms) { PresentThread::get().set_present_ahead(ms); }
void set_present_ahead_gen(bool on) { PresentThread::get().set_present_ahead_gen(on); }
void set_real_spin(double spin_ms, double flip_delay_ms) { PresentThread::get().set_real_spin(spin_ms, flip_delay_ms); }
void start_present_log(double delay_s, double secs) { PresentThread::get().start_present_log(delay_s, secs); }
std::string present_log_status() { return PresentThread::get().present_log_status(); }
void dump_flight_log() { PresentThread::get().request_flight_dump(); }
void set_flight(bool on) { PresentThread::get().set_flight(on); }
void set_max_frame_latency(uint32_t n) { PresentThread::get().set_max_latency(n); }
void set_skip_gen_present(bool on) { PresentThread::get().set_skip_gen(on); }
void set_flip_meter(int mode) { PresentThread::get().set_meter(mode); }
int flip_meter() { return PresentThread::get().meter(); }
void set_flip_watch(bool on) { PresentThread::get().set_flip_watch(on); }
bool flip_watch() { return PresentThread::get().flip_watch(); }
void set_wait_for_gpu(bool on) { PresentThread::get().set_wait_gpu(on); }
bool live() { return PresentThread::get().live(); }
bool fg_release_ok() { return PresentThread::get().fg_release_ok(); }
double next_real_slot() { return PresentThread::get().next_real_slot(); }
Stats stats() { return PresentThread::get().stats(); }
void proxy_info(uint32_t& count, uint64_t& width, uint32_t& height, uint32_t& format) { PresentThread::get().proxy_info(count, width, height, format); }
}   // namespace yoidgen_present
