#include <thread>
#include <atomic>
#include <intrin.h>
#include <fstream>
#include <vector>
#include <deque>
#include <future>
#include <unordered_set>
#include <unordered_map>
#include <mutex>
#include <string>
#include <cstdio>
#include <cstring>
#include <stacktrace>
#include <wrl/client.h>

#include <spdlog/spdlog.h>
#include <utility/Thread.hpp>
#include <utility/Module.hpp>
#include <utility/String.hpp>
#include <utility/RTTI.hpp>
#include <utility/Scan.hpp>
#include <utility/ScopeGuard.hpp>

#include "REFramework.hpp"

#include "WindowFilter.hpp"

#include "D3D12Hook.hpp"

static D3D12Hook* g_d3d12_hook = nullptr;
thread_local bool g_inside_d3d12_hook = false;

D3D12Hook::~D3D12Hook() {
    unhook();
}

void* D3D12Hook::Streamline::link_swapchain_to_cmd_queue(void* rcx, void* rdx, void* r8, void* r9) {
    if (g_inside_d3d12_hook) {
        spdlog::info("[Streamline] linkSwapchainToCmdQueue: {:x} (inside D3D12 hook)", (uintptr_t)_ReturnAddress());

        auto& hook = D3D12Hook::s_streamline.link_swapchain_to_cmd_queue_hook;
        return hook->get_original<decltype(link_swapchain_to_cmd_queue)>()(rcx, rdx, r8, r9);
    }

    while (g_framework == nullptr) {
        std::this_thread::yield();
    }

    std::scoped_lock _{g_framework->get_hook_monitor_mutex()};

    spdlog::info("[Streamline] linkSwapchainToCmdQueue: {:x}", (uintptr_t)_ReturnAddress());

    bool hook_was_nullptr = g_d3d12_hook == nullptr;

    if (g_d3d12_hook != nullptr) {
        g_framework->on_reset(); // Needed to prevent a crash due to resources hanging around
        g_d3d12_hook->unhook(); // Removes all vtable hooks
    }

    auto& hook = D3D12Hook::s_streamline.link_swapchain_to_cmd_queue_hook;
    const auto result = hook->get_original<decltype(link_swapchain_to_cmd_queue)>()(rcx, rdx, r8, r9);

    // Re-hooks present after the above function creates the swapchain
    // This allows the hook to immediately still function

    // rather than waiting on the hook monitor to notice the hook isn't working
    if (!hook_was_nullptr) {
        g_framework->hook_d3d12();
    }

    return result;
}

namespace {
std::string yg_obj_info(IUnknown* o) {   // queue desc + the module its vtable lives in (tells an SL proxy from a native object)
    if (o == nullptr) return "null";
    std::string out{};
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> q{};
    if (SUCCEEDED(o->QueryInterface(IID_PPV_ARGS(&q))) && q) {
        const auto d = q->GetDesc();
        out += " type " + std::to_string((int)d.Type) + " prio " + std::to_string(d.Priority);
        out += q.Get() == o ? " (same ptr)" : " (QI gave a different ptr)";
    }
    HMODULE m{};
    char path[MAX_PATH]{};
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)*(void**)o, &m) && m) {
        GetModuleFileNameA(m, path, MAX_PATH);
        const char* b = strrchr(path, '\\');
        out += std::string(" vtable in ") + (b ? b + 1 : path);
    }
    char ptr[32]; snprintf(ptr, sizeof(ptr), " @%p", (void*)o);
    return out + ptr;
}
}
namespace {
// Yoidgen diagnostic: log what gets queued on the swapchain's queue for a short window of gameplay
ID3D12CommandQueue* g_qw_queue{nullptr};
std::atomic<int> g_qw_left{0};   // calls still to log (the panel's button arms it)
std::atomic<double> g_qw_start{0.0};   // ms; logging starts then (time to close the menu, which pauses generation)
using QwSignal = HRESULT(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, ID3D12Fence*, UINT64);
using QwExec = void(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);
QwSignal g_qw_signal{nullptr}, g_qw_wait{nullptr};
QwExec g_qw_exec{nullptr};
std::string qw_where(void* a) {
    HMODULE m{};
    char path[MAX_PATH]{};
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)a, &m) || !m) return "?";
    GetModuleFileNameA(m, path, MAX_PATH);
    const char* b = strrchr(path, '\\');
    char off[32]; snprintf(off, sizeof(off), "+%llx", (unsigned long long)((uintptr_t)a - (uintptr_t)m));
    return std::string(b ? b + 1 : path) + off;
}
double qw_ms();
bool qw_logging() { return g_qw_left.load() > 0 && qw_ms() >= g_qw_start.load() && g_qw_left.fetch_sub(1) > 0; }
double qw_ms() {
    static LARGE_INTEGER f{}; if (f.QuadPart == 0) QueryPerformanceFrequency(&f);
    LARGE_INTEGER t{}; QueryPerformanceCounter(&t); return 1000.0 * (double)t.QuadPart / (double)f.QuadPart;
}
HRESULT STDMETHODCALLTYPE qw_signal(ID3D12CommandQueue* q, ID3D12Fence* f, UINT64 v) {
    if (q == g_qw_queue && qw_logging())
        spdlog::info("[QW] {:.3f} tid {} Signal fence {} = {} (done {}) from {}", qw_ms(), GetCurrentThreadId(), (void*)f, v, f ? f->GetCompletedValue() : 0, qw_where(_ReturnAddress()));
    return g_qw_signal(q, f, v);
}
HRESULT STDMETHODCALLTYPE qw_wait(ID3D12CommandQueue* q, ID3D12Fence* f, UINT64 v) {
    if (q == g_qw_queue) {
        void* const ra = _ReturnAddress();
        // DLSS-G's wait for the game's frame (sl.common): hold the game here until our generated frames are queued,
        // otherwise they land behind this wait and flip only when the game's next frame is rendered
        static HMODULE s_slc = nullptr;
        if (s_slc == nullptr) s_slc = GetModuleHandleA("sl.common.dll");
        HMODULE m{};
        if (s_slc != nullptr && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)ra, &m) &&
            m == s_slc && g_d3d12_hook != nullptr) {
            if (auto* r = g_d3d12_hook->swap_redirect(); r != nullptr) {
                const double t0 = qw_ms();
                r->before_sl_present();
                if (qw_logging()) spdlog::info("[QW] {:.3f} tid {} gate held {:.3f} ms", qw_ms(), GetCurrentThreadId(), qw_ms() - t0);
            }
        }
        if (qw_logging())
            spdlog::info("[QW] {:.3f} tid {} Wait fence {} >= {} (done {}) from {}", qw_ms(), GetCurrentThreadId(), (void*)f, v, f ? f->GetCompletedValue() : 0, qw_where(ra));
    }
    return g_qw_wait(q, f, v);
}
// ---- Yoidgen experiment: the game's GPU work held back around a generated frame's flip ----
// While a window is open, every submission on the game's own direct / compute queues first waits on the GPU for a fence
// our present queue signals right after the generated frame's present: the game's new work starts after the flip
// instead of in front of it (where the flip waited for the GPU to switch over: 0.2-1.5 ms, the remaining pacing error).
std::atomic<ID3D12Fence*> g_hold_fence{nullptr};
std::atomic<uint64_t> g_hold_value{0};
std::atomic<double> g_hold_from{0.0}, g_hold_until{0.0};   // ms (qw_ms)
std::atomic<uint64_t> g_hold_n{0};
void hold_check(ID3D12CommandQueue* q) {
    const uint64_t v = g_hold_value.load(std::memory_order_relaxed);
    if (v == 0 || g_qw_wait == nullptr) return;
    const double now = qw_ms();
    if (now < g_hold_from.load() || now > g_hold_until.load()) return;
    ID3D12Fence* const f = g_hold_fence.load();
    if (f == nullptr || f->GetCompletedValue() >= v) return;
    const auto t = q->GetDesc().Type;
    if (t != D3D12_COMMAND_LIST_TYPE_DIRECT && t != D3D12_COMMAND_LIST_TYPE_COMPUTE) return;
    g_qw_wait(q, f, v);
    ++g_hold_n;
}
// ---- Yoidgen: gap hold (2026-11-19) ----
// ---- GPU timeline (Yoidgen diagnostic) ----
// Around every ExecuteCommandLists on a native direct/compute queue, a tiny command list of ours with a GPU timestamp:
// when the queue reached the submission (S) and when it finished it (E). The timestamps are read back slot by slot
// before a slot is reused and converted to QPC with each queue's clock calibration, so they line up with the present
// log. Shows whether the game's frame is on the GPU when our presents run.
struct GtQueue {
    ID3D12CommandQueue* q;
    int type, prio;
    UINT64 freq, gpu0, cpu0;
};
struct GtEntry {
    uint32_t qi;
    char kind;
    uint8_t who;   // 0 game / other module, 1 REFramework (us), 2 Streamline
    uint16_t n;
    double cpu;
    uint64_t ticks;
};
constexpr int kGtRing = 2048;   // marker lists per queue type
std::mutex g_gt_mx;
std::atomic<int> g_gt_state{0};   // 0 off, 1 armed, 2 recording, 3 writing
std::atomic<double> g_gt_from{0.0}, g_gt_until{0.0};   // ms (qw_ms)
bool g_gt_ready{false};
ID3D12QueryHeap* g_gt_heap{};
ID3D12Resource* g_gt_rb{};
uint64_t* g_gt_ptr{};
ID3D12CommandAllocator* g_gt_alloc[2]{};
ID3D12GraphicsCommandList* g_gt_list[2][kGtRing]{};
uint32_t g_gt_next[2]{};
int64_t g_gt_slot[2][kGtRing];
std::vector<GtEntry> g_gt_entries;
std::vector<GtQueue> g_gt_queues;
std::unordered_map<void*, uint8_t> g_gt_who;   // return address -> index into g_gt_mods
std::vector<std::string> g_gt_mods;             // modules that submitted work (the CSV's "who")
std::string g_gt_status;

bool gt_init(ID3D12Device* d) {   // with g_gt_mx
    if (g_gt_ready) return true;
    if (d == nullptr) return false;
    D3D12_QUERY_HEAP_DESC qd{};
    qd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qd.Count = 2 * kGtRing;
    if (FAILED(d->CreateQueryHeap(&qd, IID_PPV_ARGS(&g_gt_heap)))) return false;
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = 2 * kGtRing * 8;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (FAILED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&g_gt_rb)))) return false;
    void* p = nullptr;
    if (FAILED(g_gt_rb->Map(0, nullptr, &p)) || p == nullptr) return false;
    g_gt_ptr = (uint64_t*)p;
    memset(p, 0, 2 * kGtRing * 8);
    const D3D12_COMMAND_LIST_TYPE types[2] = {D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE};
    for (int t = 0; t < 2; ++t) {
        if (FAILED(d->CreateCommandAllocator(types[t], IID_PPV_ARGS(&g_gt_alloc[t])))) return false;
        for (int i = 0; i < kGtRing; ++i) {
            ID3D12GraphicsCommandList* cl = nullptr;
            if (FAILED(d->CreateCommandList(0, types[t], g_gt_alloc[t], nullptr, IID_PPV_ARGS(&cl))) || cl == nullptr) return false;
            const UINT idx = UINT(t * kGtRing + i);
            cl->EndQuery(g_gt_heap, D3D12_QUERY_TYPE_TIMESTAMP, idx);
            cl->ResolveQueryData(g_gt_heap, D3D12_QUERY_TYPE_TIMESTAMP, idx, 1, g_gt_rb, UINT64(idx) * 8);
            if (FAILED(cl->Close())) return false;
            g_gt_list[t][i] = cl;
        }
    }
    g_gt_ready = true;
    return true;
}

void gt_harvest(int t, uint32_t i) {   // with g_gt_mx: the slot's last value goes to the entry that wrote it
    const int64_t e = g_gt_slot[t][i];
    if (e < 0) return;
    volatile uint64_t* v = g_gt_ptr + t * kGtRing + i;
    g_gt_entries[(size_t)e].ticks = *v;   // 0: not on the GPU yet (should not happen after a ring's worth of markers)
    *v = 0;
    g_gt_slot[t][i] = -1;
}

void gt_write() {   // its own thread, once recording is over
    Sleep(300);   // the last markers reach the GPU
    std::vector<GtEntry> e;
    std::vector<GtQueue> qs;
    std::vector<std::string> mods;
    {
        std::scoped_lock _{g_gt_mx};
        for (int t = 0; t < 2; ++t)
            for (int i = 0; i < kGtRing; ++i) gt_harvest(t, (uint32_t)i);
        e.swap(g_gt_entries);
        qs = g_gt_queues;
        mods = g_gt_mods;
        g_gt_queues.clear();
        g_gt_next[0] = g_gt_next[1] = 0;
    }
    LARGE_INTEGER qf{};
    QueryPerformanceFrequency(&qf);
    SYSTEMTIME lt{};
    GetLocalTime(&lt);
    char name[64]{}, full[MAX_PATH]{};
    snprintf(name, sizeof(name), "yoidgen_gpu_timeline_%02u%02u%02u.csv", (unsigned)lt.wHour, (unsigned)lt.wMinute, (unsigned)lt.wSecond);
    if (GetFullPathNameA(name, MAX_PATH, full, nullptr) == 0) strcpy_s(full, name);
    FILE* f = nullptr;
    std::string st;
    if (fopen_s(&f, full, "w") == 0 && f != nullptr) {
        for (size_t i = 0; i < qs.size(); ++i)
            fprintf(f, "# queue %zu %p type %d prio %d\n", i, (void*)qs[i].q, qs[i].type, qs[i].prio);
        for (size_t i = 0; i < mods.size(); ++i) fprintf(f, "# who %zu %s\n", i, mods[i].c_str());
        fprintf(f, "queue,kind,who,lists,cpu_s,gpu_s\n");
        for (const auto& x : e) {
            double g = -1.0;
            if (x.ticks != 0 && x.qi < qs.size() && qs[x.qi].freq != 0) {
                const auto& q = qs[x.qi];
                g = double(q.cpu0) / double(qf.QuadPart) + (double(int64_t(x.ticks - q.gpu0))) / double(q.freq);
            }
            fprintf(f, "%u,%c,%u,%u,%.7f,%.7f\n", x.qi, x.kind, (unsigned)x.who, (unsigned)x.n, x.cpu, g);
        }
        fclose(f);
        st = "wrote " + std::to_string(e.size()) + " markers to " + full;
    } else {
        st = std::string("could not write ") + full;
    }
    std::scoped_lock _{g_gt_mx};
    g_gt_status = st;
    g_gt_state = 0;
}

void gt_mark(ID3D12CommandQueue* q, char kind, UINT n, void* ra) {
    const double now = qw_ms();
    int st = g_gt_state.load();
    if (st == 1 && now >= g_gt_from.load()) {
        int one = 1;
        if (g_gt_state.compare_exchange_strong(one, 2)) {
            std::scoped_lock _{g_gt_mx};
            g_gt_status = "recording";
        }
        st = g_gt_state.load();
    }
    if (st != 2) return;
    if (now > g_gt_until.load()) {
        int two = 2;
        if (g_gt_state.compare_exchange_strong(two, 3)) std::thread(gt_write).detach();
        return;
    }
    const auto d = q->GetDesc();
    const int t = d.Type == D3D12_COMMAND_LIST_TYPE_DIRECT ? 0 : (d.Type == D3D12_COMMAND_LIST_TYPE_COMPUTE ? 1 : -1);
    if (t < 0) return;
    ID3D12CommandList* cl = nullptr;
    {
        std::scoped_lock _{g_gt_mx};
        if (!g_gt_ready || g_gt_state.load() != 2) return;
        uint32_t qi = 0;
        while (qi < g_gt_queues.size() && g_gt_queues[qi].q != q) ++qi;
        if (qi == g_gt_queues.size()) {
            GtQueue gq{q, (int)d.Type, (int)d.Priority, 0, 0, 0};
            if (FAILED(q->GetTimestampFrequency(&gq.freq)) || FAILED(q->GetClockCalibration(&gq.gpu0, &gq.cpu0))) gq.freq = 0;
            g_gt_queues.push_back(gq);
        }
        uint8_t who = 0;
        if (auto it = g_gt_who.find(ra); it != g_gt_who.end()) {
            who = it->second;
        } else {
            HMODULE m{}, self{};
            GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)&gt_mark, &self);
            std::string base = "?";
            if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)ra, &m) && m) {
                char path[MAX_PATH]{};
                GetModuleFileNameA(m, path, MAX_PATH);
                const char* b = strrchr(path, '\\');
                base = b ? b + 1 : path;
                if (m == self) base += " (Yoidgen)";
            }
            size_t k = 0;
            while (k < g_gt_mods.size() && g_gt_mods[k] != base) ++k;
            if (k == g_gt_mods.size() && k < 255) g_gt_mods.push_back(base);
            who = (uint8_t)(k < 255 ? k : 254);
            g_gt_who[ra] = who;
        }
        const uint32_t i = g_gt_next[t]++ % kGtRing;
        gt_harvest(t, i);
        g_gt_slot[t][i] = (int64_t)g_gt_entries.size();
        g_gt_entries.push_back(GtEntry{qi, kind, who, (uint16_t)(n > 65535 ? 65535 : n), now * 0.001, 0});
        cl = g_gt_list[t][i];
    }
    g_qw_exec(q, 1, &cl);
}

void STDMETHODCALLTYPE qw_exec(ID3D12CommandQueue* q, UINT n, ID3D12CommandList* const* l) {
    if (q != g_qw_queue) hold_check(q);
    if (q == g_qw_queue && qw_logging())
        spdlog::info("[QW] {:.3f} tid {} Execute {} lists from {}", qw_ms(), GetCurrentThreadId(), n, qw_where(_ReturnAddress()));
    const bool gt = g_gt_state.load(std::memory_order_relaxed) != 0;
    if (gt) {
        void* const ra = _ReturnAddress();
        gt_mark(q, 'S', n, ra);
        if (n > 1 && l != nullptr) {   // each list on its own (timeline: a marker after each)
            for (UINT j = 0; j < n; ++j) {
                g_qw_exec(q, 1, l + j);
                if (j + 1 < n) gt_mark(q, 'M', j + 1, ra);
            }
        } else {
            g_qw_exec(q, n, l);
        }
        gt_mark(q, 'E', n, ra);
        return;
    }
    g_qw_exec(q, n, l);
}
void qw_install(ID3D12CommandQueue* q) {
    if (q == nullptr || q == g_qw_queue) return;
    if (g_qw_exec != nullptr) {   // the vtable is already patched (shared by all native queues): just follow the new queue
        g_qw_queue = q;
        spdlog::info("[QW] now watching queue {}", (void*)q);
        return;
    }
    void** vt = *(void***)q;   // shared by every native queue; the hooks filter on the queue pointer
    DWORD old{};
    if (!VirtualProtect(&vt[10], sizeof(void*) * 6, PAGE_READWRITE, &old)) { spdlog::error("[QW] VirtualProtect failed"); return; }
    g_qw_exec = (QwExec)vt[10];
    g_qw_signal = (QwSignal)vt[14];
    g_qw_wait = (QwSignal)vt[15];
    g_qw_queue = q;
    vt[10] = (void*)&qw_exec;
    vt[14] = (void*)&qw_signal;
    vt[15] = (void*)&qw_wait;
    VirtualProtect(&vt[10], sizeof(void*) * 6, old, &old);
    spdlog::info("[QW] watching queue {}", (void*)q);
}
}
void D3D12Hook::yg_queue_log(int calls, const char* note) {
    spdlog::info("[QW] ---- logging {} calls on the present queue in 3 s ({})", calls, note ? note : "");
    g_qw_start = qw_ms() + 3000.0;
    g_qw_left = calls;
}
void D3D12Hook::yg_gpu_hold(ID3D12Fence* f, uint64_t value, double from_s, double until_s) {
    if (f == nullptr) {
        g_hold_value = 0;
        return;
    }
    if (f != g_hold_fence.load()) {   // a reference of our own; the previous fence is kept alive (a queue may still read it)
        f->AddRef();
        g_hold_fence = f;
    }
    g_hold_from = from_s * 1000.0;
    g_hold_until = until_s * 1000.0;
    g_hold_value = value;
}
uint64_t D3D12Hook::yg_gpu_hold_count() { return g_hold_n.load(); }
void D3D12Hook::yg_queue_note(const char* what) {
    if (qw_logging()) spdlog::info("[QW] {:.3f} tid {} {}", qw_ms(), GetCurrentThreadId(), what);
}
void D3D12Hook::yg_gpu_timeline(double delay_s, double secs) {
    if (g_gt_state.load() != 0) return;
    std::scoped_lock _{g_gt_mx};
    if (g_qw_exec == nullptr) { g_gt_status = "the queue hook is not installed yet"; return; }
    if (!gt_init(g_d3d12_hook ? g_d3d12_hook->get_device() : nullptr)) { g_gt_status = "could not create the timestamp objects"; return; }
    g_gt_entries.clear();
    g_gt_entries.reserve(400000);
    g_gt_queues.clear();
    for (auto& t : g_gt_slot) for (auto& s : t) s = -1;
    g_gt_next[0] = g_gt_next[1] = 0;
    g_gt_from = qw_ms() + delay_s * 1000.0;
    g_gt_until = g_gt_from.load() + secs * 1000.0;
    g_gt_status = "starts in " + std::to_string((int)delay_s) + " s";
    g_gt_state = 1;
}
std::string D3D12Hook::yg_gpu_timeline_status() {
    std::scoped_lock _{g_gt_mx};
    return g_gt_status;
}

HRESULT WINAPI D3D12Hook::create_swapchain(IDXGIFactory4* factory, IUnknown* device, HWND hwnd, const DXGI_SWAP_CHAIN_DESC* desc, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* p_fullscreen_desc, IDXGIOutput* p_restrict_to_output, IDXGISwapChain** swap_chain) {
    auto create_swap_chain_fn = s_create_swapchain_hook->get_original<decltype(D3D12Hook::create_swapchain)*>();

    if (g_inside_d3d12_hook) {
        spdlog::info("create_swapchain (inside D3D12 hook)");
        return create_swap_chain_fn(factory, device, hwnd, desc, p_fullscreen_desc, p_restrict_to_output, swap_chain);
    }

    spdlog::info("create_swapchain called");
    spdlog::info("[Yoidgen] create_swapchain queue: {}", yg_obj_info(device));
    spdlog::info("[Yoidgen] create_swapchain factory vtable: {}", yg_obj_info(factory));

    while (g_framework == nullptr) {
        std::this_thread::yield();
    }

    std::scoped_lock _{g_framework->get_hook_monitor_mutex()};

    // Yoidgen: the present thread lets go of the old swapchain's buffers, and takes the new one's below
    auto* const yg_redirect = D3D12Hook::s_swap_redirect.load();
    if (yg_redirect != nullptr) yg_redirect->before_resize();

    bool hook_was_nullptr = g_d3d12_hook == nullptr;

    if (g_d3d12_hook != nullptr && g_framework->get_d3d12_hook() != nullptr) {
        g_framework->on_reset(); // Needed to prevent a crash due to resources hanging around
        g_d3d12_hook->unhook(); // Removes all vtable hooks
    }

    auto result = create_swap_chain_fn(factory, device, hwnd, desc, p_fullscreen_desc, p_restrict_to_output, swap_chain);

    if (yg_redirect != nullptr) yg_redirect->after_create(SUCCEEDED(result) && swap_chain != nullptr ? *swap_chain : nullptr);

    // rather than waiting on the hook monitor to notice the hook isn't working
    if (!hook_was_nullptr) {
        g_framework->hook_d3d12();
    }

    return result;
}

void D3D12Hook::hook_streamline(HMODULE dlssg_module) try {
    if (D3D12Hook::s_streamline.setup) {
        return;
    }

    std::scoped_lock _{D3D12Hook::s_streamline.hook_mutex};

    if (D3D12Hook::s_streamline.setup) {
        return;
    }

    spdlog::info("[Streamline] Hooking Streamline");

    if (dlssg_module == nullptr) {
        dlssg_module = GetModuleHandleW(L"sl.dlss_g.dll");
    }

    if (dlssg_module == nullptr) {
        spdlog::error("[Streamline] Failed to get sl.dlss_g.dll module handle");
        return;
    }

    const auto str = utility::scan_string(dlssg_module, "linkSwapchainToCmdQueue");

    if (!str) {
        spdlog::error("[Streamline] Failed to find linkSwapchainToCmdQueue");
        return;
    }

    const auto str_ref = utility::scan_displacement_reference(dlssg_module, *str);

    if (!str_ref) {
        spdlog::error("[Streamline] Failed to find linkSwapchainToCmdQueue reference");
        return;
    }

    const auto fn = utility::find_function_start_with_call(*str_ref);

    if (!fn) {
        spdlog::error("[Streamline] Failed to find linkSwapchainToCmdQueue function");
        return;
    }

    D3D12Hook::s_streamline.link_swapchain_to_cmd_queue_hook = std::make_unique<FunctionHook>(*fn, (uintptr_t)&Streamline::link_swapchain_to_cmd_queue);

    if (D3D12Hook::s_streamline.link_swapchain_to_cmd_queue_hook->create()) {
        spdlog::info("[Streamline] Hooked linkSwapchainToCmdQueue");
    } else {
        spdlog::error("[Streamline] Failed to hook linkSwapchainToCmdQueue");
    }

    D3D12Hook::s_streamline.setup = true;
} catch(...) {
    spdlog::error("[Streamline] Failed to hook Streamline");
}

bool D3D12Hook::hook() {
    spdlog::info("Hooking D3D12");

    g_d3d12_hook = this;
    g_inside_d3d12_hook = true;

    utility::ScopeGuard guard{[]() {
        g_inside_d3d12_hook = false;
    }};

    if (s_command_queue_offset != 0 && s_swapchain_vtable != nullptr && s_factory_vtable != nullptr) {
        spdlog::info("Reinitializing D3D12Hook via known pointers");

        try {
            hook_impl();
        } catch (const std::exception& e) {
            spdlog::error("Failed to initialize hooks: {}", e.what());
            m_hooked = false;
        }

        return m_hooked;
    }

    IDXGISwapChain1* swap_chain1{ nullptr };
    IDXGISwapChain3* swap_chain{ nullptr };
    ID3D12Device* device{ nullptr };

    D3D_FEATURE_LEVEL feature_level = D3D_FEATURE_LEVEL_11_0;
    DXGI_SWAP_CHAIN_DESC1 swap_chain_desc1;

    ZeroMemory(&swap_chain_desc1, sizeof(swap_chain_desc1));

    swap_chain_desc1.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    swap_chain_desc1.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    swap_chain_desc1.SwapEffect = DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL;
    swap_chain_desc1.BufferCount = 2;
    swap_chain_desc1.SampleDesc.Count = 1;
    swap_chain_desc1.AlphaMode = DXGI_ALPHA_MODE_PREMULTIPLIED;
    swap_chain_desc1.Width = 1;
    swap_chain_desc1.Height = 1;

    // Manually get D3D12CreateDevice export because the user may be running Windows 7
    const auto d3d12_module = LoadLibraryA("d3d12.dll");
    if (d3d12_module == nullptr) {
        spdlog::error("Failed to load d3d12.dll");
        return false;
    }

    auto d3d12_create_device = (decltype(D3D12CreateDevice)*)GetProcAddress(d3d12_module, "D3D12CreateDevice");
    if (d3d12_create_device == nullptr) {
        spdlog::error("Failed to get D3D12CreateDevice export");
        return false;
    }

    spdlog::info("Creating dummy device");

    // Get the original on-disk bytes of the D3D12CreateDevice export
    const auto original_bytes = utility::get_original_bytes(d3d12_create_device);

    // Temporarily unhook D3D12CreateDevice
    // it allows compatibility with ReShade and other overlays that hook it
    // this is just a dummy device anyways, we don't want the other overlays to be able to use it
    if (original_bytes) {
        spdlog::info("D3D12CreateDevice appears to be hooked, temporarily unhooking");

        std::vector<uint8_t> hooked_bytes(original_bytes->size());
        memcpy(hooked_bytes.data(), d3d12_create_device, original_bytes->size());

        ProtectionOverride protection_override{ d3d12_create_device, original_bytes->size(), PAGE_EXECUTE_READWRITE };
        memcpy(d3d12_create_device, original_bytes->data(), original_bytes->size());
        
        if (FAILED(d3d12_create_device(nullptr, feature_level, IID_PPV_ARGS(&device)))) {
            spdlog::error("Failed to create D3D12 Dummy device");
            memcpy(d3d12_create_device, hooked_bytes.data(), hooked_bytes.size());
            return false;
        }

        spdlog::info("Restoring hooked bytes for D3D12CreateDevice");
        memcpy(d3d12_create_device, hooked_bytes.data(), hooked_bytes.size());
    } else { // D3D12CreateDevice is not hooked
        if (FAILED(d3d12_create_device(nullptr, feature_level, IID_PPV_ARGS(&device)))) {
            spdlog::error("Failed to create D3D12 Dummy device");
            return false;
        }
    }

    spdlog::info("Dummy device: {:x}", (uintptr_t)device);

    // Manually get CreateDXGIFactory export because the user may be running Windows 7
    const auto dxgi_module = LoadLibraryA("dxgi.dll");
    if (dxgi_module == nullptr) {
        spdlog::error("Failed to load dxgi.dll");
        return false;
    }

    auto create_dxgi_factory = (decltype(CreateDXGIFactory)*)GetProcAddress(dxgi_module, "CreateDXGIFactory");

    if (create_dxgi_factory == nullptr) {
        spdlog::error("Failed to get CreateDXGIFactory export");
        return false;
    }

    spdlog::info("Creating dummy DXGI factory");

    IDXGIFactory4* factory{ nullptr };
    if (FAILED(create_dxgi_factory(IID_PPV_ARGS(&factory)))) {
        spdlog::error("Failed to create D3D12 Dummy DXGI Factory");
        return false;
    }

    D3D12_COMMAND_QUEUE_DESC queue_desc{};
    queue_desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    queue_desc.Priority = 0;
    queue_desc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    queue_desc.NodeMask = 0;

    spdlog::info("Creating dummy command queue");

    ID3D12CommandQueue* command_queue{ nullptr };
    if (FAILED(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&command_queue)))) {
        spdlog::error("Failed to create D3D12 Dummy Command Queue");
        return false;
    }

    spdlog::info("Creating dummy swapchain");

    // used in CreateSwapChainForHwnd fallback
    HWND hwnd = 0;
    WNDCLASSEX wc{};

    auto init_dummy_window = [&]() {
        // fallback to CreateSwapChainForHwnd
        wc.cbSize = sizeof(WNDCLASSEX);
        wc.style = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc = DefWindowProc;
        wc.cbClsExtra = 0;
        wc.cbWndExtra = 0;
        wc.hInstance = GetModuleHandle(NULL);
        wc.hIcon = NULL;
        wc.hCursor = NULL;
        wc.hbrBackground = NULL;
        wc.lpszMenuName = NULL;
        wc.lpszClassName = TEXT("REFRAMEWORK_DX12_DUMMY");
        wc.hIconSm = NULL;

        ::RegisterClassEx(&wc);

        hwnd = ::CreateWindow(wc.lpszClassName, TEXT("REF DX Dummy Window"), WS_OVERLAPPEDWINDOW, 0, 0, 100, 100, NULL, NULL, wc.hInstance, NULL);

        swap_chain_desc1.BufferCount = 3;
        swap_chain_desc1.Width = 0;
        swap_chain_desc1.Height = 0;
        swap_chain_desc1.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        swap_chain_desc1.Flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
        swap_chain_desc1.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        swap_chain_desc1.SampleDesc.Count = 1;
        swap_chain_desc1.SampleDesc.Quality = 0;
        swap_chain_desc1.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        swap_chain_desc1.AlphaMode = DXGI_ALPHA_MODE_UNSPECIFIED;
        swap_chain_desc1.Scaling = DXGI_SCALING_STRETCH;
        swap_chain_desc1.Stereo = FALSE;
    };

    std::vector<std::function<bool ()>> swapchain_attempts{
        // we call CreateSwapChainForComposition instead of CreateSwapChainForHwnd
        // because some overlays will have hooks on CreateSwapChainForHwnd
        // and all we're doing is creating a dummy swapchain
        // we don't want to screw up the overlay
        [&]() {
            return !FAILED(factory->CreateSwapChainForComposition(command_queue, &swap_chain_desc1, nullptr, &swap_chain1));
        },
        [&]() {
            init_dummy_window();

            return !FAILED(factory->CreateSwapChainForHwnd(command_queue, hwnd, &swap_chain_desc1, nullptr, nullptr, &swap_chain1));
        },
        [&]() {
            return !FAILED(factory->CreateSwapChainForHwnd(command_queue, GetDesktopWindow(), &swap_chain_desc1, nullptr, nullptr, &swap_chain1));
        },
    };

    bool any_succeed = false;

    for (auto i = 0; i < swapchain_attempts.size(); i++) {
        auto& attempt = swapchain_attempts[i];
        
        try {
            spdlog::info("Trying swapchain attempt {}", i);

            if (attempt()) {
                spdlog::info("Created dummy swapchain on attempt {}", i);
                any_succeed = true;
                break;
            }
        } catch (std::exception& e) {
            spdlog::error("Failed to create dummy swapchain on attempt {}: {}", i, e.what());
        } catch(...) {
            spdlog::error("Failed to create dummy swapchain on attempt {}: unknown exception", i);
        }

        spdlog::error("Attempt {} failed", i);
    }

    if (!any_succeed) {
        spdlog::error("Failed to create D3D12 Dummy Swap Chain");

        if (hwnd) {
            ::DestroyWindow(hwnd);
        }

        if (wc.lpszClassName != nullptr) {
            ::UnregisterClass(wc.lpszClassName, wc.hInstance);
        }

        return false;
    }

    spdlog::info("Querying dummy swapchain");

    if (FAILED(swap_chain1->QueryInterface(IID_PPV_ARGS(&swap_chain)))) {
        spdlog::error("Failed to retrieve D3D12 DXGI SwapChain");
        return false;
    }

    try {
        const auto ti = utility::rtti::get_type_info(swap_chain1);
        const auto swapchain_classname = ti != nullptr && ti->name() != nullptr ? std::string_view{ti->name()} : "unknown";
        const auto raw_name = ti != nullptr && ti->raw_name() != nullptr ? std::string_view{ti->raw_name()} : "unknown";

        spdlog::info("Swapchain type info: {}", swapchain_classname);
        spdlog::info("Swapchain raw type info: {}", raw_name);
        
        if (swapchain_classname.contains("interposer::DXGISwapChain")) { // DLSS3
            spdlog::info("Found Streamline (DLSSFG) swapchain during dummy initialization: {:x}", (uintptr_t)swap_chain1);
            m_using_frame_generation_swapchain = true;
        } else if (swapchain_classname.contains("FrameInterpolationSwapChain")) { // FSR3
            spdlog::info("Found FSR3 swapchain during dummy initialization: {:x}", (uintptr_t)swap_chain1);
            m_using_frame_generation_swapchain = true;
        }
    } catch (const std::exception& e) {
        spdlog::error("Failed to get type info: {}", e.what());
    } catch (...) {
        spdlog::error("Failed to get type info: unknown exception");
    }


    spdlog::info("Finding command queue offset");

    s_command_queue_offset = 0;

    // Find the command queue offset in the swapchain
    for (auto i = 0; i < 512 * sizeof(void*); i += sizeof(void*)) {
        const auto base = (uintptr_t)swap_chain1 + i;

        // reached the end
        if (IsBadReadPtr((void*)base, sizeof(void*))) {
            break;
        }

        auto data = *(ID3D12CommandQueue**)base;

        if (data == command_queue) {
            s_command_queue_offset = i;
            spdlog::info("Found command queue offset: {:x}", i);
            break;
        }
    }

    auto target_swapchain = swap_chain;

    // Scan throughout the swapchain for a valid pointer to scan through
    // this is usually only necessary for Proton
    if (s_command_queue_offset == 0) {
        bool should_break = false;

        for (auto base = 0; base < 512 * sizeof(void*); base += sizeof(void*)) {
            const auto pre_scan_base = (uintptr_t)swap_chain1 + base;

            // reached the end
            if (IsBadReadPtr((void*)pre_scan_base, sizeof(void*))) {
                break;
            }

            const auto scan_base = *(uintptr_t*)pre_scan_base;

            if (scan_base == 0 || IsBadReadPtr((void*)scan_base, sizeof(void*))) {
                continue;
            }

            for (auto i = 0; i < 512 * sizeof(void*); i += sizeof(void*)) {
                const auto pre_data = scan_base + i;

                if (IsBadReadPtr((void*)pre_data, sizeof(void*))) {
                    break;
                }

                auto data = *(ID3D12CommandQueue**)pre_data;

                if (data == command_queue) {
                    // If we hook Streamline's Swapchain, the menu fails to render correctly/flickers
                    // So we switch out the swapchain with the internal one owned by Streamline
                    // Side note: Even though we are scanning for Proton here,
                    // this doubles as an offset scanner for the real swapchain inside Streamline (or FSR3)
                    if (m_using_frame_generation_swapchain) {
                        target_swapchain = (IDXGISwapChain3*)scan_base;
                    }

                    if (!m_using_frame_generation_swapchain) {
                        m_using_proton_swapchain = true;
                    }

                    s_command_queue_offset = i;
                    s_proton_swapchain_offset = base;
                    should_break = true;

                    spdlog::info("Proton potentially detected");
                    spdlog::info("Found command queue offset: {:x}", i);
                    break;
                }
            }

            if (m_using_proton_swapchain || should_break) {
                break;
            }
        }
    }

    if (s_command_queue_offset == 0) {
        spdlog::error("Failed to find command queue offset");
        return false;
    }

    //utility::ThreadSuspender suspender{};

    try {
        s_swapchain_vtable = *(void***)target_swapchain;
        s_factory_vtable = *(void***)factory;

        hook_impl();
    } catch (const std::exception& e) {
        spdlog::error("Failed to initialize hooks: {}", e.what());
        m_hooked = false;
    }

    //suspender.resume();

    command_queue->Release();
    swap_chain1->Release();
    swap_chain->Release();
    device->Release();
    factory->Release();

    if (hwnd) {
        ::DestroyWindow(hwnd);
    }

    if (wc.lpszClassName != nullptr) {
        ::UnregisterClass(wc.lpszClassName, wc.hInstance);
    }

    return m_hooked;
}

void D3D12Hook::hook_impl() {
    spdlog::info("Initializing hooks");

    hook_streamline();

    m_present_hook.reset();
    m_swapchain_hook.reset();

    m_is_phase_1 = true;

    auto& present_fn = s_swapchain_vtable[8]; // Present
    m_present_hook = std::make_unique<PointerHook>(&present_fn, &D3D12Hook::present);

    if (s_create_swapchain_hook == nullptr) {
        auto& create_swapchain_fn = s_factory_vtable[15]; // CreateSwapChainForHwnd
        s_create_swapchain_hook = std::make_unique<PointerHook>(&create_swapchain_fn, &D3D12Hook::create_swapchain);
    }

    m_hooked = true;
}

bool D3D12Hook::unhook() {
    while (g_framework == nullptr) {
        std::this_thread::yield();
    }

    std::scoped_lock _{g_framework->get_hook_monitor_mutex()};

    if (!m_hooked) {
        return true;
    }

    spdlog::info("Unhooking D3D12");

    m_present_hook.reset();
    m_swapchain_hook.reset();

    m_hooked = false;
    m_is_phase_1 = true;

    return true;
}

thread_local int32_t g_present_depth = 0;

HRESULT WINAPI D3D12Hook::present(IDXGISwapChain3* swap_chain, uint64_t sync_interval, uint64_t flags, void* r9) {
    while (g_framework == nullptr) {
        std::this_thread::yield();
    }

    std::scoped_lock _{g_framework->get_hook_monitor_mutex()};

    auto d3d12 = g_d3d12_hook;

    decltype(D3D12Hook::present)* present_fn{nullptr};

    if (d3d12->m_is_phase_1) {
        present_fn = d3d12->m_present_hook->get_original<decltype(D3D12Hook::present)*>();
    } else {
        present_fn = d3d12->m_swapchain_hook->get_method<decltype(D3D12Hook::present)*>(8);
    }

    HWND swapchain_wnd{nullptr};
    swap_chain->GetHwnd(&swapchain_wnd);

    if (d3d12->m_is_phase_1 && WindowFilter::get().is_filtered(swapchain_wnd)) {
        //present_fn = d3d12->m_present_hook->get_original<decltype(D3D12Hook::present)*>();
        return present_fn(swap_chain, sync_interval, flags, r9);
    }

    if (!d3d12->m_is_phase_1 && swap_chain != d3d12->m_swapchain_hook->get_instance()) {
        return present_fn(swap_chain, sync_interval, flags, r9);
    }

    if (d3d12->m_is_phase_1) {
        // Remove the present hook, we will just rely on the vtable hook below
        // because we don't want to cause any conflicts with other hooks
        // vtable hooks are the least intrusive
        // And doing a global pointer replacement seems to have
        // conflicts with Streamline's hooks, causing unexplainable crashes
        d3d12->m_present_hook.reset();

        // vtable hook the swapchain instead of global hooking
        // this seems safer for whatever reason
        // if we globally hook the vtable pointers, it causes all sorts of weird conflicts with other hooks
        // dont hook present though via this hook so other hooks dont get confused
        d3d12->m_swapchain_hook = std::make_unique<VtableHook>(swap_chain);
        //d3d12->m_swapchain_hook->hook_method(2, (uintptr_t)&D3D12Hook::release);
        d3d12->m_swapchain_hook->hook_method(8, (uintptr_t)&D3D12Hook::present);
        d3d12->m_swapchain_hook->hook_method(13, (uintptr_t)&D3D12Hook::resize_buffers);
        d3d12->m_swapchain_hook->hook_method(14, (uintptr_t)&D3D12Hook::resize_target);
        // Yoidgen: back buffer redirection for the present thread (pass-through unless a redirect is set)
        d3d12->m_swapchain_hook->hook_method(9, (uintptr_t)&D3D12Hook::get_buffer);
        d3d12->m_swapchain_hook->hook_method(36, (uintptr_t)&D3D12Hook::get_current_back_buffer_index);
        d3d12->m_swapchain_hook->hook_method(39, (uintptr_t)&D3D12Hook::resize_buffers1);
        d3d12->m_is_phase_1 = false;

        present_fn = d3d12->m_swapchain_hook->get_method<decltype(D3D12Hook::present)*>(8);
    }

    d3d12->m_inside_present = true;
    d3d12->m_swap_chain = swap_chain;
    d3d12->m_last_sync_interval = (UINT)sync_interval;
    d3d12->m_last_present_flags = (UINT)flags;

    {
        Microsoft::WRL::ComPtr<ID3D12Device4> temp_device{};
        swap_chain->GetDevice(IID_PPV_ARGS(&temp_device));
        d3d12->m_device = temp_device.Get();
    }

    if (d3d12->m_using_proton_swapchain) {
        const auto real_swapchain = *(uintptr_t*)((uintptr_t)swap_chain + d3d12->s_proton_swapchain_offset);
        d3d12->m_command_queue = *(ID3D12CommandQueue**)(real_swapchain + d3d12->s_command_queue_offset);
    } else {
        d3d12->m_command_queue = *(ID3D12CommandQueue**)((uintptr_t)swap_chain + d3d12->s_command_queue_offset);
    }

    {
        static void* s_logged_q = nullptr;
        if (d3d12->m_command_queue != s_logged_q) {
            s_logged_q = d3d12->m_command_queue;
            spdlog::info("[Yoidgen] present queue: {}", yg_obj_info(d3d12->m_command_queue));
            spdlog::info("[Yoidgen] present swapchain: {}", yg_obj_info(swap_chain));
            if (d3d12->m_command_queue != nullptr && d3d12->m_command_queue->GetDesc().Priority == D3D12_COMMAND_QUEUE_PRIORITY_HIGH) qw_install(d3d12->m_command_queue);
        }
    }
    if (g_qw_queue != nullptr && d3d12->m_command_queue == g_qw_queue && qw_logging())
        spdlog::info("[QW] {:.3f} tid {} Present (sync {}, flags {:x}) from {}", qw_ms(), GetCurrentThreadId(), (uint32_t)sync_interval, (uint32_t)flags, qw_where(_ReturnAddress()));

    if (d3d12->m_swapchain_0 == nullptr) {
        d3d12->m_swapchain_0 = swap_chain;
    } else if (d3d12->m_swapchain_1 == nullptr && swap_chain != d3d12->m_swapchain_0) {
        d3d12->m_swapchain_1 = swap_chain;
    }
    
    // Restore the original bytes
    // if an infinite loop occurs, this will prevent the game from crashing
    // while keeping our hook intact
    if (g_present_depth > 0) {
        auto original_bytes = utility::get_original_bytes(Address{present_fn});

        if (original_bytes) {
            ProtectionOverride protection_override{present_fn, original_bytes->size(), PAGE_EXECUTE_READWRITE};

            memcpy(present_fn, original_bytes->data(), original_bytes->size());

            spdlog::info("Present fixed");
        }

        if ((uintptr_t)present_fn != (uintptr_t)D3D12Hook::present && g_present_depth == 1) {
            spdlog::info("Attempting to call real present function");

            ++g_present_depth;
            const auto result = present_fn(swap_chain, sync_interval, flags, r9);
            --g_present_depth;

            if (result != S_OK) {
                spdlog::error("Present failed: {:x}", result);
            }

            return result;
        }

        spdlog::info("Just returning S_OK");
        return S_OK;
    }

    if (d3d12->m_on_present) {
        d3d12->m_on_present(*d3d12);
    }

    ++g_present_depth;

    auto result = S_OK;
    
    auto* const redirect = D3D12Hook::s_swap_redirect.load();

    if (d3d12->m_ignore_next_present) {
        d3d12->m_ignore_next_present = false;
    } else if (redirect != nullptr && redirect->on_game_present(*d3d12, (UINT)sync_interval, (UINT)flags)) {
        // presented by the Yoidgen present thread
    } else {
        result = present_fn(swap_chain, sync_interval, flags, r9);

        if (result != S_OK) {
            spdlog::error("Present failed: {:x}", result);
        }
    }

    --g_present_depth;

    if (d3d12->m_on_post_present) {
        d3d12->m_on_post_present(*d3d12);
    }

    d3d12->m_inside_present = false;
    
    return result;
}

HRESULT D3D12Hook::present_original(UINT sync_interval, UINT flags) {
    if (m_swap_chain == nullptr || m_swapchain_hook == nullptr || m_is_phase_1) {
        return E_FAIL;
    }

    const auto fn = m_swapchain_hook->get_method<decltype(D3D12Hook::present)*>(8);

    ++g_present_depth;
    const auto result = fn(m_swap_chain, sync_interval, flags, nullptr);
    --g_present_depth;

    return result;
}

HRESULT D3D12Hook::get_buffer_original(UINT index, REFIID riid, void** out) {
    if (m_swap_chain == nullptr || m_swapchain_hook == nullptr || m_is_phase_1) return E_FAIL;
    const auto fn = m_swapchain_hook->get_method<decltype(D3D12Hook::get_buffer)*>(9);
    return fn(m_swap_chain, index, riid, out);
}

UINT D3D12Hook::get_index_original() {
    if (m_swap_chain == nullptr || m_swapchain_hook == nullptr || m_is_phase_1) return 0;
    const auto fn = m_swapchain_hook->get_method<decltype(D3D12Hook::get_current_back_buffer_index)*>(36);
    return fn(m_swap_chain);
}

HRESULT WINAPI D3D12Hook::get_buffer(IDXGISwapChain3* swap_chain, UINT index, REFIID riid, void** out) {
    auto d3d12 = g_d3d12_hook;
    const auto fn = d3d12->m_swapchain_hook->get_method<decltype(D3D12Hook::get_buffer)*>(9);
    auto* const redirect = D3D12Hook::s_swap_redirect.load();
    if (redirect != nullptr && swap_chain == d3d12->m_swapchain_hook->get_instance()) {
        HRESULT hr = S_OK;
        if (redirect->get_buffer(index, riid, out, hr)) return hr;
    }
    return fn(swap_chain, index, riid, out);
}

UINT WINAPI D3D12Hook::get_current_back_buffer_index(IDXGISwapChain3* swap_chain) {
    auto d3d12 = g_d3d12_hook;
    const auto fn = d3d12->m_swapchain_hook->get_method<decltype(D3D12Hook::get_current_back_buffer_index)*>(36);
    auto* const redirect = D3D12Hook::s_swap_redirect.load();
    if (redirect != nullptr && swap_chain == d3d12->m_swapchain_hook->get_instance()) {
        UINT index = 0;
        if (redirect->get_index(index)) return index;
    }
    return fn(swap_chain);
}

HRESULT WINAPI D3D12Hook::resize_buffers1(IDXGISwapChain3* swap_chain, UINT buffer_count, UINT width, UINT height, DXGI_FORMAT format,
                                          UINT swap_chain_flags, const UINT* node_masks, IUnknown* const* present_queues) {
    while (g_framework == nullptr) {
        std::this_thread::yield();
    }

    std::scoped_lock _{g_framework->get_hook_monitor_mutex()};

    spdlog::info("D3D12 resize buffers1 called: buffer_count {} width {} height {} format {} flags {}", buffer_count, width, height, format,
                 swap_chain_flags);

    auto d3d12 = g_d3d12_hook;
    const auto fn = d3d12->m_swapchain_hook->get_method<decltype(D3D12Hook::resize_buffers1)*>(39);

    d3d12->m_display_width = width;
    d3d12->m_display_height = height;

    if (d3d12->m_on_resize_buffers) {
        d3d12->m_on_resize_buffers(*d3d12);
    }

    auto* const redirect = D3D12Hook::s_swap_redirect.load();
    if (redirect != nullptr) redirect->before_resize();
    const auto result = fn(swap_chain, buffer_count, width, height, format, swap_chain_flags, node_masks, present_queues);
    if (redirect != nullptr) redirect->after_resize(result);

    if (result != S_OK) {
        spdlog::error("Resize buffers1 failed: {:x}", result);
    }

    return result;
}

thread_local int32_t g_resize_buffers_depth = 0;

HRESULT WINAPI D3D12Hook::resize_buffers(IDXGISwapChain3* swap_chain, UINT buffer_count, UINT width, UINT height, DXGI_FORMAT new_format, UINT swap_chain_flags) {
    while (g_framework == nullptr) {
        std::this_thread::yield();
    }

    std::scoped_lock _{g_framework->get_hook_monitor_mutex()};

    spdlog::info("D3D12 resize buffers called");
    spdlog::info(" Parameters: buffer_count {} width {} height {} new_format {} swap_chain_flags {}", buffer_count, width, height, new_format, swap_chain_flags);

    // Walk the callstack and print out module names
    try {
        std::string callstack_str{};
        for (const auto& entry : std::stacktrace::current()) {
            //spdlog::info(" {}", entry.description());
            callstack_str += entry.description() + "\n";
        }

        spdlog::info("callstack: \n{}", callstack_str); // because this can be running on a different thread and get garbled in the middle of the log
    } catch (const std::exception& e) {
        spdlog::error("Failed to print callstack: {}", e.what());
    } catch(...) {
        spdlog::error("Failed to print callstack: unknown exception");
    }

    auto d3d12 = g_d3d12_hook;
    //auto& hook = d3d12->m_resize_buffers_hook;
    //auto resize_buffers_fn = hook->get_original<decltype(D3D12Hook::resize_buffers)*>();

    HWND swapchain_wnd{nullptr};
    swap_chain->GetHwnd(&swapchain_wnd);

    /*if (WindowFilter::get().is_filtered(swapchain_wnd)) {
        return resize_buffers_fn(swap_chain, buffer_count, width, height, new_format, swap_chain_flags);
    }*/

    auto resize_buffers_fn = d3d12->m_swapchain_hook->get_method<decltype(D3D12Hook::resize_buffers)*>(13);

    d3d12->m_display_width = width;
    d3d12->m_display_height = height;

    if (g_resize_buffers_depth > 0) {
        auto original_bytes = utility::get_original_bytes(Address{resize_buffers_fn});

        if (original_bytes) {
            ProtectionOverride protection_override{resize_buffers_fn, original_bytes->size(), PAGE_EXECUTE_READWRITE};

            memcpy(resize_buffers_fn, original_bytes->data(), original_bytes->size());

            spdlog::info("Resize buffers fixed");
        }

        if ((uintptr_t)resize_buffers_fn != (uintptr_t)&D3D12Hook::resize_buffers && g_resize_buffers_depth == 1) {
            spdlog::info("Attempting to call the real resize buffers function");

            ++g_resize_buffers_depth;
            const auto result = resize_buffers_fn(swap_chain, buffer_count, width, height, new_format, swap_chain_flags);
            --g_resize_buffers_depth;

            if (result != S_OK) {
                spdlog::error("Resize buffers failed: {:x}", result);
            }

            return result;
        } else {
            spdlog::info("Just returning S_OK");
            return S_OK;
        }
    }

    if (d3d12->m_on_resize_buffers) {
        d3d12->m_on_resize_buffers(*d3d12);
    }

    ++g_resize_buffers_depth;

    auto* const redirect = D3D12Hook::s_swap_redirect.load();
    if (redirect != nullptr) redirect->before_resize();
    const auto result = resize_buffers_fn(swap_chain, buffer_count, width, height, new_format, swap_chain_flags);
    if (redirect != nullptr) redirect->after_resize(result);
    
    if (result != S_OK) {
        spdlog::error("Resize buffers failed: {:x}", result);
    }

    --g_resize_buffers_depth;

    return result;
}

thread_local int32_t g_resize_target_depth = 0;

HRESULT WINAPI D3D12Hook::resize_target(IDXGISwapChain3* swap_chain, const DXGI_MODE_DESC* new_target_parameters) {
    while (g_framework == nullptr) {
        std::this_thread::yield();
    }

    std::scoped_lock _{g_framework->get_hook_monitor_mutex()};

    spdlog::info("D3D12 resize target called");
    spdlog::info(" Parameters: new_target_parameters {:x}", (uintptr_t)new_target_parameters);

    // Walk the callstack and print out module names
    try {
        std::string callstack_str{};
        for (const auto& entry : std::stacktrace::current()) {
            //spdlog::info(" {}", entry.description());
            callstack_str += entry.description() + "\n";
        }

        spdlog::info("callstack: \n{}", callstack_str); // because this can be running on a different thread and get garbled in the middle of the log
    } catch (const std::exception& e) {
        spdlog::error("Failed to print callstack: {}", e.what());
    } catch(...) {
        spdlog::error("Failed to print callstack: unknown exception");
    }

    auto d3d12 = g_d3d12_hook;
    //auto resize_target_fn = d3d12->m_resize_target_hook->get_original<decltype(D3D12Hook::resize_target)*>();

    HWND swapchain_wnd{nullptr};
    swap_chain->GetHwnd(&swapchain_wnd);

    /*if (WindowFilter::get().is_filtered(swapchain_wnd)) {
        return resize_target_fn(swap_chain, new_target_parameters);
    }*/

    auto resize_target_fn = d3d12->m_swapchain_hook->get_method<decltype(D3D12Hook::resize_target)*>(14);

    d3d12->m_render_width = new_target_parameters->Width;
    d3d12->m_render_height = new_target_parameters->Height;

    // Restore the original code to the resize_buffers function.
    if (g_resize_target_depth > 0) {
        auto original_bytes = utility::get_original_bytes(Address{resize_target_fn});

        if (original_bytes) {
            ProtectionOverride protection_override{resize_target_fn, original_bytes->size(), PAGE_EXECUTE_READWRITE};

            memcpy(resize_target_fn, original_bytes->data(), original_bytes->size());

            spdlog::info("Resize target fixed");
        }

        if ((uintptr_t)resize_target_fn != (uintptr_t)&D3D12Hook::resize_target && g_resize_target_depth == 1) {
            spdlog::info("Attempting to call the real resize target function");

            ++g_resize_target_depth;
            const auto result = resize_target_fn(swap_chain, new_target_parameters);
            --g_resize_target_depth;

            if (result != S_OK) {
                spdlog::error("Resize target failed: {:x}", result);
            }

            return result;
        } else {
            spdlog::info("Just returning S_OK");
            return S_OK;
        }
    }

    if (d3d12->m_on_resize_target) {
        d3d12->m_on_resize_target(*d3d12);
    }

    ++g_resize_target_depth;

    const auto result = resize_target_fn(swap_chain, new_target_parameters);
    
    if (result != S_OK) {
        spdlog::error("Resize target failed: {:x}", result);
    }

    --g_resize_target_depth;

    return result;
}
