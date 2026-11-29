#pragma once

// Yoidgen present thread (stage 3, step 1: pass-through).
//
// The game renders into proxy back buffers that we hand out from the swapchain's GetBuffer /
// GetCurrentBackBufferIndex. Its Present only queues the frame; our own thread waits until the frame's GPU work
// is done, copies the proxy into the swapchain's real back buffer and presents it. Later steps put the warp and
// the generated frames on this thread, timed from when each real frame is actually finished.
//
// The game only fetches its back buffers when the swapchain is created or resized, so switching on (or off)
// takes effect at the next ResizeBuffers (change the window mode or resolution once).

#include <cstdint>
#include <string>

struct ID3D12Resource;

namespace yoidgen_present {
struct Stats {
    bool wanted{false};
    bool live{false};
    bool wait_gpu{true};
    uint32_t buffers{0};
    uint32_t format{0};
    uint64_t presented{0};
    uint64_t dropped{0};       // frames skipped (resize, generation change)
    uint64_t game_waits{0};    // game Present calls that had to wait for a free proxy
    uint64_t wait_timeouts{0};
    uint64_t failures{0};
    double game_interval_ms{0};      // between the game's Present calls
    double game_interval_max_ms{0};  // worst over the last second
    uint32_t sc_flags{0};            // swapchain creation flags (0x40 = frame latency waitable object)
    uint32_t max_latency{0};         // its maximum frame latency (waitable swapchains)
    bool skip_gen_present{false};
    // refresh guard / output pacing readout (gameplay only)
    double refresh_ms{0};
    bool guard{true};
    uint64_t held{0};          // presents held back so they would not come faster than one refresh
    double held_ms{0};         // average hold of those
    double min_gap_ms{0};      // shortest gap between presents, last second
    uint64_t fast_total{0};    // gaps shorter than one refresh (would meet V-Sync)
    uint64_t fast_last_s{0};
    // even pacing
    bool pacing{false};
    double pace_interval_ms{0};
    double pace_hold_ms{0};     // average hold of a real frame to its beat
    double pace_slack_ms{0};    // recent 5th percentile of how early real frames were ready for their beat
    double limiter_lead_ms{0};  // limiter following the beat: frames start this long before their beat (0 = not following)
    uint64_t pace_late{0};      // real frames that missed their beat (shown at once; the beat moves later)
    uint64_t real_lead_waits{0};   // real frames whose warp waited for (beat - lead): timed mouse sample
    uint64_t caught_up{0};      // real frames shown at once because the next one was already done (catching up)
    double present_call_max_ms{0};  // longest Present call, last second
    double gpu_ms{0};          // game Present call -> its GPU work finished
    double handoff_ms{0};      // game Present call -> our Present call
    double present_call_ms{0}; // time spent inside the real Present
    double interval_ms{0};     // between our presents
    double interval_max_ms{0}; // worst gap over the last second
    double game_wait_ms{0};    // game blocked waiting for a free proxy (average over all frames)
    // generated frames (step 3)
    uint64_t gen_presented{0};
    uint64_t gen_skipped{0};   // dropped because the next real frame was ready first
    uint64_t real_unready{0};  // real frames whose GPU work was not done at their Present (flip later than the beat)
    uint64_t gen_unready{0};   // generated frames whose GPU work was not done at their Present (rendered ahead too late)
    double real_interval_ms{0};  // between real frames reaching the screen
    double rg_ms{0};           // real -> first generated present
    double gr_ms{0};           // last generated -> next real present
    double gen_late_ms{0};     // generated present vs its target time
    double lag_real_ms{0};     // real frame: Present -> its GPU work done
    double lag_gen_ms{0};      // generated frame: Present -> its GPU work done
    // flips (DXGI frame statistics): when our presents actually reached the screen
    double flip_real_ms{0};    // real frame: Present call -> on screen
    double flip_gen_ms{0};     // generated frame: Present call -> on screen
    uint64_t flip_late_real{0}, flip_late_gen{0};   // on screen more than 1.5 ms after their Present
    uint64_t flip_samples{0};
    double gap_rg_ms{0}, gap_rg_dev{0};   // on screen: real -> next generated (mean, mean deviation)
    double gap_gr_ms{0}, gap_gr_dev{0};   // on screen: generated -> next real
    // DLSS-G gate: the game's next present held until our generated frames are queued
    bool sl_gate{true};
    uint64_t sl_gate_waits{0};
    uint64_t gpu_hold_windows{0};   // generated frames with the game's GPU work held around their flip
    uint64_t sl_gate_timeouts{0};
    double sl_gate_ms{0};      // average hold
    double sl_gate_recent_ms{0};   // recent hold per game frame (0 when the game arrives after the generated frame)
    double pj_real_ms{0}, pj_real_p90{0};   // our Present call -> its GPU work ran (DXGI's own command list)
    double pj_gen_ms{0}, pj_gen_p90{0};
    double flip_first_ms{0};
    uint64_t two_stage_early{0};   // generated frames whose heavy part ran right after the real frame
    uint64_t held_presents{0};     // present ahead: presents held on the GPU until their time
    double rel_late_ms{0};         // ... released this late on average
    uint64_t rel_late_over{0};     // ... released more than 0.1 ms late
    uint64_t real_spun{0};         // real frames presented behind a GPU spin
    std::string status{"off"};
};

// Step 2+: the frame itself is produced on the present thread (warp from Yoidgen's snapshots of the game's inputs).
struct FrameHandler {
    virtual ~FrameHandler() = default;
    // Called on the present thread once the game's frame in `proxy` is finished on the GPU. Record and submit
    // whatever ends up in `real_bb` (the swapchain's current buffer, in PRESENT state before and after).
    // Return false to have the plain copy done instead.
    virtual bool present_frame(uint32_t slot, ID3D12Resource* proxy, ID3D12Resource* real_bb) = 0;
    virtual void after_present(uint32_t slot, double t_present) = 0;
    // generated frames after each real frame (0 = none), and how early to start one before its display time
    virtual int generated_frames() = 0;
    virtual int nogen_reason() { return 0; }   // why generated_frames() returned 0 (present log 'X' rows)
    virtual double gen_lead_s() = 0;
    // timed mouse sample: start a real frame's warp only this long before its pacing beat (0 = at once, as before)
    virtual double real_lead_s() { return 0.0; }
    // k-th of (mult - 1) generated frames: warp the last real frame's inputs into real_bb (PRESENT before/after)
    virtual bool present_generated(int k, int mult, ID3D12Resource* real_bb) = 0;
    // Optional first half of generated frame k, called right after the real frame's Present: its heavy part (the
    // learned heal) while the GPU is otherwise idle. present_generated then only warps and applies it. True if done.
    virtual bool prepare_generated(int k, int mult, ID3D12Resource* real_bb) { return false; }
    // Optional: a GPU spin of about `seconds` on the swapchain's queue, submitted right before a real frame's Present
    // (the present waits behind it, so the GPU is busy up to the flip). Returns the length submitted, <= 0 if none.
    virtual double gpu_spin(double seconds) { return -1.0; }
    virtual void after_generated(int k, double t_present) = 0;
};
void set_frame_handler(FrameHandler* h);
uint32_t current_slot();    // the proxy the game renders into now (meaningful while live)
uint32_t slot_count();

void set_wanted(bool on);   // takes effect at the next ResizeBuffers
void set_wait_for_gpu(bool on);
void set_skip_gen_present(bool on);
void set_flip_meter(int mode);   // experiment: 0 off, 1 batch of 1 per present, 2 batch = multiplier per real frame (no waits)
int flip_meter();
void set_flight(bool on);   // the flight recorder (60 s ring + flip watcher): extra diagnostics only
void set_flip_watch(bool on);   // diagnostic for Ctrl+F1: poll what reached the screen (~1 ms) - port_flight_flips_edit.py
bool flip_watch();
void set_max_frame_latency(uint32_t n);
void set_refresh_period(double s);   // the display's refresh period (0 = unknown)
void set_refresh_guard(bool on);
void set_passthrough(bool on);   // DLSS-G compare: frames straight through, no pacing / holds
void set_uncapped(bool on);   // testing: present without V-Sync, tearing allowed (output beyond the display's refresh)
void set_sl_gate(bool on);
void set_flip_first(bool on);   // gate: let the game go only after the generated frame's present ran on the GPU
void set_limiter_follow(bool on, double margin_s);   // the limiter starts frames a steered lead before the beat
void set_beat_creep(bool on);
void set_gpu_hold(double ms);   // experiment: the game's new GPU work waits from this long before each generated flip until it ran   // the beat creeps back towards its schedule after a late frame moved it later
void set_anchor_beat(bool on);  // generated frames stay on the beat when their real frame missed it
void set_two_stage(bool on);    // the generated frame's heavy part right after the real frame (prepare_generated)
void set_real_after_done(bool on);   // Present real frames once their warp is done on the GPU
void set_present_ahead(double ms);   // call Present this long before the frame's time, held on the GPU until then (0 = off)
void set_present_ahead_gen(bool on); // ... generated frames too (otherwise real frames only)
void set_real_spin(double spin_ms, double flip_delay_ms);   // real frames: GPU spin before the present, flip at slot + delay
void start_present_log(double delay_s, double secs);
void dump_flight_log();   // write the last 60 s of present-log rows (kept all the time) to yoidgen_flight_log_HHMMSS.csv   // log every present (due / called / released / ran) to a CSV
std::string present_log_status();
// Even pacing: real frames are shown on a steady beat of this interval (the game's limiter interval), generated
// frames evenly between. 0 = off (real frames are shown as soon as they are done).
void set_pacing(double real_interval_s);     // never present sooner than one refresh after the previous present   // test: the swapchain's frame latency (waitable swapchains)   // test: render generated frames but do not present them
bool live();
bool fg_release_ok();
double next_real_slot();   // present thread only: the beat the next real frame will be held to (now_s clock), 0 without pacing   // DLSS-G may free its memory: no switch of the present thread is pending or just happened
Stats stats();
void proxy_info(uint32_t& count, uint64_t& width, uint32_t& height, uint32_t& format);   // the proxy back buffers (count 0: none)
}
