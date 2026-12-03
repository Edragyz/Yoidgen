# Yoidgen

**Input-driven frame extrapolation for RESIDENT EVIL requiem**, built into a fork of [REFramework](https://github.com/praydog/REFramework).

Frame generation usually waits for two finished frames and fills in the frame between them, which adds latency. Yoidgen does the opposite. It takes the newest finished frame and **warps it to your newest mouse or controller input**, so generated frames show where you are looking *now*. This means game logic and animations are shown ASAP instead of being stuck behind a 1/2 frametime delay like they are with interpolation. For a 60hz input this saves 8.34ms of display-side latency that latewarping cannot recover. Gaps the warp opens are filled from the frame's own history. It can also **late-warp** the game's real frames to newer input just before they are shown, like Nvidia's Reflex 2.

> **Status: beta.** RE9 only. Expect rough edges; [known issues](#known-issues) are listed below.

## Requirements

- Windows 10 or 11
- **NVIDIA RTX 40 or 50 series.** DLSS Frame Generation must be available in the game: Yoidgen reads the frame buffers the game prepares for it. (Third-party frame generation unlockers are untested for RTX 20/30 but may work.)
- **RTX 50:** frames are paced by the display hardware (flip metering). **RTX 40:** software pacing, tuned for 60 fps x2. Recently Hardware FLIP Metering on 50-series has been criticized as unnecessary but, until extrapolation is integrated natively, this is a very necessary component of Yoidgen. Without it generated frames flip during GPU work and always get shown late. In theory a dual-GPU setup avoids this flip problem just as well.
- The game in **borderless window** or **windowed** mode.

## Install

1. Download the latest release.
2. Copy `dinput8.dll` and all the `yoidgen_*` files into the game folder, next to `re9.exe`.
   This `dinput8.dll` **is** REFramework, with Yoidgen added. It replaces any REFramework you already have.
3. Start the game and turn **DLSS Frame Generation on** in its graphics settings. Yoidgen holds it off while Yoidgen runs, and gives it back when you switch Yoidgen off.

**Uninstall:** delete `dinput8.dll` and the `yoidgen_*` files from the game folder.

## First start

- Open the REFramework menu (**Insert**) and find the **Yoidgen** section.
- Yoidgen presents frames from its own thread. About 10 s after the game starts it switches that thread on by itself: you will see the window mode flip once or twice (it sends **Alt+Enter**). If that is turned off, press Alt+Enter twice yourself.
- Press **F10** to switch Yoidgen on. Every start begins with Yoidgen off, so the game always launches untouched.

## Modes

| Mode | Key | What it does |
|---|---|---|
| Input-driven generation *(recommended)* | F3 | Generated frames carry your camera input: low latency and high quality |
| Late warp + input-driven generation *(experimental)* | F2 | The most responsive mode |
| Late warp only | unbound | Real frames turn toward newer input; no generated frames |
| Late warp + motion-continuation generation *(experimental)* | – | Late warp's benefit at a higher output frame rate |
| Motion-continuation generation *(fallback)* | – | Generated frames continue the last motion: more responsive than DLSS-G, the highest image quality, more latency than input-driven |

Pressing a mode's key again switches it off. **Auto mode by camera** can pick one mode for third person and another for first person.

Late warp and frame generation are separate costs that stack, and both grow with how much of the screen the warp has to fill (faster turns, wider overscan).

## Settings

- **Settings baseline** saves your whole setup (including quality and performance settings) and restores it, or goes back to the developer's baseline.
- **Overscan** renders a margin around the screen for the warp to use. A wider margin means fewer filled edges but a softer centre.
- **Frame cap / dynamic cap**: the output cap defaults to just under your display's refresh rate. The dynamic cap lowers the game's rate when frames miss their schedule, and backs off at once at 95 % GPU use.
- **Keys**: every key can be rebound.
- **Quality & performance**: some of these are necessary, others you can judge for yourself.
- **Extra diagnostics**: tests, dumps, logs and experiments. Logging only runs while this is ticked.

## To compare with DLSS-G

1. Choose the Yoidgen mode to compare, and set a matching multiplier for DLSS-G in the game's settings.
2. Set an in-game frame rate cap at the input frame rate you want to multiply. Make sure Yoidgen's cap is input x multiplier or higher.
3. Press **F10**. Yoidgen off means the game's own DLSS-G runs; on means Yoidgen. One press switches between them.

## Known issues

- **Overlays** (NVIDIA overlay, PresentMon's overlay and similar) can force the desktop compositor into the picture, which can occasionally cause performance monitoring tools to miss frames in their metrics, image quality and smoothness should be untouched by this issue. Turn them off while playing to be sure.
- **RTX 40 / software pacing** was tuned for 60 fps x2. Other rates may pace less evenly. (This can be improved but hardware pacing was the easier solution)
- **Dynamic overscan** (off by default) may show occasional crop judder, though I believe it may work correctly in the current build. Try it out for yourself.
- While the **REFramework menu** is open, generation pauses and cropping may break entirely. Judge the image with the REFramework UI closed.
- Areas revealed right beside a moving character (behind Leon in fast turns) are filled from history and edge fill, not the real surface. (Mitigating the visibility of these voids is an ongoing effort)

## Development

- How Yoidgen works, and everything tried, failed and dreamt up along the way: *the development document (coming)*.
- Building: the same as REFramework, see [COMPILING.md](COMPILING.md). Yoidgen's code is in `src/mods/Yoidgen*` with small hooks in `src/D3D12Hook.*`.

## Credits and license

- [REFramework](https://github.com/praydog/REFramework) by praydog and contributors, MIT license. For REFramework's own features, scripting and VR, see the upstream project.
- NVIDIA Streamline SDK headers (`src/mods/yoidgen_sl`), MIT license.
- Yoidgen is released under the same MIT license ([LICENSE](LICENSE)).
