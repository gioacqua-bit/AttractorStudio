# Attractor Studio

A GPU renderer for 3D strange attractors, built as a successor to
Chaoscope 0.3.1 (2006). Orbits are iterated as a parallel ensemble in wgpu
compute shaders and accumulated into a density image, then tone-mapped with
adaptive density estimation and perceptual (OKLab) gradients.

Status: milestones **M0–M6** from the design document: core engine, six render
modes (Gas, Light, Liquid, Plasma, Solid, Volumetric), an interactive viewer
with live particle animation, keyframed video export, GPU parameter search with
a gallery, and an equation editor in the viewer.

## Install (Windows)

Download from the repository's **Releases** page:

- `AttractorStudio-<version>-windows-x64-setup.exe`: installer. Installs for
  the current user without administrator rights (or for all users, if chosen),
  adds a Start-menu entry, optionally adds `attractor.exe` to PATH, and
  uninstalls from *Settings → Apps*.
- `AttractorStudio-<version>-windows-x64-portable.zip`: the same files; unzip
  anywhere and run `attractor-studio.exe`.

Requirements: 64-bit Windows 10 or 11 and a GPU with DirectX 12 or Vulkan
(current drivers). The binaries are not code-signed, so SmartScreen may warn on
first launch (*More info → Run anyway*); `SHA256SUMS.txt` on the release page
lists the checksums.

Video export needs ffmpeg: `winget install Gyan.FFmpeg`, or put `ffmpeg.exe`
next to `attractor.exe`.

## Build from source

Requires Rust 1.88 or newer (edition 2024).

```sh
cargo build --release
```

On Windows install Rust with rustup and the MSVC toolchain (Visual Studio Build
Tools). wgpu picks DX12 or Vulkan automatically; Intel Iris Xe works with either.
`cargo build --profile dist` builds the optimised binaries used for releases.

## Viewer

```sh
attractor-studio examples/aizawa_custom.toml          # progressive render
attractor-studio examples/lorenz.toml --animate        # live particle animation
attractor-studio project.csproj --mode plasma
attractor-studio examples/lorenz.toml --animate --scatter --particles 65536
```

- **Render**: accumulates until the iteration budget, refining every frame.
- **Animate**: particles advance a few steps per frame; the image decays, so
  motion shows as trails. *Scatter particles* fills a box around the attractor
  and shows orbits collapsing onto it.
- Mouse: drag to rotate, right-drag to pan, wheel to zoom, double-click to refit.
- Side panel: mode, parameters (live: the image updates while you drag),
  exposure, gamma, white level, gradient, colour attributes, opacity, haze.
- *Open…* reads `.toml` projects and Chaoscope `.csproj` files (or type a path
  and press Enter). *Save PNG…* writes the current accumulation with full
  offline processing (density estimation); *Save project…* writes the settings
  as TOML.

The display is tone-mapped on the GPU from GPU-side statistics, so frames need
no CPU readback.

## Search

Tests thousands of parameter sets at once on the GPU and keeps the chaotic,
space-filling ones:

```sh
attractor search examples/pickover.toml -o found --count 16384 --keep 12 --randomness 0.3
```

writes `found/pickover_01.toml …` (ready to render or animate), a 240×180
preview of each and `found/gallery.png`. In the viewer: *Search* panel or F3;
click a thumbnail to use it, *Previous* / *Next* step through the ones picked.

1. Candidates: every continuous parameter perturbed by
   `randomness·(|p| + 0.2)·U(−1, 1)`; discrete ones (Chaotic Flow operand codes,
   Icon degree, Julia level) are kept, so all candidates share one compiled
   kernel.
2. GPU measure, one thread per candidate in f32: 1,000 transient steps, then
   4,000 steps carrying a tangent vector (forward-mode J·v, generated from the
   equation) for the largest Lyapunov exponent λ, and occupancy of a 16×16 grid
   in each of the three coordinate projections (*fill*).
3. Keep λ > 0.001 per iteration and fill > 0.03; rank by fill; reorder so that
   early picks are at least `randomness/2` apart in parameter space.
4. Each pick is re-checked in f64 on the CPU (bounded, λ > 0.001) before it is
   shown.

On llvmpipe, 16,384 candidates take 0.3–2.7 s on the GPU, and the 8–12 previews
take 1–2 s more.

## Equation editor

The viewer's *Equation editor* panel: *Load current* shows the source of the
current equation (a built-in family appears as its equivalent in the equation
language); *Compile & use* replaces the equation with the edited source. The
result becomes a `custom` family. Parameters that keep their names keep their
values. Errors show the line number. After compiling, the status line reports
the Lyapunov exponent at the current values and whether the orbit is chaotic,
collapses or escapes.

## Video

A project with a `[timeline]` renders to video:

```sh
attractor validate examples/lorenz_sweep.toml        # is the parameter path chaotic throughout?
attractor video examples/lorenz_sweep.toml --codec x265          # software HEVC, 10-bit
attractor video examples/lorenz_sweep.toml --codec qsv           # Intel Quick Sync HEVC
attractor video examples/lorenz_sweep.toml --codec av1           # SVT-AV1: smallest files
attractor video project.toml --png-dir frames/                   # 16-bit PNG frames instead
```

- **Motion blur**: each frame's iterations are spread over `subframes` instants
  within the `shutter` fraction of the frame interval.
- **Exposure stabilisation**: a quarter-size pre-pass measures each frame's
  white and mean levels; they are smoothed over 0.5 s and fixed for the full
  render. On the example this cut frame-to-frame flicker from 4.4% to 0.7% of
  mean brightness. `--no-stabilize` turns it off.
- **Resumable**: frames are encoded in segments of 60 (`--segment`) kept in
  `<output>.parts/`; a rerun skips finished segments, then joins them without
  re-encoding. `--start` / `--end` render a frame range.
- **Quality**: `--quality` sets CRF (x265 default 20, av1 default 30) or
  `global_quality` for qsv (default 22). Output is 10-bit BT.709.
- Particles persist from frame to frame, so noise is correlated in time.
- Framing is fixed for the whole video: fitted to orbits sampled along the
  timeline, as a bounding sphere when the camera rotates.

Requires ffmpeg on the PATH (or `--ffmpeg <path>`).

In the viewer, the *Timeline* panel scrubs and plays the timeline, keys the
current parameters or camera at the current time, checks the path (green/red
strip under the slider) and starts an export with the chosen codec, at the
size and iterations per frame set under *Video export* (the frame count and
total iterations are shown there): it asks
for the video file, writes the project and a log (`.toml`, `.log`) beside it
and shows the encoder's progress in the status line.

## Command line

```sh
# Render a project to a 16-bit PNG
attractor render examples/aizawa_custom.toml -o aizawa.png

# Render a Chaoscope project directly, or convert it
attractor render lorenz.csproj --iterations 5e8 --gradient ember
attractor import lorenz.csproj -o lorenz.toml

# Measure throughput on this GPU (the M0 gate)
attractor bench examples/pickover.toml --seconds 10

# Compare the GPU (f32) density with the CPU (f64) reference
attractor check examples/pickover.toml

# Parameter search: projects, previews, gallery.png
attractor search examples/pickover.toml -o found

# Equation source, largest Lyapunov exponent, extent
attractor analyze examples/icon_halloween.toml

attractor families
```

Useful `render` options: `--mode` (gas, light, liquid, plasma), `--width`,
`--height`, `--iterations`, `--gradient` (mono, ember, ice, nebula, spectral),
`--no-de` (disable density estimation), `--png8`, `--chaoscope-look`
(Chaoscope's tone curve for imported projects).

## Render modes

| Mode | Per pixel on the GPU | Result |
| --- | --- | --- |
| Gas | density | log tone curve, gradient |
| Light | density + RGB of each sample's colour | colours add up (or hue from mean colour) |
| Liquid | density in 24 depth slices | front-to-back emission and absorption, gradient |
| Plasma | density + RGB in 12 depth slices | as Liquid, in colour |
| Solid | density in a 3D grid (256 voxels on the longest side) | ray-marched iso-surface: GGX highlights, soft shadows, ambient occlusion |
| Volumetric | density in a 3D grid | ray-marched scattering medium: shadows, Henyey–Greenstein phase, density tint |

Sample colour = blend of gradient A and gradient B, each driven by an
attribute: orbit speed, turning angle, depth, height or radius (Chaoscope's
Light mode is speed + angle, added). Depth slices and grid resolution are
reduced automatically when a GPU's buffer limit would be exceeded.

Solid and Volumetric accumulate into a world-space grid, so in the viewer the
camera can rotate without discarding the accumulation. Per update the grid is
smoothed (separable Gaussian), its mean density measured, and light
transmittance computed on a coarse grid (64 on the longest side); each pixel
then marches the grid. Solid's iso level and Volumetric's density are relative
to the mean non-zero density, so settings carry across attractors.

## Project files

TOML. Only `[equation]` is required:

```toml
[equation]
family = "pickover"          # or chaotic_flow, icon, ifs, julia, lorenz, lorenz_84,
params = [1.0, 1.8, 0.71, 1.51]  # polynomial_a/b/c, polynomial_sprott, polynomial_func,
                             # unravel, custom
[camera]
rotation = [0.2, 0.3, 0.0, 0.93]  # quaternion x, y, z, w
zoom = 1.0                        # 1 = fitted to the attractor
perspective = 0.0

[render]
width = 1920
height = 1080
iterations = 1e9
particles = 262144
gradient = "ice"
# stops = [[0.0, 0, 0, 0], [1.0, 1, 1, 1]]   # explicit gradient: position, sRGB

[render.tone]
curve = "log"            # or "chaoscope"
exposure = 1.0
gamma = 1.0
white_quantile = 0.999   # or white = <fixed density> for flicker-free sequences

[render.density_estimation]
enabled = true
max_sigma = 3.0
alpha = 0.4

[render.color]           # Light and Plasma
attr_a = "speed"         # speed, angle, depth, height, radius
gradient_a = "chaoscope_speed"
attr_b = "angle"
gradient_b = "chaoscope_angle"
blend = "add"            # add, multiply, mix
composite = "sum"        # sum, mean

[render.volume]          # Liquid and Plasma
opacity = 4.0            # optical depth at the white density level
depth_bins = 24
haze = 0.0

grid = 256               # Solid / Volumetric: voxels on the grid's longest side

[render.surface]         # Solid
iso = 1.0                # iso level, x mean non-zero density
smoothing = 1.2          # voxels
roughness = 0.3
diffuse = [0.85, 0.82, 0.78]
secondary = [0.55, 0.28, 0.22]   # parts turned away from the light
specular = [1.0, 1.0, 1.0]
ambient = [0.22, 0.23, 0.27]
background = [0.006, 0.006, 0.008]
light = [-0.5, 0.7, 0.6]          # towards the light, view space (x right, y up, z to viewer)
light_color = [1.3, 1.26, 1.2]
shadow = 0.2
occlusion = 0.35

[render.medium]          # Volumetric
density = 0.08           # extinction per voxel at the mean density
albedo = 0.9
anisotropy = 0.4         # Henyey-Greenstein g
smoothing = 0.8
tint = true              # colour by local density through the gradient
light = [-0.4, 0.6, -0.7]
light_color = [3.0, 2.85, 2.6]

[timeline]               # video
fps = 30
duration = 6             # seconds
shutter = 0.5            # motion blur: fraction of the frame interval
subframes = 4

[[timeline.tracks]]
target = "param:b"       # param:<name or index>, camera.rotation (quaternion),
                         # camera.yaw, camera.pitch (degrees), camera.zoom,
                         # camera.perspective, tone.exposure, tone.gamma,
                         # volume.opacity, volume.haze
keys = [{ t = 0, v = [28.0] }, { t = 6, v = [45.0], ease = "smooth" }]  # smooth, linear, step
```

Family options: `ifs` takes `matrices = 2..8` and `coefficients = true|false`;
`polynomial_sprott` takes `order = 1..6`; `polynomial_func` takes
`function = "abs" | "power" | "sin"`; `custom` takes `source = """..."""`.

## Equation language

One step of a map on the state `(x, y, z, w)`:

```text
param a, b, c, d, e, f, dt
let dx = (z - b)*x - d*y          # locals, evaluated in order
let dy = d*x + (z - b)*y
let dz = c + a*z - z^3/3 - (x*x + y*y)*(1 + e*z) + f*z*x^3
x' = x + dt*dx                    # every right-hand side sees the old state
y' = y + dt*dy
z' = z + dt*dz
plot = (x, y, z)                  # optional: the point drawn
```

Names: `x y z w` (state), `u` (uniform random number per step, for IFS-like
maps), `pi`, parameters, locals. Operators `+ - * / ^`; functions `sin cos tan
tanh exp ln sqrt abs floor sign atan2 min max pow`; `if(a < b, then, else)`
with `< > <= >= == !=`. A line that starts or ends with a binary operator or
a comma continues the previous statement. The same source compiles to WGSL for the GPU, to an f64
evaluator for the CPU reference, and to forward-mode derivatives for the
Lyapunov exponent. All 13 built-in families are generated in this language
(`crates/core/src/families.rs`).

## Layout

| Crate | Content |
| --- | --- |
| `crates/core` | Equation language (`expr`, `eval`, `wgsl`), families, CPU f64 reference and Lyapunov exponent (`reference`), camera fitting, tone mapping, project format, Chaoscope import, scene preparation |
| `crates/gpu` | wgpu ensemble renderer: `ensemble.wgsl` (iterate, per-sample colour, bilinear fixed-point splat into depth bins, fold, decay), `display.wgsl` (tile statistics, reduction, compositing, tone mapping to a texture), `volume.wgsl` (3D grid blur, shadows, Solid and Volumetric), `search.wgsl` (per-candidate Lyapunov exponent and occupancy), `thumbs.rs` (search previews) |
| `crates/cli` | The `attractor` command |
| `crates/app` | The `attractor-studio` viewer (eframe/egui on the same wgpu device) |

Pipeline: project → equation compiled → CPU f64 reference orbit (transient
20,000 steps, then 65,536 states 32 steps apart) → seeds and fitted view →
GPU ensemble (each particle starts on a seed, escapes respawn on a seed) →
density → adaptive density estimation (scatter, mass-conserving) → tone curve →
OKLab gradient → PNG.

## Verification

- 33 tests (`cargo test`): GPU search Lyapunov exponent against the CPU f64
  value (Lorenz, Pickover, Icon, a custom Hénon map using `min max sqrt if floor
  tanh`; within 15%), search candidates keep discrete parameters, diversity
  reordering, continuation lines; the 3D grid keeps the samples' total weight and both
  volume modes produce lit images; timeline interpolation (keys hit, slope continuous
  at inner keys, yaw composition), parser, Jacobian against finite differences, Lorenz
  Lyapunov exponent (0.9 per unit time), family parameter counts, project round
  trip, Chaoscope import, density-estimation mass conservation, compositing
  limits (opaque front hides back; zero opacity gives density), and GPU tests:
  density mass within 3% of samples drawn, GPU vs CPU within sampling noise,
  identical total density in all four modes, the live display producing an
  image in every mode.
- `attractor check` on the Chaoscope sample of every family: the GPU f32
  density differs from the CPU f64 density by 1.0–1.9× the CPU-vs-CPU sampling
  noise (total-variation distance on a 192² histogram). No family showed a
  precision failure at that resolution.
- Chaoscope's 44 sample projects: 41 render. Side-by-side with the pictures in
  Chaoscope's manual, Icon, Polynomial Sprott, Polynomial Function (sin),
  Chaotic Flow and Pickover match in shape.

## Known gaps

- **IFS transform form**: the composition of rotation, scale and shear used by
  Chaoscope is not recovered; imported IFS projects render as a different IFS.
  The raw-coefficient form (`coefficients = true`) is exact.
- **Quaternion Julia**: rendered by random inverse iteration in 4D and sliced
  by `phi`; Chaoscope's construction differs and its pictures are not
  reproduced. `level` is ignored.
- **Unravel**: 3 of 7 samples collapse to a point under the reading used.
- Formula readings chosen from the manual's images (each noted in
  `families.rs`): Icon `degree` is Field–Golubitsky's n; Polynomial Function
  power applies the exponent to the last |z| term; sin reads `P4·sin(P5·x + P6)`;
  Unravel updates its components in sequence.
- Throughput was measured only on llvmpipe (software Vulkan on 2 CPU cores):
  about 4.5·10⁷ iterations/s. Run `attractor bench` on the target GPU.
- Search ranks by projected occupancy, a cheap stand-in for the correlation
  dimension named in the design; it favours space-filling attractors over thin,
  intricate ones. Converting a built-in family to `custom` in the editor drops
  Chaoscope import compatibility for that project.
- Only numeric parameters can be animated; a timeline that changes an
  equation's structure (Chaotic Flow operand codes) is refused.
- The viewer frames the attractor at t = 0; video export frames the whole
  timeline.
- M5 simplifications against the design: the density grid is dense f32 (not
  sparse bricks at 16 bits), so 256 per side uses about 270 MB of GPU memory;
  Volumetric is single scattering plus an ambient term (no multi-bounce path
  tracing); one directional light (no area lights or environment map). The Quick Sync (`qsv`) codec path is untested (no Intel GPU here).

## Roadmap

Done: M0 prototype · M1 core engine · M2 Light, Liquid, Plasma · M3 viewer and
live animation · M4 timeline and video export · M5 density volume, Solid and
Volumetric · M6 GPU search gallery and equation editor. All milestones of the
design document are implemented; remaining work is the list of known gaps and
measurements on the target laptop.

## Repository and releases

- `.github/workflows/ci.yml`: on every push and pull request: formatting,
  clippy (`-D warnings`) and all tests on Linux (GPU tests on software Vulkan),
  and clippy, core tests and a release build on Windows.
- `.github/workflows/release.yml`: on a tag `v<version>`: builds the Windows
  binaries, generates `THIRD-PARTY-LICENSES.html` with cargo-about
  (`installer/about.toml`), builds the installer with Inno Setup
  (`installer/attractor-studio.iss`) and a portable zip, and publishes them as a
  GitHub release. Run it manually from the *Actions* tab to get the same files
  as a workflow artifact without publishing.

To publish a release:

1. Set `version` in `Cargo.toml` (`[workspace.package]`) and add a section to
   `CHANGELOG.md`.
2. Commit, then `git tag v0.1.1` and `git push origin main v0.1.1`.

The tag must match the version in `Cargo.toml`; the workflow refuses otherwise.

## Licence

MIT OR Apache-2.0, at your option.
