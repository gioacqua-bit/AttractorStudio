// Orbit ensemble: one thread per orbit, K steps per dispatch, bilinear splat
// of each sample into a fixed-point (x256) atomic accumulator, folded into an
// f32 accumulator after every dispatch.
//
// Accumulator layout: [pixel][depth bin][channel]; channel 0 = density,
// channels 1..3 = RGB of the sample colour (Light, Plasma).
//
// eq_step / eq_plot are generated from the equation language and appended.

struct Params { v: array<vec4<f32>, 64> };
struct Lut { c: array<vec4<f32>, 512> };   // gradient A (0..255), gradient B (256..511), linear RGB

struct View {
    r0: vec4<f32>,        // rotation rows (xyz)
    r1: vec4<f32>,
    r2: vec4<f32>,
    center: vec4<f32>,    // xyz
    proj: vec4<f32>,      // scale (px / unit), perspective, width, height
    ctl: vec4<u32>,       // steps per dispatch, particles, seeds, warm-up steps
    ctl2: vec4<f32>,      // escape radius^2, respawn jitter, depth z0, depth z1
    misc: vec4<u32>,      // values to fold, 4D flag, bins, channels
    attrs: vec4<u32>,     // attribute A, attribute B, blend, decay factor bits
    ranges: vec4<f32>,    // A lo, A hi, B lo, B hi
    grid: vec4<u32>,      // nx, ny, nz, 1 = splat into the 3D grid instead of the image
    grid_lo: vec4<f32>,   // world-space box corner
    grid_scale: vec4<f32>,// voxels per world unit, per axis
};

@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<uniform> view: View;
@group(0) @binding(2) var<storage, read_write> state: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> rng: array<vec2<u32>>;   // (pcg state, warm-up counter)
@group(0) @binding(4) var<storage, read> seeds: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> accum: array<f32>;
@group(0) @binding(7) var<storage, read_write> stats: array<atomic<u32>>; // [0] respawns
@group(0) @binding(8) var<uniform> lut: Lut;
@group(0) @binding(9) var<storage, read_write> aux: array<vec4<f32>>;     // per particle: previous point, previous displacement

fn pv(i: u32) -> f32 { return prm.v[i / 4u][i % 4u]; }

fn pcg(st: ptr<function, u32>) -> u32 {
    let old = *st;
    *st = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(st: ptr<function, u32>) -> f32 {
    return f32(pcg(st) >> 8u) * (1.0 / 16777216.0);
}

// True for NaN or infinity (bit test: robust under fast-math compilers).
fn not_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u;
}

fn to_view(p: vec3<f32>) -> vec3<f32> {
    let q = p - view.center.xyz;
    return vec3<f32>(dot(view.r0.xyz, q), dot(view.r1.xyz, q), dot(view.r2.xyz, q));
}

fn gradient(base: u32, t: f32) -> vec3<f32> {
    let x = clamp(t, 0.0, 1.0) * 255.0;
    let i = u32(floor(x));
    let j = min(i + 1u, 255u);
    return mix(lut.c[base + i].xyz, lut.c[base + j].xyz, x - f32(i));
}

fn sample_attr(kind: u32, p: vec3<f32>, v: vec3<f32>, speed: f32, angle: f32) -> f32 {
    switch kind {
        case 0u: { return speed; }
        case 1u: { return angle; }
        case 2u: { return v.z; }
        case 3u: { return v.y; }
        default: { return length(p - view.center.xyz); }
    }
}

fn add_fixed(i: u32, value: f32) {
    let q = u32(round(value));
    if (q != 0u) { atomicAdd(&hist[i], q); }
}

fn splat(v: vec3<f32>, col: vec3<f32>) {
    let scale = view.proj.x;
    let w = view.proj.z;
    let h = view.proj.w;
    var k = 1.0;
    if (view.proj.y > 0.0) {
        let d = 1.0 - view.proj.y * v.z * scale / h;
        if (d < 0.05) { return; }
        k = 1.0 / d;
    }
    let fx = w * 0.5 + v.x * scale * k - 0.5;
    let fy = h * 0.5 - v.y * scale * k - 0.5;
    let ix = floor(fx);
    let iy = floor(fy);
    if (!(ix >= 0.0 && iy >= 0.0 && ix + 1.0 < w && iy + 1.0 < h)) { return; }
    let tx = fx - ix;
    let ty = fy - iy;
    let bins = view.misc.z;
    let ch = view.misc.w;
    var bin = 0u;
    if (bins > 1u) {
        let t = (v.z - view.ctl2.z) / (view.ctl2.w - view.ctl2.z);
        bin = u32(clamp(t, 0.0, 0.99999) * f32(bins));
    }
    let wi = u32(w);
    let p00 = u32(iy) * wi + u32(ix);
    var pix = array<u32, 4>(p00, p00 + 1u, p00 + wi, p00 + wi + 1u);
    var wts = array<f32, 4>((1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty);
    for (var c = 0u; c < 4u; c++) {
        let wgt = wts[c] * 256.0;
        let base = (pix[c] * bins + bin) * ch;
        add_fixed(base, wgt);
        if (ch == 4u) {
            add_fixed(base + 1u, wgt * col.x);
            add_fixed(base + 2u, wgt * col.y);
            add_fixed(base + 3u, wgt * col.z);
        }
    }
}

// Trilinear splat of a world point into the density grid (voxel centres at i + 0.5).
fn splat3d(p: vec3<f32>) {
    let g = (p - view.grid_lo.xyz) * view.grid_scale.xyz - vec3<f32>(0.5);
    let i0 = floor(g);
    let d = vec3<f32>(view.grid.xyz);
    if (any(i0 < vec3<f32>(0.0)) || any(i0 + vec3<f32>(1.0) >= d)) { return; }
    let f = g - i0;
    let nx = view.grid.x;
    let nxy = view.grid.x * view.grid.y;
    let base = u32(i0.z) * nxy + u32(i0.y) * nx + u32(i0.x);
    for (var c = 0u; c < 8u; c++) {
        let ox = c & 1u;
        let oy = (c >> 1u) & 1u;
        let oz = (c >> 2u) & 1u;
        let wx = select(1.0 - f.x, f.x, ox == 1u);
        let wy = select(1.0 - f.y, f.y, oy == 1u);
        let wz = select(1.0 - f.z, f.z, oz == 1u);
        add_fixed(base + oz * nxy + oy * nx + ox, wx * wy * wz * 256.0);
    }
}

@compute @workgroup_size(64)
fn iterate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= view.ctl.y) { return; }
    var st = rng[i].x;
    var warm = rng[i].y;
    var s = state[i];
    let colored = view.misc.w == 4u;
    var prev_p = aux[2u * i].xyz;
    var prev_d = aux[2u * i + 1u].xyz;
    var have = u32(aux[2u * i].w);   // 0 = none, 1 = previous point, 2 = previous displacement too
    let steps = view.ctl.x;
    let four_d = view.misc.y != 0u;
    for (var k = 0u; k < steps; k++) {
        let u = rand01(&st);
        s = eq_step(s, u);
        let m = dot(s, s);
        if (not_finite(m) || m > view.ctl2.x) {
            let j = pcg(&st) % view.ctl.z;
            var jit = vec4<f32>(rand01(&st), rand01(&st), rand01(&st), rand01(&st)) - vec4<f32>(0.5);
            if (!four_d) { jit.w = 0.0; }
            s = seeds[j] + jit * view.ctl2.y;
            warm = view.ctl.w;
            have = 0u;
            atomicAdd(&stats[0], 1u);
            continue;
        }
        let p = eq_plot(s);
        var col = vec3<f32>(0.0);
        if (colored) {
            var speed = 0.0;
            var angle = 0.0;
            if (have >= 1u) {
                let d = p - prev_p;
                speed = length(d);
                if (have >= 2u) {
                    let c = dot(d, prev_d) / max(length(d) * length(prev_d), 1e-30);
                    angle = acos(clamp(c, -1.0, 1.0));
                }
                prev_d = d;
                have = 2u;
            } else {
                have = 1u;
            }
            prev_p = p;
            if (warm == 0u) {
                let v = to_view(p);
                let ta = (sample_attr(view.attrs.x, p, v, speed, angle) - view.ranges.x) / (view.ranges.y - view.ranges.x);
                let tb = (sample_attr(view.attrs.y, p, v, speed, angle) - view.ranges.z) / (view.ranges.w - view.ranges.z);
                let ca = gradient(0u, ta);
                let cb = gradient(256u, tb);
                switch view.attrs.z {
                    case 1u: { col = ca * cb; }
                    case 2u: { col = 0.5 * (ca + cb); }
                    default: { col = ca + cb; }
                }
                col = min(col, vec3<f32>(4.0));
            }
        }
        if (warm > 0u) {
            warm -= 1u;
            continue;
        }
        if (view.grid.w == 1u) {
            splat3d(p);
        } else {
            splat(to_view(p), col);
        }
    }
    state[i] = s;
    rng[i] = vec2<u32>(st, warm);
    if (colored) {
        aux[2u * i] = vec4<f32>(prev_p, f32(have));
        aux[2u * i + 1u] = vec4<f32>(prev_d, 0.0);
    }
}

@compute @workgroup_size(256)
fn fold(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= view.misc.x) { return; }
    let v = atomicExchange(&hist[i], 0u);
    if (v != 0u) {
        accum[i] = accum[i] + f32(v) * (1.0 / 256.0);
    }
}

// Multiply the accumulator by a factor (trails in the live viewer).
@compute @workgroup_size(256)
fn decay(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= view.misc.x) { return; }
    accum[i] = accum[i] * bitcast<f32>(view.attrs.w);
}
