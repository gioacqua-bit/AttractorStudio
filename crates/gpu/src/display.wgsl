// Live display: accumulator -> resolved radiance -> tone curve -> sRGB texture.
// Pass 1 (tiles): per 16x16 tile, sums of density and of radiance luminance.
// Pass 2 (reduce): one workgroup sums the tiles into `stats`.
// Pass 3 (tone): per pixel, using `stats` for exposure and opacity.

struct Disp {
    size: vec4<u32>,     // width, height, bins, channels
    tone: vec4<f32>,     // curve (0 log, 1 linear), exposure, gamma, white factor
    vol: vec4<f32>,      // opacity, haze, composite (0 sum, 1 mean), tiles x
    misc: vec4<u32>,     // tile count, -, -, -
};
struct Lut { c: array<vec4<f32>, 256> };

@group(0) @binding(0) var<uniform> disp: Disp;
@group(0) @binding(1) var<storage, read> acc: array<f32>;
@group(0) @binding(2) var<storage, read_write> tiles: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> stats: array<vec4<f32>>;   // [0] = (density sum, density count, lum sum, lum count)
@group(0) @binding(4) var<uniform> lut: Lut;
@group(0) @binding(5) var out_tex: texture_storage_2d<rgba8unorm, write>;

fn lum(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }

fn mean_density() -> f32 {
    let s = stats[0];
    return select(1.0, s.x / s.y, s.y > 0.0);
}

// Radiance (rgb; mono modes replicate) and total density of pixel p.
fn resolve(p: u32) -> vec4<f32> {
    let bins = disp.size.z;
    let ch = disp.size.w;
    if (bins == 1u) {
        let d = acc[p * ch];
        if (ch == 1u) { return vec4<f32>(d, d, d, d); }
        var c = vec3<f32>(acc[p * 4u + 1u], acc[p * 4u + 2u], acc[p * 4u + 3u]);
        if (disp.vol.z > 0.5) {
            let y = lum(c);
            c = select(vec3<f32>(0.0), c * (d / y), y > 0.0);
        }
        return vec4<f32>(c, d);
    }
    // Front-to-back emission-absorption; bin bins-1 is nearest.
    let sigma = disp.vol.x / max(mean_density() * disp.tone.w, 1e-30);
    var t = 1.0;
    var e = vec3<f32>(0.0);
    var total = 0.0;
    for (var k = 0u; k < bins; k++) {
        let b = bins - 1u - k;
        let base = (p * bins + b) * ch;
        let n = acc[base];
        total += n;
        if (n <= 0.0 || t < 1e-4) { continue; }
        let tau = sigma * n;
        let f = select(1.0 - 0.5 * tau, (1.0 - exp(-tau)) / tau, tau > 1e-4);
        let w = t * f * exp(-disp.vol.y * f32(k) / f32(max(bins - 1u, 1u)));
        if (ch == 1u) {
            e += vec3<f32>(w * n);
        } else {
            e += w * vec3<f32>(acc[base + 1u], acc[base + 2u], acc[base + 3u]);
        }
        t *= exp(-tau);
    }
    return vec4<f32>(e, total);
}

@compute @workgroup_size(64)
fn tiles_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tile = gid.x;
    if (tile >= disp.misc.x) { return; }
    let tx = tile % u32(disp.vol.w);
    let ty = tile / u32(disp.vol.w);
    var s = vec4<f32>(0.0);
    for (var y = ty * 16u; y < min(ty * 16u + 16u, disp.size.y); y++) {
        for (var x = tx * 16u; x < min(tx * 16u + 16u, disp.size.x); x++) {
            let r = resolve(y * disp.size.x + x);
            if (r.w > 0.0) { s.x += r.w; s.y += 1.0; }
            let l = lum(r.xyz);
            if (l > 0.0) { s.z += l; s.w += 1.0; }
        }
    }
    tiles[tile] = s;
}

var<workgroup> part: array<vec4<f32>, 256>;

@compute @workgroup_size(256)
fn reduce_pass(@builtin(local_invocation_index) li: u32) {
    var s = vec4<f32>(0.0);
    for (var i = li; i < disp.misc.x; i += 256u) { s += tiles[i]; }
    part[li] = s;
    workgroupBarrier();
    for (var w = 128u; w > 0u; w = w >> 1u) {
        if (li < w) { part[li] += part[li + w]; }
        workgroupBarrier();
    }
    if (li == 0u) { stats[0] = part[0]; }
}

fn srgb(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    return select(1.055 * pow(x, 1.0 / 2.4) - 0.055, x * 12.92, x <= 0.0031308);
}

@compute @workgroup_size(16, 16)
fn tone_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= disp.size.x || gid.y >= disp.size.y) { return; }
    let r = resolve(gid.y * disp.size.x + gid.x);
    let mono = disp.size.w == 1u;
    let y = select(lum(r.xyz), r.x, mono);
    let s = stats[0];
    let mean = select(1.0, s.z / s.w, s.w > 0.0);
    let white = mean * disp.tone.w;
    var t = 0.0;
    if (disp.tone.x < 0.5) {
        let g = disp.tone.y / mean;
        t = log(1.0 + g * y) / log(1.0 + g * white);
    } else {
        t = disp.tone.y * y / white;
    }
    t = pow(clamp(t, 0.0, 1.0), 1.0 / max(disp.tone.z, 1e-3));
    var c = vec3<f32>(0.0);
    if (mono) {
        let x = t * 255.0;
        let i = u32(floor(x));
        c = mix(lut.c[i].xyz, lut.c[min(i + 1u, 255u)].xyz, x - f32(i));
    } else if (y > 0.0) {
        c = r.xyz * (t / y);
        let m = max(c.x, max(c.y, c.z));
        if (m > 1.0) {
            let k = min((m - 1.0) / m, 1.0);
            c = (c / m) * (1.0 - k) + vec3<f32>(k);
        }
    }
    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(srgb(c.x), srgb(c.y), srgb(c.z), 1.0));
}
