// Volume rendering of the 3D density grid (Solid and Volumetric modes).
//
// Passes: blur_x, blur_y, blur_z (separable Gaussian: accum -> a -> b -> a),
// stats_partial + stats_final (mean of non-zero smoothed density),
// shadow (light transmittance on a coarse grid), render (one ray per pixel).
// All marching happens in grid space (voxel units; voxels are near-cubic).

struct VolU {
    dims: vec4<u32>,      // nx, ny, nz, mode (0 solid, 1 volumetric)
    sdims: vec4<u32>,     // shadow grid nx, ny, nz, voxel count
    lo: vec4<f32>,        // grid box corner (world)
    inv: vec4<f32>,       // voxels per world unit
    img: vec4<u32>,       // width, height, partial count, -
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    center: vec4<f32>,
    proj: vec4<f32>,      // scale, perspective, width, height
    light: vec4<f32>,     // grid-space unit direction towards the light
    light_col: vec4<f32>,
    diffuse: vec4<f32>,
    secondary: vec4<f32>,
    specular: vec4<f32>,
    ambient: vec4<f32>,
    background: vec4<f32>,
    p1: vec4<f32>,        // iso, roughness, shadow, occlusion
    p2: vec4<f32>,        // density, albedo, anisotropy, exposure
    p3: vec4<f32>,        // gamma, white, smoothing sigma, tint
};
struct Lut { c: array<vec4<f32>, 256> };

@group(0) @binding(0) var<uniform> u: VolU;
@group(0) @binding(1) var<storage, read> acc: array<f32>;
@group(0) @binding(2) var<storage, read_write> vol_a: array<f32>;
@group(0) @binding(3) var<storage, read_write> vol_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> shadow: array<f32>;
@group(0) @binding(5) var<storage, read_write> partials: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> stats: array<vec4<f32>>;   // [0] = (sum, count, max, mean)
@group(0) @binding(7) var<uniform> lut: Lut;
@group(0) @binding(8) var out_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(9) var<storage, read_write> out_lin: array<vec4<f32>>;

fn nvox() -> u32 { return u.dims.x * u.dims.y * u.dims.z; }

fn coords(i: u32) -> vec3<u32> {
    let nxy = u.dims.x * u.dims.y;
    return vec3<u32>(i % u.dims.x, (i % nxy) / u.dims.x, i / nxy);
}

fn idx(c: vec3<u32>) -> u32 { return c.z * u.dims.x * u.dims.y + c.y * u.dims.x + c.x; }

fn gauss_radius() -> i32 { return i32(ceil(2.5 * u.p3.z)); }

fn gauss(k: i32) -> f32 {
    let s = max(u.p3.z, 1e-3);
    return exp(-f32(k * k) / (2.0 * s * s));
}

// One axis of the separable blur; `src` selects the input buffer.
fn blur(i: u32, axis: u32, src: u32) -> f32 {
    let c = coords(i);
    let r = gauss_radius();
    if (r == 0) {
        if (src == 0u) { return acc[i]; }
        if (src == 1u) { return vol_a[i]; }
        return vol_b[i];
    }
    var sum = 0.0;
    var wsum = 0.0;
    let n = i32(u.dims[axis]);
    for (var k = -r; k <= r; k++) {
        let q = i32(c[axis]) + k;
        if (q < 0 || q >= n) { continue; }
        var cc = c;
        cc[axis] = u32(q);
        let j = idx(cc);
        var v = 0.0;
        if (src == 0u) { v = acc[j]; } else if (src == 1u) { v = vol_a[j]; } else { v = vol_b[j]; }
        let w = gauss(k);
        sum += w * v;
        wsum += w;
    }
    return sum / wsum;
}

@compute @workgroup_size(64)
fn blur_x(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= nvox()) { return; }
    vol_a[i] = blur(i, 0u, 0u);
}

@compute @workgroup_size(64)
fn blur_y(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= nvox()) { return; }
    vol_b[i] = blur(i, 1u, 1u);
}

@compute @workgroup_size(64)
fn blur_z(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= nvox()) { return; }
    vol_a[i] = blur(i, 2u, 2u);
}

var<workgroup> part: array<vec4<f32>, 256>;

@compute @workgroup_size(256)
fn stats_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    var s = vec4<f32>(0.0);
    let base = wg.x * 256u * 64u;
    for (var j = 0u; j < 64u; j++) {
        let i = base + j * 256u + li;
        if (i < nvox()) {
            let v = vol_a[i];
            if (v > 0.0) { s.x += v; s.y += 1.0; s.z = max(s.z, v); }
        }
    }
    part[li] = s;
    workgroupBarrier();
    for (var w = 128u; w > 0u; w = w >> 1u) {
        if (li < w) {
            let o = part[li + w];
            part[li] = vec4<f32>(part[li].x + o.x, part[li].y + o.y, max(part[li].z, o.z), 0.0);
        }
        workgroupBarrier();
    }
    if (li == 0u) { partials[wg.x] = part[0]; }
}

@compute @workgroup_size(256)
fn stats_final(@builtin(local_invocation_index) li: u32) {
    var s = vec4<f32>(0.0);
    for (var i = li; i < u.img.z; i += 256u) {
        let o = partials[i];
        s = vec4<f32>(s.x + o.x, s.y + o.y, max(s.z, o.z), 0.0);
    }
    part[li] = s;
    workgroupBarrier();
    for (var w = 128u; w > 0u; w = w >> 1u) {
        if (li < w) {
            let o = part[li + w];
            part[li] = vec4<f32>(part[li].x + o.x, part[li].y + o.y, max(part[li].z, o.z), 0.0);
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        let t = part[0];
        stats[0] = vec4<f32>(t.x, t.y, t.z, select(1.0, t.x / t.y, t.y > 0.0));
    }
}

// Trilinear sample of the smoothed density at grid position g (voxel units).
fn dens(g: vec3<f32>) -> f32 {
    let q = g - vec3<f32>(0.5);
    let i0 = floor(q);
    let f = q - i0;
    let d = vec3<i32>(u.dims.xyz);
    var s = 0.0;
    for (var c = 0u; c < 8u; c++) {
        let o = vec3<i32>(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
        let p = vec3<i32>(i0) + o;
        if (any(p < vec3<i32>(0)) || any(p >= d)) { continue; }
        let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1) * select(1.0 - f.z, f.z, o.z == 1);
        s += w * vol_a[idx(vec3<u32>(p))];
    }
    return s;
}

fn mean_density() -> f32 { return max(stats[0].w, 1e-30); }

// Extinction per voxel length for shadows and the medium.
fn sigma(rho: f32) -> f32 {
    if (u.dims.w == 0u) {
        return u.p1.z * rho / max(u.p1.x * mean_density(), 1e-30);
    }
    return u.p2.x * rho / mean_density();
}

// Ray-box (grid) slab test in grid space; returns (t0, t1).
fn box_hit(o: vec3<f32>, d: vec3<f32>) -> vec2<f32> {
    let n = vec3<f32>(u.dims.xyz);
    let inv = 1.0 / select(d, vec3<f32>(1e-12), abs(d) < vec3<f32>(1e-12));
    let ta = (vec3<f32>(0.0) - o) * inv;
    let tb = (n - o) * inv;
    let t0 = max(max(min(ta.x, tb.x), min(ta.y, tb.y)), min(ta.z, tb.z));
    let t1 = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
    return vec2<f32>(t0, t1);
}

@compute @workgroup_size(64)
fn shadow_pass(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= u.sdims.w) { return; }
    let sx = u.sdims.x;
    let sxy = u.sdims.x * u.sdims.y;
    let c = vec3<f32>(f32(i % sx), f32((i % sxy) / sx), f32(i / sxy)) + vec3<f32>(0.5);
    let g = c * vec3<f32>(u.dims.xyz) / vec3<f32>(u.sdims.xyz);
    let l = u.light.xyz;
    let tmax = box_hit(g, l).y;
    var tau = 0.0;
    for (var t = 1.0; t < tmax; t += 1.0) {
        tau += sigma(dens(g + l * t));
        if (tau > 12.0) { break; }
    }
    shadow[i] = exp(-tau);
}

fn shadow_at(g: vec3<f32>) -> f32 {
    let q = g * vec3<f32>(u.sdims.xyz) / vec3<f32>(u.dims.xyz) - vec3<f32>(0.5);
    let i0 = floor(q);
    let f = q - i0;
    let d = vec3<i32>(u.sdims.xyz);
    var s = 0.0;
    var ws = 0.0;
    for (var c = 0u; c < 8u; c++) {
        let o = vec3<i32>(i32(c & 1u), i32((c >> 1u) & 1u), i32((c >> 2u) & 1u));
        let p = clamp(vec3<i32>(i0) + o, vec3<i32>(0), d - vec3<i32>(1));
        let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1) * select(1.0 - f.z, f.z, o.z == 1);
        s += w * shadow[u32(p.z) * u.sdims.x * u.sdims.y + u32(p.y) * u.sdims.x + u32(p.x)];
        ws += w;
    }
    return s / max(ws, 1e-6);
}

fn lum(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }

fn srgb(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    return select(1.055 * pow(x, 1.0 / 2.4) - 0.055, x * 12.92, x <= 0.0031308);
}

fn shade_solid(o: vec3<f32>, d: vec3<f32>, span: vec2<f32>) -> vec3<f32> {
    let iso = u.p1.x * mean_density();
    let step = 0.7;
    var t = max(span.x, 0.0);
    if (u.proj.y <= 0.0) { t = span.x; }
    var hit = false;
    var prev = t;
    for (var k = 0; k < 4096; k++) {
        if (t > span.y) { break; }
        if (dens(o + d * t) >= iso) { hit = true; break; }
        prev = t;
        t += step;
    }
    if (!hit) { return u.background.xyz; }
    var a = prev;
    var b = t;
    for (var k = 0; k < 6; k++) {
        let m = 0.5 * (a + b);
        if (dens(o + d * m) >= iso) { b = m; } else { a = m; }
    }
    let p = o + d * b;
    let e = 0.75;
    let grad = vec3<f32>(dens(p + vec3<f32>(e, 0.0, 0.0)) - dens(p - vec3<f32>(e, 0.0, 0.0)),
                         dens(p + vec3<f32>(0.0, e, 0.0)) - dens(p - vec3<f32>(0.0, e, 0.0)),
                         dens(p + vec3<f32>(0.0, 0.0, e)) - dens(p - vec3<f32>(0.0, 0.0, e)));
    var n = -normalize(grad + vec3<f32>(1e-12));
    let v = -d;
    if (dot(n, v) < 0.0) { n = -n; }
    let l = u.light.xyz;
    let ndl = dot(n, l);
    let sh = shadow_at(p + n * 1.5);
    let occ = (dens(p + n * 2.0) + dens(p + n * 4.0) + dens(p + n * 8.0)) / (3.0 * iso);
    let ao = exp(-u.p1.w * occ);
    let base = mix(u.secondary.xyz, u.diffuse.xyz, smoothstep(-0.4, 0.6, ndl));
    var col = base * (u.light_col.xyz * max(ndl, 0.0) * sh + u.ambient.xyz * ao);
    if (ndl > 0.0) {
        let h = normalize(l + v);
        let nh = max(dot(n, h), 0.0);
        let alpha = max(u.p1.y * u.p1.y, 1e-3);
        let a2 = alpha * alpha;
        let den = nh * nh * (a2 - 1.0) + 1.0;
        let dd = a2 / (3.14159265 * den * den);
        let f = 0.04 + 0.96 * pow(1.0 - max(dot(h, v), 0.0), 5.0);
        let ndv = max(dot(n, v), 0.05);
        let spec = dd * f / (4.0 * ndv * max(ndl, 0.05));
        col += u.specular.xyz * u.light_col.xyz * spec * ndl * sh;
    }
    return col;
}

fn shade_medium(o: vec3<f32>, d: vec3<f32>, span: vec2<f32>) -> vec3<f32> {
    let mean = mean_density();
    let g = u.p2.z;
    let cos_t = dot(u.light.xyz, d);
    let phase = (1.0 - g * g) / (4.0 * 3.14159265 * pow(max(1.0 + g * g - 2.0 * g * cos_t, 1e-4), 1.5));
    var t = span.x;
    if (u.proj.y > 0.0) { t = max(t, 0.0); }
    var trans = 1.0;
    var c = vec3<f32>(0.0);
    let step = 1.0;
    for (var k = 0; k < 4096; k++) {
        if (t > span.y || trans < 0.005) { break; }
        let p = o + d * (t + 0.5 * step);
        let rho = dens(p);
        if (rho > 0.0) {
            let st = sigma(rho) * step;
            var tint = vec3<f32>(1.0);
            if (u.p3.w > 0.5) {
                let x = clamp(rho / (mean * 8.0), 0.0, 1.0) * 255.0;
                let i = u32(floor(x));
                tint = mix(lut.c[i].xyz, lut.c[min(i + 1u, 255u)].xyz, x - f32(i));
            }
            let lin = u.light_col.xyz * shadow_at(p) * phase * 4.0 * 3.14159265 + u.ambient.xyz;
            let a = 1.0 - exp(-st);
            c += trans * a * u.p2.y * tint * lin;
            trans *= 1.0 - a;
        }
        t += step;
    }
    return c + trans * u.background.xyz;
}

@compute @workgroup_size(8, 8)
fn render(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.img.x;
    let h = u.img.y;
    if (gid.x >= w || gid.y >= h) { return; }
    let scale = u.proj.x;
    let x = (f32(gid.x) + 0.5 - 0.5 * f32(w)) / scale;
    let y = -(f32(gid.y) + 0.5 - 0.5 * f32(h)) / scale;
    var ov = vec3<f32>(x, y, 0.0);
    var dv = vec3<f32>(0.0, 0.0, -1.0);
    if (u.proj.y > 0.0) {
        let dist = f32(h) / (u.proj.y * scale);
        ov = vec3<f32>(0.0, 0.0, dist);
        dv = normalize(vec3<f32>(x, y, -dist));
    }
    // View -> world (transpose of the rotation) -> grid space.
    let ow = u.center.xyz + ov.x * u.r0.xyz + ov.y * u.r1.xyz + ov.z * u.r2.xyz;
    let dw = dv.x * u.r0.xyz + dv.y * u.r1.xyz + dv.z * u.r2.xyz;
    let og = (ow - u.lo.xyz) * u.inv.xyz;
    let dg_raw = dw * u.inv.xyz;
    let dg = normalize(dg_raw);
    let span = box_hit(og, dg);
    var c = u.background.xyz;
    if (span.y > span.x && span.y > select(-1e30, 0.0, u.proj.y > 0.0)) {
        if (u.dims.w == 0u) { c = shade_solid(og, dg, span); } else { c = shade_medium(og, dg, span); }
    }
    // Exposure, extended Reinhard on luminance (white point), gamma.
    c *= u.p2.w;
    let l = lum(c);
    if (l > 0.0) {
        let wp = max(u.p3.y, 1e-3);
        let lm = l * (1.0 + l / (wp * wp)) / (1.0 + l);
        c *= lm / l;
    }
    c = pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / max(u.p3.x, 1e-3)));
    out_lin[gid.y * w + gid.x] = vec4<f32>(c, 1.0);
    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(srgb(c.x), srgb(c.y), srgb(c.z), 1.0));
}
