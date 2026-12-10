// Attractor search: one thread per candidate parameter set.
// Output per candidate: (largest Lyapunov exponent per iteration, occupancy of
// three 16x16 projection grids, largest extent, status 0 ok / 1 escaped / 2 point).
// eq_step / eq_plot / eq_step_t are generated and appended; pv() reads this
// thread's candidate.

struct SearchU {
    n: u32,
    np: u32,
    transient: u32,
    steps: u32,
    init: vec4<f32>,
    misc: vec4<u32>,   // seed, 4D flag, -, -
};

@group(0) @binding(0) var<uniform> su: SearchU;
@group(0) @binding(1) var<storage, read> cand: array<f32>;
@group(0) @binding(2) var<storage, read_write> res: array<vec4<f32>>;

var<private> base: u32;

fn pv(i: u32) -> f32 { return cand[base + i]; }

fn pcg(st: ptr<function, u32>) -> u32 {
    let old = *st;
    *st = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(st: ptr<function, u32>) -> f32 {
    return f32(pcg(st) >> 8u) * (1.0 / 16777216.0);
}

fn bad(s: vec4<f32>) -> bool {
    let m = dot(s, s);
    return (bitcast<u32>(m) & 0x7f800000u) == 0x7f800000u || m > 1e10;
}

@compute @workgroup_size(64)
fn search(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= su.n) { return; }
    base = i * su.np;
    var st = (i + 1u) * 2654435761u ^ su.misc.x;
    var s = su.init;
    for (var k = 0u; k < su.transient; k++) {
        s = eq_step(s, rand01(&st));
        if (bad(s)) { res[i] = vec4<f32>(0.0, 0.0, 0.0, 1.0); return; }
    }
    var tv = select(vec4<f32>(0.57735, 0.57735, 0.57735, 0.0), vec4<f32>(0.5), su.misc.y != 0u);
    var sum = 0.0;
    var lo = vec3<f32>(3.4e38);
    var hi = vec3<f32>(-3.4e38);
    for (var k = 0u; k < su.steps; k++) {
        let r = eq_step_t(s, tv, rand01(&st));
        s = r[0];
        let n = length(r[1]);
        if (bad(s) || !(n > 0.0) || (bitcast<u32>(n) & 0x7f800000u) == 0x7f800000u) {
            res[i] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            return;
        }
        sum += log(n);
        tv = r[1] / n;
        let p = eq_plot(s);
        lo = min(lo, p);
        hi = max(hi, p);
    }
    let lambda = sum / f32(su.steps);
    let ext = hi - lo;
    let emax = max(ext.x, max(ext.y, ext.z));
    if (!(emax > 1e-6)) { res[i] = vec4<f32>(lambda, 0.0, emax, 2.0); return; }
    var mask: array<u32, 24>;
    for (var k = 0u; k < 24u; k++) { mask[k] = 0u; }
    let inv = 1.0 / max(ext, vec3<f32>(1e-12));
    for (var k = 0u; k < su.steps / 2u; k++) {
        s = eq_step(s, rand01(&st));
        if (bad(s)) { break; }
        let q = clamp((eq_plot(s) - lo) * inv, vec3<f32>(0.0), vec3<f32>(0.9999)) * 16.0;
        let c = vec3<u32>(q);
        let bxy = c.y * 16u + c.x;
        let bxz = c.z * 16u + c.x;
        let byz = c.z * 16u + c.y;
        mask[bxy / 32u] |= 1u << (bxy % 32u);
        mask[8u + bxz / 32u] |= 1u << (bxz % 32u);
        mask[16u + byz / 32u] |= 1u << (byz % 32u);
    }
    var bits = 0u;
    for (var k = 0u; k < 24u; k++) { bits += countOneBits(mask[k]); }
    res[i] = vec4<f32>(lambda, f32(bits) / 768.0, emax, 0.0);
}
