//!use frame_ray_stream
//!use gi_common
//!use frame_hash
//!use gi_rays
// This frame's probe rays into their probes (README.md, "The frame"): a
// workgroup a probe, a lane a ray. A ray's radiance is what `gi_light` left
// it (`gi_pending`): its hit lit from the radiance cache, or lit on the spot
// where the cache has no light for it (the probes' irradiance there and its
// own light sample through its shadow ray), or the sky; nothing from an
// inside. What its hit gives off, where light samples draw it, is the probe's
// glow (`gi_probe_emission`, as `gi_shadow` left it), kept apart from the rest
// (`gi_sample`). Every ray is projected, on L1 harmonics over the whole sphere, and
// blended into the probe; how near its hits are into the probe's moments (a
// lane a texel). The one hold is readiness: a probe never updated more than 1/32
// of whose hits met cells still new (a scene loading, the eye somewhere
// new) holds once: the schedule updates it again once the cache has lit
// those cells (`READY_FRAMES`), so its first update does not take the
// probes' own empty state for the light there. Once: where its cells are new again by
// then (a working set larger than the cache's slots, which churns), it
// updates with its hits lit on the spot rather than wait for good. A probe whose rays mostly meet insides is inside the ground
// (or a wall), and one no surface reads, inside or none of its rays meeting
// anything within a reader's reach, falls asleep (GI_AWAY_*). On a frame where no probe ray met anything the probes hold.

@group(0) @binding(0) var<uniform> frame_gi: GiFrame;
@group(0) @binding(1) var<storage, read_write> gi_probes: array<u32>;
@group(0) @binding(2) var<storage, read> gi_lists: array<u32>;
@group(0) @binding(3) var<storage, read> gi_pending: array<GiPending>;
// The shadow stream (`radiance_cache_shadow`) as its tracers answered it:
// what a probe's own light sample waits on.
@group(0) @binding(4) var<storage, read> shadow_hits: array<SceneHit>;
@group(0) @binding(5) var<storage, read> gi_answered: array<u32, 4>;
// A probe ray's glow (x, packed; 0: none).
@group(0) @binding(6) var<storage, read> probe_emission: array<vec2<u32>>;

const PI: f32 = 3.14159265;
// How closely a ray must follow a texel's direction for the texel's moments
// (the cosine's power): half its weight within 10 degrees of a texel some 25
// across (DDGI's own depth sharpness).
const GI_MOMENTS_LOBE: f32 = 50.0;
// The nearest a hit is told apart (in spacings over its distance): its square
// still fits a half float.
const GI_NEAREST: f32 = 100.0;
const LUMINANCE: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

var<workgroup> w_radiance: array<vec3<f32>, 64>;
var<workgroup> w_glow: array<vec3<f32>, 64>;
var<workgroup> w_dir: array<vec3<f32>, 64>;
var<workgroup> w_near: array<f32, 64>;
var<workgroup> w_inside: atomic<u32>;
var<workgroup> w_hits: atomic<u32>;
var<workgroup> w_waiting: atomic<u32>;
// Bit 0: a ray met something within a reader's reach; bit 1: within twice it.
var<workgroup> w_reached: atomic<u32>;
var<workgroup> w_hold: u32;
var<workgroup> w_answered: u32;

// Word `at` of a probe's record on: its harmonics moved by `alpha` to those of
// the update's rays, whose radiances projected on the basis sum to `sums`.
// Radiance's coefficients by Monte Carlo over the sphere; irradiance / pi's are
// theirs convolved, times 1 and 2/3 (uniform radiance 1 gives 1).
fn harmonics_take(at: u32, sums: mat4x3<f32>, alpha: f32) {
    let scale = 4.0 * PI / f32(GI_RAYS);
    let s0 = sums[0] * scale;
    let s1 = sums[1] * (scale * (2.0 / 3.0));
    let s2 = sums[2] * (scale * (2.0 / 3.0));
    let s3 = sums[3] * (scale * (2.0 / 3.0));
    // Words: (r0 g0) (b0 r1) (g1 b1) (r2 g2) (b2 r3) (g3 b3).
    let fresh = array<vec2<f32>, 6>(s0.rg, vec2<f32>(s0.b, s1.r), s1.gb, s2.rg, vec2<f32>(s2.b, s3.r), s3.gb);
    for (var w = 0u; w < 6u; w++) {
        gi_probes[at + w] = pack2x16float(mix(gi_half2(gi_probes[at + w]), fresh[w], alpha));
    }
}

// The mean radiance the harmonics from word `at` on hold.
fn harmonics_mean(at: u32) -> vec3<f32> {
    return vec3<f32>(gi_half2(gi_probes[at]), gi_half2(gi_probes[at + 1u]).x) * 0.282095;
}

@compute @workgroup_size(64)
fn gi_integrate(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if wg.x >= gi_lists[GI_LIST_COUNT] { return; }
    if li == 0u {
        w_answered = gi_answered[0];
        atomicStore(&w_inside, 0u);
        atomicStore(&w_hits, 0u);
        atomicStore(&w_waiting, 0u);
        atomicStore(&w_reached, 0u);
    }
    // Nothing answered (no tracer has its geometry yet: a scene loading):
    // the probes keep what they hold rather than take the sky everywhere.
    if workgroupUniformLoad(&w_answered) == 0u { return; }
    let index = gi_lists[wg.x];
    let spacing = frame_gi.levels[gi_probe_cell(index).w].origin.w;
    let dir = gi_ray_dir(li, frame_gi.rotation);
    let pending = gi_pending[wg.x * GI_RAYS + li];
    // A hit lit on the spot: its own light sample's light through its shadow
    // ray, where it has one.
    let spot = pending.t > 0.0 && pending.row != GI_NO_ROW;
    if pending.t > 0.0 {
        atomicAdd(&w_hits, 1u);
        if spot && (pending.row & GI_ROW_WAITING) != 0u { atomicAdd(&w_waiting, 1u); }
    } else if pending.t < 0.0 {
        atomicAdd(&w_inside, 1u);
    }
    if pending.t != 0.0 {
        let reach = GI_NEAR_SPACINGS * spacing;
        atomicOr(&w_reached, select(0u, 1u, abs(pending.t) < reach) | select(0u, 2u, abs(pending.t) < 2.0 * reach));
    }
    let at = index * GI_PROBE_WORDS;
    let state = gi_probes[at + GI_STATE_WORD];
    let away = (state >> GI_AWAY_SHIFT) & GI_AWAY_MASK;
    let asleep = away >= GI_AWAY_UPDATES;
    workgroupBarrier();
    let inside = atomicLoad(&w_inside) * 4u > GI_RAYS;
    // A probe that slept inside a solid and is out of it (the ground dug
    // away) starts over: what it holds is the solid's dark.
    let opened = asleep && (state & GI_ACTIVE) == 0u && !inside;
    let updates = select(state >> 8u, 0u, opened);
    if li == 0u {
        w_hold = u32(updates == 0u && (state & GI_HELD_ONCE) == 0u && atomicLoad(&w_waiting) * 32u > atomicLoad(&w_hits));
        if w_hold != 0u {
            gi_probes[at + GI_STATE_WORD] = state | GI_HELD_ONCE;
        }
    }
    if workgroupUniformLoad(&w_hold) != 0u { return; }
    var radiance = vec3<f32>(0.0);
    var glow = vec3<f32>(0.0);
    // Nothing from an inside.
    if pending.t >= 0.0 {
        radiance = scene_unpack_radiance(pending.rest);
        glow = scene_unpack_radiance(probe_emission[wg.x * GI_RAYS + li].x);
        if spot && (pending.row & GI_ROW_INDEX) != GI_ROW_INDEX {
            radiance += scene_unpack_radiance(pending.light) * scene_occlusion_through(shadow_hits[pending.row & GI_ROW_INDEX]);
        }
    }
    // Fireflies: a ray meeting a surface a few centimetres from a point
    // light (its fitting) carries tens of times the room's light, and would
    // dominate its probe for many updates. Once the probe holds light, a
    // ray is capped at 16 times its mean irradiance / pi, plus 2 (so a dark
    // probe still sees a sunlit opening).
    if updates > 0u {
        let mean = harmonics_mean(at) + harmonics_mean(at + GI_GLOW_WORD);
        let cap = 16.0 * dot(max(mean, vec3<f32>(0.0)), LUMINANCE) + 2.0;
        let l = dot(radiance + glow, LUMINANCE);
        if l > cap {
            radiance *= cap / l;
            glow *= cap / l;
        }
    }
    // An update of a probe asleep stands for the turns it slept through, so
    // its light follows a change in the time an awake one's does.
    let turns = select(1.0, f32(GI_ASLEEP_TURNS), asleep);
    w_radiance[li] = radiance;
    w_glow[li] = glow;
    w_dir[li] = dir;
    w_near[li] = select(min(spacing / abs(pending.t), GI_NEAREST), 0.0, pending.t == 0.0);
    workgroupBarrier();
    // Moments: a lane a texel, how near its rays' hits are. A ray counts by
    // how close it passes to the texel's direction, and the texel moves by the
    // rays it had of those it is due.
    {
        let texel = vec2<f32>(f32(li % GI_MOMENTS_SIDE), f32(li / GI_MOMENTS_SIDE));
        let d = gi_oct_decode((texel + 0.5) / f32(GI_MOMENTS_SIDE));
        var sum = vec2<f32>(0.0);
        var weights = 0.0;
        for (var k = 0u; k < GI_RAYS; k++) {
            let w = pow(max(dot(d, w_dir[k]), 0.0), GI_MOMENTS_LOBE);
            sum += vec2<f32>(w_near[k], w_near[k] * w_near[k]) * w;
            weights += w;
        }
        if weights > 1e-6 {
            let fresh = sum / weights;
            let old = gi_half2(gi_probes[at + GI_MOMENTS_WORD + li]);
            let due = f32(GI_RAYS) / (2.0 * (GI_MOMENTS_LOBE + 1.0));
            let step = max(1.0 / f32(updates + 1u), 1.0 - pow(0.95, turns));
            let alpha = select(min(step * weights / due, 1.0), 1.0, updates == 0u);
            gi_probes[at + GI_MOMENTS_WORD + li] = pack2x16float(mix(old, fresh, alpha));
        }
    }
    if li != 0u { return; }
    // Irradiance / pi: radiance on L1 harmonics.
    var light = mat4x3<f32>();
    var glows = mat4x3<f32>();
    for (var k = 0u; k < GI_RAYS; k++) {
        let b = gi_sh_basis(w_dir[k]);
        light += mat4x3<f32>(w_radiance[k] * b.x, w_radiance[k] * b.y, w_radiance[k] * b.z, w_radiance[k] * b.w);
        glows += mat4x3<f32>(w_glow[k] * b.x, w_glow[k] * b.y, w_glow[k] * b.z, w_glow[k] * b.w);
    }
    let alpha = max(1.0 / f32(updates + 1u), 1.0 - pow(0.97, turns));
    harmonics_take(at, light, alpha);
    harmonics_take(at + GI_GLOW_WORD, glows, alpha);
    // Whether a surface reads it: the count starts over where one may, and a
    // probe that falls asleep takes its place among the turns by its index,
    // so each turn of the schedule wakes as many.
    var next = 0u;
    let near = atomicLoad(&w_reached);
    if inside || (near & 1u) == 0u {
        let sure = near == 0u || atomicLoad(&w_inside) == GI_RAYS;
        next = min(away + select(1u, GI_AWAY_SURE, sure), GI_AWAY_UPDATES);
        if !asleep && next == GI_AWAY_UPDATES { next += frame_hash(index) % GI_ASLEEP_TURNS; }
    }
    gi_probes[at + GI_STATE_WORD] = (min(updates + 1u, 255u) << 8u) | (next << GI_AWAY_SHIFT) | select(GI_ACTIVE, 0u, inside);
}
