// Irradiance from the probes at a point (README.md, "Deferred lighting"):
// the finest level whose grid holds it, the 8 probes around it weighted by
// position, by facing and by visibility (their nearness), blended
// into the next level near its grid's edge. Needs `gi_common`, and
// `frame_gi` and `gi_probes` bound.
//
// `glow`: with the light that comes straight from the surfaces that glow and
// that light samples draw (a probe's record keeps it apart). A reader that
// takes those surfaces' light from a light sample of its own (a ray's hit; a
// pixel where `GiFrame::pixels_sampled`) leaves it out, or it would have it
// twice. The functions without the argument are for the readers that have no
// such sample (the air, a particle, a transparent surface): all the light.

// The L1 harmonics from word `at` of `gi_probes` on: a column of irradiance /
// pi for red, green and blue (`gi_light_irradiance`).
fn gi_probe_harmonics(at: u32) -> mat3x4<f32> {
    let a = gi_half2(gi_probes[at]);
    let b = gi_half2(gi_probes[at + 1u]);
    let c = gi_half2(gi_probes[at + 2u]);
    let d = gi_half2(gi_probes[at + 3u]);
    let e = gi_half2(gi_probes[at + 4u]);
    let f = gi_half2(gi_probes[at + 5u]);
    return mat3x4<f32>(
        vec4<f32>(a.x, b.y, d.x, e.y),
        vec4<f32>(a.y, c.x, d.y, f.x),
        vec4<f32>(b.x, c.y, e.x, f.y),
    );
}

// Probe `index`'s light, with its `glow` or without.
fn gi_probe_light(index: u32, glow: bool) -> mat3x4<f32> {
    let at = index * GI_PROBE_WORDS;
    var light = gi_probe_harmonics(at);
    if glow { light += gi_probe_harmonics(at + GI_GLOW_WORD); }
    return light;
}

// The irradiance / pi of `light` in direction `n`.
fn gi_light_irradiance(light: mat3x4<f32>, n: vec3<f32>) -> vec3<f32> {
    return max(gi_sh_basis(n) * light, vec3<f32>(0.0));
}

// The basis (`gi_sh_basis`) of the irradiance on a surface of normal `n` that a
// normal map turned off its drawn face `f`: the probes' light from the
// directions above both. The light from under the face is the ground's own,
// lit, which the probes hold and the ground hides from its own bumps. Exact
// for the light the harmonics hold: over the lune between the planes of `n`
// and `f`, an angle t apart, the cosine's mean is (1 + cos t) / 2 of the
// hemisphere's, and ((pi - t) n + sin t f) / pi stands in n's place in the
// gradient's.
fn gi_sh_basis_on(n: vec3<f32>, f: vec3<f32>) -> vec4<f32> {
    // (By how far apart they are, so that no normal at all, a point in the air's,
    // is not turned.)
    let apart = n - f;
    let c = clamp(1.0 - 0.5 * dot(apart, apart), -1.0, 1.0);
    let t = acos(c);
    let basis = gi_sh_basis((1.0 - t / GI_PI) * n + (sin(t) / GI_PI) * f);
    return vec4<f32>(basis.x * (0.5 + 0.5 * c), basis.yzw);
}

// Probe `index`'s irradiance / pi in direction `n`.
fn gi_probe_irradiance(index: u32, n: vec3<f32>) -> vec3<f32> {
    return gi_light_irradiance(gi_probe_light(index, true), n);
}

// Probe `index`'s nearness toward unit direction `d` (bilinear over its
// octahedral texels).
fn gi_probe_nearness(index: u32, d: vec3<f32>) -> f32 {
    let side = f32(GI_NEARNESS_SIDE);
    let uv = gi_oct_encode(d) * side - 0.5;
    let i0 = clamp(vec2<i32>(floor(uv)), vec2<i32>(0), vec2<i32>(i32(GI_NEARNESS_SIDE) - 1));
    let i1 = min(i0 + 1, vec2<i32>(i32(GI_NEARNESS_SIDE) - 1));
    let w = clamp(uv - vec2<f32>(i0), vec2<f32>(0.0), vec2<f32>(1.0));
    let at = index * GI_PROBE_WORDS + GI_NEARNESS_WORD;
    let n00 = bitcast<f32>(gi_probes[at + u32(i0.y) * GI_NEARNESS_SIDE + u32(i0.x)]);
    let n10 = bitcast<f32>(gi_probes[at + u32(i0.y) * GI_NEARNESS_SIDE + u32(i1.x)]);
    let n01 = bitcast<f32>(gi_probes[at + u32(i1.y) * GI_NEARNESS_SIDE + u32(i0.x)]);
    let n11 = bitcast<f32>(gi_probes[at + u32(i1.y) * GI_NEARNESS_SIDE + u32(i1.x)]);
    return mix(mix(n00, n10, w.x), mix(n01, n11, w.x), w.y);
}

// How much nearer than a point what a probe's rays met must be to hide it: a
// tenth. A texel takes in some 25 degrees, so beside an open room's corner its
// mean is a little nearer than the wall along its middle, and the point on
// that wall would lose a probe that sees it.
const GI_HIDDEN_NEARER: f32 = 1.1;

// Whether probe `index` sees a point `distance` from it along unit `dir`, on a
// grid `spacing` wide: nothing its rays met that way is nearer, in the mean,
// than the point (by GI_HIDDEN_NEARER). No share of a probe for a point behind
// that: the probes' light feeds the cache's cells, which feed the probes, so
// any share of a lit probe across a wall fills the dark side of it a little
// more every frame (a bound on the chance that a point is seen, Chebyshev's,
// is over zero behind every wall its rays met at a slant). Nearness, not
// distance: over the directions a texel takes in, the nearness of a flat wall
// changes linearly, so a wall met at a slant is as sharp as one met head on,
// where the mean of its distances grows without bound and lets the points
// behind it through.
fn gi_probe_sees(index: u32, dir: vec3<f32>, distance: f32, spacing: f32) -> bool {
    return gi_probe_nearness(index, dir) <= GI_HIDDEN_NEARER * spacing / distance;
}

// The share of a point's probe weight (position and facing alone, before
// visibility) that the visible probes must hold for the level to stand for
// the point. Under it the point is hidden from most of the probes around it
// (a contact, a corner, a thin wall with the lit side's probes behind it):
// the few that survive are the ones the visibility test failed to reject, and
// normalising by their tiny weight would hand the point their light in full.
const GI_LEVEL_MIN_VISIBLE: f32 = 0.1;

// The same share for the coarser levels (1 and up). Their probes are far apart,
// so a hidden point is rarely hidden from all of them and the survivors that the
// visibility test lets through carry the lit side's light into the room. A larger
// value hands such points to the level that can say they are hidden. Equal to
// `GI_LEVEL_MIN_VISIBLE` the behaviour is unchanged (the default).
const GI_COARSE_MIN_VISIBLE: f32 = 0.1;

// How far off its surface (in spacings) a point asks the probes for light, and
// how far before its face a probe counts in full.
const GI_FACE_OFFSET: f32 = 0.2;

// A level's probes at a point: their irradiance / pi (rgb), how far they hold
// the point (a: 1 where the probes that see it carry at least
// `GI_LEVEL_MIN_VISIBLE` of the weight their positions give, falling to 0 as
// they carry less), and whether the level has any active probe around the
// point (a level without one says nothing about the point; a level with some
// that all hide it says the point is hidden).
struct GiLevelSample {
    irradiance: vec4<f32>,
    // The same probes', as weighted, about another direction.
    turned: vec3<f32>,
    covered: bool,
}

// Level `level`'s probes at eye-relative point `p` with normal `n`.
fn gi_level_irradiance(level: u32, p: vec3<f32>, n: vec3<f32>) -> GiLevelSample {
    return gi_level_irradiance_with(level, p, n, true);
}

// `gi_level_irradiance`, with the probes' visibility of the point (their
// nearness) counted or not: without it every active probe around the
// point holds it by its position and facing alone.
fn gi_level_irradiance_with(level: u32, p: vec3<f32>, n: vec3<f32>, visibility: bool) -> GiLevelSample {
    return gi_level_irradiance_turned(level, p, n, n, n, visibility, true);
}

// `gi_level_irradiance_with` for a surface whose normal `n` a normal map
// turned off its drawn face `f` (`gi_sh_basis_on`): the probes around
// it are the face's, so the ground's bumps are lit by the probes their ground
// is. And in `turned` the light the same probes have about unit `d`.
fn gi_level_irradiance_turned(level: u32, p: vec3<f32>, n: vec3<f32>, f: vec3<f32>, d: vec3<f32>, visibility: bool, glow: bool) -> GiLevelSample {
    let grid = frame_gi.levels[level];
    let spacing = grid.origin.w;
    // Off the surface along its face, so the surface's own probes do not see
    // it behind itself.
    let q = p + f * (GI_FACE_OFFSET * spacing);
    let local = (q - grid.origin.xyz) / spacing;
    let first = vec3<u32>(clamp(floor(local), vec3<f32>(0.0), vec3<f32>(f32(GI_SIDE) - 2.0)));
    let within = clamp(local - vec3<f32>(first), vec3<f32>(0.0), vec3<f32>(1.0));
    let about = gi_sh_basis_on(n, f);
    var sum = vec3<f32>(0.0);
    var turned = vec3<f32>(0.0);
    var weights = 0.0;
    var placed = 0.0;
    for (var c = 0u; c < 8u; c++) {
        let o = vec3<u32>(c & 1u, (c >> 1u) & 1u, c >> 2u);
        let index = gi_probe_index(level, first + o);
        let state = gi_probes[index * GI_PROBE_WORDS + GI_STATE_WORD];
        if (state & GI_ACTIVE) == 0u || (state >> 8u) == 0u { continue; }
        let tri = mix(1.0 - within, within, vec3<f32>(o));
        var w = tri.x * tri.y * tri.z;
        let probe = grid.origin.xyz + vec3<f32>(first + o) * spacing;
        let to_point = q - probe;
        let distance = max(length(to_point), 1e-4);
        let dir = to_point / distance;
        // A probe behind the point's own face sees none of what the face
        // does: the surface stands between them, however thin it is. Of those
        // in front, the ones it faces count more. (No face: from all sides.)
        let ahead = dot(probe - p, f) / (GI_FACE_OFFSET * spacing);
        let facing = (dot(-dir, f) + 1.0) * 0.5;
        w *= select(saturate(ahead) * (facing * facing + 0.2), 0.45, dot(f, f) < 0.5);
        placed += w;
        if visibility && !gi_probe_sees(index, dir, distance, spacing) { continue; }
        let light = gi_probe_light(index, glow);
        sum += max(about * light, vec3<f32>(0.0)) * w;
        turned += gi_light_irradiance(light, d) * w;
        weights += w;
    }
    if placed <= 1e-5 { return GiLevelSample(vec4<f32>(0.0), vec3<f32>(0.0), false); }
    if weights <= 1e-5 { return GiLevelSample(vec4<f32>(0.0), vec3<f32>(0.0), true); }
    let held = select(1.0, saturate(weights / (select(GI_LEVEL_MIN_VISIBLE, GI_COARSE_MIN_VISIBLE, level > 0u) * placed)), visibility);
    return GiLevelSample(vec4<f32>(sum / weights, held), turned / weights, true);
}

// How much of eye-relative point `p` level `level` answers for: 1 in its grid,
// falling to 0 at the grid's edge, where the next level takes over.
fn gi_level_share(level: u32, p: vec3<f32>) -> f32 {
    let grid = frame_gi.levels[level];
    let local = (p - grid.origin.xyz) / grid.origin.w;
    let from_edges = min(local, vec3<f32>(f32(GI_SIDE) - 2.0) - local);
    // Probes from one in, so all 8 around the point are in the grid.
    return clamp((min(from_edges.x, min(from_edges.y, from_edges.z)) - 1.0) / 2.0, 0.0, 1.0);
}

// Irradiance / pi at eye-relative point `p` with normal `n` (rgb), and how
// much the probes hold it (a: 1 where the clipmap holds the point, falling to
// 0 toward its outer edge, and where the point is hidden from the probes
// around it: the lighting then takes the sky's ambient for the rest). The
// finest level with an active probe around the point answers for it: a point
// that level's probes hide (a crease, the foot of a wall) is hidden, and is
// not handed to a coarser level, whose probes lie across the same wall and
// see the lit side of it. Toward a grid's edge the next level takes over by
// the share the edge leaves.
fn gi_irradiance(p: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    return gi_irradiance_with(p, n, true);
}

// `gi_irradiance` with the probes' visibility counted or not (see
// `gi_level_irradiance_with`).
fn gi_irradiance_with(p: vec3<f32>, n: vec3<f32>, visibility: bool) -> vec4<f32> {
    return gi_irradiance_on(p, n, n, visibility, true);
}

// `gi_irradiance_with` for a surface whose normal `n` a normal map turned off
// its drawn face `f` (`gi_level_irradiance_turned`).
fn gi_irradiance_on(p: vec3<f32>, n: vec3<f32>, f: vec3<f32>, visibility: bool, glow: bool) -> vec4<f32> {
    return gi_irradiance_turned(p, n, f, n, visibility, glow).irradiance;
}

// `gi_irradiance_on`, and beside it the irradiance / pi the same probes, at
// the same weights, have about another direction: what the light around the
// point is like, whatever the probes' error at the point.
struct GiTurned {
    irradiance: vec4<f32>,
    turned: vec3<f32>,
}

fn gi_irradiance_turned(p: vec3<f32>, n: vec3<f32>, f: vec3<f32>, d: vec3<f32>, visibility: bool, glow: bool) -> GiTurned {
    var sum = vec3<f32>(0.0);
    var turned = vec3<f32>(0.0);
    var held = 0.0;
    var left = 1.0;
    for (var level = 0u; level < GI_LEVELS && left > 1e-3; level++) {
        let within = gi_level_share(level, p);
        if within <= 0.0 { continue; }
        let here = gi_level_irradiance_turned(level, p, n, f, d, visibility, glow);
        if !here.covered { continue; }
        let share = left * within;
        let take = share * here.irradiance.w;
        sum += here.irradiance.rgb * take;
        turned += here.turned * take;
        held += take;
        left -= share;
    }
    if held <= 1e-3 { return GiTurned(vec4<f32>(0.0), vec3<f32>(0.0)); }
    return GiTurned(vec4<f32>(sum / held, held), turned / held);
}

// `gi_irradiance` for a reader with nothing better than the open sky for what
// the probes do not hold: where the point is hidden from the probes around it,
// their light without the visibility test stands in for the hidden part. `a`
// then falls below 1 only toward the outer edge of the probes' grids (and
// beyond them, 0), where the sky does take over.
fn gi_irradiance_filled(p: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    return gi_irradiance_filled_with(p, n, true);
}

// `gi_irradiance_filled` with the probes' `glow` or without.
fn gi_irradiance_filled_with(p: vec3<f32>, n: vec3<f32>, glow: bool) -> vec4<f32> {
    let seen = gi_irradiance_on(p, n, n, true, glow);
    if seen.w >= 1.0 { return seen; }
    let open = gi_irradiance_on(p, n, n, false, glow);
    if open.w <= seen.w { return seen; }
    return vec4<f32>(mix(open.rgb, seen.rgb, seen.w / open.w), open.w);
}

// The probes' light at a point of no surface, for every direction at once.
struct GiPointLight {
    // `gi_light_irradiance`'s, already multiplied by `held`.
    light: mat3x4<f32>,
    // `gi_irradiance_filled`'s `a`.
    held: f32,
}

// `gi_irradiance_filled` for a point in a volume: the same levels, visibility
// and stand-in, but no surface, so no probe counts less for being behind one
// and the point is not moved off it. One read of each probe answers both the
// light that is seen and what stands in for the hidden part.
fn gi_point_light_filled(p: vec3<f32>) -> GiPointLight {
    var seen = mat3x4<f32>();
    var open = mat3x4<f32>();
    var seen_held = 0.0;
    var open_held = 0.0;
    for (var level = 0u; level < GI_LEVELS && open_held < 0.999; level++) {
        let grid = frame_gi.levels[level];
        let spacing = grid.origin.w;
        let local = (p - grid.origin.xyz) / spacing;
        let last = f32(GI_SIDE) - 2.0;
        let edge = min(min(local.x, local.y), min(local.z, min(min(last - local.x, last - local.y), last - local.z))) - 1.0;
        if edge < 0.0 { continue; }
        let first = vec3<u32>(floor(local));
        let f = local - vec3<f32>(first);
        var level_seen = mat3x4<f32>();
        var level_open = mat3x4<f32>();
        var visible = 0.0;
        var placed = 0.0;
        for (var c = 0u; c < 8u; c++) {
            let o = vec3<u32>(c & 1u, (c >> 1u) & 1u, c >> 2u);
            let index = gi_probe_index(level, first + o);
            let state = gi_probes[index * GI_PROBE_WORDS + GI_STATE_WORD];
            if (state & GI_ACTIVE) == 0u || (state >> 8u) == 0u { continue; }
            let tri = mix(1.0 - f, f, vec3<f32>(o));
            let w = tri.x * tri.y * tri.z;
            let to_point = (f - vec3<f32>(o)) * spacing;
            let distance = max(length(to_point), 1e-4);
            let light = gi_probe_light(index, true);
            level_open += light * w;
            placed += w;
            if gi_probe_sees(index, to_point / distance, distance, spacing) {
                level_seen += light * w;
                visible += w;
            }
        }
        if placed <= 1e-5 { continue; }
        let share = (1.0 - open_held) * clamp(edge / 2.0, 0.0, 1.0);
        open += level_open * (share / placed);
        open_held += share;
        if visible > 1e-5 {
            let least = select(GI_LEVEL_MIN_VISIBLE, GI_COARSE_MIN_VISIBLE, level > 0u);
            let take = share * saturate(visible / (least * placed));
            seen += level_seen * (take / visible);
            seen_held += take;
        }
    }
    if open_held <= 1e-3 { return GiPointLight(mat3x4<f32>(), 0.0); }
    let hidden = max(open_held - seen_held, 0.0) / open_held;
    return GiPointLight(seen + open * hidden, open_held);
}
