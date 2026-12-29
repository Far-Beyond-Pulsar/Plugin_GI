// GI's rays as it writes them into its ray streams (README.md, "The frame";
// `//!use gi_rays`, with `gi_common` and `frame_ray_stream`): the frame's
// place of the eye, how far rays start off what they leave, where the
// radiance cache's rays follow the probes', and what the lighting of a ray's
// hit leaves for its integration.

// A probe ray's cone: no width at the probe, and the width of its footprint
// a metre out the side of the square of one of its probe's GI_RAYS rays'
// solid angle (sqrt(4 pi / 64)). A shadow ray from its hit starts as wide as
// its footprint there and keeps that width.
const GI_RAY_SPREAD: f32 = 0.443;
// The most distance a probe ray or a shadow ray toward the sun travels:
// past the far side of an Earth-sized planet.
const GI_RAY_REACH: f32 = 1e9;
// A pending ray light that waits on no shadow ray (a cache ray's), or a
// probe's hit the cache lit whole.
const GI_NO_ROW: u32 = 0xffffffffu;
// A probe's hit lit on the spot (`GiPending::row` other than GI_NO_ROW): the
// row of what its light waits on in the low bits (GI_ROW_INDEX all ones:
// nothing, its light sample gave it nothing), and GI_ROW_WAITING where the
// cell it had no light from was new (`gi_integrate`'s readiness).
const GI_ROW_INDEX: u32 = 0x3fffffffu;
const GI_ROW_WAITING: u32 = 0x40000000u;

// The radiance cache's rays in GI's stream (`gi_cache.wgsl`, `cache.rs`):
// CACHE_RAYS a lit cell, its cells' rays together, after the probes' rays
// (row `cache_plan[CACHE_PLAN_ROW]` on). `cache_plan` (CACHE_PLAN_WORDS
// words) holds in CACHE_PLAN_CELLS the cells listed this frame
// (`cache_list`), of which the pipelines' CACHE_CELLS are lit.
const CACHE_RAYS: u32 = 4u;
const CACHE_PLAN_WORDS: u32 = 86u;
const CACHE_PLAN_CELLS: u32 = 68u;
const CACHE_PLAN_ROW: u32 = 81u;

// `gi_lists`: the probes that update this frame (GI_MAX_UPDATES at most,
// `gi_select`), the probes to reset, the probes whose turn it is, and how
// many update.
const GI_LIST_RESET: u32 = 2720u; // GI_MAX_UPDATES
const GI_LIST_TURNS: u32 = 85664u; // GI_LIST_RESET + GI_PROBES
const GI_LIST_COUNT: u32 = 88384u; // GI_LIST_TURNS + GI_MAX_UPDATES

// The frame's rays (`GiTrace`, `helio-pass-gi`): the eye in the frame's space
// (rays are in frame space, the probes eye-relative); x the frame's seed, y
// the coordinate space every probe ray and shadow ray travels in
// (`SceneRay::space`: the camera's `view_info.w`, as the probes light what it
// sees).
struct GiTrace {
    eye: vec4<f32>,
    info: vec4<u32>,
}

// What lighting a ray's hit leaves for its integration (`gi_pending`, a row
// a ray of GI's stream): the light of the hit's own light sample where it
// takes one (`scene_pack_radiance`: the light the frame's samplers chose for
// it, off the surface; every cache ray's hit, a probe's hit lit on the
// spot), waiting on `row` (`gi_light`: the hit's row of the light batch,
// `light` the sides that take it, GI_SIDE_*; once `gi_shadow` ran, its
// shadow ray's row of the shadow stream; GI_NO_ROW: none; a probe's as
// GI_ROW_INDEX and GI_ROW_WAITING say); the rest of its light (from the
// radiance cache at the hit or the probes' where it has none, through it
// from its far side, what it emits; the sky on a miss); and the ray's
// distance from its origin (a probe's: from the probe): above 0 a hit, 0 a
// miss, below 0 a hit on an inside at minus that. A lamps' ray's (LAMP_RAYS
// rows after the cache's rays', `gi_lamps`) are its lamp's leaf in the light
// tree, the row of the shadow stream what that lamp gives its hit waits on
// (GI_NO_ROW: none), the density with which such rays find the hit and its row
// of the light batch (GI_NO_ROW: it met nothing).
struct GiPending {
    light: u32,
    rest: u32,
    t: f32,
    row: u32,
}

// What lighting a cache ray leaves for its cell (`gi_cell_pending`, a row a
// cache ray): the irradiance at the cell of the ray's light sample there
// (`light`, `scene_pack_radiance`), waiting on `row` as `GiPending`'s; the
// light the ray's hit reflects of the cache's own (`bounced`: the hit's
// cell's indirect light, and what passes through it from its far side),
// which the cell folds apart from what the hit sends as it meets it
// (`GiPending::rest` and `light`), GI_BOUNCED_WAITS where the hit's cell has
// its first light still to come; `emitted` what the ray's hit emits of a
// light the cell's light sample may draw too (an emitter a sampler samples),
// its share by multiple importance sampling against that sample's density
// (`scene_pack_radiance`): the cell's direct light, not its indirect. Of what
// lamps light close by, the lamps' rays bring a cell a part (`gi_lamps`):
// `share` is what stays the ray's of its hit's own light sample's light, as far
// as the lamp's rays reach the hit (`way`: that shadow row; GI_NO_ROW: they do);
// and on a cell's first ray `lamps` is what they bring it (an irradiance), from
// lamps' ray `lamps_from` (its row of the stream), waiting on `lamps_row`
// (GI_NO_ROW: nothing).
struct CachePending {
    light: u32,
    row: u32,
    bounced: u32,
    emitted: u32,
    share: f32,
    way: u32,
    lamps: u32,
    lamps_row: u32,
    lamps_from: u32,
}

// `CachePending::bounced` of a ray whose hit's cell is there and has not been
// lit yet (the packing's brightest white, 65408 in each channel: no light a hit
// reflects of a cell's).
const GI_BOUNCED_WAITS: u32 = 0xffffffffu;

fn gi_cell_none() -> CachePending {
    return CachePending(0u, GI_NO_ROW, 0u, 0u, 1.0, GI_NO_ROW, 0u, GI_NO_ROW, 0u);
}

// A texel's unit square sample on frame `frame`: Roberts' R2 (the plastic
// number's powers, a rank-1 lattice over frames) shifted by a hash of the
// texel, in 32-bit fixed point (exact for any frame number): each texel's
// directions over successive frames cover its hemisphere evenly, while
// neighbouring texels stay decorrelated.
fn texel_sample(texel: u32, frame: u32, stream: u32) -> vec2<f32> {
    let shift = vec2<u32>(frame_hash(texel ^ stream), frame_hash(texel ^ stream ^ 0x9e3779b9u));
    let at = shift + frame * vec2<u32>(3242174890u, 2447445414u);
    return vec2<f32>(at >> vec2<u32>(8u)) / 16777216.0;
}
