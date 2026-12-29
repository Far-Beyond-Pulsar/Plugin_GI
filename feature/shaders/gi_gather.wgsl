//!use helio_prelude
//!use frame_sky
//!use sky_radiance
//!use frame_ray_stream
//!use frame_ray_surface
//!use frame_surface
//!use frame_bsdf
//!use frame_light_samples
//!use frame_light_records
//!use frame_light_tree
//!use frame_radiance_cache
//!use frame_history
//!use frame_surface_stops
//!use frame_surface_seen
//!use frame_denoise_irradiance
//!use frame_reservoir
//!use gi_common
//!use gi_sample
//!use frame_hash
//!use gi_rays
//!use gi_hit
//!use gi_guide
//!use gi_guide_learn
// Indirect diffuse at a pixel (README.md, "The pixels' gather"): one ray a
// block of internal pixels, sent where the light comes from (`gi_guide`), its
// hit lit as GI lights a hit (`gi_hit`), and
// what the frame's lamps light close by, found from the lamps, into the
// frame's denoiser's irradiance signal. The denoiser alone reuses it across
// frames and neighbours.
//
// - `gather_near` (a pixel): the near field. Occlusion nearer than a block's
//   footprint is not in one ray a block; a horizon search over that
//   footprint and no farther gives it at every pixel (V), and the signal is
//   divided by V at its traced pixel and multiplied by the same V at each
//   pixel (`gi_resolve_pixels`), so the rays' estimate is exact where it was
//   traced and the near field moves it between the pixels of a block. A
//   surface whose occlusion is its own (`gbuffer_own_occlusion`: a traced
//   terrain's short sky rays, a meadow's) brings its V in its material
//   occlusion, which the lighting multiplies in itself.
// - `gather_rays` (a texel): its traced pixel's ray (by the guide, or cosine
//   about the pixel's normal) into the stream `gi_pixels`, for one texel in GATHER
//   period its previous ray again, and the previous texel that saw the
//   surface, if any.
// - `gather_more_header`, `gather_more` (a further row): a texel with no such
//   texel (its surface has just come into view) has no history to add its
//   ray to: more rays of its own, within the frame's budget of them.
// - `gather_lamps` (a lamp ray): what a lamp lights close by, found from the
//   lamp ("The lamps' side" below).
// - `gather_hits` (a texel): its ray's hit lit as GI lights a hit
//   (`gi_hit_light`, read at the ray's footprint there: the cell's
//   prefiltered indirect light; a side the cache has no cell for, the
//   probes'), its direct light a light query of its own (`gi_pixels` light
//   batch), exact at the hit: a cell's direct light is its point's, which
//   near a light differs across the cell far more than its indirect does.
//   Its mark claims the cell: the gather is the cache's one claimer.
// - `gather_shadow` (a query): its light sample's light at the hit, waiting
//   on a shadow ray (`gi_pixels_shadow`); and a texel's way to what it takes
//   of the lamps' rays.
// - `gather_validate` (a texel): the re-traced rays' light now, a tile of
//   texels at once; where it changed, a lower confidence for the denoiser.
// - `gather_signal` (a texel): its rays' light and the lamps', into the
//   signal; its ray, kept for the next frame's re-trace; and what its rays
//   brought, told to its cell of the guide.
// - `gather_guide`, `gather_guide_boards`, `gather_guide_take` (a cell of the
//   guide): what the frame's rays taught it (`gi_guide`).

// The frame (`GatherFrame`, gather.rs).
struct GatherFrame {
    // x, y: the internal size; z, w: the traced size (a texel a block).
    size: vec4<u32>,
    // x: the block's side; y: the frame (the graph's frame number, truncated:
    // the denoiser's); z: GATHER_* flags; w: the camera's coordinate space
    // (`SceneRay::space`).
    info: vec4<u32>,
    // x: one texel in this many sends its previous ray again a frame; y: this
    // frame's phase of them.
    retrace: vec4<u32>,
    // xyz: the camera's forward axis (view depth is along it); w: a pixel's
    // width a metre of view depth.
    forward: vec4<f32>,
    // xyz: this frame's eye (frame space; a kept ray starts from it).
    eye: vec4<f32>,
    // xyz: the previous frame's eye in this frame's space (moved by the
    // origin's change).
    previous_eye: vec4<f32>,
    // The further rays (`gather_more`): x their first row, y how many rows
    // the frame has for them, z the most a texel gets.
    more: vec4<u32>,
    // The lamps' rays (`gather_lamps`): x their first row, y how many, z how
    // many of them a texel weighs; zero where the frame has no light tree.
    lamps: vec4<u32>,
}

// The texels no previous one serves (`gather_rays`), and what each
// gets of the further rays (`gather_more_header`): `each`, and one more for
// one texel in `every` (0: none), as `GatherMore` rows in the list's order.
struct GatherNew {
    count: atomic<u32>,
    each: u32,
    every: u32,
    rows: u32,
    texels: array<u32>,
}

const GATHER_HAS_PREVIOUS: u32 = 1u;
const GATHER_TAGS: u32 = 4u;
// The pixels' direct light samples the lights their rays meet.
const GATHER_PIXELS_SAMPLED: u32 = 8u;

// A texel's ray kept for the next frame, 48 bytes (`KEPT_BYTES`): its
// surface's point from the eye at the frame's own precision (zero: none; a
// ray starts a few of GI's offsets off its surface, `gi_ray_offset`: 2 mm and
// 4e-6 of the distance, which a direction and distance from the eye do not
// keep past some tens of metres), its normal (8:8), its direction (16:16),
// how far it went (0: the sky; below 0: into an inside) and the cache's
// light there (`cache_light`: what a re-trace compares); then what the
// surface's texel got of late, a frame's mean luminance, and the frames it is
// the mean of (`guide_gets`), the share of its light that changed a frame
// (`CHANGE_FRAMES`), the light it is owed (packed): what was taken from it
// and is not its cell's (`guide_owed`); and what of the level its rays kept
// (`guide_given`).
struct GatherKept {
    from_x: f32,
    from_y: f32,
    from_z: f32,
    normal: u32,
    dir: u32,
    t: f32,
    cache: u32,
    level: f32,
    frames: f32,
    change: f32,
    own: u32,
    kept: f32,
}

// A kept ray unpacked.
struct Kept {
    valid: bool,
    at: vec3<f32>,
    normal: vec3<f32>,
    dir: vec3<f32>,
    t: f32,
    cache: vec2<f32>,
}

// A texel's light at its ray's hit (`gather_hits`, `gather_shadow`): the
// light it sends back but for its direct light where it has its own
// (`rest`, packed), that direct light waiting on a shadow ray (`light`,
// packed; `row` the shadow stream's row, GATHER_NONE: none; between the two
// passes `light` holds the sides that light themselves, `GiHitLight::own`,
// and `row` the light query's), the cache's whole light at the hit
// (`cache`, `cache_light` packed: what a re-trace compares), and the density, an area at
// the hit, with which the lamps' rays a texel weighs find it lit by the light
// sampled (`lamp`, "The lamps' side"; 0: they do not). A lamp's ray keeps its
// light query's `row`, its own light's `lamp` and its lamp's leaf (`lamps_from`).
struct GatherHitLight {
    rest: u32,
    light: u32,
    row: u32,
    cache: u32,
    lamp: f32,
    // A texel's own row: what the lamps' rays bring it (`lamps_weighed`,
    // RGB9E5 irradiance), the way to it (a packed unit vector) and its
    // shadow ray's row (GATHER_NONE: nothing).
    lamps: u32,
    lamps_dir: u32,
    lamps_row: u32,
    // The lamp's ray that is from: its light waits on that row's own
    // `lamps_row` too (a lamp's ray keeps there the way from what it met to
    // the point of the lamp that lights it; GATHER_NONE: a lamp without
    // extent, which the ray itself left from).
    lamps_from: u32,
    // The shadow row that tells whether a ray of the lamp's reaches the hit
    // (`lamp` counts only then); GATHER_NONE: the hit's own shadow ray does.
    lamp_way: u32,
}

const GATHER_NONE: u32 = 0xffffffffu;

fn gather_no_light() -> GatherHitLight {
    return GatherHitLight(0u, 0u, GATHER_NONE, 0u, 0.0, 0u, 0u, GATHER_NONE, GATHER_NONE, GATHER_NONE);
}

// A hit distance the denoiser takes as none (a half float's largest).
const GATHER_NO_HIT: f32 = 65504.0;
// What stands for the sky's (`cache_light`'s y): it starts no part again.
const SKY_UPDATES: f32 = 1.0;
// The least updates a part of a cell's light is the mean of once it has them
// (`cache::HISTORY_MIN`).
const CACHE_LEAST: u32 = 16u;
const CACHE_PARTS: u32 = 32u;
// The horizon search: slices across the pixel (two sides each).
const NEAR_SLICES: u32 = 4u;

@group(0) @binding(0) var<uniform> gather: GatherFrame;
@group(0) @binding(1) var<storage, read> cameras: array<Camera>;
@group(0) @binding(2) var gbuf_depth: texture_depth_2d;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var surface_tags: texture_2d<f32>;
@group(0) @binding(5) var gbuf_orm: texture_2d<f32>;
// The near field (`gather_near`): x V (what the signal is divided by at its
// traced pixel), y what a pixel's resolved irradiance is multiplied by (V,
// or V over the material occlusion the lighting multiplies in itself).
@group(0) @binding(6) var near_out: texture_storage_2d<rgba16float, write>;
// The stream `gi_pixels`: a texel's ray at its index, then the re-traced
// samples' rays, then the further rays.
@group(0) @binding(7) var<storage, read_write> rays: array<SceneRay>;
// The texels' rays kept: the previous frame's, and this frame's.
@group(0) @binding(8) var<storage, read> previous: array<GatherKept>;
@group(0) @binding(9) var<storage, read_write> kept_rays: array<GatherKept>;
// A texel's: x the first and z the number of its further rays, y the
// confidence its light still holds (`gather_validate`), w the
// previous frame's texel that saw its surface, plus 1 (0: none).
@group(0) @binding(10) var<storage, read_write> texels: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read> hits: array<SceneHit>;
@group(0) @binding(12) var<storage, read> surfaces: array<SceneSurface>;
@group(0) @binding(13) var near_field: texture_2d<f32>;
@group(0) @binding(14) var history_pixels: texture_2d<f32>;
// The drawn face at a pixel (`history::FACE`, `history_face`).
@group(0) @binding(46) var guide_face: texture_2d<u32>;
@group(0) @binding(15) var signal0: texture_storage_2d<rgba16float, write>;
@group(0) @binding(16) var signal1: texture_storage_2d<rgba16float, write>;
// Whether every tracer answered in full this frame: x the stream
// `gi_pixels`, y its shadow rays.
@group(0) @binding(17) var<uniform> gather_answer: vec4<u32>;
@group(0) @binding(18) var<uniform> frame_gi: GiFrame;
@group(0) @binding(19) var<storage, read> gi_probes: array<u32>;
@group(0) @binding(20) var<uniform> gi_trace: GiTrace;
@group(0) @binding(21) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(22) var sky_radiance: texture_3d<f32>;
@group(0) @binding(39) var sky_radiance_sampler: sampler;
@group(0) @binding(23) var<uniform> radiance_cache_frame: RadianceCacheFrame;
@group(0) @binding(24) var<storage, read_write> radiance_cache_slots: array<RadianceCacheSlot>;
@group(0) @binding(25) var<storage, read_write> radiance_cache_entries: array<RadianceCacheEntry>;
@group(0) @binding(26) var<storage, read> rays_in: array<SceneRay>;
// The light batch `gi_pixels`: its count (from 0), its queries, the
// samples the samplers left.
@group(0) @binding(27) var<storage, read_write> light_header: array<atomic<u32>, 4>;
@group(0) @binding(28) var<storage, read_write> light_queries: array<LightQuery>;
@group(0) @binding(29) var<storage, read> light_samples: array<LightSample>;
@group(0) @binding(30) var<storage, read_write> hit_light: array<GatherHitLight>;
// The shadow stream `gi_pixels_shadow`: rows from 0, the count in its
// header; read back after its tracers (34).
@group(0) @binding(31) var<storage, read_write> shadow_rays: array<SceneRay>;
@group(0) @binding(32) var<storage, read_write> shadow_hits: array<SceneHit>;
@group(0) @binding(33) var<storage, read_write> shadow_header: array<atomic<u32>, 4>;
@group(0) @binding(34) var<storage, read> shadow_answers: array<SceneHit>;
// The frame's statistics: the shadow stream's count (`rays.gi_pixels_shadow`).
@group(0) @binding(38) var<storage, read_write> stats: array<atomic<u32>>;
@group(0) @binding(40) var<storage, read_write> ray_origins: array<u32>;
// The density batch `gi_pixels_pdf`: hits with emission ask light samplers
// whether the pixels' direct light already covers them (`gather_hits` ->
// `gather_shadow`), as the probes' do, so sampled emitters are not counted twice
// and emitters nothing samples are not lost (`GATHER_PIXELS_SAMPLED`).
@group(0) @binding(41) var<storage, read_write> pdf_header: array<atomic<u32>, 4>;
@group(0) @binding(42) var<storage, read_write> pdf_queries: array<LightPdfQuery>;
@group(0) @binding(43) var<storage, read> pdf_densities: array<f32>;
// Per-texel `(packed_emitted, pdf_row)` (GATHER_NONE when no emission).
@group(0) @binding(44) var<storage, read_write> gather_emission: array<vec2<u32>>;
@group(0) @binding(47) var<storage, read_write> new_texels: GatherNew;
// The stream `gi_pixels`'s header, its count with the further rays.
@group(0) @binding(48) var<storage, read_write> ray_header: array<u32, 4>;

// The frame's light tree (`frame_light_tree`).
@group(0) @binding(49) var<storage, read> light_tree_nodes: array<LightTreeNode>;
@group(0) @binding(50) var<storage, read> light_tree_leaves: array<u32>;
@group(0) @binding(51) var<storage, read> light_tree_info: LightTreeInfo;
// Where the light comes from in each part of the scene (`gi_guide`).
@group(0) @binding(52) var<storage, read_write> guide: array<GuideCell>;
// What this frame's samples tell it.
@group(0) @binding(53) var<storage, read_write> guide_told: array<GuideTold>;

override GATHER_LIGHTS_MET: u32 = 0u;

fn hit_samples() -> u32 {
    return max((gather.info.z >> 8u) & 0xffu, 1u);
}
override GATHER_SHADOW_STAT: u32 = 0u;
override GATHER_RAYS_STAT: u32 = 0u;
// The hits' states (`gi.hits.pixels.*`: GI_HIT_STATES).
override PIXEL_HIT_STAT_0: u32 = 0u;
override PIXEL_HIT_STAT_1: u32 = 0u;
override PIXEL_HIT_STAT_2: u32 = 0u;
override PIXEL_HIT_STAT_3: u32 = 0u;
override PIXEL_HIT_STAT_4: u32 = 0u;
override PIXEL_HIT_STAT_5: u32 = 0u;
override PIXEL_HIT_STAT_6: u32 = 0u;
override PIXEL_HIT_STAT_7: u32 = 0u;
override PIXEL_HIT_STAT_8: u32 = 0u;

fn pixel_hit_stat(k: u32) -> u32 {
    switch k {
        case 0u: { return PIXEL_HIT_STAT_0; }
        case 1u: { return PIXEL_HIT_STAT_1; }
        case 2u: { return PIXEL_HIT_STAT_2; }
        case 3u: { return PIXEL_HIT_STAT_3; }
        case 4u: { return PIXEL_HIT_STAT_4; }
        case 5u: { return PIXEL_HIT_STAT_5; }
        case 6u: { return PIXEL_HIT_STAT_6; }
        case 7u: { return PIXEL_HIT_STAT_7; }
        default: { return PIXEL_HIT_STAT_8; }
    }
}

fn internal_size() -> vec2<u32> {
    return gather.size.xy;
}

fn traced_size() -> vec2<u32> {
    return gather.size.zw;
}

fn side() -> u32 {
    return gather.info.x;
}

// The frame point at pixel `q` and whether it holds a surface.
fn position_at(q: vec2<i32>) -> vec4<f32> {
    let depth = textureLoad(gbuf_depth, q, 0);
    if helio_is_sky(depth) { return vec4<f32>(0.0); }
    let uv = (vec2<f32>(q) + 0.5) / vec2<f32>(internal_size());
    let h = cameras[0].view_proj_inv * vec4<f32>(helio_uv_to_ndc(uv), depth, 1.0);
    return vec4<f32>(h.xyz / h.w, 1.0);
}

// The drawn face's normal at pixel `q`, which holds a surface.
fn face_at(q: vec2<i32>) -> vec3<f32> {
    return history_face(textureLoad(guide_face, q, 0).r);
}

// A pixel's width at frame point `x` (its view depth times the pixel's
// angle).
fn footprint_at(x: vec3<f32>) -> f32 {
    return gather.forward.w * max(dot(x - gather.eye.xyz, gather.forward.xyz), 0.0);
}

// Whether the surface at pixel `q` was drawn through a remap (a portal's
// chain): its light is the probes' (the resolve's own path).
fn remapped(q: vec2<i32>) -> bool {
    if (gather.info.z & GATHER_TAGS) == 0u { return false; }
    return gbuffer_remap_of(textureLoad(surface_tags, q, 0).xy) >= 0;
}

// The texel traced at internal pixel `p`'s block this frame.
fn traced_pixel(b: vec2<u32>) -> vec2<u32> {
    return denoise_traced_pixel(b, gather.info.y, side(), internal_size());
}

// ── The rays kept ───────────────────────────────────────────────────────────

// `k` unpacked, its point held from eye `eye`.
fn kept_unpack(k: GatherKept, eye: vec3<f32>) -> Kept {
    var x: Kept;
    let v = vec3<f32>(k.from_x, k.from_y, k.from_z);
    // A surface point is never the eye itself (the near plane).
    x.valid = any(v != vec3<f32>(0.0));
    if !x.valid { return x; }
    x.at = eye + v;
    x.normal = reservoir_normal(k.normal);
    x.dir = scene_unpack_unit(k.dir);
    x.t = k.t;
    x.cache = unpack2x16float(k.cache);
    return x;
}

// The ray that left surface point `at` (normal `n`) along `dir`, went
// `t` and found the cache's light `cache` (`GatherHitLight::cache`), kept from eye `eye`.
fn kept_pack(at: vec3<f32>, n: vec3<f32>, dir: vec3<f32>, t: f32, cache: u32, eye: vec3<f32>) -> GatherKept {
    let v = reservoir_from_eye(at, eye);
    return GatherKept(v.x, v.y, v.z, reservoir_normal_word(n), scene_pack_unit(dir), t, cache, 0.0, 0.0, 0.0, 0u, 0.0);
}

// ── The near field ──────────────────────────────────────────────────────────

// The largest block side (`TraceBlock::Sixteen`): the near field's search
// reaches this many pixels from its own.
const NEAR_REACH: i32 = 4;
// A workgroup's 8x8 pixels and NEAR_REACH around them: their frame points
// (w 0: no surface or past the image), read once a workgroup.
const NEAR_TILE: i32 = 16;
var<workgroup> near_tile: array<vec4<f32>, 256>;
var<workgroup> near_origin: vec2<i32>;

// The frame point at pixel `q` (within NEAR_REACH of the workgroup's
// pixels), from the tile.
fn tile_at(q: vec2<i32>) -> vec4<f32> {
    let t = q - near_origin + NEAR_REACH;
    return near_tile[t.y * NEAR_TILE + t.x];
}

// The share of the cosine-weighted hemisphere about `n` at pixel `p`
// (frame point `x`) that the depth buffer leaves open within distance `r`:
// along each of NEAR_SLICES directions across the screen and both their
// sides, the highest occluder within `r` over the tangent plane (elevation
// e) closes the elevations below it, a share sin^2 e of that azimuth's
// cosine-weighted measure; the mean over the 2 NEAR_SLICES azimuths. Every
// pixel out to `steps` along each direction is searched (no stochastic
// steps: the term needs no history of its own).
fn horizon(p: vec2<i32>, x: vec3<f32>, n: vec3<f32>, r: f32, steps: i32) -> f32 {
    let size = vec2<i32>(internal_size());
    var open = 0.0;
    for (var k = 0u; k < NEAR_SLICES; k++) {
        let angle = (f32(k) + 0.5) * PI / f32(NEAR_SLICES);
        let dir = vec2<f32>(cos(angle), sin(angle));
        for (var s = -1; s <= 1; s += 2) {
            var highest = 0.0;
            for (var j = 1; j <= steps; j++) {
                let q = p + vec2<i32>(round(dir * f32(s * j)));
                if any(q < vec2<i32>(0)) || any(q >= size) { break; }
                let o = tile_at(q);
                if o.w == 0.0 { continue; }
                let v = o.xyz - x;
                let distance = length(v);
                if distance > r || distance < 1e-6 { continue; }
                highest = max(highest, dot(v, n) / distance);
            }
            open += 1.0 - highest * highest;
        }
    }
    return open / f32(2u * NEAR_SLICES);
}

// A workgroup's pixels' V (below 0: no surface), for their blocks' means
// (a block's side, 1, 2 or 4, divides the workgroup's 8).
var<workgroup> near_v: array<f32, 64>;

@compute @workgroup_size(8, 8)
fn gather_near(@builtin(global_invocation_id) id: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(local_invocation_id) local: vec3<u32>) {
    // The tile: four points a lane.
    let origin = vec2<i32>(group.xy * 8u);
    let size = vec2<i32>(internal_size());
    if li == 0u { near_origin = origin; }
    for (var k = 0u; k < 4u; k++) {
        let t = i32(li + 64u * k);
        let q = origin - NEAR_REACH + vec2<i32>(t % NEAR_TILE, t / NEAR_TILE);
        var point = vec4<f32>(0.0);
        if all(q >= vec2<i32>(0)) && all(q < size) { point = position_at(q); }
        near_tile[t] = point;
    }
    workgroupBarrier();
    let p = vec2<i32>(id.xy);
    let inside = all(id.xy < internal_size());
    var at = vec4<f32>(0.0);
    if inside { at = tile_at(p); }
    // This pixel's V, and what the lighting multiplies in itself (the
    // material occlusion where the occlusion is the surface's own: a traced
    // terrain's short sky rays, a meadow's).
    var v = -1.0;
    var own = 1.0;
    if at.w > 0.0 {
        v = 1.0;
        if (gather.info.z & GATHER_TAGS) != 0u && gbuffer_own_occlusion(textureLoad(surface_tags, p, 0).xy) {
            own = textureLoad(gbuf_orm, p, 0).r;
            v = own;
        } else {
            // About the drawn face: a normal map would count the surface's
            // own plane as an occluder. Over a block's footprint at the
            // pixel: what one ray a block misses.
            let r = f32(side()) * footprint_at(at.xyz);
            v = horizon(p, at.xyz, face_at(p), r, i32(side()));
        }
    }
    near_v[li] = v;
    workgroupBarrier();
    if !inside { return; }
    if at.w == 0.0 {
        textureStore(near_out, p, vec4<f32>(1.0, 1.0, 0.0, 0.0));
        return;
    }
    // The block's mean V over its pixels that hold a surface: the rays'
    // estimate (its traced pixel any of them, `denoise_traced_pixel`) is the
    // block's mean light, and each pixel takes its V's share of it, so the
    // near field moves light between a block's pixels and never changes
    // their mean (a ray that meets a near occluder sends its light, which a
    // division by the traced pixel's V would count again).
    let b = (local.xy / side()) * side();
    var sum = 0.0;
    var count = 0.0;
    for (var y = 0u; y < side(); y++) {
        for (var x = 0u; x < side(); x++) {
            let w = near_v[(b.y + y) * 8u + b.x + x];
            if w >= 0.0 {
                sum += w;
                count += 1.0;
            }
        }
    }
    let mean = sum / max(count, 1.0);
    let share = select(1.0, v / mean, mean > 0.0);
    textureStore(near_out, p, vec4<f32>(mean, share / max(own, 1e-4), 0.0, 0.0));
}

// ── Rays ────────────────────────────────────────────────────────────────────

// A unit direction cosine-distributed about `n` (the frame BSDF's frame).
fn cosine_about(n: vec3<f32>, u: vec2<f32>) -> vec3<f32> {
    let frame = bsdf_frame(surface_data(vec3<f32>(1.0), n, 1.0, 0.0, vec3<f32>(0.0)));
    return normalize(bsdf_to_world(frame, bsdf_cosine_direction(u)));
}

// A ray leaving frame point `x` (normal `n`) along `dir` for the block of
// pixels it stands for: off the surface by `gi_ray_offset`, as wide as the
// block's footprint there (`block_width`), spreading as one of the rays the
// denoiser's history accumulates (GI_RAY_SPREAD: sqrt(2 pi / 32), a 32-frame
// history's share of the hemisphere). Its footprint at a hit,
// `width + spread t`, is the patch the estimate stands for: the cache's cell
// it reads and the terrain's level a tracer may stop at.
fn block_width(x: vec3<f32>) -> f32 {
    return f32(side()) * footprint_at(x);
}

fn leaving(x: vec3<f32>, n: vec3<f32>, width: f32, dir: vec3<f32>) -> SceneRay {
    let cone = scene_cone_in_space(scene_ray_cone(width, GI_RAY_SPREAD, RAY_MASK_ALL), gather.info.w);
    return SceneRay(x + n * scene_surface_offset(x, width), GI_RAY_REACH, dir, cone);
}

fn no_ray() -> SceneRay {
    return SceneRay(vec3<f32>(0.0), 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u);
}

// Whether texel `i`'s previous ray is sent again this frame, and its row: one
// texel in GATHER period, rows after every texel's own.
fn retraced(i: u32) -> bool {
    return i % gather.retrace.x == gather.retrace.y;
}

fn retrace_row(i: u32) -> u32 {
    let traced = traced_size();
    return traced.x * traced.y + i / gather.retrace.x;
}

// ── The lamps' side ─────────────────────────────────────────────────────────
//
// What a lamp lights within its own reach (the box it hangs under, the wall
// it is on, the ceiling over a bulb) is small, and can be thousands of times
// brighter than all else: light falls off as 1 / d^2 with the distance d to a
// lamp. A texel's ray meets that patch once in thousands, and brings back a
// value as many times too large: a bright dot, which the denoiser spreads and
// keeps. In a nave lit by chandeliers under their boxes such hits were 26% of
// the bounced light.
//
// From the lamp the patch is most of what there is: a few rays from the
// frame's lamps, their directions even over what each lights (`gather_lamps`),
// find such patches with the density per area
//     q(y) = P(lamp) cos_y / (omega d^2)
// for a lamp that sends its light into the solid angle omega: the same 1/d^2.
// A texel weighs `gather.lamps.z` of them as samples of its own light, beside
// its own ray, whose density at y is p(y) = cos_x cos_y / (pi r^2). Both
// bring the light that lamp sends y and y sends on, so each is weighed by the
// balance heuristic (Veach) over the two: where the lamp is near, the lamps'
// rays stand for it; elsewhere the texel's own. The sum has the mean either
// alone has, and no sample of it is larger than pi times what y sends, or
// 1 / q times it.
//
// A lamp with an extent (a glowing bulb's mesh) sends its rays from the ball
// round it, as if from its middle: d is from there, inside the ball q is
// none, and what the lamp gives y is a light sample's, with a shadow ray of
// its own. That a ray from the middle reaches y no longer follows from y
// being lit, so a texel's own hit asks (`lamp_way`), and only where it
// matters: near the lamp, seen from the texel (`lamp_near`).

// A lamp's leaf in the light tree and the probability it is drawn with; 0:
// none.
struct LampChoice {
    leaf: u32,
    probability: f32,
}

// How near a lamp a point must be, squared, against its distance to the
// texel, squared, for the lamp's rays to stand for it where the lamp has an
// extent: one ray in 32 of the texel's finds a patch no wider than that, once
// in the denoiser's history.
const LAMP_NEAR: f32 = 1.0 / 32.0;

// The middle of leaf `n`'s lamp (xyz) and the radius of the ball round it.
fn lamp_ball(n: LightTreeNode) -> vec4<f32> {
    return vec4<f32>(0.5 * (n.lo + n.hi), 0.5 * length(n.hi - n.lo));
}

fn lamp_has_extent(n: LightTreeNode) -> bool {
    return (light_record_flags(n.info) & LIGHT_RECORD_DELTA) == 0u;
}

// What node `n` weighs in the choice of a lamp: its power as it falls off
// toward the camera, so the rays go to the lamps the view is among; no more
// than from a metre away, so one beside the camera leaves the others theirs.
fn lamp_weight(n: LightTreeNode) -> f32 {
    if !(n.power > 0.0) || (light_record_flags(n.info) & LIGHT_RECORD_INFINITE) != 0u
        || !light_tree_sees_space(gather.info.w, n.spaces) { return 0.0; }
    let ball = lamp_ball(n);
    let to = ball.xyz - gather.eye.xyz;
    return n.power / max(dot(to, to), max(ball.w * ball.w, 1.0));
}

// A lamp drawn with `u` in [0, 1).
fn lamp_choose(u: f32) -> LampChoice {
    if light_tree_info.finite == 0u { return LampChoice(0u, 0.0); }
    var at = light_tree_info.root;
    var left = u;
    var probability = 1.0;
    // As deep as the choice over the tree goes (`light_tree_probability`).
    for (var level = 0u; level < 128u; level++) {
        let n = light_tree_nodes[at];
        if (n.second & LIGHT_TREE_LEAF) != 0u { break; }
        let first = lamp_weight(light_tree_nodes[n.first]);
        let sum = first + lamp_weight(light_tree_nodes[n.second]);
        if !(sum > 0.0) { return LampChoice(at, 0.0); }
        let share = first / sum;
        if left < share {
            at = n.first;
            probability *= share;
            left = min(left / share, 0.99999994);
        } else {
            at = n.second;
            probability *= 1.0 - share;
            left = clamp((left - share) / (1.0 - share), 0.0, 0.99999994);
        }
    }
    return LampChoice(at, select(0.0, probability, lamp_weight(light_tree_nodes[at]) > 0.0));
}

// The probability `lamp_choose` draws leaf `leaf` with.
fn lamp_probability(leaf: u32) -> f32 {
    if !(lamp_weight(light_tree_nodes[leaf]) > 0.0) { return 0.0; }
    var probability = 1.0;
    var child = leaf;
    for (var level = 0u; level < 128u; level++) {
        let parent = light_tree_nodes[child].parent;
        if parent == LIGHT_TREE_NONE { break; }
        let n = light_tree_nodes[parent];
        let a = lamp_weight(light_tree_nodes[n.first]);
        let b = lamp_weight(light_tree_nodes[n.second]);
        probability *= select(b, a, n.first == child) / max(a + b, 1e-30);
        child = parent;
    }
    return probability;
}

// The leaf of light `light` of the frame (LIGHT_TREE_NONE: none).
fn lamp_leaf(light: u32) -> u32 {
    if gather.lamps.z == 0u || light_id_sampler(light) == 0u || light_tree_info.finite == 0u { return LIGHT_TREE_NONE; }
    let record = light_tree_record(light_id_sampler(light), light_id_local(light));
    if record >= light_tree_info.records { return LIGHT_TREE_NONE; }
    return light_tree_leaves[record];
}

// The cosine of the widest angle from its axis lamp `n` sends light at: the
// cone its normals span and its emission past them.
fn lamp_cone(n: LightTreeNode) -> f32 {
    let cos_o = light_record_cos_o(n.cones);
    let cos_e = light_record_cos_e(n.cones);
    if cos_o <= -1.0 || (light_record_flags(n.info) & LIGHT_RECORD_TWO_SIDED) != 0u { return -1.0; }
    let angle = acos(clamp(cos_o, -1.0, 1.0)) + acos(clamp(cos_e, -1.0, 1.0));
    return select(cos(angle), -1.0, angle >= PI);
}

// The density per area with which the lamps' rays a texel weighs find point
// `y`, whose face's normal is `face`, from the lamp of leaf `leaf`.
fn lamp_density(leaf: u32, y: vec3<f32>, face: vec3<f32>) -> f32 {
    let n = light_tree_nodes[leaf];
    let ball = lamp_ball(n);
    let from_lamp = y - ball.xyz;
    let d2 = dot(from_lamp, from_lamp);
    if d2 <= ball.w * ball.w { return 0.0; }
    let dir = from_lamp / sqrt(max(d2, 1e-12));
    let cone = lamp_cone(n);
    if dot(scene_unpack_unit(n.axis), dir) < cone { return 0.0; }
    return f32(gather.lamps.z) * lamp_probability(leaf) * abs(dot(face, dir)) / (2.0 * PI * (1.0 - cone) * max(d2, 1e-12));
}

// Whether the rays of leaf `leaf`'s lamp stand for point `y` as a texel
// `r2` (squared) away gets its light.
fn lamp_near(leaf: u32, y: vec3<f32>, r2: f32) -> bool {
    let n = light_tree_nodes[leaf];
    let from_lamp = y - lamp_ball(n).xyz;
    return !lamp_has_extent(n) || dot(from_lamp, from_lamp) < LAMP_NEAR * r2;
}

// Lamp ray `j`'s numbers: the lamp's, even over the frame's rays, and the
// direction's.
fn lamp_choice(j: u32) -> LampChoice {
    let shift = frame_unit(frame_hash(gather.info.y ^ 0x5bd1e995u));
    return lamp_choose(min((f32(j) + shift) / f32(gather.lamps.y), 0.99999994));
}

// A lamp's ray: from the lamp, evenly over the directions it sends light in.
@compute @workgroup_size(RAY_STREAM_GROUP)
fn gather_lamps(@builtin(global_invocation_id) id: vec3<u32>) {
    let j = ray_stream_row(id);
    if j >= gather.lamps.y { return; }
    let row = gather.lamps.x + j;
    rays[row].t_max = 0.0;
    if gather.lamps.z == 0u { return; }
    let choice = lamp_choice(j);
    if choice.probability <= 0.0 { return; }
    let n = light_tree_nodes[choice.leaf];
    let ball = lamp_ball(n);
    let cone = lamp_cone(n);
    let u = texel_sample(gather.info.y, j, 0x3c6ef372u);
    let z = mix(1.0, cone, u.x);
    let across = sqrt(max(1.0 - z * z, 0.0));
    let axis = scene_unpack_unit(n.axis);
    let side = normalize(cross(select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(axis.y) > 0.9), axis));
    let dir = normalize(side * (across * cos(2.0 * PI * u.y)) + cross(axis, side) * (across * sin(2.0 * PI * u.y)) + axis * z);
    // As wide as its share of the lamp's directions.
    let spread = sqrt(2.0 * PI * (1.0 - cone) / f32(gather.lamps.y));
    rays[row] = SceneRay(
        ball.xyz + ball.w * dir,
        min(n.range, GI_RAY_REACH),
        dir,
        scene_cone_in_space(scene_ray_cone(ball.w * spread, spread, RAY_MASK_ALL), gather.info.w),
    );
}

// The density `along` (a solid angle) of a ray along unit `dir`, per area at the
// point it meets (normal `m`), `d2` its distance squared.
fn density_there(along: f32, m: vec3<f32>, dir: vec3<f32>, d2: f32) -> f32 {
    return along * abs(dot(m, dir)) / max(d2, 1e-12);
}

// What the lamps' rays bring a texel: irradiance, the unit way to where it
// comes from and that point.
struct LampsLight {
    light: vec3<f32>,
    dir: vec3<f32>,
    sample: vec3<f32>,
    // The lamp's ray it is from.
    row: u32,
}

// What the lamps' rays bring texel `i`, whose surface is at `x` with normal
// `n` and drawn face `face`: of as many of them as `gather.lamps.z`, evenly over the frame's, one
// drawn by what it brings (`frame_reservoir`), standing for them all, its way
// from here not traced yet. Most are behind the surface or its face, so what is
// cheap to tell of one comes first, and its guide is read for the first that is not.
fn lamps_weighed(i: u32, x: vec3<f32>, n: vec3<f32>, face: vec3<f32>) -> LampsLight {
    var kept = LampsLight(vec3<f32>(0.0), n, x, GATHER_NONE);
    var g: Guide;
    var guided = false;
    var c = reservoir_combine();
    for (var k = 0u; k < gather.lamps.z; k++) {
        let at = (f32(k) + choice(i, 48u + k)) / f32(gather.lamps.z);
        let row = gather.lamps.x + min(u32(at * f32(gather.lamps.y)), gather.lamps.y - 1u);
        let sampled = hit_light[row].row;
        let density = hit_light[row].lamp;
        if rays_in[row].t_max <= 0.0 || sampled == GATHER_NONE || density <= 0.0 { continue; }
        let t = hits[row].t;
        if t <= 0.0 || scene_hit_inside(hits[row]) { continue; }
        let point = rays_in[row].origin + rays_in[row].dir * t;
        let to = point - x;
        let d2 = dot(to, to);
        if d2 < 1e-12 || dot(n, to) <= 0.0 || dot(face, to) <= 0.0 { continue; }
        // (A light sample at a lamp's hit may be another's.)
        let leaf = hit_light[row].lamps_from;
        if light_sample_light(light_samples[sampled]) != light_tree_nodes[leaf].first || !lamp_near(leaf, point, d2) { continue; }
        let dir = to / sqrt(d2);
        let normal = scene_surface_face(surfaces[row]);
        let cosine = dot(n, dir) * abs(dot(normal, dir)) / d2;
        if cosine <= 0.0 { continue; }
        let lit = gi_hit_direct(surfaces[row], dir, light_samples[sampled], GI_SIDE_NEAR | GI_SIDE_FAR);
        if !lit.lit { continue; }
        if !guided {
            let own = texel_guide(i, x, n);
            g = guide_at(own.at, own.cell, x, n);
            guided = true;
        }
        let own = density_there(guide_along(&g, dot(n, dir) / PI, dir).density, normal, dir, d2);
        // The balance heuristic: this side's share over its density.
        let brings = lit.light * scene_way_through(hits[row], surfaces[row]) * (cosine / (own + density));
        let y = luminance(brings);
        c = reservoir_add(c, k, y, y, 1.0, choice(i, 56u + k));
        if c.chosen == k && y > 0.0 { kept = LampsLight(brings / y, dir, point, row); }
    }
    kept.light *= c.sum;
    return kept;
}

// Whether stream row `row` is a lamp's ray.
fn lamp_row(row: u32) -> bool {
    return row >= gather.lamps.x && row - gather.lamps.x < gather.lamps.y;
}

// Whether stream row `row` is a ray whose hit is lit as a sample: a texel's
// own or a further one, not a re-trace's.
fn sample_row(row: u32) -> bool {
    let traced = traced_size();
    return row < traced.x * traced.y || (row >= gather.more.x && row - gather.more.x < gather.more.y);
}

// What the random numbers at row `row`'s hit are drawn by: the texel of a
// texel's own ray; a further ray's own direction, since which row it got is
// not the same from run to run.
fn row_key(row: u32, ray: SceneRay) -> u32 {
    let traced = traced_size();
    if row < traced.x * traced.y { return row; }
    return frame_hash(bitcast<u32>(ray.dir.x) ^ frame_hash(bitcast<u32>(ray.dir.z)));
}

// The guide as texel `i` uses it this frame at its surface point `x` (normal
// `n`): the same for all its rays, so each counts by the same mixture.
struct TexelGuide {
    // Its cell (GUIDE_NONE: none yet), and whether the guide is that cell's:
    // its board's until the cell has learned from a frame. (Not until the cell
    // is there: another texel makes it between this one's ray and its light.)
    cell: u32,
    own: bool,
    at: GuideAt,
}

fn texel_guide(i: u32, x: vec3<f32>, n: vec3<f32>) -> TexelGuide {
    let at = guide_cell_at(x, n, distance(x, gather.eye.xyz), gather.forward.w * f32(side()), gather.info.w, i ^ frame_hash(gather.info.y ^ 0x632be5abu));
    let cell = guide_find(at.key);
    return TexelGuide(cell, guide_learned(cell), at);
}

// Texel `i`'s ray in frame `frame`'s direction (its traced pixel's surface
// this frame). A direction past the drawn face (a normal map tilts the
// hemisphere into it) leads into the surface itself, whose own light it would
// bring back from a hand's breadth away: it is drawn and not traced, a sample
// of no light, as a path tracer's path that ends there.
struct TexelRay {
    ray: SceneRay,
    origin: u32,
    at: vec3<f32>,
    normal: vec3<f32>,
}

fn texel_ray(i: u32, p: vec2<i32>, frame: u32) -> TexelRay {
    let at = position_at(p);
    if at.w == 0.0 || remapped(p) { return TexelRay(no_ray(), 0u, vec3<f32>(0.0), vec3<f32>(0.0)); }
    let n = helio_gbuffer_normal(textureLoad(gbuf_normal, p, 0).xyz);
    let u = texel_sample(i, frame, 0u);
    let own = texel_guide(i, at.xyz, n);
    var g = guide_at(own.at, own.cell, at.xyz, n);
    let guided = guide_draw(&g, frame_unit(frame_hash(i ^ frame_hash(frame ^ 0xd1b54a35u))), u);
    let dir = select(cosine_about(n, u), guided.xyz, guided.w > 0.0);
    var ray = leaving(at.xyz, n, block_width(at.xyz), dir);
    if dot(face_at(p), dir) <= 0.0 { ray.t_max = GATHER_LOST; }
    return TexelRay(ray, SCENE_ORIGIN_SURFACE, at.xyz, n);
}

// The reach of a ray drawn into its own surface: no tracer takes it.
const GATHER_LOST: f32 = -1.0;

// Whether `ray` is a texel's sample, traced or lost.
fn drawn(ray: SceneRay) -> bool {
    return ray.t_max > 0.0 || ray.t_max == GATHER_LOST;
}

// The previous frame's texel, plus 1, that saw the surface at traced pixel
// `p` (0: none): the previous block its surface's footprint held most of,
// where that block's traced point is this surface point seen from here:
// within the block's reach on the same surface, and nothing the depth buffer
// shows between them (a block across an occluder's foot).
fn previous_texel(p: vec2<i32>, at: vec3<f32>, normal: vec3<f32>) -> u32 {
    if (gather.info.z & GATHER_HAS_PREVIOUS) == 0u { return 0u; }
    let traced = traced_size();
    let hp = history_pixel(textureLoad(history_pixels, p, 0), vec2<u32>(p));
    let taps = history_taps(hp);
    var best = 0u;
    for (var k = 1u; k < 4u; k++) {
        if taps.weights[k] > taps.weights[best] { best = k; }
    }
    if taps.weights[best] <= 0.0 { return 0u; }
    let q = clamp(history_tap(taps, best), vec2<i32>(0), vec2<i32>(internal_size()) - 1);
    let was = vec2<u32>(q) / side();
    if any(was >= traced) { return 0u; }
    let j = was.y * traced.x + was.x;
    let was_ray = kept_unpack(previous[j], gather.previous_eye.xyz);
    if !was_ray.valid { return 0u; }
    let footprint = footprint_at(at);
    if distance(at, was_ray.at) > block_reach(footprint)
        || surface_stops_weight(at, normal, face_at(p), was_ray.at, was_ray.normal, footprint) <= 0.0
        || !surface_stops_seen(p, screen_pixel(was_ray.at), at, normal, was_ray.at, was_ray.normal) {
        return 0u;
    }
    return j + 1u;
}

@compute @workgroup_size(8, 8)
fn gather_rays(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = traced_size();
    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    let p = vec2<i32>(traced_pixel(id.xy));
    let own = texel_ray(i, p, gather.info.y);
    rays[i] = own.ray;
    ray_origins[i] = own.origin;
    var served = 0u;
    if drawn(own.ray) {
        served = previous_texel(p, own.at, own.normal);
        if served == 0u { new_texels.texels[atomicAdd(&new_texels.count, 1u)] = i; }
    }
    texels[i] = vec4<f32>(0.0, 1.0, 0.0, f32(served));
    if retraced(i) {
        var check = no_ray();
        var check_origin = 0u;
        let k = kept_unpack(previous[i], gather.previous_eye.xyz);
        if (gather.info.z & GATHER_HAS_PREVIOUS) != 0u && k.valid && k.cache.y > 0.0 {
            check = leaving(k.at, k.normal, block_width(k.at), k.dir);
            check_origin = SCENE_ORIGIN_SURFACE;
        }
        let rr = retrace_row(i);
        rays[rr] = check;
        ray_origins[rr] = check_origin;
    }
}

// The further rays shared out: as many as the new texels take, at most the
// frame's rows for them, evenly over the texels.
@compute @workgroup_size(1)
fn gather_more_header() {
    let count = atomicLoad(&new_texels.count);
    let budget = min(gather.more.y, count * gather.more.z);
    let each = budget / max(count, 1u);
    let left = budget - each * count;
    var every = 0u;
    var rows = each * count;
    if left > 0u {
        every = (count + left - 1u) / left;
        rows += (count + every - 1u) / every;
    }
    new_texels.each = each;
    new_texels.every = every;
    new_texels.rows = rows;
    let groups = ray_stream_groups(gather.more.x + rows);
    ray_header = array<u32, 4>(groups.x, groups.y, groups.z, gather.more.x + rows);
    atomicAdd(&stats[GATHER_RAYS_STAT], rows);
}

// A further ray: its texel's place in the list of new ones, which of that
// texel's it is, and how many that texel has.
struct GatherMore {
    place: u32,
    k: u32,
    total: u32,
}

// Row `r` of the further rays: `every` texels in a run, the first with one
// ray more than the others' `each`.
fn further(r: u32) -> GatherMore {
    let each = new_texels.each;
    let every = new_texels.every;
    if every == 0u { return GatherMore(r / each, r % each, each); }
    let run = every * each + 1u;
    let first = r / run * every;
    let at = r % run;
    if at <= each { return GatherMore(first, at, each + 1u); }
    let after = at - each - 1u;
    return GatherMore(first + 1u + after / each, after % each, each);
}

// A further ray, in the direction its texel would have sent one some frames
// ago had it been in view then: with this frame's, evenly over the
// hemisphere (`texel_sample`'s lattice).
@compute @workgroup_size(RAY_STREAM_GROUP)
fn gather_more(@builtin(global_invocation_id) id: vec3<u32>) {
    let r = ray_stream_row(id);
    if r >= gather.more.y { return; }
    let row = gather.more.x + r;
    if r >= new_texels.rows {
        rays[row] = no_ray();
        ray_origins[row] = 0u;
        return;
    }
    let which = further(r);
    let i = new_texels.texels[which.place];
    let traced = traced_size();
    let p = vec2<i32>(traced_pixel(vec2<u32>(i % traced.x, i / traced.x)));
    let more = texel_ray(i, p, gather.info.y - 1u - which.k);
    rays[row] = more.ray;
    ray_origins[row] = more.origin;
    if which.k == 0u {
        texels[i].x = f32(r);
        texels[i].z = f32(which.total);
    }
}

// ── Shading ─────────────────────────────────────────────────────────────────

fn luminance(c: vec3<f32>) -> f32 {
    return bsdf_luminance(c);
}

// The internal pixel frame point `x` projects to this frame.
fn screen_pixel(x: vec3<f32>) -> vec2<i32> {
    let clip = cameras[0].view_proj * vec4<f32>(x, 1.0);
    let uv = helio_ndc_to_uv(clip.xy / clip.w);
    return clamp(vec2<i32>(floor(uv * vec2<f32>(internal_size()))), vec2<i32>(0), vec2<i32>(internal_size()) - 1);
}

// The frame point at internal pixel `q` and a pixel's footprint there (0:
// the sky), as the surface stops' walk reads the depth buffer
// (`surface_stops_seen`).
fn surface_stops_point(q: vec2<i32>) -> vec4<f32> {
    let o = position_at(q);
    if o.w == 0.0 { return vec4<f32>(0.0); }
    return vec4<f32>(o.xyz, footprint_at(o.xyz));
}

// How far from a texel's point a previous one's may be and still be the same
// place's: a block's diagonal (the traced pixel anywhere in the previous
// block) and a pixel (the reprojection's rounding).
fn block_reach(footprint: f32) -> f32 {
    return (1.41421356 * f32(side()) + 1.0) * footprint;
}

// The cache's whole light at a hit (the front side's cell, read without
// claiming it, as a reader in the air: a light that changed shows wherever
// the cell holds), what a re-trace compares: x its luminance, y the updates
// its direct and its other light are the means of, each CACHE_LEAST at most
// (`cache_parts`; 0: no light held). One of fewer than before: the cache's own
// test found that light changed, and that part started again. (Past CACHE_LEAST
// a part's history grows and shrinks with its noise, which says nothing of the
// light.) The hit's own glow counts where the
// gather's sample holds it: with the lights sampled at the pixels it does
// not, and an emitter that brightened would leave its rise in the sample on
// top of the direct light's.
fn cache_light(point: vec3<f32>, side: vec3<f32>, footprint: f32, surface: SceneSurface, space: u32, dir: vec3<f32>) -> vec2<f32> {
    let face = scene_surface_face(surface);
    let s = bsdf_facing(scene_surface_unpack(surface), face, -dir);
    let c = radiance_cache_read(point, side, space, footprint, any(surface_transmission(s) > vec3<f32>(0.0)));
    if !c.found { return vec2<f32>(0.0); }
    let refl = bsdf_directional_albedo(s, max(dot(s.normal, -dir), 0.0));
    let glow = select(s.emissive, vec3<f32>(0.0), (gather.info.z & GATHER_PIXELS_SAMPLED) != 0u);
    return vec2<f32>(luminance(refl * (c.direct + c.indirect) / PI + glow), cache_parts(c.history));
}

fn cache_parts(updates: vec2<u32>) -> f32 {
    let parts = min(updates, vec2<u32>(CACHE_LEAST));
    return f32(1u + parts.x + CACHE_PARTS * parts.y);
}

// Whether a part of a cell's light started again between `before` and `now`
// (`cache_light`'s y).
fn cache_restarted(before: f32, now: f32) -> bool {
    let was = u32(before) - 1u;
    let is = u32(now) - 1u;
    return is % CACHE_PARTS < was % CACHE_PARTS || is / CACHE_PARTS < was / CACHE_PARTS;
}

// What a ray of row `row` met: the hit's point, the normal of the side the
// ray met and its distance (0: a miss, below 0: an inside).
struct Met {
    t: f32,
    point: vec3<f32>,
    normal: vec3<f32>,
}

fn met(row: u32) -> Met {
    let ray = rays_in[row];
    let hit = hits[row];
    var m: Met;
    if hit.t <= 0.0 {
        m.normal = ray.dir;
        return m;
    }
    m.point = ray.origin + ray.dir * hit.t;
    if scene_hit_inside(hit) {
        m.t = -hit.t;
        m.normal = -ray.dir;
        return m;
    }
    m.t = hit.t;
    let face = scene_surface_face(surfaces[row]);
    m.normal = select(face, -face, dot(face, ray.dir) > 0.0);
    return m;
}

var<workgroup> w_rows: atomic<u32>;
var<workgroup> w_base: u32;
var<workgroup> w_pdf_rows: atomic<u32>;
var<workgroup> w_pdf_base: u32;
var<workgroup> w_states: array<atomic<u32>, GI_HIT_STATES>;

// A workgroup of 64 rows: each sample's hit's light (module docs), its light
// queries in one block of the batch.
@compute @workgroup_size(RAY_STREAM_GROUP)
fn gather_hits(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if li == 0u {
        atomicStore(&w_rows, 0u);
        atomicStore(&w_pdf_rows, 0u);
    }
    if li < GI_HIT_STATES { atomicStore(&w_states[li], 0u); }
    workgroupBarrier();
    let i = ray_stream_row(id);
    let sampled = sample_row(i);
    let lamp = lamp_row(i);
    var key = 0u;
    // A lamp's ray asks for its own lamp's light alone.
    let k = select(hit_samples(), 1u, lamp);
    var asked_light = 0u;
    var light = gather_no_light();
    var query_pos = vec3<f32>(0.0);
    var query_footprint = 0.0;
    var query_normal = vec3<f32>(0.0, 1.0, 0.0);
    var query_both = false;
    var query_space = 0u;
    var query_seed = 0u;
    var query_arrives = 0.0;
    var query_samples = 0u;
    var want = false;
    var emit_packed = 0u;
    var pdf_query = LightPdfQuery(vec3<f32>(0.0), 0.0, 0u, 0u, 0u, 0u);
    var want_pdf = false;
    if sampled && rays_in[i].t_max > 0.0 && gather_answer.x != 0u {
        let ray = rays_in[i];
        key = row_key(i, ray);
        let m = met(i);
        let eye = gi_trace.eye.xyz;
        if m.t == 0.0 {
            let sky = gi_sky_radiance((ray.origin - eye) * 0.001, ray.dir);
            light.rest = scene_pack_radiance(sky);
            light.cache = pack2x16float(vec2<f32>(luminance(sky), SKY_UPDATES));
        } else if m.t > 0.0 {
            let surface = surfaces[i];
            let footprint = scene_ray_footprint(ray, m.t);
            let space = scene_ray_space(ray);
            let lit = gi_hit_light(m.point - eye, ray.dir, footprint, surface, space, true, false, true, false, false);
            atomicAdd(&w_states[lit.miss], 1u);
            if lit.finer { atomicAdd(&w_states[GI_HIT_FINER], 1u); }
            if lit.claimed { atomicAdd(&w_states[select(GI_HIT_CLAIMED, GI_HIT_CLAIMED_FINER, lit.finer)], 1u); }
            light.rest = scene_pack_radiance(lit.reflected);
            if any(lit.emitted > vec3<f32>(0.0)) {
                emit_packed = scene_pack_radiance(lit.emitted);
                pdf_query = light_pdf_query_of(
                    light_query_point(ray.origin, 0.0, ray.dir, false, vec2<f32>(0.0), 0u, space),
                    i,
                );
                want_pdf = true;
            }
            light.cache = pack2x16float(cache_light(m.point, m.normal, footprint, surface, space, ray.dir));
            // Its direct light: `k` light-tree candidates evaluated by weighted
            // RIS (1 shadow ray), two-sided where light passes through it.
            let s = bsdf_facing(scene_surface_unpack(surface), scene_surface_face(surface), -ray.dir);
            query_seed = frame_hash(key ^ gather.info.y * 0x9e3779b9u);
            query_pos = m.point;
            query_footprint = footprint;
            query_normal = s.normal;
            query_both = any(surface_transmission(s) > vec3<f32>(0.0));
            query_space = space;
            query_arrives = lit.arrives;
            query_samples = lit.samples;
            light.light = GI_SIDE_NEAR | GI_SIDE_FAR;
            want = true;
        }
    } else if lamp && rays_in[i].t_max > 0.0 && gather_answer.x != 0u {
        let ray = rays_in[i];
        let m = met(i);
        if m.t > 0.0 {
            light.lamps_from = lamp_choice(i - gather.lamps.x).leaf;
            let n = light_tree_nodes[light.lamps_from];
            // One with an extent is sampled as any light is.
            asked_light = select(n.first, 0u, lamp_has_extent(n));
            query_seed = frame_hash(row_key(i, ray) ^ gather.info.y * 0x9e3779b9u);
            key = row_key(i, ray);
            query_pos = m.point;
            query_footprint = scene_ray_footprint(ray, m.t);
            query_normal = m.normal;
            query_both = true;
            query_space = scene_ray_space(ray);
            light.lamp = lamp_density(light.lamps_from, m.point, m.normal);
            want = true;
        }
    }
    var slot = 0u;
    if want { slot = atomicAdd(&w_rows, k); }
    var pdf_slot = 0u;
    if want_pdf { pdf_slot = atomicAdd(&w_pdf_rows, 1u); }
    workgroupBarrier();
    if li == 0u {
        let here = atomicLoad(&w_rows);
        w_base = select(0u, atomicAdd(&light_header[3], here), here > 0u);
        let phere = atomicLoad(&w_pdf_rows);
        w_pdf_base = select(0u, atomicAdd(&pdf_header[3], phere), phere > 0u);
    }
    if li < GI_HIT_STATES {
        let count = atomicLoad(&w_states[li]);
        if count > 0u { atomicAdd(&stats[pixel_hit_stat(li)], count); }
    }
    workgroupBarrier();
    if want {
        light.row = w_base + slot;
        if lamp && asked_light != 0u {
            // (A lamp without extent has one point.)
            light_queries[light.row] = light_query_at(query_pos, query_footprint, query_normal, query_both, asked_light, 0u, query_space);
        }
        for (var j = 0u; j < k && asked_light == 0u; j++) {
            let u = texel_sample(key, gather.info.y, 1u + j);
            let sj = frame_hash(query_seed ^ (j * 0x9e3779b9u));
            let query = light_query_known(light_query_point(query_pos, query_footprint, query_normal, query_both, u, sj, query_space), query_arrives, query_samples);
            light_queries[light.row + j] = query;
            // (What is known goes along to the choice among the samples.)
            light.light |= query.space & LIGHT_QUERY_KNOWN;
        }
    }
    if lamp { hit_light[i] = light; }
    if sampled {
        hit_light[i] = light;
        if want_pdf {
            let pdf_at = w_pdf_base + pdf_slot;
            pdf_queries[pdf_at] = pdf_query;
            gather_emission[i] = vec2<u32>(emit_packed, pdf_at);
        } else {
            gather_emission[i] = vec2<u32>(0u, GATHER_NONE);
        }
    }
}

// The light batch's dispatch for the samplers, from its count.
@compute @workgroup_size(1)
fn gather_hits_header() {
    let count = atomicLoad(&light_header[3]);
    let light_header_groups = ray_stream_groups(count);
    atomicStore(&light_header[0], light_header_groups.x);
    atomicStore(&light_header[1], light_header_groups.y);
    atomicStore(&light_header[2], light_header_groups.z);
    let pdf_count = atomicLoad(&pdf_header[3]);
    let pdf_groups = ray_stream_groups(pdf_count);
    atomicStore(&pdf_header[0], pdf_groups.x);
    atomicStore(&pdf_header[1], pdf_groups.y);
    atomicStore(&pdf_header[2], pdf_groups.z);
}

// A workgroup of 64 rows: each sample's light sample's light at its hit,
// waiting on a shadow ray from the side the light is on, the shadow rays in
// one block of the stream.
@compute @workgroup_size(RAY_STREAM_GROUP)
fn gather_shadow(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if li == 0u { atomicStore(&w_rows, 0u); }
    workgroupBarrier();
    let i = ray_stream_row(id);
    let lit_row = sample_row(i);
    var light = gather_no_light();
    var shadow: SceneRay;
    // The shadow row's question: the light sampled and the hit left.
    var asked = SceneHit(0.0, 0u, 0u, 0u);
    var want = false;
    // A texel's own row: the way to what the lamps' rays bring it.
    var lamps_ray: SceneRay;
    var want_lamps = false;
    // Whether a lamp's ray reaches the hit.
    var way_ray: SceneRay;
    var want_way = false;
    let traced = traced_size();
    if i < traced.x * traced.y && gather.lamps.z > 0u && drawn(rays_in[i]) {
        let q = vec2<i32>(traced_pixel(vec2<u32>(i % traced.x, i / traced.x)));
        let x = position_at(q).xyz;
        let n = helio_gbuffer_normal(textureLoad(gbuf_normal, q, 0).xyz);
        let lamps = lamps_weighed(i, x, n, face_at(q));
        if any(lamps.light > vec3<f32>(0.0)) {
            let footprint = footprint_at(x);
            let off = scene_surface_offset(x, footprint);
            let o = x + n * off;
            let to = lamps.sample - o;
            lamps_ray = SceneRay(
                o,
                max(length(to) - 2.0 * scene_surface_offset(lamps.sample, footprint), 1e-4),
                normalize(to),
                scene_cone_in_space(scene_ray_cone(footprint, 0.0, RAY_MASK_ALL), gather.info.w),
            );
            light.lamps = scene_pack_radiance(lamps.light);
            light.lamps_dir = scene_pack_unit(lamps.dir);
            light.lamps_from = lamps.row;
            want_lamps = true;
        }
    }
    if lit_row {
        let hit = hit_light[i];
        light.rest = hit.rest;
        light.light = hit.light;
        light.row = hit.row;
        light.cache = hit.cache;
        let em = gather_emission[i];
        let sampled = GATHER_LIGHTS_MET != 0u && (gather.info.z & GATHER_PIXELS_SAMPLED) != 0u;
        if em.y != GATHER_NONE && (!sampled || pdf_densities[em.y] == 0.0) {
            light.rest = scene_pack_radiance(
                scene_unpack_radiance(light.rest) + scene_unpack_radiance(em.x),
            );
        }
        if light.row != GATHER_NONE {
            let k = hit_samples();
            let base_row = light.row;
            let sides = light.light;
            light.row = GATHER_NONE;
            light.light = 0u;
            let ray = rays_in[i];
            let key = row_key(i, ray);
            let surface = surfaces[i];
            let facing = bsdf_facing(scene_surface_unpack(surface), scene_surface_face(surface), -ray.dir);
            var query = light_query_point(ray.origin + ray.dir * hits[i].t, 0.0, facing.normal, any(surface_transmission(facing) > vec3<f32>(0.0)), vec2<f32>(0.0), 0u, scene_ray_space(ray));
            query.space |= sides & LIGHT_QUERY_KNOWN;
            var sum_w = 0.0;
            var chosen_w = 0.0;
            var chosen_sample: LightSample;
            var chosen_direct: GiHitDirect;
            for (var j = 0u; j < k; j++) {
                let cand = light_samples[base_row + j];
                let d = gi_hit_direct(surface, ray.dir, cand, sides);
                let w = select(0.0, luminance(d.light) * light_tree_holds(query, light_sample_light(cand)), d.lit);
                if w > 0.0 {
                    sum_w += w;
                    let u_ris = frame_unit(frame_hash(key ^ (gather.info.y * 0x9e3779b9u) ^ (j * 0x85ebca6bu)));
                    if sum_w == w || u_ris * sum_w < w {
                        chosen_sample = cand;
                        chosen_direct = d;
                        chosen_w = w;
                    }
                }
            }
            if chosen_w > 0.0 {
                let t = hits[i].t;
                let p = ray.origin + ray.dir * t;
                let footprint = scene_ray_footprint(ray, t);
                let ris_light = chosen_direct.light * (sum_w / (f32(k) * chosen_w));
                shadow = gi_shadow_ray(p, chosen_direct.side, chosen_sample, footprint, scene_ray_space(ray));
                asked = scene_occlusion_ask(chosen_sample.light, scene_hit_origin(hits[i]));
                light.light = scene_pack_radiance(ris_light);
                let leaf = lamp_leaf(light_sample_light(chosen_sample));
                if leaf != LIGHT_TREE_NONE && lamp_near(leaf, p, t * t) {
                    light.lamp = lamp_density(leaf, p, scene_surface_face(surface));
                    let n = light_tree_nodes[leaf];
                    want_way = light.lamp > 0.0 && lamp_has_extent(n);
                    if want_way {
                        let ball = lamp_ball(n);
                        let face = scene_surface_face(surface);
                        let off = scene_surface_offset(p, footprint);
                        let o = p + face * select(-off, off, dot(face, ball.xyz - p) > 0.0);
                        let to = ball.xyz - o;
                        way_ray = SceneRay(o, max(length(to) - ball.w, 1e-4), normalize(to),
                            scene_cone_in_space(scene_ray_cone(0.0, 0.0, RAY_MASK_ALL), scene_ray_space(ray)));
                    }
                }
                want = true;
            }
        }
    }
    if lamp_row(i) && hit_light[i].row != GATHER_NONE && rays_in[i].t_max > 0.0 {
        // What a lamp with an extent gives what its ray met, from the point of
        // it sampled.
        let sample = light_samples[hit_light[i].row];
        let n = light_tree_nodes[hit_light[i].lamps_from];
        if lamp_has_extent(n) && light_sample_found(sample) && light_sample_light(sample) == n.first {
            let m = met(i);
            let footprint = scene_ray_footprint(rays_in[i], m.t);
            let face = scene_surface_face(surfaces[i]);
            let side = select(-face, face, dot(face, light_sample_dir(sample)) > 0.0);
            shadow = gi_shadow_ray(m.point, side, sample, footprint, scene_ray_space(rays_in[i]));
            asked = scene_occlusion_ask(sample.light, scene_hit_origin(hits[i]));
            want = true;
        }
    }
    var slot = 0u;
    let wanted = u32(want) + u32(want_way) + u32(want_lamps);
    if wanted > 0u { slot = atomicAdd(&w_rows, wanted); }
    workgroupBarrier();
    if li == 0u {
        let here = atomicLoad(&w_rows);
        w_base = select(0u, atomicAdd(&shadow_header[3], here), here > 0u);
    }
    workgroupBarrier();
    if want_lamps {
        light.lamps_row = w_base + slot + u32(want) + u32(want_way);
        shadow_rays[light.lamps_row] = lamps_ray;
        // From a surface of the view.
        shadow_hits[light.lamps_row] = scene_occlusion_ask(0u, SCENE_ORIGIN_SURFACE);
    }
    if want {
        light.row = w_base + slot;
        shadow_rays[light.row] = shadow;
        shadow_hits[light.row] = asked;
    }
    if want_way {
        light.lamp_way = w_base + slot + 1u;
        shadow_rays[light.lamp_way] = way_ray;
        shadow_hits[light.lamp_way] = scene_occlusion_ask(0u, scene_hit_origin(hits[i]));
    }
    if lit_row {
        hit_light[i] = light;
    } else if want {
        hit_light[i].lamps_row = light.row;
    }
}

// The shadow stream's dispatch for the tracers, from its count.
@compute @workgroup_size(1)
fn gather_shadow_header() {
    let count = atomicLoad(&shadow_header[3]);
    let shadow_header_groups = ray_stream_groups(count);
    atomicStore(&shadow_header[0], shadow_header_groups.x);
    atomicStore(&shadow_header[1], shadow_header_groups.y);
    atomicStore(&shadow_header[2], shadow_header_groups.z);
    atomicAdd(&stats[GATHER_SHADOW_STAT], count);
}

// Row `i`'s ray's light: the rest and its direct light, of which the ray
// stands for `share`, through its shadow
// ray (none on a frame the shadow rays were answered short of: the sample is
// not taken).
fn hit_radiance(i: u32, share: f32) -> vec3<f32> {
    let l = hit_light[i];
    var c = scene_unpack_radiance(l.rest);
    if l.row != GATHER_NONE {
        c += share * scene_unpack_radiance(l.light) * scene_occlusion_through(shadow_answers[l.row]);
    }
    return c;
}

// What a workgroup's re-traced rays found, summed: x how much light changed in
// cells that started again, y how much more or less rays brought that met
// something else than they did, z that squared, w the weight of all the rays.
var<workgroup> wg_change: array<vec4<f32>, VALIDATE_RAYS>;
// A validated tile's side in texels, and its texels.
const VALIDATE_TILE: u32 = 16u;
const VALIDATE_RAYS: u32 = VALIDATE_TILE * VALIDATE_TILE;
// What rays that met something else say of the light holds past this many times
// what as many would differ by with none changed.
const VALIDATE_CHANCE: f32 = 3.0;
// The frames a texel's change is the mean of. The denoiser takes its share for
// what every frame changes (`denoise_history_kept`): one ray of a tile, wrong
// once in a while, would leave it ten of 32 frames. Over these it is a share
// that leaves all; a lamp that goes out, cell by cell, is the same in the mean;
// and light that leaves at once is an eighth a frame, which leaves two frames,
// and few for as long as its cells take to find the new light.
const CHANGE_FRAMES: f32 = 8.0;

// How much of the light that reaches a place changed since the last frame:
// from the rays of a tile of 16x16 texels sent again (one texel in GATHER
// period, `gather_rays`), 64 of the same hemisphere. A ray's light changed
// where a cell started again since (the cache tests each cell's light over its
// own updates: whether two frames' values differ says little, a cell's value
// moves with every sample it takes, and a denoiser's history cut short for that
// shows the noise it was there to average), or where it meets something else
// than it did. By how much is the difference as a share of the larger, a ray
// weighed by its light against what its surface gets (the probes'), so a dark
// surface's count as a bright one's beside it, and no more than one ray however
// bright.
//
// (A cell's test is wrong once in some thousand updates. Each counts all the same:
// a lamp that goes out takes the cells' light one by one, one ray or none of a
// tile's a frame. `CHANGE_FRAMES` tells the two apart.)
//
// A ray through leaves meets another each time it is sent: whether it meets one
// is drawn (a cut-out by its cover over the ray's width), and they move. Half of
// such rays bring more than they did and half less, and the light is what it
// was. So these count by how far they lean one way: a door that shuts takes
// light from all of them. Taken for a change each, under trees next to nothing
// was left of any history, and the few rays in it showed as soft spots.
// The tiles move each frame.
@compute @workgroup_size(VALIDATE_TILE, VALIDATE_TILE)
fn gather_validate(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let traced = traced_size();
    let shift = frame_hash(gather.info.y ^ 0x2545f491u);
    let at = vec2<i32>(id.xy) - vec2<i32>(vec2<u32>(shift, shift >> 8u) % VALIDATE_TILE);
    let inside = all(at >= vec2<i32>(0)) && all(at < vec2<i32>(traced));
    let i = u32(max(at.y, 0)) * traced.x + u32(max(at.x, 0));
    var found = vec4<f32>(0.0);
    if inside && retraced(i) && gather_answer.x != 0u {
        let row = retrace_row(i);
        let ray = rays_in[row];
        if ray.t_max > 0.0 {
            let k = kept_unpack(previous[i], gather.previous_eye.xyz);
            let m = met(row);
            var now = vec2<f32>(0.0);
            var same = m.t == 0.0 && k.t == 0.0;
            if m.t == 0.0 {
                now = vec2<f32>(luminance(gi_sky_radiance((ray.origin - gi_trace.eye.xyz) * 0.001, ray.dir)), SKY_UPDATES);
            } else if m.t > 0.0 {
                let footprint = scene_ray_footprint(ray, m.t);
                now = cache_light(m.point, m.normal, footprint, surfaces[row], scene_ray_space(ray), ray.dir);
                // The same point: the ray left the same place along the same
                // line, so a tracer finds it at the same distance but for its
                // own rounding (2^-8 of the distance) and the start's offset.
                same = k.t != 0.0 && abs(m.t - k.t) <= 2.0 * scene_surface_offset(m.point, footprint) + k.t / 256.0;
            }
            let most = max(now.x, k.cache.x);
            if now.y > 0.0 && most > 0.0 {
                let gets = luminance(gi_irradiance(k.at - gi_trace.eye.xyz, k.normal).rgb);
                let weight = most / (most + max(gets, 0.0));
                let by = weight * (now.x - k.cache.x) / most;
                found.w = weight;
                if !same {
                    found.y = by;
                    found.z = by * by;
                } else if cache_restarted(k.cache.y, now.y) {
                    found.x = abs(by);
                }
            }
        }
    }
    wg_change[li] = found;
    workgroupBarrier();
    for (var s = VALIDATE_RAYS / 2u; s > 0u; s >>= 1u) {
        if li < s { wg_change[li] += wg_change[li + s]; }
        workgroupBarrier();
    }
    let tile = wg_change[0];
    let changed = tile.x + max(abs(tile.y) - VALIDATE_CHANCE * sqrt(tile.z), 0.0);
    if inside { texels[i].y = select(1.0, saturate(1.0 - changed / tile.w), tile.w > 0.0); }
}

// What stream row `row`'s ray, sent from a surface of normal `n` with `density`
// (a solid angle), brings it: irradiance, its light times the cosine over that.
fn ray_brings(row: u32, density: f32, n: vec3<f32>) -> vec3<f32> {
    if rays_in[row].t_max <= 0.0 || density <= 0.0 { return vec3<f32>(0.0); }
    let dir = rays_in[row].dir;
    let m = met(row);
    // What the lamps' rays find of the same light is theirs ("The lamps'
    // side").
    let lamp = hit_light[row].lamp;
    var share = 1.0;
    let way = hit_light[row].lamp_way;
    if lamp > 0.0 && (way == GATHER_NONE || any(scene_occlusion_through(shadow_answers[way]) > vec3<f32>(0.0))) {
        let own = density_there(density, m.normal, dir, m.t * m.t);
        share = own / (own + lamp);
    }
    return hit_radiance(row, share) * scene_way_through(hits[row], surfaces[row]) * (max(dot(n, dir), 0.0) / density);
}

// A draw in [0, 1) of texel `i` this frame, `k` telling its draws apart.
fn choice(i: u32, k: u32) -> f32 {
    return f32(frame_hash(frame_hash(i ^ (k * 0x85ebca6bu)) ^ gather.info.y * 0x27d4eb2fu) >> 8u) / 16777216.0;
}

@compute @workgroup_size(8, 8)
fn gather_signal(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = traced_size();
    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    let b = vec2<i32>(id.xy);
    let t = texels[i];
    let p = vec2<i32>(traced_pixel(id.xy));
    kept_rays[i] = GatherKept(0.0, 0.0, 0.0, 0u, 0u, 0.0, 0u, 0.0, 0.0, 0.0, 0u, 0.0);
    var input = DenoiseIrradianceInput(vec4<f32>(0.0, 0.0, 0.0, GATHER_NO_HIT), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    let at = position_at(p);
    if at.w == 0.0 || remapped(p) {
        // The sky and remapped content: no sample (the denoiser skips the
        // sky; the resolve takes the probes for remapped pixels).
        textureStore(signal0, b, input.signal0);
        textureStore(signal1, b, input.signal1);
        return;
    }
    let footprint = footprint_at(at.xyz);
    let n = helio_gbuffer_normal(textureLoad(gbuf_normal, p, 0).xyz);
    let ray = rays_in[i];
    if gather_answer.x == 0u || gather_answer.y == 0u || !drawn(ray) {
        // No light sampled this frame: the probes' irradiance at the traced
        // pixel (a sample of no light would be taken as dark), the
        // denoiser's history kept.
        input = denoise_irradiance_add(input, PI * gi_irradiance_on(at.xyz - gi_trace.eye.xyz, n, face_at(p), true).rgb, n);
        input.signal0.w = f32(side()) * footprint;
    } else {
        // Its ray and its further ones, all drawn alike: their mean.
        let more = u32(t.z);
        let share = 1.0 / f32(more + 1u);
        let own = texel_guide(i, at.xyz, n);
        var g = guide_at(own.at, own.cell, at.xyz, n);
        var mean = guide_mean_at(own.at, own.cell);
        // (A place new to the guide goes by the probes.)
        if mean.even < 0.0 { mean.even = luminance(PI * gi_irradiance_on(at.xyz - gi_trace.eye.xyz, n, face_at(p), true).rgb); }
        var cell = own.cell;
        if cell == GUIDE_NONE { cell = guide_claim(own.at.key); }
        var counter = cell;
        if guide_new(cell) { counter = guide_counter(cell, guide_find(own.at.board)); }
        // What it got of late, as far as its light still holds
        // (`gather_validate`).
        var was = 0.0;
        var kept_was = 0.0;
        var frames = 0.0;
        var change = 0.0;
        var left = vec3<f32>(0.0);
        if t.w > 0.0 {
            let before = u32(t.w) - 1u;
            change = mix(previous[before].change, 1.0 - texels[before].y, 1.0 / CHANGE_FRAMES);
            was = previous[before].level;
            kept_was = previous[before].kept;
            frames = previous[before].frames * (1.0 - change);
            left = scene_unpack_radiance(previous[before].own) * (1.0 - change);
        }
        let gets = guide_gets(mean.even, was, frames);
        let most = guide_most(g.part, gets);
        // What it is owed itself, as much as it gets at most: a find by a lamp
        // is a slow rise there and no flash.
        let back = left * min(gets / max(luminance(left), 1e-30), 1.0);
        left -= back;
        var got = 0.0;
        for (var k = 0u; k <= more; k++) {
            let row = select(gather.more.x + u32(t.x) + k - 1u, i, k == 0u);
            let dir = rays_in[row].dir;
            let went = guide_along(&g, max(dot(n, dir), 0.0) / PI, dir);
            let brings = ray_brings(row, went.density, n);
            let y = luminance(brings);
            let keeps = guide_keeps(most, y);
            let t = met(row).t;
            let owed = select(1.0, guide_owed(own.at, t), t > 0.0);
            left += share * (1.0 - owed) * (1.0 - keeps) * brings;
            guide_tell(cell, counter, own.at, went.place, g.part, own.own, y, brings * (owed * (1.0 - keeps)), share, k == 0u, row, vec2<f32>(choice(i, 80u + 2u * k), choice(i, 81u + 2u * k)), gather.info.y);
            input = denoise_irradiance_add(input, share * keeps * brings, dir);
            got += share * keeps * y;
        }
        // Its cell's light back, by what its rays kept of late.
        frames = min(frames + 1.0, GUIDE_FRAMES);
        let kept_now = kept_was + (got - kept_was) / frames;
        // (No more than it gets: one find a new texel kept is no measure.)
        let by = min(kept_now, gets);
        guide_tell_kept(counter, by, choice(i, 79u));
        let given = guide_given(mean, by) + back;
        input = denoise_irradiance_add(input, given, ray.dir);
        got += luminance(given);
        // What the lamps' rays bring, where its way is free.
        let lamps = hit_light[i];
        if lamps.lamps_row != GATHER_NONE {
            var through = scene_occlusion_through(shadow_answers[lamps.lamps_row]);
            let lit = hit_light[lamps.lamps_from].lamps_row;
            if lit != GATHER_NONE { through *= scene_occlusion_through(shadow_answers[lit]); }
            let brings = scene_unpack_radiance(lamps.lamps) * through;
            let dir = scene_unpack_unit(lamps.lamps_dir);
            let y = luminance(brings);
            let keeps = guide_keeps(GUIDE_MOST * gets, y);
            let owed = guide_owed(own.at, distance(at.xyz, met(lamps.lamps_from).point));
            left += (1.0 - owed) * (1.0 - keeps) * brings;
            guide_tell_beside(cell, counter, y, brings * (owed * (1.0 - keeps)), choice(i, 78u));
            input = denoise_irradiance_add(input, keeps * brings, dir);
            got += keeps * y;
        }
        // How far its ray went (a lost one: nowhere).
        let went = select(0.0, met(i).t, ray.t_max > 0.0);
        var kept = kept_pack(at.xyz, n, ray.dir, went, lamps.cache, gather.eye.xyz);
        kept.frames = frames;
        kept.level = was + (got - was) / frames;
        kept.kept = kept_now;
        kept.change = change;
        // No more than a full history can bring.
        kept.own = scene_pack_radiance(left * min(GUIDE_FRAMES * gets / max(luminance(left), 1e-30), 1.0));
        kept_rays[i] = kept;
        // The hit distance the denoiser holds a record over: this frame's
        // ray's, no nearer than a block's footprint (what is nearer is the
        // near field's); what the changes of late leave of its light.
        input.signal0.w = max(select(GATHER_NO_HIT, went, went > 0.0), f32(side()) * footprint);
        input.signal1.w = 1.0 - change;
    }
    textureStore(signal0, b, input.signal0);
    textureStore(signal1, b, input.signal1);
}

// ── The guide ───────────────────────────────────────────────────────────────

fn guide_met(row: u32) -> GuideMet {
    let ray = rays_in[row];
    // (No hit, and sent: the sky.)
    let far = select(max(met(row).t, 0.0), GUIDE_SKY, hits[row].t == 0.0 && ray.t_max > 0.0);
    return GuideMet(ray.origin, ray.dir, far, luminance(hit_radiance(row, 1.0)));
}

// A cell of the guide: what this frame's rays taught it (`guide_learn`).
@compute @workgroup_size(64)
fn gather_guide(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < GUIDE_CELLS { guide_learn(id.x, gather.info.y); }
}

@compute @workgroup_size(64)
fn gather_guide_boards(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < GUIDE_CELLS { guide_learn_board(id.x, gather.info.y); }
}

@compute @workgroup_size(64)
fn gather_guide_take(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < GUIDE_CELLS { guide_take(id.x, gather.info.y); }
    if id.x == 0u { guide_learn_scene(); }
}
