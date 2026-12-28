//!use helio_prelude
//!use frame_sky
//!use sky_radiance
//!use frame_ray_stream
//!use frame_ray_surface
//!use frame_surface
//!use frame_bsdf
//!use frame_indirect_diffuse
//!use frame_light_samples
//!use frame_radiance_cache
//!use frame_surface_stops
//!use frame_history
//!use frame_denoise_irradiance
//!use gi_common
//!use gi_sample
//!use frame_hash
//!use gi_rays
//!use gi_hit
//!use gi_guide
//!use gi_guide_learn
// Traced reflections (README.md, "Reflections"): a ray a block of internal
// pixels along a direction drawn from the pixel's specular lobe,
// followed from smooth surface to smooth surface for the bounces the settings
// ask for, into the frame's denoiser's radiance signal; then the frame's
// indirect-specular layer at every pixel.
//
// What a hit sends back (`reflect_segment`): where the last frame showed that
// surface, the lit colour it had on screen (`reflect_seen`), and the path
// ends there. Elsewhere: the radiance cache's light on
// the surface the ray met, as its diffuse lobe reflects it (none for a
// metal, `gi_hit`), what it emits (its own material's), and what its
// specular lobe reflects (the split sum, as the lighting composites a
// pixel's): of a further ray's light while the surface is smooth and the
// path has bounces left, of the cache's indirect light turned toward the lobe
// where it is rough or the path ends (`reflect_probes`).
//
// - `reflect_rays` (a texel): its traced pixel's ray into the stream
//   `gi_reflections`: a visible normal of the pixel's GGX lobe (Dupuy and
//   Benyoub 2023), the view mirrored about it, or into one of the places
//   such rays have learned light comes from (`reflect_guide`). No ray for the sky, a pixel a
//   remap drew, or a surface rougher than the traced limit: that texel's path
//   holds no sample from the start, and the stream has no row for it.
// - `reflect_bounce` (a ray, once a bounce): what bounce `REFLECT_BOUNCE`'s
//   ray met, into its texel's path, and the next bounce's ray. The next
//   stream holds the paths that go on and nothing else, packed, each row's
//   texel beside it (as a wavefront tracer's queues: Laine et al., HPG 2013);
//   `reflect_finish` writes its header, as it does the first stream's.
// - `reflect_last` (a ray): what the last stream's ray met, into its path.
// - `reflect_light` (a texel): the path, as the denoiser's samples.
// - `reflect_apply` (a pixel): the layer. Smooth surfaces take the filtered
//   rays; toward the traced limit and past it, the frame's indirect diffuse
//   at the pixel takes over, turned from the normal to the lobe's dominant
//   direction as the probes say (`reflect_probes`; a rough reflection reuses
//   the diffuse gather alike). So a rough metal is never left with no
//   indirect light.

struct ReflectFrame {
    // xy the internal size, zw the traced.
    size: vec4<u32>,
    // x the block's side, y the frame, z REFLECT_*, w the view's coordinate
    // space (a camera's `view_info.w`).
    info: vec4<u32>,
    // x the roughest surface that traces, y a pixel's width a metre of view
    // depth.
    tuning: vec4<f32>,
    forward: vec4<f32>,
    eye: vec4<f32>,
    // The camera's view-projection (jittered).
    view_proj: mat4x4<f32>,
}

// The surface tags are bound; the radiance read by `reflect_apply` is the
// denoiser's output (else the signal's own, a texel a block).
const REFLECT_TAGS: u32 = 1u;
const REFLECT_DENOISED: u32 = 2u;
// The share of the traced limit where the probes' light starts to take over.
const REFLECT_BLEND_FROM: f32 = 0.75;
// The widest a reflection ray's cone spreads (radians): past it a hit's
// textures are coarser than the cache's cells it is lit from.
const REFLECT_SPREAD_LIMIT: f32 = 0.45;
const REFLECT_NONE: u32 = 0xffffffffu;

struct ReflectOwnHit {
    // xyz: hit point (frame space); w: ray footprint at the hit.
    point_footprint: vec4<f32>,
    // xyz: incoming ray direction; w: bitcast<u32>(scene_hit_origin(hit)).
    dir_origin: vec4<f32>,
    // rgb: path throughput * own_scale before direct light; w: traced_spec_share.
    direct: vec4<f32>,
    // x: texel, y: sides | (space << 16u), z: shadow ray row (`REFLECT_NONE` if none),
    // w: next node in the texel's `hit_head` list.
    links: vec4<u32>,
    surface: SceneSurface,
}

// The bounce whose rays a pipeline reads: 0 the pixels' own ray, then each
// ray a path goes on with; a row a path that has one.
override REFLECT_BOUNCE: u32 = 0u;
// The frame statistic counting the rays of the stream `reflect_finish` closes.
override REFLECT_STAT: u32 = 0u;

// A texel's path between its bounces, 32 bytes.
struct ReflectPath {
    // What reaches the pixel of the rays read so far.
    radiance: vec3<f32>,
    // The pixel's own ray's hit distance (65504: the sky); below zero: no
    // sample.
    distance: f32,
    // The share of the next ray's light that reaches the pixel (its own ray's:
    // what it counts by the way it was drawn).
    throughput: vec3<f32>,
    // The pixel's own ray's direction (`scene_pack_unit`).
    direction: u32,
}

@group(0) @binding(0) var<uniform> reflect_frame: ReflectFrame;
@group(0) @binding(1) var<storage, read> cameras: array<Camera>;
@group(0) @binding(2) var gbuf_depth: texture_depth_2d;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var surface_tags: texture_2d<f32>;
@group(0) @binding(5) var gbuf_orm: texture_2d<f32>;
@group(0) @binding(6) var layer_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var<storage, read_write> rays: array<SceneRay>;
@group(0) @binding(8) var<storage, read_write> paths: array<ReflectPath>;
// A packed stream's rows: their count, then each row's texel. `rows_out` the
// stream being written, `rows_in` the one read.
@group(0) @binding(9) var<storage, read_write> rows_out: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read> rows_in: array<u32>;
// The header of the stream `rows_out` packs (`RayStreamHeader`'s words), and
// the frame's statistics.
@group(0) @binding(14) var<storage, read_write> header_out: array<u32, 4>;
@group(0) @binding(27) var<storage, read_write> frame_stats: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read> hits: array<SceneHit>;
@group(0) @binding(12) var<storage, read> surfaces: array<SceneSurface>;
@group(0) @binding(13) var reflected: texture_2d<f32>;
@group(0) @binding(15) var signal0: texture_storage_2d<rgba16float, write>;
@group(0) @binding(16) var signal1: texture_storage_2d<rgba16float, write>;
// x: whether every tracer answered the reflection stream in full; y: its shadow stream.
@group(0) @binding(17) var<uniform> reflect_answer: vec4<u32>;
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
// The last frame: its lit colour, its guides and the reprojection to it
// (`helio_frame_api::history`); one texel of depth 0 where a frame has none.
@group(0) @binding(28) var previous_lit: texture_2d<f32>;
@group(0) @binding(29) var previous_depth: texture_2d<f32>;
@group(0) @binding(30) var previous_normal: texture_2d<f32>;
@group(0) @binding(31) var<uniform> history_reprojection: HistoryReprojection;
@group(0) @binding(32) var<storage, read_write> ray_origins: array<u32>;
@group(0) @binding(33) var<storage, read_write> light_header: array<atomic<u32>, 4>;
@group(0) @binding(34) var<storage, read_write> light_queries: array<LightQuery>;
@group(0) @binding(35) var<storage, read> light_samples: array<LightSample>;
@group(0) @binding(36) var<storage, read_write> hit_light: array<ReflectOwnHit>;
@group(0) @binding(37) var<storage, read_write> shadow_rays: array<SceneRay>;
@group(0) @binding(38) var<storage, read_write> shadow_hits: array<SceneHit>;
@group(0) @binding(40) var<storage, read_write> shadow_header: array<atomic<u32>, 4>;
@group(0) @binding(41) var<storage, read> shadow_answers: array<SceneHit>;
@group(0) @binding(42) var<storage, read_write> hit_head: array<atomic<u32>>;
// The frame's indirect diffuse (`helio_frame_api::lighting::INDIRECT_DIFFUSE`),
// or one empty element.
@group(0) @binding(43) var<storage, read> indirect_diffuse: array<vec2<u32>>;
// The drawn face at a pixel (`history::FACE`, `history_face`).
@group(0) @binding(46) var surface_face: texture_2d<u32>;
// Where the reflections' light comes from in each part of the scene
// (`gi_guide`), and what this frame's rays tell of it.
@group(0) @binding(47) var<storage, read_write> guide: array<GuideCell>;
@group(0) @binding(48) var<storage, read_write> guide_told: array<GuideTold>;
// What each texel got of late (a luminance) and the frames that is the mean of:
// the last frame's (none in the view's first) and this one's.
@group(0) @binding(49) var<storage, read> levels_before: array<vec2<f32>>;
@group(0) @binding(50) var<storage, read_write> levels: array<vec2<f32>>;
@group(0) @binding(51) var history_pixels: texture_2d<f32>;

// The share of the screen, from its border, over which a hit goes from its
// own lighting to the screen's colour, so nothing switches at the edge.
const REFLECT_SEEN_EDGE: f32 = 0.04;

struct Receiver {
    x: vec3<f32>,
    n: vec3<f32>,
    roughness: f32,
    // False: the sky, or a surface a remap drew (its space is not the
    // view's).
    valid: bool,
}

fn receiver(p: vec2<i32>) -> Receiver {
    var r: Receiver;
    let depth = textureLoad(gbuf_depth, p, 0);
    if helio_is_sky(depth) { return r; }
    if (reflect_frame.info.z & REFLECT_TAGS) != 0u && gbuffer_remap_of(textureLoad(surface_tags, p, 0).xy) >= 0 {
        return r;
    }
    let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(reflect_frame.size.xy);
    r.x = helio_world_from_depth(cameras[0].view_proj_inv, uv, depth);
    r.n = helio_gbuffer_normal(textureLoad(gbuf_normal, p, 0).xyz);
    r.roughness = textureLoad(gbuf_orm, p, 0).g;
    r.valid = true;
    return r;
}

// The share of a surface of `roughness`'s specular light a traced ray gives;
// the probes give the rest.
fn reflect_traced_share(roughness: f32) -> f32 {
    let limit = reflect_frame.tuning.x;
    return 1.0 - smoothstep(limit * REFLECT_BLEND_FROM, limit, roughness);
}

// The indirect light a wide specular lobe finds along its dominant direction,
// at a surface of normal `n` seen from `v`, at eye-relative `at`. The direction
// leans toward the normal as the lobe widens (Lagarde and de Rousiers,
// "Moving Frostbite to PBR").
//
// `own` is the indirect irradiance / pi found at the surface itself, 1 in w
// where it is known. A lobe that wide gathers nearly that; the probes say only
// how the light changes from the normal to the lobe's direction. Taken by
// themselves they were wrong at the foot of a wall: most of those around it are
// under the floor, a few centimetres of it hide nothing from them, and the
// daylight they see outside came in. So where they hold more light than the
// surface has, their change is scaled down with it; where less, it is added as
// it is. The result is never over both together.
//
// Where the surface's own light is not known, the probes' stands in
// (`gi_irradiance_filled`: not the open sky for a point they do not see).
fn reflect_probes(at: vec3<f32>, v: vec3<f32>, n: vec3<f32>, roughness: f32, own: vec4<f32>) -> vec4<f32> {
    let dominant = normalize(mix(reflect(-v, n), n, roughness * roughness));
    if own.w < 1.0 { return gi_irradiance_filled(at, dominant); }
    let probes = gi_irradiance_turned(at, n, n, dominant, true);
    let here = light_luminance(own.rgb);
    let theirs = light_luminance(probes.irradiance.rgb);
    var share = 1.0;
    if theirs > here { share = here / theirs; }
    return vec4<f32>(max(own.rgb + share * (probes.turned - probes.irradiance.rgb), vec3<f32>(0.0)), 1.0);
}

// Surface `s`'s specular lobe seen from `v`.
struct Lobe {
    frame: BsdfFrame,
    view: vec3<f32>,
    alpha: vec2<f32>,
}

fn lobe_of(s: SurfaceData, v: vec3<f32>) -> Lobe {
    let frame = bsdf_frame(s);
    return Lobe(frame, bsdf_local_view(frame, v), bsdf_alphas(s));
}

// The view mirrored about a visible normal of `lobe` drawn by `u`.
fn lobe_draw(lobe: Lobe, u: vec2<f32>) -> vec3<f32> {
    let h = bsdf_sample_visible_normal(lobe.view, lobe.alpha, u);
    var wi = reflect(-lobe.view, h);
    // A microfacet that turns the ray under the surface carries no light:
    // the mirror's direction stands for it.
    if wi.z <= 1e-3 { wi = reflect(-lobe.view, vec3<f32>(0.0, 0.0, 1.0)); }
    return normalize(bsdf_to_world(lobe.frame, wi));
}

// The density (a solid angle) with which `lobe_draw` goes along unit `dir`.
fn lobe_density(lobe: Lobe, dir: vec3<f32>) -> f32 {
    let wi = bsdf_to_local(lobe.frame, dir);
    if wi.z <= 0.0 { return 0.0; }
    return bsdf_visible_normal_pdf(lobe.view, wi, lobe.alpha);
}

// The ray along `direction` off a surface at frame point `x`, started off the
// drawn face (its normal `face`, on the viewer's side), a cone `width` wide
// there that spreads by what the lobe adds to `spread`, in coordinate space
// `space`.
//
// A normal map or smoothed normals can mirror the view into the drawn face:
// from there a ray meets the surface it left, and a floor shows its own light
// along every bump. Such a ray goes on as the face mirrors it, close over the
// surface, where Cycles bends the normal to send it
// (`ensure_valid_specular_reflection`).
fn reflect_ray(x: vec3<f32>, face: vec3<f32>, lobe: Lobe, along: vec3<f32>, width: f32, spread: f32, space: u32) -> SceneRay {
    var direction = along;
    let over = dot(direction, face);
    if over < 0.0 { direction -= 2.0 * over * face; }
    let cone = scene_cone_in_space(
        scene_ray_cone(width, min(spread + max(lobe.alpha.x, lobe.alpha.y), REFLECT_SPREAD_LIMIT), RAY_MASK_ALL),
        space);
    return SceneRay(x + face * scene_surface_offset(x, width), GI_RAY_REACH, direction, cone);
}

// Whether `lobe` is wide enough to find a small bright place by chance: wider
// than what one find stands for. A narrower one finds the same as its
// neighbours every time.
fn lobe_is_wide(lobe: Lobe) -> bool {
    return max(lobe.alpha.x, lobe.alpha.y) > GUIDE_REACH;
}

// What texel `i`'s ray goes by: its cell of the reflections' guide, and the
// guide as its lobe uses it (README.md, "Reflections").
struct TexelLobe {
    at: GuideAt,
    cell: u32,
    guide: Guide,
}

// A rough lobe finds a small bright place (a sunlit spot, a window at its edge)
// as rarely as the gather's cosine does, and each find was a pale dot. A place
// wider than the lobe is there gets no rays: the lobe's own find it.
fn texel_lobe(i: u32, x: vec3<f32>, n: vec3<f32>, lobe: Lobe) -> TexelLobe {
    let at = guide_cell_at(x, n, distance(x, reflect_frame.eye.xyz), reflect_frame.tuning.y * f32(reflect_frame.info.x),
        reflect_frame.info.w, i ^ frame_hash(reflect_frame.info.y ^ 0x2545f491u));
    let cell = guide_find(at.key);
    var g = guide_at(at, cell, x, n);
    g.sum = 0.0;
    for (var k = 0u; k < GUIDE_PLACES; k++) {
        if g.shares[k] <= 0.0 { continue; }
        let along = lobe_density(lobe, g.cones[k].xyz);
        if along <= 0.0 || along >= guide_cone_density(g.cones[k]) {
            g.shares[k] = 0.0;
            g.cones[k] = vec4<f32>(0.0);
        }
        g.sum += g.shares[k];
    }
    g.part = guide_part(g.sum);
    return TexelLobe(at, cell, g);
}

fn choice(i: u32, k: u32) -> f32 {
    return frame_unit(frame_hash(frame_hash(i ^ (k * 0x85ebca6bu)) ^ reflect_frame.info.y * 0x27d4eb2fu));
}

fn reflect_no_ray() -> SceneRay {
    return SceneRay(vec3<f32>(0.0), 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u);
}

@compute @workgroup_size(8, 8)
fn reflect_rays(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if li == 0u { atomicStore(&w_rows, 0u); }
    workgroupBarrier();
    let traced = reflect_frame.size.zw;
    let inside = all(id.xy < traced);
    let i = id.y * traced.x + id.x;
    let side = reflect_frame.info.x;
    let p = vec2<i32>(denoise_traced_pixel(id.xy, reflect_frame.info.y, side, reflect_frame.size.xy));
    var ray = reflect_no_ray();
    var r: Receiver;
    if inside { r = receiver(p); }
    let want = r.valid && r.roughness < reflect_frame.tuning.x;
    var counts = 1.0;
    if want {
        let v = normalize(reflect_frame.eye.xyz - r.x);
        let pixel = reflect_frame.tuning.y * max(dot(r.x - reflect_frame.eye.xyz, reflect_frame.forward.xyz), 0.0);
        let frame = reflect_frame.info.y;
        let face = history_face(textureLoad(surface_face, p, 0).r);
        let lobe = lobe_of(surface_data(vec3<f32>(1.0), r.n, r.roughness, 0.0, vec3<f32>(0.0)), v);
        let u = texel_sample(i, frame, 7u);
        var along = lobe_draw(lobe, u);
        var reach = GI_RAY_REACH;
        if lobe_is_wide(lobe) {
            let g = texel_lobe(i, r.x, r.n, lobe).guide;
            let guided = guide_draw(g, choice(i, 1u), u);
            if guided.w > 0.0 {
                along = guided.xyz;
                reach = GUIDE_RAY_REACH;
            }
            // It counts by the density of the whole mixture, whichever drew it.
            // (The mirror's direction stands for one of no density.)
            let alone = lobe_density(lobe, along);
            if alone > 0.0 { counts = alone / guide_density(g, alone, along); } else if guided.w > 0.0 { counts = 0.0; } else { counts = 1.0 / (1.0 - g.part); }
            // The drawn face hides a place behind it. (The lobe's own ray is
            // bent.)
            if guided.w > 0.0 && dot(along, face) <= 0.0 { counts = 0.0; }
        }
        ray = reflect_ray(r.x, face, lobe, along, f32(side) * pixel, 0.0, reflect_frame.info.w);
        ray.t_max = reach;
    }
    // The workgroup's rays in one block of the stream: neighbours' together.
    var slot = 0u;
    if want { slot = atomicAdd(&w_rows, 1u); }
    workgroupBarrier();
    if li == 0u {
        let here = atomicLoad(&w_rows);
        w_base = select(0u, atomicAdd(&rows_out[0], here), here > 0u);
    }
    workgroupBarrier();
    if !inside { return; }
    if want {
        let row = w_base + slot;
        rays[row] = ray;
        ray_origins[row] = SCENE_ORIGIN_SURFACE;
        atomicStore(&rows_out[1u + row], i);
    }
    paths[i] = ReflectPath(vec3<f32>(0.0), -1.0, vec3<f32>(counts), scene_pack_unit(ray.dir));
    atomicStore(&hit_head[i], REFLECT_NONE);
}

var<workgroup> w_rows: atomic<u32>;
var<workgroup> w_base: u32;

// `reflect_light` was unified into `reflect_last` + `reflect_shadow` + `reflect_resolve`
// so finer-than-cache final hits queue direct light + shadow rays across all bounces.

@compute @workgroup_size(1)
fn reflect_light_header() {
    let count = atomicLoad(&light_header[3]);
    let groups = ray_stream_groups(count);
    atomicStore(&light_header[0], groups.x);
    atomicStore(&light_header[1], groups.y);
    atomicStore(&light_header[2], groups.z);
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn reflect_shadow(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if li == 0u { atomicStore(&w_rows, 0u); }
    workgroupBarrier();
    let count = min(atomicLoad(&light_header[3]), arrayLength(&hit_light));
    let i = ray_stream_row(id);
    var empty_surface: SceneSurface;
    var oh = ReflectOwnHit(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<u32>(0u), empty_surface);
    var shadow: SceneRay;
    var asked = SceneHit(0.0, 0u, 0u, 0u);
    var want = false;
    if i < count {
        oh = hit_light[i];
        let sample = light_samples[i];
        let sides = oh.links.y & 0xffffu;
        let space = oh.links.y >> 16u;
        let direct = gi_hit_direct_with(oh.surface, oh.dir_origin.xyz, sample, sides, oh.direct.w,
            reflect_frame.tuning.x * REFLECT_BLEND_FROM);
        if direct.lit {
            let p = oh.point_footprint.xyz;
            let footprint = oh.point_footprint.w;
            shadow = gi_shadow_ray(p, direct.side, sample, footprint, space);
            asked = scene_occlusion_ask(sample.light, bitcast<u32>(oh.dir_origin.w));
            oh.direct = vec4<f32>(oh.direct.rgb * direct.light, 0.0);
            want = true;
        }
    }
    var slot = 0u;
    if want { slot = atomicAdd(&w_rows, 1u); }
    workgroupBarrier();
    if li == 0u {
        let here = atomicLoad(&w_rows);
        w_base = select(0u, atomicAdd(&shadow_header[3], here), here > 0u);
    }
    workgroupBarrier();
    if want {
        oh.links.z = w_base + slot;
        oh.links.w = atomicExchange(&hit_head[oh.links.x], i);
        shadow_rays[w_base + slot] = shadow;
        shadow_hits[w_base + slot] = asked;
        hit_light[i] = oh;
    }
}

@compute @workgroup_size(1)
fn reflect_shadow_header() {
    let count = atomicLoad(&shadow_header[3]);
    let groups = ray_stream_groups(count);
    atomicStore(&shadow_header[0], groups.x);
    atomicStore(&shadow_header[1], groups.y);
    atomicStore(&shadow_header[2], groups.z);
}

// What a path's ray brings back: `light` along it, and where the path goes on
// (`next`, a ray) the share of that ray's light the surface reflects back
// along this one (`throughput`). When `own != 0u`, `own_query` requests a
// direct-light sample scaled by `own_scale` and `own_traced_share`.
struct ReflectSegment {
    light: vec3<f32>,
    throughput: vec3<f32>,
    next: SceneRay,
    own: u32,
    own_scale: f32,
    own_traced_share: f32,
    own_point: vec3<f32>,
    own_footprint: f32,
    own_dir: vec3<f32>,
    own_origin: u32,
    own_space: u32,
    own_surface: SceneSurface,
    own_query: LightQuery,
}

// The light the surface a ray met at frame point `point` sent the camera the
// last frame (rgb), and how far it stands for the hit (a: 0 where that frame
// did not show it). Shown: the side the ray met faces the eye, the point was
// inside the last frame's image and its pixels there held the same surface.
// It is the light toward the camera, not toward the ray: exact for what
// scatters or glows, and for a gloss the camera's glints. Reflections it held
// come with it, so a reflection of a reflection needs no further ray.
fn reflect_seen(point: vec3<f32>, direction: vec3<f32>, surface: SceneSurface, space: u32) -> vec4<f32> {
    if space != reflect_frame.info.w { return vec4<f32>(0.0); }
    let face = scene_surface_face(surface);
    if dot(face, reflect_frame.eye.xyz - point) * dot(face, direction) >= 0.0 { return vec4<f32>(0.0); }
    let size = vec2<f32>(textureDimensions(previous_lit));
    let at = history_point(history_reprojection, reflect_frame.view_proj, point, size);
    if at.depth <= 0.0 { return vec4<f32>(0.0); }
    let uv = at.previous / size;
    let border = min(uv, 1.0 - uv);
    let edge = saturate(min(border.x, border.y) / REFLECT_SEEN_EDGE);
    if edge <= 0.0 { return vec4<f32>(0.0); }
    let n = bsdf_facing(scene_surface_unpack(surface), face, -direction).normal;
    let taps = history_point_taps(at, n, reflect_frame.tuning.y, previous_depth, previous_normal);
    let weight = history_taps_weight(taps);
    if weight <= 0.0 { return vec4<f32>(0.0); }
    var colour = vec3<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        if taps.weights[i] > 0.0 { colour += textureLoad(previous_lit, history_tap(taps, i), 0).rgb * taps.weights[i]; }
    }
    // Half the footprint on the surface stands for it in full.
    return vec4<f32>(colour / weight, saturate(2.0 * weight) * edge);
}

// Row `i`'s ray `ray`, answered, of texel `texel`'s path. `more`: the path
// has a bounce left.
fn reflect_segment(i: u32, texel: u32, ray: SceneRay, more: bool) -> ReflectSegment {
    var empty_query: LightQuery;
    var empty_surface: SceneSurface;
    var out = ReflectSegment(
        vec3<f32>(0.0),
        vec3<f32>(0.0),
        reflect_no_ray(),
        0u,
        0.0,
        0.0,
        vec3<f32>(0.0),
        0.0,
        vec3<f32>(0.0),
        0u,
        0u,
        empty_surface,
        empty_query,
    );
    let hit = hits[i];
    let eye = gi_trace.eye.xyz;
    if hit.t <= 0.0 {
        out.light = gi_sky_radiance((ray.origin - eye) * 0.001, ray.dir);
        return out;
    }
    if scene_hit_inside(hit) { return out; }
    let point = ray.origin + ray.dir * hit.t;
    let at = point - eye;
    let footprint = scene_ray_footprint(ray, hit.t);
    let space = scene_ray_space(ray);
    let seen = reflect_seen(point, ray.dir, surfaces[i], space);
    if seen.a >= 1.0 {
        out.light = seen.rgb;
        return out;
    }
    // The rest of the way: the hit lit here.
    let own = 1.0 - seen.a;
    let lit = gi_hit_light(at, ray.dir, footprint, surfaces[i], space, false, true, !guide_sent(ray), true, true);
    out.light = lit.reflected + lit.emitted;
    let face = scene_surface_face(surfaces[i]);
    let v = -ray.dir;
    let s = bsdf_facing(scene_surface_unpack(surfaces[i]), face, v);
    // What the specular lobe makes of light arriving along it (the split
    // sum), as the lighting composites a pixel's.
    let lobe = max(bsdf_specular_reflectance(max(dot(s.normal, v), 0.0), s.roughness * s.roughness, s.specular_f0), vec3<f32>(0.0));
    let has_lobe = any(lobe > vec3<f32>(0.0));
    var share = 0.0;
    if more && has_lobe { share = reflect_traced_share(s.roughness); }
    var own_sides = lit.own;
    if share < 1.0 && has_lobe {
        // The direct light no ray traces along the lobe. A surface that
        // reflects mostly by it (a metal) shows the light as a highlight,
        // from a light sample of its own; one that reflects mostly
        // diffusely takes the cell's irradiance for both.
        let highlight = light_luminance(lobe) > light_luminance(bsdf_diffuse_reflectance(s, max(dot(s.normal, v), 0.0)));
        out.light += lobe * (1.0 - share) * (reflect_probes(at, v, s.normal, s.roughness, lit.indirect).rgb + select(lit.direct, vec3<f32>(0.0), highlight));
        if highlight {
            own_sides |= GI_SIDE_LOBE;
        } else if lit.direct_own {
            own_sides |= GI_SIDE_NEAR;
        }
    }
    if own_sides != 0u {
        let both = (own_sides & GI_SIDE_FAR) != 0u && any(surface_transmission(s) > vec3<f32>(0.0));
        let seed = frame_hash(texel ^ (reflect_frame.info.y * 0x9e3779b9u));
        let u = texel_sample(texel, reflect_frame.info.y, 8u + REFLECT_BOUNCE);
        out.own = own_sides;
        out.own_scale = own;
        out.own_traced_share = share;
        out.own_point = point;
        out.own_footprint = footprint;
        out.own_dir = ray.dir;
        out.own_origin = scene_hit_origin(hit);
        out.own_space = space;
        out.own_surface = surfaces[i];
        out.own_query = light_query_point(point, footprint, s.normal, both, u, seed, space);
    }
    if share > 0.0 {
        out.throughput = lobe * share;
        let side = select(face, -face, dot(face, ray.dir) > 0.0);
        let lobe_there = lobe_of(s, v);
        out.next = reflect_ray(point, side, lobe_there, lobe_draw(lobe_there, texel_sample(texel, reflect_frame.info.y, 8u + REFLECT_BOUNCE)),
            footprint, scene_ray_spread(ray), space);
    }
    out.light = out.light * own + seen.rgb * seen.a;
    out.throughput *= own;
    return out;
}

// A texel's path with its ray of this bounce read, and the ray it goes on
// with.
struct ReflectStep {
    path: ReflectPath,
    next: SceneRay,
    own: u32,
    own_throughput: vec3<f32>,
    own_traced_share: f32,
    own_point: vec3<f32>,
    own_footprint: f32,
    own_dir: vec3<f32>,
    own_origin: u32,
    own_space: u32,
    own_surface: SceneSurface,
    own_query: LightQuery,
}

fn reflect_step(i: u32, texel: u32, more: bool) -> ReflectStep {
    let ray = rays_in[i];
    // A tracer that could not answer for geometry it knows (its misses would
    // show the sky through it): the path is no sample.
    let answered = reflect_answer.x != 0u;
    var path = paths[texel];
    if REFLECT_BOUNCE == 0u {
        var distance = -1.0;
        if ray.t_max > 0.0 && answered {
            let t = hits[i].t;
            distance = select(min(t, 65000.0), 65504.0, t <= 0.0);
        }
        path.distance = distance;
    }
    var next = reflect_no_ray();
    var own = 0u;
    var own_throughput = vec3<f32>(0.0);
    var own_traced_share = 0.0;
    var own_point = vec3<f32>(0.0);
    var own_footprint = 0.0;
    var own_dir = vec3<f32>(0.0);
    var own_origin = 0u;
    var own_space = 0u;
    var empty_surface: SceneSurface;
    var own_surface = empty_surface;
    var empty_query: LightQuery;
    var own_query = empty_query;
    if path.distance >= 0.0 && ray.t_max > 0.0 {
        if answered {
            let segment = reflect_segment(i, texel, ray, more);
            // All of it comes back through the glass the ray passed.
            path.throughput *= scene_way_through(hits[i], surfaces[i]);
            path.radiance += path.throughput * segment.light;
            if segment.own != 0u {
                own = segment.own;
                own_throughput = path.throughput * segment.own_scale;
                own_traced_share = segment.own_traced_share;
                own_point = segment.own_point;
                own_footprint = segment.own_footprint;
                own_dir = segment.own_dir;
                own_origin = segment.own_origin;
                own_space = segment.own_space;
                own_surface = segment.own_surface;
                own_query = segment.own_query;
            }
            path.throughput *= segment.throughput;
            next = segment.next;
        } else {
            path.radiance = vec3<f32>(0.0);
            path.distance = -1.0;
        }
    }
    return ReflectStep(
        path,
        next,
        own,
        own_throughput,
        own_traced_share,
        own_point,
        own_footprint,
        own_dir,
        own_origin,
        own_space,
        own_surface,
        own_query,
    );
}

fn reflect_write_own(slot: u32, texel: u32, step: ReflectStep) {
    if slot >= arrayLength(&light_queries) { return; }
    light_queries[slot] = step.own_query;
    hit_light[slot] = ReflectOwnHit(
        vec4<f32>(step.own_point, step.own_footprint),
        vec4<f32>(step.own_dir, bitcast<f32>(step.own_origin)),
        vec4<f32>(step.own_throughput, step.own_traced_share),
        vec4<u32>(texel, step.own | (step.own_space << 16u), REFLECT_NONE, REFLECT_NONE),
        step.own_surface,
    );
}

// The texel whose path row `i` of this bounce's stream belongs to, or
// `REFLECT_NO_TEXEL` past the stream's rows.
const REFLECT_NO_TEXEL: u32 = 0xffffffffu;

fn reflect_texel(i: u32) -> u32 {
    if i >= rows_in[0] { return REFLECT_NO_TEXEL; }
    return rows_in[1u + i];
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn reflect_bounce(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if li == 0u { atomicStore(&w_rows, 0u); }
    workgroupBarrier();
    let i = ray_stream_row(id);
    let texel = reflect_texel(i);
    var want = false;
    var step: ReflectStep;
    if texel != REFLECT_NO_TEXEL {
        step = reflect_step(i, texel, true);
        paths[texel] = step.path;
        if step.next.t_max > 0.0 {
            let row = atomicAdd(&rows_out[0], 1u);
            rays[row] = step.next;
            // It leaves the hit: a pixel's word would have the voxels pass
            // solid cells within a drawn surface's error of its origin.
            ray_origins[row] = scene_hit_origin(hits[i]);
            atomicStore(&rows_out[1u + row], texel);
        }
        want = step.own != 0u;
    }
    var slot = 0u;
    if want { slot = atomicAdd(&w_rows, 1u); }
    workgroupBarrier();
    if li == 0u {
        let here = atomicLoad(&w_rows);
        w_base = select(0u, atomicAdd(&light_header[3], here), here > 0u);
    }
    workgroupBarrier();
    if want {
        reflect_write_own(w_base + slot, texel, step);
    }
}

@compute @workgroup_size(1)
fn reflect_finish() {
    let count = atomicLoad(&rows_out[0]);
    let groups = ray_stream_groups(count);
    header_out = array<u32, 4>(groups.x, groups.y, groups.z, count);
    atomicAdd(&frame_stats[REFLECT_STAT], count);
}

@compute @workgroup_size(RAY_STREAM_GROUP)
fn reflect_last(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if li == 0u { atomicStore(&w_rows, 0u); }
    workgroupBarrier();
    let i = ray_stream_row(id);
    let texel = reflect_texel(i);
    var want = false;
    var step: ReflectStep;
    if texel != REFLECT_NO_TEXEL {
        step = reflect_step(i, texel, false);
        paths[texel] = step.path;
        want = step.own != 0u;
    }
    var slot = 0u;
    if want { slot = atomicAdd(&w_rows, 1u); }
    workgroupBarrier();
    if li == 0u {
        let here = atomicLoad(&w_rows);
        w_base = select(0u, atomicAdd(&light_header[3], here), here > 0u);
    }
    workgroupBarrier();
    if want {
        reflect_write_own(w_base + slot, texel, step);
    }
}

@compute @workgroup_size(8, 8)
fn reflect_resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = reflect_frame.size.zw;
    if any(id.xy >= traced) { return; }
    let texel = id.y * traced.x + id.x;
    let path = paths[texel];
    var rgb = path.radiance;
    if reflect_answer.y != 0u {
        var node = atomicLoad(&hit_head[texel]);
        for (var k = 0u; k < 8u && node != REFLECT_NONE; k++) {
            let oh = hit_light[node];
            if oh.links.z != REFLECT_NONE {
                rgb += oh.direct.rgb * scene_occlusion_through(shadow_answers[oh.links.z]);
            }
            node = oh.links.w;
        }
    }
    levels[texel] = vec2<f32>(0.0);
    let p = vec2<i32>(denoise_traced_pixel(id.xy, reflect_frame.info.y, reflect_frame.info.x, reflect_frame.size.xy));
    let r = receiver(p);
    if path.distance >= 0.0 && r.valid {
        let lobe = lobe_of(surface_data(vec3<f32>(1.0), r.n, r.roughness, 0.0, vec3<f32>(0.0)), normalize(reflect_frame.eye.xyz - r.x));
        if lobe_is_wide(lobe) { rgb = reflect_limited(texel, p, r, lobe, scene_unpack_unit(path.direction), rgb); }
    }
    textureStore(signal0, id.xy, vec4<f32>(min(rgb, vec3<f32>(65000.0)), path.distance));
    textureStore(signal1, id.xy, vec4<f32>(scene_unpack_unit(path.direction), 0.0));
}

// What the texel that saw pixel `p`'s surface last frame got of late, and the
// frames that is the mean of.
fn level_before(p: vec2<i32>) -> vec2<f32> {
    let taps = history_taps(history_pixel(textureLoad(history_pixels, p, 0), vec2<u32>(p)));
    var best = 0u;
    for (var k = 1u; k < 4u; k++) {
        if taps.weights[k] > taps.weights[best] { best = k; }
    }
    if taps.weights[best] <= 0.0 { return vec2<f32>(0.0); }
    let q = clamp(history_tap(taps, best), vec2<i32>(0), vec2<i32>(reflect_frame.size.xy) - 1);
    let was = min(vec2<u32>(q) / reflect_frame.info.x, reflect_frame.size.zw - 1u);
    return levels_before[was.y * reflect_frame.size.z + was.x];
}

// What texel `i` keeps of the light `found` its ray along `dir` found, with what
// it has back of what others lost (`gi_guide`: as the pixels' gather does), and
// the ray told to its cell.
fn reflect_limited(i: u32, p: vec2<i32>, r: Receiver, lobe: Lobe, dir: vec3<f32>, found: vec3<f32>) -> vec3<f32> {
    let own = texel_lobe(i, r.x, r.n, lobe);
    var g = own.guide;
    // (A place new to the guide goes by the pixel's indirect light.)
    let word = u32(p.y) * reflect_frame.size.x + u32(p.x);
    if g.even < 0.0 && word < arrayLength(&indirect_diffuse) { g.even = light_luminance(indirect_diffuse_unpack(indirect_diffuse[word]).rgb); }
    var cell = own.cell;
    if cell == GUIDE_NONE { cell = guide_claim(own.at.key); }
    var counter = cell;
    if cell == GUIDE_NONE || guide[cell].unit <= 0.0 { counter = guide_counter(cell, guide_find(own.at.board)); }
    let was = level_before(p);
    let gets = guide_gets(g, was.x, was.y);
    let given = guide_given(g, gets);
    let brings = found * guide_worth(g, gets, light_luminance(found));
    let y = light_luminance(brings);
    let keeps = guide_keeps(guide_most(g, gets), y);
    guide_tell(cell, counter, own.at, g, guide_learned(own.cell), dir, y, brings * (1.0 - keeps), 1.0, true, gets, i, vec2<f32>(choice(i, 2u), choice(i, 3u)), reflect_frame.info.y);
    let got = keeps * brings + given;
    let frames = min(was.y + 1.0, GUIDE_FRAMES);
    levels[i] = vec2<f32>(was.x + (light_luminance(got) - was.x) / frames, frames);
    return got;
}

// Where texel `row`'s own ray ended, and how far that is (the sky: far off).
fn guide_met(row: u32) -> vec4<f32> {
    let traced = reflect_frame.size.zw;
    let path = paths[row];
    let p = vec2<i32>(denoise_traced_pixel(vec2<u32>(row % traced.x, row / traced.x), reflect_frame.info.y, reflect_frame.info.x, reflect_frame.size.xy));
    let r = receiver(p);
    if path.distance <= 0.0 || !r.valid { return vec4<f32>(0.0); }
    return vec4<f32>(r.x + scene_unpack_unit(path.direction) * path.distance, path.distance);
}

@compute @workgroup_size(64)
fn reflect_guide(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < GUIDE_CELLS { guide_learn(id.x, reflect_frame.info.y); }
}

@compute @workgroup_size(64)
fn reflect_guide_boards(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < GUIDE_CELLS { guide_learn_board(id.x, reflect_frame.info.y); }
}

@compute @workgroup_size(64)
fn reflect_guide_take(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < GUIDE_CELLS { guide_take(id.x, reflect_frame.info.y); }
    if id.x == 0u { guide_learn_scene(); }
}

// The traced light at pixel `p`: rgb, and a 1 where it has any.
fn traced_light(p: vec2<i32>) -> vec4<f32> {
    if (reflect_frame.info.z & REFLECT_DENOISED) != 0u {
        let value = textureLoad(reflected, p, 0);
        return vec4<f32>(value.rgb, select(0.0, 1.0, value.w > 0.0));
    }
    let value = textureLoad(reflected, p / i32(reflect_frame.info.x), 0);
    return vec4<f32>(value.rgb, select(0.0, 1.0, value.w >= 0.0));
}

// The layer where traced light shows with weight `shown` over the probes'. At
// 0 and at 1 the other one is not read.
fn reflect_layer(probes: vec4<f32>, traced: vec3<f32>, shown: f32) -> vec4<f32> {
    if shown <= 0.0 { return probes; }
    if shown >= 1.0 { return vec4<f32>(traced, 1.0); }
    return mix(probes, vec4<f32>(traced, 1.0), shown);
}

@compute @workgroup_size(8, 8)
fn reflect_apply(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= reflect_frame.size.xy) { return; }
    let p = vec2<i32>(id.xy);
    let r = receiver(p);
    if !r.valid {
        textureStore(layer_out, p, vec4<f32>(0.0));
        return;
    }
    // The layer's rgb is radiance before Fresnel, a its coverage. The probes
    // are read only where some of their light shows.
    let share = reflect_traced_share(r.roughness);
    var traced = vec4<f32>(0.0);
    if share > 0.0 { traced = traced_light(p); }
    let shown = select(0.0, share, traced.w > 0.0);
    var probes = vec4<f32>(0.0);
    if shown < 1.0 {
        let v = normalize(reflect_frame.eye.xyz - r.x);
        let word = id.y * reflect_frame.size.x + id.x;
        var own = vec4<f32>(0.0);
        if word < arrayLength(&indirect_diffuse) { own = indirect_diffuse_unpack(indirect_diffuse[word]); }
        probes = reflect_probes(r.x - gi_trace.eye.xyz, v, r.n, r.roughness, own);
    }
    textureStore(layer_out, p, reflect_layer(probes, traced.rgb, shown));
}
