//!use frame_sky
//!use sky_radiance
//!use frame_ray_stream
//!use frame_ray_surface
//!use frame_surface
//!use frame_bsdf
//!use frame_light_samples
//!use frame_radiance_cache
//!use frame_surface_stops
//!use gi_common
//!use gi_sample
//!use frame_hash
//!use gi_rays
//!use gi_hit
//!use frame_light_records
//!use frame_light_tree
//!use frame_reservoir
//!use gi_lamps
//!use gi_lamps_lit
// The light of GI's rays' hits (README.md, "The frame"), once every tracer
// answered GI's stream: the probes' rays (a workgroup a probe, a lane a
// ray), then the radiance cache's (a lane a ray).
//
// `gi_light`: a hit's light as GI lights a hit (`gi_hit`: the radiance
// cache's irradiance at its cell, through it from its far side, what it
// emits), or the sky on a miss, into `gi_pending`. The cache's rays never
// claim or mark a cell, and the probes' only where there is no pixels'
// gather (`GI_PROBES_CLAIM`): the cells in use are the screen's reader's, so
// the working set follows what its rays reach (the gather's: the screen's;
// the probes', at their rays' footprint, where they are the only reader),
// not the closure of every cell's rays. A probe's hit takes the
// cache's whole irradiance where the cache has light for it, and is lit on
// the spot where it has none (a light sample of its own and the probes'
// irradiance there: DDGI's recursion). A cache ray's hit takes the cache's
// indirect part where it has a cell (the later bounces; where it has none, its
// cell's own light, by the probes' shape) and a light sample for its direct light, with one more query a
// cache ray for its cell's own direct light. The queries of the
// frame's light samples (`LightQuery`) are compacted into the light batch.
//
// `gi_shadow`: each light sample's light, the hit's off its surface on the
// sides that take it (`gi_hit_direct`) and a cell's as irradiance there,
// into `gi_pending` and `cell_pending`, waiting on shadow rays toward the
// light, compacted into the shadow stream.
//
// The lamps' rays (`gi_lamps`) follow the cache's in both: their hits ask for
// their lamp's light (`gi_light`), and each cell takes, beside its own rays, one
// of LAMPS_WEIGHED of them, its way there one more shadow ray (`gi_shadow`).
//
// A cache ray's hit on a light its cell's light sample may draw too (an
// emitter some sampler samples: `light_samples::pdf` answers its density at
// the cell's point) is counted by both techniques, each weighted by the
// balance heuristic (a cell takes one light sample a ray: equal counts):
// the hit's emission against the light sample's density of the ray's
// direction, the cell's light sample against the cosine density of its
// rays. Both are the cell's direct light (a reader that lights a hit with
// its own light sample takes the cell's indirect alone).

@group(0) @binding(0) var<uniform> frame_gi: GiFrame;
@group(0) @binding(1) var<storage, read> gi_probes: array<u32>;
@group(0) @binding(2) var<storage, read> gi_lists: array<u32>;
@group(0) @binding(3) var<uniform> sky_frame: SkyFrame;
@group(0) @binding(4) var sky_radiance: texture_3d<f32>;
@group(0) @binding(24) var sky_radiance_sampler: sampler;
@group(0) @binding(5) var<uniform> gi_trace: GiTrace;
// GI's stream (`gi`) as the tracers left it: the probes' rays, then the
// cache's.
@group(0) @binding(6) var<storage, read> ray_hits: array<SceneHit>;
@group(0) @binding(7) var<storage, read> ray_surfaces: array<SceneSurface>;
// The shadow stream (`radiance_cache_shadow`): its rows written from 0 up,
// its count in its header (cleared before `gi_shadow`; `gi_shadow_header`
// writes the dispatch).
@group(0) @binding(8) var<storage, read_write> shadow_rays: array<SceneRay>;
@group(0) @binding(9) var<storage, read_write> shadow_hits: array<SceneHit>;
@group(0) @binding(10) var<storage, read_write> shadow_header: array<atomic<u32>, 4>;
@group(0) @binding(11) var<storage, read_write> gi_pending: array<GiPending>;
// Word 0: set once any ray met anything this frame (`gi_integrate` and the
// cache's fold hold on a frame where none did).
@group(0) @binding(12) var<storage, read_write> gi_answered: array<atomic<u32>, 4>;
// The light batch (`radiance_cache`): its queries written from 0 up, its
// count in its header (cleared before `gi_light`; `gi_light_header` writes
// the dispatch); the samples the samplers left.
@group(0) @binding(13) var<storage, read_write> light_header: array<atomic<u32>, 4>;
@group(0) @binding(14) var<storage, read_write> light_queries: array<LightQuery>;
@group(0) @binding(15) var<storage, read> light_samples: array<LightSample>;
// The frame's statistics (`helio_core::stats`): the shadow rays a frame.
@group(0) @binding(16) var<storage, read_write> stats: array<atomic<u32>>;
// The frame's radiance cache (GI's own, `gi_cache.wgsl`).
@group(0) @binding(17) var<uniform> radiance_cache_frame: RadianceCacheFrame;
@group(0) @binding(18) var<storage, read_write> radiance_cache_slots: array<RadianceCacheSlot>;
@group(0) @binding(19) var<storage, read_write> radiance_cache_entries: array<RadianceCacheEntry>;
@group(0) @binding(20) var<storage, read> cache_plan: array<u32, CACHE_PLAN_WORDS>;
@group(0) @binding(21) var<storage, read> cache_list: array<u32>;
// What a cache ray leaves its cell (`CachePending`), a row a cache ray.
@group(0) @binding(22) var<storage, read_write> cell_pending: array<CachePending>;
@group(0) @binding(23) var<storage, read> gi_rays: array<SceneRay>;
// The density questions about the cache rays' hits (a row a cache ray, from
// 0: `light_pdf_query_of` the cell's own query) and their answers.
@group(0) @binding(25) var<storage, read_write> pdf_header: array<atomic<u32>, 4>;
@group(0) @binding(26) var<storage, read_write> pdf_queries: array<LightPdfQuery>;
@group(0) @binding(27) var<storage, read> densities: array<f32>;
@group(0) @binding(28) var<storage, read> radiances: array<vec4<f32>>;
// Each probe ray's packed material emission (`x`) and PDF query row (`y`, or
// `GI_NO_ROW`): `gi_shadow` leaves here what light samples draw
// (`densities > 0.0`) for the probe's glow (`gi_integrate`), and adds the rest
// to the ray's own light.
@group(0) @binding(29) var<storage, read_write> probe_emission: array<vec2<u32>>;

// The frame's light tree (`gi_lamps`).
@group(0) @binding(49) var<storage, read> light_tree_nodes: array<LightTreeNode>;
@group(0) @binding(50) var<storage, read> light_tree_leaves: array<u32>;
@group(0) @binding(51) var<storage, read> light_tree_info: LightTreeInfo;

override GI_SHADOW_STAT: u32 = 0u;
// Whether the probes claim and mark the cells their hits read: where there
// is no pixels' gather (`GiConfig::pixels`), the probes are the cache's
// reader of the scene.
override GI_PROBES_CLAIM: bool = false;
// The hits' states (`gi.hits.probes.*`, `gi.hits.cache.*`: GI_HIT_STATES).
override PROBE_HIT_STAT_0: u32 = 0u;
override PROBE_HIT_STAT_1: u32 = 0u;
override PROBE_HIT_STAT_2: u32 = 0u;
override PROBE_HIT_STAT_3: u32 = 0u;
override PROBE_HIT_STAT_4: u32 = 0u;
override PROBE_HIT_STAT_5: u32 = 0u;
override PROBE_HIT_STAT_6: u32 = 0u;
override PROBE_HIT_STAT_7: u32 = 0u;
override PROBE_HIT_STAT_8: u32 = 0u;
override CACHE_HIT_STAT_0: u32 = 0u;
override CACHE_HIT_STAT_1: u32 = 0u;
override CACHE_HIT_STAT_2: u32 = 0u;
override CACHE_HIT_STAT_3: u32 = 0u;
override CACHE_HIT_STAT_4: u32 = 0u;
override CACHE_HIT_STAT_5: u32 = 0u;
override CACHE_HIT_STAT_6: u32 = 0u;
override CACHE_HIT_STAT_7: u32 = 0u;
override CACHE_HIT_STAT_8: u32 = 0u;

fn hit_stat(probe: bool, k: u32) -> u32 {
    switch k {
        case 0u: { return select(CACHE_HIT_STAT_0, PROBE_HIT_STAT_0, probe); }
        case 1u: { return select(CACHE_HIT_STAT_1, PROBE_HIT_STAT_1, probe); }
        case 2u: { return select(CACHE_HIT_STAT_2, PROBE_HIT_STAT_2, probe); }
        case 3u: { return select(CACHE_HIT_STAT_3, PROBE_HIT_STAT_3, probe); }
        case 4u: { return select(CACHE_HIT_STAT_4, PROBE_HIT_STAT_4, probe); }
        case 5u: { return select(CACHE_HIT_STAT_5, PROBE_HIT_STAT_5, probe); }
        case 6u: { return select(CACHE_HIT_STAT_6, PROBE_HIT_STAT_6, probe); }
        case 7u: { return select(CACHE_HIT_STAT_7, PROBE_HIT_STAT_7, probe); }
        default: { return select(CACHE_HIT_STAT_8, PROBE_HIT_STAT_8, probe); }
    }
}

var<workgroup> w_states: array<atomic<u32>, GI_HIT_STATES>;
// Cells the cache lights a frame at most (`CacheConfig::cells`).
override CACHE_CELLS: u32 = 8192u;
// The samplers whose lights GI's rays can meet (`light_samples::pdf`'s
// answer, a bit a sampler number): a light sample of any other sampler is
// counted whole.
override GI_LIGHTS_MET: u32 = 0u;

var<workgroup> w_rows: atomic<u32>;
var<workgroup> w_pdf_rows: atomic<u32>;
var<workgroup> w_hit: atomic<u32>;
var<workgroup> w_base: u32;
var<workgroup> w_pdf_base: u32;
var<workgroup> w_cache: u32;

// The cache's rays this frame.
fn cache_rays_count() -> u32 {
    return min(cache_plan[CACHE_PLAN_CELLS], CACHE_CELLS) * CACHE_RAYS;
}

fn lamps_eye() -> vec3<f32> { return gi_trace.eye.xyz; }
fn lamps_space() -> u32 { return gi_trace.info.y; }

// The lamps' rays after `cached` of them (`cache_lamps`).
fn lamp_rays_count(cached: u32) -> u32 {
    return select(0u, LAMP_RAYS, cached > 0u && lamps_any());
}

@compute @workgroup_size(64)
fn gi_light(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let probe = wg.x < GI_MAX_UPDATES;
    if probe && wg.x * GI_RAYS >= cache_plan[CACHE_PLAN_ROW] { return; }
    if li == 0u {
        atomicStore(&w_rows, 0u);
        atomicStore(&w_pdf_rows, 0u);
        atomicStore(&w_hit, 0u);
        w_cache = cache_rays_count();
    }
    if li < GI_HIT_STATES { atomicStore(&w_states[li], 0u); }
    let cached = workgroupUniformLoad(&w_cache);
    let first = (wg.x - GI_MAX_UPDATES) * 64u;
    if !probe && first >= cached + lamp_rays_count(cached) { return; }
    let eye = gi_trace.eye.xyz;
    // The ray: its row of GI's stream, where it starts (eye-relative), its
    // direction, how far behind its origin it starts (a probe's), the
    // footprint's spread and width, its space.
    var row = 0u;
    var r = 0u;
    var live = true;
    // A lamps' ray.
    var lamp = false;
    var origin = vec3<f32>(0.0);
    var dir = vec3<f32>(0.0, 1.0, 0.0);
    var behind = 0.0;
    var width = 0.0;
    var spread = GI_RAY_SPREAD;
    var space = gi_trace.info.y;
    if probe {
        row = wg.x * GI_RAYS + li;
        origin = gi_probe_position(gi_lists[wg.x]);
        dir = gi_ray_dir(li, frame_gi.rotation);
        behind = scene_surface_offset(origin + eye, 0.0);
    } else {
        r = first + li;
        live = r < cached;
        lamp = !live && r - cached < lamp_rays_count(cached);
        row = cache_plan[CACHE_PLAN_ROW] + r;
        if live {
            let ray = gi_rays[row];
            origin = ray.origin - eye;
            dir = ray.dir;
            width = scene_ray_width(ray);
            spread = scene_ray_spread(ray);
            space = scene_ray_space(ray);
        }
    }
    var pending = GiPending(0u, 0u, 0.0, GI_NO_ROW);
    var cell = gi_cell_none();
    var rest = vec3<f32>(0.0);
    // A cache ray's hit: the light it reflects of the cache's own.
    var bounced = vec3<f32>(0.0);
    var hit_query: LightQuery;
    var cell_query: LightQuery;
    var probe_pdf_query: LightPdfQuery;
    var want_hit = false;
    var want_probe_pdf = false;
    var probe_emit = 0u;
    // A probe's hit lit on the spot while its cell is new (`gi_integrate`'s
    // readiness).
    var waiting = false;
    // A cache ray's hit whose cell is new.
    var cell_waits = false;
    let seed = frame_hash(row ^ gi_trace.info.x);
    if live {
        let hit = ray_hits[row];
        if hit.t > 0.0 {
            atomicOr(&w_hit, 1u);
            let t = hit.t - behind;
            let surface = ray_surfaces[row];
            let s = scene_surface_unpack(surface);
            let at = origin + dir * t;
            // Its inside: a back face (the ray starts in a wall or a solid);
            // and a probe on a surface (within `behind` of it): inside it, so
            // probes on a floor are dropped alike, not some of them.
            if scene_hit_inside(hit) || (probe && t < behind) {
                pending.t = -max(t, 1e-3);
            } else {
                pending.t = t;
                // The hit's surface: the frame's `SurfaceData`, as a G-buffer
                // texel holds it (GI's stream asks for
                // `SurfaceDetail::Diffuse`), lit on the side the ray met.
                let n = s.normal;
                let footprint = width + spread * hit.t;
                let through = surface_transmission(s);
                let lit = gi_hit_light(at, dir, footprint, surface, space, !probe, probe, probe && GI_PROBES_CLAIM, false, false);
                atomicAdd(&w_states[lit.miss], 1u);
                if (lit.own & GI_SIDE_FAR) != 0u { atomicAdd(&w_states[GI_HIT_FAR_OWN], 1u); }
                if lit.finer { atomicAdd(&w_states[GI_HIT_FINER], 1u); }
                if lit.claimed { atomicAdd(&w_states[select(GI_HIT_CLAIMED, GI_HIT_CLAIMED_FINER, lit.finer)], 1u); }
                bounced = lit.reflected;
                // A probe checks LightPdfBatch for hits with emission and drops
                // sampled emission in `gi_shadow`, keeping only unsampled emission;
                // a cache ray's cell folds bounced light apart and MIS-weights
                // sampled emission in `gi_shadow`.
                if probe {
                    rest = bounced + lit.unlit * lit.probed;
                    if any(lit.emitted > vec3<f32>(0.0)) {
                        probe_emit = scene_pack_radiance(lit.emitted);
                        probe_pdf_query = light_pdf_query_of(
                            light_query_point(origin + eye, 0.0, dir, false, vec2<f32>(0.0), 0u, space),
                            row,
                        );
                        want_probe_pdf = true;
                    }
                } else {
                    rest = lit.emitted;
                    // A hit the cache has no light for is lit by the probes,
                    // as far as what its cell holds bears them out at the
                    // cell's own place: they are slow to forget a light that
                    // went out, and hold the glow a light sample brings too.
                    // Never by more than they hold: a cell that raised its
                    // hits' light by its own would raise itself.
                    // One whose cell waits for its first light leaves its ray
                    // out: the cell says next time, and the probes know no
                    // more of a place that new.
                    cell_waits = lit.waiting;
                    if any(lit.unlit > vec3<f32>(0.0)) && !cell_waits {
                        let e = radiance_cache_entries[cache_list[r / CACHE_RAYS]];
                        let here = BSDF_PI * light_luminance(gi_hit_probes(origin, radiance_cache_entry_normal(e)));
                        let holds = light_luminance(vec3<f32>(e.indirect[0] + e.bounced[0], e.indirect[1] + e.bounced[1], e.indirect[2] + e.bounced[2]));
                        let borne = select(1.0, holds / here, (e.history & 0xff00u) != 0u && holds < here);
                        bounced += lit.unlit * lit.probed * borne;
                    }
                }
                // The sides that take a light sample of their own: every side
                // of a cache ray's hit (its direct light is its own), a
                // probe's that the cache has no light for (lit on the spot).
                let sides = select(lit.own, GI_SIDE_NEAR | GI_SIDE_FAR, !probe);
                if sides != 0u {
                    // One light sample at the hit, as wide as the ray's
                    // footprint there, from both sides where its far side
                    // takes it and light passes through.
                    let u = vec2<f32>(f32(frame_hash(seed ^ 0x68e31da4u) >> 8u), f32(frame_hash(seed ^ 0xb5297a4du) >> 8u)) / 16777216.0;
                    let both = (sides & GI_SIDE_FAR) != 0u && any(through > vec3<f32>(0.0));
                    hit_query = light_query_known(light_query_point(at + eye, footprint, n, both, u, frame_hash(seed), space), lit.arrives, lit.samples);
                    pending.light = sides;
                    waiting = probe && lit.waiting;
                    want_hit = true;
                }
            }
        } else {
            rest = gi_sky_radiance(origin * 0.001, dir);
        }
        // All of it comes back through the glass the ray passed.
        let way = scene_way_through(hit, ray_surfaces[row]);
        rest *= way;
        bounced *= way;
        probe_emit = scene_pack_radiance(scene_unpack_radiance(probe_emit) * way);
        if !probe {
            // The cell's own direct light: one light sample at the hit that
            // read it last (`radiance_cache_entry_sample`), as wide as the
            // cell, on its side; a leaves' cell's at its own point.
            let e = radiance_cache_entries[cache_list[r / CACHE_RAYS]];
            let cs = frame_hash(seed ^ 0x1b873593u);
            let u = vec2<f32>(f32(frame_hash(cs ^ 0x68e31da4u) >> 8u), f32(frame_hash(cs ^ 0xb5297a4du) >> 8u)) / 16777216.0;
            let wide = radiance_cache_size(e.key.tag & 31u);
            let n = radiance_cache_entry_normal(e);
            // A leaves' cell gathers about its axis at its own point: the
            // shadow ray has to leave that leaf on the light's side
            // (`gi_shadow`), and the query holds no leaf's normal.
            var sample_at = radiance_cache_entry_point(e);
            var sample_n = n;
            if !radiance_cache_leaves(e) {
                sample_at = radiance_cache_entry_sample(e);
                sample_n = scene_unpack_unit(e.sample_normal);
            }
            let arrives = light_luminance(vec3<f32>(e.direct[0], e.direct[1], e.direct[2]));
            let samples = e.history & 0xffu;
            cell_query = light_query_known(light_query_point(sample_at, wide, sample_n, false, u, frame_hash(cs), space), arrives, samples);
            // What the ray met, asked as the cell's light technique sees it
            // from where the ray starts, the cell's own point.
            pdf_queries[r] = light_pdf_query_of(light_query_known(light_query_point(origin + eye, wide, n, false, u, frame_hash(cs), space), arrives, samples), row);
        }
    }
    pending.rest = scene_pack_radiance(rest);
    if lamp {
        pending.rest = GI_NO_ROW;
        let ray = gi_rays[row];
        let hit = ray_hits[row];
        if ray.t_max > 0.0 && hit.t > 0.0 && !scene_hit_inside(hit) {
            let leaf = lamp_choice(r - cached, gi_trace.info.x).leaf;
            let face = scene_surface_face(ray_surfaces[row]);
            let u = vec2<f32>(f32(frame_hash(seed ^ 0x68e31da4u) >> 8u), f32(frame_hash(seed ^ 0xb5297a4du) >> 8u)) / 16777216.0;
            hit_query = lamp_query(leaf, ray, hit.t, face, u, frame_hash(seed));
            pending.light = leaf;
            pending.t = lamp_density(leaf, ray.origin + ray.dir * hit.t, face);
            want_hit = true;
        }
    }
    // The workgroup's queries in one block of the batch.
    let want_cell = !probe && live;
    let rows = u32(want_hit) + u32(want_cell);
    var slot = 0u;
    if rows > 0u { slot = atomicAdd(&w_rows, rows); }
    var pdf_slot = 0u;
    if want_probe_pdf { pdf_slot = atomicAdd(&w_pdf_rows, 1u); }
    workgroupBarrier();
    if li == 0u {
        let here = atomicLoad(&w_rows);
        w_base = select(0u, atomicAdd(&light_header[3], here), here > 0u);
        let phere = atomicLoad(&w_pdf_rows);
        w_pdf_base = select(0u, atomicAdd(&pdf_header[3], phere), phere > 0u);
        if atomicLoad(&w_hit) != 0u { atomicOr(&gi_answered[0], 1u); }
    }
    if li < GI_HIT_STATES {
        let n = atomicLoad(&w_states[li]);
        if n > 0u { atomicAdd(&stats[hit_stat(probe, li)], n); }
    }
    workgroupBarrier();
    var at = w_base + slot;
    if want_hit {
        pending.row = at | select(0u, GI_ROW_WAITING, waiting);
        light_queries[at] = hit_query;
        at += 1u;
    }
    if want_cell {
        cell.row = at;
        cell.bounced = select(scene_pack_radiance(bounced), GI_BOUNCED_WAITS, cell_waits);
        light_queries[at] = cell_query;
        cell_pending[r] = cell;
    }
    if probe && live {
        var probe_pdf_row = GI_NO_ROW;
        if want_probe_pdf {
            probe_pdf_row = w_cache + w_pdf_base + pdf_slot;
            pdf_queries[probe_pdf_row] = probe_pdf_query;
        }
        probe_emission[row] = vec2<u32>(probe_emit, probe_pdf_row);
    }
    if live || lamp { gi_pending[row] = pending; }
}

// The light batch's dispatch for the samplers, from its count; the density
// questions', cache rays plus any probe hits with emission.
@compute @workgroup_size(1)
fn gi_light_header() {
    let count = atomicLoad(&light_header[3]);
    let light_header_groups = ray_stream_groups(count);
    atomicStore(&light_header[0], light_header_groups.x);
    atomicStore(&light_header[1], light_header_groups.y);
    atomicStore(&light_header[2], light_header_groups.z);
    let asked = cache_rays_count() + atomicLoad(&pdf_header[3]);
    let pdf_header_groups = ray_stream_groups(asked);
    atomicStore(&pdf_header[0], pdf_header_groups.x);
    atomicStore(&pdf_header[1], pdf_header_groups.y);
    atomicStore(&pdf_header[2], pdf_header_groups.z);
    atomicStore(&pdf_header[3], asked);
}

// What the lamps' rays, from row `first` of the stream on, bring cell `e`,
// whose rays its `CACHE_RAYS` cosine ones are, from its point: of LAMPS_WEIGHED
// of them, evenly over the frame's, one drawn by what it brings
// (`frame_reservoir`), standing for them all; `row` its row (GI_NO_ROW: none).
struct CellLamps {
    light: vec3<f32>,
    dir: vec3<f32>,
    point: vec3<f32>,
    row: u32,
}

fn cell_lamps(e: RadianceCacheEntry, first: u32, seed: u32) -> CellLamps {
    let x = radiance_cache_entry_point(e);
    let n = radiance_cache_entry_normal(e);
    var kept = CellLamps(vec3<f32>(0.0), n, x, GI_NO_ROW);
    var c = reservoir_combine();
    for (var k = 0u; k < LAMPS_WEIGHED; k++) {
        let at = (f32(k) + frame_unit(frame_hash(seed ^ (k * 0x68e31da4u)))) / f32(LAMPS_WEIGHED);
        let row = first + min(u32(at * f32(LAMP_RAYS)), LAMP_RAYS - 1u);
        let found = gi_pending[row];
        if found.row == GI_NO_ROW || found.t <= 0.0 { continue; }
        let point = gi_rays[row].origin + gi_rays[row].dir * ray_hits[row].t;
        let to = point - x;
        let d2 = dot(to, to);
        if d2 < 1e-12 || dot(n, to) <= 0.0 { continue; }
        let dir = to / sqrt(d2);
        let gives = lamp_gives(found.light, point, dir, d2, n, ray_hits[row], ray_surfaces[row], light_samples[found.row], GI_PATH_ROUGHNESS);
        if gives.cosine <= 0.0 { continue; }
        // The balance heuristic: this side's share over its density.
        let own = density_there(f32(CACHE_RAYS) * dot(n, dir) / PI, gives.face, dir, d2);
        let brings = gives.light * (gives.cosine / (own + found.t));
        let y = light_luminance(brings);
        c = reservoir_add(c, k, y, y, 1.0, frame_unit(frame_hash(seed ^ (k * 0xb5297a4du + 1u))));
        if c.chosen == k && y > 0.0 { kept = CellLamps(brings / y, dir, point, row); }
    }
    kept.light *= c.sum;
    return kept;
}

// A workgroup a probe's rays, then one for 64 of the cache's and the lamps'.
@compute @workgroup_size(64)
fn gi_shadow(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let probe = wg.x < GI_MAX_UPDATES;
    if probe && wg.x * GI_RAYS >= cache_plan[CACHE_PLAN_ROW] { return; }
    if li == 0u {
        atomicStore(&w_rows, 0u);
        w_cache = cache_rays_count();
    }
    let cached = workgroupUniformLoad(&w_cache);
    let first = (wg.x - GI_MAX_UPDATES) * 64u;
    let lamps = lamp_rays_count(cached);
    if !probe && first >= cached + lamps { return; }
    let r = first + li;
    let live = probe || r < cached;
    let lamp = !live && r - cached < lamps;
    let row = select(cache_plan[CACHE_PLAN_ROW] + r, wg.x * GI_RAYS + li, probe);
    var pending = GiPending(0u, 0u, 0.0, GI_NO_ROW);
    var cell = gi_cell_none();
    // Up to four shadow rays: the hit's, the hit's way to its lamp, the cell's,
    // the cell's way to what a lamps' ray met.
    var out: array<SceneRay, 4>;
    // Their rows' questions: the light sampled and the surface left (a
    // cell's ray leaves no surface).
    var asks: array<SceneHit, 4>;
    var count = 0u;
    if live {
        pending = gi_pending[row];
        if !probe { cell = cell_pending[r]; }
        let ray = gi_rays[row];
        let space = scene_ray_space(ray);
        // What the glass on its way lets through of what this pass adds.
        let way = scene_way_through(ray_hits[row], ray_surfaces[row]);
        // A cache ray's cosine density along its direction, at its cell.
        var cell_normal = vec3<f32>(0.0, 1.0, 0.0);
        if probe {
            // What no light sample draws is light like any other; the rest
            // the probe keeps apart (its glow, `gi_integrate`).
            let pe = probe_emission[row];
            if pe.y != GI_NO_ROW && densities[pe.y] == 0.0 {
                pending.rest = scene_pack_radiance(scene_unpack_radiance(pending.rest) + scene_unpack_radiance(pe.x));
                probe_emission[row] = vec2<u32>(0u, GI_NO_ROW);
            }
        }
        if !probe {
            cell_normal = radiance_cache_entry_normal(radiance_cache_entries[cache_list[r / CACHE_RAYS]]);
            // Its hit on a light the cell's sample may draw: the hit's
            // emission is the cell's direct light, by its share (taking the
            // sampler's linear `f32` radiance directly when owned).
            let drawn = densities[r];
            let rad_ans = radiances[r];
            if drawn > 0.0 {
                let w = light_mis_balance(max(dot(cell_normal, ray.dir), 0.0) / BSDF_PI, drawn);
                let emitted = select(scene_unpack_radiance(pending.rest), rad_ans.xyz * way, rad_ans.w > 0.0);
                cell.emitted = scene_pack_radiance(emitted * w);
                pending.rest = 0u;
            }
        }
        if pending.row != GI_NO_ROW {
            let sample = light_samples[pending.row & GI_ROW_INDEX];
            let waiting = pending.row & GI_ROW_WAITING;
            // A cache ray's light waits on no shadow ray; a probe's hit lit
            // on the spot keeps that it was, and whether its cell was new.
            pending.row = select(GI_NO_ROW, GI_ROW_INDEX | waiting, probe);
            let direct = gi_hit_direct(ray_surfaces[row], ray.dir, sample, pending.light, GI_PATH_ROUGHNESS);
            pending.light = 0u;
            if direct.lit {
                let p = ray.origin + ray.dir * ray_hits[row].t;
                let footprint = scene_ray_footprint(ray, ray_hits[row].t);
                let from_hit = scene_hit_origin(ray_hits[row]);
                out[0] = gi_shadow_ray(p, direct.side, sample, footprint, space);
                asks[0] = scene_occlusion_ask(sample.light, from_hit);
                pending.light = scene_pack_radiance(direct.light * way);
                pending.row = waiting;
                count = 1u;
                // Its share beside the lamps' rays, where they find it too.
                if !probe && lamps > 0u && space == lamps_space() {
                    let t = ray_hits[row].t;
                    let leaf = lamp_leaf(light_sample_light(sample));
                    if leaf != LIGHT_TREE_NONE && lamp_near(leaf, p, t * t) {
                        let face = scene_surface_face(ray_surfaces[row]);
                        let theirs = lamp_density(leaf, p, face);
                        let own = density_there(f32(CACHE_RAYS) * max(dot(cell_normal, ray.dir), 0.0) / PI, face, ray.dir, t * t);
                        if theirs > 0.0 {
                            cell.share = own / (own + theirs);
                            if lamp_has_extent(light_tree_nodes[leaf]) {
                                out[count] = lamp_way(leaf, p, face, space);
                                asks[count] = scene_occlusion_ask(0u, from_hit);
                                cell.way = count;
                                count += 1u;
                            }
                        }
                    }
                }
            }
        }
        if cell.row != GI_NO_ROW {
            let sample = light_samples[cell.row];
            // Where and as wide as it was asked for: the cell's entry may
            // hold a later reader's point by now.
            let asked = light_queries[cell.row];
            cell.row = GI_NO_ROW;
            if light_sample_found(sample) {
                let n = scene_unpack_unit(asked.normal);
                let cos_l = max(dot(n, light_sample_dir(sample)), 0.0);
                // Its share against the cell's rays, where they can meet it.
                var w = 1.0;
                if light_sample_met(sample, GI_LIGHTS_MET) {
                    w = light_mis_balance(light_sample_pdf(sample), cos_l / BSDF_PI);
                }
                let e = light_sample_radiance(sample) * cos_l * w;
                if any(e > vec3<f32>(0.0)) {
                    // Offset once, from the point itself, along the side it
                    // is asked on; from a leaf, to the side the light is on.
                    let entry = radiance_cache_entries[cache_list[r / CACHE_RAYS]];
                    var off = n;
                    if radiance_cache_leaves(entry) { off = radiance_cache_entry_off(entry, light_sample_dir(sample)); }
                    let shadow = gi_shadow_ray(asked.position, off, sample, asked.width, space);
                    let ask = scene_occlusion_ask(sample.light, 0u);
                    out[count] = shadow;
                    asks[count] = ask;
                    cell.light = scene_pack_radiance(e);
                    cell.row = count;
                    count += 1u;
                }
            }
        }
        if !probe && r % CACHE_RAYS == 0u && lamps > 0u && space == lamps_space() {
            let e = radiance_cache_entries[cache_list[r / CACHE_RAYS]];
            let brings = cell_lamps(e, cache_plan[CACHE_PLAN_ROW] + cached, frame_hash(row ^ gi_trace.info.x ^ 0x5bd1e995u));
            if any(brings.light > vec3<f32>(0.0)) {
                // As far off its surface as its own rays start.
                let x = radiance_cache_entry_point(e);
                let o = x + radiance_cache_entry_off(e, brings.dir) * distance(ray.origin, x);
                out[count] = lamp_to(o, brings.point, 0.0, space);
                asks[count] = scene_occlusion_ask(0u, 0u);
                cell.lamps = scene_pack_radiance(brings.light);
                cell.lamps_from = brings.row;
                cell.lamps_row = count;
                count += 1u;
            }
        }
    }
    if lamp {
        let found = gi_pending[row];
        if found.row != GI_NO_ROW && lamp_shaded(found.light, light_samples[found.row]) {
            let ray = gi_rays[row];
            let t = ray_hits[row].t;
            let sample = light_samples[found.row];
            out[0] = lamp_shade_ray(ray.origin + ray.dir * t, scene_surface_face(ray_surfaces[row]), sample, scene_ray_footprint(ray, t), scene_ray_space(ray));
            asks[0] = scene_occlusion_ask(sample.light, scene_hit_origin(ray_hits[row]));
            count = 1u;
        }
    }
    // The workgroup's shadow rays in one block of the stream.
    var slot = 0u;
    if count > 0u { slot = atomicAdd(&w_rows, count); }
    workgroupBarrier();
    if li == 0u {
        let here = atomicLoad(&w_rows);
        w_base = select(0u, atomicAdd(&shadow_header[3], here), here > 0u);
    }
    workgroupBarrier();
    let base = w_base + slot;
    for (var k = 0u; k < count; k++) {
        shadow_rays[base + k] = out[k];
        shadow_hits[base + k] = asks[k];
    }
    if lamp && count > 0u { gi_pending[row].rest = base; }
    if pending.row != GI_NO_ROW && (pending.row & GI_ROW_INDEX) != GI_ROW_INDEX { pending.row += base; }
    if cell.row != GI_NO_ROW { cell.row += base; }
    if cell.way != GI_NO_ROW { cell.way += base; }
    if cell.lamps_row != GI_NO_ROW { cell.lamps_row += base; }
    if live {
        gi_pending[row] = pending;
        if !probe { cell_pending[r] = cell; }
    }
}

// The shadow stream's dispatch for the tracers, from its count; and the
// count into the frame's statistics.
@compute @workgroup_size(1)
fn gi_shadow_header() {
    let count = atomicLoad(&shadow_header[3]);
    let shadow_header_groups = ray_stream_groups(count);
    atomicStore(&shadow_header[0], shadow_header_groups.x);
    atomicStore(&shadow_header[1], shadow_header_groups.y);
    atomicStore(&shadow_header[2], shadow_header_groups.z);
    atomicAdd(&stats[GI_SHADOW_STAT], count);
}
