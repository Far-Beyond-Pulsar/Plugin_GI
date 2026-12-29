//!use frame_ray_stream
//!use gi_common
//!use frame_hash
//!use gi_rays
// The start of the probes' update (README.md, "The frame"): probes that
// came into the clipmap reset, the probes that update chosen from those whose
// turn it is, their rays written into the probe stream for the tracers.

@group(0) @binding(0) var<uniform> frame_gi: GiFrame;
@group(0) @binding(1) var<storage, read_write> gi_probes: array<u32>;
// The probe stream's rays and hits (`gi_probe`): a row a ray, the hits
// cleared for the tracers.
@group(0) @binding(2) var<storage, read_write> probe_rays: array<SceneRay>;
@group(0) @binding(3) var<storage, read_write> probe_hits: array<SceneHit>;
// This frame's lists (GI_LIST_*).
@group(0) @binding(4) var<storage, read_write> gi_lists: array<u32>;
@group(0) @binding(5) var<uniform> gi_trace: GiTrace;
// The stream's header: the probes' rays, until the cache adds its own.
@group(0) @binding(6) var<storage, read_write> probe_header: array<u32, 4>;
@group(0) @binding(7) var<storage, read_write> stats: array<atomic<u32>>;

// The frame's statistics: the stream's rays, and the probes left asleep.
override GI_RAYS_STAT: u32 = 0u;
override GI_ASLEEP_STAT: u32 = 0u;

// Probes that came into the clipmap: no light, no distances, no updates
// (before this frame's integration, which may update them at once).
@compute @workgroup_size(64)
fn gi_reset(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= frame_gi.reset { return; }
    let at = gi_lists[GI_LIST_RESET + id.x] * GI_PROBE_WORDS;
    for (var w = 0u; w < GI_PROBE_WORDS; w++) { gi_probes[at + w] = 0u; }
    gi_probes[at + GI_STATE_WORD] = GI_ACTIVE;
}

// Turns a lane of `gi_select` decides.
const SELECT_TURNS: u32 = 43u; // ceil(GI_MAX_UPDATES / 64)
var<workgroup> w_kept: array<u32, 64>;

// Whether probe `index` updates on this turn of its. One no surface reads
// (inside a solid, or none within GI_NEAR_SPACINGS) sleeps, taking one turn in
// GI_ASLEEP_TURNS (RTXGI's probe classification), so it still learns when
// something is built beside it or its solid is dug away, and lights what
// floats there.
fn gi_wakes(index: u32) -> bool {
    let at = index * GI_PROBE_WORDS + GI_STATE_WORD;
    let state = gi_probes[at];
    let away = (state >> GI_AWAY_SHIFT) & GI_AWAY_MASK;
    if away < GI_AWAY_UPDATES || away >= GI_AWAY_UPDATES + GI_ASLEEP_TURNS - 1u { return true; }
    gi_probes[at] = state + (1u << GI_AWAY_SHIFT);
    return false;
}

// The probes that update, in the order of their turns (one workgroup: each
// lane decides its share, then writes them after those of the lanes before),
// and the stream's count of their rays.
@compute @workgroup_size(64)
fn gi_select(@builtin(local_invocation_index) li: u32) {
    var kept: array<u32, SELECT_TURNS>;
    var n = 0u;
    for (var i = li * SELECT_TURNS; i < min((li + 1u) * SELECT_TURNS, frame_gi.turns); i++) {
        let index = gi_lists[GI_LIST_TURNS + i];
        if gi_wakes(index) {
            kept[n] = index;
            n += 1u;
        }
    }
    w_kept[li] = n;
    workgroupBarrier();
    var base = 0u;
    for (var lane = 0u; lane < li; lane++) { base += w_kept[lane]; }
    for (var k = 0u; k < n; k++) { gi_lists[base + k] = kept[k]; }
    if li != 63u { return; }
    let count = base + n;
    gi_lists[GI_LIST_COUNT] = count;
    let groups = ray_stream_groups(count * GI_RAYS);
    probe_header[0] = groups.x;
    probe_header[1] = groups.y;
    probe_header[2] = groups.z;
    probe_header[3] = count * GI_RAYS;
    atomicAdd(&stats[GI_RAYS_STAT], count * GI_RAYS);
    atomicAdd(&stats[GI_ASLEEP_STAT], frame_gi.turns - count);
}

// This frame's rays: from each probe to update, its set turned by this
// frame's rotation, in the frame's space. A ray starts a little behind its
// probe, along its own direction, so every ray of a probe that lies on a
// surface crosses it, whichever side f32 rounding put the probe (`gi_light`
// counts it as inside). That is why a probe's rays are not a run
// (`Stream::with_run`): they share no origin. From the probe itself, only
// the rays toward the surface meet it, the probe stays active and passes
// light through the surface (a solid card let 1% through).
@compute @workgroup_size(64)
fn gi_rays_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= gi_lists[GI_LIST_COUNT] * GI_RAYS { return; }
    let index = gi_lists[id.x / GI_RAYS];
    let probe = gi_probe_position(index) + gi_trace.eye.xyz;
    let dir = gi_ray_dir(id.x % GI_RAYS, frame_gi.rotation);
    let behind = scene_surface_offset(probe, 0.0);
    probe_rays[id.x] = SceneRay(probe - dir * behind, GI_RAY_REACH, dir, scene_cone_in_space(scene_ray_cone(0.0, GI_RAY_SPREAD, RAY_MASK_ALL), gi_trace.info.y));
    probe_hits[id.x] = SceneHit(0.0, 0u, 0u, 0u);
}
