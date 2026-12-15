//!use frame_ray_stream
//!use gi_common
//!use frame_hash
//!use gi_rays
// The start of the probes' update (README.md, "The frame"): probes that
// came into the clipmap reset, this frame's probe rays written into the probe
// stream for the tracers.

@group(0) @binding(0) var<uniform> frame_gi: GiFrame;
@group(0) @binding(1) var<storage, read_write> gi_probes: array<u32>;
// The probe stream's rays and hits (`gi_probe`): a row a ray, the hits
// cleared for the tracers.
@group(0) @binding(2) var<storage, read_write> probe_rays: array<SceneRay>;
@group(0) @binding(3) var<storage, read_write> probe_hits: array<SceneHit>;
// This frame's update list (GI_MAX_UPDATES probes), then the probes to
// reset.
@group(0) @binding(4) var<storage, read_write> gi_lists: array<u32>;
@group(0) @binding(5) var<uniform> gi_trace: GiTrace;
// Fixed-delay GPU ring buffer of probes held by `gi_integrate` (`4 * GI_MAX_UPDATES`
// entries, each `index + 1u` or `0u` when empty): slot `frame_gi.held_slot` was
// written 4 frames ago, merged deterministically here, and cleared for this frame.
@group(0) @binding(6) var<storage, read_write> gi_held: array<u32>;

var<workgroup> w_sched: array<u32, 2720>;
var<workgroup> w_scan: array<u32, 64>;
var<workgroup> w_total: u32;

// Merges probes held 4 frames ago to the front of `gi_lists[0..frame_gi.updated]`
// in deterministic workgroup-slot order, clearing the consumed ring slot.
@compute @workgroup_size(64)
fn gi_merge_held(@builtin(local_invocation_index) li: u32) {
    let updated = min(frame_gi.updated, GI_MAX_UPDATES);
    if updated == 0u { return; }
    for (var i = li; i < updated; i += 64u) {
        w_sched[i] = gi_lists[i];
    }
    if li == 0u { w_total = 0u; }
    workgroupBarrier();

    let slot_base = frame_gi.held_slot * GI_MAX_UPDATES;
    for (var base = 0u; base < GI_MAX_UPDATES; base += 64u) {
        let idx = base + li;
        var val = 0u;
        if idx < GI_MAX_UPDATES {
            val = gi_held[slot_base + idx];
            if val != 0u {
                gi_held[slot_base + idx] = 0u;
            }
        }
        w_scan[li] = u32(val != 0u);
        workgroupBarrier();
        for (var offset = 1u; offset < 64u; offset <<= 1u) {
            var add = 0u;
            if li >= offset { add = w_scan[li - offset]; }
            workgroupBarrier();
            w_scan[li] += add;
            workgroupBarrier();
        }
        let chunk_start = w_total;
        let out_pos = chunk_start + w_scan[li] - u32(val != 0u);
        if val != 0u && out_pos < updated {
            gi_lists[out_pos] = val - 1u;
        }
        if li == 63u {
            w_total = chunk_start + w_scan[63];
        }
        workgroupBarrier();
    }
    let held_count = min(w_total, updated);
    for (var i = li; held_count + i < updated; i += 64u) {
        gi_lists[held_count + i] = w_sched[i];
    }
}

// Probes that came into the clipmap: no light, no distances, no updates
// (before this frame's integration, which may update them at once).
@compute @workgroup_size(64)
fn gi_reset(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= frame_gi.reset { return; }
    let at = gi_lists[GI_MAX_UPDATES + id.x] * GI_PROBE_WORDS;
    for (var w = 0u; w < GI_PROBE_WORDS; w++) { gi_probes[at + w] = 0u; }
    gi_probes[at + GI_STATE_WORD] = GI_ACTIVE;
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
    if id.x >= frame_gi.updated * GI_RAYS { return; }
    let index = gi_lists[id.x / GI_RAYS];
    let probe = gi_probe_position(index) + gi_trace.eye.xyz;
    let dir = gi_ray_dir(id.x % GI_RAYS, frame_gi.rotation);
    let behind = scene_surface_offset(probe, 0.0);
    probe_rays[id.x] = SceneRay(probe - dir * behind, GI_RAY_REACH, dir, scene_cone_in_space(scene_ray_cone(0.0, GI_RAY_SPREAD, RAY_MASK_ALL), gi_trace.info.y));
    probe_hits[id.x] = SceneHit(0.0, 0u, 0u, 0u);
}
