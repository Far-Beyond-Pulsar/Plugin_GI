//!use helio_prelude
//!use frame_media
//!use frame_air_light
//!use frame_ray_stream
//!use gi_common
//!use gi_sample
// GI's source of the light the air holds (`helio_frame_api::air_light`): each
// cell's mean radiance over all directions, from the probes around it, and how
// far the clipmap holds the cell (a: the sky's light takes the rest).

@group(0) @binding(0) var<uniform> frame_gi: GiFrame;
@group(0) @binding(1) var<storage, read> gi_probes: array<u32>;
@group(0) @binding(2) var<storage, read> cameras: array<Camera>;
@group(0) @binding(3) var volume_out: texture_storage_3d<rgba16float, write>;

// With no normal a probe's irradiance / pi keeps its first harmonic alone,
// which is its mean radiance, and every probe around the point faces it alike.
const EVERY_WAY: vec3<f32> = vec3<f32>(0.0);

// The light of the probes nearest to `p`, whether they see it or not (a: 1, or
// less toward the clipmap's outer edge; 0 where no probe is near). A level
// whose probes around `p` are all dropped (they lie in the ground, or on a
// floor at their own height) answers by the next probe out to each side of
// them, before the next level does: a coarser level's may lie past the roof.
fn nearest_light(p: vec3<f32>) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    var left = 1.0;
    for (var level = 0u; level < GI_LEVELS && left > 1e-3; level++) {
        let share = left * gi_level_share(level, p);
        if share <= 0.0 { continue; }
        var here = gi_level_irradiance_with(level, p, EVERY_WAY, false);
        if !here.covered {
            let grid = frame_gi.levels[level].origin;
            let local = (p - grid.xyz) / grid.w;
            var around = vec4<f32>(0.0);
            for (var k = 0u; k < 6u; k++) {
                // In the grid: a level's share ends a probe inside its edge.
                var at = vec3<u32>(round(local));
                let first = u32(local[k >> 1u]);
                at[k >> 1u] = select(first + 2u, first - 1u, (k & 1u) == 1u);
                let index = gi_probe_index(level, at);
                let state = gi_probes[index * GI_PROBE_WORDS + GI_STATE_WORD];
                if (state & GI_ACTIVE) == 0u || (state >> 8u) == 0u { continue; }
                around += vec4<f32>(gi_probe_irradiance(index, EVERY_WAY), 1.0);
            }
            if around.a == 0.0 { continue; }
            here.irradiance = around / around.a;
        }
        sum += vec4<f32>(here.irradiance.rgb, 1.0) * share;
        left -= share;
    }
    return vec4<f32>(sum.rgb / max(sum.a, 1e-3), sum.a);
}

@compute @workgroup_size(4, 4, 4)
fn gi_air(@builtin(global_invocation_id) cell: vec3<u32>) {
    let size = textureDimensions(volume_out);
    if any(cell >= size) { return; }
    // From the eye, as the probes are read.
    let p = air_light_cell(cameras[0], cell, size);
    var light = gi_irradiance_with(p, EVERY_WAY, true);
    if light.a < 0.999 {
        // Hidden from the probes around it, the cell is inside something. It
        // is read by the air beside that (the volume is filtered), so it takes
        // those probes' light all the same: the sky's in its place would glow
        // along a cave's floor and walls.
        let nearest = nearest_light(p);
        light = vec4<f32>(mix(nearest.rgb, light.rgb, light.a), max(nearest.a, light.a));
    }
    textureStore(volume_out, cell, light);
}
