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
        let nearest = gi_irradiance_with(p, EVERY_WAY, false);
        light = vec4<f32>(mix(nearest.rgb, light.rgb, light.a), max(nearest.a, light.a));
    }
    textureStore(volume_out, cell, light);
}
