//!use helio_prelude
//!use frame_sky
//!use sky_radiance
//!use frame_ray_stream
//!use frame_ray_surface
//!use frame_surface
//!use frame_bsdf
//!use frame_light_samples
//!use frame_radiance_cache
//!use frame_surface_stops
//!use frame_denoise_irradiance
//!use gi_common
//!use gi_sample
//!use frame_hash
//!use gi_rays
//!use gi_hit
// Traced reflections (README.md, "Reflections"): a ray a block of internal
// pixels along a direction drawn from the pixel's specular lobe, its hit lit
// as GI lights a hit (`gi_hit`: the radiance cache's direct and indirect
// light on the surface the ray met, and what it emits, evaluated by its own
// material), into the frame's denoiser's radiance signal; then the frame's
// indirect-specular layer at every pixel.
//
// - `reflect_rays` (a texel): its traced pixel's ray into the stream
//   `gi_reflections`: a visible normal of the pixel's GGX lobe (Dupuy and
//   Benyoub 2023), the view mirrored about it. No ray for the sky, a pixel a
//   remap drew, or a surface rougher than the traced limit.
// - `reflect_light` (a texel): what the ray met, as the denoiser's samples.
// - `reflect_apply` (a pixel): the layer. Smooth surfaces take the filtered
//   rays; toward the traced limit and past it, the probes' light along the
//   lobe's dominant direction takes over (a wide lobe sees what a probe
//   holds; Lumen's rough reflections reuse its diffuse gather alike). So a
//   rough metal is never left with no indirect light.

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

@group(0) @binding(0) var<uniform> reflect_frame: ReflectFrame;
@group(0) @binding(1) var<storage, read> cameras: array<Camera>;
@group(0) @binding(2) var gbuf_depth: texture_depth_2d;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var surface_tags: texture_2d<f32>;
@group(0) @binding(5) var gbuf_orm: texture_2d<f32>;
@group(0) @binding(6) var layer_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var<storage, read_write> rays: array<SceneRay>;
@group(0) @binding(11) var<storage, read> hits: array<SceneHit>;
@group(0) @binding(12) var<storage, read> surfaces: array<SceneSurface>;
@group(0) @binding(13) var reflected: texture_2d<f32>;
@group(0) @binding(15) var signal0: texture_storage_2d<rgba16float, write>;
@group(0) @binding(16) var signal1: texture_storage_2d<rgba16float, write>;
// x: whether every tracer answered the stream in full this frame.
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

@compute @workgroup_size(8, 8)
fn reflect_rays(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = reflect_frame.size.zw;
    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    let side = reflect_frame.info.x;
    let p = vec2<i32>(denoise_traced_pixel(id.xy, reflect_frame.info.y, side, reflect_frame.size.xy));
    var ray = SceneRay(vec3<f32>(0.0), 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u);
    let r = receiver(p);
    if r.valid && r.roughness < reflect_frame.tuning.x {
        let v = normalize(reflect_frame.eye.xyz - r.x);
        let s = surface_data(vec3<f32>(1.0), r.n, r.roughness, 0.0, vec3<f32>(0.0));
        let frame = bsdf_frame(s);
        let local = bsdf_local_view(frame, v);
        let alpha = bsdf_alphas(s);
        let h = bsdf_sample_visible_normal(local, alpha, texel_sample(i, reflect_frame.info.y, 7u));
        var wi = reflect(-local, h);
        // A microfacet that turns the ray under the surface carries no
        // light: the mirror's direction stands for it.
        if wi.z <= 1e-3 { wi = reflect(-local, vec3<f32>(0.0, 0.0, 1.0)); }
        let direction = normalize(bsdf_to_world(frame, wi));
        let pixel = reflect_frame.tuning.y * max(dot(r.x - reflect_frame.eye.xyz, reflect_frame.forward.xyz), 0.0);
        let cone = scene_cone_in_space(
            scene_ray_cone(f32(side) * pixel, min(alpha.x, REFLECT_SPREAD_LIMIT), RAY_MASK_ALL),
            reflect_frame.info.w);
        ray = SceneRay(r.x + r.n * gi_ray_offset(r.x), GI_RAY_REACH, direction, cone);
    }
    rays[i] = ray;
}

@compute @workgroup_size(8, 8)
fn reflect_light(@builtin(global_invocation_id) id: vec3<u32>) {
    let traced = reflect_frame.size.zw;
    if any(id.xy >= traced) { return; }
    let i = id.y * traced.x + id.x;
    let ray = rays_in[i];
    // No sample: no ray, or a tracer that could not answer for geometry it
    // knows (its misses would show the sky through it).
    var radiance = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    if ray.t_max > 0.0 && reflect_answer.x != 0u {
        let hit = hits[i];
        let eye = gi_trace.eye.xyz;
        if hit.t <= 0.0 {
            radiance = vec4<f32>(gi_sky_radiance((ray.origin - eye) * 0.001, ray.dir), 65504.0);
        } else if scene_hit_inside(hit) {
            radiance = vec4<f32>(0.0, 0.0, 0.0, min(hit.t, 65000.0));
        } else {
            let point = ray.origin + ray.dir * hit.t;
            let footprint = scene_ray_footprint(ray, hit.t);
            let lit = gi_hit_light(point - eye, ray.dir, footprint, surfaces[i], scene_ray_space(ray), false, false, true, true);
            radiance = vec4<f32>(lit.reflected + lit.emitted, min(hit.t, 65000.0));
        }
    }
    textureStore(signal0, id.xy, vec4<f32>(min(radiance.rgb, vec3<f32>(65000.0)), radiance.w));
    textureStore(signal1, id.xy, vec4<f32>(ray.dir, 0.0));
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

@compute @workgroup_size(8, 8)
fn reflect_apply(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= reflect_frame.size.xy) { return; }
    let p = vec2<i32>(id.xy);
    let r = receiver(p);
    if !r.valid {
        textureStore(layer_out, p, vec4<f32>(0.0));
        return;
    }
    // The layer's rgb is radiance before Fresnel, a its coverage.
    let v = normalize(reflect_frame.eye.xyz - r.x);
    // The lobe's dominant direction leans toward the normal as it widens
    // (Lagarde and de Rousiers, "Moving Frostbite to PBR").
    let dominant = normalize(mix(reflect(-v, r.n), r.n, r.roughness * r.roughness));
    let probes = gi_irradiance(r.x - gi_trace.eye.xyz, dominant);
    var layer = vec4<f32>(probes.rgb, probes.a);
    let limit = reflect_frame.tuning.x;
    let share = 1.0 - smoothstep(limit * REFLECT_BLEND_FROM, limit, r.roughness);
    if share > 0.0 {
        let traced = traced_light(p);
        if traced.w > 0.0 {
            layer = vec4<f32>(mix(probes.rgb, traced.rgb, share), mix(probes.a, 1.0, share));
        }
    }
    textureStore(layer_out, p, layer);
}
