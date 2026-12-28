//! Traced reflections (`helio_pass_gi::reflections`) in a mesh scene's
//! default graph, traced by the meshes' tracer (ray queries): a glowing
//! closed box, where the radiance along every direction is known, so a
//! reflection ray's sample, the denoised result and the rougher surfaces'
//! probe light all have one right answer. Every wait is on the image
//! settling, under a wall-clock guard.

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::Vec3;
use helio::{
    Camera, RendererBuilder, RendererConfig, required_experimental_features,
    required_wgpu_features, required_wgpu_limits,
};
use helio_mesh_host::ray_tracing::SceneDbRayTracing;
use helio_pass_denoise::RadianceDenoisePass;
use helio_pass_gi::{GiSettings, ReflectionQuality};
use helio_pass_reference::ReferenceSettings;

mod mesh_scene;
use mesh_scene::{adapter, furnace_of, read_texture, scene_db};

const SIZE: u32 = 128;
const GUARD: Duration = Duration::from_secs(240);
/// A furnace (a closed box of albedo 1/2 glowing with radiance 1): with the
/// frame's dielectric specular (`F0 = 0.04`), equilibrium radiance is slightly
/// above `1 / (1 - 1/2) = 2` (checked directly against `helio-pass-reference`).
const RADIANCE: f32 = 2.0;

/// A device with what a renderer with ray queries needs; `None` where there is none.
fn gpu() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let adapter = adapter()?;
    let features = required_wgpu_features(helio::usable_adapter_features(&adapter));
    if !features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
        eprintln!("no ray queries: skipped");
        return None;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: required_wgpu_limits(adapter.limits()),
        experimental_features: required_experimental_features(features),
        ..Default::default()
    }))
    .unwrap();
    Some((Arc::new(device), Arc::new(queue)))
}

/// What a test's frames are drawn into.
fn target(device: &wgpu::Device, format: wgpu::TextureFormat) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default())
}

/// The mean of the radiance (rgb) of the texels of an `Rgba16Float` image
/// whose fourth channel `valid` accepts, and how many there are.
fn mean(texels: &[f32], valid: impl Fn(f32) -> bool) -> (f32, usize) {
    let lit: Vec<f32> = texels
        .chunks(4)
        .filter(|t| valid(t[3]))
        .map(|t| (t[0] + t[1] + t[2]) / 3.0)
        .collect();
    (lit.iter().sum::<f32>() / lit.len().max(1) as f32, lit.len())
}

/// Renders a furnace of walls of roughness `roughness` with reflections at
/// `quality` until the denoised reflections settle, then checks the samples
/// and the filtered result against the furnace's radiance.
fn furnace_reflects_its_radiance(
    quality: ReflectionQuality,
    roughness: f32,
    metallic: f32,
    bounces: u32,
    screen_hits: bool,
) {
    let Some((device, queue)) = gpu() else {
        return;
    };
    let mut scene = scene_db(&device, &queue);
    furnace_of(&mut scene.world, 0.5, 1.0, roughness, metallic);
    let config = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm)
        .with_feature(GiSettings {
            reflections: quality,
            reflection_roughness: 0.6,
            reflection_bounces: bounces,
            reflection_screen_hits: screen_hits,
            ..Default::default()
        })
        .with_feature(ReferenceSettings {
            max_depth: 12,
            paths_per_frame: 16_384,
            ..Default::default()
        });
    let mut renderer =
        RendererBuilder::new(config.clone(), scene.world.gpu_mirror().cloned().unwrap())
            .with_graph(helio_mesh_host::presets::with(
                helio_presets::Preset::Deferred,
                &helio_feature_api::FeatureSet::new().with(helio_pass_gi::GiFeature),
            ))
            .with_external_device()
            .build(
                device.clone(),
                queue.clone(),
                SIZE,
                SIZE,
                config.surface_format,
            );
    let target = target(&device, config.surface_format);
    let camera = Camera::perspective_look_at(
        Vec3::new(-3.5, 1.2, 3.5),
        Vec3::new(4.0, 0.0, -4.0),
        Vec3::Y,
        1.2,
        1.0,
        0.1,
        100.0,
    );
    let mut rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
    if let Some(display) = renderer.offered(helio_pass_reference::REFERENCE_HANDLE) {
        display.keep_tracing(true);
    }

    let start = Instant::now();
    let mut history: Vec<f32> = Vec::new();
    let truth = loop {
        assert!(
            start.elapsed() < GUARD,
            "{quality:?} at roughness {roughness}, metallic {metallic}, {bounces} bounces: \
             did not settle ({:?})",
            history.iter().rev().take(8).collect::<Vec<_>>()
        );
        scene.world.flush_gpu_mirror(&queue);
        rays.prepare(&scene.world).unwrap();
        rays.publish(&mut renderer);
        renderer.render(&camera, &target).unwrap();
        let Some([_, _]) = renderer
            .offered(helio_pass_denoise::radiance_probe("gi_reflections"))
            .and_then(|probe| probe.textures())
        else {
            continue;
        };
        let denoised = renderer
            .offered(helio_pass_denoise::radiance_probe("gi_reflections"))
            .and_then(|probe| probe.textures())
            .unwrap();
        let (value, lit) = mean(&read_texture(&device, &queue, &denoised[0]), |w| w > 0.0);
        if lit == 0 {
            continue;
        }
        history.push(value);
        if history.len() >= 48 {
            let last = &history[history.len() - 24..];
            let (lo, hi) = last
                .iter()
                .fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
            if hi - lo <= 0.01 * value && (value / RADIANCE - 1.0).abs() < 0.15 {
                if let Some(img) = renderer
                    .offered(helio_pass_reference::REFERENCE_HANDLE)
                    .and_then(|reference| reference.image())
                {
                    if img.frames >= 48 {
                        let ref_words = mesh_scene::read(&device, &queue, &img.image);
                        let ref_px: &[[f32; 4]] = bytemuck::cast_slice(&ref_words);
                        let (mut sum, mut count) = (0.0f64, 0usize);
                        for p in ref_px {
                            if p[3] > 0.0 {
                                sum += f64::from((p[0] + p[1] + p[2]) / (3.0 * p[3]));
                                count += 1;
                            }
                        }
                        break (sum / count.max(1) as f64) as f32;
                    }
                }
            }
        }
    };

    let denoised = renderer
        .offered(helio_pass_denoise::radiance_probe("gi_reflections"))
        .and_then(|probe| probe.textures())
        .unwrap();
    let filtered = read_texture(&device, &queue, &denoised[0]);
    let (value, lit) = mean(&filtered, |w| w > 0.0);
    assert_eq!(
        lit,
        filtered.len() / 4,
        "every pixel of a closed box holds a reflection"
    );
    let signal = GiSettings {
        reflections: quality,
        ..Default::default()
    }
    .reflection_config()
    .expect("reflections are on")
    .signal();
    let traced = renderer
        .view_of(signal.input(0))
        .expect("the traced signal");
    let (sample, samples) = mean(&read_texture(&device, &queue, traced.texture()), |w| {
        w >= 0.0
    });
    // Every path of a closed box of smooth walls goes on at every bounce
    // asked for, and no stream holds more than the paths that do; a path
    // whose hit the screen showed ends there, so with screen hits the first
    // stream holds only the rest.
    let stats = renderer.frame_stats().latest();
    // The first stream holds a row a texel that has a ray, and no other.
    assert_eq!(
        stats.get("rays.gi_reflections").unwrap_or(0),
        samples as u64,
        "a row a traced texel with a ray"
    );
    for bounce in 1..=3 {
        let rays = stats
            .get(&format!("rays.gi_reflections_bounce_{bounce}"))
            .unwrap_or(0);
        if screen_hits && bounce == 1 {
            assert!(
                rays > 0 && rays < samples as u64 * 3 / 4,
                "{rays} rays of {samples} paths go on past what the screen showed"
            );
        } else if screen_hits {
            assert!(
                rays < samples as u64 * 3 / 4,
                "bounce {bounce}: {rays} rays"
            );
        } else if bounce <= bounces {
            assert!(
                rays <= samples as u64 && rays >= samples as u64 * 99 / 100,
                "bounce {bounce}: {rays} rays of {samples} paths"
            );
        } else {
            assert_eq!(rays, 0, "bounce {bounce} was not asked for");
        }
    }
    // Per pixel: how far the filtered result is from the reference's answer.
    let error = filtered
        .chunks(4)
        .filter(|t| t[3] > 0.0)
        .map(|t| ((t[0] + t[1] + t[2]) / 3.0 / truth - 1.0).abs())
        .sum::<f32>()
        / lit as f32;
    eprintln!(
        "{quality:?} roughness {roughness} metallic {metallic} bounces {bounces} screen hits \
         {screen_hits}: truth {truth:.4}, samples {sample} ({samples}), filtered {value} \
         ({lit} pixels, mean per-pixel error {error})"
    );
    assert!(
        (sample / truth - 1.0).abs() < 0.08,
        "the rays' samples: {sample} vs truth {truth}"
    );
    assert!(
        error < 0.12,
        "the filtered reflections' per-pixel error: {error}"
    );
}

#[test]
fn a_smooth_furnace_reflects_its_radiance() {
    furnace_reflects_its_radiance(ReflectionQuality::Half, 0.08, 0.0, 1, false);
}

#[test]
fn a_glossy_furnace_reflects_its_radiance() {
    furnace_reflects_its_radiance(ReflectionQuality::Half, 0.35, 0.0, 1, false);
}

/// A metal's hit has no diffuse light: all it sends back besides what it
/// emits is its specular lobe's, from the further rays and, past the last,
/// the probes.
#[test]
fn a_metal_furnace_reflects_its_radiance_through_its_bounces() {
    for bounces in [0, 1, 3] {
        furnace_reflects_its_radiance(ReflectionQuality::Half, 0.08, 1.0, bounces, false);
    }
}

#[test]
fn full_resolution_reflections_reflect_the_furnace_s_radiance() {
    furnace_reflects_its_radiance(ReflectionQuality::Full, 0.2, 0.0, 1, false);
}

/// Hits the last frame showed take its lit colour: the furnace's radiance
/// still (the walls show it, their own reflections in it), and a metal's too,
/// with no further ray from them.
#[test]
fn reflections_of_what_the_screen_showed_have_its_light() {
    for (roughness, metallic) in [(0.08, 0.0), (0.35, 0.0), (0.08, 1.0)] {
        furnace_reflects_its_radiance(ReflectionQuality::Half, roughness, metallic, 1, true);
    }
}

/// What a smooth mirror shows of a wall behind the camera, lit by a small
/// point lamp with an occluder's shadow over its left half: the frame and
/// `helio-pass-reference`'s image of the same `SceneDb` and `Camera`.
struct MirrorRoom {
    size: [u32; 2],
    reference: Vec<u32>,
    frame: Vec<u32>,
}

impl MirrorRoom {
    /// The mean luminance over `xs` by `ys` (percent of the image): the
    /// frame's, then the reference's.
    fn means(&self, xs: std::ops::Range<u32>, ys: std::ops::Range<u32>) -> [f32; 2] {
        let [w, h] = self.size;
        let mean = |words: &[u32], paths: bool| {
            let px: &[[f32; 4]] = bytemuck::cast_slice(words);
            let (mut sum, mut count) = (0.0f32, 0usize);
            for y in (h * ys.start / 100)..(h * ys.end / 100) {
                for x in (w * xs.start / 100)..(w * xs.end / 100) {
                    let p = px[(y * w + x) as usize];
                    let n = if paths { p[3].max(1.0) } else { 1.0 };
                    sum += (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]) / n;
                    count += 1;
                }
            }
            sum / count.max(1) as f32
        };
        [mean(&self.frame, false), mean(&self.reference, true)]
    }
}

/// [`MirrorRoom`] with a wall of base colour `albedo`, `roughness` and
/// `metallic`, the reference's paths meeting at most `surfaces` surfaces;
/// `None` without an adapter that has ray queries.
fn mirror_room(
    albedo: [f32; 3],
    roughness: f32,
    metallic: f32,
    surfaces: u32,
) -> Option<MirrorRoom> {
    let (device, queue) = gpu()?;
    let mut scene = scene_db(&device, &queue);
    // Dark matte floor/ceiling/side enclosure so indirect bounce cannot mask direct-light bugs.
    for (centre, half) in [
        (Vec3::new(0.0, -0.25, 1.0), Vec3::new(5.5, 0.25, 4.5)),
        (Vec3::new(0.0, 5.25, 1.0), Vec3::new(5.5, 0.25, 4.5)),
        (Vec3::new(-4.25, 2.5, 1.0), Vec3::new(0.25, 2.75, 4.5)),
        (Vec3::new(4.25, 2.5, 1.0), Vec3::new(0.25, 2.75, 4.5)),
    ] {
        mesh_scene::spawn_surface_box(&mut scene.world, centre, half, [0.02; 3], 0.0, 0.95, 0.0);
    }
    // Smooth silver mirror in front of the camera (z = -2.0) and a black-albedo
    // dielectric mirror strip on its upper band (y >= 2.2) to exercise
    // `bsdf_directional_albedo` when base_color = 0.
    mesh_scene::spawn_surface_box(
        &mut scene.world,
        Vec3::new(0.0, 1.1, -2.0),
        Vec3::new(4.0, 1.1, 0.25),
        [0.9, 0.9, 0.9],
        0.0,
        0.01,
        1.0,
    );
    mesh_scene::spawn_surface_box(
        &mut scene.world,
        Vec3::new(0.0, 2.6, -2.0),
        Vec3::new(4.0, 0.4, 0.25),
        [0.0, 0.0, 0.0],
        0.0,
        0.01,
        0.0,
    );
    // The wall behind the camera (z = 4.0), tall enough that the upper
    // black dielectric strip reflects the lit wall rather than the dark ceiling.
    mesh_scene::spawn_surface_box(
        &mut scene.world,
        Vec3::new(0.0, 2.25, 4.0),
        Vec3::new(4.0, 2.75, 0.25),
        albedo,
        0.0,
        roughness,
        metallic,
    );
    // Occluder between the lamp (x = +1.4, z = 2.6) and the left side of the wall (x < 0).
    mesh_scene::spawn_surface_box(
        &mut scene.world,
        Vec3::new(-0.35, 1.5, 3.2),
        Vec3::new(0.35, 1.4, 0.25),
        [0.02, 0.02, 0.02],
        0.0,
        0.9,
        0.0,
    );
    // Small point lamp raised so its sub-pixel mirror specular spike sits between
    // the `lit` box (y=42%..68%) and the `black` box (y=10%..22%) while keeping
    // the same horizontal shadow behind the occluder.
    let lamp = scene.world.spawn();
    scene.world.insert(
        lamp,
        helio_light_host::LightComponent::from(helio_light_api::LightRow::from(
            helio_light_api::GpuLight {
                position_range: [1.4, 2.75, 2.6, 8.0],
                color_intensity: [1.0, 0.95, 0.9, 30.0],
                shadow_index: u32::MAX,
                light_type: 1,
                ..Default::default()
            },
        )),
    );

    let config = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm)
        .with_feature(GiSettings {
            reflections: ReflectionQuality::Full,
            reflection_roughness: 0.6,
            ..Default::default()
        })
        .with_feature(ReferenceSettings {
            paths_per_frame: 65_536,
            max_depth: surfaces,
            ..Default::default()
        });
    let mut renderer =
        RendererBuilder::new(config.clone(), scene.world.gpu_mirror().cloned().unwrap())
            .with_graph(helio_mesh_host::presets::with(
                helio_presets::Preset::Deferred,
                &helio_feature_api::FeatureSet::new().with(helio_pass_gi::GiFeature),
            ))
            .with_external_device()
            .build(
                device.clone(),
                queue.clone(),
                SIZE,
                SIZE,
                config.surface_format,
            );
    let target = target(&device, config.surface_format);
    let camera = Camera::perspective_look_at(
        Vec3::new(0.0, 1.5, 0.5),
        Vec3::new(0.0, 1.5, -2.0),
        Vec3::Y,
        1.0,
        1.0,
        0.1,
        100.0,
    );
    let mut rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
    if let Some(display) = renderer.offered(helio_pass_reference::REFERENCE_HANDLE) {
        display.keep_tracing(true);
    }

    let start = Instant::now();
    let mut ref_frames = 0u32;
    loop {
        assert!(start.elapsed() < GUARD, "mirror scene did not settle");
        scene.world.flush_gpu_mirror(&queue);
        rays.prepare(&scene.world).unwrap();
        rays.publish(&mut renderer);
        if ref_frames == 47 {
            if let Some(display) = renderer.offered(helio_pass_reference::REFERENCE_HANDLE) {
                display.request_snapshot();
            }
        }
        renderer.render(&camera, &target).unwrap();
        let Some(img) = renderer
            .offered(helio_pass_reference::REFERENCE_HANDLE)
            .and_then(|reference| reference.image())
        else {
            continue;
        };
        ref_frames = img.frames;
        if ref_frames >= 48 {
            if let Some(snap) = img.snapshot.as_ref() {
                return Some(MirrorRoom {
                    size: img.size,
                    reference: mesh_scene::read(&device, &queue, &img.image),
                    frame: mesh_scene::read(&device, &queue, snap),
                });
            }
        }
    }
}

/// A small point lamp lights a white wall behind the camera, with an occluder
/// casting a shadow over the left half of the wall, seen in a smooth mirror:
/// finer-than-cache reflection hits must take their own direct-light sample
/// and shadow ray (`GiReflectLightPass` + `GiReflectShadowPass`) rather than
/// reading the coarse radiance cache, matching `helio-pass-reference` on the
/// same `SceneDb` and `Camera` (and a black-albedo dielectric mirror strip
/// reflects via `bsdf_directional_albedo` without being treated as dark).
#[test]
fn mirror_reflects_a_shadowed_small_lamp_matching_reference() {
    let Some(room) = mirror_room([0.8, 0.8, 0.8], 0.85, 0.0, 6) else {
        return;
    };
    // Centre band of the silver mirror: the right quarter sees the unoccluded
    // lit wall, the left quarter the occluder's shadow on it.
    let [lit_rt, lit_ref] = room.means(60..82, 42..68);
    let [shad_rt, shad_ref] = room.means(18..38, 42..68);
    // The upper band hits the black-albedo dielectric mirror strip.
    let [black_rt, black_ref] = room.means(58..82, 10..18);
    eprintln!(
        "mirror vs reference: lit rt={lit_rt:.4} ref={lit_ref:.4}, \
         shadowed rt={shad_rt:.4} ref={shad_ref:.4}, black-dielectric rt={black_rt:.4} ref={black_ref:.4}"
    );
    assert!(
        lit_ref > 0.2,
        "reference lit wall reflection too dim: {lit_ref}"
    );
    assert!(
        (lit_rt / lit_ref - 1.0).abs() < 0.15,
        "reflected direct light mismatch: rt={lit_rt} vs ref={lit_ref}"
    );
    assert!(
        shad_rt < 0.25 * lit_rt && (shad_rt - shad_ref).abs() < 0.08 * lit_ref,
        "occluder shadow not resolved in reflection: shad_rt={shad_rt} vs shad_ref={shad_ref} (lit_rt={lit_rt})"
    );
    assert!(
        black_rt > 0.005 && (black_rt / black_ref.max(1e-4) - 1.0).abs() < 0.25,
        "black-albedo dielectric mirror must still reflect via bsdf_directional_albedo: rt={black_rt} vs ref={black_ref}"
    );
}

/// A rough metal wall in the same mirror shows the lamp as a highlight, not
/// as an evenly lit wall: near the highlight's centre and out on the wall,
/// the reflection has the path tracer's light. (Lit as if it were diffuse,
/// the metal is as bright away from the highlight as in it.) The path tracer
/// stops at the wall: past it the light is the lamp's own reflection in the
/// mirror falling on the metal, a caustic no real-time path here carries,
/// four times the highlight's tail. Within a quarter: the reflection's filter
/// spreads a highlight that falls 200 times from the centre to the edge.
#[test]
fn a_rough_metal_seen_in_a_mirror_keeps_its_highlight() {
    let Some(room) = mirror_room([0.9, 0.7, 0.4], 0.65, 1.0, 2) else {
        return;
    };
    let mut failed = Vec::new();
    for (name, xs, ys) in [
        ("highlight", 60..75, 30..45),
        ("middle", 60..75, 50..65),
        ("edge", 85..97, 50..65),
    ] {
        let [frame, reference] = room.means(xs, ys);
        eprintln!("metal in the mirror, {name}: {frame:.4}, reference {reference:.4}");
        if (frame / reference - 1.0).abs() > 0.25 {
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "off: {failed:?}");
}

/// Nine small lamps a centimetre off a wall light a coin of it each, a million
/// times as bright as the glowing room. In the glossy wall across, a still
/// camera's whole view, their images are at most four times the room's light: a
/// coin's light, spread by the lobe over the wall's width. One rare ray that met a
/// coin, taken for what a cell of the radiance cache or of the guide gets, or paid
/// back in full, is a white disc 10 to 40 times the room's (`GiHitCell::fine`,
/// `fold_cell`, `guide_sent`, `guide_worth`, `guide_had`): in Bistro's bar a few
/// stood in every frame. Which rays meet one is chance: `shift` metres over, the
/// lamps give another draw. (The first two each showed one of the causes alone.)
#[test]
fn lamps_close_to_a_wall_leave_no_white_discs_in_a_glossy_one() {
    let Some((device, queue)) = gpu() else {
        return;
    };
    for shift in [0.0, 1.37, 0.548] {
        let brightest = brightest_beside_lamps(&device, &queue, shift);
        assert!(
            brightest < 5.0 * RADIANCE,
            "lamps {shift} m over: a disc of radiance {brightest} in a room of {RADIANCE}"
        );
    }
}

/// The brightest reflection of the first frames of that room.
fn brightest_beside_lamps(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>, shift: f32) -> f32 {
    const HALF: f32 = 12.0;
    const FRAMES: u32 = 24;
    let mut scene = scene_db(device, queue);
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        for side in [-1.0, 1.0] {
            let half = Vec3::splat(HALF + 0.5) - axis * (HALF + 0.25);
            let centre = axis * (side * (HALF + 0.25));
            mesh_scene::spawn_surface_box(&mut scene.world, centre, half, [0.5; 3], 1.0, 0.35, 0.0);
        }
    }
    for i in 0..9 {
        let at = |k: i32| (k - 1) as f32 * 3.0 + shift;
        let lamp = scene.world.spawn();
        scene.world.insert(
            lamp,
            helio_light_host::LightComponent::from(helio_light_api::LightRow::from(
                helio_light_api::GpuLight {
                    position_range: [at(i % 3), at(i / 3), HALF - 0.01, 0.05],
                    color_intensity: [1.0, 1.0, 1.0, 1000.0],
                    shadow_index: u32::MAX,
                    light_type: 1,
                    ..Default::default()
                },
            )),
        );
    }
    let config =
        RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm).with_feature(GiSettings {
            reflections: ReflectionQuality::Full,
            ..Default::default()
        });
    let mut renderer =
        RendererBuilder::new(config.clone(), scene.world.gpu_mirror().cloned().unwrap())
            .with_graph(helio_mesh_host::presets::with(
                helio_presets::Preset::Deferred,
                &helio_feature_api::FeatureSet::new().with(helio_pass_gi::GiFeature),
            ))
            .with_external_device()
            .build(
                device.clone(),
                queue.clone(),
                SIZE,
                SIZE,
                config.surface_format,
            );
    let target = target(device, config.surface_format);
    let camera =
        Camera::perspective_look_at(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y, 1.2, 1.0, 0.1, 100.0);
    let mut rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
    let mut frames = 0;
    let mut worst = 0.0f32;
    while frames < FRAMES {
        scene.world.flush_gpu_mirror(queue);
        rays.prepare(&scene.world).unwrap();
        rays.publish(&mut renderer);
        renderer.render(&camera, &target).unwrap();
        let Some([radiance, _]) = renderer
            .offered(helio_pass_denoise::radiance_probe("gi_reflections"))
            .and_then(|probe| probe.textures())
        else {
            continue;
        };
        let texels = read_texture(device, queue, &radiance);
        let most = texels.chunks(4).map(|t| t[1]).fold(0.0, f32::max);
        if most > 0.0 {
            frames += 1;
            worst = worst.max(most);
        }
    }
    eprintln!(
        "lamps {shift} m over: the brightest reflection is {worst:.2}, the room's {RADIANCE}"
    );
    worst
}
