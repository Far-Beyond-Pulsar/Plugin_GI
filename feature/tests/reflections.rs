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
    required_experimental_features, required_wgpu_features, required_wgpu_limits, Camera,
    RendererBuilder, RendererConfig,
};
use helio_light_api::{DirectQuality, DirectSettings};
use helio_mesh_host::ray_tracing::SceneDbRayTracing;
use helio_pass_gi::{GiSettings, ReflectionQuality};
use helio_pass_reference::ReferenceSettings;

mod mesh_scene;
use mesh_scene::{adapter, furnace_of, read_texture, scene_db, wait_for_pipelines, FRAME};

const SIZE: u32 = 128;
const GUARD: Duration = Duration::from_secs(240);
/// A furnace (a closed box of albedo 1/2 glowing with radiance 1): with the
/// frame's dielectric specular (`F0 = 0.04`), equilibrium radiance is slightly
/// above `1 / (1 - 1/2) = 2` (checked directly against `helio-pass-reference`).
#[allow(dead_code)]
const RADIANCE: f32 = 2.0;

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
    direct: DirectQuality,
) {
    let Some(adapter) = adapter() else {
        return;
    };
    let features = required_wgpu_features(helio::usable_adapter_features(&adapter));
    if !features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
        eprintln!("no ray queries: skipped");
        return;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: required_wgpu_limits(adapter.limits()),
        experimental_features: required_experimental_features(features),
        ..Default::default()
    }))
    .unwrap();
    let (device, queue) = (Arc::new(device), Arc::new(queue));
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
        .with_feature(DirectSettings {
            quality: direct,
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
    let target = device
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
            format: config.surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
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

    // Metal walls give nearly all their light to each other again, so what the
    // probes and the cache hold of it still climbs long after two pictures in
    // a row look alike (1.96 after 48 frames, 1.99 after 240, 2.01 after 480,
    // of 2.13).
    let settles = if metallic > 0.5 { 240 } else { 48 };
    renderer.set_frame_delta_override(Some(FRAME));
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
        if history.len() >= settles {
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
    let (last, samples) = mean(&read_texture(&device, &queue, traced.texture()), |w| {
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
    // One frame's samples are a noisy mean (one light sample stands for each
    // hit's lamps: 1.93 and 1.96 of a mean of 1.99), so theirs is over frames.
    const FRAMES: u32 = 24;
    let mut sample = last / FRAMES as f32;
    for _ in 1..FRAMES {
        scene.world.flush_gpu_mirror(&queue);
        rays.prepare(&scene.world).unwrap();
        rays.publish(&mut renderer);
        renderer.render(&camera, &target).unwrap();
        let traced = renderer
            .view_of(signal.input(0))
            .expect("the traced signal");
        let texels = read_texture(&device, &queue, traced.texture());
        sample += mean(&texels, |w| w >= 0.0).0 / FRAMES as f32;
    }
    eprintln!(
        "{quality:?} roughness {roughness} metallic {metallic} bounces {bounces} screen hits \
         {screen_hits}: truth {truth:.4}, samples {sample} ({samples}), filtered {value} \
         ({lit} pixels, mean per-pixel error {error})"
    );
    // How the cache answered the rays of the last frame (what it has no light
    // for is lit by the probes).
    let stats = renderer.frame_stats().latest();
    for reader in ["probes", "cache", "pixels"] {
        let states: Vec<String> = helio_pass_gi::HIT_STATES
            .iter()
            .filter_map(|state| {
                let count = stats.get(&format!("gi.hits.{reader}.{state}"))?;
                (count > 0).then(|| format!("{count} {state}"))
            })
            .collect();
        eprintln!("  hits of {reader}: {}", states.join(", "));
    }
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
    furnace_reflects_its_radiance(
        ReflectionQuality::Half,
        0.08,
        0.0,
        1,
        false,
        DirectSettings::default().quality,
    );
}

#[test]
fn a_glossy_furnace_reflects_its_radiance() {
    furnace_reflects_its_radiance(
        ReflectionQuality::Half,
        0.35,
        0.0,
        1,
        false,
        DirectSettings::default().quality,
    );
}

/// A metal's hit has no diffuse light: all it sends back besides what it
/// emits is its specular lobe's, from the further rays and, past the last,
/// the probes. They leave out the walls' own glow, which the hit's light sample
/// brings: with it a metal showed it twice.
#[test]
fn a_metal_furnace_reflects_its_radiance_through_its_bounces() {
    for bounces in [0, 1, 3] {
        furnace_reflects_its_radiance(
            ReflectionQuality::Half,
            0.08,
            1.0,
            bounces,
            false,
            DirectQuality::Analytic,
        );
    }
}

/// The same where the pixels sample the lights, the walls' glow among them.
#[test]
fn a_metal_furnace_reflects_its_radiance_under_sampled_lights() {
    furnace_reflects_its_radiance(
        ReflectionQuality::Half,
        0.08,
        1.0,
        1,
        false,
        DirectQuality::Resampled,
    );
}

#[test]
fn full_resolution_reflections_reflect_the_furnace_s_radiance() {
    furnace_reflects_its_radiance(
        ReflectionQuality::Full,
        0.2,
        0.0,
        1,
        false,
        DirectSettings::default().quality,
    );
}

/// Hits the last frame showed take its lit colour: the furnace's radiance
/// still (the walls show it, their own reflections in it), and a metal's too,
/// with no further ray from them.
#[test]
fn reflections_of_what_the_screen_showed_have_its_light() {
    for (roughness, metallic) in [(0.08, 0.0), (0.35, 0.0), (0.08, 1.0)] {
        furnace_reflects_its_radiance(
            ReflectionQuality::Half,
            roughness,
            metallic,
            1,
            true,
            DirectSettings::default().quality,
        );
    }
}

/// The frame and `helio-pass-reference`'s image of the same `SceneDb` and
/// `Camera`.
struct Compared {
    size: [u32; 2],
    reference: Vec<u32>,
    frame: Vec<u32>,
}

impl Compared {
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

/// Base colour and metallic of a [`mirror_room`]'s other walls and occluder:
/// dark matte paint, so that bounced light cannot mask a fault in the direct.
const DARK: ([f32; 3], f32) = ([0.02; 3], 0.0);
/// The same, reflecting nothing at all: a metal of no colour.
const BLACK: ([f32; 3], f32) = ([0.0; 3], 1.0);

/// What a smooth mirror shows of a wall behind the camera, lit by a small
/// point lamp with an occluder's shadow over its left half: a wall of base
/// colour `albedo`, `roughness` and `metallic` in a room of `others` ([`DARK`], [`BLACK`]), the reference's
/// paths meeting at most `surfaces` surfaces; `None` without an adapter that
/// has ray queries.
fn mirror_room(
    albedo: [f32; 3],
    roughness: f32,
    metallic: f32,
    others: ([f32; 3], f32),
    surfaces: u32,
) -> Option<Compared> {
    let camera = Camera::perspective_look_at(
        Vec3::new(0.0, 1.5, 0.5),
        Vec3::new(0.0, 1.5, -2.0),
        Vec3::Y,
        1.0,
        1.0,
        0.1,
        100.0,
    );
    compared(camera, surfaces, 0.6, |world| {
        mirror_room_of(world, albedo, roughness, metallic, others)
    })
}

/// What [`mirror_room`] holds.
fn mirror_room_of(
    world: &mut pulsar_scenedb::World,
    albedo: [f32; 3],
    roughness: f32,
    metallic: f32,
    others: ([f32; 3], f32),
) {
    // Floor, ceiling and sides.
    for (centre, half) in [
        (Vec3::new(0.0, -0.25, 1.0), Vec3::new(5.5, 0.25, 4.5)),
        (Vec3::new(0.0, 5.25, 1.0), Vec3::new(5.5, 0.25, 4.5)),
        (Vec3::new(-4.25, 2.5, 1.0), Vec3::new(0.25, 2.75, 4.5)),
        (Vec3::new(4.25, 2.5, 1.0), Vec3::new(0.25, 2.75, 4.5)),
    ] {
        mesh_scene::spawn_surface_box(world, centre, half, others.0, 0.0, 0.95, others.1);
    }
    // Smooth silver mirror in front of the camera (z = -2.0) and a black-albedo
    // dielectric mirror strip on its upper band (y >= 2.2) to exercise
    // `bsdf_directional_albedo` when base_color = 0.
    mesh_scene::spawn_surface_box(
        world,
        Vec3::new(0.0, 1.1, -2.0),
        Vec3::new(4.0, 1.1, 0.25),
        [0.9, 0.9, 0.9],
        0.0,
        0.01,
        1.0,
    );
    mesh_scene::spawn_surface_box(
        world,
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
        world,
        Vec3::new(0.0, 2.25, 4.0),
        Vec3::new(4.0, 2.75, 0.25),
        albedo,
        0.0,
        roughness,
        metallic,
    );
    // Occluder between the lamp (x = +1.4, z = 2.6) and the left side of the wall (x < 0).
    mesh_scene::spawn_surface_box(
        world,
        Vec3::new(-0.35, 1.5, 3.2),
        Vec3::new(0.35, 1.4, 0.25),
        others.0,
        0.0,
        0.9,
        others.1,
    );
    // Small point lamp raised so its sub-pixel mirror specular spike sits between
    // the `lit` box (y=42%..68%) and the `black` box (y=10%..22%) while keeping
    // the same horizontal shadow behind the occluder.
    let lamp = world.spawn();
    world.insert(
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
}

/// The scene `fill` makes, seen by `camera` in the frame and in the path
/// tracer's image, whose paths meet at most `surfaces` surfaces. Surfaces up to
/// the roughness `traced` trace reflections. `None` without an adapter that has
/// ray queries.
fn compared(
    camera: Camera,
    surfaces: u32,
    traced: f32,
    fill: impl FnOnce(&mut pulsar_scenedb::World),
) -> Option<Compared> {
    compared_moving(|_| camera.clone(), surfaces, traced, fill)
}

/// Frames the lighting draws before the picture is taken, and the reference
/// after it.
const FRAMES: u32 = 48;

/// [`compared`] for a camera on its way: `camera` of the frames still to come
/// before the one compared, whose view the path tracer then draws.
fn compared_moving(
    camera: impl Fn(u32) -> Camera,
    surfaces: u32,
    traced: f32,
    fill: impl FnOnce(&mut pulsar_scenedb::World),
) -> Option<Compared> {
    // One at a time: the pipelines another test here waits for would put the
    // picture off (`compile::in_flight` counts everyone's), and the reference
    // would go on drawing paths past the frames it is compared after.
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|held| held.into_inner());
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
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let mut scene = scene_db(&device, &queue);
    fill(&mut scene.world);

    let config = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm)
        .with_feature(GiSettings {
            reflections: ReflectionQuality::Full,
            reflection_roughness: traced,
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
    let target = device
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
            format: config.surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    let mut rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
    if let Some(display) = renderer.offered(helio_pass_reference::REFERENCE_HANDLE) {
        display.keep_tracing(true);
    }

    renderer.set_frame_delta_override(Some(FRAME));
    // The picture is taken once the lighting has drawn as many frames as the
    // reference: those before its pipelines were there do not count.
    let start = Instant::now();
    let mut lit_frames = 0u32;
    loop {
        assert!(start.elapsed() < GUARD, "mirror scene did not settle");
        scene.world.flush_gpu_mirror(&queue);
        rays.prepare(&scene.world).unwrap();
        rays.publish(&mut renderer);
        if lit_frames + 1 == FRAMES {
            if let Some(display) = renderer.offered(helio_pass_reference::REFERENCE_HANDLE) {
                display.request_snapshot();
            }
        }
        let camera = camera((FRAMES - 1).saturating_sub(lit_frames));
        renderer.render(&camera, &target).unwrap();
        if helio_core::compile::in_flight() > 0 {
            wait_for_pipelines(GUARD);
            lit_frames = 0;
            continue;
        }
        lit_frames += 1;
        let Some(img) = renderer
            .offered(helio_pass_reference::REFERENCE_HANDLE)
            .and_then(|reference| reference.image())
        else {
            continue;
        };
        if img.frames >= FRAMES {
            if let Some(snap) = img.snapshot.as_ref() {
                return Some(Compared {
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
    let Some(room) = mirror_room([0.8, 0.8, 0.8], 0.85, 0.0, DARK, 6) else {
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
/// four times the highlight's tail. The other walls are black for the same
/// reason: at 2% they bring the metal's edge a fifth more light, which the
/// frame has and paths of two surfaces have not. Within a quarter: the
/// reflection's filter spreads a highlight that falls 200 times from the
/// centre to the edge. The highlight is measured left of the lamp's own image
/// in the mirror, which lies in it: narrower than a pixel and thousands of
/// times brighter, it has what the pixel's middle happens to meet of it in the
/// frame and its mean over the pixel in the path tracer.
#[test]
fn a_rough_metal_seen_in_a_mirror_keeps_its_highlight() {
    let Some(room) = mirror_room([0.9, 0.7, 0.4], 0.65, 1.0, BLACK, 2) else {
        return;
    };
    let mut failed = Vec::new();
    for (name, xs, ys) in [
        ("highlight", 60..66, 30..45),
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

/// Half a side of [`ball_room`], and its ball's radius.
const HALL: f32 = 3.0;
const BALL: f32 = 1.0;

/// The light of a wall of [`ball_room`]: no two alike in any mix of them.
fn wall_light(axis: usize, positive: bool) -> Vec3 {
    let light = [
        [Vec3::new(0.2, 2.0, 0.1), Vec3::new(2.0, 0.1, 0.1)],
        [Vec3::new(0.3, 0.3, 0.3), Vec3::new(0.1, 0.3, 2.0)],
        [Vec3::new(1.5, 0.1, 1.5), Vec3::new(1.6, 1.4, 0.1)],
    ];
    light[axis][usize::from(positive)]
}

/// A white metal ball of `roughness` in a hall whose six walls glow, each in a
/// colour of its own, and reflect nothing: all the ball's light is theirs, met
/// once.
fn ball_room(world: &mut pulsar_scenedb::World, roughness: f32) {
    for axis in 0..3 {
        for positive in [false, true] {
            let mut centre = Vec3::ZERO;
            centre[axis] = (HALL + 0.25) * if positive { 1.0 } else { -1.0 };
            let mut half = Vec3::splat(HALL + 0.5);
            half[axis] = 0.25;
            let light = wall_light(axis, positive);
            let black = [0.0, 0.0, 0.0, 1.0];
            let row = helio_mats::MaterialRow::new(black, 0.95, 1.0, light.to_array(), 1.0);
            mesh_scene::spawn_box_shaded(world, centre, half, row, |n| n);
        }
    }
    let white = helio_mats::MaterialRow::new([1.0; 4], roughness, 1.0, [0.0; 3], 0.0);
    mesh_scene::spawn_sphere(world, Vec3::ZERO, BALL, white);
}

/// Where the camera of the balls stands, off every axis, and what it sees at a
/// pixel's middle: the ball's normal there and the wall a mirror shows, or
/// `None` past the ball.
const FROM: Vec3 = Vec3::new(0.9, 0.7, 2.4);
const VIEW: f32 = 0.9;

fn on_the_ball(x: u32, y: u32, size: [u32; 2]) -> Option<(f32, (usize, bool))> {
    let ahead = -FROM.normalize();
    let right = ahead.cross(Vec3::Y).normalize();
    let up = right.cross(ahead);
    let at = |v: u32, side: u32| ((v as f32 + 0.5) / side as f32 * 2.0 - 1.0) * (VIEW / 2.0).tan();
    let ray = (ahead + right * at(x, size[0]) - up * at(y, size[1])).normalize();
    let along = -FROM.dot(ray);
    let depth = along * along - FROM.length_squared() + BALL * BALL;
    if depth <= 0.0 {
        return None;
    }
    let normal = (FROM + ray * (along - depth.sqrt())) / BALL;
    let back = ray - 2.0 * ray.dot(normal) * normal;
    // The wall it meets first.
    let reach = |axis: usize| (HALL * back[axis].signum() - normal[axis] * BALL) / back[axis];
    let axis = (0..3).min_by(|&a, &b| reach(a).total_cmp(&reach(b)))?;
    Some((-ray.dot(normal), (axis, back[axis] > 0.0)))
}

fn ball(roughness: f32) -> Option<Compared> {
    let camera = Camera::perspective_look_at(FROM, Vec3::ZERO, Vec3::Y, VIEW, 1.0, 0.1, 100.0);
    // Every ball traces its reflections: none hands over to the probes.
    compared(camera, 2, 1.0, |world| ball_room(world, roughness))
}

/// A mirror ball shows each wall where the law of reflection puts it, with the
/// wall's own light: checked against the reflected ray worked out here, not
/// against another renderer.
#[test]
fn a_mirror_ball_shows_each_wall_where_the_law_of_reflection_puts_it() {
    let Some(shown) = ball(0.01) else {
        return;
    };
    let [w, h] = shown.size;
    let frame: &[[f32; 4]] = bytemuck::cast_slice(&shown.frame);
    let mut seen = std::collections::BTreeMap::new();
    let walls = (0..3).flat_map(|axis| [(axis, false), (axis, true)]);
    let (mut elsewhere, mut dimmed) = (Vec::new(), Vec::new());
    const FAR: u32 = 4;
    // A twentieth of the brightest wall.
    const DIM: f32 = 0.1;
    for (y, x) in (FAR..h - FAR).flat_map(|y| (FAR..w - FAR).map(move |x| (y, x))) {
        let Some((facing, wall)) = on_the_ball(x, y, shown.size) else {
            continue;
        };
        // Whether the pixels `away` from this one show the same wall: no edge
        // crosses them.
        let whole = |away: u32| {
            [(0, 0), (2, 0), (0, 2), (2, 2)].iter().all(|&(dx, dy)| {
                on_the_ball(x + dx * away - away, y + dy * away - away, shown.size)
                    .is_some_and(|(_, other)| other == wall)
            })
        };
        if facing < 0.3 || !whole(2) {
            continue;
        }
        let p = frame[(y * w + x) as usize];
        let (got, want) = (Vec3::new(p[0], p[1], p[2]), wall_light(wall.0, wall.1));
        let nearest = walls
            .clone()
            .min_by(|a, b| {
                let off = |w: &(usize, bool)| got.distance(wall_light(w.0, w.1));
                off(a).total_cmp(&off(b))
            })
            .unwrap();
        if nearest != wall {
            elsewhere.push((x, y, wall, got));
        }
        // The filter still mixes a little of the next wall in near an edge.
        if whole(FAR) {
            *seen.entry(wall).or_insert(0) += 1;
            if (got - want).abs().max_element() > DIM {
                dimmed.push((x, y, wall, got));
            }
        }
    }
    eprintln!("pixels of the ball by wall: {seen:?}");
    assert!(seen.len() >= 5, "too little to see");
    assert!(elsewhere.is_empty(), "another wall: {elsewhere:?}");
    assert!(dimmed.is_empty(), "another light: {dimmed:?}");
}

/// The rougher the ball, the wider it blurs the walls, as much as the path
/// tracer of the same surface: compared over a grid of patches of the ball.
#[test]
fn a_rougher_ball_blurs_the_walls_as_the_path_tracer_does() {
    let mut spread = Vec::new();
    for roughness in [0.15f32, 0.3, 0.5] {
        let Some(shown) = ball(roughness) else {
            return;
        };
        let [w, h] = shown.size;
        let frame: &[[f32; 4]] = bytemuck::cast_slice(&shown.frame);
        let paths: &[[f32; 4]] = bytemuck::cast_slice(&shown.reference);
        const PATCH: u32 = 8;
        let (mut worst, mut off, mut patches) = (0.0f32, 0.0f32, Vec::new());
        for (py, px) in (0..h / PATCH).flat_map(|y| (0..w / PATCH).map(move |x| (y, x))) {
            let mut sums = [Vec3::ZERO; 2];
            let inside = (0..PATCH * PATCH).all(|k| {
                let (x, y) = (px * PATCH + k % PATCH, py * PATCH + k / PATCH);
                let at = (y * w + x) as usize;
                let (f, p) = (frame[at], paths[at]);
                sums[0] += Vec3::new(f[0], f[1], f[2]);
                sums[1] += Vec3::new(p[0], p[1], p[2]) / p[3].max(1.0);
                on_the_ball(x, y, shown.size).is_some_and(|(facing, _)| facing > 0.3)
            });
            if inside {
                let [got, want] = sums.map(|s| s / (PATCH * PATCH) as f32);
                let by = (got - want).abs().max_element();
                worst = worst.max(by);
                off += by;
                patches.push((got, want));
            }
        }
        let count = patches.len() as f32;
        let deviation = |of: fn(&(Vec3, Vec3)) -> Vec3| {
            let mean = patches.iter().map(of).sum::<Vec3>() / count;
            (patches
                .iter()
                .map(|p| (of(p) - mean).length_squared())
                .sum::<f32>()
                / count)
                .sqrt()
        };
        let (got, want) = (deviation(|p| p.0), deviation(|p| p.1));
        eprintln!(
            "roughness {roughness}: {count} patches, off {:.4} on average and {worst:.4} at most; \
             they differ by {got:.4}, the path tracer's by {want:.4}",
            off / count
        );
        spread.push((got, want, off / count, worst));
    }
    for (got, want, off, worst) in &spread {
        assert!((got / want - 1.0).abs() < 0.1, "{got} against {want}");
        assert!(*off < 0.09 && *worst < 0.2, "off {off}, {worst} at most");
    }
    assert!(
        spread.windows(2).all(|two| two[1].0 < two[0].0),
        "a rougher ball must blur more: {spread:?}"
    );
}

/// Fine bright bars seen in a glossy panel stay bars while the camera slides
/// past: the frame it arrives in has the path tracer's bars, as far apart in
/// brightness and in the same places. An accumulation that kept too much of the
/// frames before would smear them together or leave them behind; one that kept
/// too little would leave them noisy.
#[test]
fn bars_in_a_glossy_panel_stay_sharp_while_the_camera_slides() {
    let fill = |world: &mut pulsar_scenedb::World| {
        let black = [0.0, 0.0, 0.0, 1.0];
        let row = |glow| helio_mats::MaterialRow::new(black, 0.95, 1.0, [1.0; 3], glow);
        // A dim hall, and bars of 30 cm behind the camera.
        for (centre, half) in [
            (Vec3::new(0.0, 0.0, 3.25), Vec3::new(3.5, 3.5, 0.25)),
            (Vec3::new(0.0, 0.0, -3.25), Vec3::new(3.5, 3.5, 0.25)),
            (Vec3::new(3.25, 0.0, 0.0), Vec3::new(0.25, 3.5, 3.5)),
            (Vec3::new(-3.25, 0.0, 0.0), Vec3::new(0.25, 3.5, 3.5)),
            (Vec3::new(0.0, 3.25, 0.0), Vec3::new(3.5, 0.25, 3.5)),
            (Vec3::new(0.0, -3.25, 0.0), Vec3::new(3.5, 0.25, 3.5)),
        ] {
            mesh_scene::spawn_box_shaded(world, centre, half, row(0.1), |n| n);
        }
        for k in -5..=5 {
            let centre = Vec3::new(k as f32 * 0.6, 0.0, 2.9);
            let half = Vec3::new(0.15, 2.9, 0.05);
            mesh_scene::spawn_box_shaded(world, centre, half, row(2.0), |n| n);
        }
        let panel = helio_mats::MaterialRow::new([1.0; 4], 0.12, 1.0, [0.0; 3], 0.0);
        let (centre, half) = (Vec3::new(0.0, 0.0, -1.1), Vec3::new(2.5, 2.5, 0.1));
        mesh_scene::spawn_box_shaded(world, centre, half, panel, |n| n);
    };
    // Three centimetres a frame, over the last 24.
    let camera = |left: u32| {
        let at = Vec3::new(0.3 - 0.03 * left.min(24) as f32, 0.2, 0.9);
        Camera::perspective_look_at(at, at - Vec3::Z, Vec3::Y, 1.0, 1.0, 0.1, 100.0)
    };
    let Some(shown) = compared_moving(camera, 2, 0.6, fill) else {
        return;
    };
    let [w, h] = shown.size;
    // Each column's brightness over the panel's middle rows.
    let columns = |words: &[u32]| -> Vec<f32> {
        let px: &[[f32; 4]] = bytemuck::cast_slice(words);
        let rows = h * 2 / 5..h * 3 / 5;
        let of = |x: u32| {
            let sum: f32 = rows
                .clone()
                .map(|y| {
                    let p = px[(y * w + x) as usize];
                    p[1] / p[3].max(1.0)
                })
                .sum();
            sum / rows.len() as f32
        };
        (w / 8..w * 7 / 8).map(of).collect()
    };
    let (frame, paths) = (columns(&shown.frame), columns(&shown.reference));
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let (m, n) = (mean(&frame), mean(&paths));
    let product = |a: &[f32], am: f32, b: &[f32], bm: f32| -> f32 {
        a.iter().zip(b).map(|(a, b)| (a - am) * (b - bm)).sum()
    };
    let (ff, pp) = (product(&frame, m, &frame, m), product(&paths, n, &paths, n));
    let alike = product(&frame, m, &paths, n) / (ff * pp).sqrt();
    let contrast = (ff / pp).sqrt();
    eprintln!("bars: brightness {m:.3} of {n:.3}, contrast {contrast:.3}, alike {alike:.4}");
    assert!((m / n - 1.0).abs() < 0.1, "brightness {m} of {n}");
    assert!((contrast - 1.0).abs() < 0.25, "contrast {contrast}");
    assert!(alike > 0.95, "the bars are elsewhere: {alike}");
}

/// Temporary diagnosis for Plugin_GI#62 (not for merging): what the mirror
/// ball's rays met, a wall at a time, first with the ray projection the frame
/// started with and then with one made after everything was built.
#[test]
fn diag_ball_rays() {
    let Some(adapter) = adapter() else {
        return;
    };
    let features = required_wgpu_features(helio::usable_adapter_features(&adapter));
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: required_wgpu_limits(adapter.limits()),
        experimental_features: required_experimental_features(features),
        ..Default::default()
    }))
    .unwrap();
    let (device, queue) = (Arc::new(device), Arc::new(queue));
    let mut scene = scene_db(&device, &queue);
    ball_room(&mut scene.world, 0.01);
    let settings = GiSettings {
        reflections: ReflectionQuality::Full,
        reflection_roughness: 1.0,
        ..Default::default()
    };
    let signal = settings.reflection_config().unwrap().signal();
    // With the reference path tracer in the graph, as the failing tests have.
    let camera = Camera::perspective_look_at(FROM, Vec3::ZERO, Vec3::Y, VIEW, 1.0, 0.1, 100.0);
    // 0: the frame; 30 and 31: the reflection layer's coverage and light as
    // the lighting reads them.
    for phase in [0u32, 30, 31] {
        let config = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm)
            .with_feature(settings.clone())
            .with_feature(ReferenceSettings {
                paths_per_frame: 65_536,
                max_depth: 2,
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
        let target = device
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
                format: config.surface_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        renderer.set_frame_delta_override(Some(FRAME));
        renderer.set_debug_mode(phase);
        let mut rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
        let mut lit = 0;
        if let Some(display) = renderer.offered(helio_pass_reference::REFERENCE_HANDLE) {
            display.keep_tracing(true);
        }
        while lit < 64 {
            scene.world.flush_gpu_mirror(&queue);
            rays.prepare(&scene.world).unwrap();
            rays.publish(&mut renderer);
            renderer.render(&camera, &target).unwrap();
            if helio_core::compile::in_flight() > 0 {
                wait_for_pipelines(GUARD);
                lit = 0;
                continue;
            }
            lit += 1;
            if lit == 62 {
                if let Some(display) = renderer.offered(helio_pass_reference::REFERENCE_HANDLE) {
                    display.request_snapshot();
                }
            }
        }
        let traced = renderer.view_of(signal.input(0)).expect("the signal");
        let texels = read_texture(&device, &queue, traced.texture());
        let size = [traced.texture().width(), traced.texture().height()];
        // By wall: no sample, missed, hit, hit and black; the hits' distance
        // and light summed.
        let mut walls = std::collections::BTreeMap::new();
        for (y, x) in (0..size[1]).flat_map(|y| (0..size[0]).map(move |x| (y, x))) {
            let Some((facing, wall)) = on_the_ball(x, y, size) else {
                continue;
            };
            if facing < 0.3 {
                continue;
            }
            let t = &texels[((y * size[0] + x) * 4) as usize..][..4];
            let tally = walls.entry(wall).or_insert(([0u32; 4], 0.0f32, Vec3::ZERO));
            if t[3] < 0.0 {
                tally.0[0] += 1;
            } else if t[3] >= 65000.0 {
                tally.0[1] += 1;
            } else {
                tally.0[2] += 1;
                let light = Vec3::new(t[0], t[1], t[2]);
                if light.max_element() < 1e-3 {
                    tally.0[3] += 1;
                }
                tally.1 += t[3];
                tally.2 += light;
            }
        }
        for (wall, ([none, missed, hit, black], distance, light)) in walls {
            let n = hit.max(1) as f32;
            eprintln!(
                "diag {phase}: wall {wall:?}: {none} no sample, {missed} missed, {hit} hit \
                 ({black} black), distance {:.3}, light {:?} for {:?}",
                distance / n,
                light / n,
                wall_light(wall.0, wall.1)
            );
        }
        let stats = renderer.frame_stats().latest();
        eprintln!(
            "diag {phase}: {} rays",
            stats.get("rays.gi_reflections").unwrap_or(0)
        );
        // The same walls after the denoiser, and in the frame itself.
        let by_wall = |name: &str, size: [u32; 2], texels: &[f32]| {
            let mut walls = std::collections::BTreeMap::new();
            for (y, x) in (0..size[1]).flat_map(|y| (0..size[0]).map(move |x| (y, x))) {
                if let Some((_, wall)) = on_the_ball(x, y, size).filter(|(f, _)| *f >= 0.3) {
                    let t = &texels[((y * size[0] + x) * 4) as usize..][..4];
                    let tally = walls
                        .entry(wall)
                        .or_insert((0u32, 0u32, Vec3::ZERO, 0.0f32));
                    let light = Vec3::new(t[0], t[1], t[2]);
                    tally.0 += 1;
                    tally.1 += u32::from(light.max_element() < 1e-3);
                    tally.2 += light;
                    tally.3 += t[3];
                }
            }
            for (wall, (count, black, light, w)) in walls {
                eprintln!(
                    "diag {phase} {name}: wall {wall:?}: {count} pixels, {black} black, light {:?}, w {:.2}",
                    light / count as f32,
                    w / count as f32
                );
            }
        };
        match renderer
            .offered(helio_pass_denoise::radiance_probe("gi_reflections"))
            .and_then(|probe| probe.textures())
        {
            Some(denoised) => by_wall(
                "denoised",
                [denoised[0].width(), denoised[0].height()],
                &read_texture(&device, &queue, &denoised[0]),
            ),
            None => eprintln!("diag {phase}: no denoiser probe"),
        }
        if let Some(img) = renderer
            .offered(helio_pass_reference::REFERENCE_HANDLE)
            .and_then(|reference| reference.image())
        {
            if let Some(snap) = img.snapshot.as_ref() {
                let words = mesh_scene::read(&device, &queue, snap);
                by_wall("frame", img.size, bytemuck::cast_slice(&words));
            }
        }
    }
}
