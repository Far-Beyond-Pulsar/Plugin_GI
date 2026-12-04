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
use helio_mesh_host::ray_tracing::SceneDbRayTracing;
use helio_pass_denoise::RadianceDenoisePass;
use helio_pass_gi::{GiReflectLightPass, GiSettings, ReflectionQuality};

mod mesh_scene;
use mesh_scene::{adapter, furnace_of, read_texture, scene_db};

const SIZE: u32 = 128;
const GUARD: Duration = Duration::from_secs(240);
/// A furnace of albedo 1/2 glowing with radiance 1: the radiance along every
/// direction is 1 / (1 - 1/2).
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
    let config =
        RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm).with_feature(GiSettings {
            reflections: quality,
            reflection_roughness: 0.6,
            reflection_bounces: bounces,
            reflection_screen_hits: screen_hits,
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

    let start = Instant::now();
    let mut history: Vec<f32> = Vec::new();
    loop {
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
            .find_pass::<RadianceDenoisePass>()
            .and_then(RadianceDenoisePass::textures)
        else {
            continue;
        };
        let denoised = renderer
            .find_pass::<RadianceDenoisePass>()
            .and_then(RadianceDenoisePass::textures)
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
            if hi - lo <= 0.01 * value && (value / RADIANCE - 1.0).abs() < 0.08 {
                break;
            }
        }
    }

    let denoised = renderer
        .find_pass::<RadianceDenoisePass>()
        .and_then(RadianceDenoisePass::textures)
        .unwrap();
    let filtered = read_texture(&device, &queue, &denoised[0]);
    let (value, lit) = mean(&filtered, |w| w > 0.0);
    assert_eq!(
        lit,
        filtered.len() / 4,
        "every pixel of a closed box holds a reflection"
    );
    let signal = renderer
        .find_pass::<GiReflectLightPass>()
        .and_then(GiReflectLightPass::signal_textures)
        .unwrap();
    let (sample, samples) = mean(&read_texture(&device, &queue, &signal[0]), |w| w >= 0.0);
    // Every path of a closed box of smooth walls goes on at every bounce
    // asked for, and no stream holds more than the paths that do; a path
    // whose hit the screen showed ends there, so with screen hits the first
    // stream holds only the rest.
    let stats = renderer.frame_stats().latest();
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
    // Per pixel: how far the filtered result is from the right answer.
    let error = filtered
        .chunks(4)
        .filter(|t| t[3] > 0.0)
        .map(|t| ((t[0] + t[1] + t[2]) / 3.0 / RADIANCE - 1.0).abs())
        .sum::<f32>()
        / lit as f32;
    eprintln!(
        "{quality:?} roughness {roughness} metallic {metallic} bounces {bounces} screen hits \
         {screen_hits}: samples {sample} ({samples}), filtered {value} \
         ({lit} pixels, mean per-pixel error {error})"
    );
    assert!(
        (sample / RADIANCE - 1.0).abs() < 0.08,
        "the rays' samples: {sample}"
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
