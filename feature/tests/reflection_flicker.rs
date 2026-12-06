//! A flicker burst of the two noisy signals under a small bright emitter, the
//! hard case for both: a dim closed room lit only by a glowing box, the view
//! and the scene still. Once warm, a still image should stay still. Measured
//! as each pixel's standard deviation over consecutive frames, averaged and
//! divided by the image's mean; printed for the reflections and for the
//! indirect diffuse, and bounded for the reflections.

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::Vec3;
use helio::{
    required_experimental_features, required_wgpu_features, required_wgpu_limits, Camera,
    RendererBuilder, RendererConfig,
};
use helio_mesh_host::ray_tracing::SceneDbRayTracing;
use helio_pass_denoise::RadianceDenoisePass;
use helio_pass_gi::{GiResolvePass, GiSettings};

mod mesh_scene;
use mesh_scene::{adapter, indirect, read, read_texture, scene_db, spawn_surface_box};

const SIZE: u32 = 128;
/// Frames before the burst: past the cache's and the histories' warm-up.
const WARM: usize = 600;
const BURST: usize = 96;

/// A 10 x 5 x 10 m room of glossy walls, dark but for a small box glowing
/// brightly under the ceiling.
fn lamp_room(world: &mut pulsar_scenedb::World, roughness: f32) {
    for (centre, half) in [
        (Vec3::new(0.0, -0.25, 0.0), Vec3::new(5.5, 0.25, 5.5)),
        (Vec3::new(0.0, 5.25, 0.0), Vec3::new(5.5, 0.25, 5.5)),
        (Vec3::new(-5.25, 2.5, 0.0), Vec3::new(0.25, 2.5, 5.0)),
        (Vec3::new(5.25, 2.5, 0.0), Vec3::new(0.25, 2.5, 5.0)),
        (Vec3::new(0.0, 2.5, -5.25), Vec3::new(5.0, 2.5, 0.25)),
        (Vec3::new(0.0, 2.5, 5.25), Vec3::new(5.0, 2.5, 0.25)),
    ] {
        spawn_surface_box(world, centre, half, [0.6; 3], 0.0, roughness, 0.0);
    }
    spawn_surface_box(
        world,
        Vec3::new(1.0, 3.6, -2.0),
        Vec3::new(0.25, 0.25, 0.25),
        [0.5; 3],
        40.0,
        0.8,
        0.0,
    );
}

/// The mean over the lit pixels of each one's standard deviation over the
/// frames, over the mean of the whole burst; and that mean.
fn flicker(frames: &[Vec<f32>]) -> (f32, f32) {
    let pixels = frames[0].len();
    let (mut deviation, mut total) = (0.0f64, 0.0f64);
    for p in 0..pixels {
        let mean = frames.iter().map(|f| f64::from(f[p])).sum::<f64>() / frames.len() as f64;
        let variance = frames
            .iter()
            .map(|f| (f64::from(f[p]) - mean).powi(2))
            .sum::<f64>()
            / frames.len() as f64;
        deviation += variance.sqrt();
        total += mean;
    }
    (
        (deviation / total.max(1e-9)) as f32,
        (total / pixels as f64) as f32,
    )
}

/// The share of lit pixels whose brightest frame stands more than half the
/// image's mean above their median: a flash.
fn flashes(frames: &[Vec<f32>]) -> f32 {
    let pixels = frames[0].len();
    let mean = frames.iter().flatten().map(|&v| f64::from(v)).sum::<f64>()
        / (frames.len() * pixels) as f64;
    let mut flashed = 0usize;
    let mut column = vec![0.0f32; frames.len()];
    for p in 0..pixels {
        for (c, frame) in column.iter_mut().zip(frames) {
            *c = frame[p];
        }
        column.sort_by(f32::total_cmp);
        let spike = column[column.len() - 1] - column[column.len() / 2];
        flashed += usize::from(f64::from(spike) > 0.5 * mean);
    }
    flashed as f32 / pixels as f32
}

fn burst(roughness: f32) -> Option<[(f32, f32); 2]> {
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
    lamp_room(&mut scene.world, roughness);
    let config = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm)
        .with_feature(GiSettings::default());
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
        Vec3::new(-3.5, 1.4, 3.5),
        Vec3::new(2.0, 0.6, -2.0),
        Vec3::Y,
        1.2,
        1.0,
        0.1,
        100.0,
    );
    let mut rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
    let start = Instant::now();
    let (mut rendered, mut reflections, mut diffuse) = (0usize, Vec::new(), Vec::new());
    while reflections.len() < BURST {
        assert!(
            start.elapsed() < Duration::from_secs(300),
            "no burst in time"
        );
        scene.world.flush_gpu_mirror(&queue);
        rays.prepare(&scene.world).unwrap();
        rays.publish(&mut renderer);
        renderer.render(&camera, &target).unwrap();
        let Some(textures) = renderer
            .find_pass_matching::<RadianceDenoisePass>(|p| p.signal().name == "gi_reflections")
            .and_then(RadianceDenoisePass::textures)
        else {
            continue;
        };
        rendered += 1;
        if rendered <= WARM {
            continue;
        }
        reflections.push(
            read_texture(&device, &queue, &textures[0])
                .chunks(4)
                .map(|t| (t[0] + t[1] + t[2]) / 3.0)
                .collect::<Vec<f32>>(),
        );
        let resolve = renderer.find_pass::<GiResolvePass>().unwrap();
        diffuse.push(
            indirect(&read(&device, &queue, resolve.irradiance().unwrap()))
                .iter()
                .map(|p| (p[0] + p[1] + p[2]) / 3.0)
                .collect::<Vec<f32>>(),
        );
    }
    eprintln!(
        "FLASHES roughness {roughness}: reflections {:.4}, indirect diffuse {:.4}",
        flashes(&reflections),
        flashes(&diffuse)
    );
    let measured = [flicker(&reflections), flicker(&diffuse)];
    eprintln!(
        "FLICKER roughness {roughness}: reflections {:.4} (mean {:.4}), indirect diffuse {:.4} (mean {:.4})",
        measured[0].0, measured[0].1, measured[1].0, measured[1].1
    );
    Some(measured)
}

#[test]
fn still_reflections_of_a_small_bright_lamp_stay_still() {
    for roughness in [0.1, 0.3] {
        // 0.041 and 0.052 measured; 0.16 and more with the history clamped
        // where it stands still.
        let Some([reflections, _]) = burst(roughness) else {
            return;
        };
        assert!(
            reflections.0 < 0.07,
            "roughness {roughness}: reflections move {} of their mean a frame",
            reflections.0
        );
    }
}
