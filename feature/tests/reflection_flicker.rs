//! A flicker burst of the two noisy signals under a small bright emitter, the
//! hard case for both: a dim closed room lit only by a glowing box, the view
//! and the scene still. Once warm, a still image should stay still. Measured
//! as each pixel's standard deviation over consecutive frames, averaged and
//! divided by the image's mean; printed for the reflections and for the
//! indirect diffuse, and bounded for the reflections. Stillness alone rewards
//! blur, so the same frames are also held to the image they should show: the
//! mean of the rays' own light, which no filter touched.

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::Vec3;
use helio::{
    required_experimental_features, required_wgpu_features, required_wgpu_limits, Camera,
    RendererBuilder, RendererConfig,
};
use helio_mesh_host::ray_tracing::SceneDbRayTracing;
use helio_pass_gi::GiSettings;

mod mesh_scene;
use mesh_scene::{
    adapter, indirect, read, read_texture, scene_db, spawn_surface_box, wait_for_pipelines, FRAME,
};

const SIZE: u32 = 128;
/// How long a room may take.
const GUARD: Duration = Duration::from_secs(600);
/// Frames before the burst: past the cache's and the histories' warm-up.
const WARM: usize = 600;
const BURST: usize = 96;
/// Frames of rays each of the two estimates of the right image averages: 128
/// a pixel.
const TRUTH: usize = 512;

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

/// The lamp room rendered with the default settings (`screen_hits` as
/// given): a renderer, and the denoised reflections' luminance of a frame.
struct Room {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    scene: pulsar_scenedb::SceneDb,
    renderer: helio::Renderer,
    target: wgpu::TextureView,
    rays: SceneDbRayTracing,
    start: Instant,
}

impl Room {
    /// `None` without ray queries.
    /// With `temporal`, anti-aliased over time: the camera jitters.
    fn new(roughness: f32, screen_hits: bool, temporal: bool) -> Option<Self> {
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
        let mut config = RendererConfig::new(SIZE, SIZE, wgpu::TextureFormat::Rgba8Unorm)
            .with_feature(GiSettings {
                reflection_screen_hits: screen_hits,
                ..Default::default()
            });
        if temporal {
            config = config.with_tsr_quality(helio::TsrQuality::Native);
        }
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
        renderer.set_frame_delta_override(Some(FRAME));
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
        let rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
        Some(Self {
            device,
            queue,
            scene,
            renderer,
            target,
            rays,
            start: Instant::now(),
        })
    }

    /// Renders a frame from the view `angle` degrees round the point looked
    /// at; whether the denoiser had run.
    fn render(&mut self, angle: f32) -> bool {
        assert!(
            self.start.elapsed() < GUARD,
            "the lamp room did not finish in time"
        );
        let target = Vec3::new(2.0, 0.6, -2.0);
        let eye = target
            + glam::Quat::from_rotation_y(angle.to_radians())
                * (Vec3::new(-3.5, 1.4, 3.5) - target);
        let camera = Camera::perspective_look_at(eye, target, Vec3::Y, 1.2, 1.0, 0.1, 100.0);
        wait_for_pipelines(GUARD);
        self.scene.world.flush_gpu_mirror(&self.queue);
        self.rays.prepare(&self.scene.world).unwrap();
        self.rays.publish(&mut self.renderer);
        self.renderer.render(&camera, &self.target).unwrap();
        self.renderer
            .offered(helio_pass_denoise::radiance_probe("gi_reflections"))
            .and_then(|probe| probe.textures())
            .is_some()
    }

    /// Renders until `frames` frames of the view at `angle` have denoised.
    fn hold(&mut self, angle: f32, frames: usize) {
        let mut rendered = 0;
        while rendered < frames {
            rendered += usize::from(self.render(angle));
        }
    }

    fn reflections(&self) -> Vec<f32> {
        let textures = self
            .renderer
            .offered(helio_pass_denoise::radiance_probe("gi_reflections"))
            .and_then(|probe| probe.textures())
            .unwrap();
        read_texture(&self.device, &self.queue, &textures[0])
            .chunks(4)
            .map(|t| (t[0] + t[1] + t[2]) / 3.0)
            .collect()
    }

    /// The mean light of `frames` frames' reflection rays, a value a 2x2
    /// block of pixels (each traces its four pixels in turn, so `frames` is a
    /// multiple of four); NaN where a block has no reflection.
    fn traced(&mut self, frames: usize) -> Vec<f64> {
        assert_eq!(frames % 4, 0);
        let mut sum = Vec::new();
        for _ in 0..frames {
            self.hold(0.0, 1);
            let signal = GiSettings::default()
                .reflection_config()
                .expect("reflections are on")
                .signal();
            let traced = self
                .renderer
                .view_of(signal.input(0))
                .expect("the traced signal");
            let light = read_texture(&self.device, &self.queue, traced.texture());
            sum.resize(light.len() / 4, 0.0);
            for (sum, t) in sum.iter_mut().zip(light.chunks(4)) {
                *sum += if t[3] < 0.0 {
                    f64::NAN
                } else {
                    f64::from(t[0] + t[1] + t[2]) / (3 * frames) as f64
                };
            }
        }
        sum
    }

    fn diffuse(&self) -> Vec<f32> {
        let irradiance = self
            .renderer
            .buffer_of(helio_pass_gi::GI_IRRADIANCE)
            .expect("the indirect diffuse");
        let words = read(&self.device, &self.queue, irradiance);
        // The first half: the fronts.
        indirect(&words[..words.len() / 2])
            .iter()
            .map(|p| (p[0] + p[1] + p[2]) / 3.0)
            .collect()
    }
}

/// How far `frames` are from the image two independent estimates `truth`
/// average to, the root mean square over the 2x2 blocks as a share of its
/// mean: noise and blur both. The product of the distances to the two has
/// neither's own noise in its mean.
fn error(frames: &[Vec<f32>], truth: &[Vec<f64>; 2]) -> f32 {
    // Square images, of the internal resolution.
    let size = frames[0].len().isqrt();
    let half = truth[0].len().isqrt();
    assert_eq!(size, 2 * half);
    let (mut square, mut total, mut count) = (0.0, 0.0, 0usize);
    for b in 0..half * half {
        let (first, second) = (truth[0][b], truth[1][b]);
        if first.is_nan() || second.is_nan() {
            continue;
        }
        let corner = (b / half * size + b % half) * 2;
        for f in frames {
            let shown = [0, 1, size, size + 1].map(|o| f64::from(f[corner + o]));
            let shown = shown.iter().sum::<f64>() / 4.0;
            square += (shown - first) * (shown - second);
            total += 0.5 * (first + second);
            count += 1;
        }
    }
    let count = count as f64;
    ((square / count).max(0.0).sqrt() / (total / count)) as f32
}

/// A still view's reflections and indirect diffuse (`flicker`), and the
/// reflections' `error`.
fn burst(roughness: f32, temporal: bool) -> Option<([(f32, f32); 2], f32)> {
    let mut room = Room::new(roughness, true, temporal)?;
    room.hold(0.0, WARM);
    let truth = [room.traced(TRUTH), room.traced(TRUTH)];
    // The histories forget those rays.
    room.hold(0.0, BURST);
    let (mut reflections, mut diffuse) = (Vec::new(), Vec::new());
    while reflections.len() < BURST {
        room.hold(0.0, 1);
        reflections.push(room.reflections());
        diffuse.push(room.diffuse());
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
    let error = error(&reflections, &truth);
    eprintln!("ERROR roughness {roughness}: reflections {error:.4}");
    Some((measured, error))
}

/// The frames of a camera move.
const MOVE: usize = 32;
/// How often the move is repeated (the rays differ each time).
const MOVES: usize = 6;

/// The reflections at the end of a camera move against the still view they
/// become there, as a share of that view's mean: how far a moving frame is
/// from the right one (`error`), and how much of it differs from move to move
/// (`shimmer`: each pixel's deviation over the moves).
fn moving(roughness: f32, screen_hits: bool, turn: f32) -> Option<(f32, f32)> {
    let mut room = Room::new(roughness, screen_hits, false)?;
    room.hold(0.0, WARM);
    let end = MOVE as f32 * turn;
    let moved: Vec<Vec<f32>> = (0..MOVES)
        .map(|_| {
            room.hold(0.0, 200);
            for frame in 1..=MOVE {
                room.hold(frame as f32 * turn, 1);
            }
            room.reflections()
        })
        .collect();
    room.hold(end, 300);
    let mut still = vec![0.0f32; moved[0].len()];
    for _ in 0..BURST {
        room.hold(end, 1);
        for (s, v) in still.iter_mut().zip(room.reflections()) {
            *s += v / BURST as f32;
        }
    }
    let mean = still.iter().sum::<f32>() / still.len() as f32;
    let error = moved
        .iter()
        .map(|f| {
            f.iter()
                .zip(&still)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
        })
        .sum::<f32>()
        / (MOVES * still.len()) as f32
        / mean;
    let (shimmer, level) = flicker(&moved);
    // How much darker or brighter a moving frame is than the still one.
    let bias = level / mean - 1.0;
    eprintln!(
        "MOVING roughness {roughness} turn {turn} screen hits {screen_hits}: error {error:.4}, shimmer {shimmer:.4}, bias {bias:+.4} (still mean {mean:.4})"
    );
    Some((error, shimmer))
}

/// The reflections of a small bright lamp while the view turns stay close to
/// the still ones, at `roughness`.
fn turning(roughness: f32) {
    // No turn: the measure's floor. 0.3 degrees a frame moves the image by
    // under a pixel.
    for turn in [0.0, 0.3] {
        let Some((error, _)) = moving(roughness, true, turn) else {
            return;
        };
        // 0.22 measured at roughness 0.1 turning, 0.19 at 0.3 (0.06 and 0.09
        // in a still view).
        assert!(
            error < 0.35,
            "roughness {roughness}, {turn} degrees a frame: moving reflections are {error} of their mean from still ones"
        );
    }
}

#[test]
fn moving_smooth_reflections_of_a_small_bright_lamp_stay_close_to_still_ones() {
    turning(0.1);
}

#[test]
fn moving_glossy_reflections_of_a_small_bright_lamp_stay_close_to_still_ones() {
    turning(0.3);
}

/// The blur is what the bounds trade: at roughness 0.3 a history blurred by
/// its lobe again every frame moves by 0.052 of the mean and is 0.88 of it from
/// the right image; blurred by its lobe once, 0.08 and 0.26. A simulation of
/// this room (the same samples, reuse and filter against the exact lobe
/// integral) gives the same, and nothing gained by any other width. At 0.1 the
/// lobe is within a pixel and unblurred: the distance is the reuse's, whose
/// samples come from up to three pixels away.
#[test]
fn still_reflections_of_a_small_bright_lamp_stay_still() {
    for (roughness, furthest) in [(0.1, 1.8), (0.3, 0.4)] {
        let Some(([reflections, _], error)) = burst(roughness, false) else {
            return;
        };
        // 0.05 and 0.08 measured; 0.16 and more with the history clamped
        // where it stands still.
        assert!(
            reflections.0 < 0.1,
            "roughness {roughness}: reflections move {} of their mean a frame",
            reflections.0
        );
        assert!(
            error < furthest,
            "roughness {roughness}: reflections are {error} of their mean from the rays' own"
        );
    }
}

/// The same view under temporal anti-aliasing: the camera's jitter neither
/// blurs what the histories hold nor stirs it. Measured 0.24 of the mean from
/// the rays' own light, moving by 0.075 of it a frame (0.26 and 0.078 without
/// jitter); read where the jitter had left the surface, each frame resampling
/// it, the history was 0.38 from it and moved as much.
#[test]
fn still_reflections_stay_close_under_the_camera_s_jitter() {
    let Some(([reflections, _], error)) = burst(0.3, true) else {
        return;
    };
    assert!(
        reflections.0 < 0.1,
        "reflections move {} of their mean a frame",
        reflections.0
    );
    assert!(
        error < 0.3,
        "reflections are {error} of their mean from the rays' own"
    );
}
