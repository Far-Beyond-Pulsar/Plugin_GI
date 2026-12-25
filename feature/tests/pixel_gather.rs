//! The pixels' gather (`helio_pass_gi::gather`) in a mesh scene's default
//! graph, traced by the meshes' tracer (ray queries): a glowing closed box
//! whose irradiance is known everywhere, the reservoirs against one plain
//! ray a pixel, the confidence a light switched off leaves, and the near
//! field's reach. Every wait is on a signal (the image settling, a
//! confidence dropping) under a wall-clock guard, never a count of frames.

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::Vec3;
use helio::{
    required_experimental_features, required_wgpu_features, required_wgpu_limits, Camera,
    RendererBuilder, RendererConfig,
};
use helio_frame_api::denoise::TraceBlock;
use helio_light_api::{DirectQuality, DirectSettings};
use helio_mesh_host::ray_tracing::SceneDbRayTracing;
use helio_pass_gi::{GiQuality, GiSettings};

mod mesh_scene;
use mesh_scene::{
    adapter, furnace, indirect, read, read_texture, room, room_light, scene_db, spawn_box,
    spawn_glowing_box,
};

const SIZE: u32 = 64;
/// How long any wait may take.
const GUARD: Duration = Duration::from_secs(240);

struct Run {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    scene: pulsar_scenedb::SceneDb,
    renderer: helio::Renderer,
    rays: SceneDbRayTracing,
    target: wgpu::TextureView,
    camera: Camera,
    /// Where the camera is on a frame, for a test whose camera moves.
    motion: Option<fn(u64) -> Camera>,
    frames: u64,
    /// The gather's signal (none with the probes alone).
    signal: Option<helio_frame_api::denoise::Signal>,
}

impl Run {
    /// A renderer of `scene` (built by `fill`) with GI at `quality`, or
    /// none without ray queries.
    fn new(
        quality: GiQuality,
        reuse: bool,
        camera: Camera,
        fill: impl FnOnce(&mut pulsar_scenedb::World),
    ) -> Option<Self> {
        Self::with_direct(quality, reuse, DirectSettings::default(), camera, fill)
    }

    /// [`Self::new`] with the direct pass as `direct` asks.
    fn with_direct(
        quality: GiQuality,
        reuse: bool,
        direct: DirectSettings,
        camera: Camera,
        fill: impl FnOnce(&mut pulsar_scenedb::World),
    ) -> Option<Self> {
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
                quality,
                pixel_reuse: reuse,
                ..Default::default()
            })
            .with_feature(direct);
        let renderer =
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
        let rays = SceneDbRayTracing::partial(device.clone(), queue.clone());
        Some(Self {
            signal: GiSettings {
                quality,
                pixel_reuse: reuse,
                ..Default::default()
            }
            .config()
            .pixels
            .map(|pixels| pixels.signal()),
            device,
            queue,
            scene,
            renderer,
            rays,
            target,
            camera,
            motion: None,
            frames: 0,
        })
    }

    fn frame(&mut self) {
        if let Some(motion) = self.motion {
            self.camera = motion(self.frames);
        }
        self.scene.world.flush_gpu_mirror(&self.queue);
        self.rays.prepare(&self.scene.world).unwrap();
        self.rays.publish(&mut self.renderer);
        self.renderer.render(&self.camera, &self.target).unwrap();
        self.frames += 1;
    }

    /// The frame's indirect diffuse, a pixel each (none while the renderer
    /// still compiles its graph's pipelines and shows its status screen).
    fn indirect(&self) -> Option<Vec<[f32; 4]>> {
        let irradiance = self.renderer.buffer_of(helio_pass_gi::GI_IRRADIANCE)?;
        let words = read(&self.device, &self.queue, irradiance);
        // The first half: the fronts.
        Some(indirect(&words[..words.len() / 2]))
    }

    /// The mean radiance of the filtered reflections.
    fn reflections(&self) -> Option<Vec3> {
        let probe = self
            .renderer
            .offered(helio_pass_denoise::radiance_probe("gi_reflections"))?;
        let texels = read_texture(&self.device, &self.queue, &probe.textures()?[0]);
        let sum = texels
            .chunks(4)
            .map(|t| Vec3::new(t[0], t[1], t[2]))
            .sum::<Vec3>();
        Some(sum / (texels.len() / 4) as f32)
    }

    fn near_field(&self) -> Option<Vec<f32>> {
        let near = self.renderer.view_of(helio_pass_gi::gather::near_field())?;
        Some(read_texture(&self.device, &self.queue, near.texture()))
    }

    fn signal(&self) -> Option<[Vec<f32>; 2]> {
        let signal = self.signal?;
        let a = self.renderer.view_of(signal.input(0))?;
        let b = self.renderer.view_of(signal.input(1))?;
        Some([
            read_texture(&self.device, &self.queue, a.texture()),
            read_texture(&self.device, &self.queue, b.texture()),
        ])
    }

    /// The gather's own signal (its luminance, before the denoiser) a
    /// traced texel, averaged over `frames` frames.
    fn signal_mean(&mut self, frames: usize) -> Vec<f32> {
        let mut sum: Vec<f32> = Vec::new();
        for _ in 0..frames {
            self.frame();
            let [s0, _] = self.signal().unwrap();
            sum.resize(s0.len() / 4, 0.0);
            for (s, t) in sum.iter_mut().zip(s0.chunks(4)) {
                *s += t[0] / frames as f32;
            }
        }
        sum
    }

    /// Renders until `ready` holds, under the guard.
    fn until<T>(&mut self, what: &str, mut ready: impl FnMut(&mut Self) -> Option<T>) -> T {
        let start = Instant::now();
        loop {
            assert!(start.elapsed() < GUARD, "{what}: not within {GUARD:?}");
            self.frame();
            if let Some(value) = ready(self) {
                return value;
            }
        }
    }

    /// Renders until the mean luminance of the indirect diffuse moves by
    /// less than 0.5% over 16 frames (the cache and the gather settled).
    fn settle(&mut self, what: &str) -> f32 {
        let start = Instant::now();
        let mut history: Vec<f32> = Vec::new();
        loop {
            assert!(
                start.elapsed() < GUARD,
                "{what}: did not settle ({history:?})"
            );
            self.frame();
            let Some(image) = self.indirect() else {
                continue;
            };
            let lit: Vec<f32> = image
                .iter()
                .filter(|p| p[3] > 0.0)
                .map(|p| p[0] + p[1] + p[2])
                .collect();
            let mean = lit.iter().sum::<f32>() / lit.len().max(1) as f32;
            history.push(mean);
            if history.len() > 16 {
                let last = &history[history.len() - 17..];
                let (lo, hi) = last
                    .iter()
                    .fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
                if mean > 0.0 && hi - lo <= 0.005 * mean {
                    eprintln!("{what}: settled after {} frames at {mean}", self.frames);
                    return mean;
                }
            }
        }
    }

    /// Renders until the mean luminance of the indirect diffuse over 64
    /// frames moves by less than 0.5% from the 64 before (a scene whose
    /// frames are noisy and whose cache warms slowly, one plain ray a block
    /// in a mostly dark room lit by bounces, settles on its means rather than
    /// on single frames).
    fn settle_means(&mut self, what: &str) -> f32 {
        let start = Instant::now();
        let mut history: Vec<f32> = Vec::new();
        loop {
            assert!(start.elapsed() < GUARD, "{what}: did not settle");
            self.frame();
            let Some(image) = self.indirect() else {
                continue;
            };
            let lit: Vec<f32> = image
                .iter()
                .filter(|p| p[3] > 0.0)
                .map(|p| p[0] + p[1] + p[2])
                .collect();
            history.push(lit.iter().sum::<f32>() / lit.len().max(1) as f32);
            if history.len() >= 128 {
                let n = history.len();
                let last = history[n - 64..].iter().sum::<f32>() / 64.0;
                let before = history[n - 128..n - 64].iter().sum::<f32>() / 64.0;
                if last > 0.0 && (last - before).abs() <= 0.005 * last {
                    eprintln!("{what}: settled after {} frames at {last}", self.frames);
                    return last;
                }
            }
        }
    }

    /// The per-pixel mean of the indirect diffuse over `frames` frames.
    fn mean(&mut self, frames: usize) -> Vec<[f32; 4]> {
        // The internal resolution's pixels (the renderer's render scale).
        let mut sum = Vec::new();
        for _ in 0..frames {
            self.frame();
            let image = self.indirect().unwrap();
            sum.resize(image.len(), [0.0f32; 4]);
            for (s, p) in sum.iter_mut().zip(image) {
                for c in 0..4 {
                    s[c] += p[c] / frames as f32;
                }
            }
        }
        sum
    }
}

fn furnace_camera() -> Camera {
    Camera::perspective_look_at(
        Vec3::new(-3.5, 1.2, 3.5),
        Vec3::new(4.0, 0.0, -4.0),
        Vec3::Y,
        1.2,
        1.0,
        0.1,
        100.0,
    )
}

/// Straight down at the floor's middle.
fn floor_camera() -> Camera {
    Camera::perspective_look_at(
        Vec3::new(0.0, 3.0, 0.0),
        Vec3::ZERO,
        Vec3::Z,
        1.0,
        1.0,
        0.1,
        100.0,
    )
}

fn room_camera() -> Camera {
    Camera::perspective_look_at(
        Vec3::new(-2.0, 1.7, 3.0),
        Vec3::new(1.0, 1.0, -1.0),
        Vec3::Y,
        1.0,
        1.0,
        0.1,
        100.0,
    )
}

/// A furnace (a closed box of albedo 1/2 glowing with radiance 1): the light
/// arriving anywhere is pi times the radiance everywhere, 1 / (1 - 1/2) = 2,
/// of which 1 comes straight from the walls and 1 has bounced. With the direct
/// pass sampling lights at the pixels, the indirect diffuse (irradiance / pi)
/// is the bounced 1 (the direct light holds the rest); with direct light in
/// closed form, or off, nothing else brings the walls' glow and it is 2. At
/// every pixel, at every quality. Checked where the near field leaves the block whole (a block
/// with an occluded pixel moves light between its pixels by the AO
/// approximation, reported).
#[test]
fn a_glowing_box_s_indirect_diffuse_is_its_radiance_at_every_quality() {
    let sampled = DirectSettings::default();
    assert_eq!(sampled.quality, DirectQuality::Resampled);
    let analytic = DirectSettings {
        quality: DirectQuality::Analytic,
        ..sampled
    };
    let off = DirectSettings {
        enabled: false,
        ..sampled
    };
    for (quality, direct, truth) in [
        (GiQuality::Probes, sampled, 1.0f32),
        (GiQuality::Pixels(TraceBlock::Sixteen), sampled, 1.0),
        (GiQuality::Pixels(TraceBlock::Four), sampled, 1.0),
        (GiQuality::Pixels(TraceBlock::One), sampled, 1.0),
        (GiQuality::Probes, analytic, 2.0),
        (GiQuality::Pixels(TraceBlock::Four), analytic, 2.0),
        (GiQuality::Pixels(TraceBlock::Four), off, 2.0),
    ] {
        let Some(mut run) = Run::with_direct(quality, true, direct, furnace_camera(), |w| {
            furnace(w, 0.5, 1.0)
        }) else {
            return;
        };
        run.settle(&format!("{quality:?} {truth}"));
        let mean = run.mean(32);
        let open: Vec<bool> = match quality {
            GiQuality::Probes => vec![true; mean.len()],
            _ => run
                .near_field()
                .unwrap()
                .chunks(4)
                .map(|v| v[0] >= 0.999)
                .collect(),
        };
        let (mut sum, mut error, mut count, mut corner, mut corners) = (0.0, 0.0, 0, 0.0, 0);
        for (p, open) in mean.iter().zip(&open) {
            if p[3] < 0.999 {
                continue;
            }
            let value = (p[0] + p[1] + p[2]) / 3.0;
            if *open {
                sum += value;
                error += (value / truth - 1.0).abs();
                count += 1;
            } else {
                corner += value;
                corners += 1;
            }
        }
        let ratio = sum / count.max(1) as f32 / truth;
        let relative = error / count.max(1) as f32;
        eprintln!(
            "{quality:?}, truth {truth}: {count} open pixels, mean / truth {ratio:.4}, mean |relative error| \
             {relative:.4}; {corners} near-field pixels at {:.4}",
            corner / corners.max(1) as f32 / truth
        );
        // Most of the image away from the box's edges (a block's footprint
        // from them at the coarsest block).
        assert!(count > mean.len() / 4, "{count} open pixels");
        // Every hit is lit from the radiance cache, whose closed box reads
        // within 10% of a radiosity solution (its own test's bound; 5-8% low
        // measured): the probes and the gather alike.
        assert!(
            (ratio - 1.0).abs() < 0.10,
            "{quality:?}, truth {truth}: {ratio}"
        );
        assert!(relative < 0.12, "{quality:?}, truth {truth}: {relative}");
    }
}

/// A box that glows with radiance 1 and reflects nothing diffusely, a pane of
/// coloured glass 5 cm over its whole floor: the floor sees the walls' glow
/// through the pane whichever way it looks, so its indirect diffuse is the
/// pane's tint, from its own rays and from reused ones alike (a neighbour's
/// sample is seen through this receiver's glass, once), and so is what it
/// reflects.
#[test]
fn a_pane_tints_what_the_floor_under_it_gathers_and_reflects() {
    let tint = Vec3::new(1.0, 0.5, 0.25);
    let direct = DirectSettings {
        enabled: false,
        ..Default::default()
    };
    for reuse in [false, true] {
        let quality = GiQuality::Pixels(TraceBlock::Four);
        let Some(mut run) = Run::with_direct(quality, reuse, direct, floor_camera(), |world| {
            mesh_scene::furnace_of(world, 0.0, 1.0, 0.2, 0.0);
            mesh_scene::spawn_pane(world, Vec3::new(0.0, 0.05, 0.0), 5.0, tint);
        }) else {
            return;
        };
        run.settle(&format!("the floor under the pane, reuse {reuse}"));
        let image = run.mean(32);
        let gathered = image
            .iter()
            .map(|p| Vec3::new(p[0], p[1], p[2]))
            .sum::<Vec3>()
            / image.len() as f32;
        let reflected = run.reflections().unwrap();
        eprintln!("reuse {reuse}: gathered {gathered}, reflected {reflected} for {tint}");
        for (what, got) in [("gathered", gathered), ("reflected", reflected)] {
            assert!(
                ((got - tint) / tint).abs().max_element() < 0.10,
                "reuse {reuse}: {what} {got} for {tint}"
            );
        }
    }
}

/// The reservoirs (temporal and spatial reuse, a visibility ray to a sample
/// another receiver took) against one plain cosine-distributed ray a pixel, both
/// accumulated over many frames at a ray a pixel, in a lit room with a
/// pillar: their means agree (the reuse's bias), tile by tile.
#[test]
fn the_reservoirs_agree_with_one_plain_ray_a_pixel() {
    let mut means = Vec::new();
    for reuse in [false, true] {
        let Some(mut run) = Run::new(
            GiQuality::Pixels(TraceBlock::One),
            reuse,
            room_camera(),
            |w| {
                room(w);
            },
        ) else {
            return;
        };
        run.settle(if reuse { "reuse" } else { "plain" });
        means.push(run.mean(128));
    }
    let tile = 8usize;
    let width = (means[0].len() as f64).sqrt() as usize;
    let side = width / tile;
    let mut worst = 0.0f32;
    let (mut a_all, mut b_all) = (0.0, 0.0);
    for ty in 0..side {
        for tx in 0..side {
            let (mut a, mut b) = (0.0, 0.0);
            for y in 0..tile {
                for x in 0..tile {
                    let i = (ty * tile + y) * width + tx * tile + x;
                    a += means[0][i][0] + means[0][i][1] + means[0][i][2];
                    b += means[1][i][0] + means[1][i][1] + means[1][i][2];
                }
            }
            a_all += a;
            b_all += b;
            if a > 1e-3 {
                worst = worst.max((b / a - 1.0).abs());
            }
        }
    }
    let ratio = b_all / a_all;
    eprintln!("reuse / plain: whole image {ratio:.4}, worst 8x8 tile {worst:.4}");
    assert!((ratio - 1.0).abs() < 0.05, "{ratio}");
    assert!(worst < 0.15, "{worst}");
}

/// Reuse across an occluder: a room halved by a wall to half its height, a
/// glowing panel on one side, the camera above the wall seeing the floor on
/// both sides of it. The floor's pixels on the far side neighbour pixels
/// that see the panel, on the same plane: reuse without visibility would
/// hand them samples of the panel. With reuse they take no more light than
/// one plain ray a pixel gives them (what reaches them over the wall, off
/// the ceiling), and the near side the same as it does.
#[test]
fn reuse_does_not_carry_light_through_an_occluder() {
    occluded_reuse(None);
}

/// The same with the camera swaying across the wall (a quarter of a metre
/// each way, about two pixels, around a place that puts the wall inside a
/// block rather than on a block's edge): every frame's history is
/// reprojected, and a block of the previous frame whose traced pixel lay
/// across the wall's foot is on the same plane within a block's reach. The temporal
/// stage rejects it (the depth buffer shows the wall between the two
/// receivers), as the history's reprojection rejects a depth break; with
/// that rejection off, the far side takes the near side's samples.
#[test]
fn a_moving_camera_carries_no_history_across_an_occluder() {
    occluded_reuse(Some(|frame| {
        occluded_camera(-0.25 + 0.25 * (frame as f32 * 0.3).sin())
    }));
}

fn occluded_camera(x: f32) -> Camera {
    Camera::perspective_look_at(
        Vec3::new(x, 4.5, 4.0),
        Vec3::new(x, 0.0, -1.5),
        Vec3::Y,
        1.2,
        1.0,
        0.1,
        100.0,
    )
}

fn occluded_reuse(motion: Option<fn(u64) -> Camera>) {
    let mut means = Vec::new();
    let mut signals = Vec::new();
    for reuse in [false, true] {
        let Some(mut run) = Run::new(
            GiQuality::Pixels(TraceBlock::Four),
            reuse,
            occluded_camera(0.0),
            |w| {
                let dark = [0.05; 3];
                for (centre, half, colour) in [
                    (
                        Vec3::new(0.0, -0.25, 0.0),
                        Vec3::new(5.0, 0.25, 5.0),
                        [0.7; 3],
                    ),
                    (Vec3::new(0.0, 5.25, 0.0), Vec3::new(5.0, 0.25, 5.0), dark),
                    (Vec3::new(-5.25, 2.5, 0.0), Vec3::new(0.25, 2.5, 5.0), dark),
                    (Vec3::new(5.25, 2.5, 0.0), Vec3::new(0.25, 2.5, 5.0), dark),
                    (Vec3::new(0.0, 2.5, -5.25), Vec3::new(5.0, 2.5, 0.25), dark),
                    (Vec3::new(0.0, 2.5, 5.25), Vec3::new(5.0, 2.5, 0.25), dark),
                    // The occluder: the wall at x = 0, half the room's height.
                    (
                        Vec3::new(0.0, 1.25, 0.0),
                        Vec3::new(0.05, 1.25, 5.0),
                        [0.7; 3],
                    ),
                ] {
                    spawn_box(w, centre, half, colour);
                }
                // A glowing panel low on the far wall of one side: below the
                // occluder's top seen from the other side's floor, and wide
                // (a small emitter's few hits a frame keep the image from
                // settling).
                spawn_glowing_box(
                    w,
                    Vec3::new(-4.9, 1.25, -1.0),
                    Vec3::new(0.05, 1.0, 3.0),
                    [0.5; 3],
                    5.0,
                );
            },
        ) else {
            return;
        };
        run.motion = motion;
        run.settle_means(if reuse { "reuse" } else { "plain" });
        means.push(run.mean(512));
        signals.push(run.signal_mean(512));
    }
    // Which side a pixel is on, from the plain rays' image: the far side is
    // the pixels the plain rays leave under a twentieth of the lit floor's
    // level that have a lit pixel within three blocks along their row (the
    // spatial reuse's reach: where a reservoir from across the wall would
    // land), the near side's those over half of it.
    let luminance = |p: &[f32; 4]| p[0] + p[1] + p[2];
    let mut levels: Vec<f32> = means[0].iter().map(luminance).collect();
    levels.sort_by(f32::total_cmp);
    let lit_level = levels[levels.len() * 3 / 4..].iter().sum::<f32>()
        / (levels.len() - levels.len() * 3 / 4) as f32;
    let width = (means[0].len() as f64).sqrt() as usize;
    let classify = |i: usize, dark: bool| -> bool {
        let l = luminance(&means[0][i]);
        if !dark {
            return l > 0.5 * lit_level;
        }
        let (x, y) = (i % width, i / width);
        l < 0.05 * lit_level
            && (x.saturating_sub(12)..(x + 13).min(width))
                .any(|k| luminance(&means[0][y * width + k]) > 0.5 * lit_level)
    };
    let band = |dark: bool| -> [f32; 2] {
        let mut sums = [0.0f32; 2];
        for (i, plain) in means[0].iter().enumerate() {
            let l = luminance(plain);
            let take = classify(i, dark);
            if take {
                sums[0] += l;
                sums[1] += luminance(&means[1][i]);
            }
        }
        sums
    };

    let [dark_plain, dark_reuse] = band(true);
    let [lit_plain, lit_reuse] = band(false);
    // The gather's own signal (before the denoiser) on the same sides: a
    // traced texel by its block's middle pixel.
    let texels = (signals[0].len() as f64).sqrt() as usize;
    let side = width / texels;
    let raw = |dark: bool| -> [f32; 2] {
        let mut sums = [0.0f32; 2];
        for (t, (plain, reused)) in signals[0].iter().zip(&signals[1]).enumerate() {
            let (tx, ty) = (t % texels, t / texels);
            if classify((ty * side + side / 2) * width + tx * side + side / 2, dark) {
                sums[0] += plain;
                sums[1] += reused;
            }
        }
        sums
    };
    // The denoiser's output against its input over the whole image: the
    // resolved indirect diffuse (irradiance / pi, summed over rgb) against
    // the signal's luminance (irradiance), 3 / pi for grey light where the
    // denoiser keeps the mean.
    let whole = |k: usize| -> f32 {
        let out = means[k].iter().map(luminance).sum::<f32>() / means[k].len() as f32;
        let input = signals[k].iter().sum::<f32>() / signals[k].len() as f32;
        out / input * std::f32::consts::PI / 3.0
    };
    let (whole_plain, whole_reuse) = (whole(0), whole(1));
    eprintln!(
        "the denoiser's output over its input (1: the mean kept): plain {whole_plain:.4}, reuse {whole_reuse:.4}"
    );
    let [raw_dark_plain, raw_dark_reuse] = raw(true);
    let [raw_lit_plain, raw_lit_reuse] = raw(false);
    eprintln!(
        "dark side: plain {dark_plain:.3}, reuse {dark_reuse:.3} ({:.4}), before the denoiser ({:.4}); lit side: plain {lit_plain:.3}, reuse {lit_reuse:.3} ({:.4}), before the denoiser ({:.4})",
        dark_reuse / dark_plain,
        raw_dark_reuse / raw_dark_plain,
        lit_reuse / lit_plain,
        raw_lit_reuse / raw_lit_plain,
    );
    // Reuse carries none of the near side's light to the far side and
    // leaves the near side's light as the plain rays find it, in the
    // gather's own estimate (before the denoiser). The denoiser keeps both
    // signals' means (`helio-pass-denoise`: no weight depends on the light
    // it filters): its output over its input within 3% for the plain rays
    // (one a block, the noisier) and the resampled signal alike, where a
    // variance-weighted denoiser kept 0.77-0.85 of the plain rays' and so
    // set the two apart after it.
    assert!(
        raw_dark_reuse < 1.15 * raw_dark_plain,
        "before the denoiser {raw_dark_reuse} {raw_dark_plain}"
    );
    assert!(
        (raw_lit_reuse / raw_lit_plain - 1.0).abs() < 0.05,
        "{raw_lit_reuse} {raw_lit_plain}"
    );
    for (what, ratio) in [("plain", whole_plain), ("reuse", whole_reuse)] {
        assert!(
            (ratio - 1.0).abs() < 0.03,
            "the denoiser's output over its input, {what}: {ratio}"
        );
    }
}

/// Reuse among receivers that do not see the same light: a floor in the
/// dapple of a grille of bars before a glowing panel, so that a pixel's
/// neighbours, on its plane and with nothing between them, miss the part of
/// the panel its own sample found. A neighbour's sample the pixel does not
/// see is worth nothing, and its own sample takes back the share the
/// neighbours could not have found: the floor is as light as one plain ray a
/// pixel finds it. (Discarding the hidden samples alone left it at 0.97, and
/// Sponza's vaults, lit past an arch's edge, at 0.76.)
#[test]
fn reuse_keeps_the_light_only_some_neighbours_see() {
    let camera = Camera::perspective_look_at(
        Vec3::new(1.0, 4.5, 1.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::Y,
        1.2,
        1.0,
        0.1,
        100.0,
    );
    let mut means = Vec::new();
    for reuse in [false, true] {
        let Some(mut run) = Run::new(
            GiQuality::Pixels(TraceBlock::Four),
            reuse,
            camera.clone(),
            |w| {
                let dark = [0.05; 3];
                spawn_box(
                    w,
                    Vec3::new(0.0, -0.25, 0.0),
                    Vec3::new(5.0, 0.25, 5.0),
                    [0.7; 3],
                );
                for bar in 0..12 {
                    spawn_box(
                        w,
                        Vec3::new(-2.0, 1.5, -4.4 + 0.8 * bar as f32),
                        Vec3::new(0.05, 1.5, 0.25),
                        dark,
                    );
                }
                spawn_glowing_box(
                    w,
                    Vec3::new(-4.9, 1.0, 0.0),
                    Vec3::new(0.05, 0.75, 0.5),
                    [0.5; 3],
                    20.0,
                );
            },
        ) else {
            return;
        };
        run.settle_means(if reuse { "reuse" } else { "plain" });
        means.push(run.signal_mean(1024));
    }
    let [plain, reused] = [0, 1].map(|k: usize| means[k].iter().sum::<f32>());
    let ratio = reused / plain;
    eprintln!("the dappled floor, reuse / plain: {ratio:.4}");
    assert!((ratio - 1.0).abs() < 0.02, "{ratio}");
}

/// A light switched off: the re-traced samples find their light gone and
/// the confidence the denoiser is given drops, so the indirect diffuse
/// follows the cache rather than the denoiser's history, and the cache
/// notices in cells whose light is noisy too: the room is dark within
/// `DARK` frames (121 measured; 631 while a noisy cell could only forget).
#[test]
fn a_light_switched_off_lowers_the_confidence() {
    const DARK: u64 = 240;
    let mut light = None;
    let Some(mut run) = Run::new(
        GiQuality::Pixels(TraceBlock::Four),
        true,
        room_camera(),
        |w| {
            light = Some(room(w));
        },
    ) else {
        return;
    };
    let lit = run.settle("lit");
    let light = light.unwrap();
    run.scene.world.insert(light, room_light(0.0));
    let start = Instant::now();
    let switched = run.frames;
    let mut dropped = None;
    loop {
        assert!(start.elapsed() < GUARD, "no confidence dropped");
        run.frame();
        let Some([s0, s1]) = run.signal() else {
            continue;
        };
        let low = s0
            .chunks(4)
            .zip(s1.chunks(4))
            .filter(|(a, b)| a[3] < 60000.0 && b[3] < 0.5)
            .count();
        if low > 0 && dropped.is_none() {
            dropped = Some(run.frames - switched);
        }
        let Some(image) = run.indirect() else {
            continue;
        };
        let mean = image
            .iter()
            .filter(|p| p[3] > 0.0)
            .map(|p| p[0] + p[1] + p[2])
            .sum::<f32>()
            / image.iter().filter(|p| p[3] > 0.0).count().max(1) as f32;
        let frames = run.frames - switched;
        assert!(
            frames <= DARK || mean < 0.1 * lit,
            "{:.3} of the light left after {frames} frames",
            mean / lit
        );
        if let Some(dropped) = dropped.filter(|_| mean < 0.1 * lit) {
            eprintln!(
                "confidence below 1/2 {dropped} frames after the switch; the indirect diffuse under 10% of its light after {}",
                run.frames - switched
            );
            return;
        }
    }
}

/// A field of blocks 12 cm wide at hashed heights (a clutter of unlike
/// surfaces at every traced block, as a canopy's leaves are: the denoiser's
/// surface stops find few neighbours on a pixel's own surface) in the lit
/// room.
fn clutter(w: &mut pulsar_scenedb::World) {
    room(w);
    let side = 0.12;
    for i in 0..16u32 {
        for j in 0..16u32 {
            let hash = (i.wrapping_mul(73_856_093) ^ j.wrapping_mul(19_349_663))
                .wrapping_mul(2_654_435_761);
            let height = 0.05 + 0.35 * (hash >> 8) as f32 / 16_777_216.0;
            spawn_box(
                w,
                Vec3::new(
                    (i as f32 - 7.5) * side,
                    0.5 * height,
                    (j as f32 - 7.5) * side,
                ),
                Vec3::new(0.5 * side, 0.5 * height, 0.5 * side),
                [0.6, 0.6, 0.5],
            );
        }
    }
}

/// A pixel whose estimate rests on few samples leans on the probes, a
/// settled one shows its own (`denoise_irradiance_with_prior`, the samples'
/// worth the denoiser reports). The gather settled on the lit room, then
/// the camera cut to look down on the clutter: on the frames after the cut
/// its pixels hold no history and few neighbours on their own surface. Shown
/// in full, their few samples change by a sample's spread from one frame to
/// the next; leaning on the probes (a low-variance estimate, worth the
/// deficit below a settled estimate's sixteen samples) they change by a
/// share of it that grows with their samples, as a settled pixel's running
/// mean does by a share of a new sample. Measured: how much the indirect
/// diffuse changes from frame to frame (the mean relative difference of
/// consecutive frames) over the eight frames after the cut, against the
/// same over eight settled frames (a full history a pixel, where the prior
/// weighs nothing).
#[test]
fn a_short_history_leans_on_the_probes_and_a_settled_one_shows_its_own() {
    let cut = Camera::perspective_look_at(
        Vec3::new(0.2, 1.6, 1.2),
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::Y,
        1.0,
        1.0,
        0.1,
        100.0,
    );
    let Some(mut run) = Run::new(
        GiQuality::Pixels(TraceBlock::Sixteen),
        true,
        room_camera(),
        clutter,
    ) else {
        return;
    };
    run.settle("before the cut");
    run.camera = cut;
    // The mean relative difference over the pixels both images light.
    let apart = |a: &[[f32; 4]], b: &[[f32; 4]]| -> f32 {
        let (mut difference, mut total) = (0.0, 0.0);
        for (p, q) in a.iter().zip(b) {
            if p[3] < 0.999 || q[3] < 0.999 {
                continue;
            }
            let (p, q) = (p[0] + p[1] + p[2], q[0] + q[1] + q[2]);
            difference += (p - q).abs();
            total += q;
        }
        difference / total.max(1e-12)
    };
    let changes = |run: &mut Run| -> f32 {
        let mut images = Vec::new();
        for _ in 0..9 {
            run.frame();
            images.push(run.indirect().unwrap());
        }
        images.windows(2).map(|w| apart(&w[1], &w[0])).sum::<f32>() / 8.0
    };
    let young = changes(&mut run);
    run.settle_means("after the cut");
    // A full history at every pixel: at a sixteenth a pixel's own samples
    // add about a sixteenth of one a frame, the history holds 32.
    for _ in 0..640 {
        run.frame();
    }
    let settled = changes(&mut run);
    eprintln!(
        "frame-to-frame change: the eight frames after the cut {young:.4}, settled {settled:.4} ({:.2} times)",
        young / settled
    );
    // Measured: 3.7 times the settled frames' leaning on the probes, 8.5
    // with the few samples shown in full (the prior switched off); the
    // bound lies halfway between.
    assert!(settled > 0.0, "settled frames identical: nothing measured");
    assert!(
        young < 6.0 * settled,
        "the frames after the cut change {young}, settled {settled}"
    );
}

/// The near field reaches a block's footprint and no farther: the share of
/// pixels it darkens shrinks with the block, and traced at every pixel it
/// vanishes (nothing to move light between). It never changes a block's
/// mean: its factors average 1 over each block's pixels.
#[test]
fn the_near_field_shrinks_with_the_block() {
    let mut shares = Vec::new();
    for block in [TraceBlock::Sixteen, TraceBlock::Four, TraceBlock::One] {
        let Some(mut run) = Run::new(GiQuality::Pixels(block), true, room_camera(), |w| {
            room(w);
        }) else {
            return;
        };
        // Once the room is drawn: its geometry binds over several frames
        // (the asset pump's budget) and the frames before show nothing lit.
        let near = run.until("the near field", |run| {
            let drawn = run.indirect()?.iter().any(|p| p[3] > 0.0);
            if drawn {
                run.near_field()
            } else {
                None
            }
        });
        let width = (near.len() as f64 / 4.0).sqrt() as usize;
        let side = block.side() as usize;
        let mut worst = 0.0f32;
        for by in 0..width / side {
            for bx in 0..width / side {
                let (mut sum, mut count) = (0.0f32, 0.0f32);
                for y in 0..side {
                    for x in 0..side {
                        let i = ((by * side + y) * width + bx * side + x) * 4;
                        // The sky's pixels hold 1, as the block's mean.
                        sum += near[i + 1];
                        count += 1.0;
                    }
                }
                if count > 0.0 {
                    worst = worst.max((sum / count - 1.0).abs());
                }
            }
        }
        // Half floats: 2^-10 relative.
        assert!(
            worst < 4e-3,
            "{block:?}: a block's factors average 1 + {worst}"
        );
        let shaded = near.chunks(4).filter(|v| v[1] < 0.999).count();
        let share = shaded as f32 / (near.len() / 4) as f32;
        let least = near.chunks(4).map(|v| v[1]).fold(1.0f32, f32::min);
        eprintln!("{block:?}: {share:.4} of pixels darkened, least {least:.3}");
        shares.push(share);
    }
    assert!(shares[0] > shares[1] && shares[1] > shares[2], "{shares:?}");
    assert!(shares[2] < 0.05, "{shares:?}");
}
