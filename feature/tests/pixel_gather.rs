//! The pixels' gather (`helio_pass_gi::gather`) in a mesh scene's default
//! graph, traced by the meshes' tracer (ray queries): a glowing closed box
//! whose irradiance is known everywhere, a lamp close under a ceiling (what
//! its rays find) against the integral, a screen in that light's way, the
//! confidence a light switched off leaves, and the near field's reach. Every
//! wait is on a signal (the image settling, a confidence dropping) under a
//! wall-clock guard, never a count of frames.

use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::Vec3;
use helio::{
    required_experimental_features, required_wgpu_features, required_wgpu_limits, Camera,
    RendererBuilder, RendererConfig,
};
use helio_frame_api::denoise::TraceBlock;
use helio_frame_api::lighting::AmbientLight;
use helio_light_api::{DirectQuality, DirectSettings};
use helio_mesh_host::ray_tracing::SceneDbRayTracing;
use helio_pass_gi::{GiQuality, GiSettings};

mod mesh_scene;
use mesh_scene::{
    adapter, furnace, indirect, read, read_texture, room, room_light, scene_db, spawn_box,
    wait_for_pipelines, FRAME,
};

const SIZE: u32 = 64;
/// How long any wait may take.
const GUARD: Duration = Duration::from_secs(240);

/// The settings of the sampled method, which is not the default.
fn resampled_settings() -> DirectSettings {
    DirectSettings {
        quality: helio_light_api::DirectQuality::Resampled,
        ..Default::default()
    }
}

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
        camera: Camera,
        fill: impl FnOnce(&mut pulsar_scenedb::World),
    ) -> Option<Self> {
        Self::with_direct(quality, resampled_settings(), camera, fill)
    }

    /// [`Self::new`] with the direct pass as `direct` asks.
    fn with_direct(
        quality: GiQuality,
        direct: DirectSettings,
        camera: Camera,
        fill: impl FnOnce(&mut pulsar_scenedb::World),
    ) -> Option<Self> {
        Self::under_sky(quality, direct, AmbientLight::default(), camera, fill)
    }

    /// [`Self::with_direct`] under a flat sky of the light `sky`.
    fn under_sky(
        quality: GiQuality,
        direct: DirectSettings,
        sky: AmbientLight,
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
                ..Default::default()
            })
            .with_feature(direct)
            .with_feature(sky);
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
            signal: GiSettings {
                quality,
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
        wait_for_pipelines(GUARD);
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

    /// The mean over the box's probes of the light from all round they hold
    /// (a radiance): what has bounced, and the glow they keep apart.
    fn probes_mean(&self) -> (f32, f32) {
        let words = self
            .renderer
            .buffer_of(helio_gi_api::GI_PROBES)
            .expect("the probes");
        let words = read(&self.device, &self.queue, words);
        let eye = self.camera.eye;
        let clipmap = helio_gi_api::Clipmap::around(eye, helio_gi_api::DEFAULT_FINEST_SPACING);
        let (mut bounced, mut glow, mut probes) = (0.0, 0.0, 0);
        for index in 0..helio_gi_api::PROBES {
            let at = clipmap.position(index);
            let record = &words[(index * helio_gi_api::PROBE_WORDS) as usize..];
            // Active, updated, and a probe's place inside the walls.
            let inside = at.abs().max_element() < 4.5 && at.y > 0.4;
            if !inside || record[6] & 1 == 0 || record[6] >> 8 == 0 {
                continue;
            }
            // The green of the first harmonic.
            let mean = |at: usize| mesh_scene::half((record[at] >> 16) as u16) * 0.282095;
            bounced += mean(0);
            glow += mean(helio_gi_api::GLOW_WORD as usize);
            probes += 1;
        }
        assert!(probes > 100, "{probes} probes in the box");
        (bounced / probes as f32, glow / probes as f32)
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

    /// Renders until some ray brings light, and gives the traced texels. (A
    /// sky's texel has a hit distance too, the farthest: it says nothing of
    /// whether the scene is drawn.)
    fn until_lit(&mut self) -> usize {
        self.until("light in the signal", |run| {
            let [s0, _] = run.signal()?;
            let lit = s0.chunks(4).any(|t| t[0] > 0.0);
            lit.then_some(s0.len() / 4)
        })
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
    /// on single frames). Less than `least` counts as that much: light that is to
    /// be none has no level of its own to settle on.
    fn settle_means(&mut self, what: &str, least: f32) -> f32 {
        let start = Instant::now();
        let mut history: Vec<f32> = Vec::new();
        loop {
            assert!(
                start.elapsed() < GUARD,
                "{what}: did not settle ({:?})",
                &history[history.len().saturating_sub(8)..]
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
            history.push(lit.iter().sum::<f32>() / lit.len().max(1) as f32);
            if history.len() >= 128 {
                let n = history.len();
                let last = history[n - 64..].iter().sum::<f32>() / 64.0;
                let before = history[n - 128..n - 64].iter().sum::<f32>() / 64.0;
                let within = 0.005 * last.max(least);
                if within > 0.0 && (last - before).abs() <= within {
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
/// every pixel, at every quality. The probes hold the two apart, whatever the
/// direct pass does: what has no light sample of its own reads both. Checked where the near field leaves the block whole (a block
/// with an occluded pixel moves light between its pixels by the AO
/// approximation, reported).
#[test]
fn a_glowing_box_s_indirect_diffuse_is_its_radiance_at_every_quality() {
    let sampled = resampled_settings();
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
        let Some(mut run) =
            Run::with_direct(quality, direct, furnace_camera(), |w| furnace(w, 0.5, 1.0))
        else {
            return;
        };
        run.settle(&format!("{quality:?} {truth}"));
        let (bounced, glow) = run.probes_mean();
        eprintln!("the probes: {bounced:.4} bounced, {glow:.4} glow");
        // (The bounced part within the radiance cache's 10%, below.)
        assert!((bounced - 1.0).abs() < 0.10, "the probes' light: {bounced}");
        assert!((glow - 1.0).abs() < 0.02, "the probes' glow: {glow}");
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
/// pane's tint, and so is what it reflects.
#[test]
fn a_pane_tints_what_the_floor_under_it_gathers_and_reflects() {
    let tint = Vec3::new(1.0, 0.5, 0.25);
    let direct = DirectSettings {
        enabled: false,
        ..Default::default()
    };
    let quality = GiQuality::Pixels(TraceBlock::Four);
    let Some(mut run) = Run::with_direct(quality, direct, floor_camera(), |world| {
        mesh_scene::furnace_of(world, 0.0, 1.0, 0.2, 0.0);
        mesh_scene::spawn_pane(world, Vec3::new(0.0, 0.05, 0.0), 5.0, tint);
    }) else {
        return;
    };
    run.settle("the floor under the pane");
    let image = run.mean(32);
    let gathered = image
        .iter()
        .map(|p| Vec3::new(p[0], p[1], p[2]))
        .sum::<Vec3>()
        / image.len() as f32;
    let reflected = run.reflections().unwrap();
    eprintln!("gathered {gathered}, reflected {reflected} for {tint}");
    for (what, got) in [("gathered", gathered), ("reflected", reflected)] {
        assert!(
            ((got - tint) / tint).abs().max_element() < 0.10,
            "{what} {got} for {tint}"
        );
    }
}

/// The ceiling over a lamp: its height and its half width; and the lamp's
/// distance under it and its intensity. The ceiling is white (what its gloss
/// does not reflect its diffuse lobe does: it sends on all it gets).
const CEILING: f32 = 3.0;
const CEILING_HALF: f32 = 4.0;
const LAMP_UNDER: f32 = 0.1;
const LAMP: f32 = 10.0;
/// The screen in the light's way: its height, and the x its edge is at (it
/// goes on to +x).
const SCREEN: f32 = 1.6;
const SCREEN_EDGE: f32 = 0.2;

/// Half the width of the glowing cube that stands for a bulb, and the radiance
/// of its faces.
const BULB: f32 = 0.01;
const BULB_GLOW: f32 = 10000.0;

/// The light on the ceiling at `(x, z)` from the lamp: a point's `I cos / d^2`,
/// or a cube's, over its faces in patches a quarter of them wide.
fn on_the_ceiling(x: f32, z: f32, bulb: bool) -> f32 {
    let at = Vec3::new(x, LAMP_UNDER, z);
    if !bulb {
        return LAMP * LAMP_UNDER / at.length().powi(3);
    }
    let mut sum = 0.0;
    for face in [Vec3::X, -Vec3::X, Vec3::Y, Vec3::Z, -Vec3::Z] {
        let (u, v) = face.any_orthonormal_pair();
        for k in 0..16 {
            let (a, b) = ((k % 4) as f32 * 0.5 - 0.75, (k / 4) as f32 * 0.5 - 0.75);
            let way = at - BULB * (face + a * u + b * v);
            let d2 = way.length_squared();
            let leaves = face.dot(way).max(0.0);
            sum += BULB_GLOW * leaves * way.y / (d2 * d2) * (0.5 * BULB).powi(2);
        }
    }
    sum
}

/// The ceiling in patches round the lamp, fine enough for what it lights
/// close by: where each is and the light it gets.
fn ceiling(bulb: bool) -> Vec<(f32, f32, f32)> {
    use std::f32::consts::TAU;
    let (rings, spokes) = (256, 64);
    let mut patches = Vec::new();
    for ring in 0..rings {
        // Even in the angle at the lamp: r = h tan(angle).
        let step = (CEILING_HALF / LAMP_UNDER).atan() / rings as f32;
        let angle = (ring as f32 + 0.5) * step;
        let r = LAMP_UNDER * angle.tan();
        let area = r * LAMP_UNDER / angle.cos().powi(2) * step * TAU / spokes as f32;
        for spoke in 0..spokes {
            let round = (spoke as f32 + 0.5) / spokes as f32 * TAU;
            let (x, z) = (r * round.cos(), r * round.sin());
            patches.push((x, z, on_the_ceiling(x, z, bulb) * area));
        }
    }
    patches
}

/// What `ceiling` sends floor point `(x, 0, z)`, over pi (the indirect diffuse
/// there): a white patch's radiance is the light it gets over pi. The screen
/// hides what lies past its edge.
fn off_the_ceiling(ceiling: &[(f32, f32, f32)], x: f32, z: f32) -> f32 {
    use std::f32::consts::PI;
    ceiling
        .iter()
        .filter(|(cx, _, _)| x + (cx - x) * SCREEN / CEILING <= SCREEN_EDGE)
        .map(|(cx, cz, gets)| {
            let d2 = (cx - x).powi(2) + (cz - z).powi(2) + CEILING * CEILING;
            gets / PI * CEILING * CEILING / (d2 * d2)
        })
        .sum::<f32>()
        / PI
}

/// What a lamp lights close by, found from the lamp: a lamp 10 cm under a
/// white ceiling lights a patch of it a hand wide so brightly that it holds
/// most of the light the black floor gets, and one ray in some 500 of the
/// floor's own finds it (a bright dot a hit). The floor's indirect diffuse is
/// the integral's, over the open floor and behind a screen that hides the
/// patch from half of it, and its signal is even: one texel's, frame by
/// frame, spreads by about its mean (0.71 measured for a point's light, 0.95
/// for a glowing bulb's, whose sample on it is one more draw), where the open
/// floor's own rays alone spread it by 12.5 times. The shade behind the screen
/// holds a hundredth of the open floor's light: what is taken there for
/// bringing too much goes back in proportion to what each texel kept
/// (`guide_given`), so where a cell spans the shadow's edge the lit side takes
/// some of the shade's (0.70 and 0.81 of the integral measured, 0.3 and 0.2
/// percent of the open floor's), and never the other way.
#[test]
fn a_lamp_s_patch_lights_the_floor_as_the_integral_says_and_evenly() {
    let camera = Camera::perspective_look_at(
        Vec3::new(0.0, 1.4, 0.0),
        Vec3::ZERO,
        Vec3::Z,
        1.6,
        1.0,
        0.05,
        100.0,
    );
    for bulb in [false, true] {
        let Some(mut run) = Run::new(
            GiQuality::Pixels(TraceBlock::Four),
            camera.clone(),
            |world| {
                // Black metal reflects nothing, not even off its gloss.
                let black = |world: &mut _, centre, half| {
                    mesh_scene::spawn_surface_box(world, centre, half, [0.0; 3], 0.0, 0.8, 1.0);
                };
                let side = Vec3::new(CEILING_HALF, 0.05, CEILING_HALF);
                black(world, Vec3::new(0.0, -0.05, 0.0), side);
                // Walls, or the rays past the ceiling's edge bring the ambient
                // light of a scene without a sky.
                for (x, z) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                    black(
                        world,
                        Vec3::new(x, 0.0, z) * (CEILING_HALF + 0.05)
                            + Vec3::new(0.0, 0.5 * CEILING, 0.0),
                        Vec3::new(
                            if x == 0.0 { CEILING_HALF } else { 0.05 },
                            0.5 * CEILING + 0.1,
                            if z == 0.0 { CEILING_HALF } else { 0.05 },
                        ),
                    );
                }
                spawn_box(world, Vec3::new(0.0, CEILING + 0.05, 0.0), side, [1.0; 3]);
                black(
                    world,
                    Vec3::new(SCREEN_EDGE + 2.0, SCREEN, 0.0),
                    Vec3::new(2.0, 0.001, CEILING_HALF),
                );
                if bulb {
                    mesh_scene::spawn_surface_box(
                        world,
                        Vec3::new(0.0, CEILING - LAMP_UNDER, 0.0),
                        Vec3::splat(BULB),
                        [0.0; 3],
                        BULB_GLOW,
                        0.8,
                        1.0,
                    );
                    return;
                }
                let mut lamp = room_light(LAMP);
                lamp.position_range = [0.0, CEILING - LAMP_UNDER, 0.0, 1000.0];
                lamp.color_intensity = [1.0, 1.0, 1.0, LAMP];
                let entity = world.spawn();
                world.insert(entity, lamp);
            },
        ) else {
            return;
        };
        run.settle_means(&format!("bulb {bulb}"), 0.0);
        let ceiling = ceiling(bulb);
        // The gather's own estimate: the denoiser carries light a few texels
        // over the screen's shadow edge, which no surface marks.
        let image = run.signal_mean(256);
        let width = (image.len() as f64).sqrt() as usize;
        // The floor the camera sees: `reach` each way, x to the image's left
        // or right by its up, which the screen tells apart.
        let reach = 1.4 * (0.8f32).tan();
        let across = |x: usize| ((x as f32 + 0.5) / width as f32 * 2.0 - 1.0) * reach;
        let column =
            |k: usize| (0..width).map(|y| image[y * width + k]).sum::<f32>() / width as f32;
        let turned = column(0) < column(width - 1);
        let (mut got, mut truth) = ([0.0f32; 2], [0.0f32; 2]);
        for (i, p) in image.iter().enumerate() {
            let x = across(i % width) * if turned { -1.0 } else { 1.0 };
            let z = across(i / width);
            // The patch's own light: whole on one side of the screen's edge,
            // gone on the other, and neither in between.
            let edge = SCREEN_EDGE * CEILING / (CEILING - SCREEN);
            let side = if x < edge - 0.25 {
                0
            } else if x > edge + 0.25 {
                1
            } else {
                continue;
            };
            got[side] += p;
            truth[side] += std::f32::consts::PI * off_the_ceiling(&ceiling, x, z);
        }
        let mut frames = Vec::new();
        for _ in 0..64 {
            run.frame();
            frames.push(
                run.signal().unwrap()[0]
                    .chunks(4)
                    .map(|t| t[0])
                    .collect::<Vec<_>>(),
            );
        }
        let texels = frames[0].len();
        let mean = frames.iter().flatten().sum::<f32>() / (64 * texels) as f32;
        let spread = (0..texels)
            .map(|t| {
                let own = frames.iter().map(|f| f[t]).sum::<f32>() / 64.0;
                frames.iter().map(|f| (f[t] - own).powi(2)).sum::<f32>() / 64.0
            })
            .sum::<f32>()
            / texels as f32;
        let spread = spread.sqrt() / mean;
        eprintln!(
            "bulb {bulb}: open {:.4} of the integral, hidden {:.4} of it ({:.4} of the open's light), a texel spreads by {spread:.3} of the mean",
            got[0] / truth[0],
            got[1] / truth[1],
            got[1] / got[0],
        );
        assert!(
            (got[0] / truth[0] - 1.0).abs() < 0.05,
            "bulb {bulb}: {got:?} {truth:?}"
        );
        assert!(got[1] <= 1.15 * truth[1], "bulb {bulb}: {got:?} {truth:?}");
        assert!(spread < 1.5, "bulb {bulb}: {spread}");
    }
}

/// The sun's way up through the hole, and the light it sends (an irradiance).
const SUN_UP: Vec3 = Vec3::new(0.5, 0.75, 0.0);
const SUN: f32 = 2000.0;
/// The hole's middle on the floor and its half width.
const HOLE: Vec3 = Vec3::new(-3.0, 0.0, 0.0);
const HOLE_HALF: f32 = 0.05;

/// Where the slit of [`sunlit_room`]'s ceiling starts, each way along z.
const SLIT_FROM: f32 = 1.7;

/// A closed room of black walls and floor under a white ceiling, and the sun
/// under it: through the floor's holes, one at each of `xs` by each of `zs`
/// (rising), `half` as wide, it lights as many spots of the ceiling and nothing
/// else. `sun` is its light (an irradiance); `slit` is open to the sky, from and to
/// along x, from SLIT_FROM out along z both ways.
fn sunlit_room(
    world: &mut pulsar_scenedb::World,
    xs: &[f32],
    zs: &[f32],
    half: f32,
    sun: f32,
    slit: Option<[f32; 2]>,
) {
    let black = |world: &mut _, centre, half| {
        mesh_scene::spawn_surface_box(world, centre, half, [0.0; 3], 0.0, 0.8, 1.0);
    };
    let slab = |world: &mut _, x: [f32; 2], z: [f32; 2]| {
        let (from, to) = (Vec3::new(x[0], 0.0, z[0]), Vec3::new(x[1], 0.0, z[1]));
        let thin = Vec3::new(0.0, 0.0005, 0.0);
        black(world, 0.5 * (from + to) - thin, 0.5 * (to - from) + thin);
    };
    // What lies between holes at `at`, wall to wall.
    let between = |at: &[f32]| -> Vec<[f32; 2]> {
        let from = std::iter::once(-CEILING_HALF).chain(at.iter().map(|a| a + half));
        let to = at.iter().map(|a| a - half).chain([CEILING_HALF]);
        from.zip(to).map(|(from, to)| [from, to]).collect()
    };
    for x in between(xs) {
        slab(world, x, [-CEILING_HALF, CEILING_HALF]);
    }
    for x in xs {
        for z in between(zs) {
            slab(world, [x - half, x + half], z);
        }
    }
    for (x, z) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
        black(
            world,
            Vec3::new(x, 0.0, z) * (CEILING_HALF + 0.05) + Vec3::new(0.0, 0.5 * CEILING, 0.0),
            Vec3::new(
                if x == 0.0 { CEILING_HALF + 0.1 } else { 0.05 },
                0.5 * CEILING + 0.1,
                if z == 0.0 { CEILING_HALF + 0.1 } else { 0.05 },
            ),
        );
    }
    let [from, to] = slit.unwrap_or([CEILING_HALF; 2]);
    for ([from, to], along) in [
        ([-CEILING_HALF, from], CEILING_HALF),
        ([from, to], SLIT_FROM),
        ([to, CEILING_HALF], CEILING_HALF),
    ] {
        if to > from {
            spawn_box(
                world,
                Vec3::new(0.5 * (from + to), CEILING + 0.05, 0.0),
                Vec3::new(0.5 * (to - from), 0.05, along),
                [1.0; 3],
            );
        }
    }
    let up = SUN_UP.normalize();
    let mut light = room_light(sun);
    light.light_type = 0;
    light.color_intensity = [1.0, 1.0, 1.0, sun];
    light.direction_outer = [up.x, up.y, up.z, 0.0];
    let entity = world.spawn();
    world.insert(entity, light);
}

/// Where light comes from is learned from the rays (`gi_guide.wgsl`): the sun
/// through a hole 10 cm wide in the floor, out of view, lights a spot of the
/// white ceiling and nothing else. One ray in some thousand of the black
/// floor's own finds it, each as many times too bright. The floor's indirect
/// diffuse is the integral's, and its signal even once the floor's rays go to
/// the spot.
#[test]
fn a_sunlit_spot_lights_the_floor_as_the_integral_says_and_evenly() {
    let camera = Camera::perspective_look_at(
        Vec3::new(0.0, 1.4, 0.0),
        Vec3::ZERO,
        Vec3::Z,
        1.6,
        1.0,
        0.05,
        100.0,
    );
    let up = SUN_UP.normalize();
    let Some(mut run) = Run::new(GiQuality::Pixels(TraceBlock::One), camera, |world| {
        sunlit_room(world, &[HOLE.x], &[HOLE.z], HOLE_HALF, SUN, None);
    }) else {
        return;
    };
    // Until 32 frames' samples are even: a cell of the guide learns the spot
    // from its own rays or its neighbours'.
    let start = Instant::now();
    let mut brightest = 0.0f32;
    loop {
        assert!(start.elapsed() < GUARD, "the floor's samples stay uneven");
        let mut samples = Vec::new();
        while samples.len() < 32 * (SIZE * SIZE) as usize / 4 {
            run.frame();
            if let Some([s0, _]) = run.signal() {
                samples.extend(s0.chunks(4).map(|t| t[0]));
            }
        }
        let count = samples.len() as f32;
        let mean = samples.iter().sum::<f32>() / count;
        let spread =
            (samples.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / count).sqrt() / mean;
        let most = samples.iter().copied().fold(0.0, f32::max) / mean;
        brightest = brightest.max(most * mean);
        eprintln!(
            "sunlit spot: {} frames, a sample spreads by {spread:.3} of the mean, {most:.1} of it at most",
            run.frames
        );
        if spread < 3.0 {
            break;
        }
    }
    // What was taken from the first finds goes back over the next frames.
    run.signal_mean(224);
    // (The means of 32 frames differ by some 5%, a few finds each: this many
    // hold the mean to 1.5%.)
    let image = run.signal_mean(768);
    let width = (image.len() as f64).sqrt() as usize;
    let reach = 1.4 * (0.8f32).tan();
    let across = |x: usize| ((x as f32 + 0.5) / width as f32 * 2.0 - 1.0) * reach;
    let spot = HOLE + up * (CEILING / up.y);
    let area = (2.0 * HOLE_HALF).powi(2);
    // The image's left or right is the scene's by its up.
    let truth_of = |turned: f32| -> Vec<f32> {
        (0..image.len())
            .map(|i| {
                let at = Vec3::new(across(i % width) * turned, 0.0, across(i / width));
                let way = spot - at;
                SUN * up.y / std::f32::consts::PI * area * CEILING * CEILING
                    / way.length_squared().powi(2)
            })
            .collect()
    };
    let far =
        |truth: &Vec<f32>| -> f32 { image.iter().zip(truth).map(|(a, b)| (a - b).powi(2)).sum() };
    let truth = [1.0, -1.0]
        .map(truth_of)
        .into_iter()
        .min_by(|a, b| far(a).total_cmp(&far(b)))
        .unwrap();
    let share = image.iter().sum::<f32>() / truth.iter().sum::<f32>();
    eprintln!("sunlit spot: {share:.4} of the integral");
    assert!((share - 1.0).abs() < 0.05, "{share}");
    // From the first frame on, when every place is new to the guide (on the move
    // some are each frame), no find was a dot: one alone brings 4200 times the
    // mean, and what the guide limits 70 at most.
    let most = brightest * truth.len() as f32 / truth.iter().sum::<f32>();
    eprintln!("sunlit spot: a sample brings {most:.0} times the mean at most");
    assert!(most < 256.0, "{most}");
}

/// Many small spots, more than the guide holds places for, in a room a slit of the
/// sky lights too: one ray in some 2700 of the open floor's finds one, thousands of
/// times too bright, so most of the spots' light is taken from its finds and given
/// back. It goes where the other rays got light, so a screen's shade, which sees
/// neither the spots nor the slit beside them, has next to none of it (0.07 of the
/// open floor's measured; 0.19 where what a texel was given back counted as its own
/// light and what a frame's texels could not carry went to all alike).
#[test]
fn what_many_sunlit_spots_bring_stays_out_of_the_shade() {
    const EDGE: f32 = -0.6;
    /// How far from the shadow's edge the two sides start: the denoiser carries
    /// light that far over it.
    const PAST: f32 = 0.15;
    let camera = Camera::perspective_look_at(
        Vec3::new(0.0, 1.4, 0.0),
        Vec3::ZERO,
        Vec3::Z,
        1.6,
        1.0,
        0.05,
        100.0,
    );
    let (half, sun): (f32, f32) = (0.01, 5000.0);
    let xs = [-3.4, -3.25];
    let zs: [f32; 16] = std::array::from_fn(|k| (k as f32 - 7.5) * 0.2);
    let up = SUN_UP.normalize();
    let spots: Vec<Vec3> = xs
        .iter()
        .flat_map(|x| zs.map(|z| Vec3::new(*x, 0.0, z) + up * (CEILING / up.y)))
        .collect();
    // The spots' irradiance at the floor's `(x, z)`, and how many it sees.
    let truth = |x: f32, z: f32| -> (f32, usize) {
        let at = Vec3::new(x, 0.0, z);
        let seen = spots
            .iter()
            .filter(|spot| x + (spot.x - x) * SCREEN / CEILING <= EDGE);
        let light = seen.clone().map(|spot| {
            sun * up.y / std::f32::consts::PI * (2.0 * half).powi(2) * CEILING * CEILING
                / (*spot - at).length_squared().powi(2)
        });
        (light.sum(), seen.count())
    };
    let reach = 1.4 * (0.8f32).tan();
    // The mean of an image's light over the open floor and in the shade, over the
    // spots' light on the open floor.
    let sides = |image: &[f32]| -> [f32; 2] {
        let width = (image.len() as f64).sqrt() as usize;
        let at = |k: usize| ((k as f32 + 0.5) / width as f32 * 2.0 - 1.0) * reach;
        let (mut got, mut whole, mut texels) = ([0.0f32; 2], 0.0, [0.0f32; 2]);
        for (i, light) in image.iter().enumerate() {
            // (The camera's right is the scene's -x.)
            let (x, z) = (-at(i % width), at(i / width));
            let (due, seen) = truth(x, z);
            let clear = [-PAST, PAST].iter().all(|by| truth(x + by, z).1 == seen);
            if !clear || (seen != 0 && seen != spots.len()) {
                continue;
            }
            let side = usize::from(seen == 0);
            got[side] += light;
            texels[side] += 1.0;
            whole += due;
        }
        [0, 1].map(|side| got[side] / texels[side] / (whole / texels[0]))
    };
    let sky = AmbientLight {
        color: [1.0; 3],
        intensity: 10.0,
    };
    let (quality, direct) = (
        GiQuality::Pixels(TraceBlock::One),
        DirectSettings::default(),
    );
    // What each side has after each span of frames, in the signal and filtered:
    // with the sky alone and with the sun.
    let [alone, both] = [0.0, sun].map(|sun| {
        let mut run = Run::under_sky(quality, direct, sky, camera.clone(), |world| {
            sunlit_room(world, &xs, &zs, half, sun, Some([-1.7, -1.0]));
            mesh_scene::spawn_surface_box(
                world,
                Vec3::new(0.5 * (EDGE + CEILING_HALF), SCREEN, 0.0),
                Vec3::new(0.5 * (CEILING_HALF - EDGE), 0.001, CEILING_HALF),
                [0.0; 3],
                0.0,
                0.8,
                1.0,
            );
        })?;
        let texels = run.until("a signal", |run| {
            let [s0, _] = run.signal()?;
            s0.iter().any(|v| *v > 0.0).then_some(s0.len() / 4)
        });
        Some([32, 192].map(|frames| {
            let (mut signal, mut filtered) = (vec![0.0; texels], Vec::new());
            for _ in 0..frames {
                run.frame();
                let [s0, _] = run.signal().unwrap();
                for (sum, t) in signal.iter_mut().zip(s0.chunks(4)) {
                    *sum += t[0] / frames as f32;
                }
                // (An irradiance over pi.)
                let image = run.indirect().unwrap();
                filtered.resize(image.len(), 0.0f32);
                for (sum, p) in filtered.iter_mut().zip(image) {
                    *sum += (p[0] + p[1] + p[2]) / 3.0 * std::f32::consts::PI / frames as f32;
                }
            }
            [sides(&signal), sides(&filtered)]
        }))
    });
    let (Some(alone), Some(both)) = (alone, both) else {
        return;
    };
    for (span, (alone, both)) in alone.iter().zip(&both).enumerate() {
        for (what, alone, both) in [
            ("signal", alone[0], both[0]),
            ("filtered", alone[1], both[1]),
        ] {
            let [open, shade] = [0, 1].map(|side| both[side] - alone[side]);
            eprintln!(
                "many spots, span {span}, {what}: {open:.3} of the integral on the open floor, {shade:.4} in the shade (the sky's {:.3} and {:.4})",
                alone[0], alone[1]
            );
            if span == 1 && what == "signal" {
                assert!((open - 1.0).abs() < 0.2, "{open}");
                assert!(shade < 0.1, "{shade}");
            }
        }
    }
}

/// The window of [`light_through_a_window`]'s room,
/// in its wall at x = `CEILING_HALF`: from and to, up and along.
const WINDOW: [[f32; 2]; 2] = [[1.0, -0.8], [2.2, 0.8]];
/// How thick the wall round it is.
const WINDOW_WALL: f32 = 0.05;
/// The street's houses: how far each front is from the room's middle, and from
/// and to along z.
const HOUSES: [[f32; 3]; 4] = [
    [16.0, -30.0, -6.0],
    [12.0, -4.0, -0.5],
    [24.0, -0.5, 5.0],
    [14.0, 6.0, 30.0],
];
const HOUSE_HEIGHT: f32 = 9.0;
/// The sun's way down on the street, and what it sends (an irradiance).
const STREET_SUN_WAY: Vec3 = Vec3::new(0.5, -0.75, 0.0);
const STREET_SUN: f32 = 20.0;

/// What comes through the window to the floor's point (`x`, `z`), an irradiance:
/// `radiance` of the way out (its slopes up and along, a metre outwards).
fn through_the_window(x: f32, z: f32, radiance: impl Fn(f32, f32) -> f32) -> f32 {
    const STEPS: usize = 96;
    let [[y0, z0], [y1, z1]] = WINDOW;
    let piece = (y1 - y0) * (z1 - z0) / (STEPS * STEPS) as f32;
    let across = CEILING_HALF - x;
    let at = |k: usize| (k as f32 + 0.5) / STEPS as f32;
    (0..STEPS * STEPS)
        .map(|i| {
            let up = y0 + (y1 - y0) * at(i % STEPS);
            let along = z0 + (z1 - z0) * at(i / STEPS) - z;
            // (The wall is thick: its outer edge hides some of what the inner
            // one lets in.)
            let out = (across + WINDOW_WALL) / across;
            if !(y0..=y1).contains(&(up * out)) || !(z0..=z1).contains(&(z + along * out)) {
                return 0.0;
            }
            let far = across * across + up * up + along * along;
            radiance(up / across, along / across) * up * across / (far * far) * piece
        })
        .sum()
}

/// The street's radiance from the floor's point (`x`, `z`) along a way of these
/// slopes: that of the nearest front it meets, unless a house's side is in the
/// way (no sun reaches those), or none.
fn street_radiance(x: f32, z: f32, up: f32, along: f32) -> f32 {
    let front = HOUSES
        .iter()
        .filter_map(|&[front, from, to]| {
            let on = |far: f32| (from..to).contains(&(z + along * far));
            let (here, back) = (on(front - x), on(front + 1.0 - x));
            (up * (front - x) < HOUSE_HEIGHT && (here || back)).then_some((front, here))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0));
    match front {
        Some((_, true)) => STREET_SUN * STREET_SUN_WAY.normalize().x / std::f32::consts::PI,
        _ => 0.0,
    }
}

/// All the light a dark room has comes through its window, from a sunlit street
/// (fronts at several distances) or from the sky: some cosine ray in a hundred
/// finds it. The floor has four fifths of its light within 16 frames, and then the
/// integral's, however long the guide goes on learning (`gi_guide.wgsl`).
fn light_through_a_window(street: bool) {
    let camera = Camera::perspective_look_at(
        Vec3::new(0.0, 1.4, 0.0),
        Vec3::ZERO,
        Vec3::Z,
        1.6,
        1.0,
        0.05,
        100.0,
    );
    let sky = AmbientLight {
        color: [1.0; 3],
        intensity: if street { 0.0 } else { 3.0 },
    };
    let (quality, direct) = (GiQuality::Pixels(TraceBlock::One), resampled_settings());
    let Some(mut run) = Run::under_sky(quality, direct, sky, camera, |world| {
        let mut black = |from: Vec3, to: Vec3| {
            let (centre, half) = (0.5 * (from + to), 0.5 * (to - from));
            mesh_scene::spawn_surface_box(world, centre, half, [0.0; 3], 0.0, 0.8, 1.0);
        };
        let (h, top) = (CEILING_HALF, CEILING);
        black(Vec3::new(-h, -0.1, -h), Vec3::new(h, 0.0, h));
        black(Vec3::new(-h, top, -h), Vec3::new(h + 0.05, top + 0.1, h));
        black(Vec3::new(-h - 0.1, -0.1, -h), Vec3::new(-h, top + 0.1, h));
        for z in [-h - 0.05, h + 0.05] {
            black(
                Vec3::new(-h - 0.1, -0.1, z - 0.05),
                Vec3::new(h + 0.05, top + 0.1, z + 0.05),
            );
        }
        // The wall round the window.
        let [[y0, z0], [y1, z1]] = WINDOW;
        for ((ya, za), (yb, zb)) in [
            ((-0.1, -h), (y0, h)),
            ((y1, -h), (top, h)),
            ((y0, -h), (y1, z0)),
            ((y0, z1), (y1, h)),
        ] {
            black(Vec3::new(h, ya, za), Vec3::new(h + WINDOW_WALL, yb, zb));
        }
        if !street {
            return;
        }
        for [front, from, to] in HOUSES {
            spawn_box(
                world,
                Vec3::new(front + 0.5, 0.5 * HOUSE_HEIGHT, 0.5 * (from + to)),
                Vec3::new(0.5, 0.5 * HOUSE_HEIGHT, 0.5 * (to - from)),
                [1.0; 3],
            );
        }
        let mut sun = room_light(STREET_SUN);
        sun.light_type = 0;
        sun.color_intensity = [1.0, 1.0, 1.0, STREET_SUN];
        let way = STREET_SUN_WAY.normalize();
        sun.direction_outer = [way.x, way.y, way.z, 0.0];
        let entity = world.spawn();
        world.insert(entity, sun);
    }) else {
        return;
    };
    let texels = run.until_lit();
    let width = (texels as f64).sqrt() as usize;
    // (The camera's right is the scene's -x, its down +z.)
    let across = |x: usize| (1.0 - (x as f32 + 0.5) / width as f32 * 2.0) * 1.4 * (0.8f32).tan();
    let truth: f32 = (0..texels)
        .map(|i| {
            let (x, z) = (across(i % width), across(i / width));
            through_the_window(x, z, |up, along| {
                if street {
                    street_radiance(x, z, up, along)
                } else {
                    3.0
                }
            })
        })
        .sum();
    // `frames` frames' light, over the integral's, and the share of their
    // rays that leave the room.
    let mut over = |frames: usize| {
        let (mut light, mut out) = (0.0, 0);
        for _ in 0..frames {
            run.frame();
            let [s0, _] = run.signal().unwrap();
            light += s0.chunks(4).map(|t| t[0]).sum::<f32>();
            out += s0.chunks(4).filter(|t| t[3] > 9.5).count();
        }
        let got = light / frames as f32 / truth;
        let out = out as f32 / (frames * texels) as f32;
        eprintln!("street {street}: {got:.3} of the integral, {out:.3} of the rays go out");
        got
    };
    over(8);
    let early = over(8);
    for frames in [16, 32, 64] {
        over(frames);
    }
    let late = over(64);
    let what = if street { "the street" } else { "the sky" };
    assert!(early > 0.8, "{what}: {early} of its light by frame 16");
    assert!((late - 1.0).abs() < 0.05, "{what}: {late} of its light");
}

#[test]
fn a_streets_light_through_a_window_is_found_and_kept() {
    light_through_a_window(true);
}

#[test]
fn the_skys_light_through_a_window_is_found_and_kept() {
    light_through_a_window(false);
}

/// The sun over a closed room, a thousand times its lamp's light: the light tree
/// knows nothing of the roof and would choose the sun for nearly every sample,
/// and the lamp once in a thousand, a thousand times too bright. What is known to
/// arrive in the room keeps the choice even (`light_query_known`): the room's
/// samples are as even as without a sun, and its light the same.
#[test]
fn a_sun_kept_out_by_the_roof_brings_a_room_no_noise() {
    let [without, with] = [false, true].map(|sunny| {
        let quality = GiQuality::Pixels(TraceBlock::One);
        let mut run = Run::new(quality, room_camera(), |world| {
            room(world);
            if sunny {
                let mut sun = room_light(3000.0);
                sun.light_type = 0;
                sun.direction_outer = [0.3, -0.9, 0.3, 0.0];
                let entity = world.spawn();
                world.insert(entity, sun);
            }
        })?;
        run.until_lit();
        for _ in 0..96 {
            run.frame();
        }
        let samples: Vec<f32> = (0..64)
            .flat_map(|_| {
                run.frame();
                let [s0, _] = run.signal().unwrap();
                s0.chunks(4).map(|t| t[0]).collect::<Vec<_>>()
            })
            .collect();
        let count = samples.len() as f32;
        let mean = samples.iter().sum::<f32>() / count;
        let spread =
            (samples.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / count).sqrt() / mean;
        eprintln!("sun {sunny}: mean {mean:.4}, a sample spreads by {spread:.3} of it");
        Some((mean, spread))
    });
    let (Some((dark, even)), Some((mean, spread))) = (without, with) else {
        return;
    };
    assert!((mean / dark - 1.0).abs() < 0.03, "{mean} for {dark}");
    assert!(spread < 1.2 * even, "{spread} for {even}");
}

/// A light switched off: the re-traced rays find their light gone and the
/// confidence the denoiser is given drops, so the indirect diffuse follows the
/// cache rather than the denoiser's history, and the cache notices in cells
/// whose light is noisy too: the room is dark within `DARK` frames (121
/// measured; 631 while a noisy cell could only forget). A history is cut by each
/// frame's confidence (`denoise_history_kept`), and the cache's cells lose the
/// light one by one, over some ten frames: no single frame need say much, so
/// the test holds what all of them leave of it, their product. By the time the
/// light is down to a tenth that is under a half in the mean texel; in 32
/// frames of steady light it stays over nine tenths.
#[test]
fn a_light_switched_off_lowers_the_confidence() {
    const DARK: u64 = 240;
    let mut light = None;
    let Some(mut run) = Run::new(GiQuality::Pixels(TraceBlock::Four), room_camera(), |w| {
        light = Some(room(w));
    }) else {
        return;
    };
    let lit = run.settle("lit");
    let light = light.unwrap();
    // What is left of a history, by the texels that met something.
    let mut left: Vec<f32> = Vec::new();
    let mut steady = 1.0;
    for _ in 0..32 {
        run.frame();
        steady = history_left(&run, &mut left);
    }
    eprintln!("lit: {steady:.3} of a history left after 32 frames");
    assert!(steady > 0.9, "{steady} of a history left in steady light");
    run.scene.world.insert(light, room_light(0.0));
    let start = Instant::now();
    let switched = run.frames;
    left.clear();
    loop {
        assert!(start.elapsed() < GUARD, "the light stays");
        run.frame();
        let kept = history_left(&run, &mut left);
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
        if mean < 0.1 * lit {
            eprintln!(
                "under 10% of the light {frames} frames after the switch, {kept:.3} of a history left"
            );
            assert!(kept < 0.5, "{kept} of a history left");
            return;
        }
    }
}

/// What this frame's confidence leaves of a history, `left` what the frames
/// before it did a texel, by the texels that met something.
fn history_left(run: &Run, left: &mut Vec<f32>) -> f32 {
    let [s0, s1] = run.signal().unwrap();
    left.resize(s0.len() / 4, 1.0);
    let (mut sum, mut texels) = (0.0, 0.0f32);
    for ((left, a), b) in left.iter_mut().zip(s0.chunks(4)).zip(s1.chunks(4)) {
        if a[3] < 60000.0 {
            *left *= b[3];
            sum += *left;
            texels += 1.0;
        }
    }
    sum / texels.max(1.0)
}

/// Leaves that move are no change of light. A layer of dark plates hangs under
/// the ceiling, each there or not by a draw a frame (a canopy in the wind, or its
/// cut-outs, whose cover a ray draws): most rays that leave upward meet something
/// else than the frame before, and the light is the same. The denoiser keeps its
/// history. Then the plates all go and all come back at once, the ceiling's light
/// with them: it does not.
#[test]
fn leaves_that_move_leave_the_history_and_a_lid_that_shuts_does_not() {
    const ACROSS: u32 = 8;
    let side = 10.0 / ACROSS as f32;
    let there = |k: u32| {
        Vec3::new(
            ((k % ACROSS) as f32 + 0.5) * side - 5.0,
            3.6,
            ((k / ACROSS) as f32 + 0.5) * side - 5.0,
        )
    };
    let away = Vec3::new(0.0, 20.0, 0.0);
    let mut plates = Vec::new();
    let Some(mut run) = Run::new(GiQuality::Pixels(TraceBlock::Four), room_camera(), |w| {
        room(w);
        let half = Vec3::new(0.49 * side, 0.02, 0.49 * side);
        plates.extend((0..ACROSS * ACROSS).map(|k| spawn_box(w, there(k), half, [0.02; 3])));
    }) else {
        return;
    };
    let set = |run: &mut Run, shown: &dyn Fn(u32) -> bool| {
        for (k, plate) in plates.iter().enumerate() {
            let k = k as u32;
            let at = if shown(k) { there(k) } else { away + there(k) };
            mesh_scene::place(&mut run.scene.world, *plate, at);
        }
        run.frame();
    };
    let drawn = |frame: u64, k: u32| {
        let hash = (frame as u32).wrapping_mul(73_856_093) ^ k.wrapping_mul(19_349_663);
        (hash.wrapping_mul(2_654_435_761) >> 16) & 1 == 0
    };
    // The cache learns the plates and the ceiling.
    let start = Instant::now();
    while run.signal().is_none() || run.frames < 192 {
        assert!(start.elapsed() < GUARD, "the graph compiles");
        let frame = run.frames;
        set(&mut run, &|k| drawn(frame, k));
    }
    let mut left = Vec::new();
    let mut moving = 1.0;
    for _ in 0..32 {
        let frame = run.frames;
        set(&mut run, &|k| drawn(frame, k));
        moving = history_left(&run, &mut left);
    }
    eprintln!("leaves that move: {moving:.3} of a history left after 32 frames");
    for _ in 0..32 {
        set(&mut run, &|_| false);
    }
    left.clear();
    let mut shut = 1.0;
    // (A change is told over eight frames, `CHANGE_FRAMES`.)
    for _ in 0..16 {
        set(&mut run, &|_| true);
        shut = history_left(&run, &mut left);
    }
    eprintln!("a lid that shuts: {shut:.3} of a history left");
    assert!(
        moving > 0.8,
        "{moving} of a history left under moving leaves"
    );
    // (The mean of all texels, of which most see little of the ceiling.)
    assert!(
        shut < 0.95,
        "{shut} of a history left under a lid that shut"
    );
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
    run.settle_means("after the cut", 0.0);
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
        let Some(mut run) = Run::new(GiQuality::Pixels(block), room_camera(), |w| {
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

/// The lamp's illuminance on the floor of [`tilted_floor`] under it, times the
/// floor's albedo: what the floor sends out.
const TILTED_FLOOR: f32 = 0.5 * 100.0 / (2.5 * 2.5);

/// How much of its own light a tilted floor may show at most: none, but for
/// what the numbers' formats round.
const TILTED_LEAST: f32 = 1e-3 * TILTED_FLOOR;

/// A flat grey floor of roughness `roughness` under a lamp in a black room,
/// seen from above through a field of view `view` radians wide, its normals
/// tilted by `tilt`. Nothing else is lit, so nothing but the lamp lights the
/// floor.
fn tilted_floor(tilt: f32, roughness: f32, view: f32) -> Option<Run> {
    let camera = Camera::perspective_look_at(
        Vec3::new(0.0, 1.4, 0.0),
        Vec3::ZERO,
        Vec3::Z,
        view,
        1.0,
        0.05,
        100.0,
    );
    Run::new(GiQuality::Pixels(TraceBlock::Four), camera, move |world| {
        let grey =
            helio_mats::MaterialRow::new([0.5, 0.5, 0.5, 1.0], roughness, 0.0, [1.0; 3], 0.0);
        mesh_scene::spawn_box_shaded(
            world,
            Vec3::new(0.0, -0.05, 0.0),
            Vec3::new(CEILING_HALF, 0.05, CEILING_HALF),
            grey,
            move |n| {
                if n == Vec3::Y {
                    Vec3::new(tilt.sin(), tilt.cos(), 0.0)
                } else {
                    n
                }
            },
        );
        // Black metal reflects nothing, not even off its gloss.
        let mut black = |centre, half| {
            mesh_scene::spawn_surface_box(world, centre, half, [0.0; 3], 0.0, 0.8, 1.0);
        };
        for side in [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z] {
            black(
                side * (CEILING_HALF + 0.05) + Vec3::Y * 1.5,
                side.abs() * 0.05
                    + (Vec3::ONE - side.abs()) * Vec3::new(CEILING_HALF, 1.6, CEILING_HALF),
            );
        }
        black(
            Vec3::new(0.0, 3.05, 0.0),
            Vec3::new(CEILING_HALF, 0.05, CEILING_HALF),
        );
        let entity = world.spawn();
        world.insert(entity, room_light(100.0));
    })
}

/// A normal map does not light a floor by itself: a rough floor, its normals
/// tilted by 45 degrees. A seventh of the hemisphere about such a normal lies
/// below the floor (`(1 - cos 45) / 2`), and a ray sent there met the floor
/// from inside, a hand's breadth away, and brought its light back.
#[test]
fn a_tilted_normal_brings_no_light_out_of_its_own_surface() {
    let Some(mut run) = tilted_floor(std::f32::consts::FRAC_PI_4, 1.0, 1.0) else {
        return;
    };
    run.settle_means("tilted floor", TILTED_LEAST);
    let image = run.signal_mean(32);
    let mean = image.iter().sum::<f32>() / image.len() as f32;
    eprintln!("tilted floor: {mean} of the {TILTED_FLOOR} it sends out");
    assert!(mean < TILTED_LEAST, "{mean} of {TILTED_FLOOR}");
}

/// Nor does a floor show its own light in its gloss: a smooth one, its
/// normals tilted by 55 degrees (past 60 the history takes a face for another
/// surface's). A view up to 20 degrees from the vertical is mirrored into the
/// floor, and the camera's half angle is 17: a ray sent there met the floor
/// it left.
#[test]
fn a_tilted_normal_reflects_no_light_of_its_own_surface() {
    let Some(mut run) = tilted_floor(55f32.to_radians(), 0.05, 0.6) else {
        return;
    };
    run.settle_means("tilted glossy floor", TILTED_LEAST);
    let mean = run.reflections().unwrap().max_element();
    eprintln!("tilted glossy floor: reflects {mean} of the {TILTED_FLOOR} it sends out");
    assert!(mean < TILTED_LEAST, "{mean} of {TILTED_FLOOR}");
}
