//! A walk through a textured interior: what a moving camera sees of the light.
//!
//! The meshes plugin's detailed cathedral (normal-mapped stone, paving and oak,
//! clustered piers, pews, bronze, leaded glass) with the sun through its
//! windows, its chandeliers and candles, and GI's bounce. The camera walks the
//! nave, stepping sideways past the piers with its head turning, so surfaces
//! keep coming out from behind others: what a still camera's cases never show.
//!
//! Example switches (as the cathedral's, `common.rs`): `HELIO_GI_<KEY>`,
//! `HELIO_DIRECT_<KEY>`, `HELIO_CAPTURE` and its kin, `HELIO_DEBUG_MODE`,
//! `HELIO_REFERENCE_<KEY>`, `HELIO_WINDOW_WIDTH`, `HELIO_WINDOW_HEIGHT`,
//! `HELIO_TSR` (`native`, `quality`, `balanced`, `performance`, `dynamic`; none
//! without it), `HELIO_FPS` (the frame rate `dynamic` holds, 165); and `HELIO_STAND_AT=<frame>`: the camera stands from the first frame
//! where the walk is on that one, so its settled picture (or the path
//! tracer's) is what the walk's frame should show.
//! `HELIO_STOP_AT=<frame>`: the camera walks and stands from that frame on,
//! so the frames after it show how the picture settles.
//! `HELIO_START_AT=<frame>`: the camera starts on the walk's frame of that
//! number instead of its first (`HELIO_STOP_AT` counts the walk's).
//! `HELIO_WALK_SCENE=<file>`: a model file (Sponza's glTF, Bistro's FBX) to
//! walk through instead of the cathedral, 16 m to and fro along -x, 1.7 m over
//! its origin, lit by the sun, the sky and the lights the file has.
//! `HELIO_WALK_AT=<x>,<y>,<z>,<degrees>`: that walk's middle on the ground,
//! and how far it is turned about y.
//! `--no-ray-queries`: the tier without hardware ray tracing.

mod common;

use common::{
    directional_light, point_light, spawn_indoor_cathedral_sky, spawn_light, SceneRays,
    SurfaceCapture,
};
use glam::Vec3;
use helio::{Camera, HelioGraphicsConfig, HelioGraphicsContext, Renderer, RendererConfig};
use helio_core::texture_mips::{mip_chain, TexelKind};
use meshes_examples::{
    architectural_materials,
    cathedral_detail::{self, CANDLES, CHANDELIER_Z},
};
use pulsar_scenedb::{gpu::TextureStore, SceneDb};
use std::sync::{Arc, RwLock};
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};

fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().expect("event loop");
    event_loop.run_app(&mut App { state: None }).expect("run");
}

struct App {
    state: Option<AppState>,
}

struct AppState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    queue: Arc<wgpu::Queue>,
    renderer: Renderer,
    scene_db: SceneDb,
    rays: SceneRays,
    capture: SurfaceCapture,
    /// `HELIO_STAND_AT`.
    stand_at: Option<u32>,
    /// `HELIO_START_AT`.
    start_at: u32,
    /// `HELIO_STOP_AT`.
    stop_at: Option<u32>,
    walk: fn(u32) -> (Vec3, Vec3),
    frame: u32,
}

/// Loads model file `path` into `world`: its objects and materials, the
/// textures in the store it returns.
fn load_model(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    world: &mut pulsar_scenedb::World,
    path: &str,
) -> Arc<RwLock<TextureStore>> {
    let scene = helio_asset_compat::load_scene_file(path)
        .unwrap_or_else(|e| panic!("HELIO_WALK_SCENE={path}: {e}"));
    log::info!(
        "{path}: {} meshes, {} lights",
        scene.meshes.len(),
        scene.lights.len()
    );
    for light in &scene.lights {
        spawn_light(world, *light);
    }
    // Slot 0 is the store's fallback.
    let mut store = TextureStore::new(scene.textures.len() as u32 + 1);
    let normals: std::collections::HashSet<usize> = scene
        .materials
        .iter()
        .filter_map(|m| Some(m.textures.normal.as_ref()?.texture_index))
        .collect();
    let slots: Vec<u32> = scene
        .textures
        .iter()
        .enumerate()
        .map(|(i, t)| upload_texture(device, queue, &mut store, t, normals.contains(&i)))
        .collect();
    let materials: Vec<_> = scene
        .materials
        .iter()
        .map(|material| {
            let (mut row, data) = material.rows(|texture| Some(slots[texture]));
            // A blended material (Sponza's dirt over its walls) is the
            // transparent drawer's; without this bit it is drawn solid.
            if row.flags & helio_mats::FLAG_ALPHA_BLEND != 0 {
                row.flags |= helio_mats::FLAG_TRANSPARENT_ONLY;
            }
            let (row, data) = helio_mats::host_rows::material_rows(row, &data);
            let entity = world.spawn();
            world.insert(entity, row);
            world.insert(entity, data);
            entity
        })
        .collect();
    for mut mesh in scene.meshes {
        // An object's bounds are a sphere about its origin, in the mesh's own
        // units (Bistro's are centimetres, scaled up by its nodes). The origin
        // moves to the mesh's middle, which makes the sphere tight.
        let (lo, hi) =
            mesh.vertices
                .iter()
                .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), v| {
                    let p = Vec3::from_array(v.position);
                    (lo.min(p), hi.max(p))
                });
        let middle = if lo.is_finite() {
            0.5 * (lo + hi)
        } else {
            Vec3::ZERO
        };
        let mut radius = 0.0f32;
        for v in &mut mesh.vertices {
            let p = Vec3::from_array(v.position) - middle;
            radius = radius.max(p.length());
            v.position = p.to_array();
        }
        let transform = mesh.node_transform * glam::Mat4::from_translation(middle);
        let material = mesh
            .material_index
            .and_then(|index| materials.get(index).copied())
            .expect("the model's mesh has a material");
        let upload = helio_mesh_api::MeshUpload {
            vertices: mesh.vertices,
            indices: mesh.indices,
        };
        let id = common::spawn_mesh(world, upload);
        common::spawn_object(
            world,
            id,
            material,
            transform,
            radius
                * mesh
                    .node_transform
                    .to_scale_rotation_translation()
                    .0
                    .max_element(),
        )
        .expect("the model's object");
    }
    Arc::new(RwLock::new(store))
}

/// `texture` in `store` with its mip chain, a normal map's (`normal`) keeping
/// its spread: its slot.
fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    store: &mut TextureStore,
    texture: &helio_mats::TextureUpload,
    normal: bool,
) -> u32 {
    let srgb = texture.format.has_srgb_suffix();
    let texels = match (normal, srgb) {
        (true, _) => TexelKind::Normal,
        (_, true) => TexelKind::Colour,
        _ => TexelKind::Data,
    };
    let chain = mip_chain(&texture.data, texture.width, texture.height, texels);
    let mips: Vec<&[u8]> = chain.iter().map(|level| level.texels.as_slice()).collect();
    let descriptor = wgpu::TextureDescriptor {
        label: texture.label.as_deref(),
        size: wgpu::Extent3d {
            width: texture.width,
            height: texture.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: mips.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: texture.format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        texture_binding_view_dimension: None,
        view_formats: &[],
    };
    store
        .register_mips(device, queue, &descriptor, &mips)
        .expect("register the model's texture")
}

/// The walk through a model (`HELIO_WALK_SCENE`): along x, at the cathedral
/// walk's pace, moved and turned by `HELIO_WALK_AT`.
fn model_walk(frame: u32) -> (Vec3, Vec3) {
    static AT: std::sync::OnceLock<glam::Affine3A> = std::sync::OnceLock::new();
    let at = AT.get_or_init(|| {
        let Ok(text) = std::env::var("HELIO_WALK_AT") else {
            return glam::Affine3A::IDENTITY;
        };
        let v: Vec<f32> = text
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect();
        let [x, y, z, degrees] = v[..] else {
            panic!("HELIO_WALK_AT={text}: not x,y,z,degrees");
        };
        glam::Affine3A::from_rotation_translation(
            glam::Quat::from_rotation_y(degrees.to_radians()),
            Vec3::new(x, y, z),
        )
    });
    let (eye, forward) = model_walk_there(frame);
    (at.transform_point3(eye), at.transform_vector3(forward))
}

fn model_walk_there(frame: u32) -> (Vec3, Vec3) {
    let t = frame as f32 / 60.0;
    let eye = Vec3::new(8.0 * (0.4 * t).cos(), 1.7, 0.8 * (0.8 * t).sin());
    let (yaw, pitch) = (0.5 * (0.6 * t).sin(), 0.05f32);
    let forward = Vec3::new(
        -yaw.cos() * pitch.cos(),
        pitch.sin(),
        yaw.sin() * pitch.cos(),
    );
    (eye, forward)
}

/// The walk's camera on a frame: where it is and the way it looks. At 60
/// frames a second it moves at up to 4.7 m/s and turns at up to 17 degrees a
/// second.
fn walk(frame: u32) -> (Vec3, Vec3) {
    let t = frame as f32 / 60.0;
    let eye = Vec3::new(3.0 * (0.8 * t).sin(), 1.8, 2.0 + 16.0 * (0.25 * t).cos());
    let (yaw, pitch) = (0.5 * (0.6 * t).sin(), 0.05f32);
    let forward = Vec3::new(
        yaw.sin() * pitch.cos(),
        pitch.sin(),
        -yaw.cos() * pitch.cos(),
    );
    (eye, forward)
}

fn number(key: &str) -> Option<u32> {
    std::env::var(key).ok()?.parse().ok()
}

/// The temporal resolve asked for (`HELIO_TSR`).
fn tsr() -> Option<helio::TsrQuality> {
    let name = std::env::var("HELIO_TSR").ok()?;
    Some(match name.as_str() {
        "native" => helio::TsrQuality::Native,
        "quality" => helio::TsrQuality::Quality,
        "balanced" => helio::TsrQuality::Balanced,
        "performance" => helio::TsrQuality::Performance,
        "dynamic" => helio::TsrQuality::Dynamic,
        _ => panic!("HELIO_TSR={name}: not native, quality, balanced, performance or dynamic"),
    })
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let capture = SurfaceCapture::from_env();
        let size = winit::dpi::PhysicalSize::new(
            number("HELIO_WINDOW_WIDTH").unwrap_or(1280),
            number("HELIO_WINDOW_HEIGHT").unwrap_or(720),
        );
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Helio – Interior walk")
                        .with_resizable(false)
                        .with_inner_size(size),
                )
                .expect("window"),
        );
        let size = window.inner_size();
        let hardware_ray_queries = !std::env::args().any(|a| a == "--no-ray-queries");
        let mut graphics = pollster::block_on(HelioGraphicsContext::new(
            window.clone(),
            size.width.max(1),
            size.height.max(1),
            HelioGraphicsConfig {
                application_name: "Interior walk".into(),
                surface_usage: capture.usage(),
                hardware_ray_queries,
                ..Default::default()
            },
        ))
        .expect("Helio graphics context");
        let device = graphics.device.clone();
        let queue = graphics.queue.clone();
        let format = graphics.surface_config.format;
        device.on_uncaptured_error(Arc::new(|e: wgpu::Error| {
            panic!("[GPU UNCAPTURED ERROR] {e:?}");
        }));
        let mut config = RendererConfig::new(size.width, size.height, format)
            .with_hardware_ray_queries(hardware_ray_queries)
            .with_feature(common::gi_settings(Default::default()))
            .with_feature(common::direct_settings())
            // A layer on a wall under a roof is not lit by the open sky.
            .with_feature(helio_pass_transparent::TransparencySettings {
                bounced_light: true,
                ..Default::default()
            })
            .with_feature(helio_capture::reference_settings(Default::default()));
        if let Some(quality) = tsr() {
            config = config.with_tsr_quality(quality);
        }

        let mut scene_db = common::new_scene_db_with_gpu_mirror(&device, &queue);
        let world = &mut scene_db.world;
        let model = std::env::var("HELIO_WALK_SCENE").ok();
        let sun = if model.is_some() {
            [0.25, -0.9, -0.3]
        } else {
            [0.75, -0.6, -0.28]
        };
        spawn_light(world, directional_light(sun, [1.0, 0.95, 0.85], 40.0));
        spawn_indoor_cathedral_sky(world);
        let mut scene = common::scene_db_handle(&scene_db);
        if let Some(path) = &model {
            let textures = load_model(&device, &queue, &mut scene_db.world, path);
            scene = scene
                .with_texture_store(textures)
                .expect("the scene's texture store");
        } else {
            let world = &mut scene_db.world;
            for &z in CHANDELIER_Z {
                spawn_light(
                    world,
                    point_light([0.0, 15.0, z], [1.0, 0.92, 0.78], 160.0, 22.0),
                );
            }
            for &(x, y, z) in CANDLES {
                spawn_light(world, point_light([x, y, z], [1.0, 0.6, 0.15], 8.0, 4.0));
            }
            cathedral_detail::populate(world);
            let textures = architectural_materials::load(&device, &queue, world)
                .expect("the cathedral's materials are textured");
            scene = scene
                .with_texture_store(textures)
                .expect("the scene's texture store");
        }
        let mut renderer = helio::RendererBuilder::new(config, scene)
            .with_graph(common::preset())
            .build_with_graphics_context(&mut graphics)
            .expect("Helio renderer");
        architectural_materials::configure_sampler(&mut renderer);
        capture.configure(&mut renderer);
        let fps = number("HELIO_FPS").unwrap_or(165).max(1);
        renderer.set_frame_budget(Some(std::time::Duration::from_secs(1) / fps));
        if let Some(mode) = number("HELIO_DEBUG_MODE") {
            renderer.set_debug_mode(mode);
        }

        self.state = Some(AppState {
            window,
            surface: graphics.surface,
            rays: SceneRays::new(&device, &queue),
            queue,
            renderer,
            scene_db,
            stand_at: number("HELIO_STAND_AT"),
            start_at: number("HELIO_START_AT").unwrap_or(0),
            stop_at: number("HELIO_STOP_AT"),
            walk: if model.is_some() { model_walk } else { walk },
            capture,
            frame: 0,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(state) = &mut self.state else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => state.render(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(state) = &self.state {
            state.window.request_redraw();
        }
    }
}

impl AppState {
    fn render(&mut self) {
        self.frame += 1;
        // A capture counts its frames once the pipelines are compiled.
        let frame = if std::env::var_os("HELIO_CAPTURE").is_some() {
            self.capture.upcoming()
        } else {
            self.frame
        };
        let at = self
            .stand_at
            .unwrap_or((self.start_at + frame).min(self.stop_at.unwrap_or(u32::MAX)));
        let (eye, forward) = (self.walk)(at);
        let size = self.window.inner_size();
        let camera = Camera::perspective_look_at(
            eye,
            eye + forward,
            Vec3::Y,
            60f32.to_radians(),
            size.width as f32 / size.height.max(1) as f32,
            0.1,
            200.0,
        );
        common::flush_scene_db(&self.scene_db, &self.queue);
        self.rays.publish(&self.scene_db.world, &mut self.renderer);
        if let Err(e) = self
            .capture
            .render_window_frame(&mut self.renderer, &camera, &self.surface)
        {
            log::error!("Render error: {e:?}");
        }
    }
}
