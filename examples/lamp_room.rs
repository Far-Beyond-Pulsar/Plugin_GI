//! A panelled room lit by small lamps, seen by a camera that stands still: what
//! a rare bright find leaves in a picture that should not change.
//!
//! Each lamp hangs in a lantern whose glass is a centimetre from it, so it is lit
//! ten thousand times as brightly as the room. A ray from the varnished walls, the
//! floor or the counter that happens to meet it brings as much light, and an
//! estimator that takes it for the light of its whole neighbourhood shows it as a
//! pale disc that stands for many frames.
//!
//! Example switches (as the cathedral's, `common.rs`): `HELIO_GI_<KEY>`,
//! `HELIO_DIRECT_<KEY>`, `HELIO_CAPTURE` and its kin, `HELIO_DEBUG_MODE`,
//! `HELIO_REFERENCE_<KEY>`.

mod common;

use common::{
    box_mesh, make_material, point_light, spawn_light, spawn_material, SceneRays, SurfaceCapture,
};
use glam::{Mat4, Vec3};
use helio::{Camera, HelioGraphicsConfig, HelioGraphicsContext, Renderer, RendererConfig};
use pulsar_scenedb::{Entity, SceneDb, World};
use std::sync::Arc;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};

/// The room's half extents; its floor is at y = 0.
const ROOM: Vec3 = Vec3::new(5.0, 1.6, 4.0);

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
}

fn spawn_box(world: &mut World, material: Entity, centre: Vec3, half: Vec3) {
    let mesh = common::spawn_mesh(world, box_mesh([0.0; 3], half.to_array()));
    let at = Mat4::from_translation(centre);
    common::spawn_object(world, mesh, material, at, half.length()).expect("the room's box");
}

fn populate(world: &mut World) {
    let mut material = |colour: [f32; 3], roughness: f32, metallic: f32| {
        let [r, g, b] = colour;
        spawn_material(
            world,
            make_material([r, g, b, 1.0], roughness, metallic, [0.0; 3], 0.0),
        )
    };
    let varnish = material([0.4, 0.27, 0.17], 0.3, 0.0);
    let boards = material([0.25, 0.16, 0.1], 0.5, 0.0);
    let plaster = material([0.7, 0.66, 0.6], 0.9, 0.0);
    let brass = material([0.85, 0.65, 0.35], 0.35, 1.0);
    let glass = material([0.9, 0.88, 0.82], 0.3, 0.0);

    // The walls stand 0.2 m thick round the room.
    let middle = Vec3::Y * ROOM.y;
    let out = ROOM + Vec3::splat(0.2);
    for (axis, low, high) in [
        (Vec3::X, varnish, varnish),
        (Vec3::Y, boards, plaster),
        (Vec3::Z, varnish, varnish),
    ] {
        let half = out - axis * (out - 0.1);
        let away = axis * (ROOM + 0.1);
        spawn_box(world, low, middle - away, half);
        spawn_box(world, high, middle + away, half);
    }
    // The counter, its rail and a column.
    spawn_box(
        world,
        varnish,
        Vec3::new(1.5, 0.55, -1.8),
        Vec3::new(2.4, 0.55, 0.35),
    );
    spawn_box(
        world,
        brass,
        Vec3::new(1.5, 0.25, -1.35),
        Vec3::new(2.4, 0.03, 0.03),
    );
    spawn_box(
        world,
        plaster,
        Vec3::new(-2.6, ROOM.y, -1.0),
        Vec3::new(0.2, ROOM.y, 0.2),
    );

    // Lanterns over the counter, and more a hand from the walls.
    let mut lamp = |at: Vec3, watts: f32| {
        for up in [-0.04, 0.04] {
            let plate = Vec3::new(0.03, 0.005, 0.03);
            spawn_box(world, brass, at + Vec3::Y * up, plate);
        }
        for (x, z) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
            let post = Vec3::new(0.008, 0.035, 0.008);
            spawn_box(world, glass, at + 0.016 * Vec3::new(x, 0.0, z), post);
        }
        let light = point_light(at.to_array(), [1.0, 0.72, 0.42], watts, 9.0);
        spawn_light(world, light);
    };
    for i in 0..4 {
        lamp(Vec3::new(-0.6 + 1.4 * i as f32, 2.1, -1.8), 6.0);
    }
    for i in 0..5 {
        let x = -4.0 + 2.0 * i as f32;
        lamp(Vec3::new(x, 1.9, 0.12 - ROOM.z), 3.0);
        lamp(Vec3::new(x, 1.9, ROOM.z - 0.12), 3.0);
    }
}

fn number(key: &str) -> Option<u32> {
    std::env::var(key).ok()?.parse().ok()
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
                        .with_title("Helio – Lamp room")
                        .with_resizable(false)
                        .with_inner_size(size),
                )
                .expect("window"),
        );
        let size = window.inner_size();
        let mut graphics = pollster::block_on(HelioGraphicsContext::new(
            window.clone(),
            size.width.max(1),
            size.height.max(1),
            HelioGraphicsConfig {
                application_name: "Lamp room".into(),
                surface_usage: capture.usage(),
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
        let config = RendererConfig::new(size.width, size.height, format)
            .with_feature(common::gi_settings(Default::default()))
            .with_feature(common::direct_settings())
            .with_feature(helio_capture::reference_settings(Default::default()));

        let mut scene_db = common::new_scene_db_with_gpu_mirror(&device, &queue);
        populate(&mut scene_db.world);
        let mut renderer = helio::RendererBuilder::new(config, common::scene_db_handle(&scene_db))
            .with_graph(common::preset())
            .build_with_graphics_context(&mut graphics)
            .expect("Helio renderer");
        capture.configure(&mut renderer);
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
            capture,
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
        let size = self.window.inner_size();
        let camera = Camera::perspective_look_at(
            Vec3::new(-3.6, 1.6, 3.2),
            Vec3::new(1.2, 1.1, -3.0),
            Vec3::Y,
            65f32.to_radians(),
            size.width as f32 / size.height.max(1) as f32,
            0.05,
            100.0,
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
