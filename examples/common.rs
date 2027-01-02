//! What the GI plugin's examples add to the shared example scene:
//! its sun, ray-tracing input, atmosphere, features, preset and reference dump.
#![allow(dead_code)]

pub use example_scene::*;

use helio::Renderer;
use helio_light_api::{GpuLight, LightType};
use helio_pass_sky::host_rows::AtmosphereComponent;
use pulsar_scenedb::{Entity, World};
use std::sync::Arc;

/// [`example_scene::new_scene_db`] with the atmosphere's column.
pub fn new_scene_db_with_gpu_mirror(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
) -> pulsar_scenedb::SceneDb {
    new_scene_db_with_gpu_mirror_and(device, queue, |_| {})
}

/// [`new_scene_db_with_gpu_mirror`] plus extra column registrations made
/// before the mirror is attached (registration needs the store mutably).
pub fn new_scene_db_with_gpu_mirror_and(
    device: &Arc<wgpu::Device>,
    queue: &Arc<wgpu::Queue>,
    register_extra: impl FnOnce(&mut pulsar_scenedb::gpu::SceneGpuStore),
) -> pulsar_scenedb::SceneDb {
    new_scene_db(device, queue, |gpu_store| {
        AtmosphereComponent::register_gpu_columns_growable(gpu_store, 4, device);
        register_extra(gpu_store);
    })
}

/// The scene's meshes as each frame's ray-tracing input, on a device with
/// ray queries: the TLAS (and its instances' surfaces) the GI probes' mesh
/// tracer traces. A partial projection: what it cannot represent (foliage,
/// masked or blended materials, ...) is left out, so the probes see past it.
/// `HELIO_SCENE_RAYS=off` publishes none (for A/B: no mesh GI).
pub struct SceneRays {
    projection: Option<helio_mesh_host::ray_tracing::SceneDbRayTracing>,
    failed: bool,
}

impl SceneRays {
    pub fn new(device: &Arc<wgpu::Device>, queue: &Arc<wgpu::Queue>) -> Self {
        let projection = device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
            .then_some(())
            .filter(|_| std::env::var("HELIO_SCENE_RAYS").as_deref() != Ok("off"))
            .map(|_| {
                helio_mesh_host::ray_tracing::SceneDbRayTracing::partial(
                    device.clone(),
                    queue.clone(),
                )
            });
        Self {
            projection,
            failed: false,
        }
    }

    /// Traces `runtime`'s virtual-geometry instances through their assets'
    /// proxies (`SceneDbRayTracing::with_virtual_geometry`);
    /// `HELIO_VG_RAYS=off` leaves them out, for A/B.
    pub fn with_virtual_geometry(mut self, runtime: helio_vg_stream::VgRuntime) -> Self {
        if std::env::var("HELIO_VG_RAYS").as_deref() != Ok("off") {
            self.projection = self.projection.map(|p| p.with_virtual_geometry(runtime));
        }
        self
    }

    /// The virtual-geometry proxies' counters.
    pub fn vg_stats(&self) -> helio_mesh_host::ray_proxies::VgRayStats {
        self.projection
            .as_ref()
            .map(|p| p.vg_stats())
            .unwrap_or_default()
    }

    /// Publishes this frame's to `renderer`: after flushing SceneDB, before
    /// rendering.
    pub fn publish(&mut self, world: &World, renderer: &mut Renderer) {
        let Some(projection) = &mut self.projection else {
            return;
        };
        match projection.prepare(world) {
            Ok(_) => projection.publish(renderer),
            Err(error) => {
                if !std::mem::replace(&mut self.failed, true) {
                    log::warn!("scene rays: {error}");
                }
            }
        }
    }
}

/// Frames captured for a render regression case (`HELIO_CAPTURE`): Helio's
/// `helio_capture`, the one capture every plugin's examples share.
pub use helio_capture::SurfaceCapture;

/// A directional light shining along `direction` (a scene's sun: the sky
/// takes the scene's first directional light as its sun). Requests shadows
/// (`shadow_index: 0`) so `ShadowMatrixPass`'s GPU residency allocator assigns
/// cascades whenever a shadow atlas is built (no-ray-query tier, analytic
/// direct lighting, or a pass reading `SHADOW_ATLAS`); on the ray tier with
/// `Resampled` direct lighting the atlas is omitted altogether.
pub fn directional_light(direction: [f32; 3], color: [f32; 3], intensity: f32) -> GpuLight {
    GpuLight {
        position_range: [0.0, 0.0, 0.0, f32::MAX],
        direction_outer: [direction[0], direction[1], direction[2], 0.0],
        color_intensity: [color[0], color[1], color[2], intensity],
        shadow_index: 0,
        light_type: LightType::Directional as u32,
        inner_angle: 0.0,
        _pad: 0,
        ..Default::default()
    }
}

/// Insert the scene's atmosphere: Earth's air, its Rayleigh scattering
/// tinted towards `tint` (each channel scaled by `tint` over its largest
/// channel). The sky is scene content too: the renderer only receives the
/// keyed SceneDB buffer, and the scene's first directional light is its sun;
/// without one the sky is black.
pub fn spawn_sky(world: &mut World, tint: [f32; 3]) -> Entity {
    let mut sky = AtmosphereComponent::from(helio_pass_sky::AtmosphereRow::earth());
    let peak = tint[0].max(tint[1]).max(tint[2]).max(f32::EPSILON);
    for (scattering, channel) in sky.rayleigh_scattering.iter_mut().zip(tint) {
        *scattering *= channel / peak;
    }
    let entity = world.spawn();
    world.insert(entity, sky);
    entity
}

/// Spawn the atmosphere shared by the indoor-cathedral demo family: a dim,
/// blue-tinted air.
pub fn spawn_indoor_cathedral_sky(world: &mut World) -> Entity {
    spawn_sky(world, [0.05, 0.05, 0.1])
}

// ── The lighting plugins ─────────────────────────────────────────────────

/// The GI and sky plugins' features (Helio's presets list neither: both are
/// Pulsar plugins').
pub fn features() -> helio_feature_api::FeatureSet {
    helio_feature_api::FeatureSet::new()
        .with(helio_pass_sky::SkyFeature)
        .with(helio_pass_gi::GiFeature)
}

/// The deferred preset with the lighting plugins' features.
/// GI's settings `settings` with an A/B run's choices over them
/// (`helio_pass_gi::GiSettings::with_choices`): `HELIO_GI_<KEY>`, the `gi`
/// group's setting in capitals (`HELIO_GI_QUALITY=probes`,
/// `HELIO_GI_RADIANCE_CACHE_CELL_ANGLE=80`,
/// `HELIO_GI_REFLECTIONS=off`).
pub fn gi_settings(settings: helio_pass_gi::GiSettings) -> helio_pass_gi::GiSettings {
    settings
        .with_choices(|key| std::env::var(format!("HELIO_GI_{}", key.to_ascii_uppercase())).ok())
}

/// The lights' direct pass's settings with an A/B run's choices over the
/// defaults (`helio_light_api::DirectSettings::with_choices`):
/// `HELIO_DIRECT_<KEY>` (`HELIO_DIRECT_CANDIDATES=16`).
pub fn direct_settings() -> helio_light_api::DirectSettings {
    helio_light_api::DirectSettings::default().with_choices(|key| {
        std::env::var(format!("HELIO_DIRECT_{}", key.to_ascii_uppercase())).ok()
    })
}

pub fn preset() -> helio_presets::PresetGraph {
    helio_mesh_host::presets::with(helio_presets::Preset::Deferred, &features())
}

/// `HELIO_REFERENCE_DUMP=<prefix>`, before each frame: asks for the real-time
/// scene colour the frame before `capture` takes its picture (the reference's
/// view shown), and writes both at the picture ([`dump_reference`]).
pub fn reference_dump(renderer: &helio::Renderer, capture: &SurfaceCapture) {
    let Ok(prefix) = std::env::var("HELIO_REFERENCE_DUMP") else {
        return;
    };
    if capture.upcoming() + 1 == capture.at() {
        if let Some(reference) = renderer.offered(helio_pass_reference::REFERENCE_HANDLE) {
            reference.request_snapshot();
        }
    }
    if capture.upcoming() == capture.at() {
        dump_reference(renderer, &prefix);
    }
}

/// Writes the reference path tracer's image (`<prefix>_reference.f32`, its
/// indirect diffuse `_diffuse.f32`) and the real-time snapshot
/// (`_realtime.f32`, when taken), each `width`, `height` (u32) then RGBA
/// f32 a pixel (the reference's sum and its count of paths): what
/// `scripts/r2/reference_compare.py` reads. Waits for the GPU: a host's
/// measurement, not a frame's work.
fn dump_reference(renderer: &helio::Renderer, prefix: &str) {
    let Some(image) = renderer
        .offered(helio_pass_reference::REFERENCE_HANDLE)
        .and_then(|reference| reference.image())
    else {
        eprintln!("[reference] no reference image: show debug view 62 or 63");
        return;
    };
    match image.write(renderer.device(), renderer.queue(), prefix) {
        Ok(paths) => {
            for path in paths {
                println!("[reference] {} frames -> {path}", image.frames);
            }
        }
        Err(error) => eprintln!("[reference] dump failed: {error}"),
    }
}
