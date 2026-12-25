//! Indirect diffuse at a pixel (`gi_gather.wgsl`, README.md "The pixels'
//! gather"; Helio's `docs/architecture/rendering.md`, section 5): one ray a
//! block of internal pixels from the G-buffer's surface, its hit lit from the
//! frame's radiance cache, kept in a reservoir a traced texel and reused
//! across frames and neighbours (ReSTIR GI), written as the frame's
//! denoiser's irradiance signal, which the resolve turns into the frame's
//! indirect diffuse. Frame contracts only: the G-buffer, ray streams, the
//! frame's light samplers, the radiance cache, the frame's history, the
//! denoiser.
//!
//! [`GiGatherPass`]: the near field at every pixel (occlusion within a
//! block's footprint, the horizon over the depth buffer), each traced texel's
//! ray into the stream [`pixel_stream`], and one reservoir in
//! [`RETRACE_PERIOD`] re-traced along its kept sample. The tracers answer;
//! [`GiGatherHitsPass`]: each hit's light from the cache, and where the
//! cache has none a light query (the light batch `gi_pixels`) for the hit's
//! own direct light.
//! The samplers answer; [`GiGatherShadowPass`]: the samples' shadow rays
//! (`gi_pixels_shadow`). The tracers answer; [`GiGatherShadePass`]: the
//! re-traced samples' light now (a change lowers the confidence the
//! denoiser is given), this frame's sample combined with the reservoir where
//! the pixel was (through the frame's history) and with neighbours', and a
//! visibility ray to a chosen sample another receiver took
//! (`gi_pixels_visibility`). The tracers answer; [`GiGatherSignalPass`]:
//! the estimate through it, into the signal.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use helio_core::graph::ports::{
    Access, Buffer, Contract, Io, Opt, Port, PortDecl, Ports, Texture, TextureType,
};
use helio_core::{PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::gbuffer;
use helio_frame_api::denoise::{self, Filtered, Signal, TraceBlock};
use helio_frame_api::history::{self, Need};
use helio_frame_api::lighting::sky::{
    sky_radiance_sampler, SKY_FRAME, SKY_FRAME_BYTES, SKY_RADIANCE,
    SKY_RADIANCE_SNIPPET, SKY_SNIPPET,
};
use helio_frame_api::rays::light_samples::{
    self, LightBatch, LightBatchBuffers, LightBatchPorts, LightPdfBatch, LightPdfBatchBuffers,
    LightPdfBatchPorts, PixelsSampled,
};
use helio_frame_api::rays::radiance_cache::{self, RadianceCacheFrame};
use helio_frame_api::rays::stream::{
    self, RayClass, Stream, StreamBuffers, StreamPorts, SurfaceDetail,
};
use helio_frame_api::sampling::HASH_SNIPPET;

use crate::{
    buffer, column, compute, entry, storage, uniform, written, FRAME_BYTES, GI_COMMON_SNIPPET,
    GI_FRAME, GI_HIT_SNIPPET, GI_PROBES, GI_RAYS_SNIPPET, GI_SAMPLE_SNIPPET, GI_TRACE,
    TRACE_BYTES,
};

/// What the pixels' gather traces: the block of internal pixels one ray
/// stands for, and whether its samples are reused across frames and
/// neighbours (off: one cosine-distributed ray a traced pixel, the plain
/// estimate the reservoirs are checked against).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherConfig {
    pub block: TraceBlock,
    pub reuse: bool,
    pub hit_samples: u32,
}

impl GatherConfig {
    /// The denoiser's signal the gather writes. Indirect light has no edges
    /// of its own, so the filter's work may accumulate in its history.
    pub fn signal(&self) -> Signal {
        Signal::irradiance("gi_pixels", self.block)
            .with_confidence()
            .with_filtered_history()
    }
}

/// The most samples' worth (M) a temporal reservoir keeps. A kept sample
/// stays about M + 1 frames (a new one replaces it with odds 1 in M + 1),
/// so over the denoiser's 32 frames of history a traced pixel's estimates
/// rest on at least 32 / (M + 1) independent samples: 8 keeps about four,
/// while resampling still picks among 8 samples' worth.
pub const M_CAP: f32 = 8.0;
/// One reservoir in this many is re-traced a frame: a light switched on or
/// off reaches every reservoir's confidence within this many frames (67 ms
/// at 60 Hz), at a quarter more rays.
pub const RETRACE_PERIOD: u32 = 4;
/// The spatial neighbours' radius (traced texels): the denoiser's own reach
/// at full history (its two a-trous steps of 1 and 2 blocks), so the
/// correlation reuse leaves between texels is within what the denoiser
/// averages anyway (beyond it, blotches it cannot remove).
pub const SPATIAL_RADIUS: f32 = 3.0;
/// How near a surface the gather resolves occlusion (metres): its rays start
/// `gi_ray_offset` off their pixel's surface (2 mm and f32's rounding there);
/// nearer than a block's footprint, the near field resolves it at every
/// pixel. Offered as `indirect_occlusion`.
pub const OCCLUSION_START: f32 = 0.002;

/// A reservoir's bytes (`GatherReservoir`).
pub const RESERVOIR_BYTES: u64 = 48;
/// A texel's hit light's bytes (`GatherHitLight`).
const HIT_LIGHT_BYTES: u64 = 16;

/// The stream of the pixels' rays: a traced texel's ray at its index, then
/// the re-traced samples' (one texel in [`RETRACE_PERIOD`]).
pub fn pixel_stream(traced: [u32; 2]) -> Stream {
    Stream::new("gi_pixels", RayClass::Nearest, rows(traced))
        .with_detail(SurfaceDetail::Diffuse)
        .with_origins()
}

/// Rows of the stream for `traced` texels.
fn rows(traced: [u32; 2]) -> u32 {
    let n = traced[0] * traced[1];
    n + n.div_ceil(RETRACE_PERIOD)
}

/// The re-traced texels of `n` on frame `frame`: those whose index is the
/// frame's phase modulo [`RETRACE_PERIOD`], and how many there are.
fn retrace_phase(n: u32, frame: u32) -> (u32, u32) {
    let phase = (RETRACE_PERIOD - frame % RETRACE_PERIOD) % RETRACE_PERIOD;
    let count = if phase < n {
        (n - phase).div_ceil(RETRACE_PERIOD)
    } else {
        0
    };
    (phase, count)
}

/// What moves a point of the previous frame's space (origin `previous`)
/// into this frame's (origin `now`): the previous origin minus this one,
/// composed in f64 (origins are whole 1024 m steps: exact in f32 for any
/// planet's step).
fn rebase(previous: DVec3, now: DVec3) -> glam::Vec3 {
    (previous - now).as_vec3()
}

/// Columns between the gather's passes and the resolve.
const GATHER_FRAME: Contract<Buffer> = column("gi_gather_frame", GATHER_FRAME_BYTES);
const GATHER_PREVIOUS: Contract<Buffer> = column("gi_gather_previous", RESERVOIR_BYTES);
const GATHER_RESERVOIRS: Contract<Buffer> = column("gi_gather_reservoirs", RESERVOIR_BYTES);
const GATHER_TEXELS: Contract<Buffer> = column("gi_gather_texels", 16);
const GATHER_HIT_LIGHT: Contract<Buffer> = column("gi_gather_hit_light", HIT_LIGHT_BYTES);
const GATHER_EMISSION: Contract<Buffer> = column("gi_gather_emission", 8);
const GATHER_PICKS: Contract<Buffer> = column("gi_gather_picks", 16);

/// The near field (`Rgba16Float`, internal resolution, x and y; `gather_near`).
pub const fn near_field() -> Contract<Texture> {
    Contract::texture(
        "gi_near_field",
        TextureType::internal(wgpu::TextureFormat::Rgba16Float),
    )
}

/// `GatherFrame` (gi_gather.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuGatherFrame {
    size: [u32; 4],
    info: [u32; 4],
    reuse: [f32; 4],
    forward: [f32; 4],
    eye: [f32; 4],
    previous_eye: [f32; 4],
}

const GATHER_FRAME_BYTES: u64 = std::mem::size_of::<GpuGatherFrame>() as u64;

const HAS_PREVIOUS: u32 = 1;
const REUSE: u32 = 2;
const TAGS: u32 = 4;
const PIXELS_SAMPLED: u32 = 8;

/// The snippets `gi_gather.wgsl` is built with.
pub(crate) const SNIPPETS: [helio_core::shader::ShaderSnippet; 19] = [
    HASH_SNIPPET,
    SKY_SNIPPET,
    SKY_RADIANCE_SNIPPET,
    stream::SNIPPET,
    stream::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::BSDF_SNIPPET,
    helio_frame_api::lighting::INDIRECT_DIFFUSE_SNIPPET,
    light_samples::SNIPPET,
    radiance_cache::SNIPPET,
    history::SNIPPET,
    history::SURFACE_STOPS_SNIPPET,
    history::SURFACE_SEEN_SNIPPET,
    denoise::IRRADIANCE_SNIPPET,
    helio_frame_api::reservoir::SNIPPET,
    GI_COMMON_SNIPPET,
    GI_SAMPLE_SNIPPET,
    GI_RAYS_SNIPPET,
    GI_HIT_SNIPPET,
];

fn module(device: &wgpu::Device) -> wgpu::ShaderModule {
    helio_core::shader::module_with(
        device,
        "GI gather",
        helio_core::include_wgsl!("../shaders/gi_gather.wgsl"),
        &SNIPPETS,
    )
}

fn texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
    crate::texture(binding)
}

pub(crate) fn depth_texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// The drawn faces ([`history::FACE`], 46).
fn face_texture() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        ..texture(46)
    }
}

pub(crate) fn storage_texture(
    binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

pub(crate) fn view_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

pub(crate) fn layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

/// The G-buffer's bindings every gather pipeline reads (0..5): the frame,
/// the camera, depth, normal, surface tags.
fn surface_entries() -> [wgpu::BindGroupLayoutEntry; 5] {
    [
        uniform(0, GATHER_FRAME_BYTES),
        storage(1, true),
        depth_texture(2),
        texture(3),
        texture(4),
    ]
}

/// The G-buffer's pins of the gather's passes.
#[derive(Clone, Copy)]
pub(crate) struct GBufferIn {
    pub(crate) depth: Port<Texture>,
    pub(crate) normal: Port<Texture>,
    pub(crate) orm: Port<Texture>,
    pub(crate) surface: Opt<Texture>,
}

impl GBufferIn {
    pub(crate) fn declare(io: &mut Io) -> Self {
        Self {
            depth: io.read("depth", gbuffer::DEPTH),
            normal: io.read("normal", gbuffer::NORMAL),
            orm: io.read("orm", gbuffer::ORM),
            surface: io.maybe("surface", gbuffer::SURFACE),
        }
    }
}

/// The G-buffer as the frame published it: depth, normal, ORM, and the
/// surface tags if any (the normal stands in, unread, where none).
pub(crate) struct GBuffer {
    pub(crate) depth: wgpu::TextureView,
    pub(crate) normal: wgpu::TextureView,
    pub(crate) orm: wgpu::TextureView,
    pub(crate) tags: Option<wgpu::TextureView>,
}

pub(crate) fn gbuffer_views(ctx: &PassContext, io: &GBufferIn) -> GBuffer {
    GBuffer {
        depth: ctx.view(io.depth),
        normal: ctx.view(io.normal),
        orm: ctx.view(io.orm),
        tags: ctx.try_view(io.surface),
    }
}

/// A view's reservoirs (kept across frames: by view id, as the denoiser and
/// the history keep theirs).
struct GatherView {
    id: u32,
    used: u64,
    size: [u32; 2],
    /// The two reservoir sets: this frame's is `latest`, the previous
    /// frame's the other.
    reservoirs: [wgpu::Buffer; 2],
    latest: usize,
    /// A texel's hit distance and confidences (`texels`).
    texels: wgpu::Buffer,
    /// The view rendered its previous frame at this size.
    primed: bool,
    /// The frame's origin when it last rendered, and its eye in that
    /// frame's space.
    origin: DVec3,
    eye: glam::Vec3,
}

/// Views a gather keeps reservoirs for at once.
const MAX_VIEWS: usize = 8;

/// The pins of [`GiGatherPass`].
#[derive(Clone, Copy)]
struct GatherPorts {
    gbuffer: GBufferIn,
    face: Port<Texture>,
    frame: Port<Buffer>,
    previous: Port<Buffer>,
    reservoirs: Port<Buffer>,
    texels: Port<Buffer>,
    near: Port<Texture>,
    rays: StreamPorts,
}

/// The near field and the pixels' rays (module docs): the gather's stream's
/// generator.
pub struct GiGatherPass {
    decls: Vec<PortDecl>,
    io: GatherPorts,
    config: GatherConfig,
    stream: Stream,
    answers: Arc<stream::Answers>,
    stats: helio_core::FrameStats,
    stat: helio_core::StatSlot,
    views: Vec<GatherView>,
    active: Option<usize>,
    /// The stream's header, and this frame's rows.
    header: wgpu::Buffer,
    rays: Option<StreamBuffers>,
    rows: u32,
    near: Option<(wgpu::Texture, wgpu::TextureView, [u32; 2])>,
    frame: wgpu::Buffer,
    /// `gather_answer` (`AnswerWord`): its words written by the passes
    /// that read each stream.
    answer: wgpu::Buffer,
    gpu: GpuGatherFrame,
    near_layout: wgpu::BindGroupLayout,
    rays_layout: wgpu::BindGroupLayout,
    near_pipeline: helio_core::shader::DeferredCompute,
    rays_pipeline: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
    /// Whether the view's pixels sample the lights their rays meet.
    pixels_sampled: PixelsSampled,
}

impl GiGatherPass {
    pub fn new(
        device: &wgpu::Device,
        config: GatherConfig,
        stream: Stream,
        answers: Arc<stream::Answers>,
        stats: &helio_core::FrameStats,
    ) -> Self {
        let mut near = surface_entries().to_vec();
        near.extend([
            texture(5),
            storage_texture(6, wgpu::TextureFormat::Rgba16Float),
            face_texture(),
        ]);
        let near_layout = layout(device, "GI gather near", &near);
        let mut rays = surface_entries().to_vec();
        rays.extend([storage(7, false), storage(8, false), storage(40, false)]);
        let rays_layout = layout(device, "GI gather rays", &rays);
        let module = module(device);
        // Its tile is written whole before it is read: no zeroing of the
        // workgroup's memory first (naga's is one invocation's loop).
        let near_pipeline = helio_core::shader::create_compute_pipeline_deferred(
            device,
            wgpu::ComputePipelineDescriptor {
                label: Some("gather_near"),
                layout: Some(&crate::pipeline_layout(
                    device,
                    "GI gather near",
                    &near_layout,
                )),
                module: &module,
                entry_point: Some("gather_near"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            },
        );
        let rays_pipeline = compute(
            device,
            &module,
            &crate::pipeline_layout(device, "GI gather rays", &rays_layout),
            "gather_rays",
            &[],
        );
        let mut io = Io::default();
        let ports = GatherPorts {
            face: io.read(history::FACE.name, history::FACE),
            gbuffer: GBufferIn::declare(&mut io),
            frame: io.publish("gi_gather_frame", GATHER_FRAME),
            previous: io.publish("gi_gather_previous", GATHER_PREVIOUS),
            reservoirs: io.publish("gi_gather_reservoirs", GATHER_RESERVOIRS),
            texels: io.publish("gi_gather_texels", GATHER_TEXELS),
            near: io.publish("near_field", near_field()),
            rays: stream.declare_owner(&mut io),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            config,
            answers,
            stats: stats.clone(),
            stat: stream.stat(stats),
            views: Vec::new(),
            active: None,
            header: stream::header_buffer(device, "GI gather ray header"),
            rays: None,
            rows: 0,
            near: None,
            frame: buffer(
                device,
                "GI gather frame",
                GATHER_FRAME_BYTES,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            answer: buffer(
                device,
                "GI gather answer",
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            gpu: GpuGatherFrame::default(),
            near_layout,
            rays_layout,
            near_pipeline,
            rays_pipeline,
            cache: helio_core::gpu_cache::GpuCache::new(),
            stream,
            pixels_sampled: PixelsSampled::default(),
        }
    }

    /// Whether the graph samples the frame's lights at the view's pixels.
    pub fn with_pixels_sampled(mut self, sampled: PixelsSampled) -> Self {
        self.pixels_sampled = sampled;
        self
    }

    fn view(&mut self, device: &wgpu::Device, id: u32, frame: u64, size: [u32; 2]) -> usize {
        let index = match self.views.iter().position(|v| v.id == id) {
            Some(i) => i,
            None => {
                if self.views.len() >= MAX_VIEWS {
                    let oldest = (0..self.views.len())
                        .min_by_key(|&i| self.views[i].used)
                        .unwrap();
                    self.views.swap_remove(oldest);
                }
                self.views.push(Self::new_view(device, id, [0, 0]));
                self.views.len() - 1
            }
        };
        if self.views[index].size != size {
            self.views[index] = Self::new_view(device, id, size);
        }
        self.views[index].used = frame;
        index
    }

    fn new_view(device: &wgpu::Device, id: u32, size: [u32; 2]) -> GatherView {
        let n = u64::from(size[0].max(1)) * u64::from(size[1].max(1));
        let usage = wgpu::BufferUsages::STORAGE;
        GatherView {
            id,
            used: 0,
            size,
            reservoirs: [0, 1]
                .map(|_| buffer(device, "GI gather reservoirs", n * RESERVOIR_BYTES, usage)),
            latest: 0,
            texels: buffer(device, "GI gather texels", n * 16, usage),
            primed: false,
            origin: DVec3::ZERO,
            eye: glam::Vec3::ZERO,
        }
    }
}

impl GiGatherPass {
    /// The near field as the last frame wrote it (`Rgba16Float`: x the
    /// block's mean V, y what a pixel's irradiance is multiplied by),
    /// for tests and tools that read it back.
    pub fn near_field(&self) -> Option<&wgpu::Texture> {
        self.near.as_ref().map(|(t, _, _)| t)
    }
}

impl RenderPass for GiGatherPass {
    fn name(&self) -> &'static str {
        "GIGather"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn on_resize(&mut self, _device: &wgpu::Device, _size: helio_core::graph::RenderSize) {
        // Each view's reservoirs are remade at its next frame's size.
        for view in &mut self.views {
            view.primed = false;
        }
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let size = [ctx.width.max(1), ctx.height.max(1)];
        let signal = self.config.signal();
        let traced = signal.traced_size(size);
        let id = ctx.camera_data.jitter_frame[3].to_bits();
        let index = self.view(ctx.device, id, ctx.frame_num, traced);
        self.active = Some(index);
        let view = &mut self.views[index];
        let has_previous = view.primed;
        if has_previous {
            view.latest ^= 1;
        }
        // A point of the previous frame's space is this frame's plus the
        // origin's move back (whole 1024 m steps: exact in f32): the
        // previous eye, from which the previous reservoirs hold their
        // receivers, in this frame's space.
        let eye = glam::Vec3::from_slice(&ctx.camera_data.position_near[..3]);
        let previous_eye = if has_previous {
            view.eye + rebase(view.origin, ctx.world_origin)
        } else {
            eye
        };
        view.origin = ctx.world_origin;
        view.eye = eye;
        let frame = ctx.frame_num as u32;
        let n = traced[0] * traced[1];
        let (phase, retraced) = retrace_phase(n, frame);
        self.rows = rows(traced);
        let count = n + if self.config.reuse { retraced } else { 0 };
        stream::set_count(ctx.queue, &self.header, count);
        self.stats.add(self.stat, u64::from(count));
        let p = ctx.camera_data.proj;
        let flags = (u32::from(has_previous) * HAS_PREVIOUS)
            | (u32::from(self.config.reuse) * REUSE)
            | (u32::from(self.pixels_sampled.get()) * PIXELS_SAMPLED)
            | ((self.config.hit_samples.clamp(1, 16) & 0xff) << 8);
        let forward = ctx.camera_data.forward_far;
        self.gpu = GpuGatherFrame {
            size: [size[0], size[1], traced[0], traced[1]],
            info: [
                self.config.block.side(),
                frame,
                flags,
                ctx.camera_data.view_info[3],
            ],
            reuse: [M_CAP, RETRACE_PERIOD as f32, phase as f32, SPATIAL_RADIUS],
            forward: [
                forward[0],
                forward[1],
                forward[2],
                // A pixel's width a metre of view depth (the projection's
                // vertical scale: 2 / (P[1][1] h)).
                2.0 / (p[5].abs().max(1e-12) * size[1] as f32),
            ],
            eye: [eye.x, eye.y, eye.z, 0.0],
            previous_eye: [previous_eye.x, previous_eye.y, previous_eye.z, 0.0],
        };
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.answers.begin();
        self.rays = None;
        let Some(index) = self.active else {
            return Ok(());
        };
        let g = gbuffer_views(ctx, &self.io.gbuffer);
        let size = [ctx.width.max(1), ctx.height.max(1)];
        if self.near.as_ref().is_none_or(|(_, _, s)| *s != size) {
            let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("GI near field"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = texture.create_view(&Default::default());
            self.near = Some((texture, view, size));
        }
        let face = ctx.view(self.io.face);
        let Some((_, near, _)) = &self.near else {
            return Ok(());
        };
        let stream = Stream {
            capacity: self.rows,
            ..self.stream
        };
        let rays = &*self
            .rays
            .insert(StreamBuffers::of_frame(
                ctx,
                &stream,
                &self.io.rays,
                &self.header,
            ));
        let mut gpu = self.gpu;
        if g.tags.is_some() {
            gpu.info[2] |= TAGS;
        }
        helio_core::upload::write_buffer(ctx.queue, &self.frame, 0, bytemuck::bytes_of(&gpu));
        let view = &mut self.views[index];
        let tags = g.tags.as_ref().unwrap_or(&g.normal);
        let [s0, s1, s2, s3, s4] = [
            entry(0, &self.frame),
            entry(1, ctx.camera),
            view_entry(2, &g.depth),
            view_entry(3, &g.normal),
            view_entry(4, tags),
        ];
        self.cache.end_frame();
        let near_group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI gather near"),
                layout: &self.near_layout,
                entries: &[
                    s0.clone(),
                    s1.clone(),
                    s2.clone(),
                    s3.clone(),
                    s4.clone(),
                    view_entry(5, &g.orm),
                    view_entry(6, near),
                    view_entry(46, &face),
                ],
            },
        );
        let rays_group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI gather rays"),
                layout: &self.rays_layout,
                entries: &[
                    s0,
                    s1,
                    s2,
                    s3,
                    s4,
                    entry(7, &rays.rays),
                    entry(8, &view.reservoirs[view.latest ^ 1]),
                    entry(40, rays.origins.as_ref().expect("gi_pixels has origins")),
                ],
            },
        );
        let traced = [self.gpu.size[2], self.gpu.size[3]];
        let mut cmds = ctx.graphics_cmds();
        rays.clear(&mut cmds);
        // A GPU scope a stage: the near field (a pixel), the rays (a texel).
        for (scope, group, pipeline, groups) in [
            (
                "GI gather: near field",
                &near_group,
                &self.near_pipeline,
                [size[0].div_ceil(8), size[1].div_ceil(8)],
            ),
            (
                "GI gather: rays",
                &rays_group,
                &self.rays_pipeline,
                [traced[0].div_ceil(8), traced[1].div_ceil(8)],
            ),
        ] {
            ctx.begin_gpu_scope(&mut cmds, scope);
            {
                let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(scope),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, Some(group), &[]);
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(groups[0], groups[1], 1);
            }
            ctx.end_gpu_scope(&mut cmds, scope);
        }
        view.primed = true;
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        let (Some(index), Some(rays), Some((_, near, _))) = (self.active, &self.rays, &self.near)
        else {
            return;
        };
        let view = &self.views[index];
        ports.publish_buffer(self.io.frame, &self.frame);
        ports.publish_buffer(self.io.previous, &view.reservoirs[view.latest ^ 1]);
        ports.publish_buffer(self.io.reservoirs, &view.reservoirs[view.latest]);
        ports.publish_buffer(self.io.texels, &view.texels);
        ports.publish_view(self.io.near, near);
        rays.publish(&self.io.rays, ports);
    }
}

/// One of `gather_answer`'s words (`gi_gather.wgsl`): whether every tracer
/// answered a stream in full this frame, written by the first pass that
/// reads that stream's answers, in its `execute` (after the tracers'),
/// before any of its dispatches run.
pub(crate) struct AnswerWord {
    buffer: wgpu::Buffer,
    word: u64,
    answers: Arc<stream::Answers>,
    written: Option<bool>,
}

impl AnswerWord {
    pub(crate) fn new(buffer: &wgpu::Buffer, word: u64, answers: Arc<stream::Answers>) -> Self {
        Self {
            buffer: buffer.clone(),
            word,
            answers,
            written: None,
        }
    }

    pub(crate) fn write(&mut self, queue: &wgpu::Queue) {
        let answered = self.answers.complete();
        if self.written != Some(answered) {
            helio_core::upload::write_buffer(
                queue,
                &self.buffer,
                4 * self.word,
                bytemuck::bytes_of(&u32::from(answered)),
            );
            self.written = Some(answered);
        }
    }
}

/// The pins of what lights a hit.
#[derive(Clone, Copy)]
pub(crate) struct HitPorts {
    frame: Port<Buffer>,
    probes: Port<Buffer>,
    trace: Port<Buffer>,
    sky_frame: Opt<Buffer>,
    sky_radiance: Port<Texture>,
    /// The radiance cache's frame, slots and entries.
    cache: [Port<Buffer>; 3],
}

impl HitPorts {
    /// `claims`: the pass claims cells of the cache (writes its slots and
    /// entries) rather than only reading it.
    pub(crate) fn declare(io: &mut Io, claims: bool) -> Self {
        let frame = io.optional("gi_frame", GI_FRAME);
        let probes = io.optional("gi_probes", GI_PROBES);
        let trace = io.optional("gi_trace", GI_TRACE);
        let sky_frame = io.maybe("sky_frame", SKY_FRAME);
        let sky_radiance = io.optional("sky_radiance", SKY_RADIANCE);
        let cache_frame = io.optional("radiance_cache_frame", radiance_cache::FRAME);
        let written_column = |io: &mut Io, label, contract| {
            if claims {
                io.modify(label, contract, Access::StorageReadWrite)
            } else {
                io.optional(label, contract)
            }
        };
        let slots = written_column(io, "radiance_cache_slots", radiance_cache::SLOTS);
        let entries = written_column(io, "radiance_cache_entries", radiance_cache::ENTRIES);
        Self {
            frame,
            probes,
            trace,
            sky_frame,
            sky_radiance,
            cache: [cache_frame, slots, entries],
        }
    }
}

/// What the frame holds of what lights a hit.
pub(crate) struct HitBound {
    gi: [wgpu::Buffer; 3],
    sky_frame: Option<wgpu::Buffer>,
    sky_radiance: wgpu::TextureView,
    cache: Option<[wgpu::Buffer; 3]>,
}

/// What lights a hit (18..25 and 39 of `gi_gather.wgsl`): GI's frame, its
/// probes and trace, the sky (the atmosphere's frame, its radiance table and
/// that table's sampler) and the radiance cache, with stand-ins for an
/// absent atmosphere or cache.
pub(crate) struct HitLighting {
    no_atmosphere: wgpu::Buffer,
    sky_radiance_sampler: wgpu::Sampler,
    no_cache: radiance_cache::StandIn,
}

impl HitLighting {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        Self {
            no_atmosphere: buffer(device, "GI gather no atmosphere", SKY_FRAME_BYTES, usage),
            sky_radiance_sampler: sky_radiance_sampler(device),
            no_cache: radiance_cache::stand_in(device),
        }
    }

    pub(crate) fn entries() -> [wgpu::BindGroupLayoutEntry; 9] {
        let sky = crate::sky_radiance_layout(22, 39);
        [
            uniform(18, FRAME_BYTES),
            storage(19, true),
            uniform(20, TRACE_BYTES),
            uniform(21, SKY_FRAME_BYTES),
            sky[0],
            sky[1],
            uniform(23, RadianceCacheFrame::BYTES),
            storage(24, false),
            storage(25, false),
        ]
    }

    /// The frame's inputs, or `None` before GI's update published its frame.
    pub(crate) fn read(ctx: &PassContext, ports: &HitPorts) -> Option<HitBound> {
        let (Some(frame), Some(probes), Some(trace)) = (
            written(ctx, ports.frame),
            written(ctx, ports.probes),
            written(ctx, ports.trace),
        ) else {
            return None;
        };
        let cache = match ports.cache.map(|port| written(ctx, port)) {
            [Some(f), Some(s), Some(e)] => Some([f, s, e]),
            _ => None,
        };
        Some(HitBound {
            gi: [frame, probes, trace],
            sky_frame: ctx.try_buffer(ports.sky_frame),
            sky_radiance: ctx.view(ports.sky_radiance).clone(),
            cache,
        })
    }

    pub(crate) fn bind<'a>(&'a self, held: &'a HitBound) -> [wgpu::BindGroupEntry<'a>; 9] {
        let [frame, probes, trace] = &held.gi;
        // The sky as the atmosphere publishes it, if any.
        let atmosphere = held.sky_frame.as_ref().unwrap_or(&self.no_atmosphere);
        let cache = match &held.cache {
            Some([f, s, e]) => [f, s, e],
            None => [
                &self.no_cache.frame,
                &self.no_cache.slots,
                &self.no_cache.entries,
            ],
        };
        [
            entry(18, frame),
            entry(19, probes),
            entry(20, trace),
            entry(21, atmosphere),
            wgpu::BindGroupEntry {
                binding: 22,
                resource: wgpu::BindingResource::TextureView(&held.sky_radiance),
            },
            wgpu::BindGroupEntry {
                binding: 39,
                resource: wgpu::BindingResource::Sampler(&self.sky_radiance_sampler),
            },
            entry(23, cache[0]),
            entry(24, cache[1]),
            entry(25, cache[2]),
        ]
    }
}

/// The dispatch over `n` stream rows (the frame's wrap into y), for a kernel
/// reading its row by `ray_stream_row`.
pub(crate) fn stream_rows(n: u32) -> [u32; 2] {
    let [x, y, _] = stream::groups(n);
    [x, y]
}

/// One compute pass of `groups` workgroups a pipeline, in a GPU scope.
pub(crate) fn dispatch(
    ctx: &mut PassContext,
    cmds: &mut helio_core::CommandRecorder<'_>,
    scope: &'static str,
    group: &wgpu::BindGroup,
    stages: &[(&helio_core::shader::DeferredCompute, [u32; 2])],
) {
    ctx.begin_gpu_scope(cmds, scope);
    {
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(scope),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(group), &[]);
        for (pipeline, groups) in stages {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(groups[0], groups[1], 1);
        }
    }
    ctx.end_gpu_scope(cmds, scope);
}

/// What [`GiGatherHitsPass`] writes in a frame.
struct HitRows {
    lights: LightBatchBuffers,
    pdfs: LightPdfBatchBuffers,
    hit_light: wgpu::Buffer,
    emission: wgpu::Buffer,
}

/// The pins of [`GiGatherHitsPass`].
#[derive(Clone, Copy)]
struct HitsPorts {
    frame: Port<Buffer>,
    rays: Port<Buffer>,
    hits: Port<Buffer>,
    surfaces: Port<Buffer>,
    lit: HitPorts,
    hit_light: Port<Buffer>,
    emission: Port<Buffer>,
    batch: LightBatchPorts,
    pdfs: LightPdfBatchPorts,
}

/// Each texel's hit lit: from the cache, and where it has no light a light
/// query for the hit's own direct light (module docs, `gather_hits`).
pub struct GiGatherHitsPass {
    decls: Vec<PortDecl>,
    io: HitsPorts,
    signal: Signal,
    stream: Stream,
    batch: LightBatch,
    pdf_batch: LightPdfBatch,
    hit_samples: u32,
    light_header: wgpu::Buffer,
    pdf_header: wgpu::Buffer,
    /// This frame's rows.
    rows: Option<HitRows>,
    answer: AnswerWord,
    lighting: HitLighting,
    layout: wgpu::BindGroupLayout,
    hits: helio_core::shader::DeferredCompute,
    header: helio_core::shader::DeferredCompute,
    stats: wgpu::Buffer,
    cache: helio_core::gpu_cache::GpuCache,
}

/// `gi_gather.wgsl`'s overrides of its hits' states.
const PIXEL_HIT_STATS: [&str; crate::HIT_STATES.len()] = [
    "PIXEL_HIT_STAT_0",
    "PIXEL_HIT_STAT_1",
    "PIXEL_HIT_STAT_2",
    "PIXEL_HIT_STAT_3",
    "PIXEL_HIT_STAT_4",
    "PIXEL_HIT_STAT_5",
    "PIXEL_HIT_STAT_6",
    "PIXEL_HIT_STAT_7",
    "PIXEL_HIT_STAT_8",
];

impl GiGatherHitsPass {
    pub(crate) fn layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        let mut entries = vec![
            uniform(0, GATHER_FRAME_BYTES),
            storage(11, true),
            storage(12, true),
            uniform(17, 16),
            storage(26, true),
            storage(27, false),
            storage(28, false),
            storage(30, false),
            storage(38, false),
            storage(41, false),
            storage(42, false),
            storage(44, false),
        ];
        entries.extend(HitLighting::entries());
        entries
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        signal: Signal,
        stream: Stream,
        batch: LightBatch,
        pdf_batch: LightPdfBatch,
        hit_samples: u32,
        answer: AnswerWord,
        stats: &helio_core::FrameStats,
    ) -> Self {
        let entries = Self::layout_entries();
        let layout = layout(device, "GI gather hits", &entries);
        let module = module(device);
        let pipeline_layout = crate::pipeline_layout(device, "GI gather hits", &layout);
        let constants = crate::hit_stats(stats, "pixels", &PIXEL_HIT_STATS);
        let mut io = Io::default();
        let ports = HitsPorts {
            frame: io.optional("gi_gather_frame", GATHER_FRAME),
            rays: io.optional(stream.rays, stream.rays_contract()),
            hits: io.optional(stream.hits, stream.hits_contract()),
            surfaces: optional_surfaces(&mut io, &stream),
            lit: HitPorts::declare(&mut io, true),
            hit_light: io.publish("gi_gather_hit_light", GATHER_HIT_LIGHT),
            emission: io.publish("gi_gather_emission", GATHER_EMISSION),
            batch: batch.declare_owner(&mut io),
            pdfs: pdf_batch.declare_owner(&mut io),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            hits: compute(device, &module, &pipeline_layout, "gather_hits", &constants),
            header: compute(
                device,
                &module,
                &pipeline_layout,
                "gather_hits_header",
                &constants,
            ),
            stats: stats.buffer().clone(),
            layout,
            light_header: stream::header_buffer(device, "GI gather light header"),
            pdf_header: stream::header_buffer(device, "GI gather density header"),
            rows: None,
            answer,
            lighting: HitLighting::new(device),
            cache: helio_core::gpu_cache::GpuCache::new(),
            signal,
            stream,
            batch,
            pdf_batch,
            hit_samples: hit_samples.clamp(1, 16),
        }
    }
}

impl RenderPass for GiGatherHitsPass {
    fn name(&self) -> &'static str {
        "GIGatherHits"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.answer.write(ctx.queue);
        self.rows = None;
        let (Some(frame), Some(rays), Some(hits), Some(surfaces), Some(lit)) = (
            written(ctx, self.io.frame),
            written(ctx, self.io.rays),
            written(ctx, self.io.hits),
            written(ctx, self.io.surfaces),
            HitLighting::read(ctx, &self.io.lit),
        ) else {
            return Ok(());
        };
        let traced = traced_of(&self.signal, ctx);
        let n = traced[0] * traced[1];
        let batch = LightBatch {
            capacity: n * self.hit_samples.max(1),
            ..self.batch
        };
        let pdf_batch = LightPdfBatch {
            capacity: n,
            ..self.pdf_batch
        };
        let rows = &*self.rows.insert(HitRows {
            lights: LightBatchBuffers::of_frame(ctx, &batch, &self.io.batch, &self.light_header),
            pdfs: LightPdfBatchBuffers::of_frame(
                ctx,
                &pdf_batch,
                &self.io.pdfs,
                &self.pdf_header,
            ),
            hit_light: ctx.lease_buffer(
                self.io.hit_light,
                "GI gather hit light",
                u64::from(n) * HIT_LIGHT_BYTES,
            ),
            emission: ctx.lease_buffer(
                self.io.emission,
                "GI gather hit emission",
                u64::from(n) * 8,
            ),
        });
        let HitRows {
            lights,
            pdfs,
            hit_light,
            emission,
        } = rows;
        let mut entries = vec![
            entry(0, &frame),
            entry(11, &hits),
            entry(12, &surfaces),
            entry(17, &self.answer.buffer),
            entry(26, &rays),
            entry(27, &lights.header),
            entry(28, &lights.queries),
            entry(30, hit_light),
            entry(38, &self.stats),
            entry(41, &pdfs.header),
            entry(42, &pdfs.queries),
            entry(44, emission),
        ];
        entries.extend(self.lighting.bind(&lit));
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI gather hits"),
                layout: &self.layout,
                entries: &entries,
            },
        );
        let mut cmds = ctx.graphics_cmds();
        // The batches' counts, from 0, and no samples/densities yet.
        cmds.clear_buffer(&lights.header, 0, None);
        lights.clear(&mut cmds);
        cmds.clear_buffer(&pdfs.header, 0, None);
        pdfs.clear(&mut cmds);
        dispatch(
            ctx,
            &mut cmds,
            "GI gather: hits",
            &group,
            &[(&self.hits, stream_rows(n)), (&self.header, [1, 1])],
        );
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        if let Some(rows) = &self.rows {
            ports.publish_buffer(self.io.hit_light, &rows.hit_light);
            ports.publish_buffer(self.io.emission, &rows.emission);
            rows.lights.publish(&self.io.batch, ports);
            rows.pdfs.publish(&self.io.pdfs, ports);
        }
    }
}

/// A port reading `stream`'s surface rows.
pub(crate) fn optional_surfaces(io: &mut Io, stream: &Stream) -> Port<Buffer> {
    let name = stream.surfaces.expect("a nearest stream has surfaces");
    let contract = stream
        .surfaces_contract()
        .expect("a nearest stream has surfaces");
    io.optional(name, contract)
}

/// The traced size of the frame `ctx` renders: a texel a block of
/// `signal`'s.
fn traced_of(signal: &Signal, ctx: &PassContext) -> [u32; 2] {
    signal.traced_size([ctx.width.max(1), ctx.height.max(1)])
}

/// The pins of [`GiGatherShadowPass`].
#[derive(Clone, Copy)]
struct ShadowPorts {
    frame: Port<Buffer>,
    hit_light: Port<Buffer>,
    emission: Port<Buffer>,
    rays: Port<Buffer>,
    hits: Port<Buffer>,
    surfaces: Port<Buffer>,
    samples: Port<Buffer>,
    densities: Port<Buffer>,
    shadows: StreamPorts,
}

/// Each light sample's light at its hit, waiting on a shadow ray (module
/// docs, `gather_shadow`): the shadow stream's generator.
pub struct GiGatherShadowPass {
    decls: Vec<PortDecl>,
    io: ShadowPorts,
    signal: Signal,
    shadows: Stream,
    answers: Arc<stream::Answers>,
    /// The shadow stream's header, and this frame's rows.
    shadow_header: wgpu::Buffer,
    buffers: Option<StreamBuffers>,
    layout: wgpu::BindGroupLayout,
    shadow: helio_core::shader::DeferredCompute,
    header: helio_core::shader::DeferredCompute,
    stats: wgpu::Buffer,
    cache: helio_core::gpu_cache::GpuCache,
}

impl GiGatherShadowPass {
    pub(crate) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 12] {
        [
            uniform(0, GATHER_FRAME_BYTES),
            storage(11, true),
            storage(12, true),
            storage(26, true),
            storage(29, true),
            storage(30, false),
            storage(31, false),
            storage(32, false),
            storage(33, false),
            storage(38, false),
            storage(43, true),
            storage(44, false),
        ]
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        signal: Signal,
        rays: Stream,
        shadows: Stream,
        batch: LightBatch,
        pdf_batch: LightPdfBatch,
        met: u32,
        answers: Arc<stream::Answers>,
        stats: &helio_core::FrameStats,
    ) -> Self {
        let entries = Self::layout_entries();
        let layout = layout(device, "GI gather shadow", &entries);
        let module = module(device);
        let pipeline_layout = crate::pipeline_layout(device, "GI gather shadow", &layout);
        let mut constants =
            stats.slot_constants(&[("GATHER_SHADOW_STAT", &format!("rays.{}", shadows.name))]);
        constants.push(("GATHER_LIGHTS_MET", f64::from(met)));
        let mut io = Io::default();
        let ports = ShadowPorts {
            frame: io.optional("gi_gather_frame", GATHER_FRAME),
            hit_light: io.modify(
                "gi_gather_hit_light",
                GATHER_HIT_LIGHT,
                Access::StorageReadWrite,
            ),
            emission: io.optional("gi_gather_emission", GATHER_EMISSION),
            rays: io.optional(rays.rays, rays.rays_contract()),
            hits: io.optional(rays.hits, rays.hits_contract()),
            surfaces: optional_surfaces(&mut io, &rays),
            samples: io.optional(batch.samples, batch.samples_contract()),
            densities: io.optional(pdf_batch.densities, pdf_batch.densities_contract()),
            shadows: shadows.declare_owner(&mut io),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            shadow: compute(
                device,
                &module,
                &pipeline_layout,
                "gather_shadow",
                &constants,
            ),
            header: compute(
                device,
                &module,
                &pipeline_layout,
                "gather_shadow_header",
                &constants,
            ),
            layout,
            shadow_header: stream::header_buffer(device, "GI gather shadow header"),
            buffers: None,
            stats: stats.buffer().clone(),
            cache: helio_core::gpu_cache::GpuCache::new(),
            signal,
            shadows,
            answers,
        }
    }
}

impl RenderPass for GiGatherShadowPass {
    fn name(&self) -> &'static str {
        "GIGatherShadow"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.answers.begin();
        self.buffers = None;
        let (
            Some(frame),
            Some(hit_light),
            Some(emission),
            Some(rays),
            Some(hits),
            Some(surfaces),
            Some(samples),
            Some(pdf_densities),
        ) = (
            written(ctx, self.io.frame),
            written(ctx, self.io.hit_light),
            written(ctx, self.io.emission),
            written(ctx, self.io.rays),
            written(ctx, self.io.hits),
            written(ctx, self.io.surfaces),
            written(ctx, self.io.samples),
            written(ctx, self.io.densities),
        )
        else {
            return Ok(());
        };
        let traced = traced_of(&self.signal, ctx);
        let n = traced[0] * traced[1];
        let stream = Stream {
            capacity: n,
            ..self.shadows
        };
        let buffers =
            &*self
                .buffers
                .insert(StreamBuffers::of_frame(
                    ctx,
                    &stream,
                    &self.io.shadows,
                    &self.shadow_header,
                ));
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI gather shadow"),
                layout: &self.layout,
                entries: &[
                    entry(0, &frame),
                    entry(11, &hits),
                    entry(12, &surfaces),
                    entry(26, &rays),
                    entry(29, &samples),
                    entry(30, &hit_light),
                    entry(31, &buffers.rays),
                    entry(32, &buffers.hits),
                    entry(33, &buffers.header),
                    entry(38, &self.stats),
                    entry(43, &pdf_densities),
                    entry(44, &emission),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        // The shadow stream's count, from 0.
        cmds.clear_buffer(&buffers.header, 0, None);
        dispatch(
            ctx,
            &mut cmds,
            "GI gather: shadow",
            &group,
            &[(&self.shadow, stream_rows(n)), (&self.header, [1, 1])],
        );
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        if let Some(buffers) = &self.buffers {
            buffers.publish(&self.io.shadows, ports);
        }
    }
}

/// The pins of [`GiGatherShadePass`].
#[derive(Clone, Copy)]
struct ShadePorts {
    gbuffer: GBufferIn,
    frame: Port<Buffer>,
    previous: Port<Buffer>,
    reservoirs: Port<Buffer>,
    texels: Port<Buffer>,
    hit_light: Port<Buffer>,
    pixels: Opt<Texture>,
    face: Opt<Texture>,
    rays: Port<Buffer>,
    hits: Port<Buffer>,
    surfaces: Port<Buffer>,
    shadow_hits: Port<Buffer>,
    lit: HitPorts,
    picks: Port<Buffer>,
    visibility: StreamPorts,
}

/// The re-traced samples, the temporal and spatial reuse, and the
/// visibility rays to the samples chosen (module docs): the visibility
/// stream's generator.
pub struct GiGatherShadePass {
    decls: Vec<PortDecl>,
    io: ShadePorts,
    signal: Signal,
    visibility: Stream,
    answers: Arc<stream::Answers>,
    answer: AnswerWord,
    /// The visibility stream's header, and this frame's rows and picks.
    header: wgpu::Buffer,
    rows: Option<(StreamBuffers, wgpu::Buffer)>,
    stats: helio_core::FrameStats,
    stat: helio_core::StatSlot,
    lighting: HitLighting,
    layout: wgpu::BindGroupLayout,
    validate: helio_core::shader::DeferredCompute,
    temporal: helio_core::shader::DeferredCompute,
    spatial: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
}

impl GiGatherShadePass {
    #[allow(clippy::too_many_arguments)] // The three streams it reads and writes.
    fn new(
        device: &wgpu::Device,
        signal: Signal,
        stream: Stream,
        shadows: Stream,
        visibility: Stream,
        answers: Arc<stream::Answers>,
        answer: AnswerWord,
        stats: &helio_core::FrameStats,
    ) -> Self {
        let mut entries = surface_entries().to_vec();
        entries.extend([
            storage(8, false),
            storage(9, false),
            storage(10, false),
            storage(11, true),
            storage(12, true),
            texture(14),
            uniform(17, 16),
            storage(26, true),
            storage(30, false),
            storage(34, true),
            storage(35, false),
            storage(36, false),
            storage(45, false),
            face_texture(),
        ]);
        entries.extend(HitLighting::entries());
        let layout = layout(device, "GI gather shade", &entries);
        let module = module(device);
        let pipeline_layout = crate::pipeline_layout(device, "GI gather shade", &layout);
        let pipeline = |entry: &str| compute(device, &module, &pipeline_layout, entry, &[]);
        let mut io = Io::default();
        let kept = Access::StorageReadWrite;
        let ports = ShadePorts {
            gbuffer: GBufferIn::declare(&mut io),
            frame: io.optional("gi_gather_frame", GATHER_FRAME),
            previous: io.modify("gi_gather_previous", GATHER_PREVIOUS, kept),
            reservoirs: io.modify("gi_gather_reservoirs", GATHER_RESERVOIRS, kept),
            texels: io.modify("gi_gather_texels", GATHER_TEXELS, kept),
            hit_light: io.optional("gi_gather_hit_light", GATHER_HIT_LIGHT),
            pixels: io.maybe("history_pixels", history::PIXELS),
            face: io.maybe(history::FACE.name, history::FACE),
            rays: io.optional(stream.rays, stream.rays_contract()),
            hits: io.optional(stream.hits, stream.hits_contract()),
            surfaces: optional_surfaces(&mut io, &stream),
            shadow_hits: io.optional(shadows.hits, shadows.hits_contract()),
            lit: HitPorts::declare(&mut io, false),
            picks: io.publish("gi_gather_picks", GATHER_PICKS),
            visibility: visibility.declare_owner(&mut io),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            validate: pipeline("gather_validate"),
            temporal: pipeline("gather_temporal"),
            spatial: pipeline("gather_spatial"),
            layout,
            header: stream::header_buffer(device, "GI gather visibility header"),
            rows: None,
            stats: stats.clone(),
            stat: visibility.stat(stats),
            lighting: HitLighting::new(device),
            cache: helio_core::gpu_cache::GpuCache::new(),
            signal,
            visibility,
            answers,
            answer,
        }
    }
}

impl RenderPass for GiGatherShadePass {
    fn name(&self) -> &'static str {
        "GIGatherShade"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.answers.begin();
        self.answer.write(ctx.queue);
        self.rows = None;
        let (
            Some(frame),
            Some(previous),
            Some(reservoirs),
            Some(texels),
            Some(hit_light),
            Some(pixels),
            Some(face),
            Some(rays),
            Some(hits),
            Some(surfaces),
            Some(shadow_answers),
            Some(lit),
        ) = (
            written(ctx, self.io.frame),
            written(ctx, self.io.previous),
            written(ctx, self.io.reservoirs),
            written(ctx, self.io.texels),
            written(ctx, self.io.hit_light),
            ctx.try_view(self.io.pixels),
            ctx.try_view(self.io.face),
            written(ctx, self.io.rays),
            written(ctx, self.io.hits),
            written(ctx, self.io.surfaces),
            written(ctx, self.io.shadow_hits),
            HitLighting::read(ctx, &self.io.lit),
        )
        else {
            return Ok(());
        };
        let g = gbuffer_views(ctx, &self.io.gbuffer);
        let traced = traced_of(&self.signal, ctx);
        let n = traced[0] * traced[1];
        let stream = Stream {
            capacity: n,
            ..self.visibility
        };
        let (buffers, picks) = &*self.rows.insert((
            StreamBuffers::of_frame(ctx, &stream, &self.io.visibility, &self.header),
            ctx.lease_buffer(self.io.picks, "GI gather picks", u64::from(n) * 16),
        ));
        buffers.set_count(ctx.queue, n);
        self.stats.add(self.stat, u64::from(n));
        let mut entries = vec![
            entry(0, &frame),
            entry(1, ctx.camera),
            view_entry(2, &g.depth),
            view_entry(3, &g.normal),
            view_entry(4, g.tags.as_ref().unwrap_or(&g.normal)),
            entry(8, &previous),
            entry(9, &reservoirs),
            entry(10, &texels),
            entry(11, &hits),
            entry(12, &surfaces),
            view_entry(14, &pixels),
            entry(17, &self.answer.buffer),
            entry(26, &rays),
            entry(30, &hit_light),
            entry(34, &shadow_answers),
            entry(35, picks),
            entry(36, &buffers.rays),
            entry(45, &buffers.hits),
            view_entry(46, &face),
        ];
        entries.extend(self.lighting.bind(&lit));
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI gather shade"),
                layout: &self.layout,
                entries: &entries,
            },
        );
        let groups = [traced[0].div_ceil(8), traced[1].div_ceil(8)];
        let mut cmds = ctx.graphics_cmds();
        buffers.clear(&mut cmds);
        // A GPU scope a stage (`GI gather: validate`, ...).
        for (scope, pipeline) in [
            ("GI gather: validate", &self.validate),
            ("GI gather: temporal", &self.temporal),
            ("GI gather: spatial", &self.spatial),
        ] {
            dispatch(ctx, &mut cmds, scope, &group, &[(pipeline, groups)]);
        }
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        if let Some((buffers, picks)) = &self.rows {
            ports.publish_buffer(self.io.picks, picks);
            buffers.publish(&self.io.visibility, ports);
        }
    }
}

/// The pins of [`GiGatherSignalPass`].
#[derive(Clone, Copy)]
struct SignalPorts {
    gbuffer: GBufferIn,
    frame: Port<Buffer>,
    reservoirs: Port<Buffer>,
    texels: Port<Buffer>,
    picks: Port<Buffer>,
    rays: Port<Buffer>,
    hits: Port<Buffer>,
    lit: HitPorts,
    signal: [Port<Texture>; 2],
}

/// Each texel's estimate, through its visibility ray, into the signal
/// (module docs, `gather_signal`).
pub struct GiGatherSignalPass {
    decls: Vec<PortDecl>,
    io: SignalPorts,
    signal: Signal,
    answer: AnswerWord,
    outputs: Option<([wgpu::Texture; 2], [wgpu::TextureView; 2], [u32; 2])>,
    lighting: HitLighting,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
}

impl GiGatherSignalPass {
    fn new(device: &wgpu::Device, signal: Signal, visibility: Stream, answer: AnswerWord) -> Self {
        let mut entries = surface_entries().to_vec();
        entries.extend([
            storage(9, false),
            storage(10, false),
            storage_texture(15, wgpu::TextureFormat::Rgba16Float),
            storage_texture(16, wgpu::TextureFormat::Rgba16Float),
            uniform(17, 16),
            storage(35, false),
            storage(36, false),
            storage(37, true),
        ]);
        entries.extend(HitLighting::entries());
        let layout = layout(device, "GI gather signal", &entries);
        let module = module(device);
        let pipeline_layout = crate::pipeline_layout(device, "GI gather signal", &layout);
        let mut io = Io::default();
        let ports = SignalPorts {
            gbuffer: GBufferIn::declare(&mut io),
            frame: io.optional("gi_gather_frame", GATHER_FRAME),
            reservoirs: io.optional("gi_gather_reservoirs", GATHER_RESERVOIRS),
            texels: io.optional("gi_gather_texels", GATHER_TEXELS),
            picks: io.optional("gi_gather_picks", GATHER_PICKS),
            rays: io.optional(visibility.rays, visibility.rays_contract()),
            hits: io.optional(visibility.hits, visibility.hits_contract()),
            lit: HitPorts::declare(&mut io, false),
            signal: [0, 1].map(|i| io.publish(signal.input(i).name, signal.input(i))),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            pipeline: compute(device, &module, &pipeline_layout, "gather_signal", &[]),
            layout,
            outputs: None,
            lighting: HitLighting::new(device),
            cache: helio_core::gpu_cache::GpuCache::new(),
            signal,
            answer,
        }
    }

    /// The signal's two textures as the last frame wrote them (for tests and
    /// tools that read them back): `denoise`'s inputs, a texel a block.
    pub fn signal_textures(&self) -> Option<&[wgpu::Texture; 2]> {
        self.outputs.as_ref().map(|(t, _, _)| t)
    }
}

impl RenderPass for GiGatherSignalPass {
    fn name(&self) -> &'static str {
        "GIGatherSignal"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.answer.write(ctx.queue);
        let (
            Some(frame),
            Some(reservoirs),
            Some(texels),
            Some(picks),
            Some(rays),
            Some(hits),
            Some(lit),
        ) = (
            written(ctx, self.io.frame),
            written(ctx, self.io.reservoirs),
            written(ctx, self.io.texels),
            written(ctx, self.io.picks),
            written(ctx, self.io.rays),
            written(ctx, self.io.hits),
            HitLighting::read(ctx, &self.io.lit),
        )
        else {
            self.outputs = None;
            return Ok(());
        };
        let g = gbuffer_views(ctx, &self.io.gbuffer);
        let traced = traced_of(&self.signal, ctx);
        if self.outputs.as_ref().is_none_or(|(_, _, s)| *s != traced) {
            let make = || {
                ctx.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("GI gather signal"),
                    size: wgpu::Extent3d {
                        width: traced[0],
                        height: traced[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            };
            let textures = [make(), make()];
            let views = [0, 1].map(|i| textures[i].create_view(&Default::default()));
            self.outputs = Some((textures, views, traced));
        }
        let Some((_, [signal0, signal1], _)) = &self.outputs else {
            return Ok(());
        };
        let mut entries = vec![
            entry(0, &frame),
            entry(1, ctx.camera),
            view_entry(2, &g.depth),
            view_entry(3, &g.normal),
            view_entry(4, g.tags.as_ref().unwrap_or(&g.normal)),
            entry(9, &reservoirs),
            entry(10, &texels),
            view_entry(15, signal0),
            view_entry(16, signal1),
            entry(17, &self.answer.buffer),
            entry(35, &picks),
            entry(36, &rays),
            entry(37, &hits),
        ];
        entries.extend(self.lighting.bind(&lit));
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI gather signal"),
                layout: &self.layout,
                entries: &entries,
            },
        );
        let mut cmds = ctx.graphics_cmds();
        dispatch(
            ctx,
            &mut cmds,
            "GI gather: signal",
            &group,
            &[(
                &self.pipeline,
                [traced[0].div_ceil(8), traced[1].div_ceil(8)],
            )],
        );
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        if let Some((_, views, _)) = &self.outputs {
            for (port, view) in self.io.signal.into_iter().zip(views) {
                ports.publish_view(port, view);
            }
        }
    }
}

/// The shadow rays of the pixels' hits' light samples.
fn shadow_stream(traced: [u32; 2]) -> Stream {
    Stream::new(
        "gi_pixels_shadow",
        RayClass::Occlusion,
        traced[0] * traced[1],
    )
}

/// A texel's visibility ray to the sample its reuse chose.
fn visibility_stream(traced: [u32; 2]) -> Stream {
    Stream::new(
        "gi_pixels_visibility",
        RayClass::Occlusion,
        traced[0] * traced[1],
    )
}

/// Adds the gather's passes to the graph being built (after the G-buffer and
/// GI's update, before the resolve) and the frame's denoiser's after them;
/// what the resolve reads. `None` where the frame has no history to reuse
/// samples through (a host without the spine): the probes resolve alone.
///
/// The order: the rays, their tracers; the hits' light and light queries,
/// the light samplers; the shadow rays, their tracers; the reuse and the
/// visibility rays, their tracers; the signal; the denoiser.
pub(crate) fn build(
    build: &mut helio_feature_api::NodeBuild<'_, '_>,
    config: GatherConfig,
) -> Result<Option<Filtered>, String> {
    // The gather's passes are the resolve node's private stages: none of
    // their ports is a pin.
    build.hidden(|build| add_gather(build, config))
}

fn add_gather(
    build: &mut helio_feature_api::NodeBuild<'_, '_>,
    config: GatherConfig,
) -> Result<Option<Filtered>, String> {
    if !history::request(build, Need::Pixels)? {
        log::warn!(
            "GI's pixels' gather needs the frame's history, which nothing publishes: probes only"
        );
        return Ok(None);
    }
    let signal = config.signal();
    let frame = build.env.frame;
    let traced = signal.traced_size([frame.internal_width.max(1), frame.internal_height.max(1)]);
    let stream = pixel_stream(traced);
    let shadows = shadow_stream(traced);
    let visibility = visibility_stream(traced);
    let hit_samples = config.hit_samples.clamp(1, 16);
    let batch = LightBatch::new("gi_pixels", traced[0] * traced[1] * hit_samples);
    let pdf_batch = LightPdfBatch::new("gi_pixels", traced[0] * traced[1], stream);
    let [answers, shadow_answers, visibility_answers] =
        [stream, shadows, visibility].map(|s| stream::answers(build.env, &s));
    let device = build.env.device.clone();
    let stats = build.env.stats.clone();
    let gather = GiGatherPass::new(&device, config, stream, answers.clone(), &stats)
        .with_pixels_sampled(light_samples::pixels_sampled(build.env));
    let word = |word, answers| AnswerWord::new(&gather.answer, word, answers);
    let (pixels_word, shadow_word, visibility_word) = (
        word(0, answers),
        word(1, shadow_answers.clone()),
        word(2, visibility_answers.clone()),
    );
    build.graph.add_pass(Box::new(gather));
    stream::trace(build, &stream)?;
    build.graph.add_pass(Box::new(GiGatherHitsPass::new(
        &device,
        signal,
        stream,
        batch,
        pdf_batch,
        hit_samples,
        pixels_word,
        &stats,
    )));
    light_samples::sample(build, &batch)?;
    let met = light_samples::pdf(build, &pdf_batch)?;
    build.graph.add_pass(Box::new(GiGatherShadowPass::new(
        &device,
        signal,
        stream,
        shadows,
        batch,
        pdf_batch,
        met,
        shadow_answers,
        &stats,
    )));
    stream::trace(build, &shadows)?;
    build.graph.add_pass(Box::new(GiGatherShadePass::new(
        &device,
        signal,
        stream,
        shadows,
        visibility,
        visibility_answers,
        shadow_word,
        &stats,
    )));
    stream::trace(build, &visibility)?;
    build.graph.add_pass(Box::new(GiGatherSignalPass::new(
        &device,
        signal,
        visibility,
        visibility_word,
    )));
    denoise::filter(build, &signal).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A point keeps its world place across an origin change: frame point
    /// `p` of the previous frame plus the rebase is the same world point in
    /// this frame's space, exactly, an Earth's radius from the world's zero.
    #[test]
    fn a_rebased_point_keeps_its_world_place() {
        let earth = 6_371_000.0f64;
        for (previous, now) in [
            (DVec3::ZERO, DVec3::new(1024.0, 0.0, 0.0)),
            (
                DVec3::new(earth - earth % 1024.0, 0.0, 0.0),
                DVec3::new(earth - earth % 1024.0 + 1024.0, -2048.0, 1024.0),
            ),
        ] {
            let p = glam::Vec3::new(3.25, -1.5, 700.125);
            let world = previous + p.as_dvec3();
            let moved = p + rebase(previous, now);
            assert_eq!(now + moved.as_dvec3(), world, "{previous} -> {now}");
        }
    }

    #[test]
    fn the_retraced_texels_fill_their_rows_once() {
        for n in [1u32, 5, 16, 17, 129_600] {
            let mut seen = 0;
            for frame in 0..RETRACE_PERIOD {
                let (phase, count) = retrace_phase(n, frame);
                let selected = (0..n).filter(|i| i % RETRACE_PERIOD == phase).count() as u32;
                assert_eq!(selected, count, "n {n} frame {frame}");
                // Rows n + i / period are distinct and within the stream.
                for i in (0..n).filter(|i| i % RETRACE_PERIOD == phase) {
                    assert!(n + i / RETRACE_PERIOD < n + n.div_ceil(RETRACE_PERIOD));
                }
                seen += count;
            }
            // Every texel once in a period.
            assert_eq!(seen, n);
        }
        assert_eq!(rows([480, 270]), 129_600 + 32_400);
    }

    #[test]
    fn the_frame_and_reservoir_rows_have_their_shader_layouts() {
        let source =
            helio_core::shader::resolve_with(include_str!("../shaders/gi_gather.wgsl"), &SNIPPETS);
        let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap();
        let mut layouter = wgpu::naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        for (name, bytes) in [
            ("GatherFrame", GATHER_FRAME_BYTES),
            ("GatherReservoir", RESERVOIR_BYTES),
        ] {
            let (handle, _) = module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some(name))
                .unwrap();
            assert_eq!(u64::from(layouter[handle].size), bytes, "{name}");
        }
        // The flags and constants the shader shares with this file.
        for line in [
            "const GATHER_HAS_PREVIOUS: u32 = 1u;",
            "const GATHER_REUSE: u32 = 2u;",
            "const GATHER_TAGS: u32 = 4u;",
            "const GATHER_PIXELS_SAMPLED: u32 = 8u;",
        ] {
            assert!(source.contains(line), "{line}");
        }
        assert_eq!((HAS_PREVIOUS, REUSE, TAGS, PIXELS_SAMPLED), (1, 2, 4, 8));
    }

    /// The constants' derivations (module docs and rendering.md).
    #[test]
    fn the_constants_follow_their_derivations() {
        // Four independent kept samples over the denoiser's 32 frames.
        const { assert!(32.0 / (M_CAP + 1.0) >= 3.5) };
        // The spatial radius: the denoiser's two a-trous steps of 1 and 2
        // blocks.
        assert_eq!(SPATIAL_RADIUS, 1.0 + 2.0);
        // Spatial neighbours times the M cap cover the disc's texels.
        let disc = (std::f32::consts::PI * SPATIAL_RADIUS * SPATIAL_RADIUS).round();
        assert!(4.0 * M_CAP >= disc, "{disc}");
        // The rays' start offset is `scene_surface_offset`'s constant part.
        assert_eq!(
            helio_frame_api::rays::stream::surface_offset([0.0; 3], 0.0),
            OCCLUSION_START
        );
        // The cache noise a re-traced light may show: 1 / sqrt(32).
        assert!(include_str!("../shaders/gi_gather.wgsl").contains(&format!(
            "const CACHE_NOISE: f32 = {:.8};",
            1.0f64 / 32f64.sqrt()
        )));
    }

    /// A reservoir keeps its sample's estimate at its receiver (radiance 1:
    /// pi times it, the cosine sampling's) however far the receiver is from
    /// the eye and however grazing the hit, when kept and when passed around
    /// a block's receivers frame after frame (the traced pixel's turn, the
    /// temporal reuse with no new sample): back at the first receiver its
    /// estimate is the one it started with. Hits three ray offsets away:
    /// rising from the receiver's plane at a third or a thirtieth to a step's
    /// riser facing back (a voxel step, a corner), or dipping under that
    /// plane by a thousandth or a ten-thousandth onto the plane's own face (a
    /// ray under a shading normal tilted 5 degrees from the voxel face it
    /// stands on: cosines of 1e-3 and 1e-4 at the hit). With the sample kept
    /// as a 16-bit direction and distance and a 12-bit normal, and its W
    /// taken against the values before packing, the grazing hits came back
    /// at many times their estimate (the editor's glowing discs on voxel
    /// ground); with the receiver as a direction from the eye the risers
    /// already lost theirs from 25 m (rendering.md, "Bright discs in the
    /// editor"). Runs the gather's own functions on the GPU.
    #[test]
    fn a_reservoir_keeps_its_estimate_at_any_distance_and_angle_as_it_moves() {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            eprintln!("no adapter: skipped");
            return;
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        let kernel = r"
@group(0) @binding(99) var<storage, read_write> kept_check_out: array<vec4<f32>>;

@compute @workgroup_size(1)
fn kept_check(@builtin(global_invocation_id) id: vec3<u32>) {
    let distance = 2.5 * pow(10.0, f32(id.x / 4u));
    let kind = id.x % 4u;
    let eye = vec3<f32>(0.0);
    let x = normalize(vec3<f32>(0.31, -0.42, 0.85)) * distance;
    // The surface's plane, the step's way along it and across it.
    let up = normalize(vec3<f32>(0.12, 1.0, 0.07));
    let along = normalize(cross(up, vec3<f32>(0.0, 0.0, 1.0)));
    let across = normalize(cross(along, up));
    // The shading normal, 5 degrees toward the step.
    let n = normalize(up + 0.0875 * along);
    let a = 3.0 * scene_surface_offset(x, 0.0);
    var y = x + along * a + up * a * select(0.3, 0.03, kind == 1u);
    var sn = -along;
    if kind >= 2u {
        y = x + along * a - up * a * select(1e-3, 1e-4, kind == 3u);
        sn = up;
    }
    // The traced pixel's turn: four receivers a pixel apart (a milliradian).
    let pixel = 1e-3 * distance;
    let here = res_receiver(x, n, eye);
    var f = res_sample(here, y, sn, false, eye);
    f.radiance = scene_pack_radiance(vec3<f32>(1.0));
    f.m = 1.0;
    f.weight = PI / f.geometry;
    let kept = res_unpack(res_pack(temporal_resample(f, no_res(), here, vec3<f32>(0.0), eye, 0.5, 8.0)), eye);
    let first = kept.geometry * kept.weight / PI;
    // 64 frames around the four receivers, with no new sample and with a
    // new sample of no light each frame (the sky's, M growing to 8): its
    // estimate at the first receiver each time it is back, the most and the
    // least (a sample a move lost reads 0).
    var most = array<f32, 2>(0.0, 0.0);
    var least = array<f32, 2>(1e30, 1e30);
    for (var c = 0u; c < 2u; c++) {
        var r = kept;
        for (var k = 1u; k <= 64u; k++) {
            let to = res_receiver(x + across * pixel * f32(k % 4u), n, eye);
            var dark = no_res();
            if c == 1u {
                dark = res_sample(to, up, vec3<f32>(0.0), true, eye);
                dark.m = 1.0;
                dark.weight = PI / dark.geometry;
            }
            r = res_unpack(res_pack(temporal_resample(dark, r, to, vec3<f32>(0.0), eye, 0.5, 8.0)), eye);
            if k % 4u == 0u {
                let e = r.geometry * r.weight * luminance(scene_unpack_radiance(r.radiance)) / PI;
                most[c] = max(most[c], e);
                least[c] = min(least[c], e);
            }
        }
    }
    kept_check_out[2u * id.x] = vec4<f32>(distance, first, least[0], most[0]);
    kept_check_out[2u * id.x + 1u] = vec4<f32>(least[1], most[1], 0.0, 0.0);
}
";
        let source =
            helio_core::shader::resolve_with(include_str!("../shaders/gi_gather.wgsl"), &SNIPPETS)
                + kernel;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kept reservoir check"),
            source: wgpu::ShaderSource::Wgsl(source),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("kept reservoir check"),
            layout: None,
            module: &module,
            entry_point: Some("kept_check"),
            compilation_options: Default::default(),
            cache: None,
        });
        const CASES: u64 = 16;
        const ROWS: u64 = 2 * CASES;
        let out = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: ROWS * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: ROWS * 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 99,
                resource: out.as_entire_binding(),
            }],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, Some(&group), &[]);
            pass.dispatch_workgroups(CASES as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &read, 0, ROWS * 16);
        queue.submit([encoder.finish()]);
        read.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let rows: Vec<[f32; 4]> =
            bytemuck::cast_slice(&read.slice(..).get_mapped_range().unwrap()).to_vec();
        let kinds = ["riser 1/3", "riser 1/30", "plane 1e-3", "plane 1e-4"];
        let mut failed = Vec::new();
        for (k, pair) in rows.chunks(2).enumerate() {
            let [distance, first, least, most] = pair[0];
            let [dark_least, dark_most, _, _] = pair[1];
            eprintln!(
                "{distance} m, {}: estimate over the sample's {first:.6} kept; back at its receiver {least:.6} to {most:.6}, with dark samples {dark_least:.6} to {dark_most:.6}",
                kinds[k % 4]
            );
            // Kept, the estimate is the sample's but for f32's rounding of
            // pi over the geometry term and back. Moved and back, the same
            // arithmetic on the same words: the same estimate, or none where
            // a move found the sample out of reach (a cosine f32 cannot
            // resolve there, a reservoir dropped). With samples of no light
            // the balance heuristic gives the kept one at most what it had.
            let same = |e: f32| (e - first).abs() <= 1e-5 * first || e == 0.0;
            if (first - 1.0).abs() > 1e-5
                || !same(least)
                || !same(most)
                || dark_most > first * (1.0 + 1e-5)
            {
                failed.push(format!(
                    "{distance} m {}: kept {first}, back {least}..{most}, with dark {dark_least}..{dark_most}",
                    kinds[k % 4]
                ));
            }
        }
        assert!(failed.is_empty(), "{failed:?}");
    }
}
