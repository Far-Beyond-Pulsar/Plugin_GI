//! Indirect diffuse at a pixel (`gi_gather.wgsl`, README.md "The pixels'
//! gather"; Helio's `docs/architecture/rendering.md`, section 5): one ray a
//! block of internal pixels from the G-buffer's surface, its hit lit from the
//! frame's radiance cache, and what the frame's lamps light close by, found
//! from the lamps, written as the frame's denoiser's irradiance signal, which
//! the resolve turns into the frame's indirect diffuse. Frame contracts only:
//! the G-buffer, ray streams, the frame's light samplers and light tree, the
//! radiance cache, the frame's history, the denoiser.
//!
//! [`GiGatherPass`]: the near field at every pixel (occlusion within a
//! block's footprint, the horizon over the depth buffer), each traced texel's
//! ray into the stream [`pixel_stream`], one texel in [`RETRACE_PERIOD`]'s
//! previous ray again, further rays for the texels that see a surface no
//! texel saw last frame, and the lamps' own rays. The tracers answer;
//! [`GiGatherHitsPass`]: each hit's light from the cache, and where the
//! cache has none a light query (the light batch `gi_pixels`) for the hit's
//! own direct light.
//! The samplers answer; [`GiGatherShadowPass`]: the samples' shadow rays and
//! the texels' ways to what the lamps light (`gi_pixels_shadow`). The tracers
//! answer; [`GiGatherSignalPass`]: the re-traced rays' light now (a change
//! lowers the confidence the denoiser is given), the texels' light into the
//! signal, and what their rays teach the guide (`gi_guide.wgsl`: where the
//! light comes from in each part of the scene), which draws the next frame's.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use helio_core::graph::ports::{
    Access, Buffer, Contract, Io, Opt, Port, PortDecl, Texture, TextureType,
};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_frame_api::denoise::{self, Filtered, Signal, TraceBlock};
use helio_frame_api::gbuffer;
use helio_frame_api::history::{self, Need};
use helio_frame_api::lighting::sky::{
    sky_radiance_sampler, SKY_FRAME, SKY_FRAME_BYTES, SKY_RADIANCE, SKY_RADIANCE_SNIPPET,
    SKY_SNIPPET,
};
use helio_frame_api::rays::light_samples::{
    self, LightBatch, LightBatchBuffers, LightBatchPorts, LightPdfBatch, LightPdfBatchBuffers,
    LightPdfBatchPorts, PixelsSampled, LIGHT_TREE_INFO, LIGHT_TREE_LEAVES, LIGHT_TREE_NODES,
};
use helio_frame_api::rays::radiance_cache::{self, RadianceCacheFrame};
use helio_frame_api::rays::stream::{
    self, RayClass, Stream, StreamBuffers, StreamPorts, SurfaceDetail,
};
use helio_frame_api::sampling::HASH_SNIPPET;

use crate::{
    buffer, column, compute, entry, storage, uniform, written, FRAME_BYTES, GI_COMMON_SNIPPET,
    GI_FRAME, GI_HIT_SNIPPET, GI_PROBES, GI_RAYS_SNIPPET, GI_SAMPLE_SNIPPET, GI_TRACE, TRACE_BYTES,
};

/// What the pixels' gather traces: the block of internal pixels one ray
/// stands for, and the light samples at its hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherConfig {
    pub block: TraceBlock,
    pub hit_samples: u32,
}

impl GatherConfig {
    /// The denoiser's signal the gather writes. Few rays find what lights a
    /// place, so the filter's work accumulates in its history; the light's own
    /// edges stop it there.
    pub fn signal(&self) -> Signal {
        Signal::irradiance("gi_pixels", self.block)
            .with_confidence()
            .with_filtered_history()
    }
}

/// One texel in this many sends its previous ray again a frame: a light
/// switched on or off reaches every texel's confidence within this many
/// frames (67 ms at 60 Hz), at a quarter more rays.
pub const RETRACE_PERIOD: u32 = 4;
/// The side, in texels, of the tiles whose re-traced rays say together how much
/// their light changed (`gather_validate`).
const VALIDATE_TILE: u32 = 16;
/// The rays a texel that sees a surface new to the view takes beside its own,
/// at most: with them its first frame is worth 8 of the 32 the denoiser's
/// history holds, its noise twice a settled texel's and not 5.7 times.
const MORE_RAYS: u32 = 7;
/// The lamps' rays a frame: over the denoiser's 32 frames of history, 4096
/// directions for a lamp alone in the scene, a patch 5 cm across at a metre
/// each. Traced once for the whole view, less than a thousandth of its rays; as
/// many again for the radiance cache's cells (`gi_lamps.wgsl`).
pub(crate) const LAMP_RAYS: u32 = 128;
/// How near a surface the gather resolves occlusion (metres): its rays start
/// `gi_ray_offset` off their pixel's surface (2 mm and f32's rounding there);
/// nearer than a block's footprint, the near field resolves it at every
/// pixel. Offered as `indirect_occlusion`.
pub const OCCLUSION_START: f32 = 0.002;

/// A kept ray's bytes (`GatherKept`).
const KEPT_BYTES: u64 = 48;
/// A texel's hit light's bytes (`GatherHitLight`).
const HIT_LIGHT_BYTES: u64 = 40;

/// The stream of the pixels' rays: a traced texel's ray at its index, then
/// the re-traced ones (one texel in [`RETRACE_PERIOD`]), then the lamps',
/// then the further rays of texels new to the view.
pub fn pixel_stream(traced: [u32; 2]) -> Stream {
    Stream::new("gi_pixels", RayClass::Nearest, rows(traced))
        .with_detail(SurfaceDetail::Diffuse)
        .with_origins()
}

/// Rows of the stream for `traced` texels.
fn rows(traced: [u32; 2]) -> u32 {
    let n = traced[0] * traced[1];
    n + n.div_ceil(RETRACE_PERIOD) + LAMP_RAYS + more_rows(n)
}

/// The further rays a frame of `n` texels has rows for: as many as re-trace
/// the kept rays, so a camera move costs at most what the re-traces do, and all [`MORE_RAYS`] for each of up to one texel in 28.
fn more_rows(n: u32) -> u32 {
    n.div_ceil(RETRACE_PERIOD)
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
const GATHER_PREVIOUS: Contract<Buffer> = column("gi_gather_previous", KEPT_BYTES);
const GATHER_KEPT: Contract<Buffer> = column("gi_gather_kept", KEPT_BYTES);
const GATHER_TEXELS: Contract<Buffer> = column("gi_gather_texels", 16);
const GATHER_HIT_LIGHT: Contract<Buffer> = column("gi_gather_hit_light", HIT_LIGHT_BYTES);
const GATHER_EMISSION: Contract<Buffer> = column("gi_gather_emission", 8);
/// Where the light comes from in each part of the scene (`gi_guide.wgsl`),
/// learned from the texels' rays and kept across frames: the scene's, not a
/// view's (its cells are keyed by their world place).
const GATHER_GUIDE: Contract<Buffer> = column("gi_gather_guide", GUIDE_CELL_BYTES);
/// `GuideCell`'s bytes, the cells the guide holds (`GUIDE_CELLS`) and its rows:
/// theirs and the scene's (`GUIDE_SCENE`).
pub(crate) const GUIDE_CELL_BYTES: u64 = 276;
pub(crate) const GUIDE_CELLS: u32 = 8192;
pub(crate) const GUIDE_CELL_ROWS: u64 = GUIDE_CELLS as u64 + 1;
/// `GuideTold`'s bytes: what a frame's texels tell a cell.
pub(crate) const GUIDE_TOLD_BYTES: u64 = 140;
/// `GatherNew`'s bytes before its texels.
const NEW_TEXELS_HEAD: u64 = 16;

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
    retrace: [u32; 4],
    forward: [f32; 4],
    eye: [f32; 4],
    previous_eye: [f32; 4],
    more: [u32; 4],
}

const GATHER_FRAME_BYTES: u64 = std::mem::size_of::<GpuGatherFrame>() as u64;

const HAS_PREVIOUS: u32 = 1;
const TAGS: u32 = 4;
const PIXELS_SAMPLED: u32 = 8;

/// The snippets `gi_gather.wgsl` is built with.
pub(crate) const SNIPPETS: [helio_core::shader::ShaderSnippet; 25] = [
    HASH_SNIPPET,
    SKY_SNIPPET,
    SKY_RADIANCE_SNIPPET,
    stream::SNIPPET,
    stream::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::BSDF_SNIPPET,
    helio_frame_api::lighting::INDIRECT_DIFFUSE_SNIPPET,
    light_samples::SNIPPET,
    light_samples::RECORDS_SNIPPET,
    light_samples::TREE_SNIPPET,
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
    GI_GUIDE_SNIPPET,
    GI_GUIDE_LEARN_SNIPPET,
    crate::GI_LAMPS_SNIPPET,
    crate::GI_LAMPS_LIT_SNIPPET,
];

/// The guide's WGSL (`gi_guide.wgsl`, `//!use gi_guide`), and what teaches it
/// (`gi_guide_learn.wgsl`).
const GI_GUIDE_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use gi_guide", "../shaders/gi_guide.wgsl");
const GI_GUIDE_LEARN_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use gi_guide_learn", "../shaders/gi_guide_learn.wgsl");

fn module(device: &wgpu::Device) -> wgpu::ShaderModule {
    helio_core::shader::module_with(
        device,
        "GI gather",
        helio_core::include_wgsl!("../shaders/gi_gather.wgsl"),
        &SNIPPETS,
    )
}

/// The same shader without fast math, for the kernels it makes wrong on Metal:
/// with it, `gather_shadow` lit a lamp's surroundings up to 1.8 times too much.
fn exact_module(device: &wgpu::Device) -> wgpu::ShaderModule {
    helio_core::shader::module_exact_with(
        device,
        "GI gather shadow",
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

/// Texels of words: the shading normals and the drawn faces ([`history::FACE`]).
pub(crate) fn uint_texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        ..texture(binding)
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
        uint_texture(3),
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
/// surface tags if any (the ORM stands in, unread, where none).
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

/// A view's kept rays (held across frames: by view id, as the denoiser and
/// the history keep theirs).
struct GatherView {
    id: u32,
    used: u64,
    size: [u32; 2],
    /// The texels' rays, twice: this frame's are `latest`, the previous
    /// frame's the other.
    kept: [wgpu::Buffer; 2],
    latest: usize,
    /// A texel's further rays, confidence and previous texel (`texels`).
    texels: wgpu::Buffer,
    /// The texels new to the view (`GatherNew`).
    new_texels: wgpu::Buffer,
    /// The view rendered its previous frame at this size.
    primed: bool,
    /// The frame's origin when it last rendered, and its eye in that
    /// frame's space.
    origin: DVec3,
    eye: glam::Vec3,
}

/// Views a gather keeps rays for at once.
const MAX_VIEWS: usize = 8;

/// The pins of [`GiGatherPass`].
#[derive(Clone, Copy)]
struct GatherPorts {
    gbuffer: GBufferIn,
    face: Port<Texture>,
    pixels: Port<Texture>,
    frame: Port<Buffer>,
    previous: Port<Buffer>,
    kept: Port<Buffer>,
    texels: Port<Buffer>,
    near: Port<Texture>,
    guide: Port<Buffer>,
    tree: LampPorts,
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
    more_header_pipeline: helio_core::shader::DeferredCompute,
    more_pipeline: helio_core::shader::DeferredCompute,
    lamps_pipeline: helio_core::shader::DeferredCompute,
    guide: wgpu::Buffer,
    no_tree: wgpu::Buffer,
    stats_buffer: wgpu::Buffer,
    cache: helio_core::gpu_cache::GpuCache,
    /// Whether the view's pixels sample the lights their rays meet.
    pixels_sampled: PixelsSampled,
}

impl GiGatherPass {
    /// The bindings of the passes that send the texels' rays.
    pub(crate) fn rays_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        let mut entries = surface_entries().to_vec();
        entries.extend([
            storage(7, false),
            storage(8, true),
            storage(10, false),
            texture(14),
            storage(38, false),
            storage(40, false),
            uint_texture(46),
            storage(47, false),
            storage(48, false),
            storage(52, false),
        ]);
        entries.extend(LampPorts::entries());
        entries
    }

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
            uint_texture(46),
        ]);
        let near_layout = layout(device, "GI gather near", &near);
        let rays_layout = layout(device, "GI gather rays", &Self::rays_entries());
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
        let rays_pipeline_layout = crate::pipeline_layout(device, "GI gather rays", &rays_layout);
        let constants =
            stats.slot_constants(&[("GATHER_RAYS_STAT", &format!("rays.{}", stream.name))]);
        let [rays_pipeline, more_header_pipeline, more_pipeline, lamps_pipeline] = [
            "gather_rays",
            "gather_more_header",
            "gather_more",
            "gather_lamps",
        ]
        .map(|entry| compute(device, &module, &rays_pipeline_layout, entry, &constants));
        let mut io = Io::default();
        let ports = GatherPorts {
            face: io.read(history::FACE.name, history::FACE),
            pixels: io.read("history_pixels", history::PIXELS),
            gbuffer: GBufferIn::declare(&mut io),
            frame: io.publish("gi_gather_frame", GATHER_FRAME),
            previous: io.publish("gi_gather_previous", GATHER_PREVIOUS),
            kept: io.publish("gi_gather_kept", GATHER_KEPT),
            texels: io.publish("gi_gather_texels", GATHER_TEXELS),
            near: io.publish("near_field", near_field()),
            guide: io.publish("gi_gather_guide", GATHER_GUIDE),
            tree: LampPorts::declare(&mut io),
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
            more_header_pipeline,
            more_pipeline,
            lamps_pipeline,
            guide: buffer(
                device,
                "GI gather guide",
                GUIDE_CELL_ROWS * GUIDE_CELL_BYTES,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            ),
            no_tree: no_tree(device),
            stats_buffer: stats.buffer().clone(),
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
            kept: [0, 1].map(|_| buffer(device, "GI gather kept rays", n * KEPT_BYTES, usage)),
            latest: 0,
            texels: buffer(device, "GI gather texels", n * 16, usage),
            new_texels: buffer(
                device,
                "GI gather new texels",
                NEW_TEXELS_HEAD + n * 4,
                usage | wgpu::BufferUsages::COPY_DST,
            ),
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
        // Each view's kept rays are remade at its next frame's size.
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
        // previous eye, from which the previous rays start, in this frame's
        // space.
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
        let first_lamp = n + retraced;
        let count = first_lamp + LAMP_RAYS;
        stream::set_count(ctx.queue, &self.header, count);
        self.stats.add(self.stat, u64::from(count));
        let p = ctx.camera_data.proj;
        let flags = (u32::from(has_previous) * HAS_PREVIOUS)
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
            retrace: [RETRACE_PERIOD, phase, first_lamp, 0],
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
            more: [count, more_rows(n), MORE_RAYS, 0],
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
        let pixels = ctx.view(self.io.pixels);
        let Some((_, near, _)) = &self.near else {
            return Ok(());
        };
        let stream = Stream {
            capacity: self.rows,
            ..self.stream
        };
        let rays = &*self.rays.insert(StreamBuffers::of_frame(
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
        let tree = self.io.tree.read(ctx, &self.no_tree);
        let view = &mut self.views[index];
        let tags = g.tags.as_ref().unwrap_or(&g.orm);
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
                    &[
                        s0,
                        s1,
                        s2,
                        s3,
                        s4,
                        entry(7, &rays.rays),
                        entry(8, &view.kept[view.latest ^ 1]),
                        entry(10, &view.texels),
                        view_entry(14, &pixels),
                        entry(38, &self.stats_buffer),
                        entry(40, rays.origins.as_ref().expect("gi_pixels has origins")),
                        view_entry(46, &face),
                        entry(47, &view.new_texels),
                        entry(48, &rays.header),
                        entry(52, &self.guide),
                    ][..],
                    &bind_tree(&tree)[..],
                ]
                .concat(),
            },
        );
        let traced = [self.gpu.size[2], self.gpu.size[3]];
        let mut cmds = ctx.graphics_cmds();
        rays.clear(&mut cmds);
        // No new texel yet.
        cmds.clear_buffer(&view.new_texels, 0, Some(NEW_TEXELS_HEAD));
        // A GPU scope a stage: the near field (a pixel), the rays (a texel,
        // then a further row).
        dispatch(
            ctx,
            &mut cmds,
            "GI gather: near field",
            &near_group,
            &[(
                &self.near_pipeline,
                Groups::Of([size[0].div_ceil(8), size[1].div_ceil(8)]),
            )],
        );
        let texel_groups = Groups::Of([traced[0].div_ceil(8), traced[1].div_ceil(8)]);
        let stages = [
            (&self.lamps_pipeline, Groups::Of(stream_rows(LAMP_RAYS))),
            (&self.rays_pipeline, texel_groups),
            (&self.more_header_pipeline, Groups::Of([1, 1])),
            (
                &self.more_pipeline,
                Groups::Of(stream_rows(self.gpu.more[1])),
            ),
        ];
        dispatch(ctx, &mut cmds, "GI gather: rays", &rays_group, &stages);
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
        ports.publish_buffer(self.io.guide, &self.guide);
        ports.publish_buffer(self.io.previous, &view.kept[view.latest ^ 1]);
        ports.publish_buffer(self.io.kept, &view.kept[view.latest]);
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

/// The frame's light tree as the lamps' rays read it (49..51 of
/// `gi_gather.wgsl`, `gi_cache.wgsl` and `gi_light.wgsl`): its nodes, leaves and counts.
#[derive(Clone, Copy)]
pub(crate) struct LampPorts([Opt<Buffer>; 3]);

impl LampPorts {
    pub(crate) fn declare(io: &mut Io) -> Self {
        Self([LIGHT_TREE_NODES, LIGHT_TREE_LEAVES, LIGHT_TREE_INFO].map(|c| io.maybe(c.name, c)))
    }

    pub(crate) fn entries() -> [wgpu::BindGroupLayoutEntry; 3] {
        [storage(49, true), storage(50, true), storage(51, true)]
    }

    /// The tree's buffers, or `none` where the frame has no tree (no light
    /// of any kind to ask for: zeroed, it has no lamps).
    pub(crate) fn read(&self, ctx: &PassContext, none: &wgpu::Buffer) -> [wgpu::Buffer; 3] {
        self.0
            .map(|port| ctx.try_buffer(port).unwrap_or_else(|| none.clone()))
    }
}

/// What stands in for the light tree's buffers where there is none.
pub(crate) fn no_tree(device: &wgpu::Device) -> wgpu::Buffer {
    let bytes = light_samples::LightTreeInfo::BYTES.max(light_samples::LightTreeNode::BYTES);
    buffer(
        device,
        "GI gather no light tree",
        bytes,
        wgpu::BufferUsages::STORAGE,
    )
}

pub(crate) fn bind_tree(tree: &[wgpu::Buffer; 3]) -> [wgpu::BindGroupEntry<'_>; 3] {
    [
        entry(49, &tree[0]),
        entry(50, &tree[1]),
        entry(51, &tree[2]),
    ]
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

/// A dispatch's workgroups: a count, or a stream's own rows from its header.
#[derive(Clone, Copy)]
pub(crate) enum Groups<'a> {
    Of([u32; 2]),
    Header(&'a wgpu::Buffer),
}

/// One compute pass of `groups` workgroups a pipeline, in a GPU scope.
pub(crate) fn dispatch(
    ctx: &mut PassContext,
    cmds: &mut helio_core::CommandRecorder<'_>,
    scope: &'static str,
    group: &wgpu::BindGroup,
    stages: &[(&helio_core::shader::DeferredCompute, Groups)],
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
            match groups {
                Groups::Of([x, y]) => pass.dispatch_workgroups(*x, *y, 1),
                Groups::Header(header) => pass.dispatch_workgroups_indirect(header, 0),
            }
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
    header: Port<Buffer>,
    rays: Port<Buffer>,
    hits: Port<Buffer>,
    surfaces: Port<Buffer>,
    lit: HitPorts,
    tree: LampPorts,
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
    batch: LightBatch,
    pdf_batch: LightPdfBatch,
    hit_samples: u32,
    light_header: wgpu::Buffer,
    pdf_header: wgpu::Buffer,
    /// This frame's rows.
    rows: Option<HitRows>,
    answer: AnswerWord,
    lighting: HitLighting,
    no_tree: wgpu::Buffer,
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
        entries.extend(LampPorts::entries());
        entries
    }

    #[expect(clippy::too_many_arguments)]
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
            header: io.optional(stream.header, stream.header_contract()),
            rays: io.optional(stream.rays, stream.rays_contract()),
            hits: io.optional(stream.hits, stream.hits_contract()),
            surfaces: optional_surfaces(&mut io, &stream),
            lit: HitPorts::declare(&mut io, true),
            tree: LampPorts::declare(&mut io),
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
            no_tree: no_tree(device),
            cache: helio_core::gpu_cache::GpuCache::new(),
            signal,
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
        let (Some(frame), Some(ray_header), Some(rays), Some(hits), Some(surfaces), Some(lit)) = (
            written(ctx, self.io.frame),
            written(ctx, self.io.header),
            written(ctx, self.io.rays),
            written(ctx, self.io.hits),
            written(ctx, self.io.surfaces),
            HitLighting::read(ctx, &self.io.lit),
        ) else {
            return Ok(());
        };
        let n = rows(traced_of(&self.signal, ctx));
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
            pdfs: LightPdfBatchBuffers::of_frame(ctx, &pdf_batch, &self.io.pdfs, &self.pdf_header),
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
        let tree = self.io.tree.read(ctx, &self.no_tree);
        entries.extend(bind_tree(&tree));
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
        cmds.clear_buffer(&pdfs.header, 0, None);
        pdfs.clear(&mut cmds);
        dispatch(
            ctx,
            &mut cmds,
            "GI gather: hits",
            &group,
            &[
                (&self.hits, Groups::Header(&ray_header)),
                (&self.header, Groups::Of([1, 1])),
            ],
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
    gbuffer: GBufferIn,
    frame: Port<Buffer>,
    hit_light: Port<Buffer>,
    emission: Port<Buffer>,
    header: Port<Buffer>,
    rays: Port<Buffer>,
    hits: Port<Buffer>,
    surfaces: Port<Buffer>,
    samples: Port<Buffer>,
    densities: Port<Buffer>,
    face: Port<Texture>,
    guide: Port<Buffer>,
    tree: LampPorts,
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
    no_tree: wgpu::Buffer,
    buffers: Option<StreamBuffers>,
    layout: wgpu::BindGroupLayout,
    shadow: helio_core::shader::DeferredCompute,
    header: helio_core::shader::DeferredCompute,
    stats: wgpu::Buffer,
    cache: helio_core::gpu_cache::GpuCache,
}

impl GiGatherShadowPass {
    pub(crate) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 21] {
        let [nodes, leaves, info] = LampPorts::entries();
        let [frame, cameras, depth, normal, tags] = surface_entries();
        [
            frame,
            cameras,
            depth,
            normal,
            tags,
            nodes,
            leaves,
            info,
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
            uint_texture(46),
            storage(52, false),
        ]
    }

    #[expect(clippy::too_many_arguments)]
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
        let module = exact_module(device);
        let pipeline_layout = crate::pipeline_layout(device, "GI gather shadow", &layout);
        let mut constants =
            stats.slot_constants(&[("GATHER_SHADOW_STAT", &format!("rays.{}", shadows.name))]);
        constants.push(("GATHER_LIGHTS_MET", f64::from(met)));
        let mut io = Io::default();
        let ports = ShadowPorts {
            gbuffer: GBufferIn::declare(&mut io),
            frame: io.optional("gi_gather_frame", GATHER_FRAME),
            hit_light: io.modify(
                "gi_gather_hit_light",
                GATHER_HIT_LIGHT,
                Access::StorageReadWrite,
            ),
            emission: io.optional("gi_gather_emission", GATHER_EMISSION),
            header: io.optional(rays.header, rays.header_contract()),
            rays: io.optional(rays.rays, rays.rays_contract()),
            hits: io.optional(rays.hits, rays.hits_contract()),
            surfaces: optional_surfaces(&mut io, &rays),
            samples: io.optional(batch.samples, batch.samples_contract()),
            densities: io.optional(pdf_batch.densities, pdf_batch.densities_contract()),
            face: io.read(history::FACE.name, history::FACE),
            guide: io.modify("gi_gather_guide", GATHER_GUIDE, Access::StorageReadWrite),
            tree: LampPorts::declare(&mut io),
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
            no_tree: no_tree(device),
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
            Some(ray_header),
            Some(rays),
            Some(hits),
            Some(surfaces),
            Some(samples),
            Some(pdf_densities),
            Some(guide),
        ) = (
            written(ctx, self.io.frame),
            written(ctx, self.io.hit_light),
            written(ctx, self.io.emission),
            written(ctx, self.io.header),
            written(ctx, self.io.rays),
            written(ctx, self.io.hits),
            written(ctx, self.io.surfaces),
            written(ctx, self.io.samples),
            written(ctx, self.io.densities),
            written(ctx, self.io.guide),
        )
        else {
            return Ok(());
        };
        let stream = Stream {
            capacity: shadow_stream(traced_of(&self.signal, ctx)).capacity,
            ..self.shadows
        };
        let buffers = &*self.buffers.insert(StreamBuffers::of_frame(
            ctx,
            &stream,
            &self.io.shadows,
            &self.shadow_header,
        ));
        let face = ctx.view(self.io.face);
        let g = gbuffer_views(ctx, &self.io.gbuffer);
        let tree = self.io.tree.read(ctx, &self.no_tree);
        let [nodes, leaves, info] = bind_tree(&tree);
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI gather shadow"),
                layout: &self.layout,
                entries: &[
                    nodes,
                    leaves,
                    info,
                    entry(0, &frame),
                    entry(1, ctx.camera),
                    view_entry(2, &g.depth),
                    view_entry(3, &g.normal),
                    view_entry(4, g.tags.as_ref().unwrap_or(&g.orm)),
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
                    view_entry(46, &face),
                    entry(52, &guide),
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
            &[
                (&self.shadow, Groups::Header(&ray_header)),
                (&self.header, Groups::Of([1, 1])),
            ],
        );
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        if let Some(buffers) = &self.buffers {
            buffers.publish(&self.io.shadows, ports);
        }
    }
}

/// The pins of [`GiGatherSignalPass`].
#[derive(Clone, Copy)]
struct SignalPorts {
    gbuffer: GBufferIn,
    face: Port<Texture>,
    frame: Port<Buffer>,
    previous: Port<Buffer>,
    kept: Port<Buffer>,
    texels: Port<Buffer>,
    hit_light: Port<Buffer>,
    guide: Port<Buffer>,
    rays: Port<Buffer>,
    hits: Port<Buffer>,
    surfaces: Port<Buffer>,
    shadow_hits: Port<Buffer>,
    lit: HitPorts,
    signal: [Port<Texture>; 2],
}

/// The re-traced rays' light now, and each texel's light into the signal
/// (module docs, `gather_validate`, `gather_signal`).
pub struct GiGatherSignalPass {
    decls: Vec<PortDecl>,
    io: SignalPorts,
    signal: Signal,
    answer: AnswerWord,
    outputs: Option<([wgpu::Texture; 2], [wgpu::TextureView; 2], [u32; 2])>,
    lighting: HitLighting,
    layout: wgpu::BindGroupLayout,
    validate: helio_core::shader::DeferredCompute,
    write: helio_core::shader::DeferredCompute,
    guide: [helio_core::shader::DeferredCompute; 3],
    /// What the frame's texels tell the guide's cells (`GuideTold`), this
    /// pass's alone.
    told: wgpu::Buffer,
    cache: helio_core::gpu_cache::GpuCache,
}

impl GiGatherSignalPass {
    fn new(
        device: &wgpu::Device,
        signal: Signal,
        stream: Stream,
        shadows: Stream,
        answer: AnswerWord,
    ) -> Self {
        let mut entries = surface_entries().to_vec();
        entries.extend([
            storage(8, true),
            storage(9, false),
            storage(10, false),
            storage(11, true),
            storage(12, true),
            storage_texture(15, wgpu::TextureFormat::Rgba16Float),
            storage_texture(16, wgpu::TextureFormat::Rgba16Float),
            uniform(17, 16),
            storage(26, true),
            storage(30, false),
            storage(34, true),
            uint_texture(46),
            storage(52, false),
            storage(53, false),
        ]);
        entries.extend(HitLighting::entries());
        let layout = layout(device, "GI gather signal", &entries);
        let module = module(device);
        let pipeline_layout = crate::pipeline_layout(device, "GI gather signal", &layout);
        let pipeline = |entry: &str| compute(device, &module, &pipeline_layout, entry, &[]);
        let mut io = Io::default();
        let written = Access::StorageReadWrite;
        let ports = SignalPorts {
            gbuffer: GBufferIn::declare(&mut io),
            face: io.read(history::FACE.name, history::FACE),
            frame: io.optional("gi_gather_frame", GATHER_FRAME),
            previous: io.optional("gi_gather_previous", GATHER_PREVIOUS),
            kept: io.modify("gi_gather_kept", GATHER_KEPT, written),
            texels: io.modify("gi_gather_texels", GATHER_TEXELS, written),
            hit_light: io.optional("gi_gather_hit_light", GATHER_HIT_LIGHT),
            guide: io.modify("gi_gather_guide", GATHER_GUIDE, written),
            rays: io.optional(stream.rays, stream.rays_contract()),
            hits: io.optional(stream.hits, stream.hits_contract()),
            surfaces: optional_surfaces(&mut io, &stream),
            shadow_hits: io.optional(shadows.hits, shadows.hits_contract()),
            lit: HitPorts::declare(&mut io, false),
            signal: [0, 1].map(|i| io.publish(signal.input(i).name, signal.input(i))),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            validate: pipeline("gather_validate"),
            write: pipeline("gather_signal"),
            guide: ["gather_guide", "gather_guide_boards", "gather_guide_take"].map(pipeline),
            told: buffer(
                device,
                "GI gather guide told",
                GUIDE_CELL_ROWS * GUIDE_TOLD_BYTES,
                wgpu::BufferUsages::STORAGE,
            ),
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
            Some(previous),
            Some(kept),
            Some(texels),
            Some(hit_light),
            Some(guide),
            Some(rays),
            Some(hits),
            Some(surfaces),
            Some(shadow_answers),
            Some(lit),
        ) = (
            written(ctx, self.io.frame),
            written(ctx, self.io.previous),
            written(ctx, self.io.kept),
            written(ctx, self.io.texels),
            written(ctx, self.io.hit_light),
            written(ctx, self.io.guide),
            written(ctx, self.io.rays),
            written(ctx, self.io.hits),
            written(ctx, self.io.surfaces),
            written(ctx, self.io.shadow_hits),
            HitLighting::read(ctx, &self.io.lit),
        )
        else {
            self.outputs = None;
            return Ok(());
        };
        let face = ctx.view(self.io.face);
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
            view_entry(4, g.tags.as_ref().unwrap_or(&g.orm)),
            entry(8, &previous),
            entry(9, &kept),
            entry(10, &texels),
            entry(11, &hits),
            entry(12, &surfaces),
            view_entry(15, signal0),
            view_entry(16, signal1),
            entry(17, &self.answer.buffer),
            entry(26, &rays),
            entry(30, &hit_light),
            entry(34, &shadow_answers),
            view_entry(46, &face),
            entry(52, &guide),
            entry(53, &self.told),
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
        let groups = Groups::Of([traced[0].div_ceil(8), traced[1].div_ceil(8)]);
        // The tiles of the re-traced rays, moved by up to a tile less a texel.
        let tiles =
            Groups::Of(traced.map(|side| (side + VALIDATE_TILE - 1).div_ceil(VALIDATE_TILE)));
        let cells = Groups::Of(stream_rows(GUIDE_CELLS));
        for (scope, stages) in [
            ("GI gather: validate", &[(&self.validate, tiles)][..]),
            ("GI gather: signal", &[(&self.write, groups)]),
            (
                "GI gather: guide",
                &self.guide.each_ref().map(|stage| (stage, cells)),
            ),
        ] {
            dispatch(ctx, &mut cmds, scope, &group, stages);
        }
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
    // A hit's light sample a row, a texel's way to what a lamp lights, and
    // the way from a lamp to a hit close to it (`lamp_near`: a hit in 32 a
    // lamp at most, so a quarter of them holds what several lamps round one
    // place ask for).
    Stream::new(
        "gi_pixels_shadow",
        RayClass::Occlusion,
        rows(traced) + rows(traced).div_ceil(4) + traced[0] * traced[1],
    )
}

/// Adds the gather's passes to the graph being built (after the G-buffer and
/// GI's update, before the resolve) and the frame's denoiser's after them;
/// what the resolve reads. `None` where the frame has no history to add
/// samples to (a host without the spine): the probes resolve alone.
///
/// The order: the rays, their tracers; the hits' light and light queries,
/// the light samplers; the shadow rays, their tracers; the signal; the
/// denoiser.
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
    let hit_samples = config.hit_samples.clamp(1, 16);
    let batch = LightBatch::new("gi_pixels", rows(traced) * hit_samples);
    let pdf_batch = LightPdfBatch::new("gi_pixels", rows(traced), stream);
    let [answers, shadow_answers] = [stream, shadows].map(|s| stream::answers(build.env, &s));
    let device = build.env.device.clone();
    let stats = build.env.stats.clone();
    let gather = GiGatherPass::new(&device, config, stream, answers.clone(), &stats)
        .with_pixels_sampled(light_samples::pixels_sampled(build.env));
    let word = |word, answers| AnswerWord::new(&gather.answer, word, answers);
    let (pixels_word, shadow_word) = (word(0, answers), word(1, shadow_answers.clone()));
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
    build.graph.add_pass(Box::new(GiGatherSignalPass::new(
        &device,
        signal,
        stream,
        shadows,
        shadow_word,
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
        assert_eq!(rows([480, 270]), 129_600 + 32_400 + LAMP_RAYS + 32_400);
    }

    #[test]
    fn the_frame_and_kept_rows_have_their_shader_layouts() {
        let source =
            helio_core::shader::resolve_with(include_str!("../shaders/gi_gather.wgsl"), &SNIPPETS);
        let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap();
        let mut layouter = wgpu::naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        for (name, bytes) in [
            ("GatherFrame", GATHER_FRAME_BYTES),
            ("GatherKept", KEPT_BYTES),
            ("GatherHitLight", HIT_LIGHT_BYTES),
            ("GuideCell", GUIDE_CELL_BYTES),
            ("GuideTold", GUIDE_TOLD_BYTES),
        ] {
            let (handle, _) = module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some(name))
                .unwrap();
            assert_eq!(u64::from(layouter[handle].size), bytes, "{name}");
        }
        // The flags and constants the shader shares with this file.
        let cells = format!("const GUIDE_CELLS: u32 = {GUIDE_CELLS}u;");
        let tile = format!("const VALIDATE_TILE: u32 = {VALIDATE_TILE}u;");
        let least = format!("const CACHE_LEAST: u32 = {}u;", crate::cache::HISTORY_MIN);
        for line in [
            cells.as_str(),
            tile.as_str(),
            least.as_str(),
            "const GATHER_HAS_PREVIOUS: u32 = 1u;",
            "const GATHER_TAGS: u32 = 4u;",
            "const GATHER_PIXELS_SAMPLED: u32 = 8u;",
        ] {
            assert!(source.contains(line), "{line}");
        }
        assert_eq!((HAS_PREVIOUS, TAGS, PIXELS_SAMPLED), (1, 4, 8));
    }

    /// The constants' derivations (module docs and rendering.md).
    #[test]
    fn the_constants_follow_their_derivations() {
        // A new texel's first frame against the denoiser's 32: twice the
        // settled noise.
        assert_eq!((32.0 / (MORE_RAYS + 1) as f32).sqrt(), 2.0);
        // The rays' start offset is `scene_surface_offset`'s constant part.
        assert_eq!(
            helio_frame_api::rays::stream::surface_offset([0.0; 3], 0.0),
            OCCLUSION_START
        );
    }

    /// A kept ray is sent again from where it left, along the same line, at
    /// any distance from the eye: its start within a hundredth of the offset
    /// a ray leaves a surface by (off by more, a hit a few offsets away is
    /// another one), its direction within the 2^-8 of the distance a re-trace
    /// allows, the cache's light as it was. Runs the gather's own functions on the GPU.
    #[test]
    fn a_kept_ray_is_the_ray_it_was_at_any_distance() {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            eprintln!("no adapter: skipped");
            return;
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        let kernel = "
@group(0) @binding(99) var<storage, read_write> kept_check_out: array<vec4<f32>>;
@compute @workgroup_size(1)
fn kept_check(@builtin(global_invocation_id) id: vec3<u32>) {
    let distance = pow(4.0, f32(id.x));
    let eye = vec3<f32>(311.7, 41.3, -870.1);
    let at = eye + normalize(vec3<f32>(0.31, -0.42, 0.85)) * distance;
    let n = normalize(vec3<f32>(0.2, 0.9, -0.3));
    let dir = normalize(vec3<f32>(0.71, 0.013, -0.33 + 0.1 * f32(id.x)));
    let k = kept_unpack(kept_pack(at, n, dir, 12.34, pack2x16float(vec2<f32>(0.625, 32.0)), eye), eye);
    kept_check_out[id.x] = vec4<f32>(
        length(k.at - at) / scene_surface_offset(at, 0.0),
        length(cross(k.dir, dir)),
        k.t,
        select(-1.0, k.cache.x, k.valid && k.cache.y == 32.0 && dot(k.normal, n) > 0.999),
    );
}
";
        let source =
            helio_core::shader::resolve_with(include_str!("../shaders/gi_gather.wgsl"), &SNIPPETS)
                + kernel;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kept ray check"),
            source: wgpu::ShaderSource::Wgsl(source),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("kept ray check"),
            layout: None,
            module: &module,
            entry_point: Some("kept_check"),
            compilation_options: Default::default(),
            cache: None,
        });
        const CASES: u64 = 8;
        const ROWS: u64 = CASES;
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
        for (k, [start, across, t, light]) in rows.into_iter().enumerate() {
            let distance = 4f32.powi(k as i32);
            eprintln!("{distance} m: start off by {start} of the offset, direction by {across}");
            assert!(start <= 0.01, "{distance} m: {start}");
            assert!(across <= 1.0 / 256.0 / 16.0, "{distance} m: {across}");
            assert_eq!((t, light), (12.34, 0.625), "{distance} m");
        }
    }
}
