//! World-space diffuse global illumination (README.md): a camera-centred
//! clipmap of irradiance probes and the frame's radiance cache, kept up to
//! date by rays every kind's tracer answers, read by deferred lighting at
//! every pixel.
//!
//! GI is a consumer of the frame's ray streams
//! (`helio_frame_api::rays::stream`) and knows no kind; it publishes the
//! frame's radiance cache (`helio_frame_api::rays::radiance_cache`), where a
//! surface is lit for indirect light once for every reader. Each frame,
//! after the G-buffer phase (the frame's geometry as it was drawn):
//!
//! 1. [`GiPass`]: the probes that came into the clipmap reset, this frame's
//!    probe rays into GI's stream ([`gi_stream`]).
//! 2. [`RadianceCache`]: the cells no reader marked lately evicted, this
//!    frame's cells to light listed, their rays after the probes', and the
//!    rays that leave from the lamps for them.
//! 3. The kinds' tracers answer the stream (`stream::trace`): each ray's
//!    nearest hit and its surface.
//! 4. [`GiLightPass`]: every hit's light from the cache (a probe's hit all of
//!    it, a cache ray's hit its indirect part), the probes' hits claiming
//!    their cells only where there is no pixels' gather (`gather.rs`, the
//!    claimer otherwise); a light
//!    query at each cache ray's hit and at its cell into the cache's light
//!    batch ([`light_batch`]).
//! 5. The frame answers it (`light_samples::sample`): one light a query,
//!    chosen by the frame's light tree over every kind's lights (the sun
//!    among them) and evaluated by the kind that published it.
//! 6. [`GiShadowPass`]: each cache ray's light samples, waiting on shadow
//!    rays, into the shadow stream ([`shadow_stream`]).
//! 7. The tracers answer that (what gets through each).
//! 8. [`GiIntegratePass`]: the probes' rays' radiance into their probes.
//! 9. [`RadianceCacheFold`]: the cache rays' light into their cells.
//!
//! GI reads no light kind's rows: lights reach it as light samples.
//!
//! [`GiResolvePass`] runs before deferred lighting: the probes' irradiance at
//! every pixel (`gi_irradiance`). The clipmap is a function of the eye's
//! world position and the finest spacing alone ([`Clipmap::around`],
//! [`eye`]).

use glam::{DVec3, Vec3};
use helio_core::graph::ports::{
    Buffer, Contract, Io, Layout, Opt, Port, PortDecl, Ports, Texture, Value,
};
use helio_core::render_environment::ENVIRONMENT;
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderEnvironment, RenderPass,
    Result as HelioResult,
};
use helio_frame_api::gbuffer;
use helio_frame_api::lighting::{
    VIEW_REMAPS, VIEW_REMAPS_BYTES, VIEW_REMAP_SPACES, VIEW_REMAP_SPACES_BYTES,
};
use helio_frame_api::rays::light_samples::{LightBatch, LightPdfBatch, PixelsSampled};
use helio_frame_api::rays::radiance_cache;
use helio_frame_api::rays::stream::{
    self, RayClass, Stream, StreamBuffers, StreamPorts, SurfaceDetail,
};
use helio_frame_api::sampling::HASH_SNIPPET;
use std::collections::VecDeque;

mod air;
pub mod cache;
mod feature;
pub mod gather;
mod integrate;
mod light;
pub mod reflections;
pub mod settings;
pub use air::{GiAirPass, GI_AIR};
pub use cache::{CacheConfig, RadianceCache, RadianceCacheFold};
pub use feature::GiFeature;
pub use gather::{
    GatherConfig, GiGatherHitsPass, GiGatherPass, GiGatherShadowPass, GiGatherSignalPass,
};
pub use integrate::GiIntegratePass;
pub use light::{GiLightPass, GiShadowPass};
pub use reflections::{
    reflection_stream, GiReflectApplyPass, GiReflectBouncePass, GiReflectLightPass,
    GiReflectRaysPass, GiReflectResolvePass, GiReflectShadowPass, ReflectionConfig,
    MAX_REFLECTION_BOUNCES,
};
pub use settings::{GiQuality, GiSettings, ReflectionQuality, GI};

pub use helio_gi_api::{
    eye, frame_pace, Clipmap, GpuFrame, GpuLevel, DEFAULT_FINEST_SPACING, FRAME_BYTES,
    GI_COMMON_SNIPPET, GI_FRAME, GI_IRRADIANCE, GI_NEAR_FIELD_VIEW, GI_PROBES, GI_PROBES_VIEW,
    GI_SAMPLE_SNIPPET, LEVELS, LEVEL_PROBES, LEVEL_UPDATES, MAX_RAYS, MAX_UPDATES, PROBES,
    PROBE_WORDS, RADIANCE_CACHE_VIEW, RAYS, SIDE,
};

/// GI's rays (`SceneRay`, a row a ray): the probes' first, probe-major (64 a
/// probe in update-list order, `MAX_RAYS` at most), then the radiance
/// cache's (`CacheConfig::rays` at most, `cache::RAYS_PER_CELL` a cell), then
/// the lamps' for its cells (`gi_lamps.wgsl`, `gather::LAMP_RAYS`): the
/// nearest hit and its surface, one stream so every tracer's fixed cost a
/// stream (a dispatch a volume, a binned material pass a program) is paid
/// once. Not runs: each probe ray starts behind its probe along its own
/// direction (`gi_update.wgsl`), and a stream's runs are the whole stream's.
pub fn gi_stream(config: &GiConfig) -> Stream {
    Stream::new(
        "gi",
        RayClass::Nearest,
        MAX_RAYS + config.cache.rays + gather::LAMP_RAYS,
    )
    .with_detail(SurfaceDetail::Diffuse)
}

/// The shadow rays of GI's stream's hits: toward each cache ray's hit's
/// light sample and its cell's, and each probe ray's hit's lit on the spot,
/// as many rows as there are such rays this frame, packed from 0 (the shadow
/// pass writes the count on the GPU), at most two a cache ray and one a
/// probe ray; and toward the lamps' side of the cells' light (`gi_lamps.wgsl`):
/// one a cell, one a cache ray whose hit is close to a lamp with an extent and
/// one a lamps' ray that met what such a lamp lights.
pub fn shadow_stream(cache: &CacheConfig) -> Stream {
    Stream::new(
        "radiance_cache_shadow",
        RayClass::Occlusion,
        MAX_RAYS + 3 * cache.rays + cache.cells() + gather::LAMP_RAYS,
    )
}

/// GI's stream's hits asking the frame for one light sample each:
/// a cache ray's at its hit and at its cell, a probe ray's hit the cache has
/// no light for (lit on the spot), a lamps' ray's; as many queries as
/// that this frame, packed from 0 (the light pass writes the count on the GPU).
pub fn light_batch(cache: &CacheConfig) -> LightBatch {
    LightBatch::new(
        "radiance_cache",
        MAX_RAYS + 2 * cache.rays + gather::LAMP_RAYS,
    )
}

/// The density questions about the cache rays' and probe hits' emissions
/// (cache rays 0..cached, probe hits with emission after them): what the
/// samplers give each ray's direction, so sampled emission is counted once
/// (`gi_light.wgsl`).
pub fn pdf_batch(config: &GiConfig) -> LightPdfBatch {
    LightPdfBatch::new(
        "radiance_cache",
        MAX_RAYS + config.cache.rays,
        gi_stream(config),
    )
}

/// GI's own graph keys between its passes: this frame's update and reset
/// lists, the frame's rays (`GiTrace`), what each ray's light waits on
/// (`GiPending`) and whether anything answered.
const GI_LISTS: Contract<Buffer> = column("gi_lists", 4);
const GI_TRACE: Contract<Buffer> = column("gi_trace", TRACE_BYTES);
const GI_PENDING: Contract<Buffer> = column("gi_pending", PENDING_BYTES);
const GI_PROBE_EMISSION: Contract<Buffer> = column("gi_probe_emission", 8);
const GI_ANSWERED: Contract<Buffer> = column("gi_answered", 4);

/// `GiTrace` (`gi_rays.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuTrace {
    eye: [f32; 4],
    info: [u32; 4],
}

/// A buffer column of the plugin's own passes, `stride` bytes a row.
pub(crate) const fn column(name: &'static str, stride: u64) -> Contract<Buffer> {
    Contract::buffer(name, Layout { id: name, stride })
}

/// The buffer of a port whose producer ran this frame.
pub(crate) fn written(ctx: &PassContext, port: Port<Buffer>) -> Option<wgpu::Buffer> {
    ctx.written(port).then(|| ctx.buffer(port))
}

const TRACE_BYTES: u64 = std::mem::size_of::<GpuTrace>() as u64;
/// Bytes of a `GiPending`.
const PENDING_BYTES: u64 = 16;

/// The snippets `gi_resolve.wgsl` is built with.
const RESOLVE_SNIPPETS: [helio_core::shader::ShaderSnippet; 7] = [
    stream::SNIPPET,
    radiance_cache::SNIPPET,
    helio_frame_api::history::SNIPPET,
    helio_frame_api::history::SURFACE_STOPS_SNIPPET,
    GI_COMMON_SNIPPET,
    GI_SAMPLE_SNIPPET,
    helio_frame_api::denoise::IRRADIANCE_SNIPPET,
];

/// The first words of `gi_lists`' parts after the probes that update
/// (`GI_LIST_*`, `gi_rays.wgsl`): the probes to reset, those whose turn it is
/// and how many update.
const LIST_RESET: u32 = MAX_UPDATES;
const LIST_TURNS: u32 = LIST_RESET + PROBES;
const LIST_COUNT: u32 = LIST_TURNS + MAX_UPDATES;

/// The snippets `gi_update.wgsl` is built with.
const UPDATE_SNIPPETS: [helio_core::shader::ShaderSnippet; 4] = [
    stream::SNIPPET,
    HASH_SNIPPET,
    GI_COMMON_SNIPPET,
    GI_RAYS_SNIPPET,
];

/// The probe rays' WGSL (`gi_rays.wgsl`, `//!use gi_rays`).
const GI_RAYS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use gi_rays", "../shaders/gi_rays.wgsl");

/// How GI lights a ray's hit or miss (`gi_hit.wgsl`, `//!use gi_hit`): the
/// sky along a direction, a hit's light from the radiance cache (the probes
/// standing in where it has none), what a hit sends back along its ray. The
/// one copy every reader of GI's streams (the probes' and the cache's rays,
/// the pixels' rays) lights its hits with.
pub(crate) const GI_HIT_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use gi_hit", "../shaders/gi_hit.wgsl");

/// What the frame's lamps light close by, found from the lamps
/// (`gi_lamps.wgsl`, `//!use gi_lamps`): for the pixels' gather and for the
/// radiance cache's cells.
pub(crate) const GI_LAMPS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use gi_lamps", "../shaders/gi_lamps.wgsl");
/// What the points those rays met send to a surface (`gi_lamps_lit.wgsl`).
pub(crate) const GI_LAMPS_LIT_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use gi_lamps_lit", "../shaders/gi_lamps_lit.wgsl");

/// Frames after its first scheduled update that a probe is updated again. A
/// probe that came in is the first to look where it looks: its hits make the
/// radiance cache's cells, so it holds that update (`gi_integrate`) and takes
/// one when they are lit: a cell made in a frame is lit from the next one on
/// (new cells first, within the cache's ray budget) and holds the light once
/// that frame folds. Shorter finds cells still waiting for the budget and
/// lights those hits on the spot; longer keeps the probe dark for no gain.
pub(crate) const READY_FRAMES: usize = 4;

/// Whose turn to update it is each frame (`gi_select` leaves those asleep
/// out). Per level, in this order:
///
/// 1. the probes that had their first update [`READY_FRAMES`] frames ago,
///    whose hits' cells are lit by now;
/// 2. the probes that came in, oldest first;
/// 3. the others in turn.
///
/// Those in turn keep a rate, not a count a frame: a frame faster than
/// [`helio_gi_api::BUDGET_RATE`] takes its share of them
/// ([`helio_gi_api::frame_pace`]), what is left of one going to the next. The
/// probes that came in do not wait for it.
///
/// The first never outnumber the level's updates (they were one frame's), so
/// a probe that came in costs two updates and none is put off its first by
/// another's second for more than [`READY_FRAMES`] frames: while more come in
/// than a level updates, the level alternates between the two.
struct Schedule {
    entered: [VecDeque<u32>; LEVELS],
    queued: Vec<bool>,
    /// The frame of each probe's first update since it came in.
    first: Vec<u64>,
    /// The probes first updated in each of the last [`READY_FRAMES`] frames,
    /// a level each.
    firsts: [[Vec<u32>; LEVELS]; READY_FRAMES],
    cursor: [u32; LEVELS],
    /// The part of a turn each level is owed.
    owed: [f32; LEVELS],
    frame: u64,
}

impl Schedule {
    fn new() -> Self {
        Self {
            entered: Default::default(),
            queued: vec![false; PROBES as usize],
            first: vec![0; PROBES as usize],
            firsts: Default::default(),
            cursor: [0; LEVELS],
            owed: [0.0; LEVELS],
            // Past every probe's `first`.
            frame: READY_FRAMES as u64 + 1,
        }
    }

    fn enter(&mut self, index: u32) {
        if !std::mem::replace(&mut self.queued[index as usize], true) {
            self.entered[(index / LEVEL_PROBES) as usize].push_back(index);
        }
    }

    /// The next frame's updates, each probe at most once; `pace` is the
    /// frame's ([`helio_gi_api::frame_pace`]).
    fn next(&mut self, pace: f32, out: &mut Vec<u32>) {
        out.clear();
        self.frame += 1;
        let frame = self.frame;
        let ready = frame - READY_FRAMES as u64;
        let slot = (frame % READY_FRAMES as u64) as usize;
        for (level, &updates) in LEVEL_UPDATES.iter().enumerate() {
            let start = out.len();
            let end = start + updates;
            let firsts = &mut self.firsts[slot][level];
            // One that left and came in again since is a new probe: it waits
            // for its own first update, or that one's return.
            out.extend(firsts.drain(..).filter(|&index| {
                !self.queued[index as usize] && self.first[index as usize] == ready
            }));
            while out.len() < end {
                let Some(index) = self.entered[level].pop_front() else {
                    break;
                };
                self.queued[index as usize] = false;
                self.first[index as usize] = frame;
                firsts.push(index);
                out.push(index);
            }
            // Those in turn, as many as the frame's share leaves room for.
            let share = updates as f32 * pace + self.owed[level];
            self.owed[level] = share.fract();
            let end = end.min(out.len().max(start + share as usize));
            // One waiting for its first update or its return has a place
            // already.
            for _ in 0..LEVEL_PROBES {
                if out.len() == end {
                    break;
                }
                let index = level as u32 * LEVEL_PROBES + self.cursor[level];
                self.cursor[level] = (self.cursor[level] + 1) % LEVEL_PROBES;
                if !self.queued[index as usize] && self.first[index as usize] < ready {
                    out.push(index);
                }
            }
        }
    }
}

/// A unit quaternion, uniformly random from `seed` (Shoemake).
fn rotation(seed: u64) -> [f32; 4] {
    let mut h = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xd1b5_4a32_d192_ed03;
    let mut next = || {
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        (h >> 11) as f64 / (1u64 << 53) as f64
    };
    let (u1, u2, u3) = (next(), next(), next());
    let tau = std::f64::consts::TAU;
    let (a, b) = ((1.0 - u1).sqrt(), u1.sqrt());
    [
        (a * (tau * u2).sin()) as f32,
        (a * (tau * u2).cos()) as f32,
        (b * (tau * u3).sin()) as f32,
        (b * (tau * u3).cos()) as f32,
    ]
}

/// The states a reader's hits are counted in (`gi.hits.<reader>.<state>`,
/// `gi_hit.wgsl`'s GI_HIT_STATES): how the cache answered the side its ray
/// met (`cache`: it had light; otherwise the contract's
/// `RADIANCE_CACHE_MISS_*`), then the hits whose far side took the reader's
/// own light sample (`far_own`) and those whose read went to a cell finer
/// than their surface's level (`finer`: past an occluder, a surface turned
/// away).
pub const HIT_STATES: [&str; 9] = [
    "cache",
    "absent",
    "new",
    "unexplored",
    "occluded",
    "far_own",
    "finer",
    "claimed",
    "claimed_finer",
];

/// A shader's hit-state overrides `overrides` (in [`HIT_STATES`]' order) as
/// pipeline constants: the slots of `gi.hits.<reader>.<state>`.
fn hit_stats<'n>(
    stats: &helio_core::FrameStats,
    reader: &str,
    overrides: &[&'n str; HIT_STATES.len()],
) -> Vec<(&'n str, f64)> {
    let names: Vec<String> = HIT_STATES
        .iter()
        .map(|state| format!("gi.hits.{reader}.{state}"))
        .collect();
    let pairs: Vec<(&str, &str)> = overrides
        .iter()
        .zip(&names)
        .map(|(o, n)| (*o, n.as_str()))
        .collect();
    stats.slot_constants(&pairs)
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform(binding: u32, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

fn texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// The sky a ray that meets nothing takes (`sky_radiance_eval`, `gi_hit`):
/// the atmosphere's radiance table at `table` and its sampler at `sampler`.
fn sky_radiance_layout(table: u32, sampler: u32) -> [wgpu::BindGroupLayoutEntry; 2] {
    [
        wgpu::BindGroupLayoutEntry {
            binding: table,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: sampler,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
    ]
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// A compute pipeline of `module`'s `entry` over `layouts`, with the
/// pipeline-override `constants`.
fn compute(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    entry: &str,
    constants: &[(&str, f64)],
) -> helio_core::shader::DeferredCompute {
    helio_core::shader::create_compute_pipeline_deferred(
        device,
        wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(layout),
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants,
                ..Default::default()
            },
            cache: None,
        },
    )
}

fn pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    })
}

/// The probes' state across frames (kept over graph rebuilds).
struct Probes {
    frame: wgpu::Buffer,
    probes: wgpu::Buffer,
    /// This frame's lists: the probes that update, those that reset, those
    /// whose turn it is, how many update (`LIST_RESET` on).
    lists: wgpu::Buffer,
    trace: wgpu::Buffer,
    answered: wgpu::Buffer,
    rays: StreamBuffers,
    clipmap: Option<Clipmap>,
    schedule: Schedule,
}

impl Probes {
    fn new(device: &wgpu::Device, stream: &Stream) -> Self {
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let uniform = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        Self {
            frame: buffer(device, "GI frame", FRAME_BYTES, uniform),
            probes: buffer(
                device,
                "GI probes",
                u64::from(PROBES * PROBE_WORDS) * 4,
                storage,
            ),
            lists: buffer(device, "GI lists", u64::from(LIST_COUNT + 1) * 4, storage),
            trace: buffer(device, "GI trace", TRACE_BYTES, uniform),
            answered: buffer(device, "GI answered", 16, storage),
            rays: StreamBuffers::new(device, stream),
            clipmap: None,
            schedule: Schedule::new(),
        }
    }
}

/// How GI's passes run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GiConfig {
    /// The finest level's probe spacing (metres; each coarser level's
    /// doubles): finer indoors, where rooms, pillars and furniture are a few
    /// metres apart, than over open ground.
    pub finest_spacing: f64,
    /// The radiance cache's capacity and ray budget.
    pub cache: CacheConfig,
    /// The pixels' gather ([`gather`]), or none: the probes' irradiance at
    /// every pixel.
    pub pixels: Option<GatherConfig>,
}

impl Default for GiConfig {
    fn default() -> Self {
        GiSettings::default().config()
    }
}

/// Where the probe clipmap was placed this frame: what a host or test reads
/// the probes by (`renderer.offered(GI_CLIPMAP)`).
pub const GI_CLIPMAP: Contract<Value<Clipmap>> =
    Contract::<Value<Clipmap>>::value("gi_clipmap", "helio.gi.clipmap");

/// The start of the probes' update (module docs): GI's stream's generator
/// (its probe rays; the cache's follow).
/// The probe update's pins.
#[derive(Clone, Copy)]
pub struct GiUpdatePorts {
    pub environment: Opt<Value<RenderEnvironment>>,
    pub frame: Port<Buffer>,
    pub probes: Port<Buffer>,
    pub lists: Port<Buffer>,
    pub trace: Port<Buffer>,
    pub answered: Port<Buffer>,
    pub clipmap: Port<Value<Clipmap>>,
    pub rays: StreamPorts,
}

impl Ports for GiUpdatePorts {
    fn declare(io: &mut Io) -> Self {
        // The stream's contracts do not depend on its capacity.
        let stream = gi_stream(&GiConfig::default());
        Self {
            environment: io.host_maybe("render_environment", ENVIRONMENT),
            frame: io.publish("gi_frame", GI_FRAME),
            probes: io.publish("gi_probes", GI_PROBES),
            lists: io.publish("gi_lists", GI_LISTS),
            trace: io.publish("gi_trace", GI_TRACE),
            answered: io.publish("gi_answered", GI_ANSWERED),
            clipmap: io.publish("gi_clipmap", GI_CLIPMAP),
            rays: stream.declare_owner(io),
        }
    }
}

pub struct GiPass {
    decls: Vec<PortDecl>,
    io: GiUpdatePorts,
    config: GiConfig,
    stream: Stream,
    /// The probe stream's answers, started each frame.
    answers: std::sync::Arc<stream::Answers>,
    state: Probes,
    layout: wgpu::BindGroupLayout,
    reset: helio_core::shader::DeferredCompute,
    select: helio_core::shader::DeferredCompute,
    rays: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
    /// The frame's statistics.
    stats: wgpu::Buffer,
    /// This frame's probe counts: whose turn it is, reset; the probes whose
    /// turn it is and those that came in.
    counts: [u32; 2],
    list: Vec<u32>,
    entered: Vec<u32>,
    /// How much of a frame's budget the last frame had.
    pace: f32,
    /// Whether the view's pixels sample the lights the probes' rays meet.
    pixels_sampled: PixelsSampled,
}

impl GiPass {
    pub(crate) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 8] {
        [
            uniform(0, FRAME_BYTES),
            storage(1, false),
            storage(2, false),
            storage(3, false),
            storage(4, false),
            uniform(5, TRACE_BYTES),
            storage(6, false),
            storage(7, false),
        ]
    }

    /// The pass, GI's stream's answers `answers` ([`stream::answers`]).
    pub fn new(
        device: &wgpu::Device,
        config: GiConfig,
        stats: &helio_core::FrameStats,
        answers: std::sync::Arc<stream::Answers>,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GI update"),
            entries: &Self::layout_entries(),
        });
        let module = helio_core::shader::module_with(
            device,
            "GI update",
            helio_core::include_wgsl!("../shaders/gi_update.wgsl"),
            &UPDATE_SNIPPETS,
        );
        let pipeline_layout = pipeline_layout(device, "GI update", &layout);
        let stream = gi_stream(&config);
        let constants = stats.slot_constants(&[
            ("GI_RAYS_STAT", &format!("rays.{}", stream.name)),
            ("GI_ASLEEP_STAT", "gi.probes.asleep"),
        ]);
        let pipeline = |entry: &str| compute(device, &module, &pipeline_layout, entry, &constants);
        let (decls, io) = GiUpdatePorts::declared(Vec::new());
        Self {
            decls,
            io,
            config,
            stream,
            answers,
            state: Probes::new(device, &stream),
            reset: pipeline("gi_reset"),
            select: pipeline("gi_select"),
            rays: pipeline("gi_rays_main"),
            layout,
            cache: helio_core::gpu_cache::GpuCache::new(),
            stats: stats.buffer().clone(),
            counts: [0; 2],
            list: Vec::with_capacity(MAX_UPDATES as usize),
            entered: Vec::new(),
            pace: 1.0,
            pixels_sampled: PixelsSampled::default(),
        }
    }

    /// Whether the graph samples the frame's lights at the view's pixels.
    pub fn with_pixels_sampled(mut self, sampled: PixelsSampled) -> Self {
        self.pixels_sampled = sampled;
        self
    }

    /// Starts frame `frame`, `delta_time` seconds after the last, with the eye at world point `eye`, at frame
    /// point `frame_eye` (the frame's space is the rays'), the probes' rays
    /// in coordinate space `space` (`SceneRay::space`: the camera's, as the
    /// probes light what it sees); without an atmosphere the sky's radiance
    /// is `sky` above the horizon and `ground` below it.
    fn begin(
        &mut self,
        queue: &wgpu::Queue,
        eye: DVec3,
        frame_eye: Vec3,
        space: u32,
        (frame, delta_time): (u64, f32),
        [sky, ground]: [Vec3; 2],
    ) {
        let state = &mut self.state;
        let clipmap = Clipmap::around(eye, self.config.finest_spacing);
        clipmap.entered_into(state.clipmap.as_ref(), &mut self.entered);
        for &index in &self.entered {
            state.schedule.enter(index);
        }
        state.clipmap = Some(clipmap);
        self.pace = frame_pace(delta_time);
        state.schedule.next(self.pace, &mut self.list);
        let turns = self.list.len() as u32;
        let gpu = GpuFrame {
            levels: clipmap.levels(eye),
            sky: sky.extend(0.0).to_array(),
            ground: ground.extend(0.0).to_array(),
            rotation: rotation(frame),
            turns,
            reset: self.entered.len() as u32,
            pixels_sampled: u32::from(self.pixels_sampled.get()),
            pace: self.pace,
        };
        let trace = GpuTrace {
            eye: frame_eye.extend(0.0).to_array(),
            info: [(frame as u32).wrapping_mul(0x9e37_79b9), space, 0, 0],
        };
        let write = |buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]| {
            helio_core::upload::write_buffer(queue, buffer, offset, bytes);
        };
        write(&state.frame, 0, bytemuck::bytes_of(&gpu));
        write(&state.trace, 0, bytemuck::bytes_of(&trace));
        write(
            &state.lists,
            u64::from(LIST_TURNS) * 4,
            bytemuck::cast_slice(&self.list),
        );
        if !self.entered.is_empty() {
            write(
                &state.lists,
                u64::from(LIST_RESET) * 4,
                bytemuck::cast_slice(&self.entered),
            );
        }
        self.counts = [turns, self.entered.len() as u32];
    }

    /// Records the frame `begin` started: the probes that came in reset, the
    /// probes that update chosen, their rays (their hits cleared).
    fn record(&mut self, device: &wgpu::Device, cmds: &mut helio_core::CommandRecorder<'_>) {
        let s = &self.state;
        self.cache.end_frame();
        let group = self.cache.bind_group(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI update"),
                layout: &self.layout,
                entries: &[
                    entry(0, &s.frame),
                    entry(1, &s.probes),
                    entry(2, &s.rays.rays),
                    entry(3, &s.rays.hits),
                    entry(4, &s.lists),
                    entry(5, &s.trace),
                    entry(6, &s.rays.header),
                    entry(7, &self.stats),
                ],
            },
        );
        // Whether any ray of this frame meets anything (`gi_light`).
        cmds.clear_buffer(&s.answered, 0, None);
        if self.counts[1] > 0 {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("GI update reset"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, Some(&group), &[]);
            pass.set_pipeline(&self.reset);
            pass.dispatch_workgroups(self.counts[1].div_ceil(64), 1, 1);
        }
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("GI update select"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, Some(&group), &[]);
            pass.set_pipeline(&self.select);
            pass.dispatch_workgroups(1, 1, 1);
        }
        if self.counts[0] > 0 {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("GI update rays"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, Some(&group), &[]);
            pass.set_pipeline(&self.rays);
            // The rays of those asleep return at once.
            pass.dispatch_workgroups((self.counts[0] * RAYS).div_ceil(64), 1, 1);
        }
    }

    /// The clipmap `begin` placed.
    pub fn clipmap(&self) -> Option<Clipmap> {
        self.state.clipmap
    }

    /// The probes' records (`gi_probes`), for a reader outside the graph.
    pub fn probes(&self) -> &wgpu::Buffer {
        &self.state.probes
    }
}

/// The frames GI keeps improving after a change: the radiance cache lights a
/// budget of its cells a frame and holds up to 64 updates a cell, each
/// refreshed at least every 21 frames or so; ten seconds at 60 Hz bring a new
/// view's cells most of the way (the rest still refine, unseen once the view
/// stops drawing). Frames of [`helio_gi_api::BUDGET_RATE`]: faster ones have
/// less to spend each and are more.
const GI_SETTLING_FRAMES: u32 = 600;

impl RenderPass for GiPass {
    fn settling_frames(&self) -> u32 {
        (GI_SETTLING_FRAMES as f32 / self.pace).ceil() as u32
    }

    fn name(&self) -> &'static str {
        "GI"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn inherit_persistent_state(&mut self, previous: &mut dyn RenderPass) -> bool {
        let Some(previous) = previous.as_any_mut().downcast_mut::<Self>() else {
            return false;
        };
        // The stream's rows are sized by the cache's budget.
        if previous.stream.capacity != self.stream.capacity {
            return false;
        }
        std::mem::swap(&mut self.state, &mut previous.state);
        true
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let environment = ctx.try_value(self.io.environment);
        let (ambient, intensity) = environment.as_deref().map_or(([0.5, 0.5, 0.6], 1.0), |e| {
            (e.ambient_color, e.ambient_intensity)
        });
        let sky = Vec3::from(ambient) * intensity;
        let frame_eye = Vec3::from_slice(&ctx.camera_data.position_near[..3]);
        self.begin(
            ctx.queue,
            eye(ctx),
            frame_eye,
            ctx.camera_data.view_info[3],
            (ctx.frame_num, ctx.delta_time),
            [sky, sky * 0.15],
        );
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.answers.begin();
        let mut cmds = ctx.graphics_cmds();
        self.record(ctx.device, &mut cmds);
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        let s = &self.state;
        ports.publish_buffer(self.io.frame, &s.frame);
        ports.publish_buffer(self.io.probes, &s.probes);
        ports.publish_buffer(self.io.lists, &s.lists);
        ports.publish_buffer(self.io.trace, &s.trace);
        ports.publish_buffer(self.io.answered, &s.answered);
        if let Some(clipmap) = s.clipmap {
            ports.publish(self.io.clipmap, clipmap);
        }
        s.rays.publish(&self.io.rays, ports);
    }
}

/// The frame's indirect diffuse at every pixel (module docs): after the
/// integration, before deferred lighting. The probes' irradiance, or the
/// pixels' gather as the frame's denoiser filtered it times the near field
/// ([`Self::with_gather`]; the probes' where it has no light yet). Its debug
/// views show the probes ([`GI_PROBES_VIEW`]) and the radiance cache's cells
/// ([`RADIANCE_CACHE_VIEW`]: what a pixel-wide ray's read of the frame's
/// cache finds at each pixel's surface).
/// The resolve's pins. The gather's textures are ports of the passes built
/// with a gather ([`GiResolvePass::with_gather`]), not pins.
#[derive(Clone, Copy)]
pub struct GiResolvePorts {
    pub frame: Port<Buffer>,
    pub probes: Port<Buffer>,
    pub normal: Port<Texture>,
    pub depth: Port<Texture>,
    pub surface: Opt<Texture>,
    pub extra: Opt<Texture>,
    pub view_remaps: Opt<Buffer>,
    pub view_remap_spaces: Opt<Buffer>,
    /// The radiance cache's frame, slots and entries.
    pub cache: [Port<Buffer>; 3],
    pub irradiance: Port<Buffer>,
}

impl Ports for GiResolvePorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            frame: io.optional("gi_frame", GI_FRAME),
            probes: io.optional("gi_probes", GI_PROBES),
            normal: io.read("normal", gbuffer::NORMAL),
            depth: io.read("depth", gbuffer::DEPTH),
            surface: io.maybe("surface", gbuffer::SURFACE),
            extra: io.maybe("extra", gbuffer::EXTRA),
            view_remaps: io.maybe("view_remaps", VIEW_REMAPS),
            view_remap_spaces: io.maybe("view_remap_spaces", VIEW_REMAP_SPACES),
            cache: [
                io.optional("radiance_cache_frame", radiance_cache::FRAME),
                io.optional("radiance_cache_slots", radiance_cache::SLOTS),
                io.optional("radiance_cache_entries", radiance_cache::ENTRIES),
            ],
            irradiance: io.publish("indirect_diffuse", GI_IRRADIANCE),
        }
    }
}

pub struct GiResolvePass {
    decls: Vec<PortDecl>,
    io: GiResolvePorts,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    /// The pixels' gather it resolves, if any.
    gather: Option<ResolveGather>,
    out: Option<(wgpu::Buffer, [u32; 2])>,
    /// The renderer's debug mode (`GI_PROBES_VIEW` shows the probes), and
    /// the one last written to `view`.
    view: wgpu::Buffer,
    no_remaps: wgpu::Buffer,
    debug_mode: u32,
    view_written: Option<(u32, bool, bool)>,
    /// What it binds for the radiance cache where none is published.
    no_cache: radiance_cache::StandIn,
    /// Its bind group, kept while it binds the same targets.
    cache: helio_core::gpu_cache::GpuCache,
}

/// What the resolve reads of the pixels' gather.
struct ResolveGather {
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    /// `resolve_gather` (gi_resolve.wgsl) and the values last written.
    uniform: wgpu::Buffer,
    values: [u32; 4],
    written: Option<[u32; 4]>,
    /// The filtered signal's two textures, the near field and the drawn faces.
    inputs: [Opt<Texture>; 4],
}

impl GiResolvePass {
    /// The resolve of the pixels' gather: `filtered` (what the frame's
    /// denoiser made of the gather's signal, traced at one pixel a block of
    /// `side` x `side`) times the near field ([`gather::near_field`]), the
    /// probes' irradiance where it has no light yet.
    pub fn with_gather(
        device: &wgpu::Device,
        filtered: helio_frame_api::denoise::Filtered,
        side: u32,
    ) -> Self {
        let mut pass = Self::new(device);
        let mut entries = Self::entries();
        entries.extend(Self::gather_extra_entries());
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GI resolve pixels"),
            entries: &entries,
        });
        let module = helio_core::shader::module_with(
            device,
            "GI resolve",
            helio_core::include_wgsl!("../shaders/gi_resolve.wgsl"),
            &RESOLVE_SNIPPETS,
        );
        let pipeline_layout = pipeline_layout(device, "GI resolve pixels", &layout);
        let pipeline = compute(device, &module, &pipeline_layout, "gi_resolve_pixels", &[]);
        let mut io = Io::default();
        pass.io = GiResolvePorts::declare(&mut io);
        let inputs = [
            io.maybe("gathered0", filtered.textures[0]),
            io.maybe("gathered1", filtered.textures[1]),
            io.maybe("near_field", gather::near_field()),
            io.maybe(
                helio_frame_api::history::FACE.name,
                helio_frame_api::history::FACE,
            ),
        ];
        pass.decls = io.into_ports();
        pass.gather = Some(ResolveGather {
            layout,
            pipeline,
            uniform: buffer(
                device,
                "GI resolve gather",
                16,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            values: [side, 0, u32::from(filtered.denoiser.is_some()), 0],
            written: None,
            inputs,
        });
        pass
    }

    fn gather_extra_entries() -> [wgpu::BindGroupLayoutEntry; 5] {
        [
            uniform(13, 16),
            texture(14),
            texture(15),
            texture(16),
            gather::face_texture(18),
        ]
    }

    /// The probes' resolve's bindings (0..12 and 17 of `gi_resolve.wgsl`).
    fn entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        let depth = wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        vec![
            uniform(0, FRAME_BYTES),
            storage(1, true),
            storage(2, true),
            texture(3),
            depth,
            storage(5, false),
            uniform(6, 16),
            texture(7),
            uniform(8, VIEW_REMAPS_BYTES),
            uniform(9, VIEW_REMAP_SPACES_BYTES),
            uniform(10, radiance_cache::RadianceCacheFrame::BYTES),
            storage(11, false),
            storage(12, false),
            texture(17),
        ]
    }

    pub fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GI resolve"),
            entries: &Self::entries(),
        });
        let module = helio_core::shader::module_with(
            device,
            "GI resolve",
            helio_core::include_wgsl!("../shaders/gi_resolve.wgsl"),
            &RESOLVE_SNIPPETS,
        );
        let pipeline_layout = pipeline_layout(device, "GI resolve", &layout);
        let pipeline = compute(device, &module, &pipeline_layout, "gi_resolve", &[]);
        let view = buffer(
            device,
            "GI resolve view",
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let no_remaps = buffer(
            device,
            "GI no view remaps",
            VIEW_REMAPS_BYTES,
            wgpu::BufferUsages::UNIFORM,
        );
        let (decls, io) = GiResolvePorts::declared(Vec::new());
        Self {
            decls,
            io,
            layout,
            pipeline,
            gather: None,
            out: None,
            view,
            no_remaps,
            debug_mode: 0,
            view_written: None,
            no_cache: radiance_cache::stand_in(device),
            cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }

    /// Records the probes' irradiance at each pixel of a `size` frame
    /// (`gi_irradiance`) from `frame`, `probes` and `camera` (GiPass's
    /// frame and probes, Helio's camera) and the G-buffer's normals and
    /// depth. The buffer holds a row a pixel twice over: the front's light,
    /// then the light behind two-sided surfaces (written where the G-buffer's
    /// surface flags are bound).
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cmds: &mut helio_core::CommandRecorder<'_>,
        [frame, probes, camera]: [&wgpu::Buffer; 3],
        normal: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        size: [u32; 2],
    ) {
        self.record_with_remaps(
            device,
            queue,
            cmds,
            [frame, probes, camera],
            normal,
            depth,
            size,
            None,
            None,
            None,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn record_with_remaps(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cmds: &mut helio_core::CommandRecorder<'_>,
        [frame, probes, camera]: [&wgpu::Buffer; 3],
        normal: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        size: [u32; 2],
        remaps: Option<(&wgpu::TextureView, &wgpu::Buffer, &wgpu::Buffer)>,
        cache: Option<[&wgpu::Buffer; 3]>,
        gathered: Option<[&wgpu::TextureView; 4]>,
        extra: Option<&wgpu::TextureView>,
    ) {
        let size = [size[0].max(1), size[1].max(1)];
        if self.out.as_ref().is_none_or(|(_, s)| *s != size) {
            // Two rows a pixel: its front, and behind it where it is two-sided.
            let bytes = u64::from(size[0]) * u64::from(size[1]) * 16;
            self.out = Some((
                buffer(
                    device,
                    "GI irradiance",
                    bytes,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                ),
                size,
            ));
        }
        let view = (self.debug_mode, remaps.is_some(), extra.is_some());
        if self.view_written != Some(view) {
            helio_core::upload::write_buffer(
                queue,
                &self.view,
                0,
                bytemuck::cast_slice(&[view.0, u32::from(view.1), u32::from(view.2), 0]),
            );
            self.view_written = Some(view);
        }
        let (surface, maps, spaces) = remaps.unwrap_or((normal, &self.no_remaps, &self.no_remaps));
        let [cache_frame, slots, entries] = cache.unwrap_or([
            &self.no_cache.frame,
            &self.no_cache.slots,
            &self.no_cache.entries,
        ]);
        let Some((out, _)) = &self.out else { return };
        // The gather's textures, where it ran this frame (the probes'
        // resolve where it did not).
        if let (Some(g), Some(_)) = (self.gather.as_mut(), gathered) {
            if g.written != Some(g.values) {
                helio_core::upload::write_buffer(
                    queue,
                    &g.uniform,
                    0,
                    bytemuck::cast_slice(&g.values),
                );
                g.written = Some(g.values);
            }
        }
        let gather = self.gather.as_ref().zip(gathered);
        self.cache.end_frame();
        let common = [
            entry(0, frame),
            entry(1, probes),
            entry(2, camera),
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(normal),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(depth),
            },
            entry(5, out),
            entry(6, &self.view),
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(surface),
            },
            entry(8, maps),
            entry(9, spaces),
            entry(10, cache_frame),
            entry(11, slots),
            entry(12, entries),
            wgpu::BindGroupEntry {
                binding: 17,
                resource: wgpu::BindingResource::TextureView(extra.unwrap_or(normal)),
            },
        ];
        let texture_entry = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let (group, pipeline) = match gather {
            Some((g, [a, b, near, face])) => {
                let [e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e17] = common;
                let entries = [
                    e0,
                    e1,
                    e2,
                    e3,
                    e4,
                    e5,
                    e6,
                    e7,
                    e8,
                    e9,
                    e10,
                    e11,
                    e12,
                    entry(13, &g.uniform),
                    texture_entry(14, a),
                    texture_entry(15, b),
                    texture_entry(16, near),
                    e17,
                    texture_entry(18, face),
                ];
                let group = self.cache.bind_group(
                    device,
                    &wgpu::BindGroupDescriptor {
                        label: Some("GI resolve pixels"),
                        layout: &g.layout,
                        entries: &entries,
                    },
                );
                (group, &g.pipeline)
            }
            None => {
                let group = self.cache.bind_group(
                    device,
                    &wgpu::BindGroupDescriptor {
                        label: Some("GI resolve"),
                        layout: &self.layout,
                        entries: &common,
                    },
                );
                (group, &self.pipeline)
            }
        };
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("GI resolve"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(pipeline);
        pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
    }

    /// The last frame's `gi_irradiance` (none before one).
    pub fn irradiance(&self) -> Option<&wgpu::Buffer> {
        self.out.as_ref().map(|(b, _)| b)
    }
}

impl RenderPass for GiResolvePass {
    fn name(&self) -> &'static str {
        "GIResolve"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        // The traced pixel a pass-through signal's block holds this frame
        // (the denoiser's frame number).
        if let Some(g) = &mut self.gather {
            g.values[1] = ctx.frame_num as u32;
        }
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let (Some(frame), Some(probes)) =
            (written(ctx, self.io.frame), written(ctx, self.io.probes))
        else {
            self.out = None;
            return Ok(());
        };
        let normal = ctx.view(self.io.normal);
        let depth = ctx.view(self.io.depth);
        let surface = ctx.try_view(self.io.surface);
        let maps = ctx.try_buffer(self.io.view_remaps);
        let spaces = ctx.try_buffer(self.io.view_remap_spaces);
        let remaps = match (&surface, &maps, &spaces) {
            (Some(surface), Some(maps), Some(spaces)) => Some((surface, maps, spaces)),
            _ => None,
        };
        let held = self.io.cache.map(|port| written(ctx, port));
        let cache = match &held {
            [Some(frame), Some(slots), Some(entries)] => Some([frame, slots, entries]),
            _ => None,
        };
        let gathered = self
            .gather
            .as_ref()
            .map(|g| g.inputs.map(|h| ctx.try_view(h)));
        let gathered = match &gathered {
            Some([Some(a), Some(b), Some(near), Some(face)]) => Some([a, b, near, face]),
            _ => None,
        };
        let extra = ctx.try_view(self.io.extra);
        let camera = ctx.camera.clone();
        let size = [ctx.width, ctx.height];
        let mut cmds = ctx.graphics_cmds();
        self.record_with_remaps(
            ctx.device,
            ctx.queue,
            &mut cmds,
            [&frame, &probes, &camera],
            &normal,
            &depth,
            size,
            remaps,
            cache,
            gathered,
            extra.as_ref(),
        );
        Ok(())
    }

    fn set_debug_mode(&mut self, mode: u32) {
        self.debug_mode = mode;
    }

    fn debug_views(&self) -> &'static [helio_core::DebugViewDescriptor] {
        static VIEWS: &[helio_core::DebugViewDescriptor] = &[
            helio_core::DebugViewDescriptor {
                name: "GI Probes",
                debug_mode: GI_PROBES_VIEW,
                description: "Each pixel's nearest GI probe (finest level holding it): its irradiance, dark red inside the ground, dark purple not yet updated; its cell's edges darker",
            },
            helio_core::DebugViewDescriptor {
                name: "GI Near Field",
                debug_mode: GI_NEAR_FIELD_VIEW,
                description: "With the pixels' gather: what each pixel's gathered irradiance is multiplied by, the occlusion within a traced block's footprint (white: none; a surface with its own occlusion shows its share over its material's)",
            },
            helio_core::DebugViewDescriptor {
                name: "Radiance Cache",
                debug_mode: RADIANCE_CACHE_VIEW,
                description: "The radiance cache's cell at each pixel's surface, as a pixel-wide ray would read it: its irradiance (direct and indirect) / pi, dark purple where no cell holds a value; its cell's edges darker",
            },
        ];
        VIEWS
    }

    fn publish(&self, ports: &mut PassIo) {
        if let Some((out, _)) = &self.out {
            ports.publish_buffer(self.io.irradiance, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probes_keep_their_storage_while_they_stay_in() {
        let a = Clipmap::around(DVec3::new(10.3, -4.0, 1e6 + 0.5), DEFAULT_FINEST_SPACING);
        let b = Clipmap::around(DVec3::new(13.9, -4.0, 1e6 + 0.5), DEFAULT_FINEST_SPACING);
        for index in 0..PROBES {
            let (level, world) = b.probe(index);
            assert_eq!(Clipmap::index(level, world), index);
            assert!(b.holds(level, world));
        }
        let entered = b.entered(Some(&a));
        // Level 0 moved by 3 probes in x, level 1 by 1 or 2, coarser by at
        // most 1: whole slabs came in.
        for &index in &entered {
            let (level, world) = b.probe(index);
            assert!(!a.holds(level, world));
        }
        let count = |level: usize| {
            entered
                .iter()
                .filter(|&&i| (i / LEVEL_PROBES) as usize == level)
                .count() as i64
        };
        let moved = |level: usize| (b.first[level].x - a.first[level].x).abs();
        for level in 0..LEVELS {
            assert_eq!(count(level), moved(level) * SIDE * SIDE);
        }
        assert_eq!(a.entered(None).len(), PROBES as usize);
        // Into a kept list, the same.
        let mut kept = vec![7, 7, 7];
        b.entered_into(Some(&a), &mut kept);
        assert_eq!(kept, entered);
        // Another spacing: every probe is new.
        let coarser = Clipmap::around(DVec3::new(10.3, -4.0, 1e6 + 0.5), 1.0);
        assert_eq!(coarser.entered(Some(&a)).len(), PROBES as usize);
    }

    #[test]
    fn the_eye_is_between_each_level_middle_probes() {
        let eye = DVec3::new(-123.45, 6.0, 789.0);
        for finest in [DEFAULT_FINEST_SPACING, 1.0] {
            let c = Clipmap::around(eye, finest);
            for level in 0..LEVELS {
                let local = eye / c.spacing(level) - c.first[level].as_dvec3();
                assert!(
                    local.cmpge(DVec3::splat(11.0)).all() && local.cmplt(DVec3::splat(12.0)).all(),
                    "{level} {local}"
                );
            }
        }
    }

    /// The resolve's copy of the frame's two-sided surface flag.
    #[test]
    fn resolve_two_sided_flag_is_the_frames() {
        let name = "const SURFACE_FLAG_TWO_SIDED: u32 = ";
        let frame = helio_frame_api::gbuffer::SURFACE_SNIPPET.source;
        let value = frame.split(name).nth(1).expect("the frame has the flag");
        let value = value.split(';').next().unwrap();
        assert!(include_str!("../shaders/gi_resolve.wgsl")
            .contains(&format!("const GI_SURFACE_TWO_SIDED: u32 = {value};")));
    }

    /// The shaders' copies of the layout constants (`gi_common.wgsl`,
    /// `gi_rays.wgsl`).
    #[test]
    fn shader_constants_match() {
        let source = GI_COMMON_SNIPPET.source;
        for (name, value) in [
            ("GI_LEVELS", LEVELS as u32),
            ("GI_SIDE", SIDE as u32),
            ("GI_LEVEL_PROBES", LEVEL_PROBES),
            ("GI_PROBES", PROBES),
            ("GI_RAYS", RAYS),
            ("GI_MAX_UPDATES", MAX_UPDATES),
            ("GI_PROBE_WORDS", PROBE_WORDS),
            ("GI_GLOW_WORD", helio_gi_api::GLOW_WORD),
            ("GI_NEARNESS_WORD", helio_gi_api::NEARNESS_WORD),
        ] {
            assert!(
                source.contains(&format!("const {name}: u32 = {value}u;")),
                "{name} is not {value} in gi_common.wgsl"
            );
        }
        // `GiTrace` and `GiPending`: their fields, as the shaders read them.
        // As written, whatever line endings the checkout gave the file.
        let rays = GI_RAYS_SNIPPET.source.replace("\r\n", "\n");
        assert!(rays.contains("struct GiTrace {\n    eye: vec4<f32>,\n    info: vec4<u32>,\n}"));
        assert_eq!(
            rays.matches("    light: u32,\n    rest: u32,\n    t: f32,\n    row: u32,\n")
                .count(),
            1
        );
        for (name, value) in [
            ("GI_LIST_RESET", LIST_RESET),
            ("GI_LIST_TURNS", LIST_TURNS),
            ("GI_LIST_COUNT", LIST_COUNT),
        ] {
            assert!(
                rays.contains(&format!("const {name}: u32 = {value}u;")),
                "{name} is not {value} in gi_rays.wgsl"
            );
        }
        // A lane of `gi_select`'s workgroup of 64 decides this many turns.
        let update = include_str!("../shaders/gi_update.wgsl");
        assert!(update.contains(&format!(
            "const SELECT_TURNS: u32 = {}u;",
            MAX_UPDATES.div_ceil(64)
        )));
        assert_eq!(PENDING_BYTES, 4 * 4);
        assert_eq!(TRACE_BYTES, 32);
    }

    #[test]
    fn updates_take_entered_probes_first_then_all_in_turn() {
        let mut s = Schedule::new();
        s.enter(5);
        s.enter(5);
        s.enter(LEVEL_PROBES + 7);
        let mut out = Vec::new();
        s.next(1.0, &mut out);
        assert_eq!(out.len(), MAX_UPDATES as usize);
        assert_eq!(out[0], 5);
        assert_eq!(out[1], 0);
        assert_eq!(out[LEVEL_UPDATES[0]], LEVEL_PROBES + 7);
        // Every probe of every level comes round.
        let mut seen = vec![false; PROBES as usize];
        for _ in 0..(LEVEL_PROBES as usize).div_ceil(LEVEL_UPDATES[LEVELS - 1]) + 1 {
            s.next(1.0, &mut out);
            for &i in &out {
                seen[i as usize] = true;
            }
        }
        assert!(seen.iter().all(|&s| s));
    }

    /// At any frame rate a level's probes in turn come round in the same
    /// time, and those that came in are updated as soon as at the slowest.
    #[test]
    fn a_faster_frame_updates_its_share() {
        for rate in [60.0f32, 144.0, 165.0, 240.0] {
            let pace = frame_pace(1.0 / rate);
            let mut s = Schedule::new();
            let mut out = Vec::new();
            let mut updates = [0usize; LEVELS];
            for _ in 0..rate as usize {
                s.next(pace, &mut out);
                for &i in &out {
                    updates[(i / LEVEL_PROBES) as usize] += 1;
                }
            }
            for (level, &count) in updates.iter().enumerate() {
                let second = LEVEL_UPDATES[level] * helio_gi_api::BUDGET_RATE as usize;
                assert!(
                    count.abs_diff(second) <= LEVEL_UPDATES[level].div_ceil(100),
                    "{rate} Hz, level {level}: {count} updates a second, not {second}"
                );
            }
            for probe in 0..LEVEL_UPDATES[0] as u32 {
                s.enter(probe);
            }
            s.next(pace, &mut out);
            let came_in = out.iter().filter(|&&i| i < LEVEL_PROBES).count();
            assert_eq!(came_in, LEVEL_UPDATES[0], "{rate} Hz");
        }
        // A slow frame has a frame's budget, no more, and so has a host that
        // tells no time.
        assert_eq!(frame_pace(1.0 / 20.0), 1.0);
        assert_eq!(frame_pace(0.0), 1.0);
    }

    /// A camera that brings in half as many probes again as a level updates,
    /// every frame: each has its first update, its second exactly
    /// `READY_FRAMES` frames later, oldest first, and no frame lists a probe
    /// twice or more than its level's updates.
    #[test]
    fn a_probe_that_came_in_never_loses_its_place() {
        let updates = LEVEL_UPDATES[0];
        let mut s = Schedule::new();
        let mut out = Vec::new();
        let mut frames: Vec<Vec<u32>> = Vec::new();
        let came_in = LEVEL_PROBES / (updates as u32 * 3 / 2);
        for frame in 0..80 {
            if frame < came_in {
                for i in 0..updates as u32 * 3 / 2 {
                    s.enter(frame * (updates as u32 * 3 / 2) + i);
                }
            }
            s.next(1.0, &mut out);
            assert_eq!(
                out.iter().collect::<std::collections::HashSet<_>>().len(),
                out.len(),
                "a probe twice in frame {frame}"
            );
            frames.push(out.iter().copied().filter(|&i| i < LEVEL_PROBES).collect());
            assert!(frames.last().unwrap().len() <= updates);
        }
        let mut last = 0;
        for probe in 0..came_in * (updates as u32 * 3 / 2) {
            let mut at = (0..frames.len()).filter(|&f| frames[f].contains(&probe));
            let first = at.next().expect("a first update");
            assert_eq!(at.next(), Some(first + READY_FRAMES), "probe {probe}");
            assert!(
                first >= last,
                "probe {probe} before one that came in earlier"
            );
            last = first;
        }
        // Two updates each, none wasted while they last.
        let all = (came_in * (updates as u32 * 3 / 2)) as usize;
        assert!(last <= 2 * all.div_ceil(updates) + READY_FRAMES, "{last}");
    }

    /// A probe that leaves and comes in again before its second update is a
    /// new one: a first update, then its second.
    #[test]
    fn a_probe_that_comes_in_again_starts_over() {
        let mut s = Schedule::new();
        let mut out = Vec::new();
        s.enter(9);
        s.next(1.0, &mut out);
        assert_eq!(out[0], 9);
        s.enter(9);
        s.next(1.0, &mut out);
        assert_eq!(out[0], 9);
        for frame in 2..=READY_FRAMES + 1 {
            s.next(1.0, &mut out);
            assert_eq!(out.contains(&9), frame == READY_FRAMES + 1, "frame {frame}");
        }
    }

    #[test]
    fn rotations_are_unit() {
        for seed in 0..64 {
            let q = rotation(seed);
            let n: f32 = q.iter().map(|c| c * c).sum();
            assert!((n - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn the_streams_hold_every_ray() {
        let config = GiConfig::default();
        let rays = gi_stream(&config);
        assert_eq!(rays.class, RayClass::Nearest);
        // Every probe ray, then the cache's, then the lamps'.
        let lamps = gather::LAMP_RAYS;
        assert_eq!(rays.capacity, MAX_RAYS + config.cache.rays + lamps);
        assert_eq!(rays.run, 1);
        let shadows = shadow_stream(&config.cache);
        assert_eq!(shadows.run, 1);
        assert_eq!(shadows.class, RayClass::Occlusion);
        // Two shadow rays and two light queries a cache ray at most (its
        // hit's and its cell's), one a probe ray (its hit lit on the spot) and
        // one a lamps' ray; and the ways between hits, cells and lamps.
        let ways = config.cache.rays + config.cache.cells();
        assert_eq!(
            shadows.capacity,
            MAX_RAYS + 2 * config.cache.rays + ways + lamps
        );
        assert_eq!(
            light_batch(&config.cache).capacity,
            MAX_RAYS + 2 * config.cache.rays + lamps
        );
        assert_ne!(rays.rays, shadows.rays);
        assert!(GI_LAMPS_SNIPPET
            .source
            .contains(&format!("const LAMP_RAYS: u32 = {lamps}u;")));
        assert_eq!(
            GI_RAYS_SNIPPET
                .source
                .split_once("struct CachePending {")
                .map(|(_, rest)| 4 * rest.split_once('}').unwrap().0.matches(",\n").count() as u64),
            Some(cache::CELL_PENDING_BYTES)
        );
    }
}

#[cfg(test)]
mod shader_tests {
    use super::*;

    fn validate(label: &str, source: &str, snippets: &[helio_core::shader::ShaderSnippet]) {
        let text = helio_core::shader::resolve_with(source, snippets);
        let module = wgpu::naga::front::wgsl::parse_str(&text)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&text)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&text)));
        // Every probe ray or pixel runs these: no per-frame table (the
        // atmosphere's directional lights) indexed through a value, which
        // copies the whole table per invocation.
        let copies = helio_core::shader::value_array_copies(&text).unwrap();
        assert!(copies.is_empty(), "{label}: {copies:#?}");
    }

    #[test]
    fn shaders_validate() {
        validate(
            "gi_cache",
            include_str!("../shaders/gi_cache.wgsl"),
            &cache::SNIPPETS,
        );
        validate(
            "gi_update",
            include_str!("../shaders/gi_update.wgsl"),
            &UPDATE_SNIPPETS,
        );
        validate(
            "gi_light",
            include_str!("../shaders/gi_light.wgsl"),
            &light::SNIPPETS,
        );
        validate(
            "gi_integrate",
            include_str!("../shaders/gi_integrate.wgsl"),
            &integrate::SNIPPETS,
        );
        validate(
            "gi_resolve",
            include_str!("../shaders/gi_resolve.wgsl"),
            &RESOLVE_SNIPPETS,
        );
        validate(
            "gi_gather",
            include_str!("../shaders/gi_gather.wgsl"),
            &gather::SNIPPETS,
        );
    }

    #[test]
    fn entry_layouts_match_wgsl() {
        let update_src = helio_core::shader::resolve_with(
            include_str!("../shaders/gi_update.wgsl"),
            &UPDATE_SNIPPETS,
        );
        let update_entries = GiPass::layout_entries();
        for entry in ["gi_reset", "gi_select", "gi_rays_main"] {
            helio_core::shader::verify_entry_layout(&update_src, entry, &[(0, &update_entries)])
                .unwrap_or_else(|e| panic!("gi_update::{entry}: {e}"));
        }

        let integrate_src = helio_core::shader::resolve_with(
            include_str!("../shaders/gi_integrate.wgsl"),
            &integrate::SNIPPETS,
        );
        let integrate_entries = GiIntegratePass::layout_entries();
        helio_core::shader::verify_entry_layout(
            &integrate_src,
            "gi_integrate",
            &[(0, &integrate_entries)],
        )
        .unwrap_or_else(|e| panic!("gi_integrate: {e}"));

        let light_src = helio_core::shader::resolve_with(
            include_str!("../shaders/gi_light.wgsl"),
            &light::SNIPPETS,
        );
        let light_entries = GiLightPass::layout_entries();
        for entry in ["gi_light", "gi_light_header"] {
            helio_core::shader::verify_entry_layout(&light_src, entry, &[(0, &light_entries)])
                .unwrap_or_else(|e| panic!("gi_light::{entry}: {e}"));
        }
        let shadow_entries = GiShadowPass::layout_entries();
        for entry in ["gi_shadow", "gi_shadow_header"] {
            helio_core::shader::verify_entry_layout(&light_src, entry, &[(0, &shadow_entries)])
                .unwrap_or_else(|e| panic!("gi_shadow::{entry}: {e}"));
        }

        let air_src = helio_core::shader::resolve_with(
            include_str!("../shaders/gi_air.wgsl"),
            &air::SNIPPETS,
        );
        let air_entries = GiAirPass::layout_entries();
        helio_core::shader::verify_entry_layout(&air_src, "gi_air", &[(0, &air_entries)])
            .unwrap_or_else(|e| panic!("gi_air: {e}"));

        let resolve_src = helio_core::shader::resolve_with(
            include_str!("../shaders/gi_resolve.wgsl"),
            &RESOLVE_SNIPPETS,
        );
        let resolve_entries = GiResolvePass::entries();
        helio_core::shader::verify_entry_layout(
            &resolve_src,
            "gi_resolve",
            &[(0, &resolve_entries)],
        )
        .unwrap_or_else(|e| panic!("gi_resolve: {e}"));
        let mut resolve_pixels_entries = GiResolvePass::entries();
        resolve_pixels_entries.extend(GiResolvePass::gather_extra_entries());
        helio_core::shader::verify_entry_layout(
            &resolve_src,
            "gi_resolve_pixels",
            &[(0, &resolve_pixels_entries)],
        )
        .unwrap_or_else(|e| panic!("gi_resolve_pixels: {e}"));

        let cache_src = helio_core::shader::resolve_with(
            include_str!("../shaders/gi_cache.wgsl"),
            &cache::SNIPPETS,
        );
        let cache_entries = RadianceCache::layout_entries();
        let cache_args_entries = RadianceCache::args_layout_entries();
        for entry in ["cache_begin", "cache_end"] {
            helio_core::shader::verify_entry_layout(
                &cache_src,
                entry,
                &[
                    (0, cache_entries.as_slice()),
                    (1, cache_args_entries.as_slice()),
                ],
            )
            .unwrap_or_else(|e| panic!("gi_cache::{entry}: {e}"));
        }
        for entry in [
            "cache_scan",
            "cache_plan_main",
            "cache_select",
            "cache_rays",
        ] {
            helio_core::shader::verify_entry_layout(&cache_src, entry, &[(0, &cache_entries)])
                .unwrap_or_else(|e| panic!("gi_cache::{entry}: {e}"));
        }
        let fold_entries = RadianceCacheFold::layout_entries();
        helio_core::shader::verify_entry_layout(&cache_src, "cache_fold", &[(0, &fold_entries)])
            .unwrap_or_else(|e| panic!("gi_cache::cache_fold: {e}"));

        let gather_src = helio_core::shader::resolve_with(
            include_str!("../shaders/gi_gather.wgsl"),
            &gather::SNIPPETS,
        );
        let gather_rays_entries = gather::GiGatherPass::rays_entries();
        for entry in [
            "gather_rays",
            "gather_more_header",
            "gather_more",
            "gather_lamps",
        ] {
            helio_core::shader::verify_entry_layout(
                &gather_src,
                entry,
                &[(0, &gather_rays_entries)],
            )
            .unwrap_or_else(|e| panic!("gi_gather::{entry}: {e}"));
        }
        let gather_hits_entries = gather::GiGatherHitsPass::layout_entries();
        for entry in ["gather_hits", "gather_hits_header"] {
            helio_core::shader::verify_entry_layout(
                &gather_src,
                entry,
                &[(0, &gather_hits_entries)],
            )
            .unwrap_or_else(|e| panic!("gi_gather::{entry}: {e}"));
        }
        let gather_shadow_entries = gather::GiGatherShadowPass::layout_entries();
        for entry in ["gather_shadow", "gather_shadow_header"] {
            helio_core::shader::verify_entry_layout(
                &gather_src,
                entry,
                &[(0, &gather_shadow_entries)],
            )
            .unwrap_or_else(|e| panic!("gi_gather::{entry}: {e}"));
        }
    }
}
