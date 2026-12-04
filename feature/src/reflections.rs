//! Traced reflections (`gi_reflect.wgsl`, README.md "Reflections"; Helio's
//! `docs/architecture/rendering.md`, r4): a ray a block of internal pixels
//! along a direction drawn from the pixel's specular lobe, through the
//! frame's ray streams with its material in full. A hit the last frame showed
//! takes its lit colour there (`history::PREVIOUS_LIT`,
//! [`ReflectionConfig::screen_hits`]); any other, its diffuse light
//! from the frame's radiance cache as GI lights a hit and its specular light
//! from a further ray while the surface is smooth (up to
//! [`ReflectionConfig::bounces`] more, then the probes'), filtered by the
//! frame's denoiser as a radiance signal, and published as one of the
//! frame's indirect-specular layers, which the lighting composites. Rougher
//! surfaces take the probes' light along their lobe. Frame contracts only.
//!
//! It is GI's because it lights its hits with what GI holds (the cache, the
//! probes, the sky as GI reads it), as Lumen's reflections are Lumen's.
//!
//! Passes: [`GiReflectRaysPass`] (the stream `gi_reflections`), the kinds'
//! tracers; a bounce at a time, [`GiReflectBouncePass`] (the hits into each
//! pixel's path, the next stream's rays) and the tracers; then
//! [`GiReflectLightPass`] (the last hits, the paths as the denoiser's
//! samples), the denoiser, [`GiReflectApplyPass`] (the layer).
//!
//! **Cost** scales with traced pixels (internal pixels over the block) for the
//! pixels' own rays and with the paths that go on for every bounce after: a
//! bounce's stream holds those alone, packed, and its tracers and its reader
//! dispatch indirectly over them. Nothing scales with the scene. A ray, its
//! material at the hit and a cache read each (a hit taken from the screen:
//! four reads of the last frame in the cache's place, no further ray);
//! surfaces rougher than the
//! traced limit cost no ray, and a path goes on only from a hit smooth enough
//! to trace. Memory a traced pixel: 32 bytes of path, a stream a bounce (80
//! bytes) and 4 bytes a bounce of its rows' texels.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::{ResourceBuilder, ResourceSize};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::denoise::{self, Filtered, Signal, TraceBlock};
use helio_frame_api::history::{self, Need};
use helio_frame_api::rays::radiance_cache;
use helio_frame_api::rays::stream::{self, RayClass, Stream, StreamBuffers, SurfaceDetail};

use crate::gather::{
    depth_texture, dispatch, gbuffer, layout, storage_texture, view_entry, AnswerWord, GBuffer,
    HitLighting, SNIPPETS,
};
use crate::{buffer, compute, entry, storage, texture, uniform};

/// The most rays a reflection's path goes on with after the pixel's own.
pub const MAX_REFLECTION_BOUNCES: u32 = 3;

/// The streams of a path's rays: the pixel's own, then one a bounce.
const STREAMS: [&str; 1 + MAX_REFLECTION_BOUNCES as usize] = [
    "gi_reflections",
    "gi_reflections_bounce_1",
    "gi_reflections_bounce_2",
    "gi_reflections_bounce_3",
];

/// Bytes of `ReflectPath` (gi_reflect.wgsl).
const PATH_BYTES: u64 = 32;

/// Graph key of the paths between the passes.
const REFLECT_PATHS: &str = "gi_reflect_paths";

/// What traced reflections trace.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflectionConfig {
    /// The block of internal pixels one ray stands for.
    pub block: TraceBlock,
    /// The roughest surface that traces a ray; rougher ones take the
    /// probes' light.
    pub max_roughness: f32,
    /// The most rays a path goes on with after the pixel's own, from hits
    /// smooth enough to trace (0 to [`MAX_REFLECTION_BOUNCES`]); past the
    /// last, a hit's specular lobe takes the probes' light.
    pub bounces: u32,
    /// Whether a hit the last frame showed takes that pixel's lit colour in
    /// place of being lit (and ends its path there).
    pub screen_hits: bool,
}

impl ReflectionConfig {
    /// The denoiser's signal the reflections write.
    pub fn signal(&self) -> Signal {
        Signal::radiance("gi_reflections", self.block)
    }
}

/// The stream of the reflection rays of bounce `bounce` (0: the pixels' own;
/// at most [`MAX_REFLECTION_BOUNCES`]) for `traced` texels: a texel's ray at
/// its index, its hit's material in full.
pub fn reflection_stream(bounce: u32, traced: [u32; 2]) -> Stream {
    Stream::new(
        STREAMS[bounce as usize],
        RayClass::Nearest,
        (traced[0] * traced[1]).max(1),
    )
    .with_detail(SurfaceDetail::Full)
}

/// `ReflectFrame` (gi_reflect.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
struct GpuReflectFrame {
    size: [u32; 4],
    info: [u32; 4],
    tuning: [f32; 4],
    forward: [f32; 4],
    eye: [f32; 4],
    /// The camera's view-projection (jittered), which places a hit on the
    /// last frame.
    view_proj: [f32; 16],
}

const FRAME_BYTES: u64 = std::mem::size_of::<GpuReflectFrame>() as u64;
const TAGS: u32 = 1;
const DENOISED: u32 = 2;

/// Graph key of the frame's `ReflectFrame` between the passes.
const REFLECT_FRAME: &str = "gi_reflect_frame";

fn module(device: &wgpu::Device) -> wgpu::ShaderModule {
    helio_core::shader::module_with(
        device,
        "GI reflections",
        helio_core::include_wgsl!("../shaders/gi_reflect.wgsl"),
        &SNIPPETS,
    )
}

/// The bindings every reflection kernel that reads the screen takes (0..5):
/// the frame, the camera, depth, normal, surface tags, ORM.
fn surface_entries() -> [wgpu::BindGroupLayoutEntry; 6] {
    [
        uniform(0, FRAME_BYTES),
        storage(1, true),
        depth_texture(2),
        texture(3),
        texture(4),
        texture(5),
    ]
}

fn surface_bindings<'a>(
    frame: &'a wgpu::Buffer,
    camera: &'a wgpu::Buffer,
    g: &GBuffer<'a>,
) -> [wgpu::BindGroupEntry<'a>; 6] {
    [
        entry(0, frame),
        entry(1, camera),
        view_entry(2, g.depth),
        view_entry(3, g.normal),
        view_entry(4, g.tags.unwrap_or(g.normal)),
        view_entry(5, g.orm),
    ]
}

fn kernel(
    device: &wgpu::Device,
    name: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
    constants: &[(&str, f64)],
) -> (wgpu::BindGroupLayout, helio_core::shader::DeferredCompute) {
    let layout = layout(device, name, entries);
    let pipeline_layout = crate::pipeline_layout(device, name, &layout);
    let pipeline = compute(device, &module(device), &pipeline_layout, name, constants);
    (layout, pipeline)
}

fn groups(size: [u32; 2]) -> [u32; 2] {
    [size[0].div_ceil(8), size[1].div_ceil(8)]
}

/// A stream of a path's rays as its generator pass holds it.
struct PathRays {
    signal: Signal,
    stream: Stream,
    answers: Arc<stream::Answers>,
    stats: helio_core::FrameStats,
    stat: helio_core::StatSlot,
    /// Whether the stream holds the paths that go on alone, packed on the
    /// GPU (a bounce's), else a row a traced pixel (the pixels' own).
    packed: bool,
    /// Graph key of the rows' buffer.
    rows_key: &'static str,
    rows: Option<PathBuffers>,
}

/// A [`PathRays`]' buffers for up to `capacity` rows.
struct PathBuffers {
    stream: StreamBuffers,
    /// A packed stream's count and each row's texel (`rows_out`,
    /// gi_reflect.wgsl); else unread.
    texels: wgpu::Buffer,
    capacity: u32,
}

impl PathRays {
    fn new(
        signal: Signal,
        stream: Stream,
        answers: Arc<stream::Answers>,
        stats: &helio_core::FrameStats,
        packed: bool,
    ) -> Self {
        Self {
            signal,
            stream,
            answers,
            stats: stats.clone(),
            stat: stream.stat(stats),
            packed,
            rows_key: helio_frame_api::static_name(&format!("{}_texels", stream.name)),
            rows: None,
        }
    }

    /// The stream's resource names.
    fn writes(&self) -> Vec<&'static str> {
        let s = &self.stream;
        let mut writes = vec![s.header, s.rays, s.hits, self.rows_key];
        writes.extend(s.surfaces);
        writes
    }

    /// Texels of a frame of `size` internal pixels.
    fn traced(&self, size: [u32; 2]) -> [u32; 2] {
        self.signal.traced_size([size[0].max(1), size[1].max(1)])
    }

    /// Holds this frame's rows and returns the most there can be. A packed
    /// stream starts the frame empty (its generator counts it), the other
    /// holds them all.
    fn prepare(&mut self, ctx: &PrepareContext) -> u32 {
        let traced = self.traced([ctx.width, ctx.height]);
        let count = traced[0] * traced[1];
        if self.rows.as_ref().is_none_or(|r| r.capacity < count) {
            let stream = Stream {
                capacity: count,
                ..self.stream
            };
            let texels = if self.packed { 1 + u64::from(count) } else { 4 };
            self.rows = Some(PathBuffers {
                stream: StreamBuffers::new(ctx.device, &stream),
                texels: buffer(
                    ctx.device,
                    "GI reflect texels",
                    texels * 4,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                ),
                capacity: count,
            });
        }
        if let Some(rows) = &self.rows {
            rows.stream
                .set_count(ctx.queue, if self.packed { 0 } else { count });
        }
        if !self.packed {
            self.stats.add(self.stat, u64::from(count));
        }
        count
    }

    fn publish(&self, frame: &mut helio_core::ResourceRegistry<'_>, writer: &'static str) {
        if let Some(rows) = &self.rows {
            rows.stream.publish(&self.stream, frame, writer);
            frame.write_buffer_binding(self.rows_key, &rows.texels, writer);
        }
    }
}

/// Each traced pixel's reflection ray: the first stream's generator.
pub struct GiReflectRaysPass {
    config: ReflectionConfig,
    out: PathRays,
    /// Each traced pixel's path, which the bounces and the last hits' light
    /// keep.
    paths: Option<(wgpu::Buffer, u64)>,
    frame: wgpu::Buffer,
    gpu: GpuReflectFrame,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
    writes: &'static [&'static str],
}

impl GiReflectRaysPass {
    fn new(device: &wgpu::Device, config: ReflectionConfig, out: PathRays) -> Self {
        let mut entries = surface_entries().to_vec();
        entries.push(storage(7, false));
        let (layout, pipeline) = kernel(device, "reflect_rays", &entries, &[]);
        let mut writes = vec![REFLECT_FRAME, REFLECT_PATHS];
        writes.extend(out.writes());
        Self {
            config,
            out,
            paths: None,
            frame: buffer(
                device,
                "GI reflect frame",
                FRAME_BYTES,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            gpu: GpuReflectFrame::default(),
            layout,
            pipeline,
            cache: helio_core::gpu_cache::GpuCache::new(),
            writes: helio_frame_api::static_names(&writes),
        }
    }
}

impl RenderPass for GiReflectRaysPass {
    fn name(&self) -> &'static str {
        "GIReflectRays"
    }

    fn reads(&self) -> &'static [&'static str] {
        &[
            helio_frame_api::gbuffer::GROUP,
            helio_frame_api::gbuffer::DEPTH,
        ]
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read(helio_frame_api::gbuffer::GROUP);
        builder.read_optional(helio_frame_api::gbuffer::SURFACE);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let size = [ctx.width.max(1), ctx.height.max(1)];
        let traced = self.out.traced(size);
        let count = self.out.prepare(ctx);
        let bytes = u64::from(count.max(1)) * PATH_BYTES;
        if self.paths.as_ref().is_none_or(|(_, held)| *held < bytes) {
            let paths = buffer(
                ctx.device,
                "GI reflect paths",
                bytes,
                wgpu::BufferUsages::STORAGE,
            );
            self.paths = Some((paths, bytes));
        }
        let camera = ctx.camera_data;
        let p = camera.proj;
        let forward = camera.forward_far;
        let eye = camera.position_near;
        self.gpu = GpuReflectFrame {
            size: [size[0], size[1], traced[0], traced[1]],
            info: [
                self.config.block.side(),
                ctx.frame_num as u32,
                0,
                camera.view_info[3],
            ],
            tuning: [
                self.config.max_roughness,
                // A pixel's width a metre of view depth.
                2.0 / (p[5].abs().max(1e-12) * size[1] as f32),
                0.0,
                0.0,
            ],
            forward: [forward[0], forward[1], forward[2], 0.0],
            eye: [eye[0], eye[1], eye[2], 0.0],
            view_proj: camera.view_proj,
        };
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.out.answers.begin();
        let (Some(g), Some(rows)) = (gbuffer(ctx.registry, ctx.depth), &self.out.rows) else {
            return Ok(());
        };
        let mut gpu = self.gpu;
        if g.tags.is_some() {
            gpu.info[2] |= TAGS;
        }
        helio_core::upload::write_buffer(ctx.queue, &self.frame, 0, bytemuck::bytes_of(&gpu));
        let mut entries = surface_bindings(&self.frame, ctx.camera, &g).to_vec();
        entries.push(entry(7, &rows.stream.rays));
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI reflect rays"),
                layout: &self.layout,
                entries: &entries,
            },
        );
        let traced = [gpu.size[2], gpu.size[3]];
        let mut cmds = ctx.graphics_cmds();
        rows.stream.clear(&mut cmds);
        dispatch(
            ctx,
            &mut cmds,
            "GI reflections: rays",
            &group,
            &[(&self.pipeline, groups(traced))],
        );
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        if let Some((paths, _)) = &self.paths {
            frame.write_buffer_binding(REFLECT_FRAME, &self.frame, "GIReflectRays");
            frame.write_buffer_binding(REFLECT_PATHS, paths, "GIReflectRays");
            self.out.publish(frame, "GIReflectRays");
        }
    }
}

/// A kernel that reads one bounce's answered hits into their paths
/// (`reflect_bounce`, `reflect_last`), dispatched indirectly over its
/// stream's rows.
struct HitReader {
    stream: Stream,
    /// Graph key of the stream's rows' texels (a packed stream's).
    texels: &'static str,
    answer: AnswerWord,
    answer_buffer: wgpu::Buffer,
    lighting: HitLighting,
    seen: LastFrame,
    /// [`ReflectionConfig::screen_hits`].
    screen_hits: bool,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
}

/// What a hit reads of the last frame (`reflect_seen`, gi_reflect.wgsl): its
/// lit colour, its guides and the reprojection to it. A frame without all four
/// (a view's first, a host without history, screen hits off) binds one texel
/// of depth 0, which holds no hit.
struct LastFrame {
    nothing: wgpu::TextureView,
    nothing_depth: wgpu::TextureView,
    no_reprojection: wgpu::Buffer,
}

impl LastFrame {
    fn new(device: &wgpu::Device) -> Self {
        // Zero, as wgpu makes a texture nothing wrote.
        let texel = |format| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("GI reflect no last frame"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        Self {
            nothing: texel(history::PREVIOUS_LIT_FORMAT.to_wgpu()),
            nothing_depth: texel(history::PREVIOUS_DEPTH_FORMAT.to_wgpu()),
            no_reprojection: buffer(
                device,
                "GI reflect no reprojection",
                history::HistoryReprojection::BYTES,
                wgpu::BufferUsages::UNIFORM,
            ),
        }
    }

    fn entries() -> [wgpu::BindGroupLayoutEntry; 4] {
        [
            texture(28),
            texture(29),
            texture(30),
            uniform(31, history::HistoryReprojection::BYTES),
        ]
    }

    fn declare(builder: &mut ResourceBuilder) {
        for key in [
            history::PREVIOUS_LIT,
            history::PREVIOUS_DEPTH,
            history::PREVIOUS_NORMAL,
        ] {
            builder.read_optional(key);
        }
    }

    fn bind<'a>(
        &'a self,
        registry: &helio_core::ResourceRegistry<'a>,
        screen_hits: bool,
    ) -> [wgpu::BindGroupEntry<'a>; 4] {
        let view = |name: &'static str| registry.texture_view(helio_core::ResourceKey::new(name));
        let held = if screen_hits {
            match (
                view(history::PREVIOUS_LIT),
                view(history::PREVIOUS_DEPTH),
                view(history::PREVIOUS_NORMAL),
                registry.buffer_binding(history::REPROJECTION),
            ) {
                (Some(lit), Some(depth), Some(normal), Some(reprojection)) => {
                    Some((lit, depth, normal, reprojection))
                }
                _ => None,
            }
        } else {
            None
        };
        match held {
            Some((lit, depth, normal, reprojection)) => [
                view_entry(28, lit),
                view_entry(29, depth),
                view_entry(30, normal),
                entry(31, reprojection),
            ],
            None => [
                view_entry(28, &self.nothing),
                view_entry(29, &self.nothing_depth),
                view_entry(30, &self.nothing),
                entry(31, &self.no_reprojection),
            ],
        }
    }
}

impl HitReader {
    /// Kernel `entry_point` for bounce `bounce`'s `stream`, whose rows'
    /// texels are under `texels`, binding `outputs` besides what it reads.
    fn new(
        device: &wgpu::Device,
        entry_point: &str,
        bounce: u32,
        (stream, texels): (Stream, &'static str),
        answers: Arc<stream::Answers>,
        screen_hits: bool,
        outputs: &[wgpu::BindGroupLayoutEntry],
    ) -> Self {
        let mut entries = vec![
            uniform(0, FRAME_BYTES),
            storage(8, false),
            storage(10, true),
            storage(11, true),
            storage(12, true),
            uniform(17, 16),
            storage(26, true),
        ];
        entries.extend_from_slice(outputs);
        entries.extend(HitLighting::entries());
        entries.extend(LastFrame::entries());
        let (layout, pipeline) = kernel(
            device,
            entry_point,
            &entries,
            &[("REFLECT_BOUNCE", f64::from(bounce))],
        );
        let answer_buffer = buffer(
            device,
            "GI reflect answer",
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        Self {
            answer: AnswerWord::new(&answer_buffer, 0, answers),
            answer_buffer,
            lighting: HitLighting::new(device),
            seen: LastFrame::new(device),
            screen_hits,
            layout,
            pipeline,
            cache: helio_core::gpu_cache::GpuCache::new(),
            stream,
            texels,
        }
    }

    /// The resources the kernel reads.
    fn reads(&self) -> Vec<&'static str> {
        let s = &self.stream;
        let mut reads = vec![
            REFLECT_FRAME,
            REFLECT_PATHS,
            s.header,
            s.rays,
            s.hits,
            self.texels,
        ];
        reads.extend(s.surfaces);
        reads.extend(HitLighting::READS);
        reads
    }

    /// The kernel's bind group with `outputs` and the stream's header (its
    /// dispatch), or `None` where something it reads was not published this
    /// frame. After the stream's tracers.
    fn bind<'a>(
        &mut self,
        ctx: &PassContext<'a>,
        outputs: &[wgpu::BindGroupEntry],
    ) -> Option<(wgpu::BindGroup, &'a wgpu::Buffer)> {
        self.answer.write(ctx.queue);
        let binding = |name: &str| ctx.registry.buffer_binding(name);
        let (Some(frame), Some(paths), Some(header), Some(rays), Some(texels)) = (
            binding(REFLECT_FRAME),
            binding(REFLECT_PATHS),
            binding(self.stream.header),
            binding(self.stream.rays),
            binding(self.texels),
        ) else {
            return None;
        };
        let (Some(hits), Some(surfaces), Some(lit)) = (
            binding(self.stream.hits),
            self.stream.surfaces.and_then(binding),
            self.lighting.bind(ctx.registry),
        ) else {
            return None;
        };
        let mut entries = vec![
            entry(0, frame),
            entry(8, paths),
            entry(10, texels),
            entry(11, hits),
            entry(12, surfaces),
            entry(17, &self.answer_buffer),
            entry(26, rays),
        ];
        entries.extend_from_slice(outputs);
        entries.extend(lit);
        entries.extend(self.seen.bind(ctx.registry, self.screen_hits));
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI reflect hits"),
                layout: &self.layout,
                entries: &entries,
            },
        );
        Some((group, header))
    }
}

/// One bounce: what the last stream's rays met, into their paths, and the
/// next stream, packed: the rays of the paths that go on.
pub struct GiReflectBouncePass {
    name: &'static str,
    scope: &'static str,
    hits: HitReader,
    out: PathRays,
    finish_layout: wgpu::BindGroupLayout,
    finish: helio_core::shader::DeferredCompute,
    finish_cache: helio_core::gpu_cache::GpuCache,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl GiReflectBouncePass {
    /// The pass reading bounce `bounce`'s `stream` and generating `out`.
    fn new(
        device: &wgpu::Device,
        bounce: u32,
        stream: (Stream, &'static str),
        answers: Arc<stream::Answers>,
        screen_hits: bool,
        out: PathRays,
    ) -> Self {
        // A pass's name keys its pipelines and timings: one a bounce.
        let (name, scope) = [
            ("GIReflectBounce1", "GI reflections: bounce 1"),
            ("GIReflectBounce2", "GI reflections: bounce 2"),
            ("GIReflectBounce3", "GI reflections: bounce 3"),
        ][bounce as usize];
        let hits = HitReader::new(
            device,
            "reflect_bounce",
            bounce,
            stream,
            answers,
            screen_hits,
            &[storage(7, false), storage(9, false)],
        );
        let (finish_layout, finish) = kernel(
            device,
            "reflect_finish",
            &[storage(9, false), storage(14, false), storage(27, false)],
            &[("REFLECT_STAT", f64::from(out.stat.index()))],
        );
        let reads = hits.reads();
        let mut writes = out.writes();
        writes.extend([
            REFLECT_PATHS,
            radiance_cache::SLOTS,
            radiance_cache::ENTRIES,
        ]);
        Self {
            name,
            scope,
            reads: helio_frame_api::static_names(&reads),
            writes: helio_frame_api::static_names(&writes),
            hits,
            out,
            finish_layout,
            finish,
            finish_cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }
}

impl RenderPass for GiReflectBouncePass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        HitLighting::declare(builder);
        LastFrame::declare(builder);
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.out.prepare(ctx);
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.out.answers.begin();
        let Some(rows) = &self.out.rows else {
            return Ok(());
        };
        let outputs = [entry(7, &rows.stream.rays), entry(9, &rows.texels)];
        let Some((group, header)) = self.hits.bind(ctx, &outputs) else {
            return Ok(());
        };
        self.finish_cache.end_frame();
        let finish = self.finish_cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI reflect finish"),
                layout: &self.finish_layout,
                entries: &[
                    entry(9, &rows.texels),
                    entry(14, &rows.stream.header),
                    entry(27, self.out.stats.buffer()),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        rows.stream.clear(&mut cmds);
        cmds.clear_buffer(&rows.texels, 0, Some(4));
        ctx.begin_gpu_scope(&mut cmds, self.scope);
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(self.scope),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, Some(&group), &[]);
            pass.set_pipeline(&self.hits.pipeline);
            pass.dispatch_workgroups_indirect(header, 0);
            pass.set_bind_group(0, Some(&finish), &[]);
            pass.set_pipeline(&self.finish);
            pass.dispatch_workgroups(1, 1, 1);
        }
        ctx.end_gpu_scope(&mut cmds, self.scope);
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        self.out.publish(frame, self.name);
    }
}

/// What each path's last ray met, lit; the paths as the denoiser's samples.
pub struct GiReflectLightPass {
    signal: Signal,
    outputs: Option<([wgpu::Texture; 2], [wgpu::TextureView; 2], [u32; 2])>,
    hits: HitReader,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl GiReflectLightPass {
    /// The pass reading bounce `bounce`'s `stream`, the paths' last.
    fn new(
        device: &wgpu::Device,
        signal: Signal,
        bounce: u32,
        stream: (Stream, &'static str),
        answers: Arc<stream::Answers>,
        screen_hits: bool,
    ) -> Self {
        let hits = HitReader::new(
            device,
            "reflect_last",
            bounce,
            stream,
            answers,
            screen_hits,
            &[],
        );
        let (layout, pipeline) = kernel(
            device,
            "reflect_light",
            &[
                uniform(0, FRAME_BYTES),
                storage(8, false),
                storage_texture(15, wgpu::TextureFormat::Rgba16Float),
                storage_texture(16, wgpu::TextureFormat::Rgba16Float),
            ],
            &[],
        );
        let reads = hits.reads();
        let mut writes = signal.inputs.to_vec();
        writes.extend([
            REFLECT_PATHS,
            radiance_cache::SLOTS,
            radiance_cache::ENTRIES,
        ]);
        Self {
            outputs: None,
            reads: helio_frame_api::static_names(&reads),
            writes: helio_frame_api::static_names(&writes),
            signal,
            hits,
            layout,
            pipeline,
            cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }

    /// The signal's textures as the last frame wrote them (for tests and
    /// tools that read them back): a texel a block.
    pub fn signal_textures(&self) -> Option<&[wgpu::Texture; 2]> {
        self.outputs.as_ref().map(|(t, _, _)| t)
    }
}

impl RenderPass for GiReflectLightPass {
    fn name(&self) -> &'static str {
        "GIReflectLight"
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        HitLighting::declare(builder);
        LastFrame::declare(builder);
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let traced = self
            .signal
            .traced_size([ctx.width.max(1), ctx.height.max(1)]);
        if self.outputs.as_ref().is_none_or(|(_, _, s)| *s != traced) {
            let make = || {
                ctx.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("GI reflect signal"),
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
                })
            };
            let textures = [make(), make()];
            let views = [0, 1].map(|i| textures[i].create_view(&Default::default()));
            self.outputs = Some((textures, views, traced));
        }
        let (Some((last, header)), Some(frame), Some(paths)) = (
            self.hits.bind(ctx, &[]),
            ctx.registry.buffer_binding(REFLECT_FRAME),
            ctx.registry.buffer_binding(REFLECT_PATHS),
        ) else {
            self.outputs = None;
            return Ok(());
        };
        let Some((_, [signal0, signal1], _)) = &self.outputs else {
            return Ok(());
        };
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI reflect light"),
                layout: &self.layout,
                entries: &[
                    entry(0, frame),
                    entry(8, paths),
                    view_entry(15, signal0),
                    view_entry(16, signal1),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        const SCOPE: &str = "GI reflections: light";
        ctx.begin_gpu_scope(&mut cmds, SCOPE);
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(SCOPE),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, Some(&last), &[]);
            pass.set_pipeline(&self.hits.pipeline);
            pass.dispatch_workgroups_indirect(header, 0);
            pass.set_bind_group(0, Some(&group), &[]);
            pass.set_pipeline(&self.pipeline);
            let [x, y] = groups(traced);
            pass.dispatch_workgroups(x, y, 1);
        }
        ctx.end_gpu_scope(&mut cmds, SCOPE);
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        if let Some((_, views, _)) = &self.outputs {
            for (name, view) in self.signal.inputs.iter().zip(views) {
                frame.write_texture_binding(*name, view, "GIReflectLight");
            }
        }
    }
}

/// The frame's indirect-specular layer at every pixel.
pub struct GiReflectApplyPass {
    /// The radiance read: the denoiser's output, or the signal itself.
    filtered: Filtered,
    layer: &'static str,
    /// This pass's copy of the frame, flagged with what `filtered` is.
    frame: wgpu::Buffer,
    gpu: GpuReflectFrame,
    lighting: HitLighting,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
    reads: &'static [&'static str],
}

impl GiReflectApplyPass {
    fn new(
        device: &wgpu::Device,
        config: ReflectionConfig,
        filtered: Filtered,
        layer: &'static str,
    ) -> Self {
        let mut entries = surface_entries().to_vec();
        entries.extend([
            storage_texture(6, wgpu::TextureFormat::Rgba16Float),
            texture(13),
        ]);
        entries.extend(HitLighting::entries());
        let (layout, pipeline) = kernel(device, "reflect_apply", &entries, &[]);
        let mut reads = vec![
            helio_frame_api::gbuffer::GROUP,
            helio_frame_api::gbuffer::DEPTH,
            filtered.textures[0],
        ];
        reads.extend(HitLighting::READS);
        let mut gpu = GpuReflectFrame::default();
        gpu.info[0] = config.block.side();
        gpu.tuning[0] = config.max_roughness;
        gpu.info[2] = if filtered.denoiser.is_some() {
            DENOISED
        } else {
            0
        };
        Self {
            frame: buffer(
                device,
                "GI reflect apply frame",
                FRAME_BYTES,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            gpu,
            lighting: HitLighting::new(device),
            layout,
            pipeline,
            cache: helio_core::gpu_cache::GpuCache::new(),
            reads: helio_frame_api::static_names(&reads),
            filtered,
            layer,
        }
    }
}

impl RenderPass for GiReflectApplyPass {
    fn name(&self) -> &'static str {
        "GIReflectApply"
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn declare_resources(&self, builder: &mut ResourceBuilder) {
        builder.read(helio_frame_api::gbuffer::GROUP);
        builder.read_optional(helio_frame_api::gbuffer::SURFACE);
        HitLighting::declare(builder);
        builder.write_color_raw(
            self.layer,
            wgpu::TextureFormat::Rgba16Float,
            ResourceSize::ScaledInternal { divisor: 1 },
        );
        builder.with_extra_usage(
            wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let size = [ctx.width.max(1), ctx.height.max(1)];
        let eye = ctx.camera_data.position_near;
        self.gpu.size = [size[0], size[1], 0, 0];
        self.gpu.eye = [eye[0], eye[1], eye[2], 0.0];
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let radiance = ctx
            .registry
            .texture_view(helio_core::ResourceKey::new(self.filtered.textures[0]));
        let (Some(g), Some(radiance), Some(layer), Some(lit)) = (
            gbuffer(ctx.registry, ctx.depth),
            radiance,
            ctx.resource_pool.get_view(self.layer),
            self.lighting.bind(ctx.registry),
        ) else {
            // Nothing traced this frame: the layer covers nothing, so the
            // lighting keeps its probes of the environment.
            if let Some(layer) = ctx.resource_pool.get_view(self.layer) {
                let mut cmds = ctx.graphics_cmds();
                drop(cmds.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("GI reflections: nothing"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: layer,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                }));
            }
            return Ok(());
        };
        let mut gpu = self.gpu;
        if g.tags.is_some() {
            gpu.info[2] |= TAGS;
        }
        helio_core::upload::write_buffer(ctx.queue, &self.frame, 0, bytemuck::bytes_of(&gpu));
        let mut entries = surface_bindings(&self.frame, ctx.camera, &g).to_vec();
        entries.extend([view_entry(6, layer), view_entry(13, radiance)]);
        entries.extend(lit);
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI reflect apply"),
                layout: &self.layout,
                entries: &entries,
            },
        );
        let size = [gpu.size[0], gpu.size[1]];
        let mut cmds = ctx.graphics_cmds();
        dispatch(
            ctx,
            &mut cmds,
            "GI reflections: layer",
            &group,
            &[(&self.pipeline, groups(size))],
        );
        Ok(())
    }
}

/// Adds the reflections' passes (after GI's update and the G-buffer, before
/// the lighting), publishing into `layer`.
pub(crate) fn build(
    build: &mut helio_feature_api::NodeBuild<'_, '_>,
    config: ReflectionConfig,
    layer: &'static str,
) -> Result<(), String> {
    // The denoiser reads the frame's history; asked for here so its
    // publisher's passes come before the denoiser's.
    history::request(
        build,
        if config.screen_hits {
            Need::Lit
        } else {
            Need::Pixels
        },
    )?;
    let signal = config.signal();
    let frame = build.env.frame;
    let traced = signal.traced_size([frame.internal_width.max(1), frame.internal_height.max(1)]);
    let device = build.env.device.clone();
    let stats = build.env.stats.clone();
    let bounces = config.bounces.min(MAX_REFLECTION_BOUNCES);
    let mut stream = reflection_stream(0, traced);
    let mut answers = stream::answers(build.env, &stream);
    let rays = PathRays::new(signal, stream, answers.clone(), &stats, false);
    let mut texels = rays.rows_key;
    build
        .graph
        .add_pass(Box::new(GiReflectRaysPass::new(&device, config, rays)));
    stream::trace(build, &stream)?;
    for bounce in 0..bounces {
        let next = reflection_stream(bounce + 1, traced);
        let next_answers = stream::answers(build.env, &next);
        let out = PathRays::new(signal, next, next_answers.clone(), &stats, true);
        let next_texels = out.rows_key;
        build.graph.add_pass(Box::new(GiReflectBouncePass::new(
            &device,
            bounce,
            (stream, texels),
            answers,
            config.screen_hits,
            out,
        )));
        (stream, texels, answers) = (next, next_texels, next_answers);
        stream::trace(build, &stream)?;
    }
    build.graph.add_pass(Box::new(GiReflectLightPass::new(
        &device,
        signal,
        bounces,
        (stream, texels),
        answers,
        config.screen_hits,
    )));
    let filtered = denoise::filter(build, &signal)?;
    build.graph.add_pass(Box::new(GiReflectApplyPass::new(
        &device, config, filtered, layer,
    )));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_validates_and_its_frame_has_its_layout() {
        let source =
            helio_core::shader::resolve_with(include_str!("../shaders/gi_reflect.wgsl"), &SNIPPETS);
        let module = wgpu::naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        let mut layouter = wgpu::naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();
        let (handle, _) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("ReflectFrame"))
            .unwrap();
        assert_eq!(u64::from(layouter[handle].size), FRAME_BYTES);
        assert!(source.contains("const REFLECT_TAGS: u32 = 1u;"));
        assert!(source.contains("const REFLECT_DENOISED: u32 = 2u;"));
        assert_eq!((TAGS, DENOISED), (1, 2));
        let (path, _) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("ReflectPath"))
            .unwrap();
        assert_eq!(u64::from(layouter[path].size), PATH_BYTES);
        assert_eq!(
            denoise::RADIANCE_MISS,
            65504.0,
            "the shader's miss distance"
        );
    }
}
