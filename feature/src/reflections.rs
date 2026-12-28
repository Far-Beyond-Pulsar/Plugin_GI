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
//! **Cost** scales with the traced pixels (internal pixels over the block) that
//! have a ray, and with the paths that go on for every bounce after: each
//! stream holds those alone, packed, and its tracers and its reader dispatch
//! indirectly over them. Nothing scales with the scene. A ray, its
//! material at the hit and a cache read each (a hit taken from the screen:
//! four reads of the last frame in the cache's place, no further ray);
//! surfaces rougher than the
//! traced limit cost no ray, and a path goes on only from a hit smooth enough
//! to trace. The rougher lobes' guide (`gi_guide.wgsl`) adds three passes over
//! its cells, whatever the view. Memory a traced pixel: 32 bytes of path, 16 of
//! what it got of late, a stream a bounce (80 bytes) and 4 bytes a bounce of its
//! rows' texels; the guide's cells and what a frame tells them, 3.3 MiB.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::ports::{
    Access, Buffer, Contract, Io, Opt, Port, PortDecl, Ports, Texture,
};
use helio_core::{PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::gbuffer;
use helio_frame_api::lighting::{INDIRECT_DIFFUSE, INDIRECT_SPECULAR_LAYERS};
use helio_frame_api::denoise::{self, Filtered, Signal, TraceBlock};
use helio_frame_api::history::{self, Need};
use helio_frame_api::rays::light_samples::{self, LightBatch, LightBatchBuffers, LightBatchPorts};
use helio_frame_api::rays::radiance_cache;
use helio_frame_api::rays::stream::{
    self, RayClass, Stream, StreamBuffers, StreamPorts, SurfaceDetail,
};

use crate::gather::{
    depth_texture, dispatch, face_texture, gbuffer_views, layout, optional_surfaces, storage_texture,
    stream_rows, view_entry, AnswerWord, GBuffer, GBufferIn, Groups, HitLighting, HitPorts, GUIDE_CELLS, GUIDE_CELL_BYTES, GUIDE_CELL_ROWS,
    GUIDE_TOLD_BYTES, SNIPPETS,
};
use crate::{buffer, column, compute, entry, storage, texture, uniform, written};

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
const REFLECT_PATHS: Contract<Buffer> = column("gi_reflect_paths", PATH_BYTES);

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
    .with_origins()
}

/// The shadow rays of reflection hits finer than the cache (or uncached).
fn shadow_stream(traced: [u32; 2]) -> Stream {
    Stream::new(
        "gi_reflect_shadow",
        RayClass::Occlusion,
        (traced[0] * traced[1]).max(1),
    )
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
const REFLECT_FRAME: Contract<Buffer> = column("gi_reflect_frame", FRAME_BYTES);
/// Where the reflections' light comes from in each part of the scene
/// (`gi_guide.wgsl`), learned from their rays and kept across frames.
const REFLECT_GUIDE: Contract<Buffer> = column("gi_reflect_guide", GUIDE_CELL_BYTES);
const REFLECT_HIT_LIGHT: Contract<Buffer> = column("gi_reflect_hit_light", HIT_LIGHT_BYTES);
const REFLECT_HIT_HEAD: Contract<Buffer> = column("gi_reflect_hit_head", 4);
/// `ReflectOwnHit`'s bytes (`gi_reflect.wgsl`).
const HIT_LIGHT_BYTES: u64 = 112;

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
    g: &'a GBuffer,
) -> [wgpu::BindGroupEntry<'a>; 6] {
    [
        entry(0, frame),
        entry(1, camera),
        view_entry(2, &g.depth),
        view_entry(3, &g.normal),
        view_entry(4, g.tags.as_ref().unwrap_or(&g.normal)),
        view_entry(5, &g.orm),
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

/// The pins of a path's stream in the pass that generates it.
#[derive(Clone, Copy)]
struct PathPorts {
    stream: StreamPorts,
    texels: Port<Buffer>,
}

/// A stream of a path's rays as its generator pass holds it.
struct PathRays {
    signal: Signal,
    stream: Stream,
    answers: Arc<stream::Answers>,
    stats: helio_core::FrameStats,
    stat: helio_core::StatSlot,
    /// Graph key of the rows' buffer.
    rows_key: &'static str,
    header: wgpu::Buffer,
    /// This frame's rows.
    rows: Option<PathBuffers>,
}

/// A [`PathRays`]' buffers for one frame.
struct PathBuffers {
    stream: StreamBuffers,
    /// The stream's count and each row's texel (`rows_out`, gi_reflect.wgsl).
    texels: wgpu::Buffer,
}

impl PathRays {
    fn new(
        device: &wgpu::Device,
        signal: Signal,
        stream: Stream,
        answers: Arc<stream::Answers>,
        stats: &helio_core::FrameStats,
    ) -> Self {
        Self {
            signal,
            stream,
            answers,
            stats: stats.clone(),
            stat: stream.stat(stats),
            rows_key: helio_frame_api::static_name(&format!("{}_texels", stream.name)),
            header: stream::header_buffer(device, "GI reflect ray header"),
            rows: None,
        }
    }

    fn declare(&self, io: &mut Io) -> PathPorts {
        PathPorts {
            stream: self.stream.declare_owner(io),
            texels: io.publish(self.rows_key, column(self.rows_key, 4)),
        }
    }

    /// Texels of a frame of `size` internal pixels.
    fn traced(&self, size: [u32; 2]) -> [u32; 2] {
        self.signal.traced_size([size[0].max(1), size[1].max(1)])
    }

    /// Starts the frame's count at none: the stream's generator counts its rows
    /// (`reflect_finish`).
    fn prepare(&mut self, ctx: &PrepareContext) {
        stream::set_count(ctx.queue, &self.header, 0);
    }

    /// Takes this frame's rows, the most there can be.
    fn begin(&mut self, ctx: &PassContext, ports: &PathPorts) {
        let traced = self.traced([ctx.width, ctx.height]);
        let count = traced[0] * traced[1];
        let stream = Stream {
            capacity: count,
            ..self.stream
        };
        let texels = 1 + u64::from(count);
        self.rows = Some(PathBuffers {
            stream: StreamBuffers::of_frame(ctx, &stream, &ports.stream, &self.header),
            texels: ctx.lease_buffer(ports.texels, "GI reflect texels", texels * 4),
        });
    }

    fn publish(&self, ports: &PathPorts, io: &mut PassIo) {
        if let Some(rows) = &self.rows {
            rows.stream.publish(&ports.stream, io);
            io.publish_buffer(ports.texels, &rows.texels);
        }
    }
}

/// What the reflections' passes share in a frame beside their streams.
struct ReflectRows {
    /// Each traced pixel's path, which the bounces and the last hits' light
    /// keep.
    paths: wgpu::Buffer,
    lights: LightBatchBuffers,
    hit_light: wgpu::Buffer,
    hit_head: wgpu::Buffer,
}

/// The kernel that closes a packed stream: its header from its count, and its
/// statistic (`reflect_finish`).
struct Finish {
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
}

impl Finish {
    fn new(device: &wgpu::Device, out: &PathRays) -> Self {
        let (layout, pipeline) = kernel(
            device,
            "reflect_finish",
            &[storage(9, false), storage(14, false), storage(27, false)],
            &[("REFLECT_STAT", f64::from(out.stat.index()))],
        );
        Self {
            layout,
            pipeline,
            cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }

    fn bind(
        &mut self,
        device: &wgpu::Device,
        out: &PathRays,
        rows: &PathBuffers,
    ) -> wgpu::BindGroup {
        self.cache.end_frame();
        self.cache.bind_group(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI reflect finish"),
                layout: &self.layout,
                entries: &[
                    entry(9, &rows.texels),
                    entry(14, &rows.stream.header),
                    entry(27, out.stats.buffer()),
                ],
            },
        )
    }
}

/// The pins of [`GiReflectRaysPass`].
#[derive(Clone, Copy)]
struct RaysPorts {
    gbuffer: GBufferIn,
    face: Port<Texture>,
    guide: Port<Buffer>,
    frame: Port<Buffer>,
    paths: Port<Buffer>,
    hit_light: Port<Buffer>,
    hit_head: Port<Buffer>,
    lights: LightBatchPorts,
    out: PathPorts,
}

/// The reflection ray of each traced pixel that has one: the first stream's
/// generator.
pub struct GiReflectRaysPass {
    decls: Vec<PortDecl>,
    io: RaysPorts,
    config: ReflectionConfig,
    bounces: u32,
    out: PathRays,
    batch: LightBatch,
    light_header: wgpu::Buffer,
    guide: wgpu::Buffer,
    /// This frame's rows.
    rows: Option<ReflectRows>,
    frame: wgpu::Buffer,
    gpu: GpuReflectFrame,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
    finish: Finish,
}

impl GiReflectRaysPass {
    fn new(
        device: &wgpu::Device,
        config: ReflectionConfig,
        bounces: u32,
        out: PathRays,
        batch: LightBatch,
    ) -> Self {
        let mut entries = surface_entries().to_vec();
        entries.push(face_texture(46));
        entries.push(storage(47, false));
        entries.extend([7, 8, 9, 32, 42].map(|binding| storage(binding, false)));
        let (layout, pipeline) = kernel(device, "reflect_rays", &entries, &[]);
        let finish = Finish::new(device, &out);
        let mut io = Io::default();
        let ports = RaysPorts {
            gbuffer: GBufferIn::declare(&mut io),
            face: io.read(history::FACE.name, history::FACE),
            guide: io.publish("gi_reflect_guide", REFLECT_GUIDE),
            frame: io.publish("gi_reflect_frame", REFLECT_FRAME),
            paths: io.publish("gi_reflect_paths", REFLECT_PATHS),
            hit_light: io.publish("gi_reflect_hit_light", REFLECT_HIT_LIGHT),
            hit_head: io.publish("gi_reflect_hit_head", REFLECT_HIT_HEAD),
            lights: batch.declare_owner(&mut io),
            out: out.declare(&mut io),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            config,
            bounces,
            out,
            batch,
            light_header: stream::header_buffer(device, "GI reflect light header"),
            guide: buffer(
                device,
                "GI reflect guide",
                GUIDE_CELL_ROWS * GUIDE_CELL_BYTES,
                wgpu::BufferUsages::STORAGE,
            ),
            rows: None,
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
            finish,
        }
    }
}

impl RenderPass for GiReflectRaysPass {
    fn name(&self) -> &'static str {
        "GIReflectRays"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let size = [ctx.width.max(1), ctx.height.max(1)];
        let traced = self.out.traced(size);
        self.out.prepare(ctx);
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
        self.out.rows = None;
        self.rows = None;
        let g = gbuffer_views(ctx, &self.io.gbuffer);
        let mut gpu = self.gpu;
        if g.tags.is_some() {
            gpu.info[2] |= TAGS;
        }
        helio_core::upload::write_buffer(ctx.queue, &self.frame, 0, bytemuck::bytes_of(&gpu));
        let traced = [gpu.size[2], gpu.size[3]];
        let n = (traced[0] * traced[1]).max(1);
        let cap = n * (self.bounces + 1);
        let batch = LightBatch {
            capacity: cap,
            ..self.batch
        };
        self.out.begin(ctx, &self.io.out);
        let Some(rows) = &self.out.rows else {
            return Ok(());
        };
        let ReflectRows {
            paths,
            lights,
            hit_head,
            ..
        } = &*self.rows.insert(ReflectRows {
            paths: ctx.lease_buffer(self.io.paths, "GI reflect paths", u64::from(n) * PATH_BYTES),
            lights: LightBatchBuffers::of_frame(ctx, &batch, &self.io.lights, &self.light_header),
            hit_light: ctx.lease_buffer(
                self.io.hit_light,
                "GI reflect hit light",
                u64::from(cap) * HIT_LIGHT_BYTES,
            ),
            hit_head: ctx.lease_buffer(
                self.io.hit_head, "GI reflect hit head", u64::from(n) * 4),
        });
        let face = ctx.view(self.io.face);
        let mut entries = surface_bindings(&self.frame, ctx.camera, &g).to_vec();
        entries.push(view_entry(46, &face));
        entries.push(entry(47, &self.guide));
        entries.push(entry(7, &rows.stream.rays));
        entries.push(entry(8, paths));
        entries.push(entry(9, &rows.texels));
        entries.push(entry(
            32,
            rows.stream
                .origins
                .as_ref()
                .expect("gi_reflections has origins"),
        ));
        entries.push(entry(42, hit_head));
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI reflect rays"),
                layout: &self.layout,
                entries: &entries,
            },
        );
        let finish = self.finish.bind(ctx.device, &self.out, rows);
        let mut cmds = ctx.graphics_cmds();
        rows.stream.clear(&mut cmds);
        cmds.clear_buffer(&rows.texels, 0, Some(4));
        cmds.clear_buffer(&lights.header, 0, None);
        lights.clear(&mut cmds);
        const SCOPE: &str = "GI reflections: rays";
        ctx.begin_gpu_scope(&mut cmds, SCOPE);
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(SCOPE),
                timestamp_writes: None,
            });
            let [x, y] = groups(traced);
            pass.set_bind_group(0, Some(&group), &[]);
            pass.set_pipeline(&self.pipeline);
            pass.dispatch_workgroups(x, y, 1);
            pass.set_bind_group(0, Some(&finish), &[]);
            pass.set_pipeline(&self.finish.pipeline);
            pass.dispatch_workgroups(1, 1, 1);
        }
        ctx.end_gpu_scope(&mut cmds, SCOPE);
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        if let Some(rows) = &self.rows {
            ports.publish_buffer(self.io.frame, &self.frame);
            ports.publish_buffer(self.io.guide, &self.guide);
            ports.publish_buffer(self.io.paths, &rows.paths);
            ports.publish_buffer(self.io.hit_light, &rows.hit_light);
            ports.publish_buffer(self.io.hit_head, &rows.hit_head);
            rows.lights.publish(&self.io.lights, ports);
            self.out.publish(&self.io.out, ports);
        }
    }
}

/// The pins of what a [`HitReader`] reads.
#[derive(Clone, Copy)]
struct ReaderPorts {
    frame: Port<Buffer>,
    paths: Port<Buffer>,
    header: Port<Buffer>,
    rays: Port<Buffer>,
    texels: Port<Buffer>,
    hits: Port<Buffer>,
    surfaces: Port<Buffer>,
    lit: HitPorts,
    last: LastPorts,
}

/// A kernel that reads one bounce's answered hits into their paths
/// (`reflect_bounce`, `reflect_last`), dispatched indirectly over its
/// stream's rows.
struct HitReader {
    io: ReaderPorts,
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

/// The pins of what a hit reads of the last frame.
#[derive(Clone, Copy)]
struct LastPorts {
    lit: Opt<Texture>,
    depth: Opt<Texture>,
    normal: Opt<Texture>,
    reprojection: Opt<Buffer>,
}

impl LastPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            lit: io.maybe("history_previous_lit", history::PREVIOUS_LIT),
            depth: io.maybe("history_previous_depth", history::PREVIOUS_DEPTH),
            normal: io.maybe("history_previous_normal", history::PREVIOUS_NORMAL),
            reprojection: io.maybe("history_reprojection", history::REPROJECTION),
        }
    }
}

struct LastHeld {
    lit: wgpu::TextureView,
    depth: wgpu::TextureView,
    normal: wgpu::TextureView,
    reprojection: wgpu::Buffer,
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
                    texture_binding_view_dimension: None,
                })
                .create_view(&Default::default())
        };
        Self {
            nothing: texel(history::PREVIOUS_LIT_FORMAT),
            nothing_depth: texel(history::PREVIOUS_DEPTH_FORMAT),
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

    /// What the frame holds of the last one, `None` without all four.
    fn read(ctx: &PassContext, ports: &LastPorts, screen_hits: bool) -> Option<LastHeld> {
        if !screen_hits {
            return None;
        }
        Some(LastHeld {
            lit: ctx.try_view(ports.lit)?,
            depth: ctx.try_view(ports.depth)?,
            normal: ctx.try_view(ports.normal)?,
            reprojection: ctx.try_buffer(ports.reprojection)?,
        })
    }

    fn bind<'a>(&'a self, held: &'a Option<LastHeld>) -> [wgpu::BindGroupEntry<'a>; 4] {
        match held {
            Some(h) => [
                view_entry(28, &h.lit),
                view_entry(29, &h.depth),
                view_entry(30, &h.normal),
                entry(31, &h.reprojection),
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
        io: &mut Io,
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
            io: ReaderPorts {
                frame: io.optional("gi_reflect_frame", REFLECT_FRAME),
                paths: io.modify(
                    "gi_reflect_paths",
                    REFLECT_PATHS,
                    Access::StorageReadWrite,
                ),
                header: io.optional(stream.header, stream.header_contract()),
                rays: io.optional(stream.rays, stream.rays_contract()),
                texels: io.optional(texels, column(texels, 4)),
                hits: io.optional(stream.hits, stream.hits_contract()),
                surfaces: optional_surfaces(io, &stream),
                lit: HitPorts::declare(io, true),
                last: LastPorts::declare(io),
            },
        }
    }

    /// The kernel's bind group with `outputs` and the stream's header (its
    /// dispatch), or `None` where something it reads was not published this
    /// frame. After the stream's tracers.
    fn bind(
        &mut self,
        ctx: &PassContext,
        outputs: &[wgpu::BindGroupEntry],
    ) -> Option<(wgpu::BindGroup, wgpu::Buffer)> {
        self.answer.write(ctx.queue);
        let (Some(frame), Some(paths), Some(header), Some(rays), Some(texels)) = (
            written(ctx, self.io.frame),
            written(ctx, self.io.paths),
            written(ctx, self.io.header),
            written(ctx, self.io.rays),
            written(ctx, self.io.texels),
        ) else {
            return None;
        };
        let (Some(hits), Some(surfaces), Some(lit)) = (
            written(ctx, self.io.hits),
            written(ctx, self.io.surfaces),
            HitLighting::read(ctx, &self.io.lit),
        ) else {
            return None;
        };
        let last = LastFrame::read(ctx, &self.io.last, self.screen_hits);
        let mut entries = vec![
            entry(0, &frame),
            entry(8, &paths),
            entry(10, &texels),
            entry(11, &hits),
            entry(12, &surfaces),
            entry(17, &self.answer_buffer),
            entry(26, &rays),
        ];
        entries.extend_from_slice(outputs);
        entries.extend(self.lighting.bind(&lit));
        entries.extend(self.seen.bind(&last));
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

/// The pins of a bounce's and the last hits' light query and paths' light.
#[derive(Clone, Copy)]
struct QueuePorts {
    light_header: Port<Buffer>,
    light_queries: Port<Buffer>,
    hit_light: Port<Buffer>,
}

impl QueuePorts {
    fn declare(io: &mut Io, batch: &LightBatch) -> Self {
        let kept = Access::StorageReadWrite;
        Self {
            light_header: io.modify(batch.header, batch.header_contract(), kept),
            light_queries: io.modify(batch.queries, batch.queries_contract(), kept),
            hit_light: io.modify("gi_reflect_hit_light", REFLECT_HIT_LIGHT, kept),
        }
    }

    fn written(&self, ctx: &PassContext) -> Option<[wgpu::Buffer; 3]> {
        Some([
            written(ctx, self.light_header)?,
            written(ctx, self.light_queries)?,
            written(ctx, self.hit_light)?,
        ])
    }
}

/// One bounce: what the last stream's rays met, into their paths, and the
/// next stream, packed: the rays of the paths that go on.
pub struct GiReflectBouncePass {
    name: &'static str,
    scope: &'static str,
    decls: Vec<PortDecl>,
    queue: QueuePorts,
    out_ports: PathPorts,
    hits: HitReader,
    out: PathRays,
    finish: Finish,
}

impl GiReflectBouncePass {
    /// The pass reading bounce `bounce`'s `stream` and generating `out`.
    fn new(
        device: &wgpu::Device,
        bounce: u32,
        stream: (Stream, &'static str),
        batch: LightBatch,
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
        let mut io = Io::default();
        let hits = HitReader::new(
            device,
            "reflect_bounce",
            bounce,
            stream,
            answers,
            screen_hits,
            &[
                storage(7, false),
                storage(9, false),
                storage(32, false),
                storage(33, false),
                storage(34, false),
                storage(36, false),
            ],
            &mut io,
        );
        let finish = Finish::new(device, &out);
        let queue = QueuePorts::declare(&mut io, &batch);
        let out_ports = out.declare(&mut io);
        Self {
            name,
            scope,
            decls: io.into_ports(),
            queue,
            out_ports,
            hits,
            out,
            finish,
        }
    }
}

impl RenderPass for GiReflectBouncePass {
    fn name(&self) -> &'static str {
        self.name
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.out.prepare(ctx);
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.out.answers.begin();
        self.out.rows = None;
        let Some([light_header, light_queries, hit_light]) = self.queue.written(ctx) else {
            return Ok(());
        };
        self.out.begin(ctx, &self.out_ports);
        let Some(rows) = &self.out.rows else {
            return Ok(());
        };
        let outputs = [
            entry(7, &rows.stream.rays),
            entry(9, &rows.texels),
            entry(
                32,
                rows.stream
                    .origins
                    .as_ref()
                    .expect("gi_reflections bounce has origins"),
            ),
            entry(33, &light_header),
            entry(34, &light_queries),
            entry(36, &hit_light),
        ];
        let Some((group, header)) = self.hits.bind(ctx, &outputs) else {
            return Ok(());
        };
        let finish = self.finish.bind(ctx.device, &self.out, rows);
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
            pass.dispatch_workgroups_indirect(&header, 0);
            pass.set_bind_group(0, Some(&finish), &[]);
            pass.set_pipeline(&self.finish.pipeline);
            pass.dispatch_workgroups(1, 1, 1);
        }
        ctx.end_gpu_scope(&mut cmds, self.scope);
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        self.out.publish(&self.out_ports, ports);
    }
}

/// What each path's last ray met, lit from the cache and (where finer than
/// the cache or uncached) queued for direct light sampling (`reflect_last`).
pub struct GiReflectLightPass {
    decls: Vec<PortDecl>,
    queue: QueuePorts,
    hits: HitReader,
    header: helio_core::shader::DeferredCompute,
}

impl GiReflectLightPass {
    /// The pass reading bounce `bounce`'s `stream`, the paths' last.
    fn new(
        device: &wgpu::Device,
        bounce: u32,
        stream: (Stream, &'static str),
        batch: LightBatch,
        answers: Arc<stream::Answers>,
        screen_hits: bool,
    ) -> Self {
        let mut io = Io::default();
        let hits = HitReader::new(
            device,
            "reflect_last",
            bounce,
            stream,
            answers,
            screen_hits,
            &[storage(33, false), storage(34, false), storage(36, false)],
            &mut io,
        );
        let header = compute(
            device,
            &module(device),
            &crate::pipeline_layout(device, "GI reflect light header", &hits.layout),
            "reflect_light_header",
            &[],
        );
        let queue = QueuePorts::declare(&mut io, &batch);
        Self {
            decls: io.into_ports(),
            queue,
            hits,
            header,
        }
    }
}

impl RenderPass for GiReflectLightPass {
    fn name(&self) -> &'static str {
        "GIReflectLight"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let Some([light_header, light_queries, hit_light]) = self.queue.written(ctx) else {
            return Ok(());
        };
        let outputs = [
            entry(33, &light_header),
            entry(34, &light_queries),
            entry(36, &hit_light),
        ];
        let Some((group, header)) = self.hits.bind(ctx, &outputs) else {
            return Ok(());
        };
        let mut cmds = ctx.graphics_cmds();
        const SCOPE: &str = "GI reflections: light";
        ctx.begin_gpu_scope(&mut cmds, SCOPE);
        {
            let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(SCOPE),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, Some(&group), &[]);
            pass.set_pipeline(&self.hits.pipeline);
            pass.dispatch_workgroups_indirect(&header, 0);
            pass.set_pipeline(&self.header);
            pass.dispatch_workgroups(1, 1, 1);
        }
        ctx.end_gpu_scope(&mut cmds, SCOPE);
        Ok(())
    }
}

/// The pins of [`GiReflectShadowPass`].
#[derive(Clone, Copy)]
struct ReflectShadowPorts {
    frame: Port<Buffer>,
    hit_light: Port<Buffer>,
    hit_head: Port<Buffer>,
    light_header: Port<Buffer>,
    samples: Port<Buffer>,
    shadows: StreamPorts,
}

/// Reflection hits' light samples into shadow rays (`reflect_shadow`).
pub struct GiReflectShadowPass {
    decls: Vec<PortDecl>,
    io: ReflectShadowPorts,
    signal: Signal,
    bounces: u32,
    shadows: Stream,
    answers: Arc<stream::Answers>,
    /// The shadow stream's header, and this frame's rows.
    shadow_header: wgpu::Buffer,
    buffers: Option<StreamBuffers>,
    layout: wgpu::BindGroupLayout,
    shadow: helio_core::shader::DeferredCompute,
    header: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
}

impl GiReflectShadowPass {
    fn new(
        device: &wgpu::Device,
        signal: Signal,
        bounces: u32,
        shadows: Stream,
        batch: LightBatch,
        answers: Arc<stream::Answers>,
    ) -> Self {
        let entries = [
            uniform(0, FRAME_BYTES),
            storage(33, false),
            storage(35, true),
            storage(36, false),
            storage(37, false),
            storage(38, false),
            storage(40, false),
            storage(42, false),
        ];
        let layout = layout(device, "GI reflect shadow", &entries);
        let mod_wgsl = module(device);
        let pipeline_layout = crate::pipeline_layout(device, "GI reflect shadow", &layout);
        let shadow = compute(device, &mod_wgsl, &pipeline_layout, "reflect_shadow", &[]);
        let header = compute(
            device,
            &mod_wgsl,
            &pipeline_layout,
            "reflect_shadow_header",
            &[],
        );
        let kept = Access::StorageReadWrite;
        let mut io = Io::default();
        let ports = ReflectShadowPorts {
            frame: io.optional("gi_reflect_frame", REFLECT_FRAME),
            hit_light: io.modify("gi_reflect_hit_light", REFLECT_HIT_LIGHT, kept),
            hit_head: io.modify("gi_reflect_hit_head", REFLECT_HIT_HEAD, kept),
            light_header: io.optional(batch.header, batch.header_contract()),
            samples: io.optional(batch.samples, batch.samples_contract()),
            shadows: shadows.declare_owner(&mut io),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            shadow,
            header,
            layout,
            shadow_header: stream::header_buffer(device, "GI reflect shadow header"),
            buffers: None,
            cache: helio_core::gpu_cache::GpuCache::new(),
            signal,
            bounces,
            shadows,
            answers,
        }
    }
}

impl RenderPass for GiReflectShadowPass {
    fn name(&self) -> &'static str {
        "GIReflectShadow"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.answers.begin();
        self.buffers = None;
        let (Some(frame), Some(hit_light), Some(hit_head), Some(light_header), Some(samples)) = (
            written(ctx, self.io.frame),
            written(ctx, self.io.hit_light),
            written(ctx, self.io.hit_head),
            written(ctx, self.io.light_header),
            written(ctx, self.io.samples),
        ) else {
            return Ok(());
        };
        let traced = self
            .signal
            .traced_size([ctx.width.max(1), ctx.height.max(1)]);
        let n = (traced[0] * traced[1]).max(1) * (self.bounces + 1);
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
                label: Some("GI reflect shadow"),
                layout: &self.layout,
                entries: &[
                    entry(0, &frame),
                    entry(33, &light_header),
                    entry(35, &samples),
                    entry(36, &hit_light),
                    entry(37, &buffers.rays),
                    entry(38, &buffers.hits),
                    entry(40, &buffers.header),
                    entry(42, &hit_head),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        cmds.clear_buffer(&buffers.header, 0, None);
        dispatch(
            ctx,
            &mut cmds,
            "GI reflections: shadow",
            &group,
            &[
                (&self.shadow, Groups::Of(stream_rows(n))),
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

/// The pins of [`GiReflectResolvePass`].
#[derive(Clone, Copy)]
struct ReflectResolvePorts {
    gbuffer: GBufferIn,
    pixels: Port<Texture>,
    /// The pixels' indirect diffuse, which stands for what a place new to the
    /// guide gets.
    diffuse: Opt<Buffer>,
    guide: Port<Buffer>,
    frame: Port<Buffer>,
    paths: Port<Buffer>,
    hit_light: Port<Buffer>,
    hit_head: Port<Buffer>,
    shadow_hits: Port<Buffer>,
    signal: [Port<Texture>; 2],
}

/// What each texel of view `id` got of late (`levels`), this frame's `latest`
/// and the last one's the other.
struct Levels {
    id: u32,
    size: [u32; 2],
    kept: [wgpu::Buffer; 2],
    latest: usize,
}

/// Resolves reflection hits (`paths` + shadowed direct light) into the
/// denoiser's signal textures (`reflect_resolve`), and what their rays teach the
/// reflections' guide (`reflect_guide`).
pub struct GiReflectResolvePass {
    decls: Vec<PortDecl>,
    io: ReflectResolvePorts,
    signal: Signal,
    shadow_word: AnswerWord,
    answer_buffer: wgpu::Buffer,
    outputs: Option<([wgpu::Texture; 2], [wgpu::TextureView; 2], [u32; 2])>,
    levels: Option<Levels>,
    /// The view this frame renders.
    view: u32,
    /// What the frame's texels tell the guide's cells (`GuideTold`).
    told: wgpu::Buffer,
    /// Stands in for the frame's indirect diffuse where nothing publishes it.
    no_diffuse: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    guide: [helio_core::shader::DeferredCompute; 3],
    cache: helio_core::gpu_cache::GpuCache,
}

impl GiReflectResolvePass {
    fn new(
        device: &wgpu::Device,
        signal: Signal,
        shadows: Stream,
        shadow_answers: Arc<stream::Answers>,
    ) -> Self {
        let answer_buffer = buffer(
            device,
            "GI reflect shadow answer",
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let shadow_word = AnswerWord::new(&answer_buffer, 1, shadow_answers);
        let mut entries = surface_entries().to_vec();
        entries.extend([
            storage(8, false),
            storage_texture(15, wgpu::TextureFormat::Rgba16Float),
            storage_texture(16, wgpu::TextureFormat::Rgba16Float),
            uniform(17, 16),
            storage(36, false),
            storage(41, true),
            storage(42, false),
            storage(43, true),
            storage(47, false),
            storage(48, false),
            storage(49, true),
            storage(50, false),
            texture(51),
        ]);
        let layout = layout(device, "GI reflect resolve", &entries);
        let module = module(device);
        let pipeline_layout = crate::pipeline_layout(device, "GI reflect resolve", &layout);
        let kernel = |entry: &str| compute(device, &module, &pipeline_layout, entry, &[]);
        let mut io = Io::default();
        let ports = ReflectResolvePorts {
            gbuffer: GBufferIn::declare(&mut io),
            pixels: io.read("history_pixels", history::PIXELS),
            diffuse: io.maybe("indirect_diffuse", INDIRECT_DIFFUSE),
            guide: io.modify("gi_reflect_guide", REFLECT_GUIDE, Access::StorageReadWrite),
            frame: io.optional("gi_reflect_frame", REFLECT_FRAME),
            paths: io.optional("gi_reflect_paths", REFLECT_PATHS),
            hit_light: io.optional("gi_reflect_hit_light", REFLECT_HIT_LIGHT),
            hit_head: io.optional("gi_reflect_hit_head", REFLECT_HIT_HEAD),
            shadow_hits: io.optional(shadows.hits, shadows.hits_contract()),
            signal: [0, 1].map(|i| io.publish(signal.input(i).name, signal.input(i))),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            shadow_word,
            answer_buffer,
            outputs: None,
            levels: None,
            view: 0,
            told: buffer(
                device,
                "GI reflect guide told",
                GUIDE_CELL_ROWS * GUIDE_TOLD_BYTES,
                wgpu::BufferUsages::STORAGE,
            ),
            no_diffuse: buffer(
                device,
                "GI reflect resolve: no diffuse",
                8,
                wgpu::BufferUsages::STORAGE,
            ),
            layout,
            pipeline: kernel("reflect_resolve"),
            guide: ["reflect_guide", "reflect_guide_boards", "reflect_guide_take"].map(kernel),
            cache: helio_core::gpu_cache::GpuCache::new(),
            signal,
        }
    }

    /// The signal's textures as the last frame wrote them (for tests and
    /// tools that read them back): a texel a block.
    pub fn signal_textures(&self) -> Option<&[wgpu::Texture; 2]> {
        self.outputs.as_ref().map(|(t, _, _)| t)
    }
}

impl RenderPass for GiReflectResolvePass {
    fn name(&self) -> &'static str {
        "GIReflectResolve"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        self.view = ctx.camera_data.jitter_frame[3].to_bits();
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.shadow_word.write(ctx.queue);
        let (
            Some(frame),
            Some(guide),
            Some(paths),
            Some(hit_light),
            Some(hit_head),
            Some(shadow_hits),
        ) = (
            written(ctx, self.io.frame),
            written(ctx, self.io.guide),
            written(ctx, self.io.paths),
            written(ctx, self.io.hit_light),
            written(ctx, self.io.hit_head),
            written(ctx, self.io.shadow_hits),
        ) else {
            self.outputs = None;
            self.levels = None;
            return Ok(());
        };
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
        match &mut self.levels {
            Some(levels) if levels.id == self.view && levels.size == traced => levels.latest ^= 1,
            held => {
                let make = |label| {
                    let bytes = u64::from(traced[0]) * u64::from(traced[1]) * 8;
                    buffer(ctx.device, label, bytes, wgpu::BufferUsages::STORAGE)
                };
                *held = Some(Levels {
                    id: self.view,
                    size: traced,
                    kept: [make("GI reflect levels 0"), make("GI reflect levels 1")],
                    latest: 0,
                });
            }
        }
        let Some(levels) = &self.levels else {
            return Ok(());
        };
        let g = gbuffer_views(ctx, &self.io.gbuffer);
        let pixels = ctx.view(self.io.pixels);
        let diffuse = ctx.try_buffer(self.io.diffuse);
        let mut entries = surface_bindings(&frame, ctx.camera, &g).to_vec();
        entries.extend([
            entry(8, &paths),
            view_entry(15, signal0),
            view_entry(16, signal1),
            entry(17, &self.answer_buffer),
            entry(36, &hit_light),
            entry(41, &shadow_hits),
            entry(42, &hit_head),
            entry(43, diffuse.as_ref().unwrap_or(&self.no_diffuse)),
            entry(47, &guide),
            entry(48, &self.told),
            entry(49, &levels.kept[levels.latest ^ 1]),
            entry(50, &levels.kept[levels.latest]),
            view_entry(51, &pixels),
        ]);
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI reflect resolve"),
                layout: &self.layout,
                entries: &entries,
            },
        );
        let mut cmds = ctx.graphics_cmds();
        dispatch(
            ctx,
            &mut cmds,
            "GI reflections: resolve",
            &group,
            &[(&self.pipeline, Groups::Of(groups(traced)))],
        );
        let cells = Groups::Of(stream_rows(GUIDE_CELLS));
        dispatch(
            ctx,
            &mut cmds,
            "GI reflections: guide",
            &group,
            &self.guide.each_ref().map(|stage| (stage, cells)),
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

/// The reflections node's pins.
#[derive(Clone, Copy)]
pub struct GiReflectionPorts {
    pub depth: Port<Texture>,
    pub normal: Port<Texture>,
    pub orm: Port<Texture>,
    pub surface: Opt<Texture>,
    pub layer: Port<Texture>,
}

impl Ports for GiReflectionPorts {
    fn declare(io: &mut Io) -> Self {
        let g = GBufferIn::declare(io);
        Self {
            depth: g.depth,
            normal: g.normal,
            orm: g.orm,
            surface: g.surface,
            layer: io.entry("indirect_specular", INDIRECT_SPECULAR_LAYERS),
        }
    }
}

/// The pins of [`GiReflectApplyPass`].
#[derive(Clone, Copy)]
struct ApplyPorts {
    gbuffer: GBufferIn,
    radiance: Opt<Texture>,
    /// The pixels' indirect diffuse, whose light a rough reflection starts from.
    diffuse: Opt<Buffer>,
    lit: HitPorts,
    layer: Port<Texture>,
}

/// The frame's indirect-specular layer at every pixel.
pub struct GiReflectApplyPass {
    decls: Vec<PortDecl>,
    io: ApplyPorts,
    /// The layer's texture, and its size.
    target: Option<(wgpu::TextureView, [u32; 2])>,
    /// Whether this frame traced into it.
    traced: bool,
    /// This pass's copy of the frame, flagged with what `filtered` is.
    frame: wgpu::Buffer,
    gpu: GpuReflectFrame,
    lighting: HitLighting,
    /// Stands in for the frame's indirect diffuse where nothing publishes it.
    no_diffuse: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
}

impl GiReflectApplyPass {
    fn new(
        device: &wgpu::Device,
        config: ReflectionConfig,
        filtered: Filtered,
    ) -> Self {
        let mut entries = surface_entries().to_vec();
        entries.extend([
            storage_texture(6, wgpu::TextureFormat::Rgba16Float),
            texture(13),
            storage(43, true),
        ]);
        entries.extend(HitLighting::entries());
        let (layout, pipeline) = kernel(device, "reflect_apply", &entries, &[]);
        let mut io = Io::default();
        let ports = ApplyPorts {
            gbuffer: GBufferIn::declare(&mut io),
            radiance: io.maybe("radiance", filtered.textures[0]),
            diffuse: io.maybe("indirect_diffuse", INDIRECT_DIFFUSE),
            lit: HitPorts::declare(&mut io, false),
            layer: io.entry("indirect_specular", INDIRECT_SPECULAR_LAYERS),
        };
        let mut gpu = GpuReflectFrame::default();
        gpu.info[0] = config.block.side();
        gpu.tuning[0] = config.max_roughness;
        gpu.info[2] = if filtered.denoiser.is_some() {
            DENOISED
        } else {
            0
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            target: None,
            traced: false,
            frame: buffer(
                device,
                "GI reflect apply frame",
                FRAME_BYTES,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            gpu,
            lighting: HitLighting::new(device),
            no_diffuse: buffer(
                device,
                "GI reflect no indirect diffuse",
                8,
                wgpu::BufferUsages::STORAGE,
            ),
            layout,
            pipeline,
            cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }
}

impl RenderPass for GiReflectApplyPass {
    fn name(&self) -> &'static str {
        "GIReflectApply"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let size = [ctx.width.max(1), ctx.height.max(1)];
        let eye = ctx.camera_data.position_near;
        self.gpu.size = [size[0], size[1], 0, 0];
        self.gpu.eye = [eye[0], eye[1], eye[2], 0.0];
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.traced = false;
        // Nothing traced this frame: no layer is published, so the lighting
        // keeps its probes of the environment.
        let (Some(radiance), Some(lit)) = (
            ctx.try_view(self.io.radiance),
            HitLighting::read(ctx, &self.io.lit),
        ) else {
            return Ok(());
        };
        let g = gbuffer_views(ctx, &self.io.gbuffer);
        let size = [ctx.width.max(1), ctx.height.max(1)];
        if self.target.as_ref().is_none_or(|(_, s)| *s != size) {
            let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("GI reflection layer"),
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
            self.target = Some((texture.create_view(&Default::default()), size));
        }
        let Some((layer, _)) = &self.target else {
            return Ok(());
        };
        let mut gpu = self.gpu;
        if g.tags.is_some() {
            gpu.info[2] |= TAGS;
        }
        helio_core::upload::write_buffer(ctx.queue, &self.frame, 0, bytemuck::bytes_of(&gpu));
        let mut entries = surface_bindings(&self.frame, ctx.camera, &g).to_vec();
        let diffuse = ctx.try_buffer(self.io.diffuse);
        entries.extend([
            view_entry(6, layer),
            view_entry(13, &radiance),
            entry(43, diffuse.as_ref().unwrap_or(&self.no_diffuse)),
        ]);
        entries.extend(self.lighting.bind(&lit));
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
            &[(&self.pipeline, Groups::Of(groups(size)))],
        );
        self.traced = true;
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        if let Some((view, _)) = self.target.as_ref().filter(|_| self.traced) {
            ports.publish_view(self.io.layer, view);
        }
    }
}

/// Adds the reflections' passes (after GI's update and the G-buffer, before
/// the lighting), publishing into `layer`.
pub(crate) fn build(
    build: &mut helio_feature_api::NodeBuild<'_, '_>,
    config: ReflectionConfig,
) -> Result<(), String> {
    // The passes are the reflections node's private stages; its pins are
    // [`GiReflectionPorts`].
    build.hidden(|build| add_reflections(build, config))
}

fn add_reflections(
    build: &mut helio_feature_api::NodeBuild<'_, '_>,
    config: ReflectionConfig,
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
    let shadows = shadow_stream(traced);
    let shadow_answers = stream::answers(build.env, &shadows);
    let batch = LightBatch::new(
        "gi_reflect_lights",
        ((traced[0] * traced[1]).max(1)) * (bounces + 1),
    );
    let mut stream = reflection_stream(0, traced);
    let mut answers = stream::answers(build.env, &stream);
    let rays = PathRays::new(&device, signal, stream, answers.clone(), &stats);
    let mut texels = rays.rows_key;
    build.graph.add_pass(Box::new(GiReflectRaysPass::new(
        &device, config, bounces, rays, batch,
    )));
    stream::trace(build, &stream)?;
    for bounce in 0..bounces {
        let next = reflection_stream(bounce + 1, traced);
        let next_answers = stream::answers(build.env, &next);
        let out = PathRays::new(&device, signal, next, next_answers.clone(), &stats);
        let next_texels = out.rows_key;
        build.graph.add_pass(Box::new(GiReflectBouncePass::new(
            &device,
            bounce,
            (stream, texels),
            batch,
            answers,
            config.screen_hits,
            out,
        )));
        (stream, texels, answers) = (next, next_texels, next_answers);
        stream::trace(build, &stream)?;
    }
    build.graph.add_pass(Box::new(GiReflectLightPass::new(
        &device,
        bounces,
        (stream, texels),
        batch,
        answers,
        config.screen_hits,
    )));
    light_samples::sample(build, &batch)?;
    build.graph.add_pass(Box::new(GiReflectShadowPass::new(
        &device,
        signal,
        bounces,
        shadows,
        batch,
        shadow_answers.clone(),
    )));
    stream::trace(build, &shadows)?;
    build.graph.add_pass(Box::new(GiReflectResolvePass::new(
        &device,
        signal,
        shadows,
        shadow_answers,
    )));
    let filtered = denoise::filter(build, &signal)?;
    build.graph.add_pass(Box::new(GiReflectApplyPass::new(
        &device, config, filtered,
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
        let (own_hit, _) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("ReflectOwnHit"))
            .unwrap();
        assert_eq!(u64::from(layouter[own_hit].size), HIT_LIGHT_BYTES);
        assert_eq!(
            denoise::RADIANCE_MISS,
            65504.0,
            "the shader's miss distance"
        );
    }
}
