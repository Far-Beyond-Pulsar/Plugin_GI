//! Traced reflections (`gi_reflect.wgsl`, README.md "Reflections"; Helio's
//! `docs/architecture/rendering.md`, r4): a ray a block of internal pixels
//! along a direction drawn from the pixel's specular lobe, through the
//! frame's ray streams with its material in full, its hit lit from the
//! frame's radiance cache exactly as GI lights a hit, filtered by the
//! frame's denoiser as a radiance signal, and published as one of the
//! frame's indirect-specular layers, which the lighting composites. Rougher
//! surfaces take the probes' light along their lobe. Frame contracts only.
//!
//! It is GI's because it lights its hits with what GI holds (the cache, the
//! probes, the sky as GI reads it), as Lumen's reflections are Lumen's.
//!
//! Passes: [`GiReflectRaysPass`] (the stream `gi_reflections`), the kinds'
//! tracers, [`GiReflectLightPass`] (the denoiser's samples), the denoiser,
//! [`GiReflectApplyPass`] (the layer).
//!
//! **Cost** scales with traced pixels (internal pixels over the block) and
//! with nothing in the scene: a ray each, its material at the hit, a cache
//! read. Surfaces rougher than the traced limit cost no ray.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use helio_core::graph::{ResourceBuilder, ResourceSize};
use helio_core::{PassContext, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::denoise::{self, Filtered, Signal, TraceBlock};
use helio_frame_api::history::{self, Need};
use helio_frame_api::rays::light_samples::{self, LightBatch, LightBatchBuffers};
use helio_frame_api::rays::radiance_cache;
use helio_frame_api::rays::stream::{self, RayClass, Stream, StreamBuffers, SurfaceDetail};

use crate::gather::{
    depth_texture, dispatch, gbuffer, grow, layout, storage_texture, stream_rows, view_entry,
    AnswerWord, GBuffer, HitLighting, SNIPPETS,
};
use crate::{buffer, compute, entry, storage, texture, uniform};

/// What traced reflections trace.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflectionConfig {
    /// The block of internal pixels one ray stands for.
    pub block: TraceBlock,
    /// The roughest surface that traces a ray; rougher ones take the
    /// probes' light.
    pub max_roughness: f32,
}

impl ReflectionConfig {
    /// The denoiser's signal the reflections write.
    pub fn signal(&self) -> Signal {
        Signal::radiance("gi_reflections", self.block)
    }
}

/// The stream of reflection rays for `traced` texels: a texel's ray at its
/// index, its hit's material in full.
pub fn reflection_stream(traced: [u32; 2]) -> Stream {
    Stream::new(
        "gi_reflections",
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
}

const FRAME_BYTES: u64 = std::mem::size_of::<GpuReflectFrame>() as u64;
const TAGS: u32 = 1;
const DENOISED: u32 = 2;

/// Graph key of the frame's `ReflectFrame` between the passes.
const REFLECT_FRAME: &str = "gi_reflect_frame";
const REFLECT_HIT_LIGHT: &str = "gi_reflect_hit_light";
/// `ReflectHitLight`'s bytes (`gi_reflect.wgsl`).
const HIT_LIGHT_BYTES: u64 = 48;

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
) -> (wgpu::BindGroupLayout, helio_core::shader::DeferredCompute) {
    let layout = layout(device, name, entries);
    let pipeline_layout = crate::pipeline_layout(device, name, &layout);
    let pipeline = compute(device, &module(device), &pipeline_layout, name, &[]);
    (layout, pipeline)
}

fn groups(size: [u32; 2]) -> [u32; 2] {
    [size[0].div_ceil(8), size[1].div_ceil(8)]
}

/// Each traced pixel's reflection ray: the stream's generator.
pub struct GiReflectRaysPass {
    config: ReflectionConfig,
    stream: Stream,
    answers: Arc<stream::Answers>,
    stats: helio_core::FrameStats,
    stat: helio_core::StatSlot,
    rays: Option<(StreamBuffers, u32)>,
    frame: wgpu::Buffer,
    gpu: GpuReflectFrame,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
    writes: &'static [&'static str],
}

impl GiReflectRaysPass {
    fn new(
        device: &wgpu::Device,
        config: ReflectionConfig,
        stream: Stream,
        answers: Arc<stream::Answers>,
        stats: &helio_core::FrameStats,
    ) -> Self {
        let mut entries = surface_entries().to_vec();
        entries.extend([storage(7, false), storage(8, false)]);
        let (layout, pipeline) = kernel(device, "reflect_rays", &entries);
        let mut writes = vec![REFLECT_FRAME, stream.header, stream.rays, stream.hits];
        writes.extend(stream.surfaces);
        writes.extend(stream.origins);
        Self {
            config,
            stream,
            answers,
            stats: stats.clone(),
            stat: stream.stat(stats),
            rays: None,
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
        let traced = self.config.signal().traced_size(size);
        let count = traced[0] * traced[1];
        if self.rays.as_ref().is_none_or(|(_, rows)| *rows < count) {
            let stream = Stream {
                capacity: count,
                ..self.stream
            };
            self.rays = Some((StreamBuffers::new(ctx.device, &stream), count));
        }
        if let Some((rays, _)) = &self.rays {
            rays.set_count(ctx.queue, count);
        }
        self.stats.add(self.stat, u64::from(count));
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
        };
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.answers.begin();
        let (Some(g), Some((rays, _))) = (gbuffer(ctx.registry, ctx.depth), &self.rays) else {
            return Ok(());
        };
        let mut gpu = self.gpu;
        if g.tags.is_some() {
            gpu.info[2] |= TAGS;
        }
        helio_core::upload::write_buffer(ctx.queue, &self.frame, 0, bytemuck::bytes_of(&gpu));
        let mut entries = surface_bindings(&self.frame, ctx.camera, &g).to_vec();
        entries.push(entry(7, &rays.rays));
        entries.push(entry(
            8,
            rays.origins.as_ref().expect("gi_reflections has origins"),
        ));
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
        rays.clear(&mut cmds);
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
        if let Some((rays, _)) = &self.rays {
            frame.write_buffer_binding(REFLECT_FRAME, &self.frame, "GIReflectRays");
            rays.publish(&self.stream, frame, "GIReflectRays");
        }
    }
}

/// What each reflection ray met, lit from the cache and (where finer than
/// the cache or uncached) queued for direct light sampling (`reflect_light`).
pub struct GiReflectLightPass {
    signal: Signal,
    stream: Stream,
    batch: LightBatch,
    answer: AnswerWord,
    answer_buffer: wgpu::Buffer,
    lights: Option<(LightBatchBuffers, u32)>,
    hit_light: Option<(wgpu::Buffer, u64)>,
    lighting: HitLighting,
    layout: wgpu::BindGroupLayout,
    light: helio_core::shader::DeferredCompute,
    header: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl GiReflectLightPass {
    fn new(
        device: &wgpu::Device,
        signal: Signal,
        stream: Stream,
        batch: LightBatch,
        answer_buffer: wgpu::Buffer,
        answers: Arc<stream::Answers>,
    ) -> Self {
        let mut entries = vec![
            uniform(0, FRAME_BYTES),
            storage(11, true),
            storage(12, true),
            uniform(17, 16),
            storage(26, true),
            storage(27, false),
            storage(28, false),
            storage(30, false),
        ];
        entries.extend(HitLighting::entries());
        let layout = layout(device, "GI reflect light", &entries);
        let mod_wgsl = module(device);
        let pipeline_layout = crate::pipeline_layout(device, "GI reflect light", &layout);
        let light = compute(device, &mod_wgsl, &pipeline_layout, "reflect_light", &[]);
        let header = compute(
            device,
            &mod_wgsl,
            &pipeline_layout,
            "reflect_light_header",
            &[],
        );
        let mut reads = vec![REFLECT_FRAME, stream.rays, stream.hits];
        reads.extend(stream.surfaces);
        reads.extend(HitLighting::READS);
        let writes = vec![
            REFLECT_HIT_LIGHT,
            batch.header,
            batch.queries,
            batch.samples,
            radiance_cache::SLOTS,
            radiance_cache::ENTRIES,
        ];
        Self {
            answer: AnswerWord::new(&answer_buffer, 0, answers),
            answer_buffer,
            lights: None,
            hit_light: None,
            lighting: HitLighting::new(device),
            layout,
            light,
            header,
            cache: helio_core::gpu_cache::GpuCache::new(),
            reads: helio_frame_api::static_names(&reads),
            writes: helio_frame_api::static_names(&writes),
            signal,
            stream,
            batch,
        }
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
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.answer.write(ctx.queue);
        let binding = |name: &str| ctx.registry.buffer_binding(name);
        let (Some(frame), Some(rays), Some(hits), Some(surfaces), Some(lit)) = (
            binding(REFLECT_FRAME),
            binding(self.stream.rays),
            binding(self.stream.hits),
            self.stream.surfaces.and_then(binding),
            self.lighting.bind(ctx.registry),
        ) else {
            self.hit_light = None;
            return Ok(());
        };
        let traced = self
            .signal
            .traced_size([ctx.width.max(1), ctx.height.max(1)]);
        let n = (traced[0] * traced[1]).max(1);
        if self.lights.as_ref().is_none_or(|(_, c)| *c < n) {
            let batch = LightBatch {
                capacity: n,
                ..self.batch
            };
            self.lights = Some((LightBatchBuffers::new(ctx.device, &batch), n));
        }
        grow(
            ctx.device,
            &mut self.hit_light,
            "GI reflect hit light",
            u64::from(n) * HIT_LIGHT_BYTES,
        );
        let (Some((lights, _)), Some((hit_light, _))) = (&self.lights, &self.hit_light) else {
            return Ok(());
        };
        let mut entries = vec![
            entry(0, frame),
            entry(11, hits),
            entry(12, surfaces),
            entry(17, &self.answer_buffer),
            entry(26, rays),
            entry(27, &lights.header),
            entry(28, &lights.queries),
            entry(30, hit_light),
        ];
        entries.extend(lit);
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI reflect light"),
                layout: &self.layout,
                entries: &entries,
            },
        );
        let mut cmds = ctx.graphics_cmds();
        cmds.clear_buffer(&lights.header, 0, None);
        lights.clear(&mut cmds);
        dispatch(
            ctx,
            &mut cmds,
            "GI reflections: light",
            &group,
            &[(&self.light, stream_rows(n)), (&self.header, [1, 1])],
        );
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        if let (Some((lights, _)), Some((hit_light, _))) = (&self.lights, &self.hit_light) {
            frame.write_buffer_binding(REFLECT_HIT_LIGHT, hit_light, "GIReflectLight");
            lights.publish(&self.batch, frame, "GIReflectLight");
        }
    }
}

/// Reflection hits' light samples into shadow rays (`reflect_shadow`).
pub struct GiReflectShadowPass {
    signal: Signal,
    rays: Stream,
    shadows: Stream,
    batch: LightBatch,
    answers: Arc<stream::Answers>,
    buffers: Option<(StreamBuffers, u32)>,
    layout: wgpu::BindGroupLayout,
    shadow: helio_core::shader::DeferredCompute,
    header: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl GiReflectShadowPass {
    fn new(
        device: &wgpu::Device,
        signal: Signal,
        rays: Stream,
        shadows: Stream,
        batch: LightBatch,
        answers: Arc<stream::Answers>,
    ) -> Self {
        let entries = [
            uniform(0, FRAME_BYTES),
            storage(11, true),
            storage(12, true),
            storage(26, true),
            storage(29, true),
            storage(30, false),
            storage(31, false),
            storage(32, false),
            storage(33, false),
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
        let mut reads = vec![
            REFLECT_FRAME,
            REFLECT_HIT_LIGHT,
            rays.rays,
            rays.hits,
            batch.samples,
        ];
        reads.extend(rays.surfaces);
        Self {
            shadow,
            header,
            layout,
            buffers: None,
            cache: helio_core::gpu_cache::GpuCache::new(),
            reads: helio_frame_api::static_names(&reads),
            writes: helio_frame_api::static_names(&[
                REFLECT_HIT_LIGHT,
                shadows.header,
                shadows.rays,
                shadows.hits,
            ]),
            signal,
            rays,
            shadows,
            batch,
            answers,
        }
    }
}

impl RenderPass for GiReflectShadowPass {
    fn name(&self) -> &'static str {
        "GIReflectShadow"
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.answers.begin();
        let binding = |name: &str| ctx.registry.buffer_binding(name);
        let (Some(frame), Some(hit_light), Some(rays), Some(hits), Some(surfaces), Some(samples)) = (
            binding(REFLECT_FRAME),
            binding(REFLECT_HIT_LIGHT),
            binding(self.rays.rays),
            binding(self.rays.hits),
            self.rays.surfaces.and_then(binding),
            binding(self.batch.samples),
        ) else {
            return Ok(());
        };
        let traced = self
            .signal
            .traced_size([ctx.width.max(1), ctx.height.max(1)]);
        let n = (traced[0] * traced[1]).max(1);
        if self.buffers.as_ref().is_none_or(|(_, c)| *c < n) {
            let stream = Stream {
                capacity: n,
                ..self.shadows
            };
            self.buffers = Some((StreamBuffers::new(ctx.device, &stream), n));
        }
        let Some((buffers, _)) = &self.buffers else {
            return Ok(());
        };
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI reflect shadow"),
                layout: &self.layout,
                entries: &[
                    entry(0, frame),
                    entry(11, hits),
                    entry(12, surfaces),
                    entry(26, rays),
                    entry(29, samples),
                    entry(30, hit_light),
                    entry(31, &buffers.rays),
                    entry(32, &buffers.hits),
                    entry(33, &buffers.header),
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
            &[(&self.shadow, stream_rows(n)), (&self.header, [1, 1])],
        );
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        if let Some((buffers, _)) = &self.buffers {
            buffers.publish(&self.shadows, frame, "GIReflectShadow");
        }
    }
}

/// Resolves reflection hits (`rest` + shadowed direct light) into the
/// denoiser's signal textures (`reflect_resolve`).
pub struct GiReflectResolvePass {
    signal: Signal,
    rays: Stream,
    shadows: Stream,
    shadow_word: AnswerWord,
    answer_buffer: wgpu::Buffer,
    outputs: Option<([wgpu::Texture; 2], [wgpu::TextureView; 2], [u32; 2])>,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
    reads: &'static [&'static str],
    writes: &'static [&'static str],
}

impl GiReflectResolvePass {
    fn new(
        device: &wgpu::Device,
        signal: Signal,
        rays: Stream,
        shadows: Stream,
        shadow_word: AnswerWord,
        answer_buffer: wgpu::Buffer,
    ) -> Self {
        let entries = [
            uniform(0, FRAME_BYTES),
            storage_texture(15, wgpu::TextureFormat::Rgba16Float),
            storage_texture(16, wgpu::TextureFormat::Rgba16Float),
            uniform(17, 16),
            storage(26, true),
            storage(30, false),
            storage(34, true),
        ];
        let (layout, pipeline) = kernel(device, "reflect_resolve", &entries);
        Self {
            shadow_word,
            answer_buffer,
            outputs: None,
            layout,
            pipeline,
            cache: helio_core::gpu_cache::GpuCache::new(),
            reads: helio_frame_api::static_names(&[
                REFLECT_FRAME,
                REFLECT_HIT_LIGHT,
                rays.rays,
                shadows.hits,
            ]),
            writes: helio_frame_api::static_names(&signal.inputs),
            signal,
            rays,
            shadows,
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

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        self.writes
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.shadow_word.write(ctx.queue);
        let binding = |name: &str| ctx.registry.buffer_binding(name);
        let (Some(frame), Some(hit_light), Some(rays), Some(shadow_hits)) = (
            binding(REFLECT_FRAME),
            binding(REFLECT_HIT_LIGHT),
            binding(self.rays.rays),
            binding(self.shadows.hits),
        ) else {
            self.outputs = None;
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
                })
            };
            let textures = [make(), make()];
            let views = [0, 1].map(|i| textures[i].create_view(&Default::default()));
            self.outputs = Some((textures, views, traced));
        }
        let Some((_, [signal0, signal1], _)) = &self.outputs else {
            return Ok(());
        };
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI reflect resolve"),
                layout: &self.layout,
                entries: &[
                    entry(0, frame),
                    view_entry(15, signal0),
                    view_entry(16, signal1),
                    entry(17, &self.answer_buffer),
                    entry(26, rays),
                    entry(30, hit_light),
                    entry(34, shadow_hits),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        dispatch(
            ctx,
            &mut cmds,
            "GI reflections: resolve",
            &group,
            &[(&self.pipeline, groups(traced))],
        );
        Ok(())
    }

    fn publish<'a>(&self, frame: &mut helio_core::ResourceRegistry<'a>) {
        if let Some((_, views, _)) = &self.outputs {
            for (name, view) in self.signal.inputs.iter().zip(views) {
                frame.write_texture_binding(*name, view, "GIReflectResolve");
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
        let (layout, pipeline) = kernel(device, "reflect_apply", &entries);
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
    history::request(build, Need::Pixels)?;
    let signal = config.signal();
    let frame = build.env.frame;
    let traced = signal.traced_size([frame.internal_width.max(1), frame.internal_height.max(1)]);
    let stream = reflection_stream(traced);
    let shadows = shadow_stream(traced);
    let batch = LightBatch::new("gi_reflect_lights", (traced[0] * traced[1]).max(1));
    let [answers, shadow_answers] = [stream, shadows].map(|s| stream::answers(build.env, &s));
    let device = build.env.device.clone();
    let stats = build.env.stats.clone();
    let answer_buffer = buffer(
        &device,
        "GI reflect answer",
        16,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    );
    let shadow_word = AnswerWord::new(&answer_buffer, 1, shadow_answers.clone());
    build.graph.add_pass(Box::new(GiReflectRaysPass::new(
        &device,
        config,
        stream,
        answers.clone(),
        &stats,
    )));
    stream::trace(build, &stream)?;
    build.graph.add_pass(Box::new(GiReflectLightPass::new(
        &device,
        signal,
        stream,
        batch,
        answer_buffer.clone(),
        answers,
    )));
    light_samples::sample(build, &batch)?;
    build.graph.add_pass(Box::new(GiReflectShadowPass::new(
        &device,
        signal,
        stream,
        shadows,
        batch,
        shadow_answers,
    )));
    stream::trace(build, &shadows)?;
    build.graph.add_pass(Box::new(GiReflectResolvePass::new(
        &device,
        signal,
        stream,
        shadows,
        shadow_word,
        answer_buffer,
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
        assert_eq!(
            denoise::RADIANCE_MISS,
            65504.0,
            "the shader's miss distance"
        );
    }
}
