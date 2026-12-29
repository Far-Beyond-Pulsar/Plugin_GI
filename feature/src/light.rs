//! The light of GI's rays' hits (`gi_light.wgsl`, README.md "The frame"):
//! the light batch's and the shadow stream's generators. They run once
//! every tracer answered GI's stream, and know no kind: a hit is its
//! `SceneSurface` and its place, a light is a sample of the frame's light
//! samplers (`helio_frame_api::rays::light_samples`), whichever kinds of
//! light registered one, and what reaches a surface for indirect purposes is
//! the frame's radiance cache's (`helio_frame_api::rays::radiance_cache`,
//! published by [`crate::RadianceCache`]).
//!
//! [`GiLightPass`]: for each ray of GI's stream that met an outside, its
//! hit's light as `gi_hit.wgsl` lights a hit (a probe's hit: the cache's
//! whole irradiance, or, where the cache has no light for it, lit on the
//! spot: the probes' irradiance there and a light sample of its own; a cache
//! ray's hit: the cache's indirect part), through it from its far side and
//! what it emits, or the sky on a miss, into `gi_pending` (the probes'
//! hits claiming their cells where there is no pixels' gather, the cache's
//! rays never); and a light query for each hit that takes its own light
//! (every cache ray's, a probe's lit on the spot) and for each cache ray's
//! cell's point into GI's light batch ([`crate::light_batch`]), compacted
//! from row 0. The samplers then choose one light a query (the sun is one
//! more of them). It also asks, for each cache ray, the density the cell's
//! light technique gives the ray's direction ([`crate::pdf_batch`]: a ray
//! that met an emitter some sampler samples).
//!
//! [`GiShadowPass`]: each sample's light, a hit's off its surface on the
//! sides that take it (`gi_hit_direct`: by its BSDF on the side its ray met,
//! through it by its transmission share from behind) into `gi_pending` and
//! a cell's as the irradiance at the cell into `gi_cell_pending`, each
//! waiting on a shadow ray that starts off its surface (on the side it leaves
//! from); the shadow rays packed into the shadow stream from row 0, a
//! workgroup's rows together. A last one-invocation dispatch writes the
//! stream's dispatch from its count and counts it into the frame's
//! statistics. A cache ray's hit on a sampled light and its cell's light
//! sample are weighted against each other (the balance heuristic), both the
//! cell's direct light.
//!
//! The lamps' rays for the cache's cells (`gi_lamps.wgsl`) are GI's stream's
//! last: what they met is lit by a light query of its own lamp, and
//! [`GiShadowPass`] draws for each cell one of four of them by what it brings,
//! with a shadow ray to it, weighed against the cell's own rays.

use helio_core::graph::ports::{Access, Buffer, Io, Opt, Port, PortDecl, Texture};
use helio_core::{PassContext, PassIo, PortReads, RenderPass, Result as HelioResult};
use helio_frame_api::lighting::sky::{
    sky_radiance_sampler, SKY_FRAME, SKY_FRAME_BYTES, SKY_RADIANCE, SKY_RADIANCE_SNIPPET,
    SKY_SNIPPET,
};
use helio_frame_api::rays::light_samples::{
    self, LightBatch, LightBatchBuffers, LightBatchPorts, LightPdfBatch, LightPdfBatchBuffers,
    LightPdfBatchPorts,
};
use helio_frame_api::rays::radiance_cache::{self, RadianceCacheFrame};
use helio_frame_api::rays::stream::{self, Stream, StreamBuffers, StreamPorts};
use helio_frame_api::sampling::HASH_SNIPPET;

use crate::cache::{CACHE_LIST, CACHE_PLAN, CELL_PENDING, CELL_PENDING_BYTES};
use crate::gather::{bind_tree, no_tree, optional_surfaces, LampPorts, LAMP_RAYS};
use crate::written;
use crate::{
    buffer, compute, entry, storage, uniform, GiConfig, FRAME_BYTES, GI_ANSWERED,
    GI_COMMON_SNIPPET, GI_FRAME, GI_LISTS, GI_PENDING, GI_PROBES, GI_RAYS_SNIPPET,
    GI_SAMPLE_SNIPPET, GI_TRACE, MAX_UPDATES, PENDING_BYTES, TRACE_BYTES,
};

/// The snippets `gi_light.wgsl` is built with.
pub(crate) const SNIPPETS: [helio_core::shader::ShaderSnippet; 19] = [
    HASH_SNIPPET,
    SKY_SNIPPET,
    SKY_RADIANCE_SNIPPET,
    stream::SNIPPET,
    stream::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::BSDF_SNIPPET,
    light_samples::SNIPPET,
    radiance_cache::SNIPPET,
    helio_frame_api::history::SURFACE_STOPS_SNIPPET,
    GI_COMMON_SNIPPET,
    GI_SAMPLE_SNIPPET,
    GI_RAYS_SNIPPET,
    crate::GI_HIT_SNIPPET,
    light_samples::RECORDS_SNIPPET,
    light_samples::TREE_SNIPPET,
    helio_frame_api::reservoir::SNIPPET,
    crate::GI_LAMPS_SNIPPET,
    crate::GI_LAMPS_LIT_SNIPPET,
];

fn module(device: &wgpu::Device) -> wgpu::ShaderModule {
    helio_core::shader::module_with(
        device,
        "GI light",
        helio_core::include_wgsl!("../shaders/gi_light.wgsl"),
        &SNIPPETS,
    )
}

/// `gi_light.wgsl`'s overrides of its probes' and cache rays' hit states.
const PROBE_HIT_STATS: [&str; crate::HIT_STATES.len()] = [
    "PROBE_HIT_STAT_0",
    "PROBE_HIT_STAT_1",
    "PROBE_HIT_STAT_2",
    "PROBE_HIT_STAT_3",
    "PROBE_HIT_STAT_4",
    "PROBE_HIT_STAT_5",
    "PROBE_HIT_STAT_6",
    "PROBE_HIT_STAT_7",
    "PROBE_HIT_STAT_8",
];
const CACHE_HIT_STATS: [&str; crate::HIT_STATES.len()] = [
    "CACHE_HIT_STAT_0",
    "CACHE_HIT_STAT_1",
    "CACHE_HIT_STAT_2",
    "CACHE_HIT_STAT_3",
    "CACHE_HIT_STAT_4",
    "CACHE_HIT_STAT_5",
    "CACHE_HIT_STAT_6",
    "CACHE_HIT_STAT_7",
    "CACHE_HIT_STAT_8",
];

/// The cache's bindings both passes declare (17..23 of `gi_light.wgsl`).
fn cache_entries() -> [wgpu::BindGroupLayoutEntry; 7] {
    [
        uniform(17, RadianceCacheFrame::BYTES),
        storage(18, false),
        storage(19, false),
        storage(20, true),
        storage(21, true),
        storage(22, false),
        storage(23, true),
    ]
}

/// What [`GiLightPass`] writes in a frame.
/// The radiance cache's columns a pass that lights its cells reads.
#[derive(Clone, Copy)]
struct CachePorts {
    frame: Port<Buffer>,
    slots: Port<Buffer>,
    entries: Port<Buffer>,
    plan: Port<Buffer>,
    list: Port<Buffer>,
}

impl CachePorts {
    /// `claims`: the pass writes the cache's slots and entries.
    fn declare(io: &mut Io, claims: bool) -> Self {
        let written_column = |io: &mut Io, label, contract| {
            if claims {
                io.modify(label, contract, Access::StorageReadWrite)
            } else {
                io.optional(label, contract)
            }
        };
        Self {
            frame: io.optional("radiance_cache_frame", radiance_cache::FRAME),
            slots: written_column(io, "radiance_cache_slots", radiance_cache::SLOTS),
            entries: written_column(io, "radiance_cache_entries", radiance_cache::ENTRIES),
            plan: io.optional("gi_cache_plan", CACHE_PLAN),
            list: io.optional("gi_cache_list", CACHE_LIST),
        }
    }

    fn written(&self, ctx: &PassContext) -> Option<[wgpu::Buffer; 5]> {
        Some([
            written(ctx, self.frame)?,
            written(ctx, self.slots)?,
            written(ctx, self.entries)?,
            written(ctx, self.plan)?,
            written(ctx, self.list)?,
        ])
    }
}

/// The pins of [`GiLightPass`].
#[derive(Clone, Copy)]
struct LightPorts {
    frame: Port<Buffer>,
    probes: Port<Buffer>,
    lists: Port<Buffer>,
    trace: Port<Buffer>,
    answered: Port<Buffer>,
    rays: Port<Buffer>,
    hits: Port<Buffer>,
    surfaces: Port<Buffer>,
    sky_frame: Opt<Buffer>,
    sky_radiance: Port<Texture>,
    cache: CachePorts,
    pending: Port<Buffer>,
    probe_emission: Port<Buffer>,
    cells: Port<Buffer>,
    batch: LightBatchPorts,
    pdfs: LightPdfBatchPorts,
    tree: LampPorts,
}

struct LightRows {
    lights: LightBatchBuffers,
    pdfs: LightPdfBatchBuffers,
    pending: wgpu::Buffer,
    probe_emission: wgpu::Buffer,
    cells: wgpu::Buffer,
}

/// The hits' light from the cache, and the cache rays' light queries (module
/// docs).
pub struct GiLightPass {
    decls: Vec<PortDecl>,
    io: LightPorts,
    rays: Stream,
    batch: LightBatch,
    light_header: wgpu::Buffer,
    pdf_batch: LightPdfBatch,
    pdf_header: wgpu::Buffer,
    /// This frame's rows.
    rows: Option<LightRows>,
    cache_cells: u32,
    cache_rays: u32,
    stats: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    light: helio_core::shader::DeferredCompute,
    header: helio_core::shader::DeferredCompute,
    no_atmosphere: wgpu::Buffer,
    no_tree: wgpu::Buffer,
    sky_radiance_sampler: wgpu::Sampler,
    cache: helio_core::gpu_cache::GpuCache,
}

impl GiLightPass {
    pub(crate) fn layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        let mut entries = vec![
            uniform(0, FRAME_BYTES),
            storage(1, true),
            storage(2, true),
            uniform(3, SKY_FRAME_BYTES),
            uniform(5, TRACE_BYTES),
            storage(6, true),
            storage(7, true),
            storage(11, false),
            storage(12, false),
            storage(13, false),
            storage(14, false),
            storage(16, false),
            storage(25, false),
            storage(26, false),
            storage(29, false),
        ];
        entries.extend(crate::sky_radiance_layout(4, 24));
        entries.extend(cache_entries());
        entries.extend(LampPorts::entries());
        entries
    }

    /// The pass, counting its hits' states into `stats` ([`crate::hit_stats`]).
    pub fn new(device: &wgpu::Device, config: &GiConfig, stats: &helio_core::FrameStats) -> Self {
        let entries = Self::layout_entries();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GI light"),
            entries: &entries,
        });
        let module = module(device);
        let pipeline_layout = crate::pipeline_layout(device, "GI light", &layout);
        let rays = crate::gi_stream(config);
        let batch = crate::light_batch(&config.cache);
        let pdf_batch = crate::pdf_batch(config);
        let uniform_usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        // Without the pixels' gather the probes claim the cells they read
        // (`gi_light.wgsl`'s `GI_PROBES_CLAIM`).
        let mut constants = vec![
            ("CACHE_CELLS", f64::from(config.cache.cells())),
            (
                "GI_PROBES_CLAIM",
                f64::from(u8::from(config.pixels.is_none())),
            ),
        ];
        constants.extend(crate::hit_stats(stats, "probes", &PROBE_HIT_STATS));
        constants.extend(crate::hit_stats(stats, "cache", &CACHE_HIT_STATS));
        let mut io = Io::default();
        let ports = LightPorts {
            frame: io.optional("gi_frame", GI_FRAME),
            probes: io.optional("gi_probes", GI_PROBES),
            lists: io.optional("gi_lists", GI_LISTS),
            trace: io.optional("gi_trace", GI_TRACE),
            answered: io.modify("gi_answered", GI_ANSWERED, Access::StorageReadWrite),
            rays: io.optional(rays.rays, rays.rays_contract()),
            hits: io.optional(rays.hits, rays.hits_contract()),
            surfaces: optional_surfaces(&mut io, &rays),
            sky_frame: io.maybe("sky_frame", SKY_FRAME),
            sky_radiance: io.optional("sky_radiance", SKY_RADIANCE),
            cache: CachePorts::declare(&mut io, true),
            pending: io.publish("gi_pending", GI_PENDING),
            probe_emission: io.publish("gi_probe_emission", crate::GI_PROBE_EMISSION),
            cells: io.publish("gi_cell_pending", CELL_PENDING),
            batch: batch.declare_owner(&mut io),
            pdfs: pdf_batch.declare_owner(&mut io),
            tree: LampPorts::declare(&mut io),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            light: compute(device, &module, &pipeline_layout, "gi_light", &constants),
            header: compute(
                device,
                &module,
                &pipeline_layout,
                "gi_light_header",
                &constants,
            ),
            layout,
            light_header: stream::header_buffer(device, "GI light header"),
            pdf_header: stream::header_buffer(device, "GI density header"),
            rows: None,
            cache_cells: config.cache.cells(),
            cache_rays: config.cache.rays,
            stats: stats.buffer().clone(),
            no_atmosphere: buffer(
                device,
                "GI light no atmosphere",
                SKY_FRAME_BYTES,
                uniform_usage,
            ),
            no_tree: no_tree(device),
            sky_radiance_sampler: sky_radiance_sampler(device),
            cache: helio_core::gpu_cache::GpuCache::new(),
            rays,
            batch,
            pdf_batch,
        }
    }
}

impl RenderPass for GiLightPass {
    fn name(&self) -> &'static str {
        "GILight"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.rows = None;
        let (
            Some(frame),
            Some(probes),
            Some(lists),
            Some(trace),
            Some(answered),
            Some(rays),
            Some(hits),
            Some(surfaces),
            Some([cache_frame, slots, entries, plan, list]),
        ) = (
            written(ctx, self.io.frame),
            written(ctx, self.io.probes),
            written(ctx, self.io.lists),
            written(ctx, self.io.trace),
            written(ctx, self.io.answered),
            written(ctx, self.io.rays),
            written(ctx, self.io.hits),
            written(ctx, self.io.surfaces),
            self.io.cache.written(ctx),
        )
        else {
            return Ok(());
        };
        // The sky as the atmosphere publishes it, if any.
        let sky_frame = ctx.try_buffer(self.io.sky_frame);
        let atmosphere = sky_frame.as_ref().unwrap_or(&self.no_atmosphere);
        let sky_radiance = ctx.view(self.io.sky_radiance);
        let lease = |port, label, count: u32, bytes: u64| {
            ctx.lease_buffer(port, label, u64::from(count) * bytes)
        };
        let LightRows {
            lights,
            pdfs,
            pending,
            probe_emission,
            cells,
        } = &*self.rows.insert(LightRows {
            lights: LightBatchBuffers::of_frame(
                ctx,
                &self.batch,
                &self.io.batch,
                &self.light_header,
            ),
            pdfs: LightPdfBatchBuffers::of_frame(
                ctx,
                &self.pdf_batch,
                &self.io.pdfs,
                &self.pdf_header,
            ),
            pending: lease(
                self.io.pending,
                "GI pending light",
                self.rays.capacity,
                PENDING_BYTES,
            ),
            probe_emission: lease(
                self.io.probe_emission,
                "GI probe emission",
                crate::MAX_RAYS,
                8,
            ),
            cells: lease(
                self.io.cells,
                "GI cell pending light",
                self.cache_rays,
                CELL_PENDING_BYTES,
            ),
        });
        let tree = self.io.tree.read(ctx, &self.no_tree);
        let [nodes, leaves, info] = bind_tree(&tree);
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI light"),
                layout: &self.layout,
                entries: &[
                    entry(0, &frame),
                    entry(1, &probes),
                    entry(2, &lists),
                    entry(3, atmosphere),
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&sky_radiance),
                    },
                    wgpu::BindGroupEntry {
                        binding: 24,
                        resource: wgpu::BindingResource::Sampler(&self.sky_radiance_sampler),
                    },
                    entry(5, &trace),
                    entry(6, &hits),
                    entry(7, &surfaces),
                    entry(11, pending),
                    entry(12, &answered),
                    entry(13, &lights.header),
                    entry(14, &lights.queries),
                    entry(16, &self.stats),
                    entry(17, &cache_frame),
                    entry(18, &slots),
                    entry(19, &entries),
                    entry(20, &plan),
                    entry(21, &list),
                    entry(22, cells),
                    entry(23, &rays),
                    entry(25, &pdfs.header),
                    entry(26, &pdfs.queries),
                    entry(29, probe_emission),
                    nodes,
                    leaves,
                    info,
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        // The batch's count, from 0; no densities yet.
        cmds.clear_buffer(&lights.header, 0, None);
        cmds.clear_buffer(&pdfs.header, 0, None);
        pdfs.clear(&mut cmds);
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("GI light"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.light);
        // A workgroup a probe, then one for 64 of the cache's and the lamps'
        // rays; those past this frame's counts return at once.
        let cache_groups =
            (self.cache_cells * crate::cache::RAYS_PER_CELL + LAMP_RAYS).div_ceil(64);
        pass.dispatch_workgroups(MAX_UPDATES + cache_groups, 1, 1);
        pass.set_pipeline(&self.header);
        pass.dispatch_workgroups(1, 1, 1);
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        let Some(rows) = &self.rows else {
            return;
        };
        ports.publish_buffer(self.io.pending, &rows.pending);
        ports.publish_buffer(self.io.probe_emission, &rows.probe_emission);
        ports.publish_buffer(self.io.cells, &rows.cells);
        rows.lights.publish(&self.io.batch, ports);
        rows.pdfs.publish(&self.io.pdfs, ports);
    }
}

/// The pins of [`GiShadowPass`].
#[derive(Clone, Copy)]
struct ShadowPorts {
    frame: Port<Buffer>,
    trace: Port<Buffer>,
    pending: Port<Buffer>,
    probe_emission: Port<Buffer>,
    cells: Port<Buffer>,
    rays: Port<Buffer>,
    hits: Port<Buffer>,
    surfaces: Port<Buffer>,
    queries: Port<Buffer>,
    samples: Port<Buffer>,
    densities: Port<Buffer>,
    radiances: Port<Buffer>,
    cache: CachePorts,
    shadows: StreamPorts,
    tree: LampPorts,
}

pub struct GiShadowPass {
    decls: Vec<PortDecl>,
    io: ShadowPorts,
    shadows: Stream,
    cache_cells: u32,
    /// The shadow stream's answers, started each frame.
    answers: std::sync::Arc<stream::Answers>,
    /// The shadow stream's header, and this frame's rows.
    shadow_header: wgpu::Buffer,
    buffers: Option<StreamBuffers>,
    no_tree: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    shadow: helio_core::shader::DeferredCompute,
    header: helio_core::shader::DeferredCompute,
    stats: wgpu::Buffer,
    cache: helio_core::gpu_cache::GpuCache,
}

impl GiShadowPass {
    pub(crate) fn layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
        let mut entries = vec![
            uniform(0, FRAME_BYTES),
            uniform(5, TRACE_BYTES),
            storage(6, true),
            storage(7, true),
            storage(8, false),
            storage(9, false),
            storage(10, false),
            storage(11, false),
            storage(14, false),
            storage(15, true),
            storage(16, false),
            storage(27, true),
            storage(28, true),
            storage(29, false),
        ];
        entries.extend(cache_entries());
        entries.extend(LampPorts::entries());
        entries
    }

    /// The pass, counting its shadow rays into `stats`, the shadow stream's
    /// answers `answers`; `met`, the samplers whose lights GI's rays meet
    /// (`light_samples::pdf`'s answer for [`crate::pdf_batch`]).
    pub fn new(
        device: &wgpu::Device,
        config: &GiConfig,
        stats: &helio_core::FrameStats,
        answers: std::sync::Arc<stream::Answers>,
        met: u32,
    ) -> Self {
        let entries = Self::layout_entries();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GI shadow"),
            entries: &entries,
        });
        let module = module(device);
        let pipeline_layout = crate::pipeline_layout(device, "GI shadow", &layout);
        let shadows = crate::shadow_stream(&config.cache);
        let mut constants =
            stats.slot_constants(&[("GI_SHADOW_STAT", &format!("rays.{}", shadows.name))]);
        constants.push(("CACHE_CELLS", f64::from(config.cache.cells())));
        constants.push(("GI_LIGHTS_MET", f64::from(met)));
        let rays = crate::gi_stream(config);
        let batch = crate::light_batch(&config.cache);
        let pdf_batch = crate::pdf_batch(config);
        let kept = Access::StorageReadWrite;
        let mut io = Io::default();
        let ports = ShadowPorts {
            frame: io.optional("gi_frame", GI_FRAME),
            trace: io.optional("gi_trace", GI_TRACE),
            pending: io.modify("gi_pending", GI_PENDING, kept),
            probe_emission: io.modify("gi_probe_emission", crate::GI_PROBE_EMISSION, kept),
            cells: io.modify("gi_cell_pending", CELL_PENDING, kept),
            rays: io.optional(rays.rays, rays.rays_contract()),
            hits: io.optional(rays.hits, rays.hits_contract()),
            surfaces: optional_surfaces(&mut io, &rays),
            queries: io.optional(batch.queries, batch.queries_contract()),
            samples: io.optional(batch.samples, batch.samples_contract()),
            densities: io.optional(pdf_batch.densities, pdf_batch.densities_contract()),
            radiances: io.optional(pdf_batch.radiances, pdf_batch.radiances_contract()),
            cache: CachePorts::declare(&mut io, false),
            shadows: shadows.declare_owner(&mut io),
            tree: LampPorts::declare(&mut io),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            shadow: compute(device, &module, &pipeline_layout, "gi_shadow", &constants),
            header: compute(
                device,
                &module,
                &pipeline_layout,
                "gi_shadow_header",
                &constants,
            ),
            layout,
            shadow_header: stream::header_buffer(device, "GI shadow header"),
            buffers: None,
            no_tree: no_tree(device),
            stats: stats.buffer().clone(),
            cache: helio_core::gpu_cache::GpuCache::new(),
            cache_cells: config.cache.cells(),
            shadows,
            answers,
        }
    }
}

impl RenderPass for GiShadowPass {
    fn name(&self) -> &'static str {
        "GIShadow"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        self.answers.begin();
        self.buffers = None;
        let (
            Some(frame),
            Some(trace),
            Some(pending),
            Some(probe_emission),
            Some(cells),
            Some(rays),
            Some(hits),
            Some(surfaces),
            Some(queries),
            Some(samples),
            Some(densities),
            Some(radiances),
            Some([cache_frame, slots, entries, plan, list]),
        ) = (
            written(ctx, self.io.frame),
            written(ctx, self.io.trace),
            written(ctx, self.io.pending),
            written(ctx, self.io.probe_emission),
            written(ctx, self.io.cells),
            written(ctx, self.io.rays),
            written(ctx, self.io.hits),
            written(ctx, self.io.surfaces),
            written(ctx, self.io.queries),
            written(ctx, self.io.samples),
            written(ctx, self.io.densities),
            written(ctx, self.io.radiances),
            self.io.cache.written(ctx),
        )
        else {
            return Ok(());
        };
        let buffers = &*self.buffers.insert(StreamBuffers::of_frame(
            ctx,
            &self.shadows,
            &self.io.shadows,
            &self.shadow_header,
        ));
        let tree = self.io.tree.read(ctx, &self.no_tree);
        let [nodes, leaves, info] = bind_tree(&tree);
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI shadow"),
                layout: &self.layout,
                entries: &[
                    entry(0, &frame),
                    entry(5, &trace),
                    entry(6, &hits),
                    entry(7, &surfaces),
                    entry(8, &buffers.rays),
                    entry(9, &buffers.hits),
                    entry(10, &buffers.header),
                    entry(11, &pending),
                    entry(14, &queries),
                    entry(15, &samples),
                    entry(16, &self.stats),
                    entry(27, &densities),
                    entry(28, &radiances),
                    entry(29, &probe_emission),
                    entry(17, &cache_frame),
                    entry(18, &slots),
                    entry(19, &entries),
                    entry(20, &plan),
                    entry(21, &list),
                    entry(22, &cells),
                    entry(23, &rays),
                    nodes,
                    leaves,
                    info,
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        // The shadow stream's count, from 0.
        cmds.clear_buffer(&buffers.header, 0, None);
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("GI shadow"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.shadow);
        // A workgroup a probe, then one for 64 of the cache's and the lamps'
        // rays; those past this frame's counts return at once.
        let cache_groups =
            (self.cache_cells * crate::cache::RAYS_PER_CELL + LAMP_RAYS).div_ceil(64);
        pass.dispatch_workgroups(MAX_UPDATES + cache_groups, 1, 1);
        pass.set_pipeline(&self.header);
        pass.dispatch_workgroups(1, 1, 1);
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        if let Some(buffers) = &self.buffers {
            buffers.publish(&self.io.shadows, ports);
        }
    }
}
