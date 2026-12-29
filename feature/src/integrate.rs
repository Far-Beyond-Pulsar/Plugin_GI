//! This frame's probe rays into their probes (`gi_integrate.wgsl`, README.md
//! "The frame"), once their hits were lit (from the radiance cache, or on
//! the spot where it has no light for them, through the shadow stream): the
//! probes update in the frame their rays were traced in. On a frame where a
//! tracer answered GI's stream or the shadow stream short (`stream::Answers`:
//! a kind's kernels still compiling, what it traces not drawn yet) the
//! probes hold: rays that miss geometry a tracer knows of would teach them a
//! world without it, and their history keeps what it is taught for many
//! updates.
//!
//! A probe never updated whose hits met cells still new holds once: the
//! schedule (`Schedule`, `READY_FRAMES`) updates every probe that came in a
//! second time once those cells are lit, so nothing is read back and the
//! order depends on neither the CPU's nor the GPU's load.

use std::sync::Arc;

use helio_core::graph::ports::{Access, Buffer, Io, Port, PortDecl};
use helio_core::{PassContext, RenderPass, Result as HelioResult};
use helio_frame_api::rays::stream;
use helio_frame_api::sampling::HASH_SNIPPET;

use crate::written;
use crate::{
    compute, entry, pipeline_layout, storage, uniform, FRAME_BYTES, GI_ANSWERED, GI_COMMON_SNIPPET,
    GI_FRAME, GI_LISTS, GI_PENDING, GI_PROBES, GI_PROBE_EMISSION, GI_RAYS_SNIPPET, MAX_UPDATES,
};

/// The snippets `gi_integrate.wgsl` is built with.
pub(crate) const SNIPPETS: [helio_core::shader::ShaderSnippet; 4] = [
    stream::SNIPPET,
    HASH_SNIPPET,
    GI_COMMON_SNIPPET,
    GI_RAYS_SNIPPET,
];

/// The probes' integration (module docs).
/// The pins of [`GiIntegratePass`].
#[derive(Clone, Copy)]
struct IntegratePorts {
    frame: Port<Buffer>,
    probes: Port<Buffer>,
    lists: Port<Buffer>,
    pending: Port<Buffer>,
    shadow_hits: Port<Buffer>,
    answered: Port<Buffer>,
    probe_emission: Port<Buffer>,
}

pub struct GiIntegratePass {
    decls: Vec<PortDecl>,
    io: IntegratePorts,
    /// GI's stream's answers and the shadow stream's.
    answers: [Arc<stream::Answers>; 2],
    /// The shadow stream's hits (what a probe's own light sample waits on).
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
}

impl GiIntegratePass {
    pub(crate) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 7] {
        [
            uniform(0, FRAME_BYTES),
            storage(1, false),
            storage(2, true),
            storage(3, true),
            storage(4, true),
            storage(5, true),
            storage(6, true),
        ]
    }

    /// The pass, holding the probes on frames where `answers` (GI's
    /// stream's and the shadow stream's, `shadows`) were short.
    pub fn new(
        device: &wgpu::Device,
        answers: [Arc<stream::Answers>; 2],
        shadows: &stream::Stream,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GI integrate"),
            entries: &Self::layout_entries(),
        });
        let module = helio_core::shader::module_with(
            device,
            "GI integrate",
            helio_core::include_wgsl!("../shaders/gi_integrate.wgsl"),
            &SNIPPETS,
        );
        let pipeline_layout = pipeline_layout(device, "GI integrate", &layout);
        let mut io = Io::default();
        let ports = IntegratePorts {
            frame: io.optional("gi_frame", GI_FRAME),
            probes: io.modify("gi_probes", GI_PROBES, Access::StorageReadWrite),
            lists: io.optional("gi_lists", GI_LISTS),
            pending: io.optional("gi_pending", GI_PENDING),
            shadow_hits: io.optional(shadows.hits, shadows.hits_contract()),
            answered: io.optional("gi_answered", GI_ANSWERED),
            probe_emission: io.optional("gi_probe_emission", GI_PROBE_EMISSION),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            answers,
            pipeline: compute(device, &module, &pipeline_layout, "gi_integrate", &[]),
            layout,
            cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }
}

impl RenderPass for GiIntegratePass {
    fn name(&self) -> &'static str {
        "GIIntegrate"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !self.answers.iter().all(|a| a.complete()) {
            return Ok(());
        }
        let (
            Some(frame),
            Some(probes),
            Some(lists),
            Some(pending),
            Some(shadows),
            Some(answered),
            Some(emission),
        ) = (
            written(ctx, self.io.frame),
            written(ctx, self.io.probes),
            written(ctx, self.io.lists),
            written(ctx, self.io.pending),
            written(ctx, self.io.shadow_hits),
            written(ctx, self.io.answered),
            written(ctx, self.io.probe_emission),
        )
        else {
            return Ok(());
        };
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI integrate"),
                layout: &self.layout,
                entries: &[
                    entry(0, &frame),
                    entry(1, &probes),
                    entry(2, &lists),
                    entry(3, &pending),
                    entry(4, &shadows),
                    entry(5, &answered),
                    entry(6, &emission),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("GI integrate"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.pipeline);
        // A workgroup a probe; those past this frame's count (`GiFrame`)
        // return at once.
        pass.dispatch_workgroups(MAX_UPDATES, 1, 1);
        Ok(())
    }
}
