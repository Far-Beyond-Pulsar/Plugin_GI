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
//! A probe never updated whose hits met cells still new holds once and writes
//! its index into the fixed-delay GPU ring buffer (`GI_HELD`, 4 frames deep).
//! `GiPass` merges the slot written 4 frames earlier back into `gi_lists` on
//! the GPU (`gi_merge_held`) — zero CPU readback, zero atomics, and identical
//! retry timing regardless of CPU/GPU load.

use std::sync::Arc;

use helio_core::{PassContext, RenderPass, Result as HelioResult};
use helio_frame_api::rays::stream;
use helio_frame_api::sampling::HASH_SNIPPET;

use crate::{
    compute, entry, pipeline_layout, storage, uniform, FRAME_BYTES, GI_ANSWERED, GI_COMMON_SNIPPET,
    GI_FRAME, GI_HELD, GI_LISTS, GI_PENDING, GI_PROBES, GI_RAYS_SNIPPET, MAX_UPDATES,
};

/// The snippets `gi_integrate.wgsl` is built with.
pub(crate) const SNIPPETS: [helio_core::shader::ShaderSnippet; 4] = [
    stream::SNIPPET,
    HASH_SNIPPET,
    GI_COMMON_SNIPPET,
    GI_RAYS_SNIPPET,
];

/// Fixed delay (in frames) before a held probe is merged back into `gi_lists`.
pub(crate) const HELD_SLOTS: u32 = 4;

/// The probes' integration (module docs).
pub struct GiIntegratePass {
    /// GI's stream's answers and the shadow stream's.
    answers: [Arc<stream::Answers>; 2],
    /// The shadow stream's hits (what a probe's own light sample waits on).
    shadow_hits: &'static str,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    cache: helio_core::gpu_cache::GpuCache,
    reads: &'static [&'static str],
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
            storage(6, false),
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
        Self {
            answers,
            shadow_hits: shadows.hits,
            pipeline: compute(device, &module, &pipeline_layout, "gi_integrate", &[]),
            layout,
            cache: helio_core::gpu_cache::GpuCache::new(),
            reads: helio_frame_api::static_names(&[
                GI_FRAME,
                GI_PROBES,
                GI_LISTS,
                GI_PENDING,
                GI_ANSWERED,
                GI_HELD,
                shadows.hits,
            ]),
        }
    }
}

impl RenderPass for GiIntegratePass {
    fn name(&self) -> &'static str {
        "GIIntegrate"
    }

    fn reads(&self) -> &'static [&'static str] {
        self.reads
    }

    fn writes(&self) -> &'static [&'static str] {
        &[GI_PROBES, GI_HELD]
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        if !self.answers.iter().all(|a| a.complete()) {
            return Ok(());
        }
        let binding = |name: &str| ctx.registry.buffer_binding(name);
        let (
            Some(frame),
            Some(probes),
            Some(lists),
            Some(pending),
            Some(shadows),
            Some(answered),
            Some(held),
        ) = (
            binding(GI_FRAME),
            binding(GI_PROBES),
            binding(GI_LISTS),
            binding(GI_PENDING),
            binding(self.shadow_hits),
            binding(GI_ANSWERED),
            binding(GI_HELD),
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
                    entry(0, frame),
                    entry(1, probes),
                    entry(2, lists),
                    entry(3, pending),
                    entry(4, shadows),
                    entry(5, answered),
                    entry(6, held),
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
