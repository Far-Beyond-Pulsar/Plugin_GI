//! The light the air holds, from the probes (`gi_air.wgsl`): GI's source of
//! the frame's `helio_frame_api::air_light`, for the media (fog, smoke) that
//! scatter it. One small dispatch over the view's coarse volume, in the
//! frames one of them is there; it reads the probes as the resolve does and
//! traces nothing.

use helio_core::graph::ports::{
    Buffer, Contract, Extent, Io, Layers, Port, PortDecl, Texture, TextureType,
};
use helio_core::graph::SceneContent;
use helio_core::{PassContext, PassIo, RenderPass, Result as HelioResult};
use helio_frame_api::air_light::{self, Readers, SIZE};
use helio_frame_api::media;
use helio_frame_api::rays::stream;

use crate::written;
use crate::{
    compute, entry, pipeline_layout, storage, uniform, FRAME_BYTES, GI_COMMON_SNIPPET, GI_FRAME,
    GI_PROBES, GI_SAMPLE_SNIPPET,
};

/// The snippets `gi_air.wgsl` is built with.
pub(crate) const SNIPPETS: [helio_core::shader::ShaderSnippet; 5] = [
    media::SNIPPET,
    air_light::SNIPPET,
    stream::SNIPPET,
    GI_COMMON_SNIPPET,
    GI_SAMPLE_SNIPPET,
];

/// Graph key of the source's volume.
pub const GI_AIR: Contract<Texture> = {
    let mut ty =
        TextureType::internal(air_light::FORMAT).extent(Extent::Absolute(SIZE[0], SIZE[1]));
    ty.dim = wgpu::TextureViewDimension::D3;
    ty.layers = Layers::Setting("air_light");
    Contract::texture("gi_air", ty)
};

/// The pins of [`GiAirPass`].
#[derive(Clone, Copy)]
struct AirPorts {
    frame: Port<Buffer>,
    probes: Port<Buffer>,
    volume: Port<Texture>,
}

/// The probes' light on the cells of the air (module docs).
pub struct GiAirPass {
    decls: Vec<PortDecl>,
    io: AirPorts,
    readers: Readers,
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    volume: Option<wgpu::TextureView>,
    /// Whether this frame's probes were there to read.
    lit: bool,
    cache: helio_core::gpu_cache::GpuCache,
}

impl GiAirPass {
    pub(crate) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 4] {
        [
            uniform(0, FRAME_BYTES),
            storage(1, true),
            storage(2, true),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: air_light::FORMAT,
                    view_dimension: wgpu::TextureViewDimension::D3,
                },
                count: None,
            },
        ]
    }

    /// The pass, running in the frames that hold one of `readers`.
    pub fn new(device: &wgpu::Device, readers: Readers) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GI air"),
            entries: &Self::layout_entries(),
        });
        let module = helio_core::shader::module_with(
            device,
            "GI air",
            helio_core::include_wgsl!("../shaders/gi_air.wgsl"),
            &SNIPPETS,
        );
        let pipeline_layout = pipeline_layout(device, "GI air", &layout);
        let mut io = Io::default();
        let ports = AirPorts {
            frame: io.optional("gi_frame", GI_FRAME),
            probes: io.optional("gi_probes", GI_PROBES),
            volume: io.publish("gi_air", GI_AIR),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            readers,
            pipeline: compute(device, &module, &pipeline_layout, "gi_air", &[]),
            layout,
            volume: None,
            lit: false,
            cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }

    /// Records the light of `probes` (with `frame`, [`crate::GiPass`]'s) on
    /// `camera`'s cells, into `volume` ([`air_light::volume`]).
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        cmds: &mut helio_core::CommandRecorder<'_>,
        [frame, probes, camera]: [&wgpu::Buffer; 3],
        volume: &wgpu::TextureView,
    ) {
        self.cache.end_frame();
        let group = self.cache.bind_group(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI air"),
                layout: &self.layout,
                entries: &[
                    entry(0, frame),
                    entry(1, probes),
                    entry(2, camera),
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(volume),
                    },
                ],
            },
        );
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("GI air"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.pipeline);
        let [x, y, z] = SIZE.map(|cells| cells.div_ceil(4));
        pass.dispatch_workgroups(x, y, z);
    }
}

impl RenderPass for GiAirPass {
    fn name(&self) -> &'static str {
        "GIAir"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn is_member(&mut self, scene: &mut SceneContent<'_>) -> bool {
        self.readers.live(scene)
    }

    fn on_leave(&mut self, _device: &wgpu::Device) {
        self.volume = None;
        self.lit = false;
        self.cache = helio_core::gpu_cache::GpuCache::new();
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let probes = written(ctx, self.io.frame).zip(written(ctx, self.io.probes));
        self.lit = probes.is_some();
        let Some((frame, probes)) = probes else {
            return Ok(());
        };
        let volume = self
            .volume
            .get_or_insert_with(|| air_light::volume(ctx.device, "GI air"))
            .clone();
        let mut cmds = ctx.graphics_cmds();
        let camera = ctx.camera.clone();
        self.record(ctx.device, &mut cmds, [&frame, &probes, &camera], &volume);
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        if let Some(volume) = self.volume.as_ref().filter(|_| self.lit) {
            ports.publish_view(self.io.volume, volume);
        }
    }
}
