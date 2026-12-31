//! Light blended into its own half floats update after update (`gi_half2_pack`) stays where the
//! same blend in full floats does. The packing is one that cuts bits off, as DirectX 12's does,
//! whatever this driver's does; used alone it is measured beside it. Runs on a software adapter; `HELIO_TEST_REAL_ADAPTER` uses the machine's GPU.

const COUNT: usize = 4096;

const KERNEL: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

// `pack2x16float` cut toward zero, from whatever the driver rounds to.
fn pack_truncated(v: vec2<f32>) -> u32 {
    let bits = pack2x16float(v);
    let over = abs(unpack2x16float(bits)) > abs(v);
    return bits - select(0u, 1u, over.x) - select(0u, 0x10000u, over.y);
}

fn noise(n: u32) -> f32 {
    var x = n * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return f32((x >> 22u) ^ x) / 4294967295.0;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    // A level from 0.05 to 20, every other one negative, as harmonics are.
    let level = 0.05 * pow(400.0, noise(id.x)) * select(1.0, -1.0, (id.x & 1u) == 1u);
    var rounded = gi_half2_pack(vec2<f32>(level));
    var truncated = pack_truncated(vec2<f32>(level));
    var exact = gi_half2(rounded).x;
    var sums = vec3<f32>(0.0);
    for (var k = 0u; k < 600u; k++) {
        let fresh = level * 2.0 * noise(id.x * 600u + k + 4096u);
        rounded = gi_half2_pack(mix(gi_half2(rounded), vec2<f32>(fresh), 0.03));
        truncated = pack_truncated(mix(gi_half2(truncated), vec2<f32>(fresh), 0.03));
        exact = mix(exact, fresh, 0.03);
        if k >= 200u {
            sums += vec3<f32>(gi_half2(rounded).x, gi_half2(truncated).x, exact) / level;
        }
    }
    out[id.x] = vec4<f32>(sums / 400.0, 0.0);
}
"#;

/// The WGSL function `name` as the shared source has it.
fn function(source: &str, name: &str) -> String {
    let source = source.replace("\r\n", "\n");
    let from = source.find(&format!("fn {name}(")).expect("it is there");
    let to = source[from..].find("\n}\n").expect("it ends") + from + 3;
    source[from..to].to_string()
}

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                force_fallback_adapter: std::env::var_os("HELIO_TEST_REAL_ADAPTER").is_none(),
                compatible_surface: None,
                ..Default::default()
            })
            .await
            .ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })
}

#[test]
fn a_blended_history_is_not_drawn_toward_zero() {
    let Some((device, queue)) = device() else {
        eprintln!("skipped: no software adapter");
        return;
    };
    let common = include_str!("../../api/src/shaders/gi_common.wgsl");
    // The driver's packing inside `gi_half2_pack`, made to cut as DirectX 12's does.
    let call = " pack2x16float(v)";
    let pack = function(common, "gi_half2_pack");
    assert!(pack.contains(call), "gi_half2_pack no longer calls{call}");
    let source = format!(
        "{}{}{KERNEL}",
        function(common, "gi_half2"),
        pack.replace(call, " pack_truncated(v)")
    );
    #[allow(clippy::disallowed_methods)] // a test's one-off module, not a pass's
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = 16 * COUNT as u64;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(COUNT.div_ceil(64) as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = read.slice(..).get_mapped_range().expect("mapped");
    let rows: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
    let mean = |which: usize| rows.iter().map(|r| f64::from(r[which])).sum::<f64>() / COUNT as f64;
    let (rounded, truncated, exact) = (mean(0), mean(1), mean(2));
    let off = |x: f64| (x / exact - 1.0) * 100.0;
    eprintln!(
        "against full floats: rounded to nearest {:+.3}%, truncated {:+.3}%",
        off(rounded),
        off(truncated)
    );
    assert!(off(truncated) < -1.0, "the packing under test did not cut");
    assert!(
        off(rounded).abs() < 0.2,
        "the history is {}% off",
        off(rounded)
    );
}
