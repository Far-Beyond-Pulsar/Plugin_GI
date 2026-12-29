//! Functions of GI's shaders on a device (skipped without one). What the probes stand in for: a reflection (`reflect_probes`): a
//! surface's own light turned toward the lobe as the probes' light changes, or, where that is not known,
//! the probes' (without the visibility test for a point hidden from them), and only the outer edge of
//! the grids is left to the sky. A ray's hit the cache has no light for yet (`gi_hit_probes`): their
//! light as far as they hold it. And what a lamp's light on a ray's hit sends back along the ray
//! (`gi_hit_direct`). Runs on a software adapter only: it never takes the machine's GPU.

use glam::Vec3;

const COUNT: usize = 16;

const KERNEL: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

// Stand-ins for the probes: `at.x` is how far they hold the point, `at.y` how
// far they would without their visibility.
fn gi_irradiance_with(at: vec3<f32>, n: vec3<f32>, visibility: bool) -> vec4<f32> {
    if visibility { return vec4<f32>(select(vec3<f32>(0.0), vec3<f32>(1.0), at.x > 0.0), at.x); }
    return vec4<f32>(select(vec3<f32>(0.0), vec3<f32>(3.0), at.y > 0.0), at.y);
}
// The probes about the normal and about the lobe: `at.x` and `at.y`.
struct GiTurned { irradiance: vec4<f32>, turned: vec3<f32> }
fn gi_irradiance_turned(at: vec3<f32>, n: vec3<f32>, f: vec3<f32>, d: vec3<f32>, visibility: bool) -> GiTurned {
    return GiTurned(vec4<f32>(vec3<f32>(at.x), 1.0), vec3<f32>(at.y));
}
fn light_luminance(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }
fn gi_irradiance(at: vec3<f32>, n: vec3<f32>) -> vec4<f32> { return gi_irradiance_with(at, n, true); }

@compute @workgroup_size(1)
fn main() {
    let z = vec3<f32>(0.0, 0.0, 1.0);
    let none = vec4<f32>(0.0);
    let own = vec4<f32>(5.0, 5.0, 5.0, 1.0);
    out[0] = reflect_probes(vec3<f32>(1.0, 1.0, 0.0), z, z, 0.5, none);
    out[1] = reflect_probes(vec3<f32>(0.0, 1.0, 0.0), z, z, 0.5, none);
    out[2] = reflect_probes(vec3<f32>(0.25, 0.5, 0.0), z, z, 0.5, none);
    out[3] = reflect_probes(vec3<f32>(0.0, 0.0, 0.0), z, z, 0.5, none);
    let probes = vec4<f32>(3.0, 2.0, 1.0, 0.5);
    out[4] = reflect_layer(probes, vec3<f32>(9.0), 0.0);
    out[5] = reflect_layer(probes, vec3<f32>(1.0, 4.0, 5.0), 0.5);
    out[6] = reflect_layer(vec4<f32>(0.0), vec3<f32>(1.0, 4.0, 5.0), 1.0);
    out[7] = vec4<f32>(gi_hit_probes(vec3<f32>(1.0, 1.0, 0.0), z), 0.0);
    out[8] = vec4<f32>(gi_hit_probes(vec3<f32>(0.01, 1.0, 0.0), z), 0.0);
    out[9] = vec4<f32>(gi_hit_probes(vec3<f32>(0.0, 1.0, 0.0), z), 0.0);
    out[10] = reflect_probes(vec3<f32>(5.0, 5.0, 0.0), z, z, 0.5, own);
    out[11] = reflect_probes(vec3<f32>(5.0, 8.0, 0.0), z, z, 0.5, own);
    out[12] = reflect_probes(vec3<f32>(2.0, 3.0, 0.0), z, z, 0.5, own);
    out[13] = reflect_probes(vec3<f32>(500.0, 600.0, 0.0), z, z, 0.5, own);
    out[14] = reflect_probes(vec3<f32>(0.0, 0.0, 0.0), z, z, 0.5, own);
    out[15] = reflect_probes(vec3<f32>(500.0, 600.0, 0.0), z, z, 0.5, vec4<f32>(0.0, 0.0, 0.0, 1.0));
}
"#;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                force_fallback_adapter: true,
                compatible_surface: None,
                ..Default::default()
            })
            .await
            .ok()?;
        adapter.request_device(&Default::default()).await.ok()
    })
}

/// The WGSL function `name` as the pass has it.
fn function(source: &str, name: &str) -> String {
    let source = source.replace("\r\n", "\n");
    let from = source
        .find(&format!("fn {name}("))
        .expect("the pass has the function");
    let to = source[from..].find("\n}\n").expect("it ends") + from + 3;
    source[from..to].to_string()
}

/// What `source`'s `main` writes to its `count` rows of `out`.
fn run(
    (device, queue): (wgpu::Device, wgpu::Queue),
    source: String,
    count: usize,
) -> Vec<[f32; 4]> {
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
    let size = 16 * count as u64;
    let out = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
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
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
    queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mapped = read.slice(..).get_mapped_range().expect("mapped");
    bytemuck::cast_slice(&mapped).to_vec()
}

#[test]
fn a_point_hidden_from_the_probes_takes_neither_the_open_sky_nor_the_survivors_light_in_full() {
    let Some(gpu) = device() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let source = format!(
        "{KERNEL}\n{}\n{}\n{}\n{}",
        function(include_str!("../shaders/gi_reflect.wgsl"), "reflect_probes"),
        function(include_str!("../shaders/gi_reflect.wgsl"), "reflect_layer"),
        function(
            helio_gi_api::GI_SAMPLE_SNIPPET.source,
            "gi_irradiance_filled"
        ),
        function(include_str!("../shaders/gi_hit.wgsl"), "gi_hit_probes"),
    );
    let v = run(gpu, source, COUNT);
    assert_eq!(v[0], [1.0, 1.0, 1.0, 1.0], "held: the probes' light");
    assert_eq!(
        v[1],
        [3.0, 3.0, 3.0, 1.0],
        "hidden, with no light known at the surface: theirs without the visibility test"
    );
    assert_eq!(
        v[2],
        [2.0, 2.0, 2.0, 0.5],
        "half hidden at the grids' edge: a mix, and the sky for the rest"
    );
    assert_eq!(v[3], [0.0; 4], "outside the grids: the sky's");
    assert_eq!(v[4], [3.0, 2.0, 1.0, 0.5], "no traced light: the probes'");
    assert_eq!(v[5], [2.0, 3.0, 3.0, 0.75], "between the two: their mix");
    assert_eq!(
        v[6],
        [1.0, 4.0, 5.0, 1.0],
        "traced light alone: the probes, not read, leave no trace"
    );
    assert_eq!(v[7], [1.0, 1.0, 1.0, 0.0], "a held hit: the probes' light");
    assert_eq!(
        v[8],
        [0.01, 0.01, 0.01, 0.0],
        "a hit nearly hidden: little of the few survivors' light"
    );
    assert_eq!(v[9], [0.0; 4], "a hidden hit: none");
    let near = |i: usize, light: f32, why: &str| {
        assert!(
            v[i][..3]
                .iter()
                .all(|c| (c - light).abs() < 1e-3 * light.max(1.0))
                && v[i][3] == 1.0,
            "{why}: {:?}",
            v[i]
        );
    };
    near(10, 5.0, "the same light all round: the surface's own");
    near(11, 8.0, "more of it toward the lobe: so much more");
    near(
        12,
        6.0,
        "probes darker than the surface: their change as it is",
    );
    near(
        13,
        6.0,
        "probes a hundred times too bright (daylight under the floor): their change alone, a fifth",
    );
    near(14, 5.0, "a point no probe sees: the surface's own");
    near(15, 0.0, "no light at the surface: none");
}

/// The probes' light on a surface a normal map turned off its face is what
/// comes from above both: the integral of their radiance times the cosine
/// over that part of the sphere. One turned to look into the ground by 45
/// degrees took the ground's own light, four times its due on the edges of a
/// cathedral's paving.
#[test]
fn a_bumped_surface_takes_no_light_of_the_probes_from_under_its_face() {
    let Some(gpu) = device() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let face = Vec3::Y;
    let normals =
        [0.0f32, 0.4, 1.0, 1.5, 2.6].map(|t| Vec3::new(t.sin() * 0.6, t.cos(), t.sin() * 0.8));
    // Radiance 1 + l . w, brighter from below and from the side.
    let l = Vec3::new(0.3, -0.5, 0.2);
    let mut main = String::new();
    for (i, n) in normals.iter().enumerate() {
        main += &format!(
            "    out[{i}] = gi_sh_basis_on(vec3<f32>({:?}, {:?}, {:?}), vec3<f32>(0.0, 1.0, 0.0));\n",
            n.x, n.y, n.z
        );
    }
    let source = format!(
        "@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;\n\
         const GI_PI: f32 = 3.14159265;\n{}\n{}\n@compute @workgroup_size(1)\nfn main() {{\n{main}}}\n",
        function(helio_gi_api::GI_COMMON_SNIPPET.source, "gi_sh_basis"),
        function(helio_gi_api::GI_SAMPLE_SNIPPET.source, "gi_sh_basis_on"),
    );
    let v = run(gpu, source, normals.len());
    // The light as the probes hold it: the harmonics of irradiance / pi (the
    // cosine leaves the first band whole and two thirds of the second).
    let light = [
        1.0 / 0.282095,
        l.y / 0.488603 / 1.5,
        l.z / 0.488603 / 1.5,
        l.x / 0.488603 / 1.5,
    ];
    for (n, basis) in normals.iter().zip(&v) {
        const STEPS: u32 = 400;
        let mut sum = 0.0;
        for i in 0..STEPS * 2 * STEPS {
            let y = 1.0 - (2.0 * (i / (2 * STEPS)) as f32 + 1.0) / STEPS as f32;
            let a = std::f32::consts::PI * ((i % (2 * STEPS)) as f32 + 0.5) / STEPS as f32;
            let w = Vec3::new(
                (1.0 - y * y).sqrt() * a.cos(),
                y,
                (1.0 - y * y).sqrt() * a.sin(),
            );
            if w.dot(face) > 0.0 {
                sum += f64::from((1.0 + l.dot(w)) * w.dot(*n).max(0.0));
            }
        }
        let want = sum as f32 * 4.0 / (2 * STEPS * STEPS) as f32;
        let have: f32 = basis.iter().zip(light).map(|(b, l)| b * l).sum();
        assert!((have - want).abs() < 2e-3, "normal {n}: {have}, not {want}");
    }
}

/// What a hit sends back of a lamp's light goes where its surface throws it. The specular lobe's part
/// was sent out evenly: the metal shade that holds a lamp gave a third of a bar's first bounce to corners
/// that see it from the side. Over every way the light may come from it is still all of the surface's
/// reflectance (however smooth: a mirror's lobe is widened, not dimmed), and a rough surface's is the
/// frame's BSDF, which the path tracer goes by.
#[test]
fn a_hit_throws_a_lamp_s_light_where_its_surface_does() {
    let Some(gpu) = device() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    use helio_frame_api::gbuffer::{BSDF_SNIPPET, SURFACE_SNIPPET};
    use helio_frame_api::rays::{light_samples, stream};
    let hit = include_str!("../shaders/gi_hit.wgsl").replace("\r\n", "\n");
    let line = |start: &str| {
        let from = hit.find(start).expect("gi_hit has it");
        hit[from..from + hit[from..].find('\n').unwrap()].to_string()
    };
    let kernel = [
        "//!use frame_hash\n//!use frame_ray_stream\n//!use frame_ray_surface\n//!use frame_surface\n\
         //!use frame_bsdf\n//!use frame_light_samples\n"
            .to_string(),
        line("const PI:"),
        line("const GI_SIDE_NEAR:"),
        line("const GI_SIDE_FAR:"),
        line("const GI_SIDE_LOBE:"),
        line("const GI_PATH_ROUGHNESS:"),
        "struct GiHitDirect { light: vec3<f32>, side: vec3<f32>, lit: bool }".to_string(),
        function(&hit, "gi_hit_direct"),
        function(&hit, "gi_hit_direct_with"),
        r#"
@group(0) @binding(0) var<storage, read_write> out: array<vec4<f32>>;

// A copper's, a varnish's and a plaster's: metalness and roughness.
const SURFACES = array<vec2<f32>, 4>(vec2<f32>(1.0, 0.05), vec2<f32>(1.0, 0.8), vec2<f32>(0.0, 0.1), vec2<f32>(0.0, 0.9));

fn lamp(way: vec3<f32>) -> LightSample {
    return LightSample(vec3<f32>(1.0), 1.0, scene_pack_unit(way), 0.0, 0u, 1u);
}

@compute @workgroup_size(1)
fn main() {
    let n = vec3<f32>(0.0, 0.0, 1.0);
    for (var k = 0u; k < 4u; k++) {
        let s = surface_data(vec3<f32>(0.8), n, SURFACES[k].y, SURFACES[k].x, vec3<f32>(0.0));
        let row = scene_surface_pack(s, n);
        // Seen from 45 degrees, the light from every way above.
        let v = normalize(vec3<f32>(1.0, 0.0, 1.0));
        var sum = 0.0;
        for (var i = 0u; i < 128u * 256u; i++) {
            let z = (f32(i / 256u) + 0.5) / 128.0;
            let a = 2.0 * PI * (f32(i % 256u) + 0.5) / 256.0;
            let l = vec3<f32>(sqrt(1.0 - z * z) * vec2<f32>(cos(a), sin(a)), z);
            sum += gi_hit_direct(row, -v, lamp(l), GI_SIDE_NEAR).light.x;
        }
        out[4u * k] = vec4<f32>(sum * 2.0 * PI / (128.0 * 256.0), bsdf_directional_albedo(s, v.z).x, 0.0, 0.0);
        // A lamp straight above it, seen from 10, 40 and 75 degrees.
        let angles = array<f32, 3>(0.1745, 0.6981, 1.309);
        for (var j = 0u; j < 3u; j++) {
            let w = vec3<f32>(sin(angles[j]), 0.0, cos(angles[j]));
            out[4u * k + 1u + j] = vec4<f32>(gi_hit_direct(row, -w, lamp(n), GI_SIDE_NEAR).light.x, bsdf_eval(s, w, n).x, 0.0, 0.0);
        }
    }
}
"#
        .to_string(),
    ]
    .join("\n");
    let source = helio_core::shader::resolve_with(
        &kernel,
        &[
            helio_frame_api::sampling::HASH_SNIPPET,
            stream::SNIPPET,
            stream::SURFACE_SNIPPET,
            SURFACE_SNIPPET,
            BSDF_SNIPPET,
            light_samples::SNIPPET,
        ],
    );
    let v = run(gpu, source.into_owned(), 16);
    for (k, name) in ["polished metal", "rough metal", "varnish", "plaster"]
        .iter()
        .enumerate()
    {
        // (A widened metal reflects some of it twice, and keeps a little more: a twentieth here.)
        let [all, albedo, ..] = v[4 * k];
        assert!(
            (all / albedo - 1.0).abs() < 0.08,
            "{name}: {all} of all the light, not {albedo}"
        );
        let [near, middle, side] = [1, 2, 3].map(|j| v[4 * k + j]);
        // A polished metal's light goes back to the lamp.
        if k == 0 {
            assert!(
                side[0] < 0.5 * near[0],
                "{name}: {} from the side, {} from the lamp",
                side[0],
                near[0]
            );
        }
        // Rougher than the least a path ends on: the path tracer's.
        if k % 2 == 1 {
            for [have, want, ..] in [near, middle, side] {
                assert!(
                    (have / want - 1.0).abs() < 0.1,
                    "{name}: {have}, not {want}"
                );
            }
        }
    }
}
