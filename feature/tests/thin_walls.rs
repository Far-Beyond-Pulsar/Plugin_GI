//! Which probes light a point: the light of a bright world through walls
//! thinner than the probes stand apart. The probes are integrated and read
//! by GI's own shaders; what their rays meet is worked out here.

mod common;

use common::{gpu, read, Gpu};
use glam::{DVec3, Vec3};
use helio_gi_api::{
    Clipmap, GpuFrame, DEFAULT_FINEST_SPACING, GI_COMMON_SNIPPET, GI_SAMPLE_SNIPPET, LEVEL_PROBES,
    PROBES, PROBE_WORDS,
};
use helio_pass_gi::{MAX_UPDATES, RAYS};
use wgpu::util::DeviceExt;

/// A probe's updates: enough that its distances have settled.
const UPDATES: u64 = 24;
/// The levels integrated: the finest, and those that answer where it has no
/// probe outside the walls.
const LEVELS: u32 = 3;
/// A radiance of 1 (`scene_pack_radiance`).
const ONE: u32 = 256 | 256 << 9 | 256 << 18 | 16 << 27;
const NO_ROW: u32 = u32::MAX;
/// Where `gi_lists` says how many probes update (`GI_LIST_COUNT`).
const LIST_COUNT: usize = (MAX_UPDATES + PROBES + MAX_UPDATES) as usize;

/// A room, its walls `thick` and black, in a world of radiance 1: closed, or
/// with a doorway, a box cut out of its walls.
struct Room {
    lo: DVec3,
    hi: DVec3,
    thick: f64,
    door: Option<(DVec3, DVec3)>,
}

/// Where a ray from `o` along `d` enters and leaves the box.
fn slabs(o: DVec3, d: DVec3, lo: DVec3, hi: DVec3) -> (f64, f64) {
    let (a, b) = ((lo - o) / d, (hi - o) / d);
    (a.min(b).max_element(), a.max(b).min_element())
}

/// What a ray meets (`GiPending::t` and `rest`): a black wall, the inside of
/// one, or the world.
fn meets(rooms: &[Room], o: DVec3, d: DVec3) -> (f32, u32) {
    let mut met = (0.0, ONE);
    let mut nearest = f64::MAX;
    for room in rooms {
        let (enter, leave) = slabs(o, d, room.lo - room.thick, room.hi + room.thick);
        if enter > leave || leave < 0.0 {
            continue;
        }
        // Through the room and its doorway to the first of its walls.
        let hollow = [Some((room.lo, room.hi)), room.door];
        let hollow = hollow
            .into_iter()
            .flatten()
            .map(|(lo, hi)| slabs(o, d, lo, hi));
        let hollow: Vec<(f64, f64)> = hollow.filter(|(from, to)| from < to).collect();
        let start = enter.max(0.0);
        let mut t = start;
        while let Some(&(_, to)) = hollow.iter().find(|(from, to)| *from <= t && t < *to) {
            t = to;
        }
        if t >= leave {
            continue;
        }
        let inside = t == 0.0;
        if t < nearest {
            nearest = t;
            met = (if inside { -1e-3 } else { t } as f32, 0);
        }
    }
    met
}

/// Ray `k` of a probe's set (`gi_ray_dir`) turned by quaternion `q`.
fn ray(k: u32, q: [f32; 4]) -> DVec3 {
    let i = f64::from(k) + 0.5;
    let z = 1.0 - 2.0 * i / f64::from(RAYS);
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = i * 2.39996323;
    glam::Quat::from_array(q).as_dquat() * DVec3::new(r * phi.cos(), r * phi.sin(), z)
}

fn storage(gpu: &Gpu, contents: &[u8]) -> wgpu::Buffer {
    gpu.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("thin walls"),
            contents,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_SRC,
        })
}

/// Runs `pipeline` over `bound`, `groups` workgroups.
fn dispatch(gpu: &Gpu, pipeline: &wgpu::ComputePipeline, bound: &[&wgpu::Buffer], groups: u32) {
    let entries: Vec<_> = bound
        .iter()
        .zip(0..)
        .map(|(buffer, binding)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("thin walls"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
    gpu.queue.submit([encoder.finish()]);
}

fn pipeline(gpu: &Gpu, module: &wgpu::ShaderModule, entry: &str) -> wgpu::ComputePipeline {
    gpu.device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("thin walls"),
            layout: None,
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
}

/// The frame and the probes about `eye` after `UPDATES` updates each.
fn integrated(gpu: &Gpu, eye: DVec3, rooms: &[Room]) -> [wgpu::Buffer; 2] {
    let clipmap = Clipmap::around(eye, DEFAULT_FINEST_SPACING);
    let module = helio_core::shader::module_with(
        &gpu.device,
        "GI integrate",
        include_str!("../shaders/gi_integrate.wgsl"),
        &[
            helio_frame_api::rays::stream::SNIPPET,
            helio_frame_api::sampling::HASH_SNIPPET,
            GI_COMMON_SNIPPET,
            helio_core::wgsl_snippet!("//!use gi_rays", "../shaders/gi_rays.wgsl"),
        ],
    );
    let integrate = pipeline(gpu, &module, "gi_integrate");
    let probes = storage(gpu, &vec![0; (PROBES * PROBE_WORDS * 4) as usize]);
    let mut list: Vec<u32> = (0..LEVELS * LEVEL_PROBES).collect();
    let places: Vec<DVec3> = list.iter().map(|&i| clipmap.position(i)).collect();
    list.resize(LIST_COUNT, 0);
    list.push(places.len() as u32);
    let list = storage(gpu, bytemuck::cast_slice(&list));
    let shadow_hits = storage(gpu, &[0; 16]);
    let answered = storage(gpu, bytemuck::cast_slice(&[1u32; 4]));
    let mut last = None;
    for update in 0..UPDATES {
        // A turn of its own each update: a random axis's worth of Weyl steps.
        let turn = |k: f64| std::f64::consts::TAU * (k * (update as f64 + 1.0)).fract();
        let q = glam::DQuat::from_euler(
            glam::EulerRot::ZXZ,
            turn(0.754_877_666),
            (1.0 - turn(0.569_840_291) / std::f64::consts::PI).acos(),
            turn(0.362_177_4),
        )
        .as_quat()
        .to_array();
        let rays: Vec<DVec3> = (0..RAYS).map(|k| ray(k, q)).collect();
        // Every other ray's light as its probe's glow, which the readers here
        // add: walls keep out the one as the other.
        let mut glows: Vec<[u32; 2]> = Vec::with_capacity(places.len() * rays.len());
        let pending: Vec<[u32; 4]> = places
            .iter()
            .flat_map(|&at| rays.iter().map(move |&d| (at, d)))
            .map(|(at, d)| {
                let (t, light) = meets(rooms, at, d);
                let glows_here = glows.len() % 2 == 1;
                glows.push([if glows_here { light } else { 0 }, NO_ROW]);
                [0, if glows_here { 0 } else { light }, t.to_bits(), NO_ROW]
            })
            .collect();
        let frame = storage(
            gpu,
            bytemuck::bytes_of(&GpuFrame {
                levels: clipmap.levels(eye),
                rotation: q,
                ..bytemuck::Zeroable::zeroed()
            }),
        );
        let pending = storage(gpu, bytemuck::cast_slice(&pending));
        let glows = storage(gpu, bytemuck::cast_slice(&glows));
        let bound = [
            &frame,
            &probes,
            &list,
            &pending,
            &shadow_hits,
            &answered,
            &glows,
        ];
        dispatch(gpu, &integrate, &bound, places.len() as u32);
        last = Some(frame);
    }
    [last.expect("an update"), probes]
}

const READER: &str = r#"//!use gi_common
//!use gi_sample
struct Point {
    p: vec4<f32>,
    n: vec4<f32>,
}
@group(0) @binding(0) var<uniform> frame_gi: GiFrame;
@group(0) @binding(1) var<storage, read> gi_probes: array<u32>;
@group(0) @binding(2) var<storage, read> points: array<Point>;
@group(0) @binding(3) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(64)
fn read_probes(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&points) { return; }
    out[id.x] = gi_irradiance(points[id.x].p.xyz, points[id.x].n.xyz);
}
"#;

/// The light the probes give surfaces at `points` (their places from the eye
/// and their normals): irradiance / pi, and how far the probes hold it.
fn light(gpu: &Gpu, [frame, probes]: &[wgpu::Buffer; 2], points: &[(Vec3, Vec3)]) -> Vec<[f32; 2]> {
    let module = helio_core::shader::module_with(
        &gpu.device,
        "read probes",
        READER,
        &[GI_COMMON_SNIPPET, GI_SAMPLE_SNIPPET],
    );
    let rows: Vec<[f32; 8]> = points
        .iter()
        .map(|(p, n)| [p.x, p.y, p.z, 0.0, n.x, n.y, n.z, 0.0])
        .collect();
    let rows = storage(gpu, bytemuck::cast_slice(&rows));
    let out = storage(gpu, &vec![0; points.len() * 16]);
    dispatch(
        gpu,
        &pipeline(gpu, &module, "read_probes"),
        &[frame, probes, &rows, &out],
        (points.len() as u32).div_ceil(64),
    );
    let words = read(&gpu.device, &gpu.queue, &out);
    bytemuck::cast_slice::<u32, [f32; 4]>(&words)
        .iter()
        .map(|row| [row[0], row[3]])
        .collect()
}

/// Points every 7 cm on the faces of the box from `lo` to `hi`, 5 cm off its
/// edges, with normals to the `side` (1 out of it, -1 into it).
fn faces(lo: DVec3, hi: DVec3, side: f32) -> Vec<(Vec3, Vec3)> {
    const EDGE: f64 = 0.05;
    const STEP: f64 = 0.07;
    let mut points = Vec::new();
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let steps = |k: usize| ((hi[k] - lo[k] - 2.0 * EDGE) / STEP) as usize;
        for (at, out) in [(lo[axis], -1.0), (hi[axis], 1.0)] {
            let mut n = Vec3::ZERO;
            n[axis] = out * side;
            for i in 0..=steps(u) {
                for j in 0..=steps(v) {
                    let mut p = DVec3::ZERO;
                    p[axis] = at;
                    p[u] = lo[u] + EDGE + STEP * i as f64;
                    p[v] = lo[v] + EDGE + STEP * j as f64;
                    points.push((p.as_vec3(), n));
                }
            }
        }
    }
    points
}

/// Closed rooms of thin walls in a world of radiance 1: no light gets in, so
/// a point of their insides takes none, though the walls are thinner than the
/// probes stand apart and some of the probes around the point stand outside,
/// in the light. The outsides, which see half of that world, keep all of
/// theirs.
#[test]
fn a_thin_wall_keeps_the_light_outside() {
    let Some(gpu) = gpu() else { return };
    let eye = DVec3::new(1000.0, 2.0, -500.0);
    // Each at a place of its own in the probes' grid: walls between two rows
    // of probes in one, just past a row in another.
    let rooms: Vec<Room> = [
        (0.05, DVec3::new(-3.11, -1.37, -3.83)),
        (0.05, DVec3::new(1.02, -1.24, -3.70)),
        (0.12, DVec3::new(-3.30, -1.06, 0.79)),
        (0.25, DVec3::new(0.93, -0.95, 0.88)),
    ]
    .into_iter()
    .map(|(thick, lo)| Room {
        lo: eye + lo,
        hi: eye + lo + DVec3::new(2.12, 1.93, 2.27),
        thick,
        door: None,
    })
    .collect();
    let probes = integrated(gpu, eye, &rooms);
    let mut found = Vec::new();
    for room in &rooms {
        let (lo, hi, thick) = (room.lo - eye, room.hi - eye, room.thick);
        let inside: Vec<f32> = light(gpu, &probes, &faces(lo, hi, -1.0))
            .iter()
            .map(|[light, held]| light * held)
            .collect();
        let outside = light(gpu, &probes, &faces(lo - thick, hi + thick, 1.0));
        let mean = |rows: &[f32]| rows.iter().sum::<f32>() / rows.len() as f32;
        let most = inside.iter().copied().fold(0.0, f32::max);
        let out = mean(&outside.iter().map(|[l, _]| *l).collect::<Vec<_>>());
        let held = mean(&outside.iter().map(|[_, h]| *h).collect::<Vec<_>>());
        let lit = inside.iter().filter(|l| **l > 0.02).count() as f32 / inside.len() as f32;
        println!(
            "walls of {thick} m: inside mean {:.4}, brightest {most:.3}, lit {lit:.4}; \
             outside mean {out:.3}, held {held:.3}",
            mean(&inside),
        );
        found.push((mean(&inside), lit, out, held));
    }
    // What a wall lets through falls as it thickens. The thinnest leak beside
    // the rooms' edges alone, where a probe past the next wall sees round it.
    let most = [(0.012, 0.1), (0.012, 0.1), (0.002, 0.01), (0.0002, 0.001)];
    for ((mean, lit, out, held), (light, share)) in found.into_iter().zip(most) {
        assert!(mean < light, "light inside: {mean}");
        assert!(lit < share, "the insides lit: {lit}");
        assert!((out - 1.0).abs() < 0.08, "the outsides: {out}");
        assert!(held > 0.99, "the outsides, held: {held}");
    }
}

/// How much of the light that `n` faces at `p` comes through `room`'s doorway:
/// the share of directions, each by its cosine, that no wall stops.
fn through_the_door(room: &Room, p: DVec3, n: DVec3) -> f32 {
    const STEPS: u32 = 48;
    let (u, v) = n.any_orthonormal_pair();
    let seen = (0..STEPS * STEPS).filter(|k| {
        // Even steps of the disc under the hemisphere: each is a cosine's worth.
        let r = ((f64::from(k / STEPS) + 0.5) / f64::from(STEPS)).sqrt();
        let (sin, cos) =
            ((f64::from(k % STEPS) + 0.5) / f64::from(STEPS) * std::f64::consts::TAU).sin_cos();
        let d = (u * cos + v * sin) * r + n * (1.0 - r * r).sqrt();
        meets(std::slice::from_ref(room), p + n * 1e-4, d).1 == ONE
    });
    seen.count() as f32 / (STEPS * STEPS) as f32
}

/// A cave under metres of rock is dark: the probes around it stand in the rock,
/// and those of the bright world above say nothing of it.
#[test]
fn a_cave_under_the_ground_is_dark() {
    let Some(gpu) = gpu() else { return };
    let eye = DVec3::new(1000.0, 2.0, -500.0);
    let lo = eye + DVec3::new(-1.63, -0.87, -1.41);
    let cave = Room {
        lo,
        hi: lo + DVec3::new(3.31, 1.77, 2.93),
        thick: 3.0,
        door: None,
    };
    let probes = integrated(gpu, eye, std::slice::from_ref(&cave));
    let inside = light(gpu, &probes, &faces(cave.lo - eye, cave.hi - eye, -1.0));
    let most = inside.iter().map(|[l, held]| l * held).fold(0.0, f32::max);
    println!("the cave's brightest point: {most:.5}");
    assert!(most < 1e-3, "light in a closed cave: {most}");
}

/// Two rooms wall to wall, the first with a doorway to the bright world, the
/// second closed: the first is lit where its surfaces see the doorway and by as
/// much as they see of it, and the second, a thin wall from that light, is
/// dark.
#[test]
fn a_doorway_lights_its_room_and_not_the_next() {
    let Some(gpu) = gpu() else { return };
    let eye = DVec3::new(1000.0, 2.0, -500.0);
    let size = DVec3::new(2.72, 2.13, 2.91);
    const THICK: f64 = 0.12;
    let lo = eye + DVec3::new(-2.83, -1.09, -1.52);
    let open = Room {
        lo,
        hi: lo + size,
        thick: THICK,
        door: Some((
            lo + DVec3::new(0.71, 0.0, size.z - 0.01),
            lo + DVec3::new(1.93, 1.94, size.z + THICK + 0.01),
        )),
    };
    // One wall for both.
    let beside = lo + DVec3::X * (size.x + THICK);
    let closed = Room {
        lo: beside,
        hi: beside + size,
        thick: THICK,
        door: None,
    };
    let rooms = [open, closed];
    let probes = integrated(gpu, eye, &rooms);
    let [open, closed] = &rooms;
    let given = |at: &[(Vec3, Vec3)]| -> Vec<f32> {
        let lit = light(gpu, &probes, at);
        lit.iter().map(|[l, held]| l * held).collect()
    };
    let at = faces(open.lo - eye, open.hi - eye, -1.0);
    let truth: Vec<f32> = at
        .iter()
        .map(|(p, n)| through_the_door(open, eye + p.as_dvec3(), n.as_dvec3()))
        .collect();
    let got = given(&at);
    let mean = |rows: &mut dyn Iterator<Item = f32>| {
        let (sum, count) = rows.fold((0.0, 0u32), |(s, c), v| (s + v, c + 1));
        sum / count.max(1) as f32
    };
    let pairs = || got.iter().copied().zip(truth.iter().copied());
    let all = [
        mean(&mut got.iter().copied()),
        mean(&mut truth.iter().copied()),
    ];
    let bright = [
        mean(&mut pairs().filter(|p| p.1 > 0.1).map(|p| p.0)),
        mean(&mut pairs().filter(|p| p.1 > 0.1).map(|p| p.1)),
    ];
    let blind = mean(&mut pairs().filter(|p| p.1 == 0.0).map(|p| p.0));
    let next = given(&faces(closed.lo - eye, closed.hi - eye, -1.0));
    let (next_mean, next_most) = (
        mean(&mut next.iter().copied()),
        next.iter().copied().fold(0.0, f32::max),
    );
    println!(
        "the open room {:.4} of {:.4}, where it sees much of the door {:.4} of {:.4}, where it \
         sees none {blind:.4}; the next room {next_mean:.4}, brightest {next_most:.4}",
        all[0], all[1], bright[0], bright[1]
    );
    // The probes stand half a metre apart, so the edge of the door's light is
    // softer than it is.
    assert!((all[0] / all[1] - 1.0).abs() < 0.35, "in all {all:?}");
    assert!((bright[0] / bright[1] - 1.0).abs() < 0.25, "{bright:?}");
    assert!(blind < 0.015, "out of the door's sight: {blind}");
    assert!(next_mean < 0.002, "through the wall: {next_mean}");
}
