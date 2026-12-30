//! The light GI's probes give the air (`GiAirPass`, `helio_frame_api::air_light`):
//! each cell of the view's volume against what reaches it from all sides.

mod common;

use common::{gpu, half2, Gpu, Harness, Setup, Shape};
use glam::{DVec3, Mat4, Vec3};
use helio_core::GpuCameraUniforms;
use helio_frame_api::air_light::{self, SIZE};

/// The volume's nearest depth (`MEDIA_NEAR`).
const NEAR: f32 = 0.5;

/// One cell: its centre from the camera, its light and how much GI holds it.
struct Cell {
    from_camera: Vec3,
    light: Vec3,
    held: f32,
}

/// The volume `h`'s probes give a camera at its eye looking along -Z.
fn cells(h: &Harness) -> Vec<Cell> {
    cells_from(h.gpu, h.setup.eye, h.buffers())
}

/// The same from the GI frame and probes in `buffers`, for a camera at `eye`.
fn cells_from(gpu: &Gpu, eye: Vec3, [frame, probes]: [wgpu::Buffer; 2]) -> Vec<Cell> {
    let (device, queue) = (&gpu.device, &gpu.queue);
    let (tan_x, tan_y) = (16.0 / 9.0 * 0.5, 0.5);
    let view_proj = helio_core::depth::perspective(2.0 * f32::atan(tan_y), tan_x / tan_y, 0.1)
        * Mat4::from_translation(-eye);
    let camera = GpuCameraUniforms {
        view_proj: view_proj.to_cols_array(),
        inv_view_proj: view_proj.inverse().to_cols_array(),
        position_near: [eye.x, eye.y, eye.z, 0.1],
        forward_far: [0.0, 0.0, -1.0, 1e4],
        ..bytemuck::Zeroable::zeroed()
    };
    use wgpu::util::DeviceExt;
    let camera = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("air camera"),
        contents: bytemuck::bytes_of(&camera),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let extent = wgpu::Extent3d {
        width: SIZE[0],
        height: SIZE[1],
        depth_or_array_layers: SIZE[2],
    };
    let volume = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("air"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: air_light::FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let row = (SIZE[0] * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let bytes = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("air bytes"),
        size: u64::from(row * SIZE[1] * SIZE[2]),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut pass = helio_pass_gi::GiAirPass::new(device, Default::default());
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.record(
        device,
        &mut helio_core::CommandRecorder::from_encoder(&mut encoder),
        [&frame, &probes, &camera],
        &volume.create_view(&Default::default()),
    );
    encoder.copy_texture_to_buffer(
        volume.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &bytes,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(SIZE[1]),
            },
        },
        extent,
    );
    queue.submit([encoder.finish()]);
    let words = common::read(device, queue, &bytes);
    let mut cells = Vec::new();
    for z in 0..SIZE[2] {
        let depth = NEAR * (air_light::FAR / NEAR).powf((z as f32 + 0.5) / SIZE[2] as f32);
        for y in 0..SIZE[1] {
            for x in 0..SIZE[0] {
                let across = (x as f32 + 0.5) / SIZE[0] as f32 * 2.0 - 1.0;
                let up = 1.0 - (y as f32 + 0.5) / SIZE[1] as f32 * 2.0;
                let at = (((z * SIZE[1] + y) * row) / 4 + x * 2) as usize;
                let ([r, g], [b, held]) = (half2(words[at]), half2(words[at + 1]));
                cells.push(Cell {
                    from_camera: Vec3::new(across * tan_x, up * tan_y, -1.0) * depth,
                    light: Vec3::new(r, g, b),
                    held,
                });
            }
        }
    }
    cells
}

/// Frames until every probe took its turn (`MAX_UPDATES` a frame, the
/// coarser levels' at half the finest's rate).
const EVERY_PROBE: usize = 48;

/// Probes as a dark cave leaves them, with its floor at height 4 and its roof
/// at 7 under a bright world: in the rock and on its faces they are dropped.
/// The finer levels have a row of probes on the floor, so a cell just under it
/// has no live probe around it there, and the coarser ones reach past the
/// roof. The cell is filtered with the air over the floor, so it is dark too.
#[test]
fn the_air_under_a_cave_s_floor_is_as_dark_as_the_cave() {
    const FLOOR: f64 = 4.0;
    const ROOF: f64 = 7.0;
    let Some(gpu) = gpu() else { return };
    let eye = DVec3::new(0.3, FLOOR + 1.7, 0.2);
    let clipmap = helio_gi_api::Clipmap::around(eye, helio_gi_api::DEFAULT_FINEST_SPACING);
    let frame = helio_gi_api::GpuFrame {
        levels: clipmap.levels(eye),
        ..bytemuck::Zeroable::zeroed()
    };
    let words = helio_gi_api::PROBE_WORDS as usize;
    let mut probes = vec![0u32; helio_gi_api::PROBES as usize * words];
    // Half floats: the first harmonic of a radiance of 1 from every side
    // (1 / 0.282095), and hits a tenth of a spacing away (10, and its square).
    const ONE: u32 = 0x4317;
    const NEAR_HITS: u32 = 0x4900 | 0x5640 << 16;
    for (index, probe) in probes.chunks_exact_mut(words).enumerate() {
        let height = clipmap.position(index as u32).y;
        let outside = height > ROOF + 0.5;
        if !outside && (height <= FLOOR || height >= ROOF) {
            continue;
        }
        if outside {
            (probe[0], probe[1]) = (ONE | ONE << 16, ONE);
        }
        // Active, and updated once. The probes over the roof see none of the
        // cave (their rays end at once), the cave's meet nothing near.
        probe[6] = 1 | 1 << 8;
        if outside {
            probe[helio_gi_api::MOMENTS_WORD as usize..].fill(NEAR_HITS);
        }
    }
    use wgpu::util::DeviceExt;
    let buffer = |contents: &[u8], usage| {
        let desc = wgpu::util::BufferInitDescriptor {
            label: Some("cave probes"),
            contents,
            usage,
        };
        gpu.device.create_buffer_init(&desc)
    };
    let buffers = [
        buffer(bytemuck::bytes_of(&frame), wgpu::BufferUsages::UNIFORM),
        buffer(bytemuck::cast_slice(&probes), wgpu::BufferUsages::STORAGE),
    ];
    let mut under = 0;
    // As far as the levels go whose probes stand closer than the roof.
    const NEAR_CELLS: f32 = 15.0;
    for cell in cells_from(gpu, Vec3::ZERO, buffers) {
        let from_floor = 1.7 + cell.from_camera.y;
        let far = cell.from_camera.abs().max_element() > NEAR_CELLS;
        if far || !(-2.0..0.0).contains(&from_floor) {
            continue;
        }
        assert!(cell.held > 0.95, "{}: held {}", cell.from_camera, cell.held);
        assert!(
            cell.light.max_element() < 0.01,
            "{}, {from_floor} m from the floor: {}",
            cell.from_camera,
            cell.light
        );
        under += 1;
    }
    assert!(under > 100, "{under} cells under the floor");
}

/// Under a sky of radiance 1 over black ground the air is lit from half of
/// the directions: a mean radiance of 0.5 at any height, and the cells in the
/// ground take it too (no fog lies there, but the air above is filtered with
/// them). Past the clipmap GI holds nothing.
#[test]
fn the_air_over_the_ground_takes_half_the_sky() {
    let Some(gpu) = gpu() else { return };
    let setup = Setup {
        sky: 1.0,
        ..Default::default()
    };
    let mut h = Harness::new(gpu, setup, vec![Shape::ground(0.0, 0.0)]);
    h.frames(EVERY_PROBE);
    let eye_height = h.setup.world_eye().y as f32;
    let (mut above, mut under, mut beyond) = (0, 0, 0);
    for cell in cells(&h) {
        let height = eye_height + cell.from_camera.y;
        let at = cell.from_camera;
        if at.abs().max_element() > 200.0 {
            assert!(cell.held < 1e-3, "{at}: held {}", cell.held);
            beyond += 1;
        } else if at.abs().max_element() < 150.0 && height > -8.0 {
            assert!(cell.held > 0.95, "{at}: held {}", cell.held);
            assert!(
                (cell.light - Vec3::splat(0.5)).abs().max_element() < 0.04,
                "{at}, {height} m up: {}",
                cell.light
            );
            if height > 0.0 {
                above += 1;
            } else {
                under += 1;
            }
        }
    }
    assert!(
        above > 5000 && under > 500 && beyond > 1000,
        "{above} above, {under} under, {beyond} beyond"
    );
}

/// A closed dark room under a bright sky: the air in it is dark, but for what
/// the probes past its walls (of no thickness here) leak within a spacing of
/// them.
#[test]
fn a_dark_room_s_air_takes_no_sky() {
    let Some(gpu) = gpu() else { return };
    const SKY: f32 = 5.0;
    // The eye metres off the frame's origin: the probes are read from the eye.
    let setup = Setup {
        sky: SKY,
        eye: Vec3::new(9.0, -4.0, 7.0),
        ..Default::default()
    };
    let eye = setup.world_eye();
    let half = DVec3::new(6.0, 3.0, 6.0);
    let mut h = Harness::new(gpu, setup, vec![Shape::room(eye - half, eye + half, 0.0)]);
    h.frames(EVERY_PROBE);
    let (mut inside, mut by_walls) = (0, Vec::new());
    for cell in cells(&h) {
        let from_walls = (half.as_vec3() - cell.from_camera.abs()).min_element();
        if from_walls <= 0.0 {
            continue;
        }
        assert!(cell.held > 0.95, "{}: held {}", cell.from_camera, cell.held);
        let light = cell.light.max_element();
        if from_walls > 1.0 {
            assert!(light < 0.001 * SKY, "{}: {light}", cell.from_camera);
            inside += 1;
        } else {
            by_walls.push(light);
        }
    }
    let mean = by_walls.iter().sum::<f32>() / by_walls.len() as f32;
    let most = by_walls.iter().copied().fold(0.0, f32::max);
    println!(
        "{inside} cells dark, {} by the walls: mean {mean}, most {most}",
        by_walls.len()
    );
    // Measured: a mean of 0.1% of the sky, at most 8% of it in one cell.
    assert!(
        inside > 5000 && mean < 0.005 * SKY && most < 0.1 * SKY,
        "{inside} inside; by the walls {mean}, {most}"
    );
}
