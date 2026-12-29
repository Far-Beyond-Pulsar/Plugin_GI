//! The GI feature's public contract.
//!
//! What a reader of the probes needs: the clipmap's layout ([`Clipmap`],
//! [`eye`]), the graph keys of the probes and the irradiance the GI passes
//! publish, and the WGSL that reads them (`gi_common`, `gi_sample`). Holds no
//! state; a feature that reads GI's irradiance depends on this crate, never on
//! `helio-pass-gi`.
//!
//! GI traces its rays through the frame's ray streams
//! (`helio_frame_api::rays::stream`): no kind traces for GI by name, so this
//! crate holds no tracer interface.

use bytemuck::{Pod, Zeroable};
use glam::{DVec3, I64Vec3, Vec3};
use helio_core::graph::ports::{Buffer, Contract, Layout};
use helio_core::PrepareContext;

/// Levels of the clipmap, each twice as far apart as the one inside it.
pub const LEVELS: usize = 6;
/// Probes along a level's side.
pub const SIDE: i64 = 24;
pub const LEVEL_PROBES: u32 = (SIDE * SIDE * SIDE) as u32;
pub const PROBES: u32 = LEVEL_PROBES * LEVELS as u32;
/// The finest level's probe spacing by default (metres): rooms, pillars and
/// furniture a few metres apart, a clipmap reaching 192 m around the eye.
/// Hosts over open ground set a coarser one (1 m: 384 m) through
/// `GiSettings::probe_spacing`.
pub const DEFAULT_FINEST_SPACING: f64 = 0.5;
/// Rays a probe update traces.
pub const RAYS: u32 = 64;
/// Frames a second the budgets of a frame are given for ([`LEVEL_UPDATES`],
/// the radiance cache's rays): what they give is a rate, so the light settles
/// in the same time at any faster rate, for the same rays a second.
pub const BUDGET_RATE: f32 = 60.0;

/// How much of a frame's budget a frame `delta_time` seconds after the last
/// one has: its share of a [`BUDGET_RATE`]th of a second, never more than the
/// whole (a slower frame does not get slower still by catching up). A host
/// that tells no time (0) has the whole.
pub fn frame_pace(delta_time: f32) -> f32 {
    let share = delta_time * BUDGET_RATE;
    if share > 0.0 {
        share.min(1.0)
    } else {
        1.0
    }
}

/// Probes whose turn to update comes in a frame of [`BUDGET_RATE`], by level:
/// the two finest every 20 frames or so, the coarser (the far surroundings, slow to change,
/// their rays the longest walks) half as often. Of those, the probes no
/// surface is near sleep through most of their turns (`gi_select`).
pub const LEVEL_UPDATES: [usize; LEVELS] = [680, 680, 340, 340, 340, 340];
pub const MAX_UPDATES: u32 = {
    let mut sum = 0;
    let mut level = 0;
    while level < LEVELS {
        sum += LEVEL_UPDATES[level];
        level += 1;
    }
    sum as u32
};
pub const MAX_RAYS: u32 = MAX_UPDATES * RAYS;
/// Words of a probe's record (`gi_common.wgsl`).
pub const PROBE_WORDS: u32 = 77;
/// The first word of a probe's glow (its harmonics of what light samples
/// draw) and of its nearness moments in that record.
pub const GLOW_WORD: u32 = 7;
pub const MOMENTS_WORD: u32 = 13;

/// Graph keys of what the passes publish: the frame's [`GpuFrame`] and the
/// probes' records (what `gi_sample` reads).
pub const GI_FRAME: Contract<Buffer> = Contract::buffer(
    "gi_frame",
    Layout {
        id: "helio.gi_frame",
        stride: FRAME_BYTES,
    },
);
pub const GI_PROBES: Contract<Buffer> = Contract::buffer(
    "gi_probes",
    Layout {
        id: "helio.gi_probe",
        stride: PROBE_WORDS as u64 * 4,
    },
);
/// The probes' irradiance at each pixel: the frame's indirect diffuse.
pub const GI_IRRADIANCE: Contract<Buffer> = helio_frame_api::lighting::INDIRECT_DIFFUSE;
/// Debug mode of the probes' view (`GiResolvePass`; deferred lighting shows
/// it as it shows `gi_irradiance`).
pub const GI_PROBES_VIEW: u32 = 36;
/// Debug mode of the radiance cache's view (`GiResolvePass`: the cell a
/// pixel-wide ray's read finds at each pixel's surface; deferred lighting
/// shows it as it shows `gi_irradiance`).
pub const RADIANCE_CACHE_VIEW: u32 = 39;
/// Debug mode of the near field's view (`GiResolvePass` with the pixels'
/// gather: what a pixel's gathered irradiance is multiplied by, the
/// occlusion within a block's footprint; deferred lighting shows it as it
/// shows `gi_irradiance`).
pub const GI_NEAR_FIELD_VIEW: u32 = 37;

/// The probes' shared WGSL (`gi_common.wgsl`: the clipmap, a probe's record,
/// its rays' directions): a reader opts in with `//!use gi_common`.
pub const GI_COMMON_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use gi_common", "shaders/gi_common.wgsl");
/// Irradiance from the probes at a point (`gi_sample.wgsl`, with
/// `gi_common`): `//!use gi_sample`.
pub const GI_SAMPLE_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use gi_sample", "shaders/gi_sample.wgsl");

/// The eye's world position this frame: the frame's origin and the
/// camera's position in it.
pub fn eye(ctx: &PrepareContext) -> DVec3 {
    ctx.world_origin + Vec3::from_slice(&ctx.camera_data.position_near[..3]).as_dvec3()
}

/// Where each level's probes are: the world coordinates (in its spacings)
/// of its logical probe 0, and the finest level's spacing. Probes sit at
/// whole multiples of their spacing and are stored toroidally (storage
/// coordinates are world coordinates modulo [`SIDE`]), so a probe keeps its
/// storage while it stays in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clipmap {
    pub first: [I64Vec3; LEVELS],
    pub finest: f64,
}

impl Clipmap {
    /// The clipmap around world point `eye` with the finest level's probes
    /// `finest` apart: each level's grid with the eye between its middle
    /// probes.
    pub fn around(eye: DVec3, finest: f64) -> Self {
        let mut first = [I64Vec3::ZERO; LEVELS];
        for (level, first) in first.iter_mut().enumerate() {
            let cell = (eye / (finest * f64::from(1u32 << level))).floor();
            *first = I64Vec3::new(cell.x as i64, cell.y as i64, cell.z as i64) - (SIDE / 2 - 1);
        }
        Self { first, finest }
    }

    /// The probe spacing of `level`.
    pub fn spacing(&self, level: usize) -> f64 {
        self.finest * f64::from(1u32 << level)
    }

    /// The storage index of world probe `world` (in spacings) of `level`.
    pub fn index(level: usize, world: I64Vec3) -> u32 {
        let s = world.rem_euclid(I64Vec3::splat(SIDE));
        level as u32 * LEVEL_PROBES + (s.x + SIDE * (s.y + SIDE * s.z)) as u32
    }

    /// Probe `index`'s level and world coordinates (in its spacings).
    pub fn probe(&self, index: u32) -> (usize, I64Vec3) {
        let level = (index / LEVEL_PROBES) as usize;
        let at = i64::from(index % LEVEL_PROBES);
        let s = I64Vec3::new(at % SIDE, (at / SIDE) % SIDE, at / (SIDE * SIDE));
        let logical = (s - self.first[level]).rem_euclid(I64Vec3::splat(SIDE));
        (level, self.first[level] + logical)
    }

    /// Probe `index`'s world position.
    pub fn position(&self, index: u32) -> DVec3 {
        let (level, world) = self.probe(index);
        world.as_dvec3() * self.spacing(level)
    }

    /// Whether world probe `world` of `level` is in the clipmap.
    pub fn holds(&self, level: usize, world: I64Vec3) -> bool {
        let d = world - self.first[level];
        d.cmpge(I64Vec3::ZERO).all() && d.cmplt(I64Vec3::splat(SIDE)).all()
    }

    /// The storage indices of the probes in this clipmap that were not in
    /// `before` (all of them without one).
    pub fn entered(&self, before: Option<&Clipmap>) -> Vec<u32> {
        let mut out = Vec::new();
        self.entered_into(before, &mut out);
        out
    }

    /// [`Self::entered`] into `out` (cleared first), so a caller each frame
    /// reuses its list.
    pub fn entered_into(&self, before: Option<&Clipmap>, out: &mut Vec<u32>) {
        out.clear();
        for level in 0..LEVELS {
            if before
                .is_some_and(|b| b.first[level] == self.first[level] && b.finest == self.finest)
            {
                continue;
            }
            for z in 0..SIDE {
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        let world = self.first[level] + I64Vec3::new(x, y, z);
                        if !before.is_some_and(|b| b.finest == self.finest && b.holds(level, world))
                        {
                            out.push(Self::index(level, world));
                        }
                    }
                }
            }
        }
    }

    /// The frame's levels for the GPU, relative to world point `eye`.
    pub fn levels(&self, eye: DVec3) -> [GpuLevel; LEVELS] {
        std::array::from_fn(|level| {
            let s = self.spacing(level);
            let origin = (self.first[level].as_dvec3() * s - eye).as_vec3();
            let base = self.first[level].rem_euclid(I64Vec3::splat(SIDE));
            GpuLevel {
                origin: [origin.x, origin.y, origin.z, s as f32],
                base: [base.x as u32, base.y as u32, base.z as u32, 0],
            }
        })
    }
}

/// `GiLevel` (`gi_common.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuLevel {
    pub origin: [f32; 4],
    pub base: [u32; 4],
}

/// `GiFrame` (`gi_common.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuFrame {
    pub levels: [GpuLevel; LEVELS],
    pub sky: [f32; 4],
    pub ground: [f32; 4],
    /// This frame's ray rotation (a unit quaternion).
    pub rotation: [f32; 4],
    /// Probes whose turn it is this frame (those awake update), probes
    /// reset this frame.
    pub turns: u32,
    pub reset: u32,
    /// 1 where the view's pixels sample the lights the probes' rays meet
    /// (`light_samples::PixelsSampled`): their direct light holds those.
    pub pixels_sampled: u32,
    /// How much of a frame's budget this frame has ([`frame_pace`]).
    pub pace: f32,
}

pub const FRAME_BYTES: u64 = std::mem::size_of::<GpuFrame>() as u64;
const _: () = assert!(FRAME_BYTES == 256);
