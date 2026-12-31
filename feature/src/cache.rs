//! GI's radiance cache (`gi_cache.wgsl`, README.md "The radiance cache"):
//! the publisher of the frame's `helio_frame_api::rays::radiance_cache`, and
//! the one place a surface is lit for indirect light.
//!
//! [`RadianceCache`], at the start of GI's update after the probes' rays,
//! walks the cells in use (a list on the GPU: the cells the last frame kept,
//! then the new cells the readers' marks queued; never the hash's slots):
//! evicts the cells no reader marked lately, lists the cells to light this
//! frame by need ([`CacheConfig::cells`] at most) and writes
//! [`RAYS_PER_CELL`] rays a lit cell into GI's stream after the probes'
//! rays, cosine distributed about the cell's normal from its point. GI's
//! light and shadow passes then light those rays' hits (a light sample and
//! a shadow ray each, the sky on a miss, apart what the hit reflects of the
//! cache's own light) and the cell's own direct light (a light sample and a
//! shadow ray a ray), and [`RadianceCacheFold`] folds each cell's rays into
//! it. What a lamp lights close by, its own glass first, a cell's rays find a few
//! times in thousands: [`LAMP_RAYS`] rays a frame leave from the lamps for the
//! cells, after the cells' own (`gi_lamps.wgsl`, README.md "What a lamp lights
//! close by"), and a cell adds what one of them brings it.
//!
//! The constants, and where each comes from:
//!
//! - [`RAYS_PER_CELL`] (4): a cell's update is a stratified set of the
//!   hemisphere (two low rays in two opposite ways of its surface that turn
//!   each update, two high in an azimuth half each), the fewest strata whose
//!   mean a change test can judge and that explore every way of its surface
//!   once in four updates.
//! - A cell's parts: direct (its light samples), indirect (what its rays'
//!   hits send as the rays meet them: emission, the light samples' light
//!   off the hits, the sky) and bounced (what the hits reflect of the
//!   cache's own light, the later bounces; of the probes' where the cache
//!   has none for a hit). The direct and indirect parts
//!   are stationary in a static scene; each is the plain mean of its
//!   updates since it last restarted (weights that depend on the samples
//!   bias a mean: a first version, restarting at the bright update that
//!   tripped its test, doubled the cathedral's indirect light), of the last
//!   [`HISTORY_MAX`] at most. Its cell traces at once until the part holds as
//!   many updates as bring its relative standard error to [`ERROR`] (3%:
//!   `(1.2533 * mad / mean / ERROR)^2`, the mean absolute deviation the
//!   change test measures), between [`HISTORY_MIN`] (16, twice what the
//!   change test needs before it judges) and [`HISTORY_MAX`] (64, twice
//!   the first version's 32: a noisier part's error stays above the target,
//!   and the work a cell takes to settle, which a moving view's new cells
//!   multiply, stays a few dozen updates), and at its refreshes from there.
//!   The deviation is of clamped luminance, so a part that meets a lamp's
//!   glass with one ray in thousands looks quiet: while its value held only
//!   the updates its test asked for, 17 of them, it was twice as noisy as
//!   with 64, and such a ray showed as a patch that faded over seconds. The
//!   bounced part follows the cells its hits read, which converge themselves: [`BOUNCED`] updates (16), so each bounce settles
//!   in a few dozen updates whatever the noise of the others. One history
//!   for both, as before, made each bounce wait on the last: the CPU
//!   radiosity box read 5-8% low once its histories filled.
//! - Need: never lit, a part restarting, the refresh (every
//!   [`refresh_period`] frames, a cell's turn spread by its slot, settled or
//!   not), then the cells still converging, the least share of their
//!   histories first, then, while their bounced light together still moves,
//!   the settled ones in turn (the drift, below); the budget is a cap.
//! - [`SPREAD`]: a cell's ray stands for its share of the hemisphere over
//!   twice the least history, `sqrt(2 pi / 128)`, so its hit reads the
//!   cache at the detail the cell's estimate resolves.
//! - The change test (direct and indirect parts; the bounced part restarts
//!   with the indirect) only decides that the part restarts at its next
//!   update, whose sample it has not seen:
//!   - a fast mean ([`FAST`] updates) and a slow one (the history's) of each
//!     update's luminance clamped from above at the fast mean plus [`CLAMP`]
//!     (3) mean absolute deviations (one bright update of a heavy tail
//!     cannot move it), apart by more than [`LAG`] deviations: the
//!     difference of the two means has a standard deviation of
//!     `sqrt(1/7 + b/(2-b) - 2c)` of an update's (`c` the two exponential
//!     means' covariance, `b = 1/64`), so 1.74 is 4 standard deviations, a
//!     false alarm once in 16,000 updates (a part fills its longest history
//!     unrestarted 996 times in 1000); and by [`FLOOR`] (1%) of the slow mean,
//!     for parts with no noise at all;
//!   - after [`DETECT`] updates (twice the fast mean's length);
//!   - or a middle mean ([`MIDDLE`] updates, the least history) and the slow
//!     one apart by [`LAG_MIDDLE`], the same 4 standard deviations. A part
//!     whose update deviates by more than half its mean (half its samples
//!     shadowed) cannot get 1.74 deviations from its slow mean even in the
//!     dark: it forgot a light at `1 - 1/64` an update of 21 frames, and a
//!     room kept an eighth of a lamp's bounced light ten seconds after it
//!     went out. The middle mean judges parts to 1.2 of their mean.
//!
//!   A light switched off restarts the parts it lit within a few updates
//!   (their luminance falls and is not clamped from below).
//! - Doubt ([`DOUBT`]): a part whose means are 2.5 of those 4 standard
//!   deviations apart takes its next update now, not at its refresh, until
//!   it restarts or its means meet again: the dozen updates a noisy part
//!   needs to be sure take a dozen frames, not 250. It decides when a cell
//!   is sampled, never what a sample weighs, so the means keep. In a scene
//!   that does not change either mean raises it one update in 80.
//! - Clear distances ([`CLEAR_GROWTH`]): each cell keeps, along 8 ways over
//!   its surface, how far its low rays (below 45 degrees) found nothing in
//!   the way; a way whose ray an update meets nothing nearer grows by
//!   `2^(1/2)`, and one no ray explored keeps its bound. A way is explored
//!   once in four updates, so an opened way's bound doubles in eight
//!   updates, as before, but it no longer grows between explorations (a
//!   bound three updates in four at 1.3 times its wall's distance let a 4 m
//!   cell's readers up to a metre past a thin wall read the lit side).
//! - [`EVICT_AGE`] (128 frames): well past the longest a marking reader
//!   leaves between two reads of a cell it keeps reading (the pixels'
//!   gather traces a block once in 16 frames at a sixteenth, its cells met
//!   by many blocks' rays; a probe of GI's coarser levels, the claimer where
//!   there is no gather, is updated every 41 frames), so no cell a reader
//!   still uses goes; past half the slots the least recently used go too, keeping
//!   buckets' room (a bucket of 16 at half load is full for 0.4% of keys),
//!   down to those read in the last two frames if the cells in use need it:
//!   a working set larger than the slots keeps its most read cells (claims,
//!   below), and no new key is turned away for good (a floor at 64 frames, past the probes' longest period, kept a full table full: on
//!   voxel_craft 45% of every reader's hits found no cell).
//! - Claims (`claims_plan`): a frame's marks claim at most the cells lit in a
//!   frame, and with the table at its load `min(load, budget) /`
//!   [`HISTORY_MIN`] of them (512 by default), which keeps a cell for the
//!   updates it needs to settle. Marks draw for it, so the cells hit most
//!   come first; no hit list is kept. Without the bound, 44,000 new cells a
//!   frame in a gorge full of leaves evicted as many, most before their first
//!   light, and 3 of 131,072 were settled. Cells no reader marked for
//!   [`STALE_AGE`] (32) frames, twice the longest a traced block waits for its
//!   next ray, count as room: a camera that turns finds some. A cell never lit
//!   is not evicted for the load.
//! - The eye angle ([`CacheConfig::eye_angle`], a setting in
//!   milliradians): a surface point's cell is about `a * d` wide at its
//!   distance `d` from the eye. A cell is a prefilter of the light a diffuse
//!   bounce gathers there, so it needs no finer than its readers resolve, and
//!   next to an occluder a read already goes finer
//!   (`RADIANCE_CACHE_DESCENT`). By default it is the slots' angle: cells at
//!   least `a * d` wide hold at most `4 pi / a^2` cells a level for surfaces
//!   all around the eye, over the levels half the slots, so `a = sqrt(4 pi
//!   LEVELS / (slots / 2))` (0.040 rad at the default 2^18 slots, a cell 52
//!   pixels wide at 1080p under a 45 degree field of view, 31 under 70). A
//!   coarser angle at the default slots moved the cathedral's error against
//!   its reference beyond the runs' noise (rendering.md, "The cache's
//!   resolution"), and a finer one than the slots hold churns them. What
//!   the cells in use outgrow, the least recently read give way to (eviction
//!   below).
//! - The refresh ([`refresh_period`] frames at least): a full refresh of
//!   the cells in use takes `cells / budget` frames, so its period is the
//!   longer of the two, from the last frame's cells in use (`cache_begin`).
//!   The budget is the cap.
//! - Budget and refresh are a rate, not a count a frame: they are given for
//!   a frame of [`helio_gi_api::BUDGET_RATE`] (60 Hz), and a faster frame has
//!   its share ([`helio_gi_api::frame_pace`]): fewer cells lit, its refresh
//!   as many frames longer, and the ages cells go at as many frames later (the
//!   probes that read them come round that much later). A cell settles, and a change of light is found,
//!   in the same time at 60 Hz and at 240, for the same rays a second.
//! - The drift ([`DRIFT`]): the bounced part of a cell waits for the cells
//!   its rays read, so in a closed room light settles over many histories: at
//!   one update in 21 frames a room of albedo 1/2 took a thousand frames to
//!   come within 1%, and no cell's own test can tell, a few percent being
//!   less than its noise. All of them together can. Each update of a full
//!   bounced history gives the fast mean less the slow one, as a share; both
//!   are means of the same updates, so in light that holds still the shares
//!   average to zero. While they do not, what new, restarting and converging
//!   cells leave of the budget refreshes the settled ones. A share still to settle `e` in a room that
//!   returns `a` of its light shows as `(1 - 1/4) e (1 - a)` of drift: at 0.5%
//!   the last 1.3% of a room of albedo 1/2 is left to the slow refresh.
//!   Noise: an update's deviation `s` moves a share by `0.27 s`, less than
//!   1 of the `1 / sqrt(cells)` a verdict asks for by a factor of four at
//!   `s = 1`. The slow mean a share is divided by holds the same updates as
//!   the fast one, which would bias it by `-0.02 s^2`; less [`DRIFT_NOISE`]
//!   of the difference it is uncorrelated with it (for exponential means of
//!   rates 1/4 and 1/16, variances 0.143 and 0.032, covariance 0.053:
//!   `(0.053 - 0.032) / (0.143 + 0.032 - 2 * 0.053)`).

use std::sync::Arc;

use helio_core::graph::ports::{Access, Buffer, Contract, Io, Port, PortDecl};
use helio_core::{PassContext, PassIo, PrepareContext, RenderPass, Result as HelioResult};
use helio_frame_api::rays::light_samples;
use helio_frame_api::rays::radiance_cache::{
    self, RadianceCacheEntry, RadianceCacheFrame, RadianceCacheSlot, ENTRIES, FRAME, LEVELS, SLOTS,
};
use helio_frame_api::rays::stream::{self, Stream};
use helio_frame_api::sampling::HASH_SNIPPET;

use crate::gather::{bind_tree, no_tree, optional_surfaces, LampPorts, LAMP_RAYS};
use crate::{
    buffer, compute, entry, pipeline_layout, storage, uniform, FRAME_BYTES, GI_ANSWERED,
    GI_COMMON_SNIPPET, GI_FRAME, GI_PENDING, GI_RAYS_SNIPPET, GI_TRACE, TRACE_BYTES,
};
use crate::{column, written};

/// Rays a lit cell traces a frame (module docs).
pub const RAYS_PER_CELL: u32 = 4;
/// Updates a part's history holds at least (module docs).
pub const HISTORY_MIN: u32 = 16;
/// Updates a part's history holds at most (module docs).
pub const HISTORY_MAX: u32 = 64;
/// The relative standard error a part's history brings its value to,
/// within those bounds (module docs).
pub const ERROR: f32 = 0.03;
/// Updates the bounced part's history holds (module docs).
pub const BOUNCED: u32 = 16;
// A part's updates fit their 8 bits.
const _: () = assert!(HISTORY_MAX <= 255 && BOUNCED <= HISTORY_MAX);
/// The spread of a cell's ray: `sqrt(2 pi / (RAYS_PER_CELL * 2 * HISTORY_MIN))`.
pub const SPREAD: f32 = 0.2216;
/// How much a cell's clear distance along a way grows an update its ray
/// that way meets nothing nearer: `2^(1 / 2)`, twice in the two
/// explorations eight updates give a way (module docs).
pub const CLEAR_GROWTH: f32 = std::f32::consts::SQRT_2;
/// Updates the change test's fast mean holds (module docs).
pub const FAST: u32 = 4;
/// The change test clamps an update's luminance at the fast mean plus this
/// many mean absolute deviations (module docs).
pub const CLAMP: f32 = 3.0;
/// The change test's fast and slow means this many deviations apart restart
/// the part at its next update (module docs).
pub const LAG: f32 = 1.74;
/// ... and at least this share of the slow mean apart.
pub const FLOOR: f32 = 0.01;
/// Updates the change test's middle mean holds (module docs).
pub const MIDDLE: u32 = HISTORY_MIN;
/// The change test's middle and slow means this many deviations apart restart
/// the part too (module docs).
pub const LAG_MIDDLE: f32 = 0.61;
/// The share of either distance at which a part's next update comes now
/// (module docs): 2.5 standard deviations of the 4.
pub const DOUBT: f32 = 0.625;
/// The mean drift of the cells' bounced parts over which their light still
/// moves (module docs).
pub const DRIFT: f32 = 0.005;
/// The share of a drift's difference taken from the slow mean it is divided
/// by, so that the two's noise is independent (module docs).
pub const DRIFT_NOISE: f32 = 0.29;
/// Updates of history before the change test runs.
pub const DETECT: u32 = 8;
/// Frames unused before a cell goes.
pub const EVICT_AGE: u32 = 128;
/// Past half the slots, the least recently read cells go down to this age
/// (frames since their last mark): never one marked this frame or the last.
pub const RECENT_AGE: u32 = 2;
/// Cells unused for this many frames are room for new ones (module docs).
pub const STALE_AGE: u32 = 32;
/// The default slots (log2) and ray budget (rays a frame).
pub const DEFAULT_SLOTS_LOG2: u32 = 18;
/// The eye angle that means the slots' own (module docs).
pub const DEFAULT_CELL_ANGLE: u32 = 0;
/// Rays a frame by default: at the load the eviction keeps (half the
/// default slots, 2^17 cells) every cell lit at least once in the time the
/// probes that read it take to come round (the finest levels' 21 frames,
/// [`probe_period`]): `2^17 * RAYS_PER_CELL / 21` = 24,966 rays, the power
/// of two above.
pub const DEFAULT_RAYS: u32 = 1 << 15;

/// Frames of [`helio_gi_api::BUDGET_RATE`] between two updates of a probe of
/// GI's finest levels.
pub fn probe_period() -> u32 {
    helio_gi_api::LEVEL_PROBES.div_ceil(helio_gi_api::LEVEL_UPDATES[0] as u32)
}

/// Frames of [`helio_gi_api::BUDGET_RATE`] between two updates of a settled
/// cell at least (module docs):
/// the finest probes' period, so a change of light no reader's frame shows
/// reaches the probes that read the cell within about one of their own
/// cycles; longer where the cells in use outnumber that many frames'
/// budget.
pub fn refresh_period() -> u32 {
    probe_period()
}

/// GI's graph keys of the cache's own buffers (between its passes).
const CACHE_LIFE: Contract<Buffer> = column("gi_cache_life", 4);
const CACHE_CELLS: Contract<Buffer> = column("gi_cache_cells", 4);
pub(crate) const CACHE_PLAN: Contract<Buffer> = column("gi_cache_plan", 4);
pub(crate) const CACHE_LIST: Contract<Buffer> = column("gi_cache_list", 4);
/// What GI's light pass leaves a cache ray for its cell's own direct light and
/// the lamps' side of its indirect.
pub(crate) const CELL_PENDING: Contract<Buffer> = column("gi_cell_pending", CELL_PENDING_BYTES);
/// `CachePending`'s bytes (`gi_rays.wgsl`).
pub(crate) const CELL_PENDING_BYTES: u64 = 36;
/// Words of `cache_plan`: the frame's own, then those kept across frames
/// (the drift, `PLAN_DRIFT` on).
const PLAN_WORDS: u64 = PLAN_FRAME_WORDS + 3;
const PLAN_FRAME_WORDS: u64 = 83;
/// Bytes of a `CacheLife`.
const LIFE_BYTES: u64 = 48;

/// The fewest slots of a cache.
const MIN_SLOTS: u32 = 1 << 12;

/// Bytes of the cells in use: the current half and its length, then two halves.
fn cells_bytes(slots: u32) -> u64 {
    (2 + 2 * u64::from(slots)) * 4
}

/// The cache's capacity and budget (`GiSettings`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheConfig {
    /// Slots of the hash (a power of two, at least 2^12).
    pub slots: u32,
    /// Rays a frame the cache spends lighting its cells (a multiple of 64).
    pub rays: u32,
    /// The eye angle, milliradians, or [`DEFAULT_CELL_ANGLE`] for the
    /// slots' own ([`Self::eye_angle`]).
    pub cell_angle: u32,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            slots: 1 << DEFAULT_SLOTS_LOG2,
            rays: DEFAULT_RAYS,
            cell_angle: DEFAULT_CELL_ANGLE,
        }
    }
}

impl CacheConfig {
    /// A cache of `2^slots_log2` slots (12 to 24) spending `rays` rays a
    /// frame (1024 up, rounded to 64), its cells `cell_angle` milliradians
    /// seen from the eye (5 to 500; [`DEFAULT_CELL_ANGLE`]: the slots' own).
    pub fn new(slots_log2: u32, rays: u32, cell_angle: u32) -> Self {
        Self {
            slots: 1 << slots_log2.clamp(MIN_SLOTS.ilog2(), 24),
            rays: rays.clamp(1024, 1 << 20).next_multiple_of(64),
            cell_angle: if cell_angle == DEFAULT_CELL_ANGLE {
                DEFAULT_CELL_ANGLE
            } else {
                cell_angle.clamp(5, 500)
            },
        }
    }

    /// Cells lit a frame at most.
    pub fn cells(&self) -> u32 {
        self.rays / RAYS_PER_CELL
    }

    /// The eye angle, radians (module docs).
    pub fn eye_angle(&self) -> f32 {
        if self.cell_angle == DEFAULT_CELL_ANGLE {
            return (4.0 * std::f32::consts::PI * LEVELS as f32 / (self.slots as f32 / 2.0)).sqrt();
        }
        self.cell_angle as f32 * 1e-3
    }

    /// This cache on a device of `limits`: with the most slots, up to its own, that
    /// each of the cache's buffers can be bound with.
    pub fn within(mut self, limits: &wgpu::Limits) -> Self {
        let most = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        while self.slots > MIN_SLOTS && self.largest_buffer() > most {
            self.slots /= 2;
        }
        self
    }

    /// Bytes of the largest buffer that grows with the slots.
    fn largest_buffer(&self) -> u64 {
        let slots = u64::from(self.slots);
        (radiance_cache::slot_rows(self.slots) * RadianceCacheSlot::BYTES)
            .max(slots * RadianceCacheEntry::BYTES)
            .max(slots * LIFE_BYTES)
            .max(cells_bytes(self.slots))
    }

    /// Bytes the cache holds: its slots and the new cells' queue, entries
    /// and lives, the cells in use (two halves), the cells lit.
    pub fn bytes(&self) -> u64 {
        radiance_cache::slot_rows(self.slots) * RadianceCacheSlot::BYTES
            + u64::from(self.slots) * (RadianceCacheEntry::BYTES + LIFE_BYTES + 8)
            + 8
            + u64::from(self.cells()) * 4
    }
}

/// The snippets `gi_cache.wgsl` is built with.
pub(crate) const SNIPPETS: [helio_core::shader::ShaderSnippet; 13] = [
    HASH_SNIPPET,
    stream::SNIPPET,
    stream::SURFACE_SNIPPET,
    radiance_cache::SNIPPET,
    helio_frame_api::history::SURFACE_STOPS_SNIPPET,
    helio_frame_api::gbuffer::SURFACE_SNIPPET,
    helio_frame_api::gbuffer::BSDF_SNIPPET,
    GI_COMMON_SNIPPET,
    GI_RAYS_SNIPPET,
    light_samples::SNIPPET,
    light_samples::RECORDS_SNIPPET,
    light_samples::TREE_SNIPPET,
    crate::GI_LAMPS_SNIPPET,
];

fn module(device: &wgpu::Device) -> wgpu::ShaderModule {
    helio_core::shader::module_with(
        device,
        "GI radiance cache",
        helio_core::include_wgsl!("../shaders/gi_cache.wgsl"),
        &SNIPPETS,
    )
}

/// The cache's constants for its pipelines: its cells a frame and its
/// statistics' slots.
fn constants(
    config: &CacheConfig,
    stats: &helio_core::FrameStats,
    rays: &Stream,
) -> Vec<(&'static str, f64)> {
    let mut constants = stats.slot_constants(&[
        ("CACHE_STAT_CELLS", "radiance_cache.cells"),
        ("CACHE_STAT_NEW", "radiance_cache.new"),
        ("CACHE_STAT_WANTED", "radiance_cache.wanted"),
        ("CACHE_STAT_EVICTED", "radiance_cache.evicted"),
        ("CACHE_STAT_LIT", "radiance_cache.lit"),
        ("CACHE_STAT_SETTLED", "radiance_cache.settled"),
        ("CACHE_STAT_RAYS", "rays.radiance_cache"),
        ("CACHE_STAT_STREAM", &format!("rays.{}", rays.name)),
    ]);
    constants.push(("CACHE_CELLS", f64::from(config.cells())));
    constants.push(("CACHE_REFRESH", f64::from(refresh_period())));
    constants
}

/// The cache across frames (kept over graph rebuilds of the same config).
struct State {
    config: CacheConfig,
    frame: wgpu::Buffer,
    slots: wgpu::Buffer,
    entries: wgpu::Buffer,
    life: wgpu::Buffer,
    plan: wgpu::Buffer,
    list: wgpu::Buffer,
    /// The cells in use: the current half and its length, then two halves.
    cells: wgpu::Buffer,
    /// The walks' and the rays' indirect dispatches.
    args: wgpu::Buffer,
}

impl State {
    fn new(device: &wgpu::Device, config: CacheConfig) -> Self {
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let slots = u64::from(config.slots);
        // Created zeroed: every slot empty.
        Self {
            config,
            frame: buffer(
                device,
                "radiance cache frame",
                RadianceCacheFrame::BYTES,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            ),
            slots: buffer(
                device,
                "radiance cache slots",
                radiance_cache::slot_rows(config.slots) * RadianceCacheSlot::BYTES,
                storage,
            ),
            entries: buffer(
                device,
                "radiance cache entries",
                slots * RadianceCacheEntry::BYTES,
                storage,
            ),
            life: buffer(device, "radiance cache lives", slots * LIFE_BYTES, storage),
            plan: buffer(device, "radiance cache plan", PLAN_WORDS * 4, storage),
            list: buffer(
                device,
                "radiance cache list",
                u64::from(config.cells()) * 4,
                storage,
            ),
            cells: buffer(
                device,
                "radiance cache cells",
                cells_bytes(config.slots),
                storage,
            ),
            args: buffer(
                device,
                "radiance cache dispatches",
                8 * 4,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            ),
        }
    }
}

/// The cache's eviction, its list of cells to light and their rays (module
/// docs): after the probes' rays, before the stream's tracers.
/// The pins of [`RadianceCache`].
#[derive(Clone, Copy)]
struct CachePorts {
    /// The stream it adds its rays to.
    header: Port<Buffer>,
    rays: Port<Buffer>,
    hits: Port<Buffer>,
    /// The update's frame ([`helio_gi_api::GpuFrame::pace`]).
    gi_frame: Port<Buffer>,
    frame: Port<Buffer>,
    slots: Port<Buffer>,
    entries: Port<Buffer>,
    life: Port<Buffer>,
    plan: Port<Buffer>,
    list: Port<Buffer>,
    cells: Port<Buffer>,
    trace: Port<Buffer>,
    tree: LampPorts,
}

pub struct RadianceCache {
    decls: Vec<PortDecl>,
    io: CachePorts,
    state: State,
    layout: wgpu::BindGroupLayout,
    /// The indirect dispatches' group (`cache_begin`, `cache_end`).
    args_layout: wgpu::BindGroupLayout,
    begin: helio_core::shader::DeferredCompute,
    scan: helio_core::shader::DeferredCompute,
    plan: helio_core::shader::DeferredCompute,
    select: helio_core::shader::DeferredCompute,
    end: helio_core::shader::DeferredCompute,
    generate: helio_core::shader::DeferredCompute,
    lamps: helio_core::shader::DeferredCompute,
    no_tree: wgpu::Buffer,
    stats: wgpu::Buffer,
    cache: helio_core::gpu_cache::GpuCache,
}

impl RadianceCache {
    pub(crate) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 16] {
        let [nodes, leaves, info] = LampPorts::entries();
        [
            nodes,
            leaves,
            info,
            uniform(17, TRACE_BYTES),
            uniform(0, RadianceCacheFrame::BYTES),
            storage(1, false),
            storage(2, false),
            storage(3, false),
            storage(4, false),
            storage(5, false),
            uniform(6, FRAME_BYTES),
            storage(7, false),
            storage(8, false),
            storage(9, false),
            storage(10, false),
            storage(11, false),
        ]
    }

    pub(crate) fn args_layout_entries() -> [wgpu::BindGroupLayoutEntry; 1] {
        [storage(0, false)]
    }

    /// The cache of `config`, its rays in GI's stream `rays`.
    pub fn new(
        device: &wgpu::Device,
        config: CacheConfig,
        stats: &helio_core::FrameStats,
        rays: Stream,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GI radiance cache"),
            entries: &Self::layout_entries(),
        });
        let args_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GI radiance cache dispatches"),
            entries: &Self::args_layout_entries(),
        });
        let module = module(device);
        let pipeline_layout = pipeline_layout(device, "GI radiance cache", &layout);
        let args_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("GI radiance cache dispatches"),
            bind_group_layouts: &[Some(&layout), Some(&args_layout)],
            immediate_size: 0,
        });
        let constants = constants(&config, stats, &rays);
        let pipeline = |entry: &str| compute(device, &module, &pipeline_layout, entry, &constants);
        let writer =
            |entry: &str| compute(device, &module, &args_pipeline_layout, entry, &constants);
        let kept = Access::StorageReadWrite;
        let mut io = Io::default();
        let ports = CachePorts {
            header: io.modify(rays.header, rays.header_contract(), kept),
            rays: io.modify(rays.rays, rays.rays_contract(), kept),
            hits: io.modify(rays.hits, rays.hits_contract(), kept),
            gi_frame: io.read("gi_frame", GI_FRAME),
            frame: io.publish("radiance_cache_frame", FRAME),
            slots: io.publish("radiance_cache_slots", SLOTS),
            entries: io.publish("radiance_cache_entries", ENTRIES),
            life: io.publish("gi_cache_life", CACHE_LIFE),
            plan: io.publish("gi_cache_plan", CACHE_PLAN),
            list: io.publish("gi_cache_list", CACHE_LIST),
            cells: io.publish("gi_cache_cells", CACHE_CELLS),
            trace: io.optional("gi_trace", GI_TRACE),
            tree: LampPorts::declare(&mut io),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            begin: writer("cache_begin"),
            scan: pipeline("cache_scan"),
            plan: pipeline("cache_plan_main"),
            select: pipeline("cache_select"),
            end: writer("cache_end"),
            generate: pipeline("cache_rays"),
            lamps: pipeline("cache_lamps"),
            no_tree: no_tree(device),
            args_layout,
            layout,
            state: State::new(device, config),
            stats: stats.buffer().clone(),
            cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }

    /// The cache's frame, slots and entries (the frame's contract), for a
    /// reader outside the graph.
    pub fn buffers(&self) -> [&wgpu::Buffer; 3] {
        [&self.state.frame, &self.state.slots, &self.state.entries]
    }
}

impl RenderPass for RadianceCache {
    fn name(&self) -> &'static str {
        "RadianceCache"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn inherit_persistent_state(&mut self, previous: &mut dyn RenderPass) -> bool {
        let Some(previous) = previous.as_any_mut().downcast_mut::<Self>() else {
            return false;
        };
        if previous.state.config != self.state.config {
            return false;
        }
        std::mem::swap(&mut self.state, &mut previous.state);
        true
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let s = &self.state;
        let eye = [0, 1, 2].map(|k| ctx.camera_data.position_near[k]);
        let frame = RadianceCacheFrame::new(
            ctx.world_origin.to_array(),
            eye,
            s.config.eye_angle(),
            s.config.slots,
            ctx.frame_num as u32,
        );
        helio_core::upload::write_buffer(ctx.queue, &s.frame, 0, bytemuck::bytes_of(&frame));
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let (Some(trace), Some(header), Some(rays), Some(hits), Some(gi_frame)) = (
            written(ctx, self.io.trace),
            written(ctx, self.io.header),
            written(ctx, self.io.rays),
            written(ctx, self.io.hits),
            written(ctx, self.io.gi_frame),
        ) else {
            return Ok(());
        };
        let s = &self.state;
        let tree = self.io.tree.read(ctx, &self.no_tree);
        let [nodes, leaves, info] = bind_tree(&tree);
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI radiance cache"),
                layout: &self.layout,
                entries: &[
                    entry(0, &s.frame),
                    entry(1, &s.slots),
                    entry(2, &s.entries),
                    entry(3, &s.life),
                    entry(4, &s.plan),
                    entry(5, &s.list),
                    entry(6, &gi_frame),
                    entry(7, &rays),
                    entry(8, &hits),
                    entry(9, &header),
                    entry(10, &self.stats),
                    entry(11, &s.cells),
                    entry(17, &trace),
                    nodes,
                    leaves,
                    info,
                ],
            },
        );
        let args = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI radiance cache dispatches"),
                layout: &self.args_layout,
                entries: &[entry(0, &s.args)],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        cmds.clear_buffer(&s.plan, 0, Some(PLAN_FRAME_WORDS * 4));
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("GI radiance cache"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_bind_group(1, Some(&args), &[]);
        // The walks over the cells in use and the new ones (their length on
        // the GPU), then the rays of the cells lit.
        pass.set_pipeline(&self.begin);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.scan);
        pass.dispatch_workgroups_indirect(&s.args, 0);
        pass.set_pipeline(&self.plan);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.select);
        pass.dispatch_workgroups_indirect(&s.args, 0);
        pass.set_pipeline(&self.end);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.generate);
        pass.dispatch_workgroups_indirect(&s.args, 16);
        pass.set_pipeline(&self.lamps);
        pass.dispatch_workgroups(LAMP_RAYS.div_ceil(64), 1, 1);
        Ok(())
    }

    fn publish(&self, ports: &mut PassIo) {
        let s = &self.state;
        ports.publish_buffer(self.io.frame, &s.frame);
        ports.publish_buffer(self.io.slots, &s.slots);
        ports.publish_buffer(self.io.entries, &s.entries);
        ports.publish_buffer(self.io.life, &s.life);
        ports.publish_buffer(self.io.plan, &s.plan);
        ports.publish_buffer(self.io.list, &s.list);
        ports.publish_buffer(self.io.cells, &s.cells);
    }
}

/// The pins of [`RadianceCacheFold`].
#[derive(Clone, Copy)]
struct FoldPorts {
    frame: Port<Buffer>,
    entries: Port<Buffer>,
    life: Port<Buffer>,
    plan: Port<Buffer>,
    list: Port<Buffer>,
    pending: Port<Buffer>,
    cells: Port<Buffer>,
    shadow_hits: Port<Buffer>,
    answered: Port<Buffer>,
    surfaces: Port<Buffer>,
}

pub struct RadianceCacheFold {
    decls: Vec<PortDecl>,
    io: FoldPorts,
    config: CacheConfig,
    /// GI's stream's answers and the shadow stream's.
    answers: [Arc<stream::Answers>; 2],
    layout: wgpu::BindGroupLayout,
    pipeline: helio_core::shader::DeferredCompute,
    stats: wgpu::Buffer,
    cache: helio_core::gpu_cache::GpuCache,
}

impl RadianceCacheFold {
    pub(crate) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 11] {
        [
            uniform(0, RadianceCacheFrame::BYTES),
            storage(2, false),
            storage(3, false),
            storage(4, false),
            storage(5, false),
            storage(10, false),
            storage(12, true),
            storage(13, true),
            storage(14, true),
            storage(15, true),
            storage(16, true),
        ]
    }

    pub fn new(
        device: &wgpu::Device,
        config: CacheConfig,
        stats: &helio_core::FrameStats,
        rays: Stream,
        shadows: Stream,
        answers: [Arc<stream::Answers>; 2],
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GI radiance cache fold"),
            entries: &Self::layout_entries(),
        });
        let module = module(device);
        let pipeline_layout = pipeline_layout(device, "GI radiance cache fold", &layout);
        let constants = constants(&config, stats, &rays);
        let kept = Access::StorageReadWrite;
        let mut io = Io::default();
        let ports = FoldPorts {
            frame: io.optional("radiance_cache_frame", FRAME),
            entries: io.modify("radiance_cache_entries", ENTRIES, kept),
            life: io.modify("gi_cache_life", CACHE_LIFE, kept),
            plan: io.modify("gi_cache_plan", CACHE_PLAN, kept),
            list: io.optional("gi_cache_list", CACHE_LIST),
            pending: io.optional("gi_pending", GI_PENDING),
            cells: io.optional("gi_cell_pending", CELL_PENDING),
            shadow_hits: io.optional(shadows.hits, shadows.hits_contract()),
            answered: io.optional("gi_answered", GI_ANSWERED),
            surfaces: optional_surfaces(&mut io, &rays),
        };
        Self {
            decls: io.into_ports(),
            io: ports,
            pipeline: compute(device, &module, &pipeline_layout, "cache_fold", &constants),
            layout,
            config,
            answers,
            stats: stats.buffer().clone(),
            cache: helio_core::gpu_cache::GpuCache::new(),
        }
    }
}

impl RenderPass for RadianceCacheFold {
    fn name(&self) -> &'static str {
        "RadianceCacheFold"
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
            Some(entries),
            Some(life),
            Some(plan),
            Some(list),
            Some(pending),
            Some(cells),
            Some(shadows),
            Some(answered),
            Some(surfaces),
        ) = (
            written(ctx, self.io.frame),
            written(ctx, self.io.entries),
            written(ctx, self.io.life),
            written(ctx, self.io.plan),
            written(ctx, self.io.list),
            written(ctx, self.io.pending),
            written(ctx, self.io.cells),
            written(ctx, self.io.shadow_hits),
            written(ctx, self.io.answered),
            written(ctx, self.io.surfaces),
        )
        else {
            return Ok(());
        };
        self.cache.end_frame();
        let group = self.cache.bind_group(
            ctx.device,
            &wgpu::BindGroupDescriptor {
                label: Some("GI radiance cache fold"),
                layout: &self.layout,
                entries: &[
                    entry(0, &frame),
                    entry(2, &entries),
                    entry(3, &life),
                    entry(4, &plan),
                    entry(5, &list),
                    entry(10, &self.stats),
                    entry(12, &pending),
                    entry(13, &cells),
                    entry(14, &shadows),
                    entry(15, &answered),
                    entry(16, &surfaces),
                ],
            },
        );
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("GI radiance cache fold"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, Some(&group), &[]);
        pass.set_pipeline(&self.pipeline);
        pass.dispatch_workgroups(self.config.cells().div_ceil(64), 1, 1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_frame_api::rays::radiance_cache::BUCKET;

    /// The shader's copies of the constants (`gi_cache.wgsl`, `gi_rays.wgsl`).
    #[test]
    fn shader_constants_match() {
        let source = include_str!("../shaders/gi_cache.wgsl");
        for (name, value) in [
            ("CACHE_HISTORY_MIN", format!("{HISTORY_MIN}u")),
            ("CACHE_HISTORY_MAX", format!("{HISTORY_MAX}u")),
            ("CACHE_ERROR", format!("{ERROR:.2}")),
            ("CACHE_BOUNCED", format!("{BOUNCED}u")),
            (
                "CACHE_EVICT_BIN",
                format!("{}u", EVICT_AGE.trailing_zeros() + 1),
            ),
            ("CACHE_CLAMP", format!("{CLAMP:.1}")),
            ("CACHE_LAG", format!("{LAG:.2}")),
            ("CACHE_MIDDLE", format!("{MIDDLE}u")),
            ("CACHE_LAG_MIDDLE", format!("{LAG_MIDDLE:.2}")),
            ("CACHE_DOUBT", format!("{DOUBT}")),
            ("CACHE_FLOOR", format!("{FLOOR:.2}")),
            ("CACHE_FAST", format!("{FAST}u")),
            ("CACHE_DETECT", format!("{DETECT}u")),
            ("CACHE_DRIFT", format!("{DRIFT}")),
            ("CACHE_DRIFT_NOISE", format!("{DRIFT_NOISE}")),
            ("PLAN_DRIFT", format!("{PLAN_FRAME_WORDS}u")),
            ("CACHE_SPREAD", format!("{SPREAD}")),
            ("CACHE_CLEAR_GROWTH", format!("{CLEAR_GROWTH}")),
            (
                "CACHE_RECENT_BIN",
                format!("{}u", RECENT_AGE.trailing_zeros() + 1),
            ),
        ] {
            assert!(
                source.contains(&format!("const {name}: "))
                    && source.contains(&format!(" = {value};")),
                "{name} is not {value} in gi_cache.wgsl"
            );
        }
        let rays = GI_RAYS_SNIPPET.source;
        assert!(rays.contains(&format!("const CACHE_RAYS: u32 = {RAYS_PER_CELL}u;")));
        assert!(rays.contains(&format!("const CACHE_PLAN_WORDS: u32 = {PLAN_WORDS}u;")));
    }

    /// The plan's words after its histograms are named in two files.
    #[test]
    fn no_two_values_share_a_word_of_the_plan() {
        let words = |source: &str, prefix: &str| -> Vec<u64> {
            source
                .lines()
                .filter_map(|line| line.strip_prefix(&format!("const {prefix}")))
                .filter_map(|line| line.split_once(": u32 = "))
                .filter(|(name, _)| *name != "WORDS")
                .map(|(_, value)| value.split_once('u').unwrap().0.parse().unwrap())
                .collect()
        };
        let mut named = words(include_str!("../shaders/gi_cache.wgsl"), "PLAN_");
        named.extend(words(GI_RAYS_SNIPPET.source, "CACHE_PLAN_"));
        named.sort_unstable();
        assert_eq!(named, (64..PLAN_WORDS).collect::<Vec<_>>());
    }

    #[test]
    fn the_constants_follow_from_their_derivations() {
        // The change test: 4 standard deviations of the difference of the
        // fast (the middle) and the slow mean (the slow one over the longest history), in
        // mean absolute deviations (0.798 of a standard deviation): a false
        // alarm one update in 16,000, so a part fills its longest history
        // (64 updates) unrestarted 996 times in 1000.
        for (updates, lag) in [(FAST, LAG), (MIDDLE, LAG_MIDDLE)] {
            let (a, b) = (1.0 / updates as f32, 1.0 / HISTORY_MAX as f32);
            let variance = a / (2.0 - a) + b / (2.0 - b) - 2.0 * a * b / (a + b - a * b);
            assert!(
                (4.0 * variance.sqrt() / 0.798 - lag).abs() < 0.03,
                "{updates}: {variance}"
            );
        }
        // The drift's denominator: uncorrelated with the difference of the
        // fast mean and a full bounced history's slow one, whose deviation
        // is under a quarter of the noise a verdict allows.
        let (a, b) = (1.0 / FAST as f32, 1.0 / BOUNCED as f32);
        let (fast, slow, both) = (a / (2.0 - a), b / (2.0 - b), a * b / (a + b - a * b));
        let difference = fast + slow - 2.0 * both;
        assert!(((both - slow) / difference - DRIFT_NOISE).abs() < 0.005);
        assert!(difference.sqrt() < 0.27);
        assert_eq!(DOUBT, 2.5 / 4.0);
        assert_eq!(DETECT, 2 * FAST);
        // A ray's share of the hemisphere over twice the least history.
        let spread = (2.0 * std::f32::consts::PI / (RAYS_PER_CELL * 2 * HISTORY_MIN) as f32).sqrt();
        // Twice in as many updates as there are ways: two low rays an
        // update over the ways, so two explorations of each.
        let ways = helio_frame_api::rays::radiance_cache::WAYS;
        let low_rays = RAYS_PER_CELL / 2;
        let explorations = low_rays * ways / ways;
        assert!((CLEAR_GROWTH.powi(explorations as i32) - 2.0).abs() < 1e-3);
        // The least history measures the deviation the change test needs.
        assert_eq!(HISTORY_MIN, 2 * DETECT);
        assert!((spread - SPREAD).abs() < 1e-4, "{spread}");
        // Twice the longest a probe goes between updates.
        let period = helio_gi_api::LEVEL_UPDATES
            .iter()
            .map(|&u| helio_gi_api::LEVEL_PROBES.div_ceil(u as u32))
            .max()
            .unwrap();
        assert!(
            EVICT_AGE >= 2 * period && EVICT_AGE.is_power_of_two(),
            "{period}"
        );
        // The default budget lights half the default slots' cells, 4 rays
        // each, within a finest probe's period.
        let at_load = (1u32 << DEFAULT_SLOTS_LOG2) / 2 * RAYS_PER_CELL / probe_period();
        assert_eq!(DEFAULT_RAYS, at_load.next_power_of_two(), "{at_load}");
        // Default memory: about 170 bytes a slot, 42.5 MiB.
        let slots = 1u64 << 18;
        assert_eq!(
            CacheConfig::default().bytes(),
            (slots + 1 + slots / 4) * 8 + slots * 160 + 8 + 8192 * 4
        );
        assert_eq!(CacheConfig::default().slots % BUCKET, 0);
    }

    #[test]
    fn a_config_is_clamped_to_what_the_hash_and_the_stream_take() {
        let c = CacheConfig::new(4, 100, 1);
        assert_eq!((c.slots, c.rays, c.cell_angle), (1 << 12, 1024, 5));
        // The slots' own angle by default: 0.040 rad at 2^18 slots.
        let a = CacheConfig::default().eye_angle();
        assert!((a - 0.0404).abs() < 1e-3, "{a}");
        assert!((CacheConfig::new(18, 1 << 15, 40).eye_angle() - 0.040).abs() < 1e-6);
        let c = CacheConfig::new(30, 5000, 900);
        assert_eq!((c.slots, c.rays, c.cell_angle), (1 << 24, 5056, 500));
        assert_eq!(
            CacheConfig::new(18, 1 << 15, DEFAULT_CELL_ANGLE),
            CacheConfig::default()
        );
    }
}
