//!use frame_ray_stream
//!use frame_ray_surface
//!use frame_radiance_cache
//!use frame_surface_stops
//!use frame_surface
//!use frame_bsdf
//!use gi_common
//!use frame_hash
//!use gi_rays
//!use frame_light_samples
//!use frame_light_records
//!use frame_light_tree
//!use gi_lamps
// GI's radiance cache (README.md, "The radiance cache"): the frame's
// `frame_radiance_cache` contract, published, kept and lit here.
//
// The cells in use are a list (`cache_cells`, two halves, one current):
// the cells the last frame kept, then the new cells' queue the readers' marks
// filled (`frame_radiance_cache`). Every pass walks that list (indirect
// dispatches, `cache_args`), never the hash's slots: a frame's work follows
// the cells in use and those lit, not the cache's size.
//
// At the start of GI's update (`RadianceCache`):
// - `cache_begin`, one thread: the walk's length (the cells kept, the new
//   ones queued) and its dispatch.
// - `cache_scan`, a thread a cell: how long ago it was used and how much
//   it needs light (`need_bin`), into histograms.
// - `cache_plan`, one thread: which cells go (unused for CACHE_EVICT_AGE
//   frames, or the least recently used past half the slots) and which are
//   lit (CACHE_CELLS at most, the most in need first).
// - `cache_select`, a thread a cell: evicts, keeps the others in the other
//   half of the list, lists those lit.
// - `cache_end`, one thread: the kept list current, the queue emptied, the
//   rays' dispatch, GI's stream count, the frame's statistics.
// - `cache_rays`, a thread a ray: CACHE_RAYS rays a lit cell, cosine
//   distributed about its normal from its point, into GI's stream after the
//   probes' rays.
// - `cache_lamps`, a thread a lamps' ray: LAMP_RAYS rays from the frame's lamps
//   after those, for all the cells lit (`gi_lamps`).
//
// After GI's light and shadow passes lit the rays' hits (`gi_light.wgsl`)
// and the shadow stream's tracers answered (`RadianceCacheFold`):
// - `cache_fold`, a thread a lit cell: its rays folded into its three parts.

@group(0) @binding(0) var<uniform> radiance_cache_frame: RadianceCacheFrame;
@group(0) @binding(1) var<storage, read_write> radiance_cache_slots: array<RadianceCacheSlot>;
@group(0) @binding(2) var<storage, read_write> radiance_cache_entries: array<RadianceCacheEntry>;
@group(0) @binding(3) var<storage, read_write> cache_life: array<CacheLife>;
@group(0) @binding(4) var<storage, read_write> cache_plan: array<atomic<u32>, CACHE_PLAN_WORDS>;
@group(0) @binding(5) var<storage, read_write> cache_list: array<u32>;
// `gi_common`'s frame: how much of a frame's budget this one has.
@group(0) @binding(6) var<uniform> frame_gi: GiFrame;
// GI's stream (`gi`): the probes' rays from row 0 (the count `gi_select`
// wrote into the header, kept as `cache_plan[CACHE_PLAN_ROW]`), the cache's
// after.
@group(0) @binding(7) var<storage, read_write> gi_rays: array<SceneRay>;
@group(0) @binding(8) var<storage, read_write> gi_hits: array<SceneHit>;
@group(0) @binding(9) var<storage, read_write> gi_header: array<u32, 4>;
@group(0) @binding(10) var<storage, read_write> stats: array<atomic<u32>>;
// The cells in use: words 0 (the current half) and 1 (its length), then two
// halves of `radiance_cache_frame.origin_z.z` words.
@group(0) @binding(11) var<storage, read_write> cache_cells: array<u32>;
// The indirect dispatches: the walks' (0..3), the rays' (4..7). In a group
// of its own, bound only to `cache_begin` and `cache_end`, which write it: a
// dispatch may not read its arguments from a buffer it binds for writing.
@group(1) @binding(0) var<storage, read_write> cache_args: array<u32, 8>;
// The fold's inputs: what GI's light and shadow passes left a cache ray.
@group(0) @binding(12) var<storage, read> gi_pending: array<GiPending>;
@group(0) @binding(13) var<storage, read> cell_pending: array<CachePending>;
@group(0) @binding(14) var<storage, read> shadow_hits: array<SceneHit>;
@group(0) @binding(15) var<storage, read> gi_answered: array<u32, 4>;
// GI's stream's surfaces (the fold's: a cache ray's hit's face, for its
// cell's clear distances).
@group(0) @binding(16) var<storage, read> ray_surfaces: array<SceneSurface>;

// The frame's light tree and rays (`gi_lamps`).
@group(0) @binding(49) var<storage, read> light_tree_nodes: array<LightTreeNode>;
@group(0) @binding(50) var<storage, read> light_tree_leaves: array<u32>;
@group(0) @binding(51) var<storage, read> light_tree_info: LightTreeInfo;
@group(0) @binding(17) var<uniform> gi_trace: GiTrace;

// Cells lit at most (the ray budget over CACHE_RAYS) in a frame of the rate
// the budgets are given for: a faster frame has its share (`lit_at_most`).
override CACHE_CELLS: u32 = 8192u;
// Frames of that rate between two updates of a settled cell at least, in light
// that holds still (`cache::refresh_period`); a full refresh of the cells in
// use takes cells / lit_at_most() frames, so the period is the longer
// (PLAN_REFRESH).
override CACHE_REFRESH: u32 = 21u;
// The frame's statistics.
override CACHE_STAT_CELLS: u32 = 0u;
override CACHE_STAT_NEW: u32 = 0u;
override CACHE_STAT_WANTED: u32 = 0u;
override CACHE_STAT_EVICTED: u32 = 0u;
override CACHE_STAT_LIT: u32 = 0u;
override CACHE_STAT_SETTLED: u32 = 0u;
override CACHE_STAT_RAYS: u32 = 0u;
override CACHE_STAT_STREAM: u32 = 0u;

// A part's history (`cache.rs`): its value holds up to CACHE_HISTORY_MAX
// updates; its cell is settled with as many as bring the relative standard
// error to CACHE_ERROR, at least CACHE_HISTORY_MIN; the bounced part's
// CACHE_BOUNCED.
const CACHE_HISTORY_MIN: u32 = 16u;
const CACHE_HISTORY_MAX: u32 = 64u;
const CACHE_ERROR: f32 = 0.03;
const CACHE_BOUNCED: u32 = 16u;
// Frames unused before a cell goes (`cache::EVICT_AGE`), as a histogram
// bin: ages 128 to 255. Past half the slots, the least recently used go too,
// whole bins from the oldest, down to cells read two frames ago (bin 2,
// ages 2 and 3) if the cells in use need it: never one marked this frame or
// the last, whose readers' reads this frame are on their way.
const CACHE_EVICT_BIN: u32 = 8u;
const CACHE_RECENT_BIN: u32 = 2u;
// Cells unused this long give way to new ones (`cache::STALE_AGE`), as a
// histogram bin: ages 32 up. They count as room for claims, so the cells of a
// view the camera left do not keep the next one's out.
const CACHE_STALE_BIN: u32 = 6u;
// The fold's change test (`cache.rs`): a fast (CACHE_FAST updates) and a
// slow (the history's) mean of each update's luminance, clamped from above at
// the fast mean plus CACHE_CLAMP mean absolute deviations, apart by more than
// CACHE_LAG deviations (and CACHE_FLOOR of the slow mean) once CACHE_DETECT
// updates measured them, restart the part at the next update. A middle mean
// (CACHE_MIDDLE updates) CACHE_LAG_MIDDLE deviations from the slow one does
// too: it is what sees a change in a part noisier than the fast one can judge.
// Means CACHE_DOUBT of either distance apart ask for the cell's next update
// now (`need_bin`), not at its refresh.
const CACHE_FAST: u32 = 4u;
const CACHE_CLAMP: f32 = 3.0;
const CACHE_LAG: f32 = 1.74;
const CACHE_MIDDLE: u32 = 16u;
const CACHE_LAG_MIDDLE: f32 = 0.61;
const CACHE_DOUBT: f32 = 0.625;
const CACHE_FLOOR: f32 = 0.01;
const CACHE_DETECT: u32 = 8u;
// The cells' drift (`cache::DRIFT`): the bounced light of the cells together
// still moves while the mean of their bounced parts' drifts (`bounced_drift`)
// is over this, or over 1 / sqrt(the cells it is the mean of) where those are
// fewer: more than their noise.
const CACHE_DRIFT: f32 = 0.005;
// The correction that takes the noise out of a drift's denominator
// (`cache::DRIFT_NOISE`), and a drift's fixed-point one.
const CACHE_DRIFT_NOISE: f32 = 0.29;
const CACHE_DRIFT_ONE: f32 = 4096.0;
// The spread of a cell's ray (`cache::SPREAD`).
const CACHE_SPREAD: f32 = 0.2216;
// How much a cell's clear distance grows an update whose ray along that way
// meets nothing nearer (`cache::CLEAR_GROWTH`: a way is explored once in four
// updates, so an opened way's bound doubles in eight).
const CACHE_CLEAR_GROWTH: f32 = 1.4142135;

// `cache_plan`'s words: the histograms of need (0..32; 0: no light) and of
// used age (32..64), then the plan.
const PLAN_EVICT: u32 = 64u;
const PLAN_TAKE: u32 = 65u;
const PLAN_LEFT: u32 = 66u;
const PLAN_TAKEN: u32 = 67u;
const PLAN_OCCUPIED: u32 = 69u;
const PLAN_EVICTED: u32 = 70u;
const PLAN_ITEMS: u32 = 71u;
const PLAN_KEPT_BEFORE: u32 = 72u;
const PLAN_KEPT: u32 = 73u;
const PLAN_NEW: u32 = 74u;
const PLAN_SETTLED: u32 = 75u;
const PLAN_REFRESH: u32 = 76u;
// The bin of used age evicted in part (past half the slots), how many of its
// cells go, and how many went so far.
const PLAN_EVICT_PART: u32 = 77u;
const PLAN_EVICT_SHARE: u32 = 78u;
const PLAN_EVICT_TAKEN: u32 = 79u;
// The new cells this frame's marks asked for (`claims_plan`).
const PLAN_WANTED: u32 = 80u;
// The frames between two updates of a cell while the bounced light moves (0:
// it holds still).
const PLAN_MOVING: u32 = 82u;
// Kept across frames (`cache::PLAN_FRAME_WORDS` before them are not): the sum
// of the drifts since the last verdict and how many, and the verdict, whether
// the bounced light holds still (0 at first: it does not).
const PLAN_DRIFT: u32 = 83u;
const PLAN_DRIFT_CELLS: u32 = 84u;
const PLAN_STILL: u32 = 85u;

// The need bins (`need_bin`).
const NEED_NEW: u32 = 31u;
const NEED_RESTART: u32 = 30u;
const NEED_REFRESH: u32 = 29u;
const NEED_CONVERGING: u32 = 28u;
const NEED_MOVING: u32 = 1u;

// A cell's life beside its entry (the cache's own), 48 bytes: the frame it
// was last lit plus one (0: never); `counts`: the updates folded into its
// direct (0..8), indirect (8..16) and bounced (16..24) parts, and the parts
// that restart at their next update (24: direct, 25: indirect and bounced,
// 26: bounced), and which ways its next low rays go (27..29, `cell_dir`: its
// updates counted by four); each part's change test (the fast and slow mean of its
// clamped luminance, their mean absolute deviation); `middle`: the direct and
// the indirect part's middle means, a share of their slow ones (two half
// floats: a share fits where a luminance may not). The walks read
// lives and slots alone, never an entry's line. Evicting a cell clears its
// life.
struct CacheLife {
    lit: u32,
    counts: u32,
    direct: array<f32, 3>,
    indirect: array<f32, 3>,
    bounced: array<f32, 3>,
    middle: u32,
}

// Whether a part of the cell restarts at its next update.
fn life_restarts(life: CacheLife) -> bool { return ((life.counts >> 24u) & 7u) != 0u; }

const LIFE_NONE: CacheLife = CacheLife(0u, 0u, array<f32, 3>(0.0, 0.0, 0.0), array<f32, 3>(0.0, 0.0, 0.0), array<f32, 3>(0.0, 0.0, 0.0), 0u);

// A part's change test: its fast and slow means, their deviation, its middle
// mean (from the share `middle` of the slow one).
fn life_test(t: array<f32, 3>, middle: f32) -> vec4<f32> {
    return vec4<f32>(t[0], t[1], t[2], middle * t[1]);
}

// The direct and the indirect part's middle means as shares.
fn life_middle(direct: vec4<f32>, indirect: vec4<f32>) -> u32 {
    return pack2x16float(vec2<f32>(
        select(1.0, direct.w / direct.y, direct.y > 0.0),
        select(1.0, indirect.w / indirect.y, indirect.y > 0.0),
    ));
}

// Whether a part's means are `share` of the change test's distances apart.
fn life_apart(t: vec4<f32>, share: f32) -> bool {
    let floor = CACHE_FLOOR * t.y + 1e-6;
    return abs(t.x - t.y) > share * CACHE_LAG * t.z + floor
        || abs(t.w - t.y) > share * CACHE_LAG_MIDDLE * t.z + floor;
}

fn life_row(t: vec4<f32>) -> array<f32, 3> {
    return array<f32, 3>(t.x, t.y, t.z);
}

// A part's history from its change test (fast, slow, deviation): as many
// updates as bring its value's relative standard error to CACHE_ERROR (the
// standard deviation of an update 1.2533 mean absolute deviations), within
// CACHE_HISTORY_MIN..CACHE_HISTORY_MAX. A part without light: the least. It
// says how soon a cell needs no more updates of its own, not how many its
// value holds (`fold`): the test's luminance is clamped, so its deviation
// knows nothing of the bright update a quiet part takes now and then.
fn part_history(t: vec4<f32>) -> u32 {
    if !(t.y > 0.0) { return CACHE_HISTORY_MIN; }
    let relative = 1.2533 * t.z / t.y / CACHE_ERROR;
    return u32(clamp(ceil(relative * relative), f32(CACHE_HISTORY_MIN), f32(CACHE_HISTORY_MAX)));
}

// Frames `age` as a histogram bin: 0 for 0, else 1 + its highest bit.
fn age_bin(age: u32) -> u32 {
    return select(0u, min(firstLeadingBit(age) + 1u, 30u), age > 0u);
}

// The share of its history a cell holds: the least of its parts' (1: they
// hold the histories their noise asks for).
fn life_held(life: CacheLife) -> f32 {
    return min(
        min(f32(life.counts & 0xffu) / f32(part_history(life_test(life.direct, 1.0))),
            f32((life.counts >> 8u) & 0xffu) / f32(part_history(life_test(life.indirect, 1.0)))),
        f32((life.counts >> 16u) & 0xffu) / f32(CACHE_BOUNCED));
}

// A part holds its history at CACHE_SETTLED of it: the history its noise
// asks for is measured by the part's own deviation, itself uncertain by
// about that much (its square's error over a hundred updates), so a cell
// whose history wobbles by that does not count as converging again.
const CACHE_SETTLED: f32 = 0.875;

// Cells this frame lights at most: its share of the budget (`frame_pace`).
fn lit_at_most() -> u32 {
    return clamp(u32(ceil(f32(CACHE_CELLS) * frame_gi.pace)), 1u, CACHE_CELLS);
}

// Whether a cell is settled: lit, no part restarting, its histories held.
fn life_settled(life: CacheLife) -> bool {
    return life.lit != 0u && !life_restarts(life) && life_held(life) >= CACHE_SETTLED;
}

// The bin of how long cell `s` went unused, in frames of the budgets' rate:
// its readers come back at a rate, whatever the frame's (`frame_pace`). One never lit counts as used
// now until it goes by age: evicted before its first light, all it cost would
// be for nothing.
fn used_bin(s: u32, life: CacheLife) -> u32 {
    let age = radiance_cache_frame.origin_z.w - atomicLoad(&radiance_cache_slots[s].used);
    let bin = age_bin(u32(f32(age) * frame_gi.pace));
    let waits = life.lit == 0u && bin < CACHE_EVICT_BIN && radiance_cache_entries[s].point != RADIANCE_CACHE_UNSEATED;
    return select(bin, 0u, waits);
}

// Whether a part long enough to judge looks changed.
fn life_doubted(life: CacheLife) -> bool {
    let middle = unpack2x16float(life.middle);
    return ((life.counts & 0xffu) > CACHE_DETECT && life_apart(life_test(life.direct, middle.x), CACHE_DOUBT))
        || (((life.counts >> 8u) & 0xffu) > CACHE_DETECT && life_apart(life_test(life.indirect, middle.y), CACHE_DOUBT));
}

// How much cell `s` (its life `life`) needs light this frame, a bin (high
// first): never lit; a part restarts (its light changed); its means look
// apart (a few more updates say whether it did, and a noisy cell needs a
// dozen: at its refreshes they took hundreds of frames); its refresh
// (every `refresh` frames, PLAN_REFRESH, spread over the frames by its slot, settled
// or not: a change no reader's frame shows is found, and a cell the
// converging ones crowd out still takes an update); a cell still
// converging, by the share of its history it holds (least first); a settled
// one's turn while the cells' bounced light still moves (every `moving`
// frames, PLAN_MOVING); 0: none.
fn need_bin(s: u32, life: CacheLife, refresh: u32, moving: u32) -> u32 {
    // A cell never lit, unless it waits for a mark to seat it
    // (`RADIANCE_CACHE_UNSEATED`: its rays have nowhere to start from).
    if life.lit == 0u { return select(NEED_NEW, 0u, radiance_cache_entries[s].point == RADIANCE_CACHE_UNSEATED); }
    if life_restarts(life) { return NEED_RESTART; }
    let turn = (radiance_cache_frame.origin_z.w + radiance_cache_mix(s)) % refresh;
    if turn == 0u { return NEED_REFRESH; }
    if life_doubted(life) { return NEED_CONVERGING; }
    let held = life_held(life);
    if held >= CACHE_SETTLED {
        if moving == 0u || (radiance_cache_frame.origin_z.w + radiance_cache_mix(s)) % moving != 0u { return 0u; }
        return NEED_MOVING;
    }
    return NEED_CONVERGING - u32(clamp(held / CACHE_SETTLED * 8.0, 0.0, 7.0));
}

// The plan's words that a walk's threads read, loaded by one thread a
// workgroup: an `atomicLoad` costs two to seven plain reads (measured on an
// RTX Spark; on DirectX 12 naga writes it as an `InterlockedOr`).
struct WalkPlan {
    items: u32,
    kept_before: u32,
    refresh: u32,
    moving: u32,
    evict: u32,
    evict_part: u32,
    evict_share: u32,
    take: u32,
    left: u32,
}
var<workgroup> w_walk: WalkPlan;

// The scan's words, and with `decided` (constant) those `cache_plan_main`
// wrote after it.
fn walk_plan(li: u32, decided: bool) -> WalkPlan {
    if li == 0u {
        var plan = WalkPlan();
        plan.items = atomicLoad(&cache_plan[PLAN_ITEMS]);
        plan.kept_before = atomicLoad(&cache_plan[PLAN_KEPT_BEFORE]);
        plan.refresh = atomicLoad(&cache_plan[PLAN_REFRESH]);
        plan.moving = atomicLoad(&cache_plan[PLAN_MOVING]);
        if decided {
            plan.evict = atomicLoad(&cache_plan[PLAN_EVICT]);
            plan.evict_part = atomicLoad(&cache_plan[PLAN_EVICT_PART]);
            plan.evict_share = atomicLoad(&cache_plan[PLAN_EVICT_SHARE]);
            plan.take = atomicLoad(&cache_plan[PLAN_TAKE]);
            plan.left = atomicLoad(&cache_plan[PLAN_LEFT]);
        }
        w_walk = plan;
    }
    return workgroupUniformLoad(&w_walk);
}

// The same for the lit cells' passes: how many cells are lit, and their
// rays' first row.
var<workgroup> w_lit: vec2<u32>;

fn lit_plan(li: u32) -> vec2<u32> {
    if li == 0u {
        w_lit = vec2<u32>(
            min(atomicLoad(&cache_plan[CACHE_PLAN_CELLS]), CACHE_CELLS),
            atomicLoad(&cache_plan[CACHE_PLAN_ROW]),
        );
    }
    return workgroupUniformLoad(&w_lit);
}

// The walk's cells: the current half's (`kept` of them), then the queue's.
fn cache_cell(i: u32, kept: u32) -> u32 {
    if i < kept { return cache_cells[2u + cache_cells[0] * radiance_cache_frame.origin_z.z + i]; }
    return atomicLoad(&radiance_cache_slots[radiance_cache_frame.origin_z.z + 1u + (i - kept)].state);
}

// Whether the cells' bounced light together holds still. Judges their drift:
// CACHE_DRIFT of the mean, or what so few cells' noise could be, and it moves;
// that few of enough cells, and it holds still. Either starts the count again.
fn bounced_still() -> bool {
    let count = atomicLoad(&cache_plan[PLAN_DRIFT_CELLS]);
    if count > 0u {
        let mean = f32(bitcast<i32>(atomicLoad(&cache_plan[PLAN_DRIFT]))) / CACHE_DRIFT_ONE / f32(count);
        let noise = 1.0 / sqrt(f32(count));
        let moves = abs(mean) > max(CACHE_DRIFT, noise);
        if moves || noise <= CACHE_DRIFT {
            atomicStore(&cache_plan[PLAN_STILL], select(1u, 0u, moves));
            atomicStore(&cache_plan[PLAN_DRIFT], 0u);
            atomicStore(&cache_plan[PLAN_DRIFT_CELLS], 0u);
        }
    }
    return atomicLoad(&cache_plan[PLAN_STILL]) != 0u;
}

@compute @workgroup_size(1)
fn cache_begin() {
    let slots = radiance_cache_frame.origin_z.z;
    let kept = cache_cells[1];
    let queued = min(atomicLoad(&radiance_cache_slots[slots].state), slots / RADIANCE_CACHE_QUEUE_SHARE);
    let items = kept + queued;
    atomicStore(&cache_plan[CACHE_PLAN_ROW], gi_header[3]);
    atomicStore(&cache_plan[PLAN_ITEMS], items);
    atomicStore(&cache_plan[PLAN_KEPT_BEFORE], kept);
    atomicStore(&cache_plan[PLAN_NEW], queued);
    // The refresh's period: a full refresh of the cells in use within the
    // budget, never shorter than the finest probes' period. Odd, so a cell's
    // refreshes come on every one of the four turns its low rays take
    // (`cell_dir`). Counted in frames of the budgets' rate, then in this
    // frame's (`frame_pace`): rounded in a faster frame's alone, it was 3
    // frames at 60 Hz and 5 at 165, for 1.7 times the updates a second.
    let of_rate = max((kept + CACHE_CELLS - 1u) / CACHE_CELLS, 1u) | 1u;
    let full = u32(round(f32(of_rate) / frame_gi.pace)) | 1u;
    let refresh = u32(round(f32(CACHE_REFRESH) / frame_gi.pace)) | 1u;
    atomicStore(&cache_plan[PLAN_REFRESH], max(refresh, full));
    // While the cells' bounced light still moves (a level just loaded, a lamp
    // switched on in a closed room: each cell waits for those its rays read,
    // and one mean of CACHE_BOUNCED updates 21 frames apart takes 336 frames)
    // what the others leave of the budget goes to a full refresh too.
    atomicStore(&cache_plan[PLAN_MOVING], select(full, 0u, bounced_still()));
    cache_args[0] = (items + 63u) / 64u;
    cache_args[1] = 1u;
    cache_args[2] = 1u;
}

// A workgroup's histograms (need, used age) and counts, added to the plan's
// once a workgroup: a cell an atomic on 64 shared words would serialise the
// walk.
var<workgroup> w_bins: array<atomic<u32>, 64>;
var<workgroup> w_count: array<atomic<u32>, 3>;
var<workgroup> w_base: array<u32, 3>;

@compute @workgroup_size(64)
fn cache_scan(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    atomicStore(&w_bins[li], 0u);
    if li == 0u { atomicStore(&w_count[0], 0u); }
    let plan = walk_plan(li, false);
    var s = RADIANCE_CACHE_NONE;
    if id.x < plan.items { s = cache_cell(id.x, plan.kept_before); }
    if s != RADIANCE_CACHE_NONE {
        let used = used_bin(s, cache_life[s]);
        atomicAdd(&w_bins[32u + used], 1u);
        // A cell that goes by age is not lit.
        if used < CACHE_EVICT_BIN {
            let need = need_bin(s, cache_life[s], plan.refresh, plan.moving);
            atomicAdd(&w_bins[need], 1u);
            if need <= NEED_MOVING || (need == NEED_REFRESH && life_settled(cache_life[s])) { atomicAdd(&w_count[0], 1u); }
        }
    }
    workgroupBarrier();
    let here = atomicLoad(&w_bins[li]);
    if here > 0u { atomicAdd(&cache_plan[li], here); }
    if li == 0u {
        let settled = atomicLoad(&w_count[0]);
        if settled > 0u { atomicAdd(&cache_plan[PLAN_SETTLED], settled); }
    }
}

// The share of claims the next marks have turned away (the queue's `used`),
// so that about `room` cells are new next frame: this frame's claims over the
// share let in is what the marks ask for. `kept`: the cells left; `stale`:
// those of them unused for CACHE_STALE_BIN.
//
// Room is what the load leaves, and never more than is lit in a frame. With
// none left it is what keeps cells long enough to settle: `cells` of them
// share `lit_at_most()` updates a frame, so letting in a
// CACHE_HISTORY_MIN-th of the smaller gives each its least history. Over the
// load every cell is in use (`cache_plan_main`): none is let in.
//
// A share that let none in says only that about one of its size asked, not
// that none did: counted as one, the share opens again over a few frames.
// (As none, it opened at once for all: a flood of claims every third frame,
// each over the load and shut again, and no cell stayed to settle.)
fn claims_plan(kept: u32, stale: u32) {
    let slots = radiance_cache_frame.origin_z.z;
    let load = slots / 2u;
    let settling = select(0u, max(min(load, lit_at_most()) / CACHE_HISTORY_MIN, 1u), kept <= load);
    let room = f32(min(max(load - min(kept, load) + stale, settling), lit_at_most()));
    let away = f32(atomicLoad(&radiance_cache_slots[slots].used)) / 4294967296.0;
    let wanted = f32(max(atomicLoad(&cache_plan[PLAN_NEW]), 1u)) / max(1.0 - away, 1e-4);
    let next = clamp(1.0 - room / max(wanted, 1.0), 0.0, 0.9999);
    atomicStore(&radiance_cache_slots[slots].used, u32(next * 4294967040.0));
    atomicStore(&cache_plan[PLAN_WANTED], u32(wanted));
}

@compute @workgroup_size(1)
fn cache_plan_main() {
    // What goes: unused for CACHE_EVICT_AGE frames; past half the slots, the
    // least recently used too (whole bins, never those marked this frame or
    // the last: CACHE_RECENT_BIN), so a new cell's bucket keeps room.
    var evict = CACHE_EVICT_BIN;
    var kept = 0u;
    for (var b = 0u; b < CACHE_EVICT_BIN; b++) { kept += atomicLoad(&cache_plan[32u + b]); }
    let load = radiance_cache_frame.origin_z.z / 2u;
    // Whole bins from the oldest while the next one's cells are all excess,
    // then that many of the bin the excess ends in (the least recently read
    // of the cells in use go, never more than the excess).
    var part = 32u;
    var share = 0u;
    while kept > load && evict > CACHE_RECENT_BIN {
        let here = atomicLoad(&cache_plan[32u + evict - 1u]);
        if kept - here < load {
            part = evict - 1u;
            share = kept - load;
            kept = load;
            break;
        }
        evict -= 1u;
        kept -= here;
    }
    var evicted = share;
    for (var b = evict; b < 32u; b++) { evicted += atomicLoad(&cache_plan[32u + b]); }
    atomicStore(&cache_plan[PLAN_EVICT_PART], part);
    atomicStore(&cache_plan[PLAN_EVICT_SHARE], share);
    // What is lit: whole bins from the most in need down, then a share of
    // the bin the budget ends in; bin 0 never.
    var left = lit_at_most();
    var take = 0u;
    for (var b = 31u; b > 0u; b--) {
        let here = atomicLoad(&cache_plan[b]);
        if here > left { take = b; break; }
        left -= here;
    }
    // A budget that covers every bin: the share is the whole of bin 0's,
    // which `cache_select` never lists.
    atomicStore(&cache_plan[PLAN_EVICT], evict);
    atomicStore(&cache_plan[PLAN_TAKE], take);
    atomicStore(&cache_plan[PLAN_LEFT], left);
    atomicStore(&cache_plan[PLAN_OCCUPIED], kept);
    atomicStore(&cache_plan[PLAN_EVICTED], evicted);
    var stale = 0u;
    for (var b = CACHE_STALE_BIN; b < evict; b++) { stale += atomicLoad(&cache_plan[32u + b]); }
    if part < evict && part >= CACHE_STALE_BIN { stale -= share; }
    claims_plan(kept, stale);
}

@compute @workgroup_size(64)
fn cache_select(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if li < 3u { atomicStore(&w_count[li], 0u); }
    let plan = walk_plan(li, true);
    var s = RADIANCE_CACHE_NONE;
    if id.x < plan.items { s = cache_cell(id.x, plan.kept_before); }
    // What this cell is: 0 nothing (evicted, or not lit), 1 lit, 2 lit if
    // the budget's share of the bin it ends in reaches it; and whether kept.
    var kind = 0u;
    var keep = false;
    if s != RADIANCE_CACHE_NONE {
        let used = used_bin(s, cache_life[s]);
        var goes = used >= plan.evict;
        if !goes && used == plan.evict_part {
            goes = atomicAdd(&cache_plan[PLAN_EVICT_TAKEN], 1u) < plan.evict_share;
        }
        if goes {
            // Its value too: a claim shows its key before the whole entry is
            // written, and a reader beside it would take this cell's light.
            radiance_cache_entries[s].history = 0u;
            atomicStore(&radiance_cache_slots[s].state, 0u);
            cache_life[s] = LIFE_NONE;
        } else {
            keep = true;
            let bin = need_bin(s, cache_life[s], plan.refresh, plan.moving);
            if bin > 0u { kind = select(select(0u, 2u, bin == plan.take), 1u, bin > plan.take); }
        }
    }
    // The kept cells, in a workgroup's block of the other half.
    var at_kept = 0u;
    if keep { at_kept = atomicAdd(&w_count[2], 1u); }
    // The bin's share, in a workgroup's block of its count.
    var rank = 0u;
    if kind == 2u { rank = atomicAdd(&w_count[0], 1u); }
    workgroupBarrier();
    if li == 0u {
        let n = atomicLoad(&w_count[0]);
        w_base[0] = select(0u, atomicAdd(&cache_plan[PLAN_TAKEN], n), n > 0u);
        let k = atomicLoad(&w_count[2]);
        w_base[2] = select(0u, atomicAdd(&cache_plan[PLAN_KEPT], k), k > 0u);
    }
    workgroupBarrier();
    if kind == 2u && w_base[0] + rank >= plan.left { kind = 0u; }
    if keep {
        let other = 1u - cache_cells[0];
        cache_cells[2u + other * radiance_cache_frame.origin_z.z + w_base[2] + at_kept] = s;
    }
    // The lit cells, in a workgroup's block of the list.
    if kind != 0u { rank = atomicAdd(&w_count[1], 1u); }
    workgroupBarrier();
    if li == 0u {
        let n = atomicLoad(&w_count[1]);
        w_base[1] = select(0u, atomicAdd(&cache_plan[CACHE_PLAN_CELLS], n), n > 0u);
    }
    workgroupBarrier();
    let at = w_base[1] + rank;
    if kind != 0u && at < CACHE_CELLS { cache_list[at] = s; }
}

@compute @workgroup_size(1)
fn cache_end() {
    let slots = radiance_cache_frame.origin_z.z;
    // The kept cells are the list now; the queue is taken in.
    cache_cells[0] = 1u - cache_cells[0];
    cache_cells[1] = atomicLoad(&cache_plan[PLAN_KEPT]);
    atomicStore(&radiance_cache_slots[slots].state, 0u);
    let cells = min(atomicLoad(&cache_plan[CACHE_PLAN_CELLS]), CACHE_CELLS);
    let rays = cells * CACHE_RAYS;
    cache_args[4] = (rays + 63u) / 64u;
    cache_args[5] = 1u;
    cache_args[6] = 1u;
    let lamps = select(0u, LAMP_RAYS, cells > 0u && lamps_any());
    let count = atomicLoad(&cache_plan[CACHE_PLAN_ROW]) + rays + lamps;
    let gi_header_groups = ray_stream_groups(count);
    gi_header[0] = gi_header_groups.x;
    gi_header[1] = gi_header_groups.y;
    gi_header[2] = gi_header_groups.z;
    gi_header[3] = count;
    atomicAdd(&stats[CACHE_STAT_CELLS], atomicLoad(&cache_plan[PLAN_KEPT]));
    atomicAdd(&stats[CACHE_STAT_NEW], atomicLoad(&cache_plan[PLAN_NEW]));
    atomicAdd(&stats[CACHE_STAT_WANTED], atomicLoad(&cache_plan[PLAN_WANTED]));
    atomicAdd(&stats[CACHE_STAT_EVICTED], atomicLoad(&cache_plan[PLAN_EVICTED]));
    atomicAdd(&stats[CACHE_STAT_SETTLED], atomicLoad(&cache_plan[PLAN_SETTLED]));
    atomicAdd(&stats[CACHE_STAT_RAYS], rays);
    atomicAdd(&stats[CACHE_STAT_STREAM], rays + lamps);
}

// Cell `slot`'s ray `k` of this frame: cosine distributed about `n`
// (`bsdf_cosine_direction` in the cell's own frame, `radiance_cache_tangents`),
// stratified by the cosine's measure into two elevation halves (the outer:
// below 45 degrees over the surface) and in azimuth. Rays 0 and 1 are low,
// in the two opposite ways (`radiance_cache_along`'s eighths) that this
// update's turn names (the cell's updates modulo 4, and 4 more: by the frame
// instead, a cell lit every second frame would never look half its ways), so
// every way of a cell's surface is explored once in four updates (its clear
// distances, `radiance_cache_holds`), and over those the low half's azimuth
// is covered evenly; rays 2 and 3 are high, an azimuth half each. Jittered
// within its stratum by the cell and the frame.
fn cell_dir(slot: u32, k: u32, n: vec3<f32>) -> vec3<f32> {
    let frame_number = radiance_cache_frame.origin_z.w;
    let seed = frame_hash(slot * 0x9e3779b9u ^ frame_number * 0x85ebca6bu);
    let j = vec2<f32>(f32(frame_hash(seed ^ (k * 0x68e31da4u)) >> 8u), f32(frame_hash(seed ^ (k * 0xb5297a4du + 1u)) >> 8u)) / 16777216.0;
    var u: vec2<f32>;
    if k < 2u {
        // The way's eighth, centred on its axis (`radiance_cache_along`).
        let way = (((cache_life[slot].counts >> 27u) + radiance_cache_mix(slot)) % 4u) + 4u * k;
        u = vec2<f32>(0.5 + 0.5 * j.x, (f32(way) - 0.5 + j.y) / f32(RADIANCE_CACHE_WAYS));
    } else {
        u = vec2<f32>(0.5 * j.x, (f32(k - 2u) + j.y) * 0.5);
    }
    let l = bsdf_cosine_direction(vec2<f32>(u.x, fract(u.y)));
    let t = radiance_cache_tangents(n);
    return normalize(t[0] * l.x + t[1] * l.y + n * l.z);
}

@compute @workgroup_size(64)
fn cache_rays(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let r = id.x;
    let lit = lit_plan(li);
    if r >= lit.x * CACHE_RAYS { return; }
    let slot = cache_list[r / CACHE_RAYS];
    let e = radiance_cache_entries[slot];
    let n = radiance_cache_entry_normal(e);
    let p = radiance_cache_entry_point(e);
    let dir = cell_dir(slot, r % CACHE_RAYS, n);
    let space = (e.key.tag >> 8u) & 0x1ffu;
    // From the cell's point, spreading by its share of the cell's history:
    // its hit reads the cache at the detail the cell's estimate resolves
    // there (and at least the eye angle's), not at the cell's own width,
    // which would key its hits' cells as coarse as itself and mix a
    // surface's parallel layers within them.
    let cone = scene_cone_in_space(scene_ray_cone(0.0, CACHE_SPREAD, RAY_MASK_ALL), space);
    let row = lit.y + r;
    // Off its surface by f32's rounding at the point and by the point's own
    // precision (a 32768th of the cell an axis: up to sqrt(3) / 65536 of the
    // cell from where the hit was), so no ray starts behind it.
    let off = scene_surface_offset(p, 0.0) + radiance_cache_size(e.key.tag & 31u) * 2.65e-5;
    gi_rays[row] = SceneRay(p + radiance_cache_entry_off(e, dir) * off, GI_RAY_REACH, dir, cone);
    gi_hits[row] = SceneHit(0.0, 0u, 0u, 0u);
}

fn lamps_eye() -> vec3<f32> { return gi_trace.eye.xyz; }
fn lamps_space() -> u32 { return gi_trace.info.y; }

// The lamps' rays for the cells lit (`gi_lamps`), after theirs.
@compute @workgroup_size(64)
fn cache_lamps(@builtin(global_invocation_id) id: vec3<u32>) {
    let j = id.x;
    let cells = min(atomicLoad(&cache_plan[CACHE_PLAN_CELLS]), CACHE_CELLS);
    if j >= LAMP_RAYS || cells == 0u || !lamps_any() { return; }
    let row = atomicLoad(&cache_plan[CACHE_PLAN_ROW]) + cells * CACHE_RAYS + j;
    gi_rays[row] = lamp_ray(lamp_choice(j, gi_trace.info.x), texel_sample(gi_trace.info.x, j, 0x3c6ef372u));
    gi_hits[row] = SceneHit(0.0, 0u, 0u, 0u);
}

// One part's fold: its value over a history `n` updates long (0: no value
// yet), its change test (fast, slow, deviation, middle: `life_test`), whether it
// restarts at this update; this frame's update `s`.
//
// The value is the plain mean of the updates since its last restart, at most
// CACHE_HISTORY_MAX of them (`history`, where given) however few the test asks
// for: a cell that meets a lamp's glass with one ray in thousands looks quiet
// to the clamped test, and a mean of the 16 updates that asks for took a
// sixteenth of that ray at once and showed it as a patch for seconds. The
// updates past those asked for are its refreshes: they cost nothing more.
// Weights that depend on the samples bias it (a history cut short after a bright update keeps that
// update and weighs it more; one cut after it forgets it). The change test
// runs on luminance clamped from above (one bright update cannot move it)
// and only chooses to restart at the next update, whose sample the test has
// not seen.
struct Part {
    v: vec3<f32>,
    n: u32,
    test: vec4<f32>,
    restart: bool,
}

// `history`: the updates both the value and the test hold, or 0: the value
// CACHE_HISTORY_MAX, the test what its noise asks for (`part_history`).
fn fold(p: Part, s: vec3<f32>, history: u32) -> Part {
    let l = bsdf_luminance(s);
    if p.n == 0u {
        return Part(s, 1u, vec4<f32>(l, l, 0.0, l), false);
    }
    if p.restart {
        return Part(s, 1u, p.test, false);
    }
    // The test's means over the updates so far (the history's, at most).
    let m = min(p.n + 1u, select(history, part_history(p.test), history == 0u));
    let fast = p.test.x;
    let slow = p.test.y;
    var dev = p.test.z;
    let w = select(l, min(l, fast + CACHE_CLAMP * dev), m > CACHE_DETECT);
    dev += (abs(w - fast) - dev) / f32(m);
    let f = fast + (w - fast) / f32(min(m, CACHE_FAST));
    let sl = slow + (w - slow) / f32(m);
    let middle = p.test.w + (w - p.test.w) / f32(min(m, CACHE_MIDDLE));
    let now = vec4<f32>(f, sl, dev, middle);
    let moved = m > CACHE_DETECT && life_apart(now, 1.0);
    // The level moved: the slow mean starts again at the fast one.
    let test = select(now, vec4<f32>(f, f, dev, f), moved);
    let n = min(p.n + 1u, select(history, CACHE_HISTORY_MAX, history == 0u));
    return Part(p.v + (s - p.v) / f32(n), n, test, moved);
}

// Which way a bounced part whose history is full moves, a share of its light:
// its fast mean less its slow one. Both are means of the same updates, so over
// the cells of a room that holds still they sum to nothing, however noisy a
// cell is. The share is of the slow mean less CACHE_DRIFT_NOISE of the
// difference, whose noise is not the difference's own.
fn bounced_drift(t: vec4<f32>) -> f32 {
    let moved = t.x - t.y;
    let level = t.y - CACHE_DRIFT_NOISE * moved;
    return select(0.0, clamp(moved / level, -1.0, 1.0), level > 0.0);
}

// A workgroup's drifts, added to the plan's once a workgroup.
var<workgroup> w_drift: atomic<i32>;
var<workgroup> w_drifting: atomic<u32>;

@compute @workgroup_size(64)
fn cache_fold(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if li == 0u { atomicStore(&w_drift, 0); atomicStore(&w_drifting, 0u); }
    let lit = lit_plan(li);
    // Nothing answered (a scene loading): the cells keep what they hold.
    if gi_answered[0] != 0u && id.x < lit.x { fold_cell(id.x, lit.y); }
    workgroupBarrier();
    if li != 0u { return; }
    let cells = atomicLoad(&w_drifting);
    if cells == 0u { return; }
    atomicAdd(&cache_plan[PLAN_DRIFT], bitcast<u32>(atomicLoad(&w_drift)));
    atomicAdd(&cache_plan[PLAN_DRIFT_CELLS], cells);
}

// Folds the rays of the frame's lit cell `i` (the lit cells' first is row
// `first_row`) into it.
fn fold_cell(i: u32, first_row: u32) {
    let slot = cache_list[i];
    let e = radiance_cache_entries[slot];
    let life = cache_life[slot];
    var direct = vec3<f32>(0.0);
    var indirect = vec3<f32>(0.0);
    var bounced = vec3<f32>(0.0);
    // How far along the cell's surface its rays found nothing in the way,
    // this update, along each way (`radiance_cache_holds`).
    let normal = radiance_cache_entry_normal(e);
    let leaves = radiance_cache_leaves(e);
    // (0: no ray went low that way this update.)
    var clear = array<f32, RADIANCE_CACHE_WAYS>();
    // A low ray met a surface that lets light through that way (below).
    var clutter = array<bool, RADIANCE_CACHE_WAYS>();
    // A ray that met an inside within a few of its start's offsets started
    // in a solid: the cell's point, kept to a 32768th of its cell, fell behind
    // a surface next to the one it is on (a corner's). Neither it nor its
    // light sample at that point is light arriving at the surface: the update
    // is the mean of the other rays. An inside further out is a surface's
    // back seen from in front of it: dark, and counted.
    let p0 = radiance_cache_entry_point(e);
    let behind = 4.0 * (scene_surface_offset(p0, 0.0) + radiance_cache_size(e.key.tag & 31u) * 2.65e-5);
    var rays = 0u;
    var bounced_rays = 0u;
    for (var k = 0u; k < CACHE_RAYS; k++) {
        let r = i * CACHE_RAYS + k;
        let pending = gi_pending[first_row + r];
        // A leaves' cell's rays go to both sides of the leaf its point is on:
        // one that met an inside went into what lets the light through (a
        // voxel of leaves).
        if pending.t < 0.0 && (leaves || -pending.t < behind) { continue; }
        rays += 1u;
        // A ray that goes low (below 45 degrees over the cell's surface)
        // explores its way: a hit bounds it (a wall standing there), a miss
        // leaves it open. A surface met from its inside bounds it too: a
        // cell seated within a wall (where the wall goes into the ceiling)
        // meets nothing else, and with its ways open it would light the
        // ceiling on both sides of the wall. A ray higher up says nothing of
        // the surface (a ceiling over a floor is no occluder along it). Nor does a hit on
        // the cell's own clutter, which bounded nearly every way in a forest
        // or a meadow a few centimetres from each cell's point and sent the
        // reads there to finer cells (on voxel_craft 60% of the new cells a
        // frame, and a table at its load whatever its size):
        // - relief: a hit within the cell's layer of its plane, farther along
        //   the surface than a layer (a step, a stone: what the slab
        //   prefilters). It says nothing: a ray higher up that way meets a
        //   wall standing there and bounds it, or passes over the relief and
        //   opens it. (Nearer than a layer every low ray meets a wall's foot
        //   within the layer, so such a hit still bounds.)
        // - a surface that lets light through (a leaf, a blade of grass):
        //   the light reaches past it through it, and the cell's rays average
        //   its shade with the rest of the cell's surroundings. It opens a
        //   way no ray has explored yet and otherwise leaves it as it was.
        // The bound is where
        // the plane of the face it met crosses the cell's surface, no farther
        // than the hit: a way is 45 degrees wide, and the hit of a ray off
        // its middle lies past the face's foot (up to 8% for a wall square
        // to the way), where a reader just behind a thin wall stands.
        let dir = cell_dir(slot, k, normal);
        let flat = radiance_cache_along(normal, dir);
        if dot(dir, normal) <= flat.y {
            let w = u32(flat.x);
            var reach = RADIANCE_CACHE_FAR;
            let hit_row = ray_surfaces[first_row + r];
            let layer = radiance_cache_size(e.key.tag & 31u) / f32(RADIANCE_CACHE_LAYERS);
            let met = abs(pending.t);
            let leaf = met > 0.0 && any(surface_transmission(scene_surface_unpack(hit_row)) > vec3<f32>(0.0));
            let relief = met > 0.0 && dot(dir, normal) * met <= layer && flat.y * met > layer;
            let own = leaf || relief;
            clutter[w] = clutter[w] || leaf;
            if met > 0.0 && !own {
                reach = flat.y * met;
                // The face's distance from the point, over how fast that
                // distance changes along the cell's surface.
                let face = scene_surface_face(hit_row);
                let across = length(face - normal * dot(face, normal));
                if across > 1e-3 { reach = min(reach, abs(dot(dir, face)) * met / across); }
            }
            if !own { clear[w] = select(min(clear[w], reach), reach, clear[w] == 0.0); }
        }
        let cell = cell_pending[r];
        var l = scene_unpack_radiance(pending.rest);
        if pending.row != GI_NO_ROW {
            // What the lamps' rays find of it is theirs (below).
            var share = 1.0;
            if cell.share < 1.0 && (cell.way == GI_NO_ROW || any(scene_occlusion_through(shadow_hits[cell.way]) > vec3<f32>(0.0))) { share = cell.share; }
            l += share * scene_unpack_radiance(pending.light) * scene_occlusion_through(shadow_hits[pending.row]);
        }
        indirect += l;
        if cell.bounced != GI_BOUNCED_WAITS {
            bounced += scene_unpack_radiance(cell.bounced);
            bounced_rays += 1u;
        }
        if cell.row != GI_NO_ROW {
            direct += scene_unpack_radiance(cell.light) * scene_occlusion_through(shadow_hits[cell.row]);
        }
        // What the ray met of a sampled light, by its share: the cell's
        // direct light (pi times a cosine ray's radiance is irradiance).
        direct += BSDF_PI * scene_unpack_radiance(cell.emitted);
    }
    // Every ray started in a solid: the cell's point is no longer on a free
    // surface (the surface it was taken on was replaced: terrain streamed in
    // finer, an edit, a finer level of detail). The cell starts again,
    // unseated: no value, its life cleared, its next mark its point.
    if rays == 0u {
        radiance_cache_entries[slot].history = 0u;
        radiance_cache_entries[slot].point = RADIANCE_CACHE_UNSEATED;
        cache_life[slot] = LIFE_NONE;
        return;
    }
    // Cosine-distributed rays: irradiance is pi times their mean radiance;
    // the light samples' parts are irradiance already.
    indirect *= BSDF_PI / f32(rays);
    // What the lamps' rays bring the cell, where its way is free.
    let lamps = cell_pending[i * CACHE_RAYS];
    if lamps.lamps_row != GI_NO_ROW {
        var through = scene_occlusion_through(shadow_hits[lamps.lamps_row]);
        let shade = gi_pending[lamps.lamps_from].rest;
        if shade != GI_NO_ROW { through *= scene_occlusion_through(shadow_hits[shade]); }
        indirect += scene_unpack_radiance(lamps.lamps) * through;
    }
    bounced *= BSDF_PI / f32(max(bounced_rays, 1u));
    direct /= f32(rays);
    let fresh = life.lit == 0u;
    let counts = select(life.counts, 0u, fresh);
    let middles = unpack2x16float(life.middle);
    let d = fold(Part(vec3<f32>(e.direct[0], e.direct[1], e.direct[2]), counts & 0xffu, life_test(life.direct, middles.x), ((counts >> 24u) & 1u) != 0u), direct, 0u);
    let restart = ((counts >> 25u) & 1u) != 0u;
    let n = fold(Part(vec3<f32>(e.indirect[0], e.indirect[1], e.indirect[2]), (counts >> 8u) & 0xffu, life_test(life.indirect, middles.y), restart), indirect, 0u);
    // The bounced part: the light the hits reflect of the cache's own, which
    // follows the cells it reads: the plain mean of its last CACHE_BOUNCED updates,
    // restarting with the indirect part (what lights the cells it reads
    // changed) or with its own change test (those cells still converging:
    // a part whose level moves is not settled).
    var bp = Part(vec3<f32>(e.bounced[0], e.bounced[1], e.bounced[2]), select((counts >> 16u) & 0xffu, 0u, restart), life_test(life.bounced, 1.0), ((counts >> 26u) & 1u) != 0u);
    // A ray whose hit has no cell counts too (`gi_light`: no screen's ray goes
    // there, behind and under things, where it is darker, more often than not):
    // left out of the mean, it counted as bright as the hits the cache holds.
    // One whose hit's cell has its first light to come is left out until then.
    if bounced_rays > 0u {
        bp = fold(bp, bounced, CACHE_BOUNCED);
        if bp.n == CACHE_BOUNCED && !bp.restart {
            atomicAdd(&w_drift, i32(round(bounced_drift(bp.test) * CACHE_DRIFT_ONE)));
            atomicAdd(&w_drifting, 1u);
        }
    }
    let nb = bp.n;
    let b = bp.v;
    // The clear distances. A way explored this update takes the nearer of
    // its ray's bound and what it held grown by CACHE_CLEAR_GROWTH (a way
    // that opened is found clear again within a few explorations); one not
    // explored keeps what it held (it grew between explorations once: a
    // bound 1.3 times its wall's distance three updates in four, and a
    // reader that far past a thin wall read the lit side's cell); one never
    // explored stays unexplored (0: a reader's light holds there only near
    // the cell's point, `radiance_cache_holds`), unless a surface that lets
    // light through opened it (above).
    var kept = array<f32, RADIANCE_CACHE_WAYS>();
    for (var w = 0u; w < RADIANCE_CACHE_WAYS; w++) {
        let old = select(radiance_cache_clear(e, w), 0.0, fresh);
        let grown = min(old * CACHE_CLEAR_GROWTH, RADIANCE_CACHE_FAR);
        if clear[w] == 0.0 {
            kept[w] = select(old, RADIANCE_CACHE_FAR, clutter[w] && old == 0.0);
        } else if old == 0.0 {
            kept[w] = clear[w];
        } else {
            kept[w] = min(grown, clear[w]);
        }
    }
    radiance_cache_entries[slot].history = (radiance_cache_entries[slot].history & 0xffff0000u) | d.n | (n.n << 8u);
    radiance_cache_entries[slot].direct = array<f32, 3>(d.v.x, d.v.y, d.v.z);
    radiance_cache_entries[slot].indirect = array<f32, 3>(n.v.x, n.v.y, n.v.z);
    radiance_cache_entries[slot].bounced = array<f32, 3>(b.x, b.y, b.z);
    radiance_cache_entries[slot].bounced_history = (radiance_cache_entries[slot].bounced_history & 0xffff0000u) | nb;
    radiance_cache_entries[slot].clear = array<u32, 4>(
        pack2x16float(vec2<f32>(kept[0], kept[1])),
        pack2x16float(vec2<f32>(kept[2], kept[3])),
        pack2x16float(vec2<f32>(kept[4], kept[5])),
        pack2x16float(vec2<f32>(kept[6], kept[7])),
    );
    let flags = (u32(d.restart) << 24u) | (u32(n.restart) << 25u) | (u32(bp.restart) << 26u)
        | ((((counts >> 27u) + 1u) & 3u) << 27u);
    cache_life[slot] = CacheLife(radiance_cache_frame.origin_z.w + 1u, d.n | (n.n << 8u) | (nb << 16u) | flags, life_row(d.test), life_row(n.test), life_row(bp.test), life_middle(d.test, n.test));
    atomicAdd(&stats[CACHE_STAT_LIT], 1u);
}
