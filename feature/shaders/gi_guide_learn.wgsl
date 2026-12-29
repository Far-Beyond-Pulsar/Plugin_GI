// What rays tell the guide's cells and what the cells learn of it
// (`gi_guide.wgsl`, whose header says why; README.md, "The guide").
//
// The includer declares `guide: array<GuideCell>` and
// `guide_told: array<GuideTold>` (read_write), and `guide_met(row) -> GuideMet`:
// what the ray of row `row` met.

// What a ray met: where it left from, its way, how far it went (0: nothing a
// place could be; the sky: GUIDE_SKY) and the light it found (a radiance's
// luminance).
struct GuideMet {
    origin: vec3<f32>,
    way: vec3<f32>,
    far: f32,
    radiance: f32,
}

// What a frame tells the cell of the same place in `guide`.
struct GuideTold {
    // The key's hash (0: free; `GuideCell::key` from the end of the frame that
    // made the cell), the last frame a texel used it and its board's key (0: it
    // is one).
    key: atomic<u32>,
    used: atomic<u32>,
    board: atomic<u32>,
    // How many texels, the most one ray brought (f32 bits; told where it is over
    // what the cell's unit falls to by itself), the light of all of them
    // (GUIDE_UNIT) and of those that met no place, and one such ray, drawn by
    // what it brought.
    rays: atomic<u32>,
    most: atomic<u32>,
    light: atomic<u32>,
    bright: atomic<u32>,
    find: atomic<u32>,
    // What was taken from rays for bringing too much (the part of a ray's over
    // GUIDE_TALL units in `tall`, whose steps are GUIDE_TALL times as wide),
    // and what the includer's other samples brought (`guide_tell_beside`).
    over: array<atomic<u32>, 3>,
    tall: array<atomic<u32>, 3>,
    beside: atomic<u32>,
    // What its texels' rays kept (`guide_tell_kept`; GUIDE_UNIT).
    kept: atomic<u32>,
    // Its middle (f32 bits; the frame's space).
    middle: array<atomic<u32>, 3>,
    // Each place's: the light its rays brought (GUIDE_UNIT) and one of them,
    // drawn by what it brought (`guide_draw_word`).
    place_light: array<atomic<u32>, GUIDE_PLACES>,
    place_find: array<atomic<u32>, GUIDE_PLACES>,
}

// The same, one made this frame too.
fn guide_told_find(key: u32) -> u32 {
    for (var k = 0u; k < GUIDE_PROBES; k++) {
        let at = (key + k) % GUIDE_CELLS;
        if atomicLoad(&guide_told[at].key) == key { return at; }
    }
    return GUIDE_NONE;
}

// The cell of key `key`, a free one made its own where there is none.
fn guide_claim(key: u32) -> u32 {
    let held = guide_told_find(key);
    if held != GUIDE_NONE { return held; }
    for (var k = 0u; k < GUIDE_PROBES; k++) {
        let at = (key + k) % GUIDE_CELLS;
        loop {
            let was = atomicCompareExchangeWeak(&guide_told[at].key, 0u, key);
            if was.exchanged || was.old_value == key { return at; }
            if was.old_value != 0u { break; }
        }
    }
    return GUIDE_NONE;
}

// Which cell counts the light of a texel of cell `cell` this frame: it, or its
// board `board` while it has no unit of its own (its first frame, or nothing
// but dark so far: a texel on the move meets new cells every frame, and a find
// not counted would be a dot). Where the board has none either, the cell: it
// counts what is taken alone, and holds it until it can go back.
fn guide_counter(cell: u32, board: u32) -> u32 {
    if guide_new(board) { return cell; }
    if !guide_new(cell) { return cell; }
    return board;
}

// What GUIDE_UNIT stands for in what cell `cell` is told this frame (0: no light
// has been seen anywhere): its unit, and no less than lets it be told of
// GUIDE_TALL times the scene's brightest light. A cell that sees next to nothing
// has the sun's light taken from its first find all the same.
fn guide_steps(cell: u32) -> f32 {
    return max(guide[cell].unit, guide[GUIDE_SCENE].unit / GUIDE_TALL);
}

// Rows a find's word names.
const GUIDE_ROWS: u32 = 1u << 21u;

// A word that is the largest of a frame's with probability proportional to
// `w` (each one's -w / ln u, A-ExpJ; its logarithm in the upper 11 bits, 50
// steps an octave), naming row `row`; `u` in [0, 1).
fn guide_draw_word(w: f32, u: f32, row: u32) -> u32 {
    if w <= 0.0 || row >= GUIDE_ROWS { return 0u; }
    let key = log2(w) - log2(max(-log(max(u, 1e-7)), 1e-7));
    return (u32(clamp((key + 20.0) * 51.0, 1.0, 2047.0)) << 21u) | row;
}

fn guide_set_middle(cell: u32, middle: vec3<f32>) {
    for (var k = 0u; k < 3u; k++) { atomicStore(&guide_told[cell].middle[k], bitcast<u32>(middle[k])); }
}

fn guide_middle(cell: u32) -> vec3<f32> {
    return vec3<f32>(
        bitcast<f32>(atomicLoad(&guide_told[cell].middle[0])),
        bitcast<f32>(atomicLoad(&guide_told[cell].middle[1])),
        bitcast<f32>(atomicLoad(&guide_told[cell].middle[2])),
    );
}

// What cell `cell`'s unit falls to in a frame that brings nothing brighter: the
// brightest of late, a little less each frame.
fn guide_unit_left(cell: u32) -> f32 {
    return guide[cell].unit * (1.0 - 1.0 / GUIDE_FRAMES);
}

fn guide_tell_most(cell: u32, brings: f32) {
    if brings > guide_unit_left(cell) { atomicMax(&guide_told[cell].most, bitcast<u32>(brings)); }
}

// Light `over`, taken from the light `brings` (its luminance) of a sample or of
// a cell's (`guide_keeps`), told to cell `cell`, whose steps are `unit`
// (`guide_steps`, above 0); `u` a draw. And
// what of `brings` is left to tell, in units: `over`'s part past GUIDE_TALL
// is told here.
fn guide_tell_over(cell: u32, unit: f32, brings: f32, over: vec3<f32>, u: f32) -> f32 {
    let taken = light_luminance(over);
    if taken <= 0.0 { return min(brings / unit, GUIDE_TALL); }
    let past = clamp(brings - GUIDE_TALL * unit, 0.0, taken);
    let tall = over * (past / taken);
    for (var k = 0u; k < 3u; k++) {
        if past < taken { atomicAdd(&guide_told[cell].over[k], u32(min((over[k] - tall[k]) / unit, GUIDE_TALL) * GUIDE_UNIT + u)); }
        if past > 0.0 { atomicAdd(&guide_told[cell].tall[k], u32(min(tall[k] / (GUIDE_TALL * unit), GUIDE_TALL) * GUIDE_UNIT + u)); }
    }
    return min((brings - past) / unit, GUIDE_TALL);
}

// What a texel of cell `cell` got beside its rays (`brings`, a luminance, of
// which `over` was taken; the lamps' rays' part of the light): the cell's mean
// holds it, by which a ray brings too much, though no place is found by it.
// `counter`: `guide_counter`'s; `u`: a draw.
fn guide_tell_beside(cell: u32, counter: u32, brings: f32, over: vec3<f32>, u: f32) {
    if !(brings > 0.0) || brings > 3e38 { return; }
    if cell != GUIDE_NONE { guide_tell_most(cell, brings); }
    if counter == GUIDE_NONE { return; }
    let unit = guide_steps(counter);
    if unit <= 0.0 { return; }
    let light = u32(guide_tell_over(counter, unit, brings, over, u) * GUIDE_UNIT + u);
    if counter == cell {
        atomicAdd(&guide_told[cell].beside, light);
    } else {
        guide_tell_most(counter, brings);
        atomicAdd(&guide_told[counter].light, light);
    }
}

// What a ray of row `row` brought (`brings`, a luminance; `over`,
// the light taken from it), one of a texel's that is `part` of its light
// (`first`: the first of them, which counts the texel), told to cell `cell`, the
// one `at` names, and counted by `counter` (`guide_counter`); `place`, the one of
// the guide it was sent by that it went to (`GuideAlong`), `sent` the part of the
// rays that guide's places get, `own` whether it was the cell's (its board's
// otherwise); `u`: two draws; `frame`: this one.
fn guide_tell(cell: u32, counter: u32, at: GuideAt, place: u32, sent: f32, own: bool, brings: f32, over: vec3<f32>, part: f32, first: bool, row: u32, u: vec2<f32>, frame: u32) {
    if !(brings >= 0.0) || brings > 3e38 { return; }
    if cell != GUIDE_NONE {
        guide_tell_most(cell, brings);
        if first && atomicAdd(&guide_told[cell].rays, 1u) == 0u {
            atomicStore(&guide_told[cell].used, frame);
            guide_set_middle(cell, at.middle);
            atomicStore(&guide_told[cell].board, at.board);
        }
    }
    if counter == GUIDE_NONE { return; }
    let unit = guide_steps(counter);
    if unit <= 0.0 { return; }
    let w = guide_tell_over(counter, unit, part * brings, part * over, u.x);
    // (A dim cell's means, by the scene's light, would be chance.)
    if guide[counter].unit <= 0.0 { return; }
    let light = u32(w * GUIDE_UNIT + u.x);
    atomicAdd(&guide_told[counter].light, light);
    if counter != cell {
        guide_tell_most(counter, brings);
        if first { atomicAdd(&guide_told[counter].rays, u32(GUIDE_BOARD_RAY)); }
        return;
    }
    if place < GUIDE_PLACES {
        if own {
            atomicAdd(&guide_told[cell].place_light[place], light);
            atomicMax(&guide_told[cell].place_find[place], guide_draw_word(w, u.y, row));
        }
        return;
    }
    if guide[cell].even < 0.0 || brings * (1.0 - sent) <= GUIDE_BRIGHT * guide[cell].even { return; }
    atomicAdd(&guide_told[cell].bright, light);
    atomicMax(&guide_told[cell].find, guide_draw_word(w, u.y, row));
    let board = guide_claim(at.board);
    if board == GUIDE_NONE { return; }
    atomicStore(&guide_told[board].used, frame);
    guide_set_middle(board, at.board_middle);
    atomicMax(&guide_told[board].find, guide_draw_word(brings, u.y, row));
}

// What a texel's rays kept of late (`kept`, `guide_given`'s), told once a texel to
// the cell that counts its light, `counter`; `u`: a draw.
fn guide_tell_kept(counter: u32, kept: f32, u: f32) {
    if counter == GUIDE_NONE || guide[counter].unit <= 0.0 { return; }
    atomicAdd(&guide_told[counter].kept, u32(min(kept / guide_steps(counter), GUIDE_TALL) * GUIDE_UNIT + u));
}

// Place `k` of cell `cell` made a new one: `at` from the cell's middle, its
// finds' spread, the share it is held to bring and its `held`.
fn guide_place(cell: u32, k: u32, at: vec3<f32>, spread: f32, share: f32, held: u32) {
    guide[cell].places[k].x = at.x;
    guide[cell].places[k].y = at.y;
    guide[cell].places[k].z = at.z;
    guide[cell].places[k].spread = spread;
    guide[cell].places[k].share = share;
    guide[cell].places[k].held = held;
}

// Whether one of cell `cell`'s places is where one at `at`, of `spread`, is.
fn guide_holds(cell: u32, at: vec3<f32>, spread: f32) -> bool {
    for (var k = 0u; k < GUIDE_PLACES; k++) {
        if guide[cell].places[k].share <= 0.0 { continue; }
        let off = at - guide_place_at(cell, k);
        if dot(off, off) <= 2.0 * max(spread, guide[cell].places[k].spread) { return true; }
    }
    return false;
}

// A new place's spread: `m` its find, `brings` the light (an irradiance) held to
// come from it. A source of radiance L that brings E fills E / L of the solid
// angle (its reach r: pi r^2). Its finds then narrow or widen it.
fn guide_first_spread(m: GuideMet, brings: f32) -> f32 {
    let reach = clamp(sqrt(brings / (PI * max(m.radiance, 1e-20))), GUIDE_REACH_LEAST, GUIDE_REACH_MOST) * m.far / guide_margin(1u);
    return 0.5 * reach * reach;
}

// From point `at` to the nearest point of what `m`'s ray went through: light that
// comes through a window comes from many distances, and all its rays cross
// there. (Where they end, a street's near and far houses would make one place of
// the room between them, wide as the street is deep.)
fn guide_off(m: GuideMet, at: vec3<f32>) -> vec3<f32> {
    return m.origin + m.way * clamp(dot(at - m.origin, m.way), 0.0, m.far) - at;
}

// The light taken from cell `cell`'s rays this frame, in units of `one`: all of
// it, and its part that the frame's `light` leaves out (`guide_tell_over`).
struct GuideTook {
    over: vec3<f32>,
    past: f32,
}

fn guide_took(cell: u32, one: f32) -> GuideTook {
    var over: vec3<f32>;
    var tall: vec3<f32>;
    for (var k = 0u; k < 3u; k++) {
        over[k] = one * f32(atomicExchange(&guide_told[cell].over[k], 0u));
        tall[k] = GUIDE_TALL * one * f32(atomicExchange(&guide_told[cell].tall[k], 0u));
    }
    return GuideTook(over + tall, light_luminance(tall));
}

// How far what is taken from cell `cell` goes back by what its rays kept: all of
// it where they keep a GUIDE_TELLS-th of it. Where they keep less, which of them
// kept it is chance.
fn guide_tells(cell: u32) -> f32 {
    return min(GUIDE_TELLS * guide[cell].kept / max(guide[cell].taken, 1e-30), 1.0);
}

// How what was taken from cell `cell`'s texels goes back (`GuideCell::by_own`,
// `alike`): by what the rays of each kept, as far as that tells (`guide_tells`),
// no more than GUIDE_MOST times it, what a ray may bring at most; and the rest to
// all alike.
struct GuideBack {
    by_own: vec3<f32>,
    alike: vec3<f32>,
}

fn guide_back(cell: u32) -> GuideBack {
    let rest = guide_rest(cell);
    let all = light_luminance(rest);
    if all <= 0.0 { return GuideBack(vec3<f32>(0.0), vec3<f32>(0.0)); }
    let kept = guide[cell].kept;
    let part = min(guide_tells(cell), GUIDE_MOST * kept / all);
    return GuideBack(rest * part / max(kept, 1e-30), rest * (1.0 - part));
}

// The part of what is taken from cell `cell` that its board (`board`) owes: all
// but for the finds the cell must have had, at the board's rate, beside
// GUIDE_SURE; none of one that has no steps to count in yet.
fn guide_shared(cell: u32, board: u32) -> f32 {
    if guide_new(board) { return 0.0; }
    return GUIDE_SURE / (guide[cell].held * guide[board].taken / guide[board].unit + GUIDE_SURE);
}

// What cell `cell`'s texels go by: its mean, board `board`'s (GUIDE_NONE: none)
// for GUIDE_PRIOR rays of it, and what both give back. The cell gives all that
// it owes, and the board to the same part of each cell's rays as it is told of
// (`guide_tell_board`): so all that was taken goes back, wherever it was, by
// what each texel's rays kept: a cell in the shade beside a lit one does not take
// the lit one's.
fn guide_blend(cell: u32, board: u32) {
    var back = guide_back(cell);
    var even = guide[cell].mean;
    let share = guide_shared(cell, board);
    if share > 0.0 {
        even = mix(even, guide[board].mean, GUIDE_PRIOR / (guide[cell].held + GUIDE_PRIOR));
        let all = guide_back(board);
        back.by_own += share * all.by_own;
        back.alike += share * all.alike;
    }
    // (Below 0: neither has seen a ray.)
    guide[cell].even = select(even, -1.0, share <= 0.0 && guide[cell].held <= 0.0);
    for (var k = 0u; k < 3u; k++) {
        guide[cell].by_own[k] = back.by_own[k];
        guide[cell].alike[k] = back.alike[k];
    }
}

// Cell `cell`'s means with a frame's rays: `rays` of them, their light, what was
// taken from it, of which `share` is the cell's to give back (the rest its
// board's), and what their texels' rays kept, in all.
fn guide_mean(cell: u32, rays: f32, light: f32, over: vec3<f32>, kept: f32, share: f32) {
    // What its texels had back of it this frame (`guide_given`).
    let back = guide_back(cell);
    let given = back.by_own * kept + back.alike * rays;
    let frames = min(guide[cell].frames + 1u, u32(GUIDE_FRAMES));
    guide[cell].frames = frames;
    guide[cell].rate += (rays - guide[cell].rate) / f32(frames);
    let held = guide[cell].held * (1.0 - 1.0 / GUIDE_FRAMES) + rays;
    guide[cell].held = held;
    guide[cell].mean += (light - guide[cell].mean * rays) / held;
    guide[cell].taken += (light_luminance(over) - guide[cell].taken * rays) / held;
    guide[cell].kept += (kept - guide[cell].kept * rays) / held;
    // (An account, not a mean: a mean of a few frames gives the first finds back
    // many times over.) A frame of more rays or light than most may give back
    // more than is owed: the next pay for it.
    var owed: vec3<f32>;
    for (var k = 0u; k < 3u; k++) {
        guide[cell].owed[k] += share * over[k] - given[k];
        owed[k] = max(guide[cell].owed[k], 0.0) / guide[cell].rate;
    }
    // All of it the next frame, but no more than its texels get (a new cell of
    // few rays would give one of them all of a find back) or what they kept can
    // carry (`guide_back`), or a GUIDE_FRAMES-th: what is owed is missing on the
    // screen.
    let has = guide[cell].kept + light_luminance(guide_rest(cell));
    let gets = guide_gets(max(guide[cell].even, 0.0), has, f32(frames));
    let most = mix(gets, min(gets, GUIDE_MOST * guide[cell].kept), guide_tells(cell));
    let part = clamp(most / max(light_luminance(owed), 1e-30), 1.0 / GUIDE_FRAMES, 1.0);
    for (var k = 0u; k < 3u; k++) { guide[cell].rest[k] = part * owed[k]; }
}

// What cell `cell` tells its board `board` of a frame's rays (`frame`: this
// one): the part the cell has from the board (`guide_shared`). The board's steps
// are the brightest find's thousandth, more than all the light of a dim cell:
// rounded by a draw, or all such cells would tell nothing, or twice what they
// hold.
fn guide_tell_board(cell: u32, board: u32, frame: u32, rays: u32, light: f32, over: vec3<f32>, kept: f32, share: f32) {
    let unit = guide_steps(board);
    let u = frame_unit(frame_hash(frame_hash(cell) ^ frame));
    atomicAdd(&guide_told[board].rays, u32(f32(rays) * share * GUIDE_BOARD_RAY + u));
    atomicAdd(&guide_told[board].kept, u32(min(share * kept / unit, GUIDE_TALL) * GUIDE_UNIT + u));
    let left = guide_tell_over(board, unit, share * light, share * over, u);
    atomicAdd(&guide_told[board].light, u32(left * GUIDE_UNIT + u));
}

// Whether no texel has used cell `cell` (a board: its cells) for GUIDE_AGE
// frames at frame `frame`: it is free then, and nothing it holds is the next
// key's.
fn guide_freed(cell: u32, frame: u32) -> bool {
    if frame - atomicLoad(&guide_told[cell].used) <= GUIDE_AGE { return false; }
    for (var k = 0u; k < GUIDE_PLACES; k++) { guide[cell].places[k].share = 0.0; }
    guide[cell].unit = 0.0;
    guide[cell].mean = 0.0;
    guide[cell].taken = 0.0;
    guide[cell].kept = 0.0;
    guide[cell].held = 0.0;
    guide[cell].rate = 0.0;
    for (var k = 0u; k < 3u; k++) {
        guide[cell].owed[k] = 0.0;
        guide[cell].rest[k] = 0.0;
    }
    guide[cell].frames = 0u;
    atomicStore(&guide_told[cell].board, 0u);
    guide[cell].key = 0u;
    atomicStore(&guide_told[cell].key, 0u);
    return true;
}

// Cell `cell`'s frame: what its texels' rays brought into its places, from
// their finds' rays (`guide_met`), and its board's part of it; `frame`: this
// frame. Every cell learns before any board does (`guide_learn_board`): a
// board that learned while a cell told it would count half of that and lose the
// rest.
fn guide_learn(cell: u32, frame: u32) {
    let key = atomicLoad(&guide_told[cell].key);
    if key == 0u || atomicLoad(&guide_told[cell].board) == 0u || guide_freed(cell, frame) { return; }
    guide[cell].key = key;
    let rays = atomicExchange(&guide_told[cell].rays, 0u);
    if rays == 0u { return; }
    let known = guide[cell].unit > 0.0;
    let most = max(bitcast<f32>(atomicExchange(&guide_told[cell].most, 0u)), guide_unit_left(cell));
    let one = guide_steps(cell) / GUIDE_UNIT;
    let light = one * f32(atomicExchange(&guide_told[cell].light, 0u));
    let took = guide_took(cell, one);
    let find = atomicExchange(&guide_told[cell].find, 0u);
    let bright = one * f32(atomicExchange(&guide_told[cell].bright, 0u));
    let all = light + one * f32(atomicExchange(&guide_told[cell].beside, 0u)) + took.past;
    let kept = one * f32(atomicExchange(&guide_told[cell].kept, 0u));
    guide[cell].unit = most;
    let board = guide_told_find(atomicLoad(&guide_told[cell].board));
    if known {
        let share = guide_shared(cell, board);
        guide_mean(cell, f32(rays), all, took.over, kept, 1.0 - share);
        if share > 0.0 { guide_tell_board(cell, board, frame, rays, all, took.over, kept, share); }
    } else {
        // Its first frame has its brightest alone to tell, and what was taken.
        guide[cell].frames = 1u;
        for (var k = 0u; k < 3u; k++) { guide[cell].owed[k] += took.over[k]; }
    }
    if board != GUIDE_NONE {
        // A board is kept while a cell under it is used.
        atomicStore(&guide_told[board].used, frame);
        atomicMax(&guide_told[board].most, bitcast<u32>(most));
    }
    atomicMax(&guide_told[GUIDE_SCENE].most, bitcast<u32>(most));
    if !known || light <= 0.0 { return; }
    let origin = guide_middle(cell);
    var least = 0u;
    for (var k = 0u; k < GUIDE_PLACES; k++) {
        let brought = one * f32(atomicExchange(&guide_told[cell].place_light[k], 0u));
        let one = atomicExchange(&guide_told[cell].place_find[k], 0u);
        var share = guide[cell].places[k].share;
        if share > 0.0 {
            let held = guide[cell].places[k].held;
            let frames = min((held & 0xffffu) + 1u, u32(GUIDE_FRAMES));
            var finds = held >> 16u;
            share += (brought / light - share) / f32(frames);
            let reach = guide_reach(cell, k, max(length(guide_place_at(cell, k)), 1e-6));
            if share < max(GUIDE_LEAST, GUIDE_EVEN * reach * reach) { share = 0.0; }
            let m = guide_met(one & (GUIDE_ROWS - 1u));
            if one != 0u && m.far > 0.0 {
                finds = min(finds + 1u, u32(GUIDE_FINDS));
                let place = guide_place_at(cell, k);
                let off = guide_off(m, origin + place);
                let by = 1.0 / f32(finds);
                let moved = place + off * by;
                let spread = guide[cell].places[k].spread;
                guide[cell].places[k].x = moved.x;
                guide[cell].places[k].y = moved.y;
                guide[cell].places[k].z = moved.z;
                guide[cell].places[k].spread = spread + (dot(off, off) * (1.0 - by) - spread) * by;
            }
            guide[cell].places[k].held = frames | (finds << 16u);
            guide[cell].places[k].share = share;
        }
        if share < guide[cell].places[least].share { least = k; }
    }
    // A new place, in the room of the one that brings least.
    let share = bright / light;
    if find == 0u || share < max(guide[cell].places[least].share, GUIDE_LEAST) { return; }
    let m = guide_met(find & (GUIDE_ROWS - 1u));
    if m.far <= 0.0 { return; }
    guide_place(cell, least, m.origin + m.way * m.far - origin, guide_first_spread(m, share * guide[cell].mean), share, 1u | (1u << 16u));
}

// Board `cell`'s frame, once every cell has learned: its cells' means, then
// this frame's find, in the room of the oldest.
fn guide_learn_board(cell: u32, frame: u32) {
    let key = atomicLoad(&guide_told[cell].key);
    if key == 0u || atomicLoad(&guide_told[cell].board) != 0u || guide_freed(cell, frame) { return; }
    guide[cell].key = key;
    let one = guide_steps(cell) / GUIDE_UNIT;
    guide[cell].unit = max(bitcast<f32>(atomicExchange(&guide_told[cell].most, 0u)), guide_unit_left(cell));
    let rays = f32(atomicExchange(&guide_told[cell].rays, 0u)) / GUIDE_BOARD_RAY;
    let light = one * f32(atomicExchange(&guide_told[cell].light, 0u));
    let took = guide_took(cell, one);
    let kept = one * f32(atomicExchange(&guide_told[cell].kept, 0u));
    if rays > 0.0 { guide_mean(cell, rays, light + took.past, took.over, kept, 1.0); }
    guide_blend(cell, GUIDE_NONE);
    let find = atomicExchange(&guide_told[cell].find, 0u);
    if find == 0u { return; }
    let m = guide_met(find & (GUIDE_ROWS - 1u));
    let at = m.origin + m.way * m.far - guide_middle(cell);
    // (Of the board's light, what was taken is what no place of a cell's brought.)
    let spread = guide_first_spread(m, max(guide[cell].taken, GUIDE_TRY * guide[cell].mean));
    if m.far <= 0.0 || guide_holds(cell, at, spread) { return; }
    var oldest = 0u;
    for (var k = 0u; k < GUIDE_PLACES; k++) {
        if guide[cell].places[k].share <= 0.0 { oldest = k; break; }
        if frame - guide[cell].places[k].held > frame - guide[cell].places[oldest].held { oldest = k; }
    }
    guide_place(cell, oldest, at, spread, GUIDE_TRY, frame);
}

// The scene's unit (`guide_steps`), once every board has learned by the last
// one: the brightest of the cells'.
fn guide_learn_scene() {
    guide[GUIDE_SCENE].unit = max(bitcast<f32>(atomicExchange(&guide_told[GUIDE_SCENE].most, 0u)), guide_unit_left(GUIDE_SCENE));
}

// Cell `cell` takes what its board was given this frame (all it holds, for a
// cell that just came to be), once every board has learned.
fn guide_take(cell: u32, frame: u32) {
    let key = atomicLoad(&guide_told[cell].board);
    if atomicLoad(&guide_told[cell].key) == 0u || key == 0u || atomicLoad(&guide_told[cell].used) != frame { return; }
    let board = guide_find(key);
    guide_blend(cell, board);
    if board == GUIDE_NONE { return; }
    let over = guide_middle(board) - guide_middle(cell);
    for (var b = 0u; b < GUIDE_PLACES; b++) {
        if guide[board].places[b].share <= 0.0 { continue; }
        if guide[cell].frames > 1u && guide[board].places[b].held != frame { continue; }
        let at = over + guide_place_at(board, b);
        let spread = guide[board].places[b].spread;
        if guide_holds(cell, at, spread) { continue; }
        var least = 0u;
        for (var k = 1u; k < GUIDE_PLACES; k++) {
            if guide[cell].places[k].share < guide[cell].places[least].share { least = k; }
        }
        if guide[cell].places[least].share < GUIDE_TRY { guide_place(cell, least, at, spread, GUIDE_TRY, 1u | (1u << 16u)); }
    }
}
