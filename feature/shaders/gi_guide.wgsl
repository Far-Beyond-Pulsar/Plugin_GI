// Where light comes from in each part of the scene, learned from the gather's
// own rays, and rays sent there (README.md, "The guide").
//
// What a surface gets from a small bright place (a spot the sun reaches
// through a window, the wall behind a lamp) is found by one ray in thousands,
// as many times too bright: a dot, which the denoiser spreads and keeps. All
// the rays that leave one part of a room see much the same places, so between
// them they find each soon and often. The guide keeps, for each such part (a
// cell of the world on one of its six sides), up to GUIDE_PLACES places that
// bring it more than its other light: where each is, how far it reaches and
// the share of the cell's light it brings.
//
// A texel's ray goes to one of them with probability `a` (evenly in the cone
// round it, a place by its share), and by the cosine otherwise. It counts by
// the density of the whole mixture along the way it went (`guide_density`),
// whichever drew it: the mean is what cosine rays alone have, whatever the
// guide holds. No sample of a place is then larger than what it brings over
// its share of the rays.
//
// A cell alone would find each place for itself, a dot a find. So a find goes on
// a board too, one for all the cells of its side within GUIDE_BOARD octaves
// their width: they try what it holds the next frame, and a cell that just came
// to be starts from it. A place that brings a cell nothing is gone from it
// within a few frames.
//
// The first finds of a place are still many times too bright. What one sample
// brings over GUIDE_MOST times what its texel gets (`guide_gets`: by its own
// late frames, so a surface brighter than those round it keeps its light; a
// ray's `guide_most`: by what the cosine's would bring) is taken from it and
// owed to the cell's texels, which have it back as soon as
// they can carry it, each by what it gets: no light is lost or paid twice, none
// is a dot, and what lies in the shade stays there.
//
// What the cells hold and what a frame tells them are two buffers: every texel
// reads the first and none of it is atomic, or a thousand texels would queue for
// one word (DirectX has no atomic load; naga writes one as an exchange).
//
// The includer declares `guide: array<GuideCell>` and
// `guide_told: array<GuideTold>` (read_write).

// Cells the guide holds (a power of two), and those a key is looked for in.
const GUIDE_CELLS: u32 = 8192u;
const GUIDE_PROBES: u32 = 4u;
const GUIDE_PLACES: u32 = 8u;
const GUIDE_NONE: u32 = 0xffffffffu;
// The row after the cells': the whole scene's, of which only the unit is used
// (`guide_steps`).
const GUIDE_SCENE: u32 = GUIDE_CELLS;
// A cell's width over its distance from the eye: a sixteenth of a radian, and no
// less than GUIDE_WIDE texels, so each has some hundred rays a frame and a view
// some thousand cells. In cells of half a radian what was taken from a lit
// surface went to those beside it.
const GUIDE_ANGLE: f32 = 0.0625;
const GUIDE_WIDE: f32 = 24.0;
// Frames a place's share is the mean of at most (the denoiser's history), and
// the finds its middle and reach are.
const GUIDE_FRAMES: f32 = 32.0;
const GUIDE_FINDS: f32 = 16.0;
// A board's width over its cells', an octave count, and the share of a cell's
// light a place it takes from there is held to bring until its rays tell.
const GUIDE_BOARD: i32 = 2;
const GUIDE_TRY: f32 = 0.0625;
// What tells a board's key from that of a cell as wide.
const GUIDE_IS_BOARD: u32 = 1u << 16u;
// Frames a cell no texel uses is kept.
const GUIDE_AGE: u32 = 128u;
// A place is new where a hit brings more than this many times what the cell's
// rays bring in the mean: what the cosine's rays find well needs none.
const GUIDE_BRIGHT: f32 = 4.0;
// A place that brings less of the cell's light than this is none, nor is one
// that brings less than this many times what an even light all round would
// from there: the cosine's rays serve that without noise.
const GUIDE_LEAST: f32 = 0.002;
const GUIDE_EVEN: f32 = 2.0;
// The reach a new place is given, over its distance: a ray in a thousand's
// share of the hemisphere (pi / 1000 = pi r^2). Its finds then narrow or
// widen it.
const GUIDE_REACH: f32 = 0.0316;
// The least reach, over its distance, and the most.
const GUIDE_REACH_LEAST: f32 = 0.002;
const GUIDE_REACH_MOST: f32 = 0.7;
// A place reaches past its finds: by what the corner of an evenly bright square
// lies past them (sqrt(3 / 2), over the reach of an even disc of their spread).
const GUIDE_MARGIN: f32 = 1.2247;
// The fixed point the frame's sums are in, over the cell's brightest find of
// late (each term rounded by a draw, so the sums are right in the mean).
const GUIDE_UNIT: f32 = 1024.0;
// The parts of a ray a board counts in.
const GUIDE_BOARD_RAY: f32 = 256.0;
// The most one sample brings, over what its texel gets in the mean: at the end
// of a full history (GUIDE_FRAMES) an eighth of its light. GUIDE_BRIGHT's, for a
// ray by the same measure (`guide_most`): what is cut is what the guide learns.
const GUIDE_MOST: f32 = 4.0;
// The frames the cell's mean counts for beside a texel's own.
const GUIDE_OWN: f32 = 8.0;
// The most one sample adds to a frame's sums, in the frame's unit (128 such
// fit). A cell that has long found nothing bright finds the sun a million times
// over its unit: what is taken of it is told in steps this many times as wide.
const GUIDE_TALL: f32 = 32768.0;
// The rays a cell's board's mean counts for beside its own: a cell of few rays
// would take one find of a thousand times its mean for its light.
const GUIDE_PRIOR: f32 = 4096.0;
// The finds as bright as the brightest that what was taken from a cell's rays
// must add up to for it to owe half of that itself, and not its board: of fewer
// it would give back more or less than its share, a soft spot.
const GUIDE_SURE: f32 = 64.0;

struct GuidePlace {
    // Its middle, from the cell's.
    x: f32,
    y: f32,
    z: f32,
    // The mean of its finds' squared distances from its middle.
    spread: f32,
    // The share of the cell's light it brings (0: no place).
    share: f32,
    // The frames `share` is the mean of (low 16 bits), and the finds its
    // middle and spread are (high).
    held: u32,
}

// (A board is one too: its places' `held` is the frame each was found in, and
// its sums are its cells', in GUIDE_UNIT.)
struct GuideCell {
    // Its key's hash (0: free).
    key: u32,
    // What GUIDE_UNIT stands for this frame (0: nothing yet), and the frames
    // it has learned from (at most GUIDE_FRAMES).
    unit: f32,
    frames: u32,
    // What a ray's texel gets and what is taken of that, and what the texels
    // say they get (`guide_gets`), all in the mean, the rays they are the means
    // of (a frame's 1 / GUIDE_FRAMES less each frame), and the rays of a frame
    // in the mean.
    mean: f32,
    taken: f32,
    gets: f32,
    held: f32,
    rate: f32,
    // The light taken and not given back yet, and what of it a texel has back
    // this frame.
    owed: array<f32, 3>,
    rest: array<f32, 3>,
    // What the cell's texels go by, with the board's (GUIDE_PRIOR): the mean,
    // and of what was taken the part that goes back by what a texel gets
    // (`guide_gets`), over that, and the part all get alike.
    even: f32,
    by_own: array<f32, 3>,
    alike: array<f32, 3>,
    places: array<GuidePlace, GUIDE_PLACES>,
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
    // What its texels get (`guide_gets`; GUIDE_UNIT).
    gets: atomic<u32>,
    // Its middle (f32 bits; the frame's space).
    middle: array<atomic<u32>, 3>,
    // Each place's: the light its rays brought (GUIDE_UNIT) and one of them,
    // drawn by what it brought (`guide_draw_word`).
    place_light: array<atomic<u32>, GUIDE_PLACES>,
    place_find: array<atomic<u32>, GUIDE_PLACES>,
}

// The cell a texel uses this frame, its key's hash and its middle, and its
// board's.
struct GuideAt {
    key: u32,
    middle: vec3<f32>,
    board: u32,
    board_middle: vec3<f32>,
}

// The key of the cell `q` cells of width 2^`level` from the frame's origin,
// `kind` telling its sides and spaces apart. The origin moves in whole 1024 m
// steps: a cell keeps its key over one where that is a whole number of cells.
fn guide_key(q: vec3<i32>, level: i32, kind: u32) -> u32 {
    let wrap = select(-1, (1024 >> u32(max(level, 0))) * (1 << u32(max(-level, 0))) - 1, level <= 10);
    let k = vec3<u32>(q & vec3<i32>(wrap));
    return max(frame_hash(k.x ^ frame_hash(k.y ^ frame_hash(k.z ^ frame_hash(u32(level + 64) ^ frame_hash(kind))))), 1u);
}

// The cell of surface point `x` (normal `n`, `d` from the eye, where texels are
// `texel` apart over their distance) in coordinate space `space`: the point
// moved by up to half a cell and its width by up to an octave, both drawn
// (`seed`), so no edge between cells shows and the cells round the texels' own
// learn before they are needed.
fn guide_cell_at(x: vec3<f32>, n: vec3<f32>, d: f32, texel: f32, space: u32, seed: u32) -> GuideAt {
    let u = vec4<f32>(frame_hash4(vec4<u32>(seed, 0x9e3779b9u, 0x7f4a7c15u, 0x94d049bbu)) >> vec4<u32>(8u)) / 16777216.0;
    let level = i32(floor(log2(max(d * max(GUIDE_ANGLE, GUIDE_WIDE * texel), 1e-3)) + u.w));
    let size = exp2(f32(level));
    let q = vec3<i32>(floor(x / size + u.xyz - 0.5));
    let a = abs(n);
    var side = select(4u, 5u, n.z < 0.0);
    if a.x >= a.y && a.x >= a.z { side = select(0u, 1u, n.x < 0.0); } else if a.y >= a.z { side = select(2u, 3u, n.y < 0.0); }
    let kind = side + space * 8u;
    let middle = (vec3<f32>(q) + 0.5) * size;
    let wide = size * exp2(f32(GUIDE_BOARD));
    let on = vec3<i32>(floor(middle / wide));
    return GuideAt(
        guide_key(q, level, kind),
        middle,
        guide_key(on, level + GUIDE_BOARD, kind + GUIDE_IS_BOARD),
        (vec3<f32>(on) + 0.5) * wide,
    );
}

// The cell of key `key`, or GUIDE_NONE (one made this frame: none yet).
fn guide_find(key: u32) -> u32 {
    for (var k = 0u; k < GUIDE_PROBES; k++) {
        let at = (key + k) % GUIDE_CELLS;
        if guide[at].key == key { return at; }
    }
    return GUIDE_NONE;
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

// The cell's places as one point sees them.
struct Guide {
    // Each place's way (xyz) and one less its cone's cosine (w; 0: none it
    // sends rays to).
    cones: array<vec4<f32>, GUIDE_PLACES>,
    // Each one's share, and their sum's part of the rays.
    shares: array<f32, GUIDE_PLACES>,
    sum: f32,
    part: f32,
    // `GuideCell`'s (`even` below 0: not known).
    even: f32,
    by_own: vec3<f32>,
    alike: vec3<f32>,
}

fn guide_rest(cell: u32) -> vec3<f32> {
    return vec3<f32>(guide[cell].rest[0], guide[cell].rest[1], guide[cell].rest[2]);
}

// A place's reach over the reach of an even disc of the spread of its `finds`:
// its margin, and how far off its middle, their mean, may be (twice its error).
// What lies past a cone has the cosine's rays alone, one in thousands: a spot
// whose corner did brought a twentieth less than its light for hundreds of
// frames, and dots.
fn guide_margin(finds: u32) -> f32 {
    return GUIDE_MARGIN + sqrt(2.0 / f32(max(finds, 1u)));
}

// How far place `k` of cell `cell` reaches at distance `d`, over that.
fn guide_reach(cell: u32, k: u32, d: f32) -> f32 {
    let far = guide_margin(guide[cell].places[k].held >> 16u) * sqrt(2.0 * max(guide[cell].places[k].spread, 0.0));
    return clamp(far / d, GUIDE_REACH_LEAST, GUIDE_REACH_MOST);
}

// The guide of cell `cell` (GUIDE_NONE: none) as surface point `x` (normal
// `n`) uses it.
fn guide_of(cell: u32, middle: vec3<f32>, x: vec3<f32>, n: vec3<f32>) -> Guide {
    var g: Guide;
    g.even = -1.0;
    if cell == GUIDE_NONE { return g; }
    if guide[cell].frames > 0u { g.even = guide[cell].even; }
    g.by_own = vec3<f32>(guide[cell].by_own[0], guide[cell].by_own[1], guide[cell].by_own[2]);
    g.alike = vec3<f32>(guide[cell].alike[0], guide[cell].alike[1], guide[cell].alike[2]);
    for (var k = 0u; k < GUIDE_PLACES; k++) {
        let share = guide[cell].places[k].share;
        if share <= 0.0 { continue; }
        let to = middle + guide_place_at(cell, k) - x;
        let d = length(to);
        // One behind the surface is another surface's.
        if d <= 1e-6 || dot(to, n) <= 0.0 { continue; }
        let s = guide_reach(cell, k, d);
        g.cones[k] = vec4<f32>(to / d, s * s / (1.0 + sqrt(1.0 - s * s)));
        g.shares[k] = share;
        g.sum += share;
    }
    // A place's rays each bring its share over their part of all: with this,
    // sum + 1/2 times the mean at most, and a cosine ray counts 1 + 2 sum
    // times at most.
    g.part = g.sum / (g.sum + 0.5);
    return g;
}

fn guide_in_cone(cone: vec4<f32>, dir: vec3<f32>) -> bool {
    let off = dir - cone.xyz;
    return cone.w > 0.0 && dot(off, off) <= 2.0 * cone.w;
}

// What a texel gets a frame, which got `level` in the mean of its last `frames`:
// that, the cell's mean counting for GUIDE_OWN frames more. One sample brings
// GUIDE_MOST times it at most: a texel that gets more than its surroundings
// raises its own limit within a few frames.
fn guide_gets(g: Guide, level: f32, frames: f32) -> f32 {
    return mix(g.even, level, frames / (frames + GUIDE_OWN));
}

// The most a ray sent by `g` brings a texel that gets `gets`. The guide leaves
// the cosine 1 - `part` of the rays, so each counts 1 / (1 - `part`) times what
// it would alone (3 at most): the limit is on what it would. By what it counts,
// a wall that fills a sixth of a floor's view, which no cone holds whole, is over
// it with every ray, and too well found to be learned as a place: its colour went
// to all the floor round it.
fn guide_most(g: Guide, gets: f32) -> f32 {
    return GUIDE_MOST * gets / (1.0 - g.part);
}

// The share of a sample's light it keeps (the rest is counted:
// `guide_tell_over`): `brings`, its luminance, `most` its limit.
fn guide_keeps(most: f32, brings: f32) -> f32 {
    return select(1.0, most / brings, brings > most);
}

// Which cell counts the light of a texel of cell `cell` this frame: it, or its
// board `board` while it has no unit of its own (its first frame, or nothing
// but dark so far: a texel on the move meets new cells every frame, and a find
// not counted would be a dot). Where the board has none either, the cell: it
// counts what is taken alone, and holds it until it can go back.
fn guide_counter(cell: u32, board: u32) -> u32 {
    if board == GUIDE_NONE || guide[board].unit <= 0.0 { return cell; }
    if cell != GUIDE_NONE && guide[cell].unit > 0.0 { return cell; }
    return board;
}

// What GUIDE_UNIT stands for in what cell `cell` is told this frame (0: no light
// has been seen anywhere): its unit, and no less than lets it be told of
// GUIDE_TALL times the scene's brightest light. A cell that sees next to nothing
// has the sun's light taken from its first find all the same.
fn guide_steps(cell: u32) -> f32 {
    return max(guide[cell].unit, guide[GUIDE_SCENE].unit / GUIDE_TALL);
}

// The part a texel that gets `gets` has back of what was taken from the cell's.
fn guide_given(g: Guide, gets: f32) -> vec3<f32> {
    return g.by_own * gets + g.alike;
}

// The density (a solid angle) with which a ray of a surface of normal `n`
// goes along unit `dir`.
fn guide_density(g: Guide, n: vec3<f32>, dir: vec3<f32>) -> f32 {
    var density = (1.0 - g.part) * max(dot(n, dir), 0.0) / PI;
    if g.sum <= 0.0 { return density; }
    var cones = g.cones;
    var shares = g.shares;
    for (var k = 0u; k < GUIDE_PLACES; k++) {
        if guide_in_cone(cones[k], dir) { density += g.part * shares[k] / g.sum / (2.0 * PI * cones[k].w); }
    }
    return density;
}

// The place of `g` that `pick` (in [0, 1)) sends a ray to, `u` its place in
// the cone; w 0: the cosine's.
fn guide_draw(g: Guide, pick: f32, u: vec2<f32>) -> vec4<f32> {
    if pick >= g.part { return vec4<f32>(0.0); }
    var cones = g.cones;
    var shares = g.shares;
    var left = pick / g.part * g.sum;
    var chosen = GUIDE_NONE;
    for (var k = 0u; k < GUIDE_PLACES; k++) {
        if shares[k] <= 0.0 { continue; }
        chosen = k;
        if left < shares[k] { break; }
        left -= shares[k];
    }
    if chosen == GUIDE_NONE { return vec4<f32>(0.0); }
    let cone = cones[chosen];
    let less = u.x * cone.w;
    let across = sqrt(max(less * (2.0 - less), 0.0));
    let axis = cone.xyz;
    let side = normalize(cross(select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(axis.y) > 0.9), axis));
    let phi = 2.0 * PI * u.y;
    return vec4<f32>(normalize(side * (across * cos(phi)) + cross(axis, side) * (across * sin(phi)) + axis * (1.0 - less)), 1.0);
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
    let taken = luminance(over);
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

// What a ray of row `row` along `dir` brought (`brings`, a luminance; `over`,
// the light taken from it), one of a texel's that is `part` of its light
// (`first`: the first of them, which counts the texel), told to cell `cell`, the
// one `at` names, and counted by `counter` (`guide_counter`); `g`, the guide it
// was sent by, `own` whether that was the cell's (its board's otherwise); `u`:
// two draws; `frame`: this one. `gets`: `guide_gets`.
fn guide_tell(cell: u32, counter: u32, at: GuideAt, g: Guide, own: bool, dir: vec3<f32>, brings: f32, over: vec3<f32>, part: f32, first: bool, gets: f32, row: u32, u: vec2<f32>, frame: u32) {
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
    if first { atomicAdd(&guide_told[counter].gets, u32(min(gets / unit, GUIDE_TALL) * GUIDE_UNIT + u.y)); }
    if counter != cell {
        guide_tell_most(counter, brings);
        if first { atomicAdd(&guide_told[counter].rays, u32(GUIDE_BOARD_RAY)); }
        return;
    }
    var cones = g.cones;
    for (var k = 0u; k < GUIDE_PLACES; k++) {
        if guide_in_cone(cones[k], dir) {
            if own {
                atomicAdd(&guide_told[cell].place_light[k], light);
                atomicMax(&guide_told[cell].place_find[k], guide_draw_word(w, u.y, row));
            }
            return;
        }
    }
    if guide[cell].even < 0.0 || brings * (1.0 - g.part) <= GUIDE_BRIGHT * guide[cell].even { return; }
    atomicAdd(&guide_told[cell].bright, light);
    atomicMax(&guide_told[cell].find, guide_draw_word(w, u.y, row));
    let board = guide_claim(at.board);
    if board == GUIDE_NONE { return; }
    atomicStore(&guide_told[board].used, frame);
    guide_set_middle(board, at.board_middle);
    atomicMax(&guide_told[board].find, guide_draw_word(brings, u.y, row));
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

fn guide_place_at(cell: u32, k: u32) -> vec3<f32> {
    return vec3<f32>(guide[cell].places[k].x, guide[cell].places[k].y, guide[cell].places[k].z);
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

// What a find's hit is worth as a new place's spread: `far` how far it went.
fn guide_first_spread(far: f32) -> f32 {
    let reach = GUIDE_REACH * far / guide_margin(1u);
    return 0.5 * reach * reach;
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
    return GuideTook(over + tall, luminance(tall));
}

// How what was taken from cell `cell`'s texels goes back (`GuideCell::by_own`,
// `alike`): by what each gets, as much again at most (more would make dots of
// what little some get), and the rest to all alike.
struct GuideBack {
    by_own: vec3<f32>,
    alike: vec3<f32>,
}

fn guide_back(cell: u32) -> GuideBack {
    let rest = guide_rest(cell);
    let taken = luminance(rest);
    if taken <= 0.0 { return GuideBack(vec3<f32>(0.0), vec3<f32>(0.0)); }
    let gets = guide[cell].gets;
    return GuideBack(rest / max(gets, taken), rest * (1.0 - min(gets / taken, 1.0)));
}

// The part of what is taken from cell `cell` that its board (`board`) owes: all
// but for the finds the cell must have had, at the board's rate, beside
// GUIDE_SURE; none of one that has no steps to count in yet.
fn guide_shared(cell: u32, board: u32) -> f32 {
    if board == GUIDE_NONE || guide[board].unit <= 0.0 { return 0.0; }
    return GUIDE_SURE / (guide[cell].held * guide[board].taken / guide[board].unit + GUIDE_SURE);
}

// What cell `cell`'s texels go by: its mean, board `board`'s (GUIDE_NONE: none)
// for GUIDE_PRIOR rays of it, and what both give back. The cell gives all that
// it owes, and the board to the same part of each cell's rays as it is told of
// (`guide_tell_board`): so all that was taken goes back, wherever it was, by
// what each texel gets: a cell in the shade beside a lit one does not take the
// lit one's.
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
// board's), and what their texels get, in all.
fn guide_mean(cell: u32, rays: f32, light: f32, over: vec3<f32>, gets: f32, share: f32) {
    // What its texels had back of it this frame (`guide_given`).
    let back = guide_back(cell);
    let given = back.by_own * gets + back.alike * rays;
    let frames = min(guide[cell].frames + 1u, u32(GUIDE_FRAMES));
    guide[cell].frames = frames;
    guide[cell].rate += (rays - guide[cell].rate) / f32(frames);
    let held = guide[cell].held * (1.0 - 1.0 / GUIDE_FRAMES) + rays;
    guide[cell].held = held;
    guide[cell].mean += (light - guide[cell].mean * rays) / held;
    guide[cell].taken += (luminance(over) - guide[cell].taken * rays) / held;
    guide[cell].gets += (gets - guide[cell].gets * rays) / held;
    // (An account, not a mean: a mean of a few frames gives the first finds back
    // many times over.) A frame of more rays or light than most may give back
    // more than is owed: the next pay for it.
    var owed: vec3<f32>;
    for (var k = 0u; k < 3u; k++) {
        guide[cell].owed[k] += share * over[k] - given[k];
        owed[k] = max(guide[cell].owed[k], 0.0) / guide[cell].rate;
    }
    // All of it the next frame, but no more than its texels get (a new cell of
    // few rays would give one of them all of a find back), or a GUIDE_FRAMES-th:
    // what is owed is missing on the screen.
    let part = clamp(guide[cell].gets / max(luminance(owed), 1e-30), 1.0 / GUIDE_FRAMES, 1.0);
    for (var k = 0u; k < 3u; k++) { guide[cell].rest[k] = part * owed[k]; }
}

// What cell `cell` tells its board `board` of a frame's rays (`frame`: this
// one): the part the cell has from the board (`guide_shared`). The board's steps
// are the brightest find's thousandth, more than all the light of a dim cell:
// rounded by a draw, or all such cells would tell nothing, or twice what they
// hold.
fn guide_tell_board(cell: u32, board: u32, frame: u32, rays: u32, light: f32, over: vec3<f32>, gets: f32, share: f32) {
    let unit = guide_steps(board);
    let u = frame_unit(frame_hash(frame_hash(cell) ^ frame));
    atomicAdd(&guide_told[board].rays, u32(f32(rays) * share * GUIDE_BOARD_RAY + u));
    atomicAdd(&guide_told[board].gets, u32(min(share * gets / unit, GUIDE_TALL) * GUIDE_UNIT + u));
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
    guide[cell].gets = 0.0;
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
// their finds' hits (`guide_met`, the includer's: the point stream row `row`'s
// ray met and how far it went, 0: none), and its board's part of it; `frame`:
// this frame. Every cell learns before any board does (`guide_learn_board`): a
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
    let gets = one * f32(atomicExchange(&guide_told[cell].gets, 0u));
    guide[cell].unit = most;
    let board = guide_told_find(atomicLoad(&guide_told[cell].board));
    if known {
        let share = guide_shared(cell, board);
        guide_mean(cell, f32(rays), all, took.over, gets, 1.0 - share);
        if share > 0.0 { guide_tell_board(cell, board, frame, rays, all, took.over, gets, share); }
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
            if one != 0u && m.w > 0.0 {
                finds = min(finds + 1u, u32(GUIDE_FINDS));
                let place = guide_place_at(cell, k);
                let off = m.xyz - origin - place;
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
    if m.w <= 0.0 { return; }
    guide_place(cell, least, m.xyz - origin, guide_first_spread(m.w), share, 1u | (1u << 16u));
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
    let gets = one * f32(atomicExchange(&guide_told[cell].gets, 0u));
    if rays > 0.0 { guide_mean(cell, rays, light + took.past, took.over, gets, 1.0); }
    guide_blend(cell, GUIDE_NONE);
    let find = atomicExchange(&guide_told[cell].find, 0u);
    if find == 0u { return; }
    let m = guide_met(find & (GUIDE_ROWS - 1u));
    let at = m.xyz - guide_middle(cell);
    let spread = guide_first_spread(m.w);
    if m.w <= 0.0 || guide_holds(cell, at, spread) { return; }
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
