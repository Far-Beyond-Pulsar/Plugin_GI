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
// Some finds are past learning: beside a lamp's own shape a surface is lit a
// million times as bright as the room, over a millimetre. One such ray in all
// of a room's, paid back in full, makes its whole neighbourhood white. So a ray
// counts for no more than an eighth of what all its board's brought of late
// (`guide_worth`): what is not found again and again is chance.
//
// What the cells hold and what a frame tells them are two buffers: every texel
// reads the first and none of it is atomic, or a thousand texels would queue for
// one word (DirectX has no atomic load; naga writes one as an exchange).
//
// This is what a reader needs: the includer declares `guide: array<GuideCell>`.
// What the rays tell the cells and what these learn of it is
// `gi_guide_learn.wgsl`.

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
    // The light of all the rays the cell and its board are the means of
    // (`guide_worth`).
    all: f32,
    places: array<GuidePlace, GUIDE_PLACES>,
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
    all: f32,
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

fn guide_place_at(cell: u32, k: u32) -> vec3<f32> {
    return vec3<f32>(guide[cell].places[k].x, guide[cell].places[k].y, guide[cell].places[k].z);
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
    g.all = guide[cell].all;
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
    g.part = guide_part(g.sum);
    return g;
}

// The part of a surface's rays its places get, which bring `sum` of its light.
// A place's rays each bring its share over their part of all: with this,
// sum + 1/2 times the mean at most, and a ray of the surface's own drawing
// counts 1 + 2 sum times at most.
fn guide_part(sum: f32) -> f32 {
    return sum / (sum + 0.5);
}

// Whether cell `cell` has learned from a frame: until then its texels go by its
// board.
fn guide_learned(cell: u32) -> bool {
    return cell != GUIDE_NONE && guide[cell].frames > 0u;
}

// The guide as surface point `x` (normal `n`) of the cell `cell`, which `at`
// names, uses it.
fn guide_at(at: GuideAt, cell: u32, x: vec3<f32>, n: vec3<f32>) -> Guide {
    if guide_learned(cell) { return guide_of(cell, at.middle, x, n); }
    return guide_of(guide_find(at.board), at.board_middle, x, n);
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

// The share of a sample's light that is taken for light at all: `brings`, its
// luminance, `gets` its texel's (`guide_gets`). One sample is no more of all that
// its part of the scene had of late than of its own texel's
// (GUIDE_MOST / GUIDE_FRAMES), and what a texel keeps is never cut. (No light seen
// yet: any is.)
fn guide_worth(g: Guide, gets: f32, brings: f32) -> f32 {
    let most = max(g.all * GUIDE_MOST / GUIDE_FRAMES, guide_most(g, gets));
    return select(1.0, most / brings, brings > most && most > 0.0);
}

// The share of a sample's light it keeps (the rest is counted:
// `guide_tell_over`): `brings`, its luminance, `most` its limit.
fn guide_keeps(most: f32, brings: f32) -> f32 {
    return select(1.0, most / brings, brings > most);
}

// The part a texel that gets `gets` has back of what was taken from the cell's.
fn guide_given(g: Guide, gets: f32) -> vec3<f32> {
    return g.by_own * gets + g.alike;
}

// The density (a solid angle) with which a surface's ray goes along unit `dir`,
// where the surface's own way of drawing one (a cosine's, a lobe's) has density
// `alone`.
fn guide_density(g: Guide, alone: f32, dir: vec3<f32>) -> f32 {
    var density = (1.0 - g.part) * alone;
    if g.sum <= 0.0 { return density; }
    var cones = g.cones;
    var shares = g.shares;
    for (var k = 0u; k < GUIDE_PLACES; k++) {
        if guide_in_cone(cones[k], dir) { density += g.part * shares[k] / g.sum * guide_cone_density(cones[k]); }
    }
    return density;
}

// The density of a ray sent into `cone`.
fn guide_cone_density(cone: vec4<f32>) -> f32 {
    return 1.0 / (2.0 * PI * cone.w);
}

// The reach of a ray the guide sent to a place: that of the others
// (GI_RAY_REACH), but told from theirs where it meets something. The radiance
// cache measures a cell's direct light at the hits that mark it, which stand
// for all of the cell where they fall as they may. These fall on its brightest
// spot: a whole cell beside a lamp had the light of the millimetre at its glass,
// and what it brought sent the next rays there. They read the cache and mark
// none of it.
const GUIDE_RAY_REACH: f32 = 0.5 * GI_RAY_REACH;

fn guide_sent(ray: SceneRay) -> bool {
    return ray.t_max == GUIDE_RAY_REACH;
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
