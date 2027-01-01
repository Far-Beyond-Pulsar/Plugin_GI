// World-space irradiance probes (README.md): the clipmap, a probe's record
// and its rays' directions. Shared by GI's passes and any reader of the
// probes, which bind `frame_gi` (a `GiFrame`).

const GI_LEVELS: u32 = 6u;
const GI_SIDE: u32 = 24u;
const GI_LEVEL_PROBES: u32 = 13824u; // GI_SIDE^3
const GI_PROBES: u32 = 82944u;
const GI_RAYS: u32 = 64u;
// Probes updated a frame at most (`gi_lists`' update list).
const GI_MAX_UPDATES: u32 = 2720u;
// A probe's record in `gi_probes` (words): irradiance / pi as L1 spherical
// harmonics (RGB, half floats in 6 words), its state, its glow (harmonics
// again: the light straight from the surfaces that glow and that light samples
// draw, which the first ones leave out), then its nearness moments (8x8 octahedral texels: the mean and the mean square of the spacing
// over the distance to what its rays met, 0 where they met nothing, as half
// floats).
const GI_PROBE_WORDS: u32 = 77u;
const GI_STATE_WORD: u32 = 6u;
const GI_GLOW_WORD: u32 = 7u;
const GI_MOMENTS_WORD: u32 = 13u;
const GI_MOMENTS_SIDE: u32 = 8u;
// State: bit 0 active (not inside solid ground), bit 1 its first update
// held once for its cells (GI's readiness), bits 8.. the updates it has
// taken (saturating); between them (GI_AWAY_*) how long no surface has read
// it.
const GI_ACTIVE: u32 = 1u;
const GI_HELD_ONCE: u32 = 2u;
// The spacings within which a surface reads a probe: a point's 8 probes are
// at most a cell's diagonal (sqrt(3)) from where it reads them, a fifth of a
// spacing off the surface (`gi_level_irradiance`).
const GI_NEAR_SPACINGS: f32 = 1.94;
// The state's count of a probe no surface reads (4 bits from bit 2): 0 to
// GI_AWAY_UPDATES - 1, its updates in a row that found it inside a solid (it
// takes no weight) or whose rays met nothing within GI_NEAR_SPACINGS; from
// there it is asleep, and the count is its place in the GI_ASLEEP_TURNS turns
// of the schedule it takes one update in (`gi_select`). 8 updates are 512 directions: a surface that shows a
// 512th of the sphere (a third of a spacing wide at the farthest a reader
// is) is met once on average, and one missed still updates, later. An update
// that leaves no doubt counts for GI_AWAY_SURE of them: every ray inside, or
// nothing within twice GI_NEAR_SPACINGS (a wall within GI_NEAR_SPACINGS
// would fill a 60 degree cone of that, a quarter of the rays), so a probe a
// walking camera brings in sleeps on its second turn, not as it leaves.
const GI_AWAY_SHIFT: u32 = 2u;
const GI_AWAY_MASK: u32 = 15u;
const GI_AWAY_UPDATES: u32 = 8u;
const GI_AWAY_SURE: u32 = 4u;
const GI_ASLEEP_TURNS: u32 = 4u;

struct GiLevel {
    // The eye-relative position of the grid's first probe (logical index
    // 0), and the spacing.
    origin: vec4<f32>,
    // The toroidal base: the storage coordinates of logical index 0.
    base: vec4<u32>,
}

struct GiFrame {
    levels: array<GiLevel, 6>,
    // Without an atmosphere, the sky's radiance above the horizon and
    // below it (rgb).
    sky: vec4<f32>,
    ground: vec4<f32>,
    // This frame's ray rotation (a unit quaternion).
    rotation: vec4<f32>,
    // Probes whose turn it is this frame (`gi_select` updates those of them
    // that are awake), probes reset this frame.
    turns: u32,
    reset: u32,
    // 1: the lights a ray meets are sampled at the view's pixels, whose direct
    // light holds them (the frame's `PixelsSampled`); 0: nothing else brings
    // an emitter's light to a pixel, so a pixel takes the probes' glow too.
    pixels_sampled: u32,
    // How much of a frame's budget this frame has (`frame_pace`), at most 1.
    pace: f32,
}

// Probe `index`'s level, and its logical coordinates in its grid.
fn gi_probe_cell(index: u32) -> vec4<u32> {
    let level = index / GI_LEVEL_PROBES;
    let at = index % GI_LEVEL_PROBES;
    let s = vec3<u32>(at % GI_SIDE, (at / GI_SIDE) % GI_SIDE, at / (GI_SIDE * GI_SIDE));
    return vec4<u32>((s + GI_SIDE - frame_gi.levels[level].base.xyz) % GI_SIDE, level);
}

// Probe `index`'s eye-relative position.
fn gi_probe_position(index: u32) -> vec3<f32> {
    let c = gi_probe_cell(index);
    let level = frame_gi.levels[c.w];
    return level.origin.xyz + vec3<f32>(c.xyz) * level.origin.w;
}

// The storage index of logical probe `c` of `level`.
fn gi_probe_index(level: u32, c: vec3<u32>) -> u32 {
    let s = (c + frame_gi.levels[level].base.xyz) % GI_SIDE;
    return level * GI_LEVEL_PROBES + s.x + GI_SIDE * (s.y + GI_SIDE * s.z);
}

// Ray `k` of a probe's set (spherical Fibonacci) turned by quaternion `q`.
fn gi_ray_dir(k: u32, q: vec4<f32>) -> vec3<f32> {
    let i = f32(k) + 0.5;
    let z = 1.0 - 2.0 * i / f32(GI_RAYS);
    let r = sqrt(max(1.0 - z * z, 0.0));
    let phi = i * 2.39996323;
    let d = vec3<f32>(r * cos(phi), r * sin(phi), z);
    return d + 2.0 * cross(q.xyz, cross(q.xyz, d) + q.w * d);
}

// Octahedral mapping of a unit direction to [0, 1]^2 and back.
fn gi_oct_encode(d: vec3<f32>) -> vec2<f32> {
    var p = d.xy / (abs(d.x) + abs(d.y) + abs(d.z));
    if d.z < 0.0 {
        p = (1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    }
    return p * 0.5 + 0.5;
}

fn gi_oct_decode(e: vec2<f32>) -> vec3<f32> {
    let f = e * 2.0 - 1.0;
    var n = vec3<f32>(f, 1.0 - abs(f.x) - abs(f.y));
    if n.z < 0.0 {
        let xy = (1.0 - abs(n.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xy >= vec2<f32>(0.0));
        n = vec3<f32>(xy, n.z);
    }
    return normalize(n);
}

const GI_PI: f32 = 3.14159265;

// L1 spherical harmonics basis at unit direction `d`.
fn gi_sh_basis(d: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(0.282095, 0.488603 * d.y, 0.488603 * d.z, 0.488603 * d.x);
}

fn gi_half2(w: u32) -> vec2<f32> {
    return unpack2x16float(w);
}

// `v` as two half floats, each the nearest (ties to even), for what is blended
// with its own stored value update after update. `pack2x16float` may cut the
// last bits off instead, and does on DirectX 12: the blend then settles about
// 1.5% nearer zero than it should.
fn gi_half2_pack(v: vec2<f32>) -> u32 {
    let bits = pack2x16float(v);
    // The half floats the driver gave and the next ones further from zero.
    let under = abs(v) - abs(unpack2x16float(bits));
    let over = abs(unpack2x16float(bits + 0x00010001u)) - abs(v);
    let odd = (vec2<u32>(bits, bits >> 16u) & vec2<u32>(1u)) == vec2<u32>(1u);
    let next = (under > over) | ((under == over) & odd);
    return bits + select(0u, 1u, next.x) + select(0u, 0x10000u, next.y);
}
