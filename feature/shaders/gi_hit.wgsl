// How GI lights a ray's hit and a ray's miss (`//!use gi_hit`, with
// `frame_sky`, `sky_radiance`, `frame_ray_stream`, `frame_ray_surface`,
// `frame_surface`, `frame_bsdf`, `frame_light_samples`, `frame_radiance_cache`,
// `gi_common`, `gi_sample` and `gi_rays`): the one place GI's readers of a
// stream (the probes' and the cache's rays in `gi_light`, the pixels' rays
// in `gi_gather`) turn a hit into the light it sends back along its ray. A
// shader that opts in binds `frame_gi`, `gi_probes`, `gi_trace`,
// `sky_frame`, `sky_radiance`, `sky_radiance_sampler` and the radiance cache
// under their names.

const PI: f32 = 3.14159265;

// The sky's radiance along unit direction `d` from eye-relative point
// `from_camera` (km): the atmosphere's radiance table there
// (`sky_radiance_eval`, from the eye the sky the sky pass draws); without an
// atmosphere, the flat sky and ground.
fn gi_sky_radiance(from_camera: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    if sky_frame.planet.w < 0.5 { return select(frame_gi.ground.rgb, frame_gi.sky.rgb, d.y >= 0.0); }
    return sky_radiance_eval(from_camera, d);
}

// A side of a hit as the cache holds it (`gi_hit_cell`): its irradiance / pi
// from the lights (`direct`) and from everything else (`indirect`); `found`
// where the cache has light for the hit. Elsewhere the hit is lit on the
// spot (its direct light a light sample of the reader's own), and `indirect`
// is, by why the cache had none (`miss`, RADIANCE_CACHE_MISS_*):
// - the cell's own where its rays have not explored the way to the hit yet
//   (it holds a value; whether something along its surface stands between
//   its point and the hit is known within a few of its updates);
// - the probes' irradiance at the hit where the cell is new or not claimed
//   yet (the probes take in what their rays meet, never the lights' own
//   light: DDGI's recursion), `waiting` where it is held without a value (a
//   scene starting, the eye somewhere new);
//   as far as they hold the hit: one hidden from all but a tenth of the probes
//   about it (GI_LEVEL_MIN_VISIBLE) takes that much less, not the few
//   survivors' light in full;
// - none where every cell that could answer holds its light past an
//   occluder (`radiance_cache_miss_stays`): the probes
//   cannot tell an occluder's two sides apart (they see the point from both
//   sides of a thin wall, a sheet, a contact), and that state lasts as long
//   as the cells do. What is lost is the indirect light of a hit beside an
//   occluder thinner than an eighth of its surface's cell; the direct light
//   stays exact.
struct GiHitCell {
    direct: vec3<f32>,
    indirect: vec3<f32>,
    found: bool,
    waiting: bool,
    miss: u32,
    // The read went to a cell finer than the surface's level (past an
    // occluder the surface's cell met, a surface turned away from it).
    finer: bool,
    // The ray's footprint is finer than the cache cell that answered it,
    // so direct light must be sampled at the hit rather than taken from
    // the coarser cell.
    fine: bool,
    // The read's mark claimed a new cell.
    claimed: bool,
    // The updates `direct` is the mean of (0: not known).
    samples: u32,
    // `indirect` is the probes', not a cell's.
    probes: bool,
}

// The probes' irradiance / pi at eye-relative hit `at` with normal `n`, as far
// as they hold it, without their glow: the reader's own light sample brings
// the surfaces that glow, as it brings the lights.
fn gi_hit_probes(at: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let held = gi_irradiance_on(at, n, n, true, false);
    return held.rgb * held.a;
}

// The cache at eye-relative hit `at` on the side of unit `side` (normal `n`)
// in space `space`, for a ray `footprint` wide there: read and marked with
// one find a level (`radiance_cache_read_mark`) when `mark`, read alone
// otherwise. `filtered`: the found light blended across the surface's cells
// (`radiance_cache_filtered`), for a reader that shows single hits. `leaf`:
// light passes through the hit's surface, whose cell is the leaves'.
fn gi_hit_cell(at: vec3<f32>, side: vec3<f32>, n: vec3<f32>, space: u32, footprint: f32, mark: bool, leaf: bool, filtered: bool) -> GiHitCell {
    let p = at + gi_trace.eye.xyz;
    var c: RadianceCacheIrradiance;
    if mark { c = radiance_cache_read_mark(p, side, space, footprint, leaf); } else { c = radiance_cache_read(p, side, space, footprint, leaf); }
    if filtered { c = radiance_cache_filtered(p, side, space, leaf, c); }
    let finer = radiance_cache_present() && c.level < radiance_cache_read_level(p, footprint, leaf);
    let fine = c.found && radiance_cache_footprint_level(footprint) < i32(c.level);
    if c.found { return GiHitCell(c.direct / PI, c.indirect / PI, true, false, RADIANCE_CACHE_MISS_NONE, finer, fine, false, c.history.x, false); }
    if c.miss == RADIANCE_CACHE_MISS_UNEXPLORED { return GiHitCell(vec3<f32>(0.0), c.indirect / PI, false, false, c.miss, finer, false, false, 0u, false); }
    if radiance_cache_miss_stays(c.miss) { return GiHitCell(vec3<f32>(0.0), vec3<f32>(0.0), false, false, c.miss, finer, false, false, 0u, false); }
    // Waiting: the cell the read went to is in the cache (this mark's claim,
    // or an earlier one) and has no value yet. A key the hash turned away
    // (both buckets full, the new cells' queue full: ABSENT) waits on
    // nothing.
    let waiting = c.miss == RADIANCE_CACHE_MISS_NEW;
    return GiHitCell(vec3<f32>(0.0), gi_hit_probes(at, n), false, waiting, c.miss, finer, false, c.claimed, 0u, true);
}

// The sides of a hit (`GiHitLight::own`, `gi_hit_direct`): the one its ray
// met (the surface's normal turned toward the ray) and the far one.
const GI_SIDE_NEAR: u32 = 1u;
const GI_SIDE_FAR: u32 = 2u;
// The near side's specular lobe alone: a highlight on a side whose diffuse
// light the cache answers.
const GI_SIDE_LOBE: u32 = 4u;

// What a hit sends back along its ray of the cache's light (`gi_hit_light`):
// `reflected`, what it reflects diffusely of the irradiance on the side its
// ray met and lets through of its far side's; `probed`, the probes' irradiance / pi
// where it stands in for the near side's, and `unlit`, how much it reflects of
// that (`reflected` holds none of it); `emitted`, what it emits; `waiting`, a
// side that does took the probes' while its cell is new (`GiHitCell`);
// `own`, the sides whose direct light the reader takes from a light sample
// of its own (`gi_hit_direct`; GI_SIDE_*).
struct GiHitLight {
    reflected: vec3<f32>,
    probed: vec3<f32>,
    unlit: vec3<f32>,
    emitted: vec3<f32>,
    waiting: bool,
    own: u32,
    // The near side's `GiHitCell::miss`, `finer` and `claimed`.
    miss: u32,
    finer: bool,
    claimed: bool,
    // The near side's direct cache irradiance / pi when found and not fine;
    // `direct_own` when direct light must come from the caller's own light sample.
    direct: vec3<f32>,
    direct_own: bool,
    // The near side's indirect irradiance / pi, 1 in w where the cache lit it.
    indirect: vec4<f32>,
    // The lights' irradiance (a luminance) known to arrive at the hit's sides, and
    // the samples it is the mean of (0: not known), for a light sample of the
    // reader's own (`light_query_known`).
    arrives: f32,
    samples: u32,
}

// The light a hit at eye-relative `at` sends back along its ray's unit
// direction `dir` (`footprint` wide there: the cache's level it reads,
// `radiance_cache_level_at`): surface `surface` (a stream's row) lit by the
// cache on the side the ray met, plus its transmission share of the far
// side's cell (two-sided leaves), and what it emits (`gi_hit_cell`). It
// reflects the near side's light by its base colour, a Lambertian stand-in
// for the whole surface (a metal's specular light too, as Lumen folds
// specular into its diffuse bounce), or, for a reader that takes the
// specular lobe apart (`specular_apart`: a reflection's hit), by its diffuse
// lobe's reflectance alone (`bsdf_diffuse_reflectance`: none for a metal).
// Where
// the cache has no light for a side, the hit is lit on the spot: its
// indirect light by why (`GiHitCell`) and, for
// a reader that lights such a side itself (`own_light`), its own light
// sample for the direct (the side is in `own`). A side's direct light is
// none for `indirect_only` (the reader lights every side itself). The near
// side's cell is claimed and marked where `mark` (the screen's reader: the
// pixels' gather, or the probes where there is none); the far side's is
// read, never marked (`filtered`: both as `gi_hit_cell` says):
// the hit is on the side its ray met, and behind it may be the inside of
// what lets light through (a voxel of leaves: a cell seated there would
// start its rays in it). The far side's cells are the ones rays from that
// side make.
fn gi_hit_light(at: vec3<f32>, dir: vec3<f32>, footprint: f32, surface: SceneSurface, space: u32, indirect_only: bool, own_light: bool, mark: bool, filtered: bool, specular_apart: bool) -> GiHitLight {
    let face = scene_surface_face(surface);
    let s = bsdf_facing(scene_surface_unpack(surface), face, -dir);
    let side = select(face, -face, dot(face, dir) > 0.0);
    let cos_o = max(dot(s.normal, -dir), 0.0);
    let refl = select(bsdf_directional_albedo(s, cos_o), bsdf_diffuse_reflectance(s, cos_o), specular_apart);
    let through = bsdf_through_reflectance(s, cos_o);
    let dark = all(refl == vec3<f32>(0.0));
    // A side that reflects nothing diffusely claims no cell for it (a metal
    // in a reflection).
    let leaf = any(through > vec3<f32>(0.0));
    let front = gi_hit_cell(at, side, s.normal, space, footprint, mark && !(specular_apart && dark), leaf, filtered && !dark);
    let direct_irrad = select(vec3<f32>(0.0), front.direct, !indirect_only && front.found && !front.fine);
    let direct_own = !indirect_only && (!front.found || front.fine);
    var lit = GiHitLight(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), s.emissive, front.waiting && !dark, 0u, front.miss, front.finer, front.claimed, direct_irrad, direct_own, vec4<f32>(front.indirect, select(0.0, 1.0, front.found)), PI * light_luminance(front.direct), front.samples);
    if !dark {
        let direct = select(vec3<f32>(0.0), front.direct, !indirect_only && !front.fine);
        if front.probes {
            lit.probed = front.indirect;
            lit.unlit = refl;
        } else {
            lit.reflected = refl * (front.indirect + direct);
        }
        if own_light && (!front.found || (!indirect_only && front.fine)) { lit.own |= GI_SIDE_NEAR; }
    }
    if leaf {
        let back = gi_hit_cell(at, -side, -s.normal, space, footprint, false, leaf, filtered);
        if back.found {
            let direct = select(vec3<f32>(0.0), back.direct, !indirect_only && !back.fine);
            lit.reflected += through * (back.indirect + direct);
        }
        if own_light && (!back.found || (!indirect_only && back.fine)) {
            lit.own |= GI_SIDE_FAR;
        }
        lit.arrives += PI * light_luminance(back.direct);
        lit.samples = min(lit.samples, back.samples);
        lit.waiting = lit.waiting || back.waiting;
    }
    return lit;
}

// A hit's direct light from one light sample (`frame_light_samples`) on its
// sides `sides` (GI_SIDE_*): by the surface's BSDF on the side its ray met (its
// normal's, turned toward the ray); from behind, the surface's share of it through
// (two-sided leaves). `light` before its shadow ray, which leaves from `side`
// (the face turned toward the light's side); `lit` false where the sample
// gives those sides nothing.
//
// The specular lobe is evaluated toward the light, not spread over the
// hemisphere as the cache's light is (which comes from all round, where one
// is as good as the other). A lamp lights what holds it from straight on: a
// metal shade or a varnished panel throws that light back at the lamp, and
// sent out evenly it was a third of the first bounce of a room lit so, in
// every corner the lamps do not reach.
//
// The lobe is no narrower than one of `least_roughness`. What a smooth one shows
// of a lamp (a caustic) one ray in thousands finds, as many times too bright. A
// pixel's ray takes the surface's own (0): the limit on a ray's light
// (`guide_keeps`) holds such a find and shares it out, and a widened lobe sends
// light where it never goes, 6% more of a bar's first bounce. A cell of the cache
// and a probe have no such limit: the find would light all that reads them for as
// long as their histories hold (a room of metal walls, twice as uneven). Theirs
// is GI_PATH_ROUGHNESS.
struct GiHitDirect {
    light: vec3<f32>,
    side: vec3<f32>,
    lit: bool,
}

// The least roughness of a hit's lobe in what a cell or a probe holds: a path
// regularized (Kaplanyan and Dachsbacher, "Path Space Regularization", 2013)
// keeps its light and gives it to the rays about it. Cycles does by "Filter
// Glossy": alpha no less than sqrt(1 - pdf) / 2 after a ray of density pdf, 0.44
// for the cosine's in the mean (2 / 3 pi).
const GI_PATH_ROUGHNESS: f32 = 0.666;

fn gi_hit_direct(surface: SceneSurface, dir: vec3<f32>, sample: LightSample, sides: u32, least_roughness: f32) -> GiHitDirect {
    return gi_hit_direct_with(surface, dir, sample, sides, 0.0, least_roughness);
}

// `gi_hit_direct` for a reader that traces `traced_spec_share` of the hit's
// specular light with a ray of its own: the sample gives the rest.
fn gi_hit_direct_with(surface: SceneSurface, dir: vec3<f32>, sample: LightSample, sides: u32, traced_spec_share: f32, least_roughness: f32) -> GiHitDirect {
    var d = GiHitDirect(vec3<f32>(0.0), vec3<f32>(0.0), false);
    if !light_sample_found(sample) { return d; }
    let face = scene_surface_face(surface);
    let s = bsdf_facing(scene_surface_unpack(surface), face, -dir);
    let near_face = select(face, -face, dot(face, dir) > 0.0);
    let towards = light_sample_dir(sample);
    let radiance = light_sample_radiance(sample);
    let through = surface_transmission(s);
    // Seen from behind (a point a lamp's ray met, from a surface past it): a
    // sheet that lets no light through shows its back, which this light, on
    // its face, does not reach.
    if dot(face, dir) > 0.0 && all(through <= vec3<f32>(0.0)) { return d; }
    let cosine = dot(s.normal, towards);
    if cosine > 0.0 && (sides & (GI_SIDE_NEAR | GI_SIDE_LOBE)) != 0u {
        let cos_o = max(dot(s.normal, -dir), 0.0);
        var wide = s;
        wide.roughness = max(s.roughness, least_roughness);
        d.light = (1.0 - traced_spec_share) * bsdf_eval_specular(bsdf_prepare(wide, -dir), towards) * radiance;
        if (sides & GI_SIDE_NEAR) != 0u { d.light += bsdf_diffuse_reflectance(s, cos_o) * radiance * cosine / PI; }
        // A directional share wraps past the leaf's edge: the part of it that
        // light in front gives, where the far side is the reader's to light
        // (the cache's far side has it in `bsdf_through_reflectance`).
        if (sides & GI_SIDE_FAR) != 0u && surface_transmission_directional(s) > 0.0 {
            let lobe = bsdf_through_light(s, -dir, towards, cosine);
            d.light += bsdf_prepare(s, -dir).through * lobe / PI * radiance;
        }
        d.side = near_face;
    } else if any(through > vec3<f32>(0.0)) && cosine < 0.0 && (sides & GI_SIDE_FAR) != 0u {
        // The frame BSDF's lobe through a thin two-sided surface: an even
        // glow is the same from everywhere, a directional share is not.
        let wo = select(s.normal, -dir, surface_transmission_directional(s) > 0.0);
        d.light = bsdf_eval(s, wo, towards) * radiance;
        d.side = -near_face;
    }
    d.lit = any(d.light > vec3<f32>(0.0));
    return d;
}

// The frame statistics of a reader's hits (`gi.hits.<reader>.<state>`,
// `crate::hit_stats`): the near side's RADIANCE_CACHE_MISS_* (0 lit by the
// cache), then GI_HIT_FAR_OWN (a far side lit by the reader's own light
// sample), GI_HIT_FINER (the near side's read went finer than its
// surface's level), GI_HIT_CLAIMED (its mark claimed a new cell: the
// readers' share of the cache's new cells) and GI_HIT_CLAIMED_FINER (a new
// cell finer than the surface's level).
const GI_HIT_STATES: u32 = 9u;
const GI_HIT_FAR_OWN: u32 = 5u;
const GI_HIT_FINER: u32 = 6u;
const GI_HIT_CLAIMED: u32 = 7u;
const GI_HIT_CLAIMED_FINER: u32 = 8u;

// A shadow ray from the surface at frame point `p`, leaving it on the side of
// unit `side`, toward a light sample (a directional light: as far as GI's
// rays reach), as wide as `width` with no spread (it stands for that patch of
// surface).
fn gi_shadow_ray(p: vec3<f32>, side: vec3<f32>, sample: LightSample, width: f32, space: u32) -> SceneRay {
    let cone = scene_cone_in_space(scene_ray_cone(width, 0.0, RAY_MASK_ALL), space);
    return light_occlusion_ray(p, side, light_sample_dir(sample), light_sample_distance(sample), GI_RAY_REACH, cone);
}
