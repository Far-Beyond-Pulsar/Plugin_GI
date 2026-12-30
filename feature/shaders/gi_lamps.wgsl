// The lamps' side of a surface's rays (README.md, "What a lamp lights close
// by"; `//!use gi_lamps`, with `frame_ray_stream`, `frame_bsdf`, `frame_hash`,
// `frame_light_samples`, `frame_light_records`, `frame_light_tree` and
// `gi_rays`): shared by the pixels' gather and the radiance cache's cells. What
// a point a lamp lit sends is `gi_lamps_lit`'s. The includer binds the
// frame's light tree (`light_tree_nodes`, `light_tree_leaves`,
// `light_tree_info`) and says where the eye is (`lamps_eye() -> vec3<f32>`, in
// the frame's space) and in which coordinate space the rays go (`lamps_space()
// -> u32`).
//
// What a lamp lights within its own reach (the box it hangs under, the wall
// it is on, the ceiling over a bulb) is small, and can be thousands of times
// brighter than all else: light falls off as 1 / d^2 with the distance d to a
// lamp. A surface's ray meets that patch once in thousands, and brings back a
// value as many times too large: a bright dot in the gather, which the denoiser
// spreads and keeps, and in a cell of the cache, that every ray which meets it
// reads, a pool of light for seconds. In a nave lit by chandeliers under their
// boxes such hits were 26% of the bounced light.
//
// From the lamp the patch is most of what there is: a few rays from the
// frame's lamps, their directions even over what each lights (`lamp_ray`),
// find such patches with the density per area
//     q(y) = P(lamp) cos_y / (omega d^2)
// for a lamp that sends its light into the solid angle omega: the same 1/d^2.
// A surface weighs LAMPS_WEIGHED of them as samples of its own light, beside
// its own rays, whose density at y is p(y) = cos_x cos_y / (pi r^2) each. Both
// bring the light that lamp sends y and y sends on, so each is weighed by the
// balance heuristic (Veach) over the two: where the lamp is near, the lamps'
// rays stand for it; elsewhere the surface's own. The sum has the mean either
// alone has, and no sample of it is larger than pi times what y sends, or
// 1 / q times it.
//
// A lamp with an extent (a glowing bulb's mesh) sends its rays from the ball
// round it, as if from its middle: d is from there, inside the ball q is
// none, and what the lamp gives y is a light sample's, with a shadow ray of
// its own. That a ray from the middle reaches y no longer follows from y
// being lit, so a surface's own hit asks (`lamp_way`), and only where it
// matters: near the lamp, seen from the surface (`lamp_near`).

// The lamps' rays a frame, of the gather and of the cache each
// (`gather::LAMP_RAYS`), and how many of them a surface weighs.
const LAMP_RAYS: u32 = 128u;
const LAMPS_WEIGHED: u32 = 4u;

// A lamp's leaf in the light tree and the probability it is drawn with; 0:
// none.
struct LampChoice {
    leaf: u32,
    probability: f32,
}

// How near a lamp a point must be, squared, against its distance to the
// surface, squared, for the lamp's rays to stand for it where the lamp has an
// extent: one ray in 32 of the surface's finds a patch no wider than that, once
// in the denoiser's history.
const LAMP_NEAR: f32 = 1.0 / 32.0;

// Whether the frame has lamps to send rays from.
fn lamps_any() -> bool {
    return light_tree_info.finite > 0u;
}

// The middle of leaf `n`'s lamp (xyz) and the radius of the ball round it.
fn lamp_ball(n: LightTreeNode) -> vec4<f32> {
    return vec4<f32>(0.5 * (n.lo + n.hi), 0.5 * length(n.hi - n.lo));
}

fn lamp_has_extent(n: LightTreeNode) -> bool {
    return (light_record_flags(n.info) & LIGHT_RECORD_DELTA) == 0u;
}

// What node `n` weighs in the choice of a lamp: its power as it falls off
// toward the camera, so the rays go to the lamps the view is among; no more
// than from a metre away, so one beside the camera leaves the others theirs.
fn lamp_weight(n: LightTreeNode) -> f32 {
    if !(n.power > 0.0) || (light_record_flags(n.info) & LIGHT_RECORD_INFINITE) != 0u
        || !light_tree_sees_space(lamps_space(), n.spaces) { return 0.0; }
    let ball = lamp_ball(n);
    let to = ball.xyz - lamps_eye();
    return n.power / max(dot(to, to), max(ball.w * ball.w, 1.0));
}

// A lamp drawn with `u` in [0, 1).
fn lamp_choose(u: f32) -> LampChoice {
    if light_tree_info.finite == 0u { return LampChoice(0u, 0.0); }
    var at = light_tree_info.root;
    var left = u;
    var probability = 1.0;
    // As deep as the choice over the tree goes (`light_tree_probability`).
    for (var level = 0u; level < 128u; level++) {
        let n = light_tree_nodes[at];
        if (n.second & LIGHT_TREE_LEAF) != 0u { break; }
        let first = lamp_weight(light_tree_nodes[n.first]);
        let sum = first + lamp_weight(light_tree_nodes[n.second]);
        if !(sum > 0.0) { return LampChoice(at, 0.0); }
        let share = first / sum;
        if left < share {
            at = n.first;
            probability *= share;
            left = min(left / share, 0.99999994);
        } else {
            at = n.second;
            probability *= 1.0 - share;
            left = clamp((left - share) / (1.0 - share), 0.0, 0.99999994);
        }
    }
    return LampChoice(at, select(0.0, probability, lamp_weight(light_tree_nodes[at]) > 0.0));
}

// The probability `lamp_choose` draws leaf `leaf` with.
fn lamp_probability(leaf: u32) -> f32 {
    if !(lamp_weight(light_tree_nodes[leaf]) > 0.0) { return 0.0; }
    var probability = 1.0;
    var child = leaf;
    for (var level = 0u; level < 128u; level++) {
        let parent = light_tree_nodes[child].parent;
        if parent == LIGHT_TREE_NONE { break; }
        let n = light_tree_nodes[parent];
        let a = lamp_weight(light_tree_nodes[n.first]);
        let b = lamp_weight(light_tree_nodes[n.second]);
        probability *= select(b, a, n.first == child) / max(a + b, 1e-30);
        child = parent;
    }
    return probability;
}

// The leaf of light `light` of the frame (LIGHT_TREE_NONE: none).
fn lamp_leaf(light: u32) -> u32 {
    if light_id_sampler(light) == 0u || light_tree_info.finite == 0u { return LIGHT_TREE_NONE; }
    let record = light_tree_record(light_id_sampler(light), light_id_local(light));
    if record >= light_tree_info.records { return LIGHT_TREE_NONE; }
    return light_tree_leaves[record];
}

// The cosine of the widest angle from its axis lamp `n` sends light at: the
// cone its normals span and its emission past them.
fn lamp_cone(n: LightTreeNode) -> f32 {
    let cos_o = light_record_cos_o(n.cones);
    let cos_e = light_record_cos_e(n.cones);
    if cos_o <= -1.0 || (light_record_flags(n.info) & LIGHT_RECORD_TWO_SIDED) != 0u { return -1.0; }
    let angle = acos(clamp(cos_o, -1.0, 1.0)) + acos(clamp(cos_e, -1.0, 1.0));
    return select(cos(angle), -1.0, angle >= BSDF_PI);
}

// The density per area with which the lamps' rays a surface weighs find point
// `y`, whose face's normal is `face`, from the lamp of leaf `leaf`.
fn lamp_density(leaf: u32, y: vec3<f32>, face: vec3<f32>) -> f32 {
    let n = light_tree_nodes[leaf];
    let ball = lamp_ball(n);
    let from_lamp = y - ball.xyz;
    let d2 = dot(from_lamp, from_lamp);
    if d2 <= ball.w * ball.w { return 0.0; }
    let dir = from_lamp / sqrt(max(d2, 1e-12));
    let cone = lamp_cone(n);
    if dot(scene_unpack_unit(n.axis), dir) < cone { return 0.0; }
    return f32(LAMPS_WEIGHED) * lamp_probability(leaf) * abs(dot(face, dir)) / (2.0 * BSDF_PI * (1.0 - cone) * max(d2, 1e-12));
}

// Whether the rays of leaf `leaf`'s lamp stand for point `y` as a surface
// `r2` (squared) away gets its light.
fn lamp_near(leaf: u32, y: vec3<f32>, r2: f32) -> bool {
    let n = light_tree_nodes[leaf];
    let from_lamp = y - lamp_ball(n).xyz;
    return !lamp_has_extent(n) || dot(from_lamp, from_lamp) < LAMP_NEAR * r2;
}

// Lamp ray `j`'s lamp in the frame whose seed is `seed`: even over the
// frame's rays.
fn lamp_choice(j: u32, seed: u32) -> LampChoice {
    let shift = frame_unit(frame_hash(seed ^ 0x5bd1e995u));
    return lamp_choose(min((f32(j) + shift) / f32(LAMP_RAYS), 0.99999994));
}

// The lamps' ray that sends `choice`, `u` in the unit square: from the lamp,
// evenly over the directions it sends light in.
fn lamp_ray(choice: LampChoice, u: vec2<f32>) -> SceneRay {
    if choice.probability <= 0.0 { return SceneRay(vec3<f32>(0.0), 0.0, vec3<f32>(0.0, 1.0, 0.0), 0u); }
    let n = light_tree_nodes[choice.leaf];
    let ball = lamp_ball(n);
    let cone = lamp_cone(n);
    let z = mix(1.0, cone, u.x);
    let across = sqrt(max(1.0 - z * z, 0.0));
    let axis = scene_unpack_unit(n.axis);
    let side = normalize(cross(select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(axis.y) > 0.9), axis));
    let dir = normalize(side * (across * cos(2.0 * BSDF_PI * u.y)) + cross(axis, side) * (across * sin(2.0 * BSDF_PI * u.y)) + axis * z);
    // As wide as its share of the lamp's directions.
    let spread = sqrt(2.0 * BSDF_PI * (1.0 - cone) / f32(LAMP_RAYS));
    return SceneRay(
        ball.xyz + ball.w * dir,
        min(n.range, GI_RAY_REACH),
        dir,
        scene_cone_in_space(scene_ray_cone(ball.w * spread, spread, RAY_MASK_ALL), lamps_space()),
    );
}

// The density `along` (a solid angle) of a ray along unit `dir`, per area at the
// point it meets (normal `m`), `d2` its distance squared.
fn density_there(along: f32, m: vec3<f32>, dir: vec3<f32>, d2: f32) -> f32 {
    return along * abs(dot(m, dir)) / max(d2, 1e-12);
}

// The question what light arrives where a lamps' ray `ray` that chose leaf
// `leaf` met a surface of face `face`, `t` away; `key` its random number.
fn lamp_query(leaf: u32, ray: SceneRay, t: f32, face: vec3<f32>, u: vec2<f32>, key: u32) -> LightQuery {
    let n = light_tree_nodes[leaf];
    let point = ray.origin + ray.dir * t;
    let footprint = scene_ray_footprint(ray, t);
    // One with an extent is sampled as any light is; one without has one point.
    if lamp_has_extent(n) { return light_query_bounced(light_query_point(point, footprint, face, true, u, key, scene_ray_space(ray))); }
    return light_query_bounced(light_query_at(point, footprint, face, true, n.first, 0u, scene_ray_space(ray)));
}

// Whether what lamp `leaf` gives the point its ray met waits on a shadow ray:
// one with an extent's is from the point of it sampled (`sample`).
fn lamp_shaded(leaf: u32, sample: LightSample) -> bool {
    let n = light_tree_nodes[leaf];
    return lamp_has_extent(n) && light_sample_found(sample) && light_sample_light(sample) == n.first;
}

// The way from point `p` of face `face` to lamp `leaf`'s ball: whether the
// lamp's rays reach it.
fn lamp_way(leaf: u32, p: vec3<f32>, face: vec3<f32>, space: u32) -> SceneRay {
    let ball = lamp_ball(light_tree_nodes[leaf]);
    let off = scene_surface_offset(p, 0.0);
    let o = p + face * select(-off, off, dot(face, ball.xyz - p) > 0.0);
    let to = ball.xyz - o;
    return SceneRay(o, max(length(to) - ball.w, 1e-4), normalize(to),
        scene_cone_in_space(scene_ray_cone(0.0, 0.0, RAY_MASK_ALL), space));
}

// The way from `o`, off a surface, to point `point` of what a lamp lit.
fn lamp_to(o: vec3<f32>, point: vec3<f32>, footprint: f32, space: u32) -> SceneRay {
    let to = point - o;
    return SceneRay(o, max(length(to) - 2.0 * scene_surface_offset(point, 0.0), 1e-4), normalize(to),
        scene_cone_in_space(scene_ray_cone(footprint, 0.0, RAY_MASK_ALL), space));
}
