// What the points the lamps' rays met send to a surface (`//!use gi_lamps_lit`,
// with `gi_lamps`, whose header says why, and `gi_hit`).

// What point `point`, that a ray of leaf `leaf`'s lamp met (its hit and surface
// `hit` and `surface`, the lamp's light there sampled as `sample`), sends along
// unit `dir` from a surface there of normal `n`, `d2` off, squared: the light
// (`gi_hit_direct`, its lobe no narrower than one of `least_roughness`, as the
// reader's own rays take it) and the cosines over `d2` by which it counts there (0: nothing the lamps'
// rays stand for); `face`, the point's.
struct LampGives {
    light: vec3<f32>,
    cosine: f32,
    face: vec3<f32>,
}

fn lamp_gives(leaf: u32, point: vec3<f32>, dir: vec3<f32>, d2: f32, n: vec3<f32>, hit: SceneHit, surface: SceneSurface, sample: LightSample, least_roughness: f32) -> LampGives {
    var gives = LampGives(vec3<f32>(0.0), 0.0, scene_surface_face(surface));
    // (A light sample at a lamp's hit may be another's.)
    if light_sample_light(sample) != light_tree_nodes[leaf].first || !lamp_near(leaf, point, d2) { return gives; }
    let cosine = dot(n, dir) * abs(dot(gives.face, dir)) / d2;
    if cosine <= 0.0 { return gives; }
    let lit = gi_hit_direct(surface, dir, sample, GI_SIDE_NEAR | GI_SIDE_FAR, least_roughness);
    if !lit.lit { return gives; }
    gives.light = lit.light * scene_way_through(hit, surface);
    gives.cosine = cosine;
    return gives;
}

// That shadow ray, from point `point` of face `face`.
fn lamp_shade_ray(point: vec3<f32>, face: vec3<f32>, sample: LightSample, footprint: f32, space: u32) -> SceneRay {
    return gi_shadow_ray(point, select(-face, face, dot(face, light_sample_dir(sample)) > 0.0), sample, footprint, space);
}
