//! GI as a feature: the nodes it adds to preset graphs.
//!
//! The update runs at [`Slot::Geometry`], after the G-buffer phase: every
//! kind has drawn this frame's geometry there (a voxel terrain its cut for
//! this eye, uploads and all), so the tracers its rays meet answer for the
//! frame being drawn, and the probes take this frame's rays before the
//! resolve reads them. Its node holds the whole update: GI's stream's
//! generators (the probes' rays, the radiance cache's), the stream's tracers
//! (`stream::trace`), the hits' light from the cache and the cache rays'
//! light batch, the frame's light choice and the kinds' evaluation of it
//! (`light_samples::sample`), the
//! shadow stream's generator, its tracers, the probes' integration and the
//! cache's fold. GI reads no light kind: what lights its cells comes as
//! light samples. The resolve
//! joins at [`Slot::LightingInputs`], publishing the frame's indirect
//! diffuse: the probes' irradiance, or (the `quality` setting, the primary
//! view) the pixels' gather ([`crate::gather`]) built there first, its rays
//! traced by the same tracers, its signal filtered by the frame's denoiser.
//! Where nothing traces rays (no kind registered a tracer this device runs),
//! neither builds.
//!
//! GI offers the distance at which its indirect diffuse resolves occlusion
//! (`helio_frame_api::lighting::indirect_occlusion`), wherever both nodes
//! build: twice the finest probes' spacing, or with the pixels' gather the
//! distance its rays start off their surface
//! ([`crate::gather::OCCLUSION_START`]: nearer than a block's footprint the
//! near field resolves it at every pixel).
//!
//! The media (fog, smoke) take the probes' light through the frame's
//! `air_light`: GI offers a source ([`GiAirPass`]) wherever the update
//! builds, which joins the graph with the first medium that asks.

use std::sync::Arc;

use helio_feature_api::{
    BuildEnv, Feature, FeatureRegistrar, NodeBuild, NodeDescriptor, ParamDesc,
};
use helio_frame_api::air_light::RegisterAirLight;
use helio_frame_api::lighting::indirect_occlusion::OfferIndirectOcclusion;
use helio_frame_api::lighting::{
    claim_specular_layer, inputs_order, specular_layers, traced_specular, InputsOrder,
    SpecularLayers,
};
use helio_frame_api::rays::{light_samples, stream};
use helio_frame_api::view::view_of;
use helio_frame_api::{FrameNode, Slot};

use crate::reflections::{
    GiReflectApplyPass, GiReflectBouncePass, GiReflectLightPass, GiReflectRaysPass,
    GiReflectResolvePass, GiReflectShadowPass, GiReflectionPorts,
};
use crate::{
    GiAirPass, GiIntegratePass, GiLightPass, GiPass, GiResolvePass, GiResolvePorts, GiSettings,
    GiShadowPass, GiUpdatePorts, RadianceCache, RadianceCacheFold, GI_AIR,
};

/// World-space diffuse GI ([`crate`]).
pub struct GiFeature;

const CATEGORY: &str = "Passes: Lighting";

fn settings(env: &BuildEnv<'_>) -> GiSettings {
    env.setting::<GiSettings>().copied().unwrap_or_default()
}

/// The node names (`helio.pass.<name>`).
const UPDATE: &str = "gi";
const RESOLVE: &str = "gi_resolve";
const REFLECTIONS: &str = "gi_reflections";

/// Probe spacings within which the probes do not hold an occluder: their
/// irradiance at a point blends the probes of its cell, and a probe a
/// spacing off an occluder sees past it; at two spacings every probe of the
/// cell is on the occluder's near side.
const OCCLUSION_SPACINGS: f32 = 2.0;

/// Whether the probes' irradiance reaches the lighting in a graph built in
/// `env`: something traces their rays, the lighting reads it after the
/// resolve (not forward), and the graph builds both nodes.
fn resolves(env: &mut BuildEnv<'_>) -> bool {
    updates(env)
        && inputs_order(env) == InputsOrder::BeforeLighting
        && env.plans(&helio_feature_api::pass_kind(RESOLVE))
}

/// Whether the probes are updated in a graph built in `env`.
fn updates(env: &mut BuildEnv<'_>) -> bool {
    settings(env).enabled
        && env.plans(&helio_feature_api::pass_kind(UPDATE))
        && stream::traced(env) > 0
}

/// The distance GI's indirect diffuse resolves occlusion at in `env`'s
/// graph (module docs), if it builds there.
fn occlusion_distance(env: &mut BuildEnv<'_>) -> Option<f32> {
    if !resolves(env) {
        return None;
    }
    let config = settings(env).config();
    if gathers(env).is_some() {
        return Some(crate::gather::OCCLUSION_START);
    }
    Some(OCCLUSION_SPACINGS * config.finest_spacing as f32)
}

/// The pixels' gather a graph built in `env` runs, if its setting asks: the
/// primary view's (a capture or another view resolves the probes, as
/// before; the gather's kept rays and the denoiser's history are one
/// view's each, and a capture's cost would be the gather's again).
fn gathers(env: &BuildEnv<'_>) -> Option<crate::GatherConfig> {
    settings(env)
        .config()
        .pixels
        .filter(|_| view_of(env).is_primary())
}

fn node(
    name: &str,
    title: &str,
    description: &str,
    build: impl Fn(&mut NodeBuild<'_, '_>) -> Result<(), String> + Send + Sync + 'static,
) -> NodeDescriptor {
    NodeDescriptor::new(
        &format!("helio.pass.{name}"),
        title,
        CATEGORY,
        description,
        build,
    )
    .with_param(ParamDesc::boolean("enabled", "Enabled", true))
}

/// The probes' update (module docs): its passes and the tracers' between
/// them.
fn build_update(build: &mut NodeBuild<'_, '_>) -> Result<(), String> {
    if !settings(build.env).enabled {
        return Ok(());
    }
    if stream::traced(build.env) == 0 {
        log::warn!(
            "GI is off: nothing in this graph traces rays (no kind registered a ray tracer this \
             device runs; meshes need hardware ray queries, which the host opts into)"
        );
        return Ok(());
    }
    let device = build.env.device.clone();
    let config = settings(build.env).config_on(&device);
    let stats = build.env.stats.clone();
    let (rays, shadows) = (
        crate::gi_stream(&config),
        crate::shadow_stream(&config.cache),
    );
    let answers = [rays, shadows].map(|s| stream::answers(build.env, &s));
    let pixels_sampled = light_samples::pixels_sampled(build.env);
    build.graph.add_pass(Box::new(
        GiPass::new(&device, config, &stats, answers[0].clone())
            .with_pixels_sampled(pixels_sampled),
    ));
    // What follows are the update node's private stages: its pins are
    // [`GiUpdatePorts`].
    build.hidden(|build| -> Result<(), String> {
        // The cache's cells take light from the lamps' side too (`gi_lamps.wgsl`):
        // their rays leave from the frame's lamps.
        light_samples::tree(build)?;
        build.graph.add_pass(Box::new(RadianceCache::new(
            &device,
            config.cache,
            &stats,
            rays,
        )));
        stream::trace(build, &rays)?;
        build
            .graph
            .add_pass(Box::new(GiLightPass::new(&device, &config, &stats)));
        light_samples::sample(build, &crate::light_batch(&config.cache))?;
        // The samplers whose lights GI's rays meet answer the cache rays' hits'
        // densities (`gi_light.wgsl`).
        let met = light_samples::pdf(build, &crate::pdf_batch(&config))?;
        build.graph.add_pass(Box::new(GiShadowPass::new(
            &device,
            &config,
            &stats,
            answers[1].clone(),
            met,
        )));
        stream::trace(build, &shadows)?;
        build.graph.add_pass(Box::new(GiIntegratePass::new(
            &device,
            answers.clone(),
            &shadows,
        )));
        build.graph.add_pass(Box::new(RadianceCacheFold::new(
            &device,
            config.cache,
            &stats,
            rays,
            shadows,
            answers,
        )));
        Ok(())
    })?;
    Ok(())
}

impl Feature for GiFeature {
    fn id(&self) -> &'static str {
        "helio.gi"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        // What shader hot reload may swap without rebuilding the graph.
        registrar.swappable::<GiPass>();
        registrar.swappable::<GiLightPass>();
        registrar.swappable::<GiShadowPass>();
        registrar.swappable::<GiIntegratePass>();
        registrar.swappable::<GiResolvePass>();
        registrar.swappable::<RadianceCache>();
        registrar.swappable::<RadianceCacheFold>();
        registrar.swappable::<GiReflectRaysPass>();
        registrar.swappable::<GiReflectBouncePass>();
        registrar.swappable::<GiReflectLightPass>();
        registrar.swappable::<GiReflectShadowPass>();
        registrar.swappable::<GiReflectResolvePass>();
        registrar.swappable::<GiReflectApplyPass>();
        registrar.swappable::<GiAirPass>();
        registrar.indirect_occlusion(Arc::new(occlusion_distance));
        registrar.air_light_source(Arc::new(|build, readers| {
            if !updates(build.env) {
                return Ok(None);
            }
            let pass = GiAirPass::new(build.env.device, readers.clone());
            build.graph.add_pass(Box::new(pass));
            Ok(Some(GI_AIR))
        }));
        registrar.node(
            node(
                UPDATE,
                "GI: Probe Update",
                "Traces this frame's probe rays and the radiance cache's rays and shadow rays \
                 through every kind's tracer, lights the hits from the cache, integrates the \
                 probes and folds the cache's cells. Builds nothing where nothing traces rays.",
                build_update,
            )
            .with_ports::<GiUpdatePorts>()
            .once_per_frame()
            .in_slot(Slot::Geometry, 20),
        );
        registrar.node(
            node(
                RESOLVE,
                "GI: Resolve",
                "The frame's indirect diffuse for the lighting: the probes' irradiance at every pixel, or (the `quality` setting) the pixels' own rays lit from the radiance cache, reused and denoised. Builds nothing where the lighting ran before it (forward) or nothing traces rays.",
                |build| {
                    if !resolves(build.env) {
                        return Ok(());
                    }
                    let gathered = match gathers(build.env) {
                        Some(config) => crate::gather::build(build, config)?
                            .map(|filtered| (filtered, config.block.side())),
                        None => None,
                    };
                    let device = build.env.device.clone();
                    match gathered {
                        // With a gather the resolve reads its textures: its
                        // ports are then not the node's pins.
                        Some((filtered, side)) => build.hidden(|build| {
                            let pass = GiResolvePass::with_gather(&device, filtered, side);
                            build.graph.add_pass(Box::new(pass));
                        }),
                        None => {
                            build.graph.add_pass(Box::new(GiResolvePass::new(&device)));
                        }
                    }
                    Ok(())
                },
            )
            .with_ports::<GiResolvePorts>()
            .in_slot(Slot::LightingInputs, 0),
        );
        registrar.node(
            node(
                REFLECTIONS,
                "GI: Traced Reflections",
                "Rays from the pixels' specular lobes through every kind's tracer, their hits lit from the radiance cache (off-screen and glowing surfaces included), followed on from the reflective surfaces they meet, denoised into an indirect-specular layer the lighting composites; rougher surfaces take the probes' light. Builds nothing where nothing traces rays, for secondary views, or where the lighting does not read specular layers.",
                |build| {
                    let Some(config) = settings(build.env).reflection_config() else {
                        return Ok(());
                    };
                    if !resolves(build.env)
                        || !view_of(build.env).is_primary()
                        || specular_layers(build.env) != SpecularLayers::Read
                    {
                        return Ok(());
                    }
                    if !claim_specular_layer(build.env) {
                        log::warn!(
                            "traced reflections are off: screen-space and planar reflections took every specular layer"
                        );
                        return Ok(());
                    }
                    crate::reflections::build(build, config)?;
                    let traced = traced_specular::of(build.env);
                    traced.set(config.max_roughness);
                    if helio_frame_api::rays::stream::geometry_unseen(build.env) {
                        traced.set_under();
                    }
                    Ok(())
                },
            )
            .with_ports::<GiReflectionPorts>()
            .main_only()
            // After the screen-space publishers: a later layer composites
            // over an earlier one.
            .in_slot(Slot::LightingInputs, 2),
        );
    }
}
