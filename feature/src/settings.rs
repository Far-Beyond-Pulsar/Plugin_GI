//! GI's settings: what a renderer config carries for it
//! (`RendererConfig::features`) and the node builds read, and their host
//! description ([`GI`], as `helio_settings` describes the renderer's):
//! engines build their settings UI from it and read the values back
//! through it.

use helio_frame_api::denoise::TraceBlock;
use helio_settings::{choice, integer, number, pick, toggle, Choice, Group, Resolved, Value};
use helio_settings::{following, quality_preset};

use crate::cache::{CacheConfig, DEFAULT_CELL_ANGLE, DEFAULT_RAYS, DEFAULT_SLOTS_LOG2};
use crate::gather::GatherConfig;
use crate::reflections::{ReflectionConfig, MAX_REFLECTION_BOUNCES};
use crate::GiConfig;

/// What GI's indirect diffuse at a pixel is ([`GiSettings::quality`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GiQuality {
    /// The probes' irradiance, interpolated at every pixel: no rays of the
    /// pixels' own (the cheapest; no detail finer than the probes'
    /// spacing).
    Probes,
    /// The pixels' gather: one ray to each block of `block` internal pixels,
    /// lit from the radiance cache, reused across frames and neighbours,
    /// denoised; the probes where it has no light yet.
    Pixels(TraceBlock),
}

impl GiQuality {
    /// The default: the pixels' gather at one ray a 4x4 block, the cheapest
    /// gather, which halved the cathedral's per-pixel error against the
    /// reference path tracer (rendering.md, "Indirect diffuse at a pixel":
    /// the measured cost and error of each).
    pub const DEFAULT: Self = Self::Pixels(TraceBlock::Sixteen);

    /// The setting's value (`quality` in [`GI`]).
    pub fn key(self) -> &'static str {
        match self {
            Self::Probes => "probes",
            Self::Pixels(TraceBlock::Sixteen) => "pixels_16",
            Self::Pixels(TraceBlock::Four) => "pixels_4",
            Self::Pixels(TraceBlock::One) => "pixels_1",
        }
    }

    /// The quality a setting's value names.
    pub fn from_key(key: &str) -> Option<Self> {
        QUALITIES
            .iter()
            .map(|c| c.value)
            .zip([
                Self::Probes,
                Self::Pixels(TraceBlock::Sixteen),
                Self::Pixels(TraceBlock::Four),
                Self::Pixels(TraceBlock::One),
            ])
            .find(|(value, _)| *value == key)
            .map(|(_, q)| q)
    }
}

/// Traced reflections ([`GiSettings::reflections`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReflectionQuality {
    /// No reflection rays: the lighting's environment probes alone.
    Off,
    /// A ray to each 2x2 block of internal pixels, denoised.
    Half,
    /// A ray a pixel, denoised.
    Full,
}

impl ReflectionQuality {
    pub const DEFAULT: Self = Self::Half;

    /// The block of pixels a ray stands for, or `None` when off.
    pub fn block(self) -> Option<TraceBlock> {
        match self {
            Self::Off => None,
            Self::Half => Some(TraceBlock::Four),
            Self::Full => Some(TraceBlock::One),
        }
    }

    /// The setting's value (`reflections` in [`GI`]).
    pub fn key(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Half => "half",
            Self::Full => "full",
        }
    }

    /// The quality a setting's value names.
    pub fn from_key(key: &str) -> Option<Self> {
        [Self::Off, Self::Half, Self::Full]
            .into_iter()
            .find(|q| q.key() == key)
    }
}

/// [`ReflectionQuality`]'s choices, cheapest first.
const REFLECTIONS: &[Choice] = &[
    choice("off", "Off"),
    choice("half", "Traced, a ray in 4 pixels"),
    choice("full", "Traced, every pixel"),
];

/// The roughest surface that traces a reflection ray by default: past it the
/// lobe is wide enough that the probes' light along it stands for it (the
/// blend to the probes starts at three quarters of this).
pub const DEFAULT_REFLECTION_ROUGHNESS: f32 = 0.5;
/// Default number of candidate light-tree samples evaluated by weighted RIS
/// per pixel-gather hit before casting 1 shadow ray.
pub const DEFAULT_PIXEL_HIT_SAMPLES: u32 = 4;

/// The rays a reflection's path goes on with by default after the pixel's own:
/// none, as each costs up to another ray a traced pixel; a host that wants
/// reflections within reflections asks for them.
pub const DEFAULT_REFLECTION_BOUNCES: u32 = 0;

/// [`GiQuality`]'s choices, cheapest first.
const QUALITIES: &[Choice] = &[
    choice("probes", "Probes only"),
    choice("pixels_16", "Pixels' rays, 1 in 16"),
    choice("pixels_4", "Pixels' rays, 1 in 4"),
    choice("pixels_1", "Pixels' rays, every pixel"),
];

/// GI's settings (a renderer config's `features`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GiSettings {
    /// Whether GI builds at all. Off, nothing traces, and lighting takes its
    /// ambient term as without the plugin.
    pub enabled: bool,
    /// The finest probes' spacing (metres), or `None` for the default
    /// ([`crate::DEFAULT_FINEST_SPACING`], half a metre: rooms, pillars and
    /// furniture, a clipmap reaching 192 m around the eye). A host over open
    /// ground sets a coarser one (1 m: 384 m).
    pub probe_spacing: Option<f32>,
    /// The radiance cache's slots, as a power of two (12 to 24), or `None`
    /// for the default ([`DEFAULT_SLOTS_LOG2`]: 2^18, 40.5 MiB). A larger
    /// cache holds more cells before the least recently read give way; a frame's work
    /// follows the cells in use, not the slots.
    pub cache_slots_log2: Option<u32>,
    /// The most rays a frame the radiance cache spends lighting its cells, or
    /// `None` for the default ([`DEFAULT_RAYS`]). It lights by need (new
    /// cells, changed ones, a refresh, those still converging) up to this: a
    /// larger cap converges a moving view's cells sooner; a settled scene
    /// spends the refresh alone.
    pub cache_rays: Option<u32>,
    /// The radiance cache's cells' angle seen from the eye, milliradians (5
    /// to 500), or `None` for the slots' own (`CacheConfig::eye_angle`,
    /// 40 mrad at the default slots): a cell is about that share of its
    /// distance wide. Finer cells hold finer
    /// light for more cells in use (more slots, more of the budget).
    pub cache_cell_angle: Option<u32>,
    /// What the indirect diffuse at a pixel is: the probes', or the pixels'
    /// gather at a ray budget ([`GiQuality`]).
    pub quality: GiQuality,
    /// Candidate light-tree samples evaluated by weighted RIS per pixel-gather
    /// hit before casting 1 shadow ray (1 to 16, default 4).
    pub pixel_hit_samples: u32,
    /// Traced reflections ([`crate::reflections`]).
    pub reflections: ReflectionQuality,
    /// The roughest surface that traces a reflection ray (0.1 to 1).
    pub reflection_roughness: f32,
    /// The rays a reflection's path goes on with after the pixel's own, from
    /// surfaces smooth enough to trace (0 to [`MAX_REFLECTION_BOUNCES`]).
    pub reflection_bounces: u32,
    /// Whether a reflection ray's hit that the last frame showed takes that
    /// pixel's lit colour (README.md, "Reflections").
    pub reflection_screen_hits: bool,
}

impl Default for GiSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            probe_spacing: None,
            cache_slots_log2: None,
            cache_rays: None,
            cache_cell_angle: None,
            quality: GiQuality::DEFAULT,
            pixel_hit_samples: DEFAULT_PIXEL_HIT_SAMPLES,
            reflections: ReflectionQuality::DEFAULT,
            reflection_roughness: DEFAULT_REFLECTION_ROUGHNESS,
            reflection_bounces: DEFAULT_REFLECTION_BOUNCES,
            reflection_screen_hits: true,
        }
    }
}

impl GiSettings {
    /// What traced reflections trace, or `None` when off.
    pub fn reflection_config(&self) -> Option<ReflectionConfig> {
        self.reflections.block().map(|block| ReflectionConfig {
            block,
            max_roughness: self.reflection_roughness.clamp(0.1, 1.0),
            bounces: self.reflection_bounces.min(MAX_REFLECTION_BOUNCES),
            screen_hits: self.reflection_screen_hits,
        })
    }

    /// The configuration these settings ask for, as far as `device` can hold it.
    pub fn config_on(&self, device: &wgpu::Device) -> GiConfig {
        let asked = self.config();
        let cache = asked.cache.within(&device.limits());
        if cache != asked.cache {
            log::warn!(
                "GI's radiance cache has 2^{} slots and not 2^{}: this graphics device binds no \
                 larger buffer",
                cache.slots.ilog2(),
                asked.cache.slots.ilog2()
            );
        }
        GiConfig { cache, ..asked }
    }

    /// The configuration these settings ask for.
    pub fn config(&self) -> GiConfig {
        GiConfig {
            finest_spacing: self
                .probe_spacing
                .map_or(crate::DEFAULT_FINEST_SPACING, f64::from),
            cache: CacheConfig::new(
                self.cache_slots_log2.unwrap_or(DEFAULT_SLOTS_LOG2),
                self.cache_rays.unwrap_or(DEFAULT_RAYS),
                self.cache_cell_angle.unwrap_or(DEFAULT_CELL_ANGLE),
            ),
            pixels: match self.quality {
                GiQuality::Probes => None,
                GiQuality::Pixels(block) => Some(GatherConfig {
                    block,
                    hit_samples: self.pixel_hit_samples.clamp(1, 16),
                }),
            },
        }
    }
}

/// GI's host settings: a host lists it with its other settings groups.
pub static GI: Group = Group {
    key: "gi",
    title: "Global Illumination",
    description: "World-space diffuse GI: the probe clipmap and the radiance cache, traced by \
                  every kind's ray tracer (a voxel terrain's walk; meshes with hardware ray \
                  queries, which the host must enable on its device: its hardware ray query \
                  opt-in)",
    settings: &[
        toggle(
            "enabled",
            "Global Illumination",
            "Global Illumination",
            true,
            "Light bounced between surfaces, and traced reflections. Off, nothing is traced and \n             surfaces take the ambient light alone",
        ),
        number(
            "probe_spacing",
            "GI Probe Spacing",
            "Global Illumination",
            (0.0, 8.0, 0.25),
            0.0,
            "Metres between the finest GI probes (each coarser level doubles it); 0: the \
             default, 0.5 m (open ground wants 1 m)",
        ),
        integer(
            "radiance_cache_slots",
            "Radiance Cache Size",
            "Global Illumination",
            (0, 24),
            0,
            "The radiance cache's slots as a power of two (12 to 24, about 162 bytes a slot; a \
             larger cache holds finer cells), as far as the graphics device can bind it; 0: the \
             default, 2^18 (40.5 MiB)",
        ),
        integer(
            "radiance_cache_rays",
            "Radiance Cache Rays",
            "Global Illumination",
            (0, 1 << 20),
            0,
            "The most rays a frame the radiance cache spends lighting surfaces, by need (1024 \
             up; more converge a moving view's cells sooner); 0: the default, 32768",
        ),
        integer(
            "radiance_cache_cell_angle",
            "Radiance Cache Cell Angle",
            "Global Illumination",
            (0, 500),
            0,
            "How wide the radiance cache's cells are seen from the eye, in milliradians (5 to \
             500; a cell is that share of its distance wide: finer cells hold finer bounce \
             light for more cells in use); 0: the slots' own (40 at the default size)",
        ),
        following(quality_preset!(Text: "probes", "pixels_16", "pixels_16", "pixels_4"), pick(
            "quality",
            "GI Quality",
            "Global Illumination",
            QUALITIES,
            "pixels_16",
            "Indirect diffuse at a pixel: the probes' (cheapest), or rays from the pixels \
             themselves (one a block of 16, 4 or every pixel), lit from the radiance cache \
             and denoised: contact detail and occlusion the \
             probes cannot resolve",
        )),
        following(quality_preset!(Number: 2.0, 3.0, 4.0, 8.0), integer(
            "pixel_hit_samples",
            "Pixel Hit Light Samples",
            "Global Illumination",
            (1, 16),
            DEFAULT_PIXEL_HIT_SAMPLES as i64,
            "Candidate light-tree samples evaluated by weighted RIS per pixel-gather hit before \
             casting one shadow ray",
        )),
        following(quality_preset!(Text: "off", "half", "half", "full"), pick(
            "reflections",
            "Traced Reflections",
            "Reflections",
            REFLECTIONS,
            "half",
            "Reflections traced through every kind's ray tracer, their hits lit from the radiance \
             cache, off-screen and glowing surfaces included, then denoised",
        )),
        number(
            "reflection_max_roughness",
            "Reflection Roughness Limit",
            "Reflections",
            (0.1, 1.0, 0.05),
            0.5,
            "The roughest surface that traces a reflection ray; rougher surfaces take the GI \
             probes' light",
        ),
        integer(
            "reflection_bounces",
            "Reflection Bounces",
            "Reflections",
            (0, MAX_REFLECTION_BOUNCES as i64),
            DEFAULT_REFLECTION_BOUNCES as i64,
            "How many more rays a reflection follows from the reflective surfaces it meets, so \
             they show what they reflect; past the last, they take the GI probes' light. Each \
             costs up to another ray a traced pixel",
        ),
        toggle(
            "reflection_screen_hits",
            "Reflect On-Screen Surfaces",
            "Reflections",
            true,
            "A reflection of a surface the screen showed takes its lit colour from the last \
             frame: as sharp and as fully lit as on screen, reflections and glow in it included, \
             and cheaper than lighting the hit. Its glints are the ones the camera saw. Off, \
             every hit is lit from the radiance cache",
        ),
    ],
};

impl GiSettings {
    /// The settings `settings` (of [`GI`]) hold.
    pub fn from_settings(settings: &Resolved) -> Self {
        debug_assert!(std::ptr::eq(settings.group(), &GI));
        let mut held = Self::default();
        for setting in GI.settings {
            held.set(setting.key, settings.get(setting.key));
        }
        held
    }

    /// These settings with a run's choices over them: `choice(key)` is the
    /// text an A/B run gives [`GI`]'s setting `key`, or `None` to keep the
    /// host's (`helio_settings::Group::choices`: a text the setting does not
    /// take panics). An example reads its environment through this, so no
    /// host lists GI's settings.
    pub fn with_choices(mut self, choice: impl Fn(&str) -> Option<String>) -> Self {
        for (key, value) in GI.choices(choice) {
            self.set(key, &value);
        }
        self
    }

    /// Sets the field [`GI`]'s setting `key` holds to `value` (a value of
    /// that setting's kind): the one place a key meets its field.
    fn set(&mut self, key: &str, value: &Value) {
        let kind = || -> ! { panic!("gi.{key} does not hold {value:?}") };
        let flag = || value.bool().unwrap_or_else(|| kind());
        let number = || value.number().unwrap_or_else(|| kind());
        let optional = || value.optional().unwrap_or_else(|| kind());
        let text = || value.text().unwrap_or_else(|| kind());
        match key {
            "enabled" => self.enabled = flag(),
            "probe_spacing" => self.probe_spacing = optional().map(|m| m as f32),
            "radiance_cache_slots" => self.cache_slots_log2 = optional().map(|n| n as u32),
            "radiance_cache_rays" => self.cache_rays = optional().map(|n| n as u32),
            "radiance_cache_cell_angle" => self.cache_cell_angle = optional().map(|n| n as u32),
            "quality" => self.quality = GiQuality::from_key(text()).unwrap_or(GiQuality::DEFAULT),
            "pixel_hit_samples" => self.pixel_hit_samples = (number() as u32).clamp(1, 16),
            "reflections" => {
                self.reflections =
                    ReflectionQuality::from_key(text()).unwrap_or(ReflectionQuality::DEFAULT)
            }
            "reflection_max_roughness" => self.reflection_roughness = number() as f32,
            "reflection_bounces" => self.reflection_bounces = number() as u32,
            "reflection_screen_hits" => self.reflection_screen_hits = flag(),
            other => panic!("gi has no setting `{other}`"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_runs_choices_go_over_the_hosts() {
        let chosen = GiSettings::default().with_choices(|key| match key {
            "quality" => Some("probes".into()),
            "radiance_cache_cell_angle" => Some("80".into()),
            "reflections" => Some("off".into()),
            _ => None,
        });
        assert_eq!(chosen.quality, GiQuality::from_key("probes").unwrap());
        assert_eq!(chosen.cache_cell_angle, Some(80));
        assert_eq!(chosen.reflections, ReflectionQuality::Off);
        assert_eq!(
            GiSettings::default().with_choices(|_| None),
            GiSettings::default()
        );
        // A host's values the run does not name stay the host's.
        let host = GiSettings {
            probe_spacing: Some(4.0),
            ..Default::default()
        };
        let chosen = host.with_choices(|key| (key == "enabled").then(|| "false".into()));
        assert_eq!(
            chosen,
            GiSettings {
                enabled: false,
                ..host
            }
        );
    }

    #[test]
    fn host_defaults_are_the_default_settings() {
        assert_eq!(
            GiSettings::from_settings(&GI.defaults()),
            GiSettings::default()
        );
    }

    #[test]
    fn every_reflection_quality_has_its_choice() {
        for q in [
            ReflectionQuality::Off,
            ReflectionQuality::Half,
            ReflectionQuality::Full,
        ] {
            assert_eq!(ReflectionQuality::from_key(q.key()), Some(q));
        }
        let config = GiSettings::default().reflection_config().unwrap();
        assert_eq!(config.block, TraceBlock::Four);
        assert_eq!(config.max_roughness, DEFAULT_REFLECTION_ROUGHNESS);
        assert_eq!(config.bounces, DEFAULT_REFLECTION_BOUNCES);
        let chosen = GiSettings::default()
            .with_choices(|key| (key == "reflection_bounces").then(|| "3".into()));
        assert_eq!(chosen.reflection_config().unwrap().bounces, 3);
        let off = GiSettings {
            reflections: ReflectionQuality::Off,
            ..Default::default()
        };
        assert_eq!(off.reflection_config(), None);
    }

    #[test]
    fn every_quality_has_its_choice() {
        for q in [
            GiQuality::Probes,
            GiQuality::Pixels(TraceBlock::Sixteen),
            GiQuality::Pixels(TraceBlock::Four),
            GiQuality::Pixels(TraceBlock::One),
        ] {
            assert_eq!(GiQuality::from_key(q.key()), Some(q));
        }
        assert_eq!(
            GI.setting("quality").unwrap().default,
            helio_settings::Value::Text(GiQuality::DEFAULT.key().into())
        );
        let probes = GI.resolve(|key| {
            (key == "quality").then(|| helio_settings::Value::Text("probes".into()))
        });
        assert_eq!(GiSettings::from_settings(&probes).config().pixels, None);
        assert_eq!(
            GiSettings::default().config().pixels,
            Some(GatherConfig {
                block: TraceBlock::Sixteen,
                hit_samples: DEFAULT_PIXEL_HIT_SAMPLES,
            })
        );
    }

    #[test]
    fn the_default_spacing_is_the_api_default() {
        assert_eq!(
            GiSettings::default().config().finest_spacing,
            crate::DEFAULT_FINEST_SPACING
        );
        let open_ground = GiSettings {
            probe_spacing: Some(1.0),
            ..Default::default()
        };
        assert_eq!(open_ground.config().finest_spacing, 1.0);
    }

    #[test]
    fn a_spacing_and_a_cache_map() {
        let settings = GI.resolve(|key| match key {
            "probe_spacing" => Some(helio_settings::Value::Number(2.0)),
            "radiance_cache_slots" => Some(helio_settings::Value::Number(20.0)),
            "radiance_cache_rays" => Some(helio_settings::Value::Number(65536.0)),
            "radiance_cache_cell_angle" => Some(helio_settings::Value::Number(60.0)),
            _ => None,
        });
        let gi = GiSettings::from_settings(&settings);
        assert_eq!(gi.probe_spacing, Some(2.0));
        assert_eq!(
            gi.config().cache,
            CacheConfig {
                slots: 1 << 20,
                rays: 65536,
                cell_angle: 60
            }
        );
        assert_eq!(GiSettings::default().config().cache, CacheConfig::default());
    }

    /// The largest cache is asked of a device that binds 128 MiB, as many do.
    #[test]
    fn a_cache_is_no_larger_than_the_device_binds() {
        let limits = wgpu::Limits::default();
        let most = u64::from(limits.max_storage_buffer_binding_size);
        let asked = CacheConfig::new(24, 4096, 0);
        let given = asked.within(&limits);
        assert!(given.slots < asked.slots && given.slots.is_power_of_two());
        assert_eq!(given.rays, asked.rays);
        assert!(u64::from(given.slots) * 48 <= most && u64::from(given.slots) * 96 > most / 2);
        assert_eq!(given.within(&limits), given);
        assert_eq!(
            CacheConfig::default().within(&limits),
            CacheConfig::default()
        );
    }
}

#[cfg(test)]
mod enabled_tests {
    use super::*;

    #[test]
    fn the_switch_reaches_the_settings() {
        let off =
            GI.resolve(|key| (key == "enabled").then_some(helio_settings::Value::Bool(false)));
        assert!(GiSettings::from_settings(&GI.defaults()).enabled);
        assert!(!GiSettings::from_settings(&off).enabled);
    }
}
