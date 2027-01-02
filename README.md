# Global Illumination

Light that bounces: a lit floor brightens the wall next to it, and shiny surfaces reflect their surroundings.

## Getting started

It works as soon as a level has lights. Its settings are the `gi` group of the project settings.

## What you need

Pulsar. The plugin comes with the engine and is on by default, so there is nothing to install. A project can turn it off in its `Pulsar.toml`:

```toml
[plugins]
"pulsar.gi" = false
```

- For light that bounces off meshes, a graphics card and driver with hardware ray tracing (ray queries). Voxel terrain is traced without it.

## For developers

`feature/README.md` describes how each part works and what it costs.

`pulsar.gi` ("Global Illumination") is a plugin of
[Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native), the engine and editor that renders with
[Helio](https://github.com/Far-Beyond-Pulsar/Helio). Pulsar-Native vendors this repository as a git submodule
at `plugins/vendor/gi`.

### What it owns

The plugin brings everything about its kind: its data and methods, the contracts other plugins read, how it is
drawn, its settings and its editor UI. The engine and Helio do not know it by name.
[How Pulsar fits together](https://github.com/Far-Beyond-Pulsar/Pulsar-Native/blob/main/ARCHITECTURE.md) explains this on one page.

| Crate | Path | What |
|---|---|---|
| `helio-gi-api` | `api/` | The GI plugin's public contract: the probe clipmap's layout, the probes and irradiance it publishes, and the WGSL that reads them. |
| `gi_plugin` | `./` (`src/`) | The plugin's root crate: the one place it registers everything it contributes (`src/runtime.rs`: the feature set, its configuration from the project's GI settings, and the settings group). GI has no SceneDB component and no editor UI, so it has no component or editor crate. |
| `gi-examples` | `examples/` | The GI plugin's standalone hosts on Helio: the indoor cathedral, a walk through a textured one, an open scene, and a room of lanterns seen by a still camera (`lamp_room`) |
| `helio-pass-gi` | `feature/` | The probe clipmap, the pixels' gather (ReSTIR GI), traced reflections and the frame's radiance cache (the publisher of `rays::radiance_cache`), traced through the frame's ray streams. Without ray queries it builds nothing |

- **Root crate** `gi_plugin`: the only crate that registers anything (the
  Helio feature and its settings group; GI registers nothing for the
  editor). A game links it without `editor`; the editor links it with. Other
  plugins never depend on it, only on `helio-gi-api`.
- **Requires**: nothing. A project enables or disables the plugin in its
  `Pulsar.toml` (`[plugins]`); disabled, the kind is absent and the frame
  draws without it.
- **Reads other kinds through**: nothing. Lights reach it only through Helio's light samples (`helio_frame_api::rays::light_samples`): each kind of light's sampler answers GI's light queries (the lights' sampler, the sun among its lights). Geometry of every kind reaches it only through Helio's ray streams (`helio_frame_api::rays::stream`): each kind's tracer answers GI's rays, and GI names none.
- **Its examples and GPU tests** draw whole scenes, so they also use the plugins for lights, meshes, materials, bake and sky.
  The plugin itself does not need them.

### Building and testing

Like [Plugin_Physics](https://github.com/Far-Beyond-Pulsar/Plugin_Physics), this plugin's crates are members
of Pulsar-Native's workspace: their dependencies are `workspace = true`, and
Helio comes from Pulsar-Native's `crates/renderer/helio` submodule. It builds
only inside a Pulsar-Native checkout:

```bash
git clone --recursive https://github.com/Far-Beyond-Pulsar/Pulsar-Native
cd Pulsar-Native
cargo check -p helio-gi-api -p gi_plugin --features gi_plugin/editor -p gi-examples -p helio-pass-gi --tests
cargo test -p helio-gi-api -p gi_plugin -p helio-pass-gi
```

Suites that render real frames need a GPU; CI leaves them out by name
(Pulsar-Native's `.config/nextest.toml`, `ci` profile). This repository's CI
checks the plugin inside a Pulsar-Native checkout: rustfmt, clippy and the
`ci` profile's tests.

A change that spans this plugin and Pulsar-Native (or Helio) merges
dependency-first: merge here, re-pin `plugins/vendor/gi` in Pulsar-Native to
this repository's `main`, then merge the Pulsar-Native PR (Pulsar-Native's
`docs/public/docs/engine-dev/foundations/crates.md`, "Submodule pins").

### Architecture

- [Every object kind is a plugin](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/plugin-migration.md): the
  rule, what Helio is, the plugin table and the "As built" notes of each
  phase.
- [The layered rewrite](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/layered-rewrite.md): layers, buffer
  contracts, extension points and why the renderer has this shape.
- [The `helio-architecture` skill](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/.agents/skills/helio-architecture/SKILL.md): required reading for any change
  here (see `AGENTS.md`).
- Pulsar-Native's `docs/public/docs/engine-dev/foundations/plugin-system.md` and `docs/public/docs/engine-dev/foundations/crates.md`: plugin
  descriptors, the installed set and the submodule pins.

History before 2026-11-02 (when the plugin moved into Pulsar-Native) is in
Helio's repository; this repository's history starts with that move
(`git subtree split` of `plugins/vendor/gi`).

### License

MPL-2.0, as the rest of Pulsar (`LICENSE`).
