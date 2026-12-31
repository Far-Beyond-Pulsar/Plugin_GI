# helio-pass-gi

World-space diffuse global illumination: a camera-centred clipmap of
irradiance probes kept up to date by rays every frame, read by deferred
lighting at every pixel (meshes and voxel terrain alike), and the frame's
radiance cache, where a surface is lit for indirect light once for every ray
that meets it. It gives bounce light from sunlit ground into shadow, sky
light that does not leak into caves or under overhangs, and light that
changes as the world is dug and built.

## Probes

- **Clipmap.** `LEVELS` (6) cubic grids of `SIDE`^3 (24^3) probes, each
  twice as far apart as the one inside it. The finest spacing is the
  pass's (`GiConfig::finest_spacing`, the `gi` settings group's
  `probe_spacing`): 0.5 m by default, for rooms, pillars and furniture a
  few metres apart (0.5, 1, 2 .. 16 m apart: half-extents of 6 to 192 m
  around the eye); a host over open ground sets 1 m (12 to 384 m), as the
  voxel examples do. What kinds the scene holds does not choose it: a host
  or project sets it. Probes sit at whole
  multiples of their spacing in world coordinates, and are stored
  toroidally: storage coordinates are world coordinates modulo `SIDE`. A
  probe keeps its record while it stays in the clipmap, and a grid that
  scrolls resets only the slabs that came in. The clipmap is a function of
  the eye's world position and the finest spacing alone
  (`Clipmap::around`), published each frame as `gi_clipmap`, so a tracer
  keeping state per probe follows it.
- **A probe** (`gi_probes`, 77 words) holds:
  - its irradiance / pi as L1 spherical harmonics (RGB, half floats);
  - its glow, as harmonics too: the irradiance / pi straight from the surfaces
    that glow and that the frame's light samples draw, which the first ones
    leave out. Who else brings that light differs by reader ("Who takes the
    glow" below);
  - its state (active, updates taken, how long no surface has read it);
  - its visibility as an 8x8 octahedral map (a float a texel), as DDGI's, but
    of how near its rays' hits are (the mean of the spacing over their
    distance) rather than how far: see "Which probes light a point".

  A probe whose rays mostly meet insides (a quarter or more: the tracer's
  `SceneHit` says the ray met a surface from its inside) is inside the
  ground, a wall or a solid: inactive, so it takes no weight. A probe on a
  surface (a hit within millimetres of it: probes on a floor at a whole
  multiple of the spacing) counts as inside, so all of them are dropped
  alike rather than some, as f32 rounding would pick: its rays start that
  far behind it.
  Probes are not moved out of geometry (DDGI's relocation): a probe
  inside is dropped, and the visibility test keeps its neighbours from
  leaking through.
- **Updates.** Each frame is the turn of `LEVEL_UPDATES` probes per level
  (680 on the two finest, 340 on the coarser, whose far surroundings change
  slowly and whose rays walk farthest): those that came in first, oldest
  first, then the others in turn (of those a frame faster than 60 Hz has only its
  share: "Costs"). Those awake update. Each
  update traces 64 rays along a spherical Fibonacci set turned by a random
  rotation each frame. Results blend into the probe with hysteresis (1/n
  for its first updates, then 3% for irradiance and 5% for nearness).
- **Sleep.** Most of a clipmap hangs in the open air or lies in the ground,
  where no surface reads it. A probe that 8 updates in a row find inside a
  solid, or with nothing within 1.94 spacings (the farthest a surface reads a
  probe from), falls asleep and takes one turn in 4 (`GI_AWAY_*`; RTXGI's
  probe classification, decided on the GPU). Two updates are enough where
  they leave no doubt (every ray inside, or nothing within twice that far),
  so the probes a moving camera brings in sleep too. It goes on updating because
  something may be built beside it (it wakes at its first update that finds
  it), and because what floats in the air (particles, fog, smoke) reads it. Its
  hysteresis stands for the turns it slept through, so its light follows a
  change in the same time. One that slept in a solid now gone (ground dug
  away) starts over rather than blend from the solid's dark.

### Who takes the glow

A glowing surface reaches a point by a ray that meets it and by a light sample
that draws it, and must be counted once. The probes' rays meet it, so the
probes hold its light; whether a reader of the probes may add it depends on
what else the reader has:

| Reader | Its glow comes from |
|---|---|
| a ray's hit (`gi_hit_probes`, a reflection's path that ends) | the hit's own light sample |
| a pixel, where the direct pass samples the lights (`PixelsSampled`) | that pass |
| a pixel, where it does not (direct light in closed form, or off) | the probes |
| the air, a particle, a transparent surface | the probes |

Added to everything, a hit had it twice under closed-form direct light: a closed
room of glowing metal reflected 2.42 where 2.13 is right (2.0 of it by the
sampled pass). Left out of everything under the sampled pass, the air and the
particles beside a glowing sign were dark. What no light sample draws (its
density is 0: a kind the light tree does not hold, no sampler in the graph) is
ordinary light and goes with the first harmonics.

## The frame

GI is a consumer of the frame's ray streams (`helio_frame_api::rays::stream`)
and knows no kind: whatever kinds the frame has answer its rays with their
own tracers (a voxel terrain's walk, the meshes' TLAS queries), and an
absent kind is a tracer that is not there. It publishes the frame's radiance
cache (`helio_frame_api::rays::radiance_cache`, below). Its node
(`helio.pass.gi`) runs once a frame at `Slot::Geometry`, after the G-buffer
phase, and holds the whole update:

1. **`GiPass`** (GI's stream's generator):
   - `gi_reset`: the probes that came into the clipmap.
   - `gi_select`: of the probes whose turn it is, those awake, in order, and
     their count (`gi_lists`), which sizes the stream and every pass after.
   - `gi_rays_main`: this frame's probe rays into GI's stream (`gi`,
     `RayClass::Nearest`, `MAX_RAYS` probe rows, 64 a probe in update order,
     then the cache's), in the frame's space (the probes are eye-relative;
     the eye's frame position is added), each with no width at the probe and
     the spread of one of its probe's 64 rays (`GI_RAY_SPREAD`, sqrt(4 pi /
     64)), its hit cleared. A ray starts `gi_ray_offset` (a few millimetres
     and f32's rounding there) behind its probe along its own direction, and
     `gi_light` takes a hit within that of the probe as an inside, so every
     ray of a probe on a floor crosses the floor and the probe is dropped
     whichever side rounding put it. The CPU writes the probes' count into
     the header; the cache adds its rays' on the GPU.
2. **`RadianceCache`** (below): evicts, lists this frame's cells to light,
   writes their rays after the probes', the lamps' for them all after those
   ("What a lamp lights close by") and the stream's count.
3. **The tracers** (`stream::trace`), once for both kinds of ray: each ray's
   nearest hit (`SceneHit`: distance, tracer, inside) and its
   `SceneSurface` (shading and face normals, base colour, transmission,
   emission). One stream, so a tracer's fixed cost a stream (a dispatch a
   volume on the terrain, a binned material pass a program on meshes) is
   paid once; not in runs, since a probe's rays share no origin.
4. **`GiLightPass`** (`gi_light`; a workgroup a probe, a lane a ray, then a
   lane a cache ray; GI's light batch's generator). For a ray that met an
   outside, its hit's light as `gi_hit.wgsl` lights a hit (the one copy, the
   gather's too): the radiance cache at the hit (on the side the ray met, in
   its space, at the level of the ray's footprint there): the cache's rays
   read only, the probes' claim and mark their hits' cells only where there
   is no pixels' gather ("Who claims a cell" below):
   - a probe's ray: `base * cache irradiance / pi + emission`, the cache's
     direct and indirect parts both. The emission of a surface that light
     samples draw (`pdf`'s density there) stays in `gi_probe_emission`, for the
     probe's glow; any other is part of the ray's light. A side the cache has no light for is
     lit on the spot: a light query of its own for its direct light, and for
     its indirect light, by why the read found nothing (the contract's
     `miss`): the probes' irradiance (DDGI's recursion) where the cell is
     new or not claimed yet, or its rays have not explored the way to the hit
     yet (its own light may be the far side's of a wall between them); none
     where every cell that could answer holds its light past an occluder (the
     probes see a thin wall's, a sheet's, a contact's point from both sides, so
     they cannot stand in there). A two-sided surface's far side:
     the far side's cell's light where the cache has it, direct and
     indirect, through the frame BSDF's thin lobe (transmission times
     irradiance / pi); where it has none (a far side's cell exists only
     where rays from that side met it: never inside a voxel of leaves),
     nothing of the probes' (which at a point on a thin surface hold the
     near side's light too) and the direct light from the probe's own light
     sample through the thin lobe, its shadow ray from the lit side. Light
     queries and shadow rays are made for the hits lit on the spot alone
     (compacted from row 0): the batch and the stream are sized for every
     probe ray, the work follows those hits;
   - a cache ray: its hit's emission into `gi_pending`, and apart
     (`gi_cell_pending`) what it reflects of the cache's indirect light there
     or of what stands in for it (the bounced part's update),
     and a light query at the hit (`LightQuery`: its place, the ray's
     footprint there, its normal, lit from both sides when it lets light
     through, its space) and one at its cell's point.

   And a lamps' ray: a query for its own lamp's light at its hit.

   The queries are packed into GI's light batch (`radiance_cache`,
   `light_batch()`: a row a probe ray, two a cache ray, one a lamps' ray) from
   row 0, a workgroup's together.

   A miss takes the sky (`gi_sky_radiance`, one call for every reader): the
   atmosphere's radiance table at the ray's origin (`sky_radiance_eval`:
   the sky's radiance by direction, which from the eye is the sky the sky
   pass draws); without an atmosphere, the flat ambient above the horizon
   and 0.15 of it below. What it has
   into `gi_pending` (RGB9E5, 16 bytes a ray), the cell's query's row into
   `gi_cell_pending`.
5. **The frame's light choice** (`light_samples::sample`): the frame's
   light tree (`helio-pass-light-tree`) chooses one light a query over every
   kind's published records, and the kind that published it evaluates it
   (the lights' sampler: its point, spot, shaped and directional lights, the
   sun through the air and the clouds' transmittance,
   `helio-pass-light-sampler`). GI reads no light kind's rows: the sun is one
   more sample; nothing in the cache depends on how the light was chosen.
   The tree cannot see what is between: each query says how much of the lights'
   light its cell knows to arrive (`light_query_known`: the cell's `direct` and
   the updates it is the mean of; the density question about the cell's point
   says the same), and no sun is held to bring more. Without it a closed room
   under a strong sun had 1.16 times its light and 1.74 times its noise (now 1.00
   and 1.13): nearly every sample asked for the hidden sun, and a lamp drawn once
   in a thousand times counted for as many.
6. **`GiShadowPass`** (`gi_shadow`, a workgroup a probe, then a lane a cache
   ray): a hit's sample off its surface on the sides that take it
   (`gi_hit_direct`: through the frame's BSDF on the side its ray met, the lobe
   no narrower than `GI_PATH_ROUGHNESS`, which a pixel's ray does without;
   from behind, the frame BSDF's thin lobe, `bsdf_eval`) and a cell's as
   irradiance at the cell (`radiance * cos`), each waiting on a shadow ray
   from its side. Shadow
   rays start off the surface by `0.002 + 4e-6 * |p|` (a few ulps of f32 at
   the point), a hit's as wide as the ray's footprint there and a cell's as
   wide as the cell, with no spread (cut-outs on the way are tested at it),
   and end short of a local light (a directional light's reach a planet
   across). They are packed into the shadow stream (`radiance_cache_shadow`,
   `RayClass::Occlusion`, two a cache ray and one a probe ray at most, and the
   ways between the cells, the hits and the lamps) from row 0, a
   workgroup's together, each row asking about its sample's light and
   naming the hit it leaves (`scene_occlusion_ask`; a cell's ray names no
   surface); a one-invocation dispatch writes the stream's dispatch from
   the count.
7. **The tracers** of the shadow stream: what gets through each, per
   channel.
8. **`GiIntegratePass`** (`gi_integrate.wgsl`, a workgroup a probe, a lane
   a ray; after both streams' tracers, holding on a frame either was
   short): a ray's radiance is its `rest` plus, for a hit lit on the spot,
   its light sample's light through its shadow ray, and its glow what
   `gi_probe_emission` holds; an inside gives nothing. Every ray is projected over the whole sphere (no ray left out,
   no rescale). The one hold is readiness: a probe never updated more than
   1/32 of whose hits met cells still new holds: the schedule updates every
   probe that came in again four frames later (`READY_FRAMES`), once the
   cache (new cells first) has lit their cells, so its first update is not
   taught a world lit by the probes' empty state. Those second updates come
   before the first ones of probes that came in later, and are at most one
   frame's: while the camera brings in more probes than a level updates, the
   level alternates between the two, and none loses its place to another's. Once a probe holds light, a
   ray's radiance is capped at 16 times the probe's mean irradiance / pi
   (its glow's with it) plus 2: a ray meeting a surface centimetres from a point light (its
   fitting) would otherwise dominate its probe for many updates
   (fireflies). Projected on L1 harmonics and blended into the probe; its
   hits' nearness into its map.
9. **`RadianceCacheFold`** (below): the cache rays' light into their cells.

The probes take this frame's rays in this frame: every tracer runs where
the node calls `trace`, so nothing waits for a later pass (before streams
the meshes traced later in the frame and the hits were integrated in the
next one). The node sits after the G-buffer phase because the frame's
geometry is this frame's there: a terrain updates and draws its cut for
this eye in that phase, and a frame's uploads land at the start of its
submission, so a tracer run before the drawer would see this frame's
uploads over last frame's GPU-built state. The probes' rays see the cut the
camera drew.

**Readiness.** GI builds where `stream::traced(env) > 0` (a kind registered
a tracer this device runs); otherwise neither the update nor the resolve
builds, and deferred lighting keeps the sky's ambient. On a frame where
tracers ran but no probe ray met anything (a scene loading, a TLAS still
building), the probes hold: `gi_light` marks the frame answered when any ray
met anything, and `gi_integrate` writes nothing otherwise. Taking the sky
there would seed a room's probes with it (alpha 1 for a probe's first
update, then a slow blend), so the room would glow for seconds; holding
leaves them as they were (not yet updated: the resolve's weight 0, the
sky's ambient) until geometry answers.

A tracer that knows geometry it cannot trace yet (the voxel terrain while
its ray kernels compile, or before its first draw) answers its stream short
(`stream::Answers`), and `GiIntegratePass` holds the probes that frame, though
other tracers answered: rays that miss the late kind's geometry would teach
the probes a world without it, and their history keeps what it is taught for
many updates (a slab over terrain whose meshes answered first: the open
ground's probes held 0.18 of light from below for hundreds of frames, where
their rays found 0.26).

**Known limit.** A scene emptied of all geometry keeps what its probes held
(every ray misses, so they hold): a tracer that cannot tell its geometry is
still loading (the meshes before their first TLAS) is covered by the
answered flag alone.

**Occlusion distance.** GI offers the frame's
`lighting::indirect_occlusion`: twice its finest spacing, the distance at
which the probes resolve occlusion, wherever both its nodes build. A kind
that lights its own surfaces (the voxel terrain's sky rays) adds the
occlusion nearer than that and leaves the rest to the probes.

`GiPass` publishes `gi_frame`, `gi_probes` and GI's stream; `RadianceCache`
the frame's radiance cache; `GiLightPass` the light batch, `GiShadowPass` the
shadow stream; the integration writes `gi_probes`, the fold the cache's
entries. The frame statistics count each stream's rays (`rays.gi`,
`rays.radiance_cache_shadow`, on the GPU), the probes whose turn went by
asleep (`gi.probes.asleep`) and the cache's own (`rays.radiance_cache`, `radiance_cache.cells`
in use, `.new`, `.evicted`, `.lit` a frame, `.settled`).

`GiResolvePass` runs after the integration and before deferred lighting. For
each pixel it writes `gi_irradiance` (`gi_sample.wgsl`): irradiance / pi
and how much the probes hold it. It reads the finest level whose grid holds
the point. The 8 probes around the point are weighted by:

- trilinear position;
- facing, and none for a probe behind the plane of the point's face;
- visibility: none for a probe whose rays met something nearer than the point
  that way, by a tenth or more (`gi_probe_sees`).

Near its grid's edge, the level blends into the next one. Its debug views
show each pixel's nearest probe (36) and the radiance cache's cell a
pixel-wide read finds at each pixel's surface (39, `RADIANCE_CACHE_VIEW`:
its irradiance / pi, dark purple where none holds a value, cell edges
darker); deferred lighting shows both as it shows `gi_irradiance`.

### Which probes light a point

The finest probes stand 0.5 m apart and walls are thinner than that, so some
of the 8 around a point near a wall stand on its other side. Three rules keep
their light there:

- **A probe behind the point's own face gives it nothing.** The surface is
  between them, however thin it is. The visibility test alone let such a probe
  through where the wall is thinner than its map tells apart, and the facing
  weight kept a fifth of it: daylight over a ceiling lit the ceiling from below.
  A probe counts in full from a fifth of a spacing before the face on. A point
  of the air has no face and takes probes from all sides.
- **Nearness, not distance.** What a probe remembers of a direction is the mean
  of spacing / distance over the rays mostly within 10 degrees of it. Over those
  rays the distance to a flat wall met at a slant runs to infinity, so its mean
  lies behind the wall, and a test of it passes what the wall hides. The nearness
  changes linearly across a flat wall: its mean is the wall's own along the
  middle ray. A miss is 0, so nothing needs a cap.
  The rays are weighed by their cosine to the texel's direction to the power 50
  (DDGI's own choice), and a texel an update brings few rays near moves less.
- **No share for a hidden point.** DDGI weighs a probe by the chance that it sees
  the point (Chebyshev's bound), which is over zero behind every wall. The probes
  light the cache's cells and the cells light the probes, so that share of a lit
  probe adds up on the dark side, frame after frame. A probe that does not see
  the point gives it nothing (`tests/vg_ray_proxies.rs`). It counts as hidden
  where its map is a tenth nearer than the point (`GI_HIDDEN_NEARER`): a texel
  is some 25 degrees wide, and beside an open room's corner its mean is a little
  nearer than the wall it looks at.

Measured by `tests/thin_walls.rs` on closed rooms in a world of radiance 1 (a
face of theirs would take 1 if the wall were not there), the mean light on their
insides, before and after: 5 cm walls 0.037 and 0.032 to 0.008 and 0.005; 12 cm 0.014 to
0.0008; 25 cm 0.0003 to none. Without a share for hidden points, 5 cm walls
fell from 0.0079 and 0.0051 to 0.0010 and 0.0007, 12 cm to none. What is left is
within 10 cm of the edges of rooms with 5 cm walls. The outsides keep their light.

## The air

Fog and smoke take the probes' light through the frame's `air_light`
(`helio_frame_api::air_light`): GI offers a source wherever its update builds,
and the first medium that asks adds `GiAirPass`, which fills the frame's coarse
volume (48 x 27 x 32 cells) with each cell's mean radiance, the probes' first
harmonic by the weights of the resolve. It runs only while a medium is in the
scene and traces nothing. A cell no probe around it sees is inside something:
it takes those probes' light as if it saw them, because the air beside it is
filtered with it, and the sky's in its place would glow along a cave's walls.
Past the clipmap the sky's light takes over.

## The radiance cache

The frame's contract (`helio_frame_api::rays::radiance_cache`, its WGSL
`//!use frame_radiance_cache`) is the frame's: a world-space hash of
irradiance arriving at surface cells, read by every ray that needs a lit hit
and marked by the readers whose hits make the working set. GI publishes it
(`cache.rs`, `gi_cache.wgsl`):

- **Who claims a cell.** The screen's reader alone, as SHaRC and AMD's
  GI-1.0 let only the camera's paths create entries: the pixels' gather at
  the `pixels_*` qualities, the probes at `probes` (where there is no
  gather), each at the level of its rays' footprint at the hit. The cache's
  own rays never claim, and the probes at the gather's qualities only read:
  they light a hit with no cell on the spot (a light sample of their own
  and the probes' irradiance: DDGI's recursion). When every reader claimed,
  the cells in use were the closure of the readers' cells under the cache's
  rays (every cell's rays claimed the cells they met) and every probe's
  surroundings at the eye angle: on voxel_craft's forest the table sat at
  its load at any size, 37,000 cells new a frame.

- **Keys** (the contract's): the world cell of the hit (64-bit counts an
  axis), its level (cells 2^-6 to 2^10 m: the coarser of the eye angle's at
  its distance and the reader's footprint there), the dominant side of the
  hit's face turned toward the ray, the ray's coordinate space. A cell is a
  slab on its surface: the level's width across its side, an eighth of
  that along the side's axis (its layer), so relief thinner than a layer is
  its surface and a parallel surface farther off is another cell of the
  same level (rough ground claims a cell a layer its relief spans, never
  finer cells). Hashed into
  buckets of 16 slots (a key in its bucket or, where that was full, the
  next); a slot is its key's checksum and the frame it was last marked. A cell first marked takes the marking hit's point and normal
  and a place in the new cells' queue (after the slots: a quarter of them
  a frame); the point stays while the cell's rays find it on a free
  surface (its clear distances are that point's). A cell all of whose rays
  of an update started in a solid (the surface it was taken on is gone:
  terrain streamed in finer, an edit) is unseated: no value, its life
  cleared, not lit until the next mark seats it at that mark's hit.
- **Leaves** (a hit light passes through) key volumes, not surfaces: a cube
  one level wider, no layers, on one of the six axis directions, which the
  hit draws by the square of its normal's component along it (the mean is
  the light on the leaf's side; a curtain's faces stay apart). Its light
  holds through the cube, so nothing descends. Its rays go about the axis,
  each off the side of its leaf it leaves by. As surfaces, a crown's leaves
  blocked one another's cells, and each claimed up to three finer ones. A
  wall thinner than the cube does not part the leaves on its two sides.
- **How many cells a frame claims** (`claims_plan`): what the load leaves
  free, cells unused for 32 frames included, and at most the cells lit in a
  frame; with none free, a 16th of those (512), so a cell stays for the 16
  updates it needs. Marks draw for it (the queue's `used` word is the share
  turned away), so what is hit most gets in first; a hit turned away is lit
  on the spot. A cell never lit is not evicted for the load.
  In a model of a gorge full of leaves fitted to its measured statistics
  (44,000 new cells a frame, none settled, 60% of the hits lit), the two
  together light 93% of the hits with 512 new cells a frame.
- **Where a cell's light holds** (`radiance_cache_holds`): each cell keeps
  how far from its point along its surface its rays found nothing in the
  way, in 8 directions (from the rays that went low, below 45 degrees over
  the surface: a wall standing there bounds a way, at the line where the
  plane of the face met crosses the cell's surface, a face met from its
  inside too, so a cell seated within a wall lights neither side of it; a
  ceiling far above does not; a way no ray explored yet holds a 32nd of the
  cell; a way an
  update's ray finds clear grows by 2^(1/2), one no ray explored keeps its
  bound; a hit on the cell's own clutter bounds nothing: relief within its
  layer of its plane, farther than a layer along it, says nothing of the
  way, and a surface that lets light through (a leaf, a blade) opens a way
  no ray explored yet). A reader on a surface turned away from the cell's (the frame's
  surface stops, `frame_surface_stops`: a curve, a corner), or further
  along it than that, reads the finer cell whose light holds there (at most
  3 levels finer), and a mark claims those finer cells: a cell wider than a
  thin wall or a slab beside it lights its own side only. A read that finds
  nothing says why (`miss`). The gather's hits read and mark with one find a
  level (`radiance_cache_read_mark`), as do the probes' at `probes`; the
  probes' at the gather's qualities and the cache's rays read
  (`radiance_cache_read`), which, finding no slot at their footprint's
  level, walks down to the surface's: the gather's cells are as sharp as
  its rays, which are sharper than a probe's or a cell's rays there.
- **The cells in use are a list** on the GPU (two halves, one current):
  what the last frame kept, then the queue the marks filled. Every pass
  walks it with indirect dispatches, so a frame's work follows the cells in
  use and those lit, never the slots.
- **Each frame** (`RadianceCache`: `cache_begin`, `cache_scan`,
  `cache_plan`, `cache_select`, `cache_end`, `cache_rays`): the cells' ages
  and needs into histograms; evicted, the cells no reader marked for 128
  frames and, past half the slots, the least recently read, exactly as many
  as the cells in use exceed it by, never one marked this frame or the last
  (a working set larger than the slots holds its most hit cells); lit by need, `rays / 4` cells at most: never lit, a part
  restarting, the refresh (each cell once in `max(21, cells / (rays / 4))`
  frames: the finest probes' period, longer where the cells in use
  outnumber that many frames' budget), then those still
  converging, the least of their history first; then, while the cells'
  bounced light together still moves (`cache_fold`'s drift), the settled ones
  in turn. A settled static scene spends the refresh alone. 4 rays a lit cell, cosine-distributed about its
  normal in a 2x2 set of jittered strata, from no width spreading by
  `sqrt(2 pi / 128)`.
- **Their light** (`GiLightPass`, `GiShadowPass`): a hit's emission (the
  sky's radiance table on a miss) and light sample and shadow ray; apart,
  what the hit reflects of the cache's own light, or of what stands in for it
  (below); the cell's own light sample and shadow ray a ray; and, a
  cell, what the lamps' rays bring it of what lamps light close by, with one
  shadow ray, the cell's own rays' hits there counting by what is left
  ("What a lamp lights close by"). By its own rays alone one cell in some took
  a lantern's glass for the light of its whole place and shone on all round it
  for as long as its history holds: in `lamp_room` a fifth of the bounced light
  came so, and the room's light moved by 15% over 350 frames.
- **The fold** (`RadianceCacheFold`, a lane a lit cell): three parts. The
  direct (the cell's light samples) and indirect (what the hits send as
  the rays meet them) are stationary: the plain mean of their updates
  since they last restarted, the last 64 at most. A cell is settled once
  they hold as many as bring the relative standard error to 3%, 16 to 64,
  and takes the rest at its refreshes. The bounced (what the hits reflect of the
  cache's light: the later bounces) follows the cells it reads: 16
  updates, so bounces settle in a few dozen updates. A hit the cache has no
  light for (no screen's ray goes there: behind and under things, where it is
  darker, more often than not) reflects the probes' irradiance there, less as far as
  they hold more at the cell's own place than the cell does. So a lamp that went out
  is gone after 56 frames; by the probes alone, which take in 3% of an update every 21
  frames, its light stayed for over 240. The hit never gets more than the probes hold: a first
  version raised it where the cell held more, and such a cell raised itself without
  end. In Bistro's bar 4 of 10 hits are such. Left out of the mean, they counted as
  bright as the hits the cache holds: the third and later bounces were 2 to 2.5 times
  the path tracer's in the bar's corners, and 3 to 5 times the right light at the dark
  end of a corridor whose lit end alone is on the screen (now 0.84 to 0.95,
  `tests/radiance_cache.rs`). A hit whose cell is there and has its first light to
  come is left out until it has: by the probes, which know as little of a place that
  new, a room just lit began 7% darker and settled half a second later. A change test (fast
  mean of 4 updates against the history's, of clamped luminance, 4
  standard deviations and 1% apart; the bounced part has its own) restarts a part at its next update. A
  ray that started inside a solid (the cell's point behind a corner's other
  surface) is left out of the update.
- **Statistics**: `radiance_cache.cells` (in use), `.new`, `.wanted` (new
  cells the marks asked for), `.evicted`,
  `.lit`, `.settled`; and every reader's hits by how the cache answered the
  side its ray met, `gi.hits.<reader>.<state>` (readers `probes`, `cache`,
  `pixels`; states `cache`, `absent` (a claim turned away),
  `new` (no value yet, a cell the hit's own mark claimed included),
  `unexplored`, `occluded`, and `far_own`: a far side lit by the reader's
  own light sample).
- **Settings** (`GiSettings`, host group `gi`): `radiance_cache_slots`
  (2^12 to 2^24, default 2^18: about 162 bytes a slot, 40.5 MiB; fewer where
  the device binds no buffer that large, `CacheConfig::within`),
  `radiance_cache_rays` (the most a frame, default 32,768) and
  `radiance_cache_cell_angle` (milliradians, 5 to 500; by default the
  slots' own, `sqrt(4 pi 17 / (slots / 2))`: 40 at 2^18, a cell 52 pixels
  wide at 1080p under a 45 degree field of view). Where each
  constant comes from: `cache.rs`'s module docs.

## The pixels' gather

With the `quality` setting at `pixels_16`, `pixels_4` or `pixels_1` (the
`gi` host group; default `pixels_16`), the resolve node builds the pixels'
gather before the resolve, in the primary view (captures and other views
resolve the probes). Frame contracts only (`gather.rs`, `gi_gather.wgsl`):

1. **`GiGatherPass`** (`gather_near`, a pixel): the near field. One ray a
   block misses occlusion nearer than the block's footprint; a horizon
   search over the depth buffer, every pixel out to the block's side along
   4 slices (both sides), counts occluders within that footprint and no
   farther (the share of the cosine-weighted hemisphere left open, `V`). A
   surface whose occlusion is its own (`gbuffer_own_occlusion`: a traced
   terrain, a meadow) brings its `V` as its material occlusion, which the
   lighting multiplies in itself. Each pixel's factor is its `V` over the
   block's mean `V`: the near field moves light between a block's pixels
   and never changes their mean (no division by the traced pixel's `V`,
   which counted again the light a ray brings back from a near occluder; no
   floor). (`gather_rays`, a traced texel): its traced pixel
   (`denoise_traced_pixel`, the denoiser's rotation) sends one ray,
   drawn by the guide ("The guide" below) or cosine-distributed about the
   G-buffer normal (Roberts' R2 over frames, shifted by a hash of the texel),
   into the stream `gi_pixels`; one texel
   in 4 also sends its previous frame's ray again (`GatherKept`: what the
   ray left from, its direction and length, and the cache's light where it
   ended). (`gather_more`): a texel on a surface no texel saw last frame has
   no history, so it sends up to 7 further rays (8 of the 32 the denoiser's
   history holds: twice a settled texel's noise), as many texels as have
   rows, the rows as many as the re-traces'. (`gather_lamps`): 128 rays a
   frame from the scene's lamps, a lamp drawn by its power near the camera from
   the frame's light tree, their directions even over what it lights ("What a lamp
   lights close by" below).
2. The tracers answer the stream (`stream::trace`): terrain and meshes alike,
   with or without ray queries (whichever tracers the device runs).
3. **`GiGatherHitsPass`** (`gather_hits`): each hit's indirect light from
   the cache (`gi_hit`, the cell claimed at the ray's footprint there: the
   cell's prefiltered indirect light; the probes' where the cell has no
   value yet) and its direct light from a light query of its own into the
   light batch `gi_pixels`, both sides where light passes through it. A
   cell's direct light is its point's: near a light it differs across the
   cell far more than its indirect does, and a wide reader's cells are
   wide (the cathedral's indirect read 0.82 and 1.17 of the reference with
   the cells' direct, 0.98 with the hit's own). A lamp's ray asks for its own
   lamp's light alone. The frame's light tree and
   the kinds' evaluation answer (`light_samples::sample`).
4. **`GiGatherShadowPass`** (`gather_shadow`): each sample's light at its
   hit (`gi_hit_direct`), waiting on a shadow ray from the light's side, and
   the way from each texel to the lamps' hit it weighs, the
   rays compacted into the stream `gi_pixels_shadow`, each row asking
   about its sample's light and naming the hit it leaves
   (`scene_occlusion_ask`). The tracers answer.
5. **`GiGatherSignalPass`**: `gather_validate` (the re-traced rays: how much
   of their light changed, below; the confidence written for the denoiser is
   what the 16x16 texels round about, shifted each frame, keep of theirs) and `gather_signal` (each
   texel's rays' light, their mean where it sent more than one, and what the
   lamps' rays bring it; the probes' irradiance where it has no ray), written
   as the denoiser's irradiance signal (`denoise_irradiance_add`), the hit
   distance no nearer than a block's footprint. No sample passes from one
   texel or frame to another: averaging is the denoiser's alone. Then
   `gather_guide`, `gather_guide_boards` and `gather_guide_take` (a cell of the
   guide): what the frame's rays taught it; the cells, then the boards they
   told, then the cells again, which take what the boards hold.
6. The frame's denoiser (`denoise::filter`).
7. **`GiResolvePass`** (`gi_resolve_pixels`): the filtered irradiance at each
   pixel's normal, leaning on the probes' irradiance there where the
   denoiser's estimate rests on fewer samples than a settled one
   (`denoise_irradiance_with_prior`: the two weighted by the samples each
   is worth, the probes the deficit below `denoise::SETTLED_SAMPLES` times
   how much they hold the pixel; a settled pixel is the denoiser's alone),
   times its near-field factor, into `INDIRECT_DIFFUSE` in its encoding.
   The gather's rays have met the near occluders and the probes have not,
   so the probes' share takes the near field's whole visibility and the
   gather's only the part its block's mean leaves. It is
   the probes' alone where the gather has no light yet or a remap put the pixel
   in another space. View 37 (`GI Near Field`) shows the factor. The prior
   is applied here, after the denoiser, never in its history. Without it a
   pixel whose history a turn, a disocclusion or sub-pixel leaves under the
   camera's jitter cut short showed its sample or two in full: specks in
   voxel crowns, where a sample that meets a sunlit face a centimetre away
   is many times its block's light (Helio's `rendering.md`, section 5, "A
   young pixel leans on a prior").

GI offers `indirect_occlusion` as its rays' start off the surface (2 mm): a
kind's own short-range term (the terrain's sky rays) keeps its minimum
reach, and never darkens twice (the near field keeps each block's mean).
Constants' derivations: `gather.rs`'s docs and Helio's `rendering.md`,
section 5, "Indirect diffuse at a pixel" (with the measured cost and error
of each setting).

**What is a change of light.** The denoiser's history of 32 frames is worth what
the confidence leaves of it, and little is enough to lose it: a change of 3%
keeps four frames (`denoise_history_kept`). A quarter of the texels send last
frame's ray again. Two things say its light changed:

- *The cache cell it ends in started again*: the cell's own test found its light
  moved. Every such ray counts: a lamp that goes out takes the cells' light one
  by one, one ray or none of a tile's 64 a frame. A part whose
  count of updates falls below the 16 every settled one has, has started again.
- *It meets something else.* Through leaves a ray does so each time: whether a
  cut-out stops it is drawn by its cover over the ray's width, and leaves move.
  As many such rays bring more than before as bring less. So these count by how
  far their sum leans one way, past three times what chance makes of as many: a
  door that shuts takes light from them all.

A texel tells the denoiser the mean of its last eight frames' changes
(`CHANGE_FRAMES`, kept with its ray). The denoiser takes a share for what every
frame changes, so one ray of 64 wrong once in a while would leave ten frames; over
eight frames it leaves all, and a lamp going out cell by cell is the same in the
mean. Light that leaves at once leaves two frames, and few for as long as the
cells take to find the new light.

Taken each for a change, either left under eight frames of history over most of
Bistro's awning with nothing in it moving, and single rays showed as soft spots.
An object that takes less than about a seventh of a place's light is not told from
chance by a tile's 64 rays: its light then leaves over the history's 32 frames.

**What a lamp lights close by** (`gi_lamps.wgsl`; for the gather's texels and for
the radiance cache's cells, each with 128 rays a frame of its own). A lamp without extent lights a surface at
distance d by 1/d^2, so the hand's breadth of ceiling over a pendant holds
much of what the room gets back from it, and one cosine-distributed ray in
hundreds finds it: each hit was a bright dot (a texel's estimate spread by 12.5
times its mean). From the lamp that patch is most of what there is, so a few
rays a frame leave the scene's lamps, and each texel, and each cell lit, weighs 4 of their hits
as samples of its own light, one of them drawn by what it brings and its way
from the texel traced. Both ways to a point (the texel's ray, the lamp's)
bring the same light, so each is weighed by the balance heuristic over the
two densities, `p cos / d^2` (`p` the guide's and the cosine's, below; a
cell's: four cosine rays') and
`P(lamp) cos / (omega d^2)`: the
mean stays the integral's, and the 1/d^2 cancels (the spread is 0.5 of the
mean). A glowing bulb's mesh does the same from the ball round it: what its
rays meet is lit by a light sample of it, with a shadow ray of its own, and
a texel's own hit asks with one more ray whether the lamp's rays reach it,
only close to the lamp (`lamp_near`: a patch one ray in 32 finds at most).
The lamps are drawn by their power as it falls off toward the camera, down
the frame's light tree. Checked against the integral, for a point's light and
a bulb's, with a screen in the light's way: `tests/pixel_gather.rs`; and in the
cache: 144 floor cells under a lamp 10 cm from a ceiling hold 1.00 of the
integral in the mean, 0.87 to 1.12 each, where their own rays alone gave 0.12 to
8.6 (`tests/radiance_cache.rs`).

**The guide** (`gi_guide.wgsl`). A small place much brighter than the rest (the
spot the sun leaves on a room's wall, a glowing mesh's near wall) is found by
one cosine ray in thousands, each as many times too bright: a dot, which the
denoiser spreads into a disc and keeps. The rays that leave one part of a room
see much the same places, so between them they find each soon. The guide is a
hash table of 8192 cells (a cell of the world on one of its six sides, a
sixteenth of a radian wide from the eye and no less than 24 texels, so some
hundred of them share it at any resolution); each keeps up to 8 places: where,
how wide, and the share of the cell's light it brings, learned from the cell's
own rays each frame as a mean over 32. A texel sends its ray into the cone of
one of them with probability `S / (S + 1/2)` (`S` their shares' sum as far as
they lie before its surface), and by the cosine otherwise, and divides by the
density of the whole mixture along the ray, whichever drew it. So the mean is
the integral's whatever the guide holds, wrong or old; a place's ray brings at
most `S + 1/2` times the mean, and a cosine ray counts at most `1 + 2S`, 3
times, what it would alone.
A cone reaches past its place's finds: to the corner of an evenly bright square
and by twice what the middle, the mean of up to 16 finds, may be off
(`guide_margin`). What lies outside is left to the cosine: a spot whose corner did
brought 0.98 of its light in the mean of runs, down to 0.94, now 1.01.

A place is where the rays that find it cross, not where they end
(`guide_off`): a street through a window lies at many distances, and the mean
of its hits is a point in the air between its houses, with a spread as wide as
the street is deep. A new place's width follows from its find: a source of
radiance `L` that brings the irradiance `E` fills `E / L` of the solid angle
(`guide_first_spread`; `E` is what no place of the cell brought). So a window
is one place from its first find on, and a sunlit spot is a narrow one. The
sky is a place too, all of it at one distance (`GUIDE_SKY`); an open sky is
not, being even light. With one ray for each of
1024 texels, a dark room with a window on a sunlit street has 82% of its light in
frames 9 to 16 and one under an open sky 86% (53% and 27% with places where rays
end and no place for the sky).

What a cell finds goes on a *board* too, the cell of the same table and side
four times as wide: the cells under it try it the next frame, and a new cell
starts from all it holds. Without it each cell found each place for itself, a
dot a find, and the cells' edges, which move by a hash each frame so none
shows, brought new ones all the time. A cell's own places serve its rays from
the frame after its first (`TexelGuide::own`): in the frame another texel makes
the cell, this one's ray has already left by the board's.

The first finds of a place come before any cone. What one sample of a texel (a
ray, or what the lamps' rays bring it) brings over 4 times what the texel gets
is taken from it (`guide_keeps`): at the end of a history of 32 frames an
eighth of its light, which no eye finds on a wall. A ray is held to it by what
it would bring if the cosine alone sent the rays (`guide_most`), the measure by
which a place is learned: what is cut is what the guide goes on to learn. By
what the ray counts, up to 3 times that, a wall filling a sixth of a floor's view
was cut with every ray and never learned, and its colour went to all the floor
round it: before a red and a green wall in the sun the floor had 0.69 and 0.58 of
their light; now 0.94 and 0.78 (`gi_bounce_takes_each_material_s_colour`, 320x180,
against no limit). What it gets (`guide_gets`)
is the mean of its own late frames, the cell's mean counting for 8 more, so a
wall in the sun beside a dark room raises its own limit in a few frames and
keeps its light, and one in the shade has a low one.

The light taken is owed to the cell's texels. An account holds it and gives it
back the next frame, to each texel by what its own rays kept over its last 32
frames (`guide_given`, `GatherKept::kept`); what they had is what leaves the
account. So it is all there, once, and what lies in the shade stays dark. (A
running mean of what was taken gives a new cell's first finds back three times
over: a room too bright for a second after each move.)

What a texel's limit goes by counts what it is given back: by what it kept alone,
a texel often cut would lower its own limit until little but the cut light was
left. What it is given back by leaves that out, or a texel in the shade that once
had some of a find goes on having it. In Bistro's bar, lit by sunlit spots across
the street that one ray in 15,000 finds, that loop and the light given to all
alike put 0.009 of first-bounce light on the wall under a table that has 0.0004,
and twice its light on the shaded side of a pillar (0.049 for 0.021; now 0.000 and
0.028, 1920x1080 after 600 frames, RTX 4090).

Where the rays of a cell keep less than an eighth of what is taken
(`guide_tells`), which of them kept it is chance, and it goes to all alike: a dark
room that a few specks of sun light and nothing else. Nothing in the cell says
which of its texels see the specks, so some of their light is in the shade there
(a quarter of the open floor's in a test whose floor is a few cells wide).

What a ray met nearer than the cell is wide lights only a part of the cell, so the
cell owes only that part of what is taken (`guide_owed`: how far it is over the
cell's width). The glass posts of a lantern light each other from a finger's
breadth, with a hundred times what the wall beside them gets. All that was taken
from them went to whatever faces the same way within the cell, by the gather and by
the reflections: in `lamp_room` a counter's end had eight times its light (160x90).

The rest is the texel's own. The gather keeps it with the texel's ray
(`GatherKept::own`) and gives it back as much a frame as the texel gets, for as long
as a full history: a find by a lamp is a slow rise there. The reflections keep
nothing of a texel, and lose it. The room's bounced light against the path
tracer's: 0.97 with no limit, 0.93 so, 0.87 where the gather lost the rest too. Not
cut at all it was 0.96, with a soft flash beside a lamp (320x180, means of 8 frames).

Three things decide whether that light is seen where it belongs, all three
found under Bistro's awning, where half of it comes from the sunlit street in
one ray of twenty:

- *Soon.* Given back over 32 frames, half of it was still owed when a texel's
  history was full, and missing on the screen.
- *Near.* In cells of half a radian the awning's light went to the tables and
  the ground: 0.8 of its light for a second after each stop, and 1.1 to 1.3 of
  theirs.
- *By a mean.* Given back by what each ray had kept, the light was as uneven as
  the rays: it goes by the mean of a texel's last 32 frames.

A cell of few rays would take one find for its light. So its board owes what is
taken from it with it: all, less as the cell has had more finds
(`guide_shared`; 64 as bright as the brightest: half). A find in a thousand
rays goes back over the board's width, four times the cell's, of the same side
(one for all sides gave the awning's light to the ground under it: 1.5 times
its own), and the street's within the cell. The board's mean counts as 4096
rays beside the cell's own, too.

A cell that has seen only the dark finds the sun a billion times over what it
has found so far: what is taken of it is counted in wider steps (`GUIDE_TALL`),
none so small that the scene's brightest light does not fit (`guide_steps`), or
it would be cut and lost.

On the move some places are new to the guide every frame. A texel whose cell has
nothing to count in yet goes by its board and is counted there
(`guide_counter`); where the board is new too, by the probes, and the cell keeps
what is taken until it can give it back. (Unlimited, one such find in some
thousand rays was a big soft dot, seen most right after a move.) Only what is
taken before any light at all has been seen, one find in the scene's first
frame, is lost.

A place that brings less than twice what even light all round would from there
is dropped: the cosine's rays serve even light without noise.

A ray drawn past the drawn face, into which a normal map tilts the
hemisphere, is a sample of no light (`GATHER_LOST`), as in the path tracer:
traced, it met its own surface from inside and brought that surface's light
back (bright lines along a floor's joints).

What the cells hold (`GuideCell`) and what a frame tells them (`GuideTold`,
atomics) are two buffers. Every texel looks its cell up in the first, plain:
an atomic read costs 2.4 times a plain one on Vulkan and 3.5 times on DirectX 12
(reads scattered over 4 MiB, on an RTX Spark laptop).

Memory: 416 bytes a cell, 3.3 MiB, whatever the scene. A frame: up to 8 cones
a density (a texel's ray, and each lamps' hit that lights it: what lies behind its
surface is told by the point alone), the atomics of what
a ray tells its cell, and three passes over the 8192 cells. Checked against the
integral for the sun through a hole 10 cm wide, and for a street and the sky
through a window: `tests/pixel_gather.rs`.

## Reflections

`src/reflections.rs`, `shaders/gi_reflect.wgsl`. The node `gi_reflections`
(after the resolve, primary view, deferred lighting) traces a ray from each
traced pixel's specular lobe into the stream `gi_reflections` and follows
it. Every stream holds the rays there are and nothing else (a traced pixel
that is sky or rougher than the limit has none, a path that ends has no
further one), packed on the GPU, and is dispatched indirectly. A hit sends back the radiance cache's light as its diffuse lobe reflects
it (`gi_hit_light`, specular apart: none for a metal), its material's
emission, and what its specular lobe reflects (the split sum, as the
lighting composites a pixel): from a further ray while the hit is smoother
than the limit and the path has bounces left (streams
`gi_reflections_bounce_1..3`, a pass and the tracers each), else from the
probes along the lobe. The frame's denoiser filters the paths as a radiance
signal, published as an indirect-specular layer. Surfaces rougher than the
limit take the probes' light along their lobe. Settings (`gi` group):
`reflections` (off, half: default, full), `reflection_max_roughness` (0.5),
`reflection_bounces` (0 to 3, default 0: opt-in) and `reflection_screen_hits`
(default on: a ray's hit that the last frame showed takes that pixel's lit
colour from the frame's history and its path ends there; the hit is as sharp
and as fully lit as on screen, with the camera's glints on glossy surfaces,
and every other hit is lit from the cache; Helio's
`docs/architecture/rendering.md`, r4). Memory a traced pixel: 40
bytes of path, and 84 a stream (its rows and their texels); work follows the
rays there are. It claims a specular
layer after screen-space and planar reflections; with both on, none is left
and it logs that it is off. The design and what is open: Helio
`docs/architecture/rendering.md`, section 6.

**A rough lobe has a guide too.** A lobe wider than what one find stands for
(`lobe_is_wide`) meets a small bright place as rarely as the gather's cosine
does: walking through Bistro's bar its polished wall was full of pale spots, gone
with traced reflections off. So these rays have the guide's code
(`gi_guide.wgsl`, `gi_guide_learn.wgsl`) with cells of their own: what brings a
lobe its light is not what brings the cosine its. A ray goes to a place with the
same probability, else by the lobe, and counts by the lobe's density over the
mixture's. A place the lobe finds as often by itself gets none (`lobe_guide`: a
mirror's image keeps every ray). Its cell, the place it went to and the places' part of
the rays are kept with it (`sent_pack`), so its light reads no place again. What a sample brings past 4 times what its cell
gets is taken, owed and given back as the gather's is, but by the cell's mean, not
by the texel's own late frames: Bistro's lamps stand in their bulbs, a centimetre
from glass that is then a million times as bright as the room, and a texel whose
lobe met it raised its own limit with each find until it was a white disc, for
hundreds of frames under a still camera. By the cell's mean the discs are gone and
the light is within 0.06 of what it was (the bar's door, panelling, front and wall,
over the path tracer's). A narrower lobe finds the same as its neighbours each time
and has none of this. It costs three passes over 8192 cells and their 3.3 MiB, where
reflections are traced.

## Costs

The budgets below are a 60 Hz frame's (`helio_gi_api::BUDGET_RATE`). A
faster frame has its share of them (`frame_pace`): the light settles in the
same time, for the same rays a second, whatever the rate, so at 165 Hz a
frame has 36% of the probes in turn and of the cache's cells. The settled
cells' refresh while bounced light moves takes about as long at every rate too
(every third frame at 60 Hz is every ninth at 165). A slower
frame has one frame's, no more. The probes that came into the clipmap wait
for no share.

2720 probe updates a frame at most (174k probe rays; fewer by three in four
of the probes no surface reads) and the cache's light by need
(32,768 rays a frame at most; light queries and shadow rays at most two a
cache ray and one a probe ray, 239,616; and 128 rays from the lamps, with one
more shadow ray a cell lit, one a cache ray whose hit is close to a lamp with an
extent and one a lamps' ray that met what such a lamp lights: 41,088).
GI's own passes are the generation, the cache's walks and rays, the hits'
light (cache reads and marks, the light queries), the shadow rays, the
integration and the fold; the light choice's and evaluation's cost is
theirs, the tracers' theirs. What each scales with: the probes' work with
the probes updated; the cache's walks with the cells in use; its rays,
queries, shadow rays and fold with the cells lit (the cap a setting), the
probes' own light queries with their hits the cache has no light for, the
gather's one a hit; a read one level (one bucket of 16 slots, the next where that is full), more
next to an occluder that splits a cell (at most 3). CPU work a
frame: the probes that came in and the update list, four small uploads,
nothing read back; bind groups are kept while their inputs stay. Memory: 6 x 24^3 probes x 308 bytes (26 MB); the
cache's slots and queue, entries, lives and lists (about 162 bytes a slot,
40.5 MiB at 2^18); GI's stream's rows (84 bytes a ray, 17.4 MB), the light
batch's (64 bytes a query, 15.3 MB), the shadow stream's (48 bytes a row,
13.5 MB) and the pending light (16 bytes a ray, and 36 more a cache ray,
4.5 MB). Measured: `docs/architecture/rendering.md` (Helio), section 5,
"The radiance cache".
