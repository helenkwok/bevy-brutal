# Galaxy modelling research for the synthetic (paid) build

Written 30 Nov 2026 (ACDT). This replaces the lost 15 Nov report (`out/quality/galaxy_modelling_research.md`, wiped with the box). It builds on the recovered summary and re-checks each source. **Not legal advice.**

**Product split this document serves.** The free build ships real Gaia DR3, Hipparcos and GCNS data (RS1, see [real_starfield.md](real_starfield.md)) under their non-commercial licences. The paid sci-fi build uses a synthetic galaxy. That galaxy must contain **no rows of, and nothing derived from**, NC catalogues. Clean-room rule: Gaia, Hipparcos, GCNS and Planck stay out of the paid build's shipped data **and** out of its calibration and validation pipeline.

**Evidence tags** used throughout:
- **verified**: read on the primary page or file during this pass (30 Nov 2026), with the link given.
- **secondary**: from a search summary, a third-party page or the earlier (lost) report. Not re-read at the source in this pass.
- **unverified**: no statement found, or not checked.

Numbers below are quoted from the papers named next to them. Anything I calculated myself is labelled **own arithmetic**.

---

## 1. Openly usable data (commercial use allowed)

| Source | Licence / terms | Tag | What the paid build can take | Gaia/Hipparcos inside? |
|---|---|---|---|---|
| SDSS public data releases | "All SDSS data released in our public data releases are considered in the public domain"; SDSS images are CC BY. [Image use policy](https://www.sdss.org/collaboration/image-use-policy/) | verified | Star counts, colour distributions and the Jurić 2008 / SEGUE fits as validation targets | No |
| 2MASS and WISE/AllWISE (IRSA) | **CC0** per NASA policy for public IRSA data; commercial use allowed without permission; acknowledge IRSA and the mission. Exceptions on the same page: **Euclid data are CC BY-NC 3.0 IGO** and DSS is NC, so keep Euclid and DSS out of the paid build. [IRSA terms](https://irsa.ipac.caltech.edu/data_use_terms.html) (last updated 2026-11-23) | verified (IRSA terms page, checked 2026-12-01) | NIR star counts by (l, b, mag), bulge and disc shape checks | No |
| NASA / MAST missions (Kepler, TESS, HST, ...) | "Most data hosted at MAST are in the public domain. Per NASA policy, they are licensed under CC0." HLSPs are CC BY 4.0. [MAST data use](https://archive.stsci.edu/publishing/data-use) | verified | Anything mission-level. HLSPs only with attribution. | Some HLSPs are built on Gaia. Check each one. |
| SFD 1998 2-D dust map (Schlegel, Finkbeiner & Davis, ApJ 500, 525) | **CC0 1.0**, deposited by D. Finkbeiner (an SFD author) on Harvard Dataverse in 2016. [doi:10.7910/DVN/EWCNL5](https://doi.org/10.7910/DVN/EWCNL5) | verified (Dataverse API: licence CC0-1.0, depositor Finkbeiner) | Full-sky E(B−V) at infinity: the sky-background dust lanes and the extinction "budget" per sightline | No (IRAS + COBE/DIRBE) |
| HI4PI 21-cm HI survey (HI4PI Collab. 2016, A&A 594, A116) | CDS HiPS of the cubes and N_HI maps: **ODbL-1.0**, copyright CNRS/Unistra. [HiPS properties](https://alasky.cds.unistra.fr/HI4PI/P_HI4PI_NHI/properties). The VizieR FTP originals fall under the VizieR rules (below). | verified for the HiPS; the VizieR ReadMe has no separate copyright line (secondary) | Gas-disc shape, flare and warp, and the HI column for nebula and dust density | No (Effelsberg + Parkes radio) |
| Bayestar19 3-D dust (Green et al. 2019, ApJ 887, 93) | **CC0 1.0** on Harvard Dataverse. [doi:10.7910/DVN/2EJ9TX](https://doi.org/10.7910/DVN/2EJ9TX) | verified | Licence-wise usable. **Clean-room caveat**: built on Gaia DR2 parallaxes (abstract, [arXiv:1905.02734](https://arxiv.org/abs/1905.02734)). Recommended: keep it out of the paid pipeline, or at most read a few published summary numbers from the paper. Never sample the cube. | **Yes (Gaia DR2)** |
| Lallement et al. 2022 3-D dust (A&A 661, A147) | Paper is CC BY 4.0. The data cube is on VizieR/EXPLORE with no separate data licence found. VizieR's default terms: "free of usage in a scientific context"; commercial use "subject to rules depending of the origin". [VizieR rules](https://cds.unistra.fr/vizier-org/licences_vizier.html) | verified (paper and VizieR rules); data licence unverified | **Avoid in the paid build**: built on Gaia EDR3 + 2MASS, and the commercial terms are unclear. Fine for the free build. | **Yes (Gaia EDR3)** |
| Reid et al. 2019 maser parallaxes (ApJ 885, 131) | Article © 2019 AAS, all rights reserved ([IOP page](https://iopscience.iop.org/article/10.3847/1538-4357/ab4a11)); arXiv non-exclusive licence. The fitted parameters are facts (see §5): implement them, don't copy the tables or figures. | verified | Spiral-arm skeleton (Table 2, below), R0 = 8.15 ± 0.15 kpc, Θ0 = 236 ± 7 km/s | No. VLBI masers; the paper notes Gaia can't see through plane dust. |

**CDS/VizieR in general** (verified, [CDS legals](https://cds.unistra.fr/legals/)): each dataset keeps its producer's licence. Datasets with only public information are under the Etalab Open Licence, ODbL or CC BY. VizieR tables from journals default to "scientific use" plus the journal's copyright policy. So check each catalogue's ReadMe before taking a VizieR table into the paid pipeline.

### NC sources to keep out of the paid build

| Source | Terms | Tag |
|---|---|---|
| Gaia, Hipparcos (all reductions), Planck | ESA Space Science Archives: CC BY NC 3.0 IGO; "prior to any commercial use ... including any use or application that directly or indirectly generates a financial gain", ask `data.licences@esa.int`. Credit lines: Gaia "ESA, Gaia DPAC"; Hipparcos "ESA"; Planck "ESA, Planck Collaboration". [ESDC T&C](https://www.cosmos.esa.int/web/esdc/terms-and-conditions) | verified |
| GCNS (Smart et al. 2021) | CC BY-NC 4.0 (see `CREDITS.md`) | verified earlier, unchanged |
| DSS and Guide Star Catalogues (GSC 1/2) | CC BY-NC-SA 4.0 per MAST | secondary (MAST DSS/GSC page via search) |
| Anything Gaia-derived (Bayestar19, Lallement, Bailer-Jones distances, StarHorse, Gaia-based HLSPs, the Mamajek colour table used by RS1) | Licence may be permissive, but it breaks the clean-room rule | policy |

> RS1's colour LUT goes BP−RP → Teff (Mamajek) → Planck × CIE → sRGB (`tools/real_starfield/manifest.py`). The paid build must not reuse that LUT. It should go **Teff from the stellar model → Planck × CIE 1931 (Wyman et al. 2013 analytic CMF fit) → sRGB**. That path is pure physics, and its Planck/CIE half is already in the repo.

---

## 2. Published models to implement from the papers

Equations and parameter values from papers can be re-implemented (see §5). Code is a separate question: its licence decides whether it can link into a closed build.

### 2.1 Structure and mass

| Model | Key published values | Inputs (clean-room check) | Tag |
|---|---|---|---|
| **McMillan 2017**, MNRAS 465, 76, [arXiv:1608.00971](https://arxiv.org/abs/1608.00971) | Posterior means (abstract): R0 = 8.20 ± 0.09 kpc, v0 = 232.8 ± 3.0 km/s, total stellar mass (54.3 ± 5.7)×10⁹ M☉, virial mass (1.30 ± 0.30)×10¹² M☉. Six components: bulge, DM halo, thin and thick discs, HI (1.1×10¹⁰ M☉) and H₂ (1.2×10⁹ M☉) gas discs. Fixed disc scale heights: z_d,thin = 300 pc, z_d,thick = 900 pc. **Table 3 best-fit model:** Σ0,thin = 896 M☉ pc⁻², R_d,thin = 2.50 kpc; Σ0,thick = 183 M☉ pc⁻², R_d,thick = 3.02 kpc; ρ0,b = 98.4 M☉ pc⁻³ (M_b = 9.23×10⁹ M☉); ρ0,h = 0.00854 M☉ pc⁻³, r_h = 19.6 kpc; R0 = 8.21 kpc, v0 = 233.1 km/s, M★ = 5.43×10¹⁰ M☉, M_v = 1.37×10¹² M☉, c_v′ = 15.4, K_z,1.1,☉ = 73.9×(2πG) M☉ pc⁻², ρ_h,☉ = 0.0101 M☉ pc⁻³. | Pre-Gaia: masers (Reid 2014), Sgr A* proper motion, terminal velocities. Gaia appears only as future work and in optional orbit utilities. | verified (PDF, Table 3 transcribed 2026-12-18) |
| **Jurić et al. 2008**, ApJ 673, 864, [astro-ph/0510520](https://arxiv.org/abs/astro-ph/0510520) | About 48 M SDSS stars. Thin disc H₁ = 300 pc, L₁ = 2600 pc. Thick disc H₂ = 900 pc, L₂ = 3600 pc, local normalisation 12%. Halo oblate, c/a = 0.64, r^−2.8, local halo/thin = 0.5%. Errors ≲ 20% (disc scales). | SDSS only (public domain) | verified (abstract) |
| **Bovy et al. 2016**, ApJ 823, 30, [arXiv:1509.05796](https://arxiv.org/abs/1509.05796) | 14,699 APOGEE red-clump stars. High-[α/Fe] mono-abundance populations are exponential with R_d = 2.2 ± 0.2 kpc and constant scale height. Low-[α/Fe] populations peak at 5–13 kpc and flare. Intermediate h_Z ≈ 300–600 pc. | APOGEE + 2MASS, pre-Gaia | verified (abstract) |
| **Bland-Hawthorn & Gerhard 2016**, ARA&A 54, 529, [arXiv:1602.07702](https://arxiv.org/abs/1602.07702) (**full text read**) | R0 = 8.2 ± 0.1 kpc, z0 = 25 ± 5 pc (Sun above the plane), V_g,☉ = 248 ± 3 km/s, M_• = (4.2 ± 0.2)×10⁶ M☉, M★ = (5 ± 1)×10¹⁰ M☉, SFR 1.65 ± 0.19 M☉/yr (Licquia & Newman, Kroupa IMF). Thin disc R^t = 2.6 ± 0.5 kpc, z^t = 300 ± 50 pc. Thick disc R^T = 2.0 ± 0.2 kpc (high-α definition), z^T = 900 ± 180 pc, f_ρ = 4 ± 2% local. Box/peanut bulge φ_bp = 27 ± 2°, (b/a) = 0.5 ± 0.05, (c/a) = 0.26, h = 180 pc. Bulge stellar mass (1.4–1.7)×10¹⁰ M☉ in the VVV region. Long bar φ_lb = 28–33°, half-length 5.0 ± 0.2 kpc, thin/superthin bar scale heights 180/45 pc, masses ≈ 7×10⁹ / 3×10⁹ M☉. Bar pattern speed Ω_b = 43 ± 9 km/s/kpc, corotation 4.5–7.0 kpc. Stellar halo ≈ 3–4×10⁸ M☉ (quoted ranges). NSD ≈ 1.4×10⁹ M☉, h = 45 pc. NSC r_h = 4.2 pc. | Review of pre-2016 literature, mostly pre-Gaia. Some inputs (e.g. local kinematics) trace back to Hipparcos-era studies. See the §5 note on "published scalars". | **verified** (margin-note values read from the arXiv v2 HTML) |
| **Reid et al. 2019** spiral arms (Table 2) | Log-periodic arms: ln(R/R_kink) = −(β − β_kink) tan ψ, β = 0 toward the Sun, increasing with rotation. Per arm (R_kink kpc; ψ< / ψ> deg; width kpc): 3-kpc 3.52; −4.2/−4.2; 0.18. Norma 4.46; −1.0/19.5; 0.14. Sct-Cen 4.91; 14.1/12.1; 0.23. Sgr-Car 6.04; 17.1/1.0; 0.27. Local 8.26; 11.4; 0.31. Perseus 8.87; 10.3/8.7; 0.35. Outer 12.24; 3.0/9.4; 0.65. Mean pitch of the major arms ≈ 10°; a four-arm spiral is favoured. | VLBI masers | verified (Table 2 read from the arXiv PDF) |
| **Lin & Shu 1964**, ApJ 140, 646, [doi:10.1086/147955](https://doi.org/10.1086/147955) | Quasi-stationary spiral density wave. Arms are a pattern rotating at Ω_p, not material arms: stars drift through them, and young (blue, short-lived) stars and gas pile up in them. | Theory | verified (ADS record via search; full text not reread) |

### 2.2 Stellar populations

| Ingredient | Published form | Tag |
|---|---|---|
| **Kroupa 2001 IMF**, MNRAS 322, 231, [astro-ph/0009005](https://arxiv.org/abs/astro-ph/0009005) | ξ(m) ∝ m^−α, with α0 = 0.3 ± 0.7 (0.01–0.08 M☉), α1 = 1.3 ± 0.5 (0.08–0.5), α2 = 2.3 ± 0.3 (0.5–1), α3 = 2.3 ± 0.7 (≥ 1) (eq. 2). Piecewise power law, so an exact inverse-CDF sampler is trivial on the GPU. | verified (PDF) |
| **Chabrier 2003 IMF**, PASP 115, 763, [astro-ph/0304382](https://arxiv.org/abs/astro-ph/0304382) | Disc single-star IMF: lognormal for m ≤ 1 M☉ (A = 0.158, m_c = 0.079, σ = 0.69 in log m), power law x = 1.3 ± 0.3 above (Table 1). | verified (PDF) |
| Star-formation history | BHG16 SFR 1.65 M☉/yr (present day). For the time shape, recommended: a parametric SFH with a design parameter per component (e.g. a thick disc as a short early burst, a thin disc roughly constant or slowly declining). This follows the Besançon approach (thin disc in age bins, thick disc a ~2 Gyr burst: [Besançon description](https://model.obs-besancon.fr/modele_descrip.php)). | verified (the Besançon description); the specific shape is a design choice |
| Age–metallicity relation (AMR) and radial [Fe/H] | Use a shallow/flat mean [Fe/H](age) with broad scatter (~0.5 dex) and a negative midplane radial gradient (~−0.075 dex/kpc, flattening with |z|), separating an older α-rich thick disc (nearly R-independent MDF) from a younger, radially migrating α-poor thin disc. **Vetted non-ESA sources (no Hipparcos or Gaia inputs):** **Martig et al. 2016**, MNRAS 456, 3655, [arXiv:1511.08203](https://arxiv.org/abs/1511.08203) (APOGEE DR12 + Kepler asteroseismology, 1,475 calibration giants applied to 52,286 APOGEE stars and 14,685 red-clump stars; α-rich sequence significantly older than α-poor, broad metallicity scatter at fixed age); **Hayden et al. 2015**, ApJ 808, 132, [arXiv:1503.02110](https://arxiv.org/abs/1503.02110) (69,919 SDSS-III/APOGEE DR12 red giants, 3 < R < 15 kpc; radial gradient and skewness flip from inner to outer disc, high-α MDF independent of R). *Avoid for clean-room paid build:* Geneva–Copenhagen and Feuillet et al. 2016 ([arXiv:1511.04088](https://arxiv.org/abs/1511.04088), Hipparcos distances) and Feuillet et al. 2019 ([arXiv:1908.02772](https://arxiv.org/abs/1908.02772), Gaia DR2 distances). | verified (PDFs checked 2026-12-18) |
| **Hurley, Pols & Tout 2000**, MNRAS 315, 543, [astro-ph/0001295](https://arxiv.org/abs/astro-ph/0001295) (**full text read**) | Analytic L(t, M, Z), R(t, M, Z) and core mass from the ZAMS through to remnants, "for the most part ... accurate to within 5%" of detailed models. Fitted to models for Z = 0.0001–0.03. Coefficients in the Appendix; ZAMS from Tout et al. 1996. Gives L, R → Teff → colour with no isochrone tables at all. The formulae are fits to the Pols et al. (1998) stellar-evolution models; Hipparcos is mentioned only in the introduction as motivation, not as a fitting input. | verified (PDF) |
| MIST isochrones | Official grids on mist.science carry "© MIST. All rights reserved" and no data licence (checked 2026-12-15), so treat them as not cleared for the paid build without written permission. Commercially usable alternatives, both CC BY 4.0 per the Zenodo API (checked 2026-12-15): [Gossage 2019 rotating isochrones and EEP tracks](https://doi.org/10.5281/zenodo.8008601) (MIST v1.0 physics, [Fe/H] -0.45 to +0.45, 0.1-8 M☉, to first thermal pulse), and [MESA r11701 modified for MIST v2](https://doi.org/10.5281/zenodo.15213406) (to compute an own grid). MIST_codes on GitHub is MIT. Use theoretical columns (mass, age, log L, log Teff) only, not the Gaia/Hipparcos filter-set photometry. | official grids: verified all-rights-reserved; Zenodo alternatives: verified CC BY 4.0 |
| PARSEC/CMD isochrones | No licence statement found | unverified |
| MESA (to compute our own grid) | LGPL-3.0 ([MESAHub/mesa](https://github.com/MESAHub/mesa), GitHub API) | verified |

**Recommendation:** Hurley 2000 formulae in a Slang compute shader. This is the cleanest path: paper equations, no table licence questions, cheap per star. If more fidelity is needed later, generate an own grid with MESA (LGPL is fine as an offline tool; we only ship outputs).

### 2.3 Population-synthesis codes and potentials

| Code | Licence | Use in a closed paid build | Tag |
|---|---|---|---|
| Besançon Galaxy Model | Web service only (login required); no source release or code licence found. Since 2017 its kinematics are fitted to RAVE + **Gaia DR1**. | Implement Robin et al. 2003 (A&A 409, 523) equations; don't use service outputs in the paid pipeline | verified (site); code licence n/a |
| TRILEGAL (Girardi et al. 2005, A&A 436, 895) | Web form only, run on the authors' server; no code licence found | Implement from the paper. Outputs' reuse terms are unknown. | verified (help/FAQ pages); licence unverified |
| Galaxia (Sharma et al. 2011) | SourceForge: GPLv3. The Rust port `exonit-project/galaxia-rs` is AGPL-3.0. (The earlier report said AGPL-3.0 for a GitHub copy; that repo wasn't found now.) | Can't link into closed code. Implementing the paper is fine. | verified (SourceForge, GitHub API) |
| GalPot (McMillan) | GPL-3.0 | Same: re-implement, don't link | verified (GitHub API) |
| galpy (Bovy) | BSD-3-Clause; has a McMillan17 potential | OK for offline tooling and porting with notice | verified (GitHub API) |
| AGAMA | Its own code BSD/MIT; links GSL, so builds are GPL | Port algorithms; don't ship a GSL-linked binary | verified (LICENSE file) |
| dustmaps (Green) | BSD-2 / GPL-2 dual files in the repo | Offline query tool only | verified (repo listing) |
| COSMIC (contains the Hurley SSE/BSE) | MIT (repo licence) | A reference implementation to check our Hurley port against | verified (GitHub API); embedded-Fortran terms not separately checked |

---

## 3. Game techniques

**SpaceEngine** ([2010 dev blog](https://spaceengine.org/news/blog100201/), verified):
- Hierarchical octree, 10 levels. Level 0 holds the brightest stars and level 9 dim red dwarfs.
- Per-node star density follows "a typical luminosity function for the vicinity of the Sun", shaped by the spiral pattern, disc, bulge and halo with exponential falloff. There are more young blue giants in the arms.
- Nodes are generated and removed on demand. Each star gets a unique seed, so the same stars always reappear. A star's "name" is (galaxy, level, node, index).
- Generation kept up at about 1 kpc/s. Faster flight showed empty seams, so it reduced recursion depth with speed.

**Elite Dangerous Stellar Forge** ([80.lv interview with Doc Ross, 2018](https://80.lv/articles/generating-the-universe-in-elite-dangerous), verified):
- Top-down: "galaxy-scale material and age distribution functions" plus the Milky Way's mass give the amount of matter per sector and its age. A top-down distribution map "is one of the only non-programmatic resources" and fixes the shape of the arms and bulge.
- A 64-bit ID packs the sector x, y, z, the layer of an **eight-layer octree**, the system index and the body index.
- Real stars from **Hipparcos and Gliese** seed the procedural galaxy. Frontier's licensing arrangement for that isn't public.
- Planet noise runs in GPU compute with double or dual-float precision.
- **GDC:** no Stellar Forge GDC talk found. GDC Vault has only Braben's 2011 "Classic Game Postmortem: ELITE" about the 1984 game ([GDC Vault](https://www.gdcvault.com/play/1014628/Classic-Game-Postmortem)). Other public sources: a 2017 Frontier livestream with Dr Kay Ross, and Braben's 2012 Kickstarter-era procedural-generation video (secondary).

**Density-wave spirals.** Following Lin & Shu, spirals are a density *modulation* rather than a separate population. For each star, sample the axisymmetric disc density, then multiply by `1 + A(age) · Σ_arms exp(−d_arm² / 2w²)`:
- `d_arm` is the in-plane distance to the nearest Reid 2019 arm segment, and `w` is the arm width.
- `A(age)` is large for young stars (O/B, gas, HII regions) and goes toward 0 for old stars, since old stars have been smeared by many arm passages.
- Rotating the pattern at Ω_p relative to the stars is optional and purely cosmetic for us.

**Deterministic, stateless hashing.** A star is a pure function `star(node_key, i)`:
- `node_key = hash(level, ix, iy, iz, universe_seed)` uses a 64-bit integer mix such as SplitMix64 or PCG. No RNG state is carried, so it is the same on CPU and GPU, order-independent and parallel.
- Star count per node: `N ~ Poisson(∫_node ρ(x) dV · f_level)`. Here `f_level` is the fraction of the luminosity function assigned to that level. Positions come from rejection sampling against ρ in the node AABB.
- The IMF mass comes from an inverse CDF (Kroupa is piecewise analytic). Age comes from the component SFH and [Fe/H] from the AMR. L, R and Teff come from Hurley 2000, colour from Planck × CIE.
- f64 coordinates stay on the CPU side as node origins (the existing f64 nested frames). The GPU works in node-relative f32/u32, exactly like RSTILE01.

**GPU generation in Slang compute.** A `galaxy_gen.slang` kernel takes a list of requested node keys. Per workgroup it loops `i < N` and writes 16-byte records into a node-slot buffer in the **same layout as RSTILE01 `TileStar`**, giving one shared render path. Rendering, PSF splats and tonemapping are unchanged. This is also the GPU-side decode path Helen wanted for RS1, so both builds share it.

**Mapping to RSTILE01 / TileStream** (`crates/planet/src/starfield.rs`):
- Keep `TileNode` (bounds, magnitude bounds, star count) and the brightness-prioritised, best-first plan with its completeness magnitude.
- Add a generator `Backing` beside the file-mapped one. A plan request then dispatches compute instead of reading bytes, and the LRU slots become GPU buffers.
- Node magnitude bounds come analytically from the level → absolute-magnitude band (the SpaceEngine approach), so the planner can cull before generating.
- No star tiles on disk for the paid build. Only the model parameters, a few KB, plus optional hand-authored "landmark" overrides.

---

## 4. Recommended pipeline and milestones

Pipeline: **parameters (papers) → analytic density ρ(x, component) → octree level/LF split → per-node Poisson + hash → IMF/age/[Fe/H] → Hurley L, R, Teff → Planck×CIE colour → TileStar records → existing renderer.** Validation compares *distributions* against published or public-domain numbers. Never compare against catalogue rows.

| M | Deliverable | Validation (clean sources only) |
|---|---|---|
| M0 | `galaxy-model` crate: parameter set (McMillan17 / Jurić08 / BHG16 values, cited inline), ρ(R, z) per component, a deterministic hash, unit tests | Integrated stellar mass vs 5.43×10¹⁰ M☉ (McMillan) and 5 ± 1×10¹⁰ M☉ (BHG16); local thick/thin ratio 4–12% |
| M1 | CPU reference generator: per-node Poisson, IMF sampler, star count | IMF histogram vs Kroupa eq. 2 (KS test); total N vs the scale check below; bit-identical regeneration |
| M2 | Populations: SFH, AMR, Hurley 2000 port; Teff → colour LUT from physics | Hurley port vs COSMIC/SSE outputs (MIT reference) for an M, Z grid; the solar model reproduces the Sun (L☉, R☉, Teff ≈ 5772 K at 4.6 Gyr) |
| M3 | Structure detail: bar/b-p bulge (BHG16), Reid 2019 arms as density-wave modulation, thick disc, halo | Synthetic SDSS-like counts vs Jurić 2008 disc and halo fits; arm tangency longitudes vs Reid Table 2 / Bronfman priors; bar angle 27° |
| M4 | Dust: SFD (CC0) 2-D at infinity + an analytic 3-D double-exponential dust disc scaled to reproduce SFD per sightline; HI4PI for gas/nebula density | Rendered extinction vs SFD E(B−V) map; dust lanes in all-sky render |
| M5 | Slang compute generator → TileStar buffers; TileStream generator Backing; GPU decode shared with RS1 | GPU vs CPU bit-equality per node; 60 fps at 163.84 pc/s with no seams; Vulkan validation 0 errors |
| M6 | Visual and gameplay: all-sky contact sheet from Sol-like position, flights through arms, bulge and halo; landmark overrides (hand-authored, fictional) | 2MASS-like NIR all-sky density shape (bulge peanut, plane) vs published 2MASS star-count maps; Helen's image review |

**Star-count scale check (own arithmetic).** Mean stellar mass under the Kroupa 2001 IMF (0.08–120 M☉) ≈ 0.58 M☉. Over 0.08–1 M☉, roughly the long-lived population, it's ≈ 0.29 M☉ (numerical integration of eq. 2). Dividing the McMillan 2017 stellar mass of 5.43×10¹⁰ M☉ gives **N ≈ 0.9–1.9×10¹¹ stars**; with BHG16's 5×10¹⁰ M☉ it gives 0.9–1.7×10¹¹. That's the right order (~10¹¹) for a generator target. It isn't a published count, and it ignores remnants and brown dwarfs. With ~10¹¹ stars, M5 must stay fully procedural: at 16 B per star that's about 1.6 TB, which can't be stored.

---

## 5. Legal notes (not legal advice)

- **Facts vs databases.** In the US, facts such as a star's position, a disc scale length or an IMF slope aren't copyrightable (*Feist v. Rural*, 1991). Selection and arrangement can be. Equations and parameter values from papers can be implemented; the paper's text, figures and tables as laid out stay copyrighted (e.g. Reid 2019 is "© 2019 AAS, all rights reserved").
- **EU sui generis database right** (Directive 96/9/EC) protects substantial extraction or re-use of a database's contents, even if they're facts. Bulk-using Gaia/Hipparcos rows, or any VizieR table, commercially is the risk. A handful of famous stars is much lower risk but not zero. In the paid build, fictional landmarks avoid the question.
- **Derivative concern.** A generator fitted to Gaia, or with real stars as seeds as Elite does with Hipparcos, could be argued to be a derivative of the database. Hence the clean-room rule. There is no Gaia/Hipparcos/GCNS/Planck/Bayestar/Lallement/Mamajek-table anywhere in the paid build's data, fitting or validation scripts; validation uses SDSS (PD), 2MASS/WISE (CC0 via IRSA), MAST CC0, SFD (CC0), HI4PI (ODbL) and published parameters.
- **Published scalars that trace back to ESA data.** Review numbers (e.g. some BHG16 local values) partly derive from Hipparcos-era studies. Quoting a published scalar isn't using the ESA dataset, and that's generally treated as fact. If Helen wants the strictest line, prefer the non-ESA-input sources already marked above (McMillan17, Jurić08, Bovy16, Reid19, Kroupa01, Chabrier03, Hurley00).
- **Keeping the paid build clean in practice:**
  - a separate cargo feature or crate (`galaxy-synth`) with no dependency on `tools/real_starfield/` or RS1 tiles;
  - a CI check that the paid bundle contains no `*.rstile`, RSRC or catalogue files;
  - a `DATA_PROVENANCE.md` listing every parameter's paper.
  - The free real-data build stays separate, with no purchase prompts, as discussed earlier.
- **ODbL (HI4PI).** Rendered images and gameplay are "Produced Works": attribution notice only. Redistributing a modified HI4PI-derived *database* would have to be under ODbL.
- **Commercial use of ESA data** is still possible by asking `data.licences@esa.int`, if the paid build ever wants real stars.

---

## 6. Status of the earlier open items

| Item | Result |
|---|---|
| HI4PI licence | **Resolved:** ODbL-1.0 (CDS HiPS); radio data, no Gaia |
| SFD licence | **Resolved:** CC0 1.0, deposited by Finkbeiner |
| Lallement licence | **Partly:** paper CC BY 4.0; data under the VizieR default (scientific use; commercial terms unclear); Gaia-derived, so excluded from the paid build |
| Reid 2019 terms and values | **Resolved:** AAS copyright on the text; values transcribed (Table 2, R0, Θ0); no Gaia inputs |
| Besançon / TRILEGAL licences | **Resolved as "no code release / no licence"**: web services only; implement from the papers |
| Bland-Hawthorn & Gerhard full text | **Resolved:** read; values in §2.1 |
| Hurley 2000 | **Resolved:** read; analytic L, R, core mass for Z 0.0001–0.03; COSMIC (MIT) as reference |
| Elite GDC talk | **Resolved negative:** none found; the 80.lv interview is the best primary source |
| Lin–Shu reference | **Resolved:** ApJ 140, 646 (1964), doi:10.1086/147955 |

**Closed 2026-12-01:** IRSA's terms page now verified (2MASS/WISE CC0; Euclid at IRSA is CC BY-NC 3.0 IGO, so avoid it in the paid build).

**Closed 2026-12-15:** MIST. Official grids are all rights reserved; CC BY 4.0 MIST-physics grids and the MIST v2 MESA build on Zenodo are usable instead.

**Closed 2026-12-18:** McMillan 2017 Table 3 best-fit parameters transcribed from the arXiv PDF; non-ESA AMR and radial metallicity sources vetted (Martig et al. 2016 APOGEE+Kepler and Hayden et al. 2015 APOGEE DR12, with zero Hipparcos/Gaia inputs; Feuillet 2016/2019 flagged as ESA-dependent).

**Still unverified:** PARSEC data licence; the DSS/GSC licence wording at the MAST page itself; HI4PI VizieR ReadMe copyright; Lallement data licence; the earlier report's AGPL GitHub copy of Galaxia; Frontier's Hipparcos licensing.
