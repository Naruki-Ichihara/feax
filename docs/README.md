# FEAX Documentation

This directory contains the Docusaurus documentation site for FEAX (Finite Element Analysis with JAX).

Built with [Docusaurus 3.9.2](https://docusaurus.io/).

## Installation

```bash
npm install
```

## Local Development

```bash
npm start
```

This command starts a local development server at `http://localhost:3000/feax/`. Most changes are reflected live without having to restart the server.

## Build

```bash
npm run build
```

This command generates static content into the `build` directory and can be served using any static contents hosting service.

## Landing page

The site's front page (`src/pages/index.tsx`) is a full-viewport landing with
two WebGL scenes, both built on three.js and rendered client-side only.

The hero (`src/components/HeroCanvas`) is the GE jet engine bracket,
topology-optimised by FEAX on a narrow-band voxel grid, seen as an X-ray while
its resolution rises: the density field of every level of the multiresolution
run (2.4, 1.2, 0.6 and 0.3 mm cells, 17.2 million design cells at the finest)
is a 3D texture, ray-marched with nearest sampling so the voxels are drawn as
they are, and one level dissolves into the next by interpolating the two
fields, and once the finest level is in the X-ray gives way to a line drawing
of the finished part: the smoothed density isosurface, outlined in image space
wherever depth or normal jumps between neighbouring pixels. The straight lines
are the edges of the original bracket's CAD model. The
data is `static/data/ge_bracket_*` (gzip, about 1 MB in all, loaded coarse to
fine; the finest level is skipped on screens narrower than 900 px), written
from a finished run of `tools/ge_bracket_topopt.py` by

```bash
PYTHONPATH=.. JAX_PLATFORMS=cpu python tools/ge_bracket_hero_data.py \
    --run run030/ --step ge_bracket_rotated_nonds.step --out static/data
```

The bracket geometry is the 2013 GrabCAD "GE jet engine bracket challenge"
model, as the STEP shipped with
[dolfiny](https://github.com/michalhabera/dolfiny) (LGPL-3.0); the original
challenge geometry is for non-commercial use.

Further down, "Spot follows your pointer" (`src/components/SpotNeck`) is
Keenan Crane's Spot (CC0) as 37 573 tetrahedra with the hooves clamped: three
unit loads on the head are solved once with FEAX and combined on the GPU by
linearity, coloured by displacement or von Mises stress. Its data is
`static/data/spot_neck.bin`, from

```bash
PYTHONPATH=.. JAX_PLATFORMS=cpu python tools/spot_neck_data.py spot.obj static/data/spot_neck.bin
```

Both tools need feax with pyvista installed (the Spot tool also needs tetgen,
the bracket tool gmsh and scipy); CPU is enough. The introduction doc moved to
`/intro` to free the root route.

## Deployment

The documentation is automatically deployed to GitHub Pages when changes are pushed to the `main` branch via GitHub Actions (`.github/workflows/deploy-docs.yml`).

Live site: https://naruki-ichihara.github.io/feax/

## Structure

- `docs/` - Documentation markdown files
- `blog/` - Blog posts
- `src/` - React components and custom pages
- `static/` - Static assets (images, files, etc.)
- `docusaurus.config.ts` - Docusaurus configuration
- `sidebars.ts` - Sidebar navigation configuration
