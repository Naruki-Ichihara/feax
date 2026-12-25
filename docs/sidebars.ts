import type {SidebarsConfig} from '@docusaurus/plugin-content-docs';

// This runs in Node.js - Don't use client-side code here (browser APIs, JSX...)

/**
 * Creating a sidebar enables you to:
 - create an ordered group of docs
 - render a sidebar for each doc of that group
 - provide next/previous navigation

 The sidebars can be generated from the filesystem, or explicitly defined here.

 Create as many sidebars as you want.
 */
const sidebars: SidebarsConfig = {
  // Tutorial/documentation sidebar
  tutorialSidebar: [
    'intro',
    {
      type: 'category',
      label: 'Getting Started',
      link: {
        type: 'doc',
        id: 'getting-started/index',
      },
      items: [
        'getting-started/overview',
        'getting-started/data_storage',
        'getting-started/solver',
        'getting-started/time_solver',
        'getting-started/installation',
      ],
    },
    {
      type: 'category',
      label: 'Examples',
      link: {
        type: 'doc',
        id: 'examples/index',
      },
      items: [
        'examples/load_as_argument',
        'examples/multi_gpu_direct',
        'examples/gigavoxel_topology_optimization',
        'examples/fluid_structure_coupling',
        'examples/kink_band',
      ],
    },
    {
      type: 'category',
      label: 'Basic Tutorials',
      link: {
        type: 'doc',
        id: 'basic/index',
      },
      items: [
        'basic/linear_elasticity',
        'basic/jit_transform',
        'basic/vmap_transform',
        'basic/batched_bc',
        'basic/hyperelasticity',
      ],
    },
    {
      type: 'category',
      label: 'Advanced Tutorials',
      link: {
        type: 'doc',
        id: 'advanced/index',
      },
      items: [
        'advanced/periodic_boundary_conditions',
        'advanced/potential_flow',
        'advanced/lattice_homogenization',
        'advanced/adaptive_topology_optimization',
        'advanced/narrowband_topology_optimization',
        'advanced/linear_buckling',
        'advanced/arc_length',
        'advanced/sparse_ad',
        'advanced/cohesive_fracture',
        'advanced/third_medium_contact',
        'advanced/cahn_hilliard',
        'advanced/laminated_plates',
        'advanced/batched_solves',
      ],
    },
    'solver_internals',
    'benchmarks',
  ],

  // API Reference sidebar - manually configured
  apiSidebar: [
    'api/index',
    'api/reference/feax/assembler',
    'api/reference/feax/basis',
    'api/reference/feax/csr',
    'api/reference/feax/DCboundary',
    'api/reference/feax/fe',
    'api/reference/feax/traced_params',
    'api/reference/feax/traced_structure',
    'api/reference/feax/solution',
    'api/reference/feax/mesh',
    'api/reference/feax/problem',
    'api/reference/feax/spgrid',
    'api/reference/feax/narrowband',
    'api/reference/feax/asd',
    'api/reference/feax/profiler',
    'api/reference/feax/solver',
    'api/reference/feax/utils',
    {
      type: 'category',
      label: 'Solvers',
      link: {
        type: 'doc',
        id: 'api/reference/feax/solvers/index',
      },
      items: [
        'api/reference/feax/solvers/options',
        'api/reference/feax/solvers/linear',
        'api/reference/feax/solvers/newton',
        'api/reference/feax/solvers/reduced',
        'api/reference/feax/solvers/amg',
        'api/reference/feax/solvers/eigen',
        'api/reference/feax/solvers/time_solver',
        'api/reference/feax/solvers/common',
        'api/reference/feax/solvers/direct/spsolve',
        'api/reference/feax/solvers/direct/umfpack',
        'api/reference/feax/solvers/direct/cholmod',
      ],
    },
    {
      type: 'category',
      label: 'Experimental',
      items: [
        'api/reference/feax/experimental/cmg',
        'api/reference/feax/experimental/narrowband',
        'api/reference/feax/experimental/mma',
        'api/reference/feax/experimental/xfem',
        'api/reference/feax/experimental/xfem_crack',
        'api/reference/feax/experimental/stripe',
      ],
    },
    {
      type: 'category',
      label: 'Topology Optimization (gene)',
      link: {
        type: 'doc',
        id: 'api/reference/feax/gene/index',
      },
      items: [
        'api/reference/feax/gene/optimizer',
        'api/reference/feax/gene/adaptive',
        'api/reference/feax/gene/filters',
        'api/reference/feax/gene/responses',
        'api/reference/feax/gene/mdmm',
        'api/reference/feax/gene/length_scale',
        'api/reference/feax/gene/mesh_extraction',
      ],
    },
    {
      type: 'category',
      label: 'Mechanics',
      link: {
        type: 'doc',
        id: 'api/reference/feax/mechanics/index',
      },
      items: [
        'api/reference/feax/mechanics/cohesive',
        'api/reference/feax/mechanics/copv',
        'api/reference/feax/mechanics/layered_solid_element',
        'api/reference/feax/mechanics/orientation',
        'api/reference/feax/mechanics/shell',
        'api/reference/feax/mechanics/tmc',
      ],
    },
    {
      type: 'category',
      label: 'Flat Toolkit',
      link: {
        type: 'doc',
        id: 'api/reference/feax/flat/index',
      },
      items: [
        'api/reference/feax/flat/graph',
        'api/reference/feax/flat/pbc',
        'api/reference/feax/flat/solver',
        'api/reference/feax/flat/unitcell',
        'api/reference/feax/flat/utils',
      ],
    },
  ],
};

export default sidebars;
