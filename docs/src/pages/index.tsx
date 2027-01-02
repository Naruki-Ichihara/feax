import type {ReactNode} from 'react';
import {useEffect, useState} from 'react';
import clsx from 'clsx';
import Link from '@docusaurus/Link';
import useBaseUrl from '@docusaurus/useBaseUrl';
import BrowserOnly from '@docusaurus/BrowserOnly';
import GLBoundary from '@site/src/components/GLSafe';
import Layout from '@theme/Layout';
import CodeBlock from '@theme/CodeBlock';
import Tabs from '@theme/Tabs';
import TabItem from '@theme/TabItem';
import styles from './index.module.css';
import type {Stage} from '@site/src/components/HeroCanvas';
import BenchHighlights from '@site/src/components/BenchCharts';

const DISTRIBUTE = `import jax, jax.numpy as np
import feax as fe

mesh = fe.mesh.cylinder_mesh(5., 100., axis=(1., 0., 0.), mesh_size=0.5)  # TET4
x0, x1 = mesh.points[:, 0].min(), mesh.points[:, 0].max()
left, right = (lambda p: np.isclose(p[0], x0)), (lambda p: np.isclose(p[0], x1))
E, nu = 70e3, 0.3

class Elasticity(fe.problem.Problem):
    def get_tensor_map(self):
        def stress(u_grad, *args):
            mu, lmbda = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lmbda * np.trace(eps) * np.eye(3) + 2 * mu * eps
        return stress
    def get_surface_maps(self):
        return [lambda u, x, traction: np.array([0., 0., traction])]

problem = Elasticity(mesh, vec=3, dim=3, ele_type="TET4", location_fns=[right])
clamp = fe.DirichletBCSpec(location=left, component="all", value=0.)
bc = fe.DirichletBC.from_specs(problem, [clamp])
load = fe.TracedParams.create_uniform_surface_var(problem, 1e-3)
params = fe.TracedParams(volume_vars=(), surface_vars=[(load,)])

gpus = fe.CUDSSOptions(devices=(0, 1, 2, 3))      # one factorization across 4 GPUs
opts = fe.DirectSolverOptions(solver="cudss", cudss_options=gpus)
solver = fe.create_solver(problem, bc, solver_options=opts, linear=True, traced_params=params)`;

const BACKWARD = `u0 = fe.zero_like_initial_guess(problem, bc)

u = solver(params, u0)                                          # forward, across the GPUs
grads = jax.grad(lambda p: np.sum(solver(p, u0) ** 2))(params)  # adjoint, across the same GPUs`;

/**
 * While the landing page is mounted the navbar floats over the hero,
 * transparent, and only gains a backdrop once the hero has been scrolled past.
 * Both states are plain attributes on <html>, styled in src/css/custom.css.
 */
function useFloatingNavbar() {
  useEffect(() => {
    const root = document.documentElement;
    root.setAttribute('data-landing', '');
    const onScroll = () => {
      const past = window.scrollY > window.innerHeight * 0.8;
      if (past) root.setAttribute('data-landing-scrolled', '');
      else root.removeAttribute('data-landing-scrolled');
    };
    onScroll();
    window.addEventListener('scroll', onScroll, {passive: true});
    return () => {
      window.removeEventListener('scroll', onScroll);
      root.removeAttribute('data-landing');
      root.removeAttribute('data-landing-scrolled');
    };
  }, []);
}

function useReveal() {
  useEffect(() => {
    const nodes = Array.from(document.querySelectorAll<HTMLElement>('[data-reveal]'));
    if (!('IntersectionObserver' in window)) {
      nodes.forEach(n => n.classList.add(styles.shown));
      return;
    }
    const io = new IntersectionObserver(entries => {
      for (const e of entries) {
        if (e.isIntersecting) {
          (e.target as HTMLElement).classList.add(styles.shown);
          io.unobserve(e.target);
        }
      }
    }, {rootMargin: '0px 0px -12% 0px', threshold: 0.1});
    nodes.forEach(n => io.observe(n));
    return () => io.disconnect();
  }, []);
}

const fmtCells = (n: number) =>
  n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(n);

function Hero() {
  const [stage, setStage] = useState<Stage | null>(null);
  return (
    <section className={styles.hero}>
      <BrowserOnly>
        {() => {
          const HeroCanvas = require('@site/src/components/HeroCanvas').default;
          return (
            <GLBoundary still="/img/stills/hero.webp" blend="darken" alt="" className={styles.canvas} fit="cover">
              <HeroCanvas className={styles.canvas} onStage={setStage} />
            </GLBoundary>
          );
        }}
      </BrowserOnly>
      <div className={styles.heroShade} />
      <div className={clsx('container', styles.heroInner)}>
        <h1 className={styles.title}>Simulation as<br />a <span className={styles.titleAccent}>function</span></h1>
        <p className={styles.heroLead}>A differentiable finite element library for the GPU, written in JAX.</p>
        <div className={styles.heroActions}>
          <Link className={styles.heroStart} to="/getting-started/">Get started →</Link>
          <InstallChip />
        </div>
      </div>
      <div className={styles.heroCaption} data-settled={stage?.settled ? '1' : '0'}>
        {stage ? `GE bracket topology optimization | ${fmtCells(stage.cells)} cells` : '\u00a0'}
      </div>
      <div className={styles.scrollCue} aria-hidden="true"><span /></div>
    </section>
  );
}

/** `pip install feax`, copied to the clipboard on a click. */
function InstallChip() {
  const [copied, setCopied] = useState(false);
  const cmd = 'pip install feax';
  return (
    <button type="button" className={styles.heroInstall} aria-label={`Copy "${cmd}"`}
      onClick={() => {
        navigator.clipboard?.writeText(cmd).then(() => {
          setCopied(true);
          window.setTimeout(() => setCopied(false), 1400);
        }).catch(() => {});
      }}>
      <span className={styles.heroPrompt}>$</span> {cmd}
      <span className={styles.heroCopy}>{copied ? 'copied' : 'copy'}</span>
    </button>
  );
}

/** "Learn more →" at the top right of a landing item, to its example page. */
function Learn({to}: {to: string}) {
  return (
    <div className={styles.learnRow}>
      <Link className={styles.learn} to={to}>Learn more →</Link>
    </div>
  );
}

function Statement({children, learn}: {children: ReactNode; learn?: string}) {
  return (
    <section className={styles.statement}>
      <div className="container">
        {learn && <Learn to={learn} />}
        <h2 className={styles.statementText} data-reveal>{children}</h2>
      </div>
    </section>
  );
}

type DemoPull = {dir: [number, number, number]; amount: number; live: boolean};
type DemoMode = 'displacement' | 'stress';

function NeckDemo() {
  const [pull, setPull] = useState<DemoPull>({dir: [0, 0, -1], amount: 0, live: false});
  const [mode, setMode] = useState<DemoMode>('displacement');
  const dir = `(${pull.dir.map(v => v.toFixed(2)).join(', ')})`;
  const call = <>{`solve(load(at=`}<b>head</b>{`, direction=`}<b>{dir}</b>{`, magnitude=`}<b>{pull.amount.toFixed(2)}</b>{`))`}</>;
  return (
    <section className={styles.demo} id="neck">
      <div className="container">
        <Learn to="/examples/load_as_argument" />
        <div className={styles.demoGrid}>
          <div className={styles.demoText} data-reveal>
            <h2 className={styles.demoTitle}>
              The load is <span className={styles.accent}>an argument.</span>
            </h2>
            <p className={styles.demoHint}>
              Move near Spot&rsquo;s head to pull it. Spot (Keenan Crane, CC0) is 37 573 tetrahedra
              with the hooves clamped; three precomputed unit loads on the head, combined on the GPU
              by linearity.
            </p>
            <pre className={styles.demoCall} aria-live="off">
              {mode === 'stress' ? <>{`σ = stress(`}{call}{`)`}</> : <>{`u = `}{call}</>}
            </pre>
          </div>
          <div className={styles.demoStage} data-reveal>
            <BrowserOnly>
              {() => {
                const SpotNeck = require('@site/src/components/SpotNeck').default;
                return (
                  <GLBoundary still={`/img/stills/spot-${mode}.webp`} blend="darken" className={styles.demoCanvas}
                    alt={`A spot-welded neck under tension, colored by ${mode}`}>
                    <SpotNeck className={styles.demoCanvas} mode={mode} onLoad={setPull} />
                  </GLBoundary>
                );
              }}
            </BrowserOnly>
            <div className={styles.demoSwitch} role="radiogroup" aria-label="Color the surface by">
              {(['displacement', 'stress'] as DemoMode[]).map(m => (
                <button key={m} type="button" role="radio" aria-checked={mode === m}
                        className={styles.demoSwitchOption} data-on={mode === m ? '1' : '0'}
                        onClick={() => setMode(m)}>
                  {m === 'displacement' ? 'displacement |u|' : 'von Mises stress'}
                </button>
              ))}
            </div>
            <div className={styles.demoLive} data-live={pull.live ? '1' : '0'}>{pull.live ? 'you' : 'idle'}</div>
          </div>
        </div>
      </div>
    </section>
  );
}

const SHIP = `from tesseract_core import Tesseract

image = "ghcr.io/naruki-ichihara/feax-linear-elasticity:latest"
with Tesseract.from_image(image) as fe:
    out = fe.apply(inputs)          # displacement, compliance
    g = fe.vector_jacobian_product(
        inputs, ["youngs_modulus"], ["compliance"],
        {"compliance": 1.0})`;

/** Measured, not estimated: PyPI's wheel size, a cold `uv pip install jax feax` (CPU), GHCR's layer sizes. */
const LIGHT: {value: string; label: string}[] = [
  {value: '497 KB', label: 'the wheel: pure Python, one for every platform'},
  {value: '3', label: 'dependencies besides JAX: NumPy, SciPy, Basix'},
  {value: '1.7 s', label: 'a cold install of JAX and FEAX (uv, CPU)'},
  {value: '338 MB', label: 'the Tesseract image on GHCR (CPU, compressed)'},
];

function Ship() {
  return (
    <section className={styles.section}>
      <div className={clsx('container', styles.shipGrid)}>
        <div className={styles.shipText}>
          <Learn to="https://github.com/Naruki-Ichihara/feax/tree/main/examples/tesseract" />
          <h2 className={styles.statementText} data-reveal>
            Half a megabyte. <span className={styles.accent}>Ships as a container.</span>
          </h2>
          <dl className={styles.shipStats} data-reveal>
            {LIGHT.map(s => (
              <div key={s.value} className={styles.shipStat}>
                <dt>{s.value}</dt>
                <dd>{s.label}</dd>
              </div>
            ))}
          </dl>
          <div className={styles.shipCode} data-reveal>
            <CodeBlock language="python" title="Ship">{SHIP}</CodeBlock>
          </div>
          <p className={styles.sub} data-reveal>
            The core is pure Python, with no MPI or PETSc to install. Each release builds a FEAX solver
            as a Tesseract and publishes it to GHCR: pull it, call it over HTTP, differentiate through it.
          </p>
        </div>
        <div className={styles.shipArt} data-reveal>
          <BrowserOnly fallback={<div className={styles.shipPanel} />}>
            {() => {
              const ShipArt = require('@site/src/components/ShipArt').default;
              return <ShipArt className={styles.shipPanel} />;
            }}
          </BrowserOnly>
        </div>
      </div>
    </section>
  );
}

/** Landing panels for the newest articles (the blog plugin, served at /articles). Newest first.
 *  Each panel is a square photo with a short heading laid over it; the details sit below. */
const ARTICLES: {to: string; image: string; heading: string; title: string; summary: string; date: string}[] = [
  {
    to: '/articles/fp32-on-gb10',
    image: '/img/articles/gb10_card.webp',
    heading: 'DGX Spark',
    title: 'FP64 answers at FP32 speed: large FE models on a desktop AI machine',
    summary: 'Factorize in FP32, refine in FP64: a 1.5 M DOF direct solve on a GB10 '
      + 'in 14 s instead of 76 s, at the same accuracy and half the memory.',
    date: 'January 1, 2027',
  },
  {
    to: '/articles/tesseract',
    image: '/img/articles/tesseract_card.webp',
    heading: 'Tesseract',
    title: 'Call it, differentiate it, couple it: FEAX behind a Tesseract',
    summary: 'A FEAX solve in a container behind a fixed interface: pulled from GHCR, called over HTTP, '
      + 'differentiated through, and coupled to a flow solver it never imports.',
    date: 'December 25, 2026',
  },
  {
    to: '/articles/lambda-cloud',
    image: '/img/articles/lambda_card.webp',
    heading: 'Lambda Cloud',
    title: 'Rent a GPU, solve in minutes: FEAX on Lambda Cloud',
    summary: 'From a fresh GPU instance to a large direct solve on an H100 '
      + 'with one docker pull, and up to a billion-voxel design on one 4 × H100 node.',
    date: 'December 25, 2026',
  },
];

function Articles() {
  return (
    <section className={styles.articles}>
      <div className="container">
        <Learn to="/articles" />
        <p className={styles.eyebrow} data-reveal>Articles</p>
        <h2 className={styles.statementText} data-reveal>
          What FEAX does, <span className={styles.accent}>one problem at a time.</span>
        </h2>
        <div className={styles.articleGrid}>
          {ARTICLES.map(a => (
            <Link key={a.to} to={a.to} className={styles.articleItem} data-reveal>
              <span className={styles.articlePanel}>
                <img className={styles.articleImage} src={useBaseUrl(a.image)} alt="" loading="lazy" />
                <span className={styles.articleHeading}>{a.heading}</span>
              </span>
              <span className={styles.articleTitle}>{a.title}</span>
              <span className={styles.articleSummary}>{a.summary}</span>
              <span className={styles.articleMeta}>{a.date}</span>
            </Link>
          ))}
        </div>
      </div>
    </section>
  );
}

/** The multi-GPU statement and its code, on the page's own background. */
function CodeZone({children}: {children: ReactNode}) {
  return <div className={styles.codeZone}>{children}</div>;
}

export default function Home(): ReactNode {
  useFloatingNavbar();
  useReveal();
  return (
    <Layout
      title="FEAX · Simulation as a function"
      description="Finite elements for simulation intelligence: a GPU finite element engine in JAX, differentiable by the adjoint, batched by vmap, callable as a Tesseract."
      wrapperClassName={styles.page}>
      <Hero />

      <Articles />

      <Statement>
        One engineer, one model, one analysis at a time.{' '}
        <span className={styles.accent}>Not when the solver is a function.</span>
      </Statement>

      <NeckDemo />

      <CodeZone>
      <Statement learn="/examples/multi_gpu_direct">
        One problem, multi-GPU, <span className={styles.accent}>forward and backward.</span>
      </Statement>

      <section className={styles.section}>
        <div className={clsx('container', styles.distGrid)}>
          <div className={styles.distArt} data-reveal>
            <BrowserOnly fallback={<div className={styles.distPanel} />}>
              {() => {
                const DistributeArt = require('@site/src/components/DistributeArt').default;
                return <DistributeArt className={styles.distPanel} />;
              }}
            </BrowserOnly>
          </div>
          <div className={styles.distText}>
          <p className={styles.sub} data-reveal>
            Split one solve over the GPUs of a machine, on any mesh: cuDSS&rsquo;s multi-GPU mode
            factorizes the one system across them, so a model whose factors outgrow one GPU still
            solves directly.
          </p>
          <div data-reveal>
            <CodeBlock language="python" title="Distribute">{DISTRIBUTE}</CodeBlock>
          </div>
          <p className={styles.sub} data-reveal>
            The solve is a JAX function, and its adjoint goes through the same multi-GPU
            factorization, so <code>jax.grad</code> runs backward across the same GPUs.
          </p>
          <div data-reveal>
            <CodeBlock language="python" title="Backpropagate">{BACKWARD}</CodeBlock>
          </div>
          <p className={styles.sub} data-reveal>
            What is not differentiable is said plainly in the{' '}
            <a href="https://github.com/Naruki-Ichihara/feax#readme">README</a>: mesh generation, the
            host-side continuation loops, and the NLopt driver sit outside the trace.
          </p>
          </div>
        </div>
      </section>
      </CodeZone>

      <Ship />

      <BenchHighlights />


      <section className={clsx(styles.section, styles.sectionAlt)}>
        <div className={clsx('container', styles.narrow)}>
          <h2 className={styles.h2} data-reveal>Install</h2>
          <div data-reveal>
            <Tabs>
              <TabItem value="cpu" label="CPU" default>
                <CodeBlock language="bash">{'pip install -U jax\npip install feax'}</CodeBlock>
              </TabItem>
              <TabItem value="cuda13" label="NVIDIA GPU (CUDA 13)">
                <CodeBlock language="bash">{'pip install -U "jax[cuda13]"\npip install "feax[cuda13]"'}</CodeBlock>
              </TabItem>
              <TabItem value="all" label="Everything that ships as wheels">
                <CodeBlock language="bash">{'pip install -U jax\npip install "feax[all]"'}</CodeBlock>
              </TabItem>
            </Tabs>
          </div>
          <p className={styles.sub} data-reveal>
            JAX is installed first and on purpose: the right build depends on your hardware, and FEAX never
            replaces it. Extras such as <code>amg</code>, <code>mesh</code>, <code>io</code>, <code>gene</code> and{' '}
            <code>asd</code> add solvers, meshing, output and toolkits as you need them. The{' '}
            <Link to="/getting-started/installation">install guide</Link> has the full table.
          </p>
        </div>
      </section>

      <section className={styles.section}>
        <div className={clsx('container', styles.narrow)}>
          <h2 className={styles.h2} data-reveal>Cite</h2>
          <p className={styles.sub} data-reveal>
            FEAX is archived on Zenodo under the concept DOI{' '}
            <a href="https://doi.org/10.5281/zenodo.25477766">10.5281/zenodo.25477766</a>.
          </p>
          <div data-reveal>
            <CodeBlock language="bibtex">{`@software{ichiharaFeax,
  author  = {Ichihara, Naruki},
  title   = {FEAX: Finite Element Analysis with JAX},
  doi     = {10.5281/zenodo.25477766},
  url     = {https://github.com/Naruki-Ichihara/feax},
  license = {GPL-3.0-or-later}
}`}</CodeBlock>
          </div>
          <div className={styles.links} data-reveal>
            <Link className={clsx('button button--lg', styles.primary)} to="/intro">Documentation</Link>
            <Link className={clsx('button button--lg', styles.secondary)} href="https://github.com/Naruki-Ichihara/feax/tree/main/examples">Examples</Link>
            <Link className={clsx('button button--lg', styles.secondary)} href="https://github.com/Naruki-Ichihara/feax/releases">Releases</Link>
          </div>
        </div>
      </section>
    </Layout>
  );
}
