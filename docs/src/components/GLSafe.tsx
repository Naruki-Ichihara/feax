import React, {type ReactNode} from 'react';
import ErrorBoundary from '@docusaurus/ErrorBoundary';
import useBaseUrl from '@docusaurus/useBaseUrl';
import * as THREE from 'three';

// WebGL can be missing even in a modern browser: GPU acceleration switched off,
// remote desktops, locked-down machines, or a context limit reached. Every 3D
// view on the site goes through this file, so that a failure shows a still image
// in its place instead of taking the whole page down.

let probed: boolean | null = null;

/** Whether a WebGL context can be created at all (probed once, then cached). */
export function hasWebGL(): boolean {
  if (probed !== null) return probed;
  try {
    const c = document.createElement('canvas');
    const gl = (c.getContext('webgl2') || c.getContext('webgl')) as WebGLRenderingContext | null;
    probed = !!gl;
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
  } catch {
    probed = false;
  }
  return probed;
}

/** A WebGLRenderer, or null when one cannot be made. */
export function createRenderer(params: THREE.WebGLRendererParameters): THREE.WebGLRenderer | null {
  if (!hasWebGL()) return null;
  try {
    return new THREE.WebGLRenderer(params);
  } catch (err) {
    console.warn('WebGL is unavailable; showing a still image instead.', err);
    return null;
  }
}

/** Thrown from a component's render once its renderer failed; GLBoundary catches it. */
export class NoWebGL extends Error {
  constructor() { super('WebGL is unavailable'); }
}

type Blend = 'lighten' | 'darken';

/**
 * The still is a screenshot, background included. `blend` lets the page show
 * through that background, and the text laid over the view with it: 'lighten'
 * for a view on a dark background, 'darken' for one on a light background.
 */
export function GLStill({src, alt, className, fit = 'contain', blend}:
  {src: string; alt: string; className?: string; fit?: 'contain' | 'cover'; blend?: Blend}) {
  const url = useBaseUrl(src);
  return (
    <img className={className} src={url} alt={alt} loading="lazy" decoding="async"
      style={{display: 'block', width: '100%', height: '100%', objectFit: fit, mixBlendMode: blend}} />
  );
}

/**
 * Renders `children` (a WebGL view), or the still image `still` when WebGL is
 * missing or the view throws while rendering.
 */
export default function GLBoundary({still, alt, className, fit, blend, children}:
  {still: string; alt: string; className?: string; fit?: 'contain' | 'cover'; blend?: Blend; children: ReactNode}) {
  const fallback = <GLStill src={still} alt={alt} className={className} fit={fit} blend={blend} />;
  if (!hasWebGL()) return fallback;
  return <ErrorBoundary fallback={() => fallback}>{children}</ErrorBoundary>;
}
