import type {ReactNode} from 'react';
import useBaseUrl from '@docusaurus/useBaseUrl';

/** A figure: an image, wider than the text column when `wide`, with a caption below.
    `plot` marks a transparent plot (docs/figures style): in dark mode it sits on a light
    card, since its ink is black. `width` caps the image's width in px (single-panel plots). */
export default function Figure({src, alt, wide = false, plot = false, width, children}:
  {src: string; alt: string; wide?: boolean; plot?: boolean; width?: number; children?: ReactNode}): ReactNode {
  return (
    <figure className="fx-figure" data-wide={wide ? '1' : undefined} data-plot={plot ? '1' : undefined}>
      <img src={useBaseUrl(src)} alt={alt} loading="lazy"
        style={width ? {maxWidth: width, marginLeft: 'auto', marginRight: 'auto'} : undefined} />
      {children && <figcaption>{children}</figcaption>}
    </figure>
  );
}
