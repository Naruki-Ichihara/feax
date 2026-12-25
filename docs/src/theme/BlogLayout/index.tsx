/**
 * Articles layout: one centred editorial column, no blog sidebar and no side TOC
 * (the post header carries an inline table of contents instead).
 */
import type {ReactNode} from 'react';
import Layout from '@theme/Layout';
import type {Props} from '@theme/BlogLayout';

export default function BlogLayout({sidebar, toc, children, ...layoutProps}: Props): ReactNode {
  return (
    <Layout {...layoutProps}>
      <div className="fx-article-shell">{children}</div>
    </Layout>
  );
}
