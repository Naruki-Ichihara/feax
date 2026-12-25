/**
 * Articles header. On a post: the front-matter image as a full-width banner, cut to a
 * limited height, and below it at the left the date and category, a large title, the
 * description as a subtitle and the byline; then a numbered table of contents. In the list: the same
 * eyebrow, a linked title and the description.
 */
import type {ReactNode} from 'react';
import Link from '@docusaurus/Link';
import useBaseUrl from '@docusaurus/useBaseUrl';
import {useBlogPost} from '@docusaurus/plugin-content-blog/client';
import TOCInline from '@theme/TOCInline';

const fmtDate = (d: string) =>
  new Date(d).toLocaleDateString('en-US', {year: 'numeric', month: 'long', day: 'numeric', timeZone: 'UTC'});

export default function BlogPostItemHeader(): ReactNode {
  const {metadata, isBlogPostPage, toc} = useBlogPost();
  const {title, permalink, description, date, tags, authors, readingTime, frontMatter} = metadata;
  const image = (frontMatter as {image?: string}).image;
  const imageUrl = useBaseUrl(image ?? '');
  const category = tags[0];
  const eyebrow = (
    <div className="fx-article-eyebrow">
      <time dateTime={date}>{fmtDate(date)}</time>
      {category && <Link to={category.permalink}>{category.label}</Link>}
    </div>
  );
  if (!isBlogPostPage) {
    return (
      <header className="fx-article-header fx-article-header--list">
        {eyebrow}
        <h2 className="fx-article-title"><Link to={permalink}>{title}</Link></h2>
        {description && <p className="fx-article-dek">{description}</p>}
      </header>
    );
  }
  const names = authors.map(a => a.name).filter(Boolean).join(', ');
  return (
    <header className={image ? 'fx-article-header fx-article-header--banner' : 'fx-article-header'}>
      {image && <div className="fx-article-banner" style={{backgroundImage: `url(${imageUrl})`}} aria-hidden="true" />}
      <div className="fx-article-headline">
        {eyebrow}
        <h1 className="fx-article-title">{title}</h1>
        {description && <p className="fx-article-dek">{description}</p>}
        <div className="fx-article-byline">
          {names && <span>{names}</span>}
          {readingTime !== undefined && <span>{Math.ceil(readingTime)} min read</span>}
        </div>
      </div>
      {toc.length > 0 && (
        <nav className="fx-article-toc" aria-label="Contents">
          <p className="fx-article-toc-label">Contents</p>
          <TOCInline toc={toc} maxHeadingLevel={2} />
        </nav>
      )}
    </header>
  );
}
