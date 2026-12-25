import {themes as prismThemes} from 'prism-react-renderer';
import type {Config} from '@docusaurus/types';
import type * as Preset from '@docusaurus/preset-classic';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

// This runs in Node.js - Don't use client-side code here (browser APIs, JSX...)

const config: Config = {
  title: 'FEAX',
  tagline: 'A simulation node in your JAX workflow',
  favicon: 'img/favicon.svg',

  // Custom head tags: favicon formats and the site fonts (Marcellus for
  // display headlines, Google Sans Flex for text and UI).
  headTags: [
    {
      tagName: 'link',
      attributes: {rel: 'preconnect', href: 'https://fonts.googleapis.com'},
    },
    {
      tagName: 'link',
      attributes: {rel: 'preconnect', href: 'https://fonts.gstatic.com', crossorigin: 'anonymous'},
    },
    {
      tagName: 'link',
      attributes: {
        rel: 'stylesheet',
        href: 'https://fonts.googleapis.com/css2?family=Marcellus&family=Google+Sans+Flex:opsz,wght@6..144,100..1000&display=swap',
      },
    },
    {
      tagName: 'link',
      attributes: {
        rel: 'icon',
        type: 'image/svg+xml',
        href: 'img/favicon.svg',
      },
    },
    {
      tagName: 'link',
      attributes: {
        rel: 'alternate icon',
        type: 'image/x-icon',
        href: 'img/favicon.ico',
      },
    },
  ],

  // Future flags disabled for better performance
  // future: {
  //   v4: true,
  // },

  // Set the production url of your site here
  url: 'https://naruki-ichihara.github.io',
  // Set the /<baseUrl>/ pathname under which your site is served
  // For GitHub pages deployment, it is often '/<projectName>/'
  // The same path in development and production, so that assets and routes
  // never disagree after a config reload (the dev server is at
  // http://localhost:3000/feax/ and redirects the root there).
  baseUrl: '/feax/',

  // GitHub pages deployment config.
  // If you aren't using GitHub pages, you don't need these.
  organizationName: 'Naruki-Ichihara', // Usually your GitHub org/user name.
  projectName: 'feax', // Usually your repo name.

  onBrokenLinks: 'throw',

  // Even if you don't use internationalization, you can use this field to set
  // useful metadata like html lang. For example, if your site is Chinese, you
  // may want to replace "en" with "zh-Hans".
  i18n: {
    defaultLocale: 'en',
    locales: ['en'],
  },

  presets: [
    [
      'classic',
      {
        docs: {
          routeBasePath: '/',  // Serve docs at site root (with sidebar)
          sidebarPath: './sidebars.ts',
          // Please change this to your repo.
          // Remove this to remove the "edit this page" links.
          editUrl:
            'https://github.com/Naruki-Ichihara/feax/tree/main/docs/',
          remarkPlugins: [remarkMath],
          rehypePlugins: [rehypeKatex],
        },
        // Blog plugin, presented as "Articles": write-ups of what FEAX does
        blog: {
          path: 'articles',
          routeBasePath: 'articles',
          blogTitle: 'Articles',
          blogDescription: 'Write-ups of FEAX techniques, one problem at a time.',
          blogSidebarTitle: 'All articles',
          blogSidebarCount: 0,
          showReadingTime: true,
          authorsMapPath: 'authors.yml',
          remarkPlugins: [remarkMath],
          rehypePlugins: [rehypeKatex],
          onInlineAuthors: 'ignore',
          onUntruncatedBlogPosts: 'ignore',
          feedOptions: {type: ['rss', 'atom'], title: 'FEAX Articles'},
        },
        theme: {
          customCss: ['./src/css/custom.css', './src/css/articles.css'],
        },
      } satisfies Preset.Options,
    ],
  ],


  stylesheets: [
    {
      href: 'https://cdn.jsdelivr.net/npm/katex@0.13.24/dist/katex.min.css',
      type: 'text/css',
      integrity: 'sha384-odtC+0UGzzFL/6PNoE8rX/SPcQDXBJ+uRepguP4QkPCm2LBxH3FA3y+fKSiJ+AmM',
      crossorigin: 'anonymous',
    },
  ],

  themeConfig: {
    // Replace with your project's social card
    image: 'img/social.png',
    colorMode: {
      respectPrefersColorScheme: true,
    },
    // Include h4 headers in table of contents for API docs
    tableOfContents: {
      minHeadingLevel: 2,
      maxHeadingLevel: 4,
    },
    navbar: {
      title: 'FEAX',
      logo: {
        alt: 'FEAX Logo',
        src: 'img/logo.svg',
      },
      items: [
        {
          type: 'docSidebar',
          sidebarId: 'tutorialSidebar',
          position: 'left',
          label: 'Documentation',
        },
        {
          type: 'docSidebar',
          sidebarId: 'apiSidebar',
          position: 'left',
          label: 'API',
        },
        {to: '/examples/', label: 'Examples', position: 'left'},
        {to: '/benchmarks', label: 'Benchmarks', position: 'left'},
        {to: '/articles', label: 'Articles', position: 'left'},
        {
          href: 'https://github.com/Naruki-Ichihara/feax',
          label: 'GitHub',
          position: 'right',
        },
      ],
    },
    footer: {
      style: 'dark',
      links: [
        {
          title: 'Docs',
          items: [
            {
              label: 'Documentation',
              to: '/intro',
            },
          ],
        },
        {
          title: 'Resources',
          items: [
            {
              label: 'JAX',
              href: 'https://github.com/google/jax',
            },
          ],
        },
        {
          title: 'More',
          items: [
            {
              label: 'GitHub',
              href: 'https://github.com/Naruki-Ichihara/feax',
            },
          ],
        },
      ],
      copyright: `Copyright © ${new Date().getFullYear()} FEAX. Built with Docusaurus.`,
    },
    prism: {
      theme: prismThemes.github,
      darkTheme: prismThemes.dracula,
      additionalLanguages: ['python', 'bash', 'yaml', 'typescript'],
    },
  } satisfies Preset.ThemeConfig,
};

export default config;
