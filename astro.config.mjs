import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import mermaid from 'astro-mermaid';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  site: 'https://clmntgq.github.io',
  base: '/Reinforcment-learning',
  markdown: {
    remarkPlugins: [remarkMath, () => (tree) => {
      // Leave the page title to Starlight and include chapters in its outline.
      let inChapter = false;
      for (const node of tree.children) {
        if (node.type !== 'heading') continue;
        if (node.depth === 1) inChapter = true;
        if (inChapter) node.depth = Math.min(6, node.depth + 1);
      }
    }],
    rehypePlugins: [rehypeKatex],
  },
  integrations: [
    mermaid({ theme: 'forest', autoTheme: true, enableLog: false }),
    starlight({
      title: "Reinforcement Learning — Foundations and Practice",
      customCss: [
        'katex/dist/katex.min.css',
        '@fontsource/inter/latin-400.css',
        '@fontsource/inter/latin-600.css',
        '@fontsource/inter/latin-700.css',
        '@fontsource/ibm-plex-mono/latin-400.css',
        './src/styles/deftech-starlight.css',
      ],
      components: {
        Footer: './src/components/DeftechFooter.astro',
        PageTitle: './src/components/CoursePageTitle.astro',
      },
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/CLMNTGQ/Reinforcment-learning' },
      ],
      tableOfContents: { maxHeadingLevel: 2 },
      sidebar: [
        { label: 'Overview', slug: '' },
        { label: 'Full course', slug: 'course' },
        { label: 'Microduck Gridworld', link: '/microduck/' },
        { label: 'Presentation', link: '/reinforcement-learning.html' },
        { label: 'Mathematical appendix', link: '/course/#mathematical-appendix' },
      ],
    }),
  ],
});
