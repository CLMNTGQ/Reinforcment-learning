import { readFile, writeFile } from 'node:fs/promises';

const source = await readFile('reinforcement-learning-course.md', 'utf8');
const heading = source.match(/^\uFEFF?# (.+)\r?\n/);
if (!heading) throw new Error('Missing course title');
const body = source.slice(heading[0].length).replace(/\]\(images\//g, '](../../../images/');
await writeFile('src/content/docs/course.md',
  '---\ntitle: ' + JSON.stringify(heading[1].trim()) + '\n---\n' + body);
