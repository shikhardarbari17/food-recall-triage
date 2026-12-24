// Hands the page the newest saved results straight from GitHub, so a refresh shows at once.
const TYPES = { 'site.json': 'application/json; charset=utf-8', 'recalls.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' };

export default async (req) => {
  const file = new URL(req.url).searchParams.get('file');
  if (!Object.hasOwn(TYPES, file)) return new Response('Not found', { status: 404 });
  const headers = { accept: 'application/vnd.github.raw+json', 'user-agent': 'food-recall-triage' };
  if (process.env.RECALLS_GITHUB_KEY) headers.authorization = `Bearer ${process.env.RECALLS_GITHUB_KEY}`;
  const res = await fetch(`https://api.github.com/repos/shikhardarbari17/food-recall-triage/contents/data/${file}?ref=main`, { headers });
  if (!res.ok) return new Response('GitHub did not answer', { status: 502 });
  const out = { 'content-type': TYPES[file], 'cache-control': 'no-store', 'netlify-cdn-cache-control': 'public, s-maxage=15', 'netlify-vary': 'query=file' };
  if (file === 'recalls.xlsx') out['content-disposition'] = 'attachment; filename="food-recalls.xlsx"';
  return new Response(await res.arrayBuffer(), { headers: out });
};
export const config = { path: '/api/data', method: 'GET' };
