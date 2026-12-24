// Starts the daily check on GitHub (POST) or says how the latest one is going (GET).
// The GitHub key stays on the server, in the RECALLS_GITHUB_KEY setting.
const API = 'https://api.github.com/repos/shikhardarbari17/food-recall-triage/actions/workflows/daily.yml';
const WAIT_MINUTES = 10;
const reply = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json', 'cache-control': 'no-store' } });

export default async (req) => {
  const token = process.env.RECALLS_GITHUB_KEY;
  if (!token) return reply({ state: 'not_connected' }, 503);
  const headers = { authorization: `Bearer ${token}`, accept: 'application/vnd.github+json', 'user-agent': 'food-recall-triage' };
  try {
    const res = await fetch(`${API}/runs?per_page=1`, { headers });
    if (!res.ok) throw new Error(`GitHub answered ${res.status}`);
    const run = (await res.json()).workflow_runs[0];
    const latest = run ? { id: run.id, started: run.created_at, done: run.status === 'completed', ok: run.conclusion === 'success' } : null;
    if (req.method !== 'POST') return reply({ state: 'status', latest });
    if (latest && !latest.done) return reply({ state: 'running', after: latest.id - 1 });
    if (latest && Date.now() - Date.parse(latest.started) < WAIT_MINUTES * 60000) return reply({ state: 'recent' });
    const go = await fetch(`${API}/dispatches`, { method: 'POST', headers, body: JSON.stringify({ ref: 'main' }) });
    if (!go.ok) throw new Error(`GitHub answered ${go.status}`);
    return reply({ state: 'started', after: latest ? latest.id : 0 });
  } catch (e) {
    console.error(e.message);
    return reply({ state: 'error' }, 502);
  }
};
export const config = { path: '/api/refresh', method: ['GET', 'POST'] };
