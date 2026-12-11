/**
 * PROJECT ATLAS — Engineering Black Box (Level 2)
 *
 * Persistent shift-handover store. Two files on disk, both in this folder:
 *   - handover.json   curated truth: verified facts, debunked claims (with citations), workcell
 *                     changes, code map, current state, next actions.
 *   - journal.jsonl   append-only log of new entries saved by later shifts (saveEntry).
 *
 * CLI (Node >= 20):
 *   node candidate/black-box/store.js --summary            # one-screen briefing for a new chat / teammate
 *   node candidate/black-box/store.js --query speed        # search facts, claims, changes, journal
 *   node candidate/black-box/store.js --debunked           # only the claims you must NOT repeat
 *   node candidate/black-box/store.js --add "text" --status verified --cite "packages/..."   # append to journal
 *   node candidate/black-box/store.js --export             # (re)write HANDOVER.md from the data
 */

// Runs in BOTH Node (CLI, validator) and the browser dashboard (apps/dashboard imports this file).
// Node-only modules are loaded lazily through a variable specifier so the browser bundle never sees them.
const IS_NODE = typeof window === 'undefined' && typeof process !== 'undefined' && !!(process.versions && process.versions.node);
const nodeImport = (name) => import(/* @vite-ignore */ name);

const fileUrl = (name) => new URL(`./${name}`, import.meta.url);

async function readText(name) {
  if (IS_NODE) {
    const fs = await nodeImport('node:fs');
    const { fileURLToPath } = await nodeImport('node:url');
    const p = fileURLToPath(fileUrl(name));
    return fs.existsSync(p) ? fs.readFileSync(p, 'utf8') : null;
  }
  try {
    const res = await fetch(fileUrl(name));
    if (!res.ok) return null;
    const text = await res.text();
    // Dev servers answer unknown paths with their HTML page (status 200): treat that as "file missing".
    return /^\s*</.test(text) ? null : text;
  } catch {
    return null;
  }
}

async function appendText(name, text) {
  if (!IS_NODE) throw new Error('saveEntry is only available from Node (CLI). The dashboard is read-only.');
  const fs = await nodeImport('node:fs');
  const { fileURLToPath } = await nodeImport('node:url');
  fs.appendFileSync(fileURLToPath(fileUrl(name)), text);
}

async function writeText(name, text) {
  const fs = await nodeImport('node:fs');
  const { fileURLToPath } = await nodeImport('node:url');
  const p = fileURLToPath(fileUrl(name));
  fs.writeFileSync(p, text);
  return p;
}

export const BLACK_BOX_STATUS = {
  implemented: true,
  message: 'Black Box active: handover.json (curated truth) + journal.jsonl (append-only shift log).',
};

const VALID_STATUS = ['verified', 'outdated', 'false', 'misdiagnosed', 'partially-true', 'superseded', 'open'];

async function load() {
  const text = await readText('handover.json');
  if (!text) throw new Error('handover.json not found next to store.js');
  return JSON.parse(text);
}

async function loadJournal() {
  const text = await readText('journal.jsonl');
  if (!text) return [];
  return text
    .split('\n')
    .filter(Boolean)
    .map((line) => JSON.parse(line));
}

/** All entries as one flat list: { kind, id, status, text, evidence }. */
async function allEntries() {
  const h = await load();
  const out = [];
  for (const f of h.verifiedFacts) out.push({ kind: 'fact', id: f.id, status: 'verified', topic: f.topic, text: f.fact, evidence: f.evidence });
  for (const c of h.debunkedClaims) out.push({ kind: 'claim', id: c.id, status: c.status, text: `CLAIM: ${c.claim} | TRUTH: ${c.truth}`, source: c.source, evidence: c.evidence });
  for (const w of h.workcellChanges) out.push({ kind: 'change', id: w.ref, status: 'verified', text: w.change, evidence: [w.ref] });
  for (const q of h.openQuestionsResolved) out.push({ kind: 'resolved', id: q.ref, status: 'verified', text: q.answer, evidence: [q.ref] });
  for (const j of await loadJournal()) out.push({ kind: 'journal', ...j });
  return out;
}

/** Save a new engineering record (persisted to journal.jsonl; survives restarts). */
export async function saveEntry(entry = {}) {
  const status = entry.status || 'open';
  if (!entry.text) return { ok: false, message: 'entry.text is required.' };
  if (!VALID_STATUS.includes(status)) return { ok: false, message: `status must be one of ${VALID_STATUS.join(', ')}` };
  if (status === 'verified' && !(entry.evidence && entry.evidence.length)) {
    return { ok: false, message: 'A verified entry needs at least one citation in evidence[] (shift record or source file).' };
  }
  const record = {
    id: entry.id || `J-${String((await loadJournal()).length + 1).padStart(3, '0')}`,
    status,
    text: entry.text,
    evidence: entry.evidence || [],
    author: entry.author || 'unknown',
    savedAt: new Date().toISOString(),
  };
  await appendText('journal.jsonl', `${JSON.stringify(record)}\n`);
  return { ok: true, entry: record };
}

export async function listEntries() {
  const entries = await allEntries();
  return { ok: true, implemented: true, count: entries.length, entries };
}

/** Query by free text (q), status, kind or topic. */
export async function queryEntries(query = {}) {
  const q = (query.q || query.text || '').toLowerCase();
  const entries = (await allEntries()).filter((e) => {
    if (query.status && e.status !== query.status) return false;
    if (query.kind && e.kind !== query.kind) return false;
    if (query.topic && e.topic !== query.topic) return false;
    if (q && !JSON.stringify(e).toLowerCase().includes(q)) return false;
    return true;
  });
  return { ok: true, implemented: true, count: entries.length, entries };
}

/** Concise briefing for a fresh AI chat / teammate. Also written to HANDOVER.md. */
export async function exportHandover() {
  const h = await load();
  const journal = await loadJournal();
  const lines = [];
  lines.push(`# ATLAS-6R Shift Handover — ${h.workcell} (updated ${h.updatedAt})`, '');
  lines.push('> Generated from `candidate/black-box/handover.json` by `store.js --export`. Edit the JSON, not this file.', '');
  lines.push('## TL;DR', ...h.tldr.map((t) => `- ${t}`), '');
  lines.push('## Verified facts (checked against source / simulator)');
  for (const f of h.verifiedFacts) lines.push(`- **${f.id} [${f.topic}]** ${f.fact}  \n  _Evidence:_ ${f.evidence.join('; ')}`);
  lines.push('', '## Outdated / false claims — do NOT repeat');
  for (const c of h.debunkedClaims) lines.push(`- **${c.id} — ${c.status.toUpperCase()}** — "${c.claim}" (_${c.source}_)  \n  **Truth:** ${c.truth}  \n  _Evidence:_ ${c.evidence.join('; ')}`);
  lines.push('', '## What changed in the workcell');
  for (const w of h.workcellChanges) lines.push(`- **${w.ref}:** ${w.change}`);
  lines.push('', '## Open questions — resolved');
  for (const q of h.openQuestionsResolved) lines.push(`- **${q.ref}:** ${q.answer}`);
  lines.push('', '## Files that matter');
  for (const c of h.codeMap) lines.push(`- \`${c.path}\` — ${c.role}`);
  const s = h.currentState;
  lines.push('', '## Current state');
  lines.push(`- Level 1: ${s.level1}`);
  lines.push(`- Level 2 benchmark: avg simTime ${s.level2Benchmark.before.avgSimTime} s -> ${s.level2Benchmark.after.avgSimTime} s, joint ${s.level2Benchmark.before.avgJoint} -> ${s.level2Benchmark.after.avgJoint} rad, cmds ${s.level2Benchmark.before.avgCmds} -> ${s.level2Benchmark.after.avgCmds}; collisions ${s.level2Benchmark.collisions}, violations ${s.level2Benchmark.violations}`);
  lines.push('- Known limits:', ...s.knownLimits.map((k) => `  - ${k}`));
  lines.push('', '## Next actions', ...h.nextActions.map((a, i) => `${i + 1}. ${a}`));
  if (journal.length) {
    lines.push('', '## Journal (later shifts)');
    for (const j of journal) lines.push(`- **${j.id} [${j.status}]** ${j.text} — ${j.author}, ${j.savedAt}${j.evidence.length ? ` (_${j.evidence.join('; ')}_)` : ''}`);
  }
  const summary = lines.join('\n') + '\n';
  return { ok: true, implemented: true, summary, verifiedCount: h.verifiedFacts.length, debunkedCount: h.debunkedClaims.length, journalCount: journal.length };
}

// ------------------------------------------------------------------ CLI
async function cliMain() {
  const { fileURLToPath } = await nodeImport('node:url');
  const path = await nodeImport('node:path');
  if (path.resolve(process.argv[1]) !== fileURLToPath(import.meta.url)) return; // imported, not run directly

  const args = process.argv.slice(2);
  const get = (flag) => {
    const i = args.indexOf(flag);
    return i >= 0 ? args[i + 1] : undefined;
  };
  const print = (entries) => {
    for (const e of entries) {
      console.log(`[${e.kind}] ${e.id} (${e.status})${e.topic ? ` {${e.topic}}` : ''}\n  ${e.text}`);
      if (e.source) console.log(`  source: ${e.source}`);
      if (e.evidence && e.evidence.length) console.log(`  evidence: ${e.evidence.join(' | ')}`);
    }
    console.log(`\n${entries.length} entr${entries.length === 1 ? 'y' : 'ies'}.`);
  };

  if (args.includes('--summary')) {
    console.log((await exportHandover()).summary);
  } else if (args.includes('--export')) {
    const r = await exportHandover();
    const written = await writeText('HANDOVER.md', r.summary);
    console.log(`Wrote ${written} (${r.verifiedCount} verified, ${r.debunkedCount} debunked, ${r.journalCount} journal).`);
  } else if (args.includes('--debunked')) {
    print((await queryEntries({ kind: 'claim' })).entries);
  } else if (get('--query') !== undefined) {
    print((await queryEntries({ q: get('--query') })).entries);
  } else if (get('--add') !== undefined) {
    const cite = get('--cite');
    const r = await saveEntry({ text: get('--add'), status: get('--status') || 'open', evidence: cite ? [cite] : [], author: get('--author') });
    console.log(r.ok ? `Saved ${r.entry.id} to journal.jsonl` : `Not saved: ${r.message}`);
  } else {
    console.log('Usage: node candidate/black-box/store.js --summary | --query <text> | --debunked | --export | --add "<text>" --status <status> --cite <ref>');
  }
}

if (IS_NODE && process.argv[1]) cliMain();
