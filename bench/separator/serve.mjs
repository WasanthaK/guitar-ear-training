// Tiny static server for the separator speed probe. No dependencies beyond Node >= 18.
//
//   node serve.mjs [--port 8173] [--no-coi]
//
// Sends COOP same-origin + COEP require-corp (+ CORP same-origin) on every response so the page
// is crossOriginIsolated, which multi-thread WASM (SharedArrayBuffer) needs. Binds 127.0.0.1.
// Routes: /            index.html and the bench modules in this folder
//         /ort/*       node_modules/onnxruntime-web/dist/*
//         /vendor/fft.mjs  ESM wrapper around node_modules/fft.js/lib/fft.js (CommonJS)
//         /models/*    ./models/*.onnx (written by guitar_ear/separator/export_onnx.py)
//         /api/info    model list, onnxruntime-web version, export_report.json if present

import { createServer as httpServer } from 'node:http';
import { readFile, readdir, stat } from 'node:fs/promises';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, extname, join, normalize, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const MIME = {
  '.html': 'text/html; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8', '.wasm': 'application/wasm', '.onnx': 'application/octet-stream',
  '.map': 'application/json; charset=utf-8',
};
const PAGE_FILES = new Set(['index.html', 'bench.mjs', 'chunking.mjs', 'dsp.mjs', 'signal.mjs']);

function safeJoin(root, rel) {
  const p = normalize(join(root, decodeURIComponent(rel)));
  if (p !== root && !p.startsWith(root + sep)) return null;
  return p;
}

function packageVersion(name, root = HERE) {
  try {
    return JSON.parse(readFileSync(join(root, 'node_modules', name, 'package.json'), 'utf8')).version;
  } catch {
    return null;
  }
}

export function createServer({ root = HERE, coi = true } = {}) {
  const ortDir = join(root, 'node_modules', 'onnxruntime-web', 'dist');
  const fftFile = join(root, 'node_modules', 'fft.js', 'lib', 'fft.js');
  const modelsDir = join(root, 'models');

  async function info() {
    let models = [];
    if (existsSync(modelsDir)) {
      for (const f of (await readdir(modelsDir)).filter(n => n.endsWith('.onnx')).sort()) {
        models.push({ file: f, bytes: (await stat(join(modelsDir, f))).size });
      }
    }
    let exportReport = null;
    const rp = join(modelsDir, 'export_report.json');
    if (existsSync(rp)) exportReport = JSON.parse(await readFile(rp, 'utf8'));
    return { models, ortVersion: packageVersion('onnxruntime-web', root), fftjsVersion: packageVersion('fft.js', root), exportReport };
  }

  return httpServer(async (req, res) => {
    const headers = { 'Cache-Control': 'no-store' };
    if (coi) Object.assign(headers, {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cross-Origin-Resource-Policy': 'same-origin',
    });
    const send = (code, body, type) => { res.writeHead(code, { ...headers, 'Content-Type': type }); res.end(body); };
    try {
      if (req.method !== 'GET' && req.method !== 'HEAD') return send(405, 'method not allowed', 'text/plain');
      const path = new URL(req.url, 'http://localhost').pathname;
      if (path === '/api/info') return send(200, JSON.stringify(await info()), MIME['.json']);
      if (path === '/vendor/fft.mjs') {
        if (!existsSync(fftFile)) return send(404, 'fft.js not installed: run npm install', 'text/plain');
        const src = await readFile(fftFile, 'utf8');
        return send(200, `const module = { exports: {} };\nconst exports = module.exports;\n${src}\nexport default module.exports;\n`, MIME['.mjs']);
      }
      let file = null;
      if (path === '/' || path === '/index.html') file = join(root, 'index.html');
      else if (path.startsWith('/ort/')) file = safeJoin(ortDir, path.slice(5));
      else if (path.startsWith('/models/')) file = safeJoin(modelsDir, path.slice(8));
      else if (PAGE_FILES.has(path.slice(1))) file = join(root, path.slice(1));
      if (!file || !existsSync(file) || !(await stat(file)).isFile()) return send(404, `not found: ${path}`, 'text/plain');
      return send(200, await readFile(file), MIME[extname(file)] || 'application/octet-stream');
    } catch (error) {
      return send(500, String(error?.stack || error), 'text/plain');
    }
  });
}

export function listen(server, port = 8173, host = '127.0.0.1') {
  return new Promise((resolvePromise, reject) => {
    server.once('error', reject);
    server.listen(port, host, () => resolvePromise(server.address().port));
  });
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const portArg = args.indexOf('--port');
  const port = portArg >= 0 ? Number(args[portArg + 1]) : Number(process.env.PORT || 8173);
  const coi = !args.includes('--no-coi');
  const server = createServer({ coi });
  const actual = await listen(server, port);
  const ortVersion = packageVersion('onnxruntime-web');
  console.log(`Separator speed probe: http://127.0.0.1:${actual}/  (COOP/COEP ${coi ? 'on' : 'OFF'}, onnxruntime-web ${ortVersion ?? 'NOT INSTALLED - run npm install'})`);
  if (!existsSync(join(HERE, 'models'))) console.log('No ./models folder yet: export the models first (see README.md).');
}
