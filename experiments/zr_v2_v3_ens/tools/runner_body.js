  const R = CFG.remote;
  const base = new URL(page.url()).pathname.replace(/\/$/, '');
  const rd = (p) => page.evaluate(async ([b, p]) => {
    const r = await fetch(`${b}/vscode-remote-resource?path=${encodeURIComponent(p)}&_=${Date.now()}`, { credentials: 'include' });
    return { s: r.status, t: await r.text() };
  }, [base, p]);
  const sleep = (ms) => page.waitForTimeout(ms);
  const send = async (line) => { await page.keyboard.insertText(line); await page.keyboard.press('Enter'); };

  const prefix = `${R}/${CFG.name}`;
  if (!CFG.pollOnly) {
    let focused = false;
    for (const fr of page.frames()) {
      const loc = fr.locator('.xterm-helper-textarea');
      if (await loc.count()) { await loc.first().focus(); focused = true; break; }
    }
    if (!focused) return { error: 'terminal textarea not found (open the terminal with Ctrl+`)' };
    await send(`mkdir -p ${R}`);
    await send(`rm -f ${prefix}.done ${prefix}.out ${prefix}.sha`);
    for (let i = 0; i < 100; i++) { const r = await rd(`${prefix}.sha`); if (r.s === 404) break; await sleep(300); }
    for (const p of CFG.puts) {
      await send(`mkdir -p "$(dirname '${p.remote}')" && : > '${p.remote}.b64'`);
      for (const c of p.chunks) { await send(`printf %s '${c}' >> '${p.remote}.b64'`); await sleep(40); }
      await send(`base64 -d '${p.remote}.b64' > '${p.remote}' && rm -f '${p.remote}.b64'`);
    }
    if (CFG.puts.length) {
      await send(`sha256sum ${CFG.puts.map(p => `'${p.remote}'`).join(' ')} > ${prefix}.sha`);
      let sha = null;
      for (let i = 0; i < 150; i++) { await sleep(500); const r = await rd(`${prefix}.sha`); if (r.s === 200 && r.t.trim().split('\n').length >= CFG.puts.length) { sha = r.t; break; } }
      if (!sha) return { error: 'upload verification timed out' };
      const got = Object.fromEntries(sha.trim().split('\n').map(l => { const [h, f] = l.split(/\s+/, 2); return [f, h]; }));
      for (const p of CFG.puts) if (got[p.remote] !== p.sha) return { error: 'sha mismatch for ' + p.remote, got: got[p.remote], want: p.sha };
    }
    if (CFG.run) {
      await send(`nohup sh -c "cd ${R} && bash ${prefix}.sh > ${prefix}.out 2>&1; echo \\$? > ${prefix}.done" > /dev/null 2>&1 &`);
    }
  }
  if (!CFG.run && !CFG.pollOnly) return { ok: 'uploaded', puts: CFG.puts.map(p => p.remote) };

  const t0 = Date.now();
  let done = null;
  while (Date.now() - t0 < CFG.wait * 1000) {
    const d = await rd(`${prefix}.done`);
    if (d.s === 200) { done = d.t.trim(); break; }
    await sleep(2000);
  }
  const o = await rd(`${prefix}.out`);
  const txt = o.s === 200 ? o.t : '';
  return { name: CFG.name, finished: done !== null, exit: done, outLen: txt.length, out: txt.length > CFG.tail ? '...[truncated]...\n' + txt.slice(-CFG.tail) : txt };

