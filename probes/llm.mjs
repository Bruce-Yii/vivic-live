const dec = new TextDecoder();
async function run(label, extra) {
  const t1 = performance.now();
  const r = await fetch('https://api.deepseek.com/chat/completions', {
    method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + process.env.DEEPSEEK_API_KEY },
    body: JSON.stringify({ model: 'deepseek-flash', stream: true, max_tokens: 300, messages: [{ role: 'system', content: '你是语音助手，回答简短口语化，一两句话。' }, { role: 'user', content: '明天适合去爬山吗？' }], ...extra }),
  });
  let ft = 0, fr = 0, text = '', rc = 0, buf = '', err = '';
  for await (const chunk of r.body) {
    buf += dec.decode(chunk, { stream: true }); const ls = buf.split('\n'); buf = ls.pop();
    for (const l of ls) {
      if (!l.startsWith('data:') || l.includes('[DONE]')) { if (l && !l.startsWith('data:')) err += l; continue; }
      const d = JSON.parse(l.slice(5)).choices?.[0]?.delta ?? {};
      if (d.reasoning_content) { rc += d.reasoning_content.length; if (!fr) fr = performance.now() - t1; }
      if (d.content) { if (!ft) ft = performance.now() - t1; text += d.content; }
    }
  }
  console.log(`${label}: status=${r.status} firstReasoning=${fr.toFixed(0)} firstContent=${ft.toFixed(0)}ms total=${(performance.now()-t1).toFixed(0)}ms reasoningChars=${rc} text=${text.slice(0,50)} ${err.slice(0,200)}`);
}
await run('default', {});
await run('thinking-disabled', { thinking: { type: 'disabled' } });
await run('thinking-disabled#2', { thinking: { type: 'disabled' } });
