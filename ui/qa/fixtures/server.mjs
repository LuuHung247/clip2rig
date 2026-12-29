import { createServer } from 'node:http';

const html = `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>QA harness fixture</title>
<style>body{font:18px/1.5 system-ui;margin:0;color:#172b3a;background:#fff}main{max-width:50rem;margin:auto;padding:24px}label,input,button{display:block}input,button{font:inherit;margin:12px 0;padding:10px;box-sizing:border-box;max-width:100%}button{background:#123f58;color:white;border:2px solid #123f58}input{border:2px solid #43535f}input:focus-visible,button:focus-visible{outline:3px solid #a64000;outline-offset:3px}</style></head>
<body><main><h1>Test harness check</h1><p>Fixture for checking the tooling. This is not a product application.</p>
<form><label for="email">Email</label><input id="email" name="email" type="email" required><button type="submit">Send request</button><p role="status"></p></form></main>
<script>document.querySelector('form').addEventListener('submit',e=>{e.preventDefault();document.querySelector('[role=status]').textContent='Request received'});
const fault=new URL(location.href).searchParams.get('fault');
if(fault==='overflow')document.querySelector('main').style.minWidth='2000px';
if(fault==='console')console.error('fixture error');
if(fault==='a11y')document.querySelector('label').remove();
if(fault==='copy')document.querySelector('p').textContent=String.fromCharCode(8212);
if(fault==='http')fetch('/missing-resource');
if(fault==='shell-heading'){document.querySelector('h1').textContent='Missing route content';document.body.insertAdjacentHTML('afterbegin','<nav aria-label="Fixture"><h1>Test harness check</h1></nav>')}
</script></body></html>`;

const server = createServer((request, response) => {
  if (request.url === '/missing-resource') { response.writeHead(500); response.end('Fixture HTTP failure'); return; }
  response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
  response.end(html);
});
server.listen(43179, '127.0.0.1');
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => server.close(() => process.exit(0)));
