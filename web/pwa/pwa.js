// Pasang sebagai aplikasi: daftar service worker, lalu ajak pasang sekali saja saat pertama dibuka.
(() => {
  if ('serviceWorker' in navigator) navigator.serviceWorker.register('/sw.js').catch(() => {});
  const KEY = 'pwa-ajakan';
  let seen = null;
  try { seen = localStorage.getItem(KEY); } catch (e) { /* mode privat */ }
  if (seen || navigator.standalone || matchMedia('(display-mode: standalone)').matches) return;

  const name = document.querySelector('meta[name="application-name"]').content;
  const ios = /iphone|ipad|ipod/i.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  let installer = null, box = null, done = false;

  function close() {
    done = true;
    try { localStorage.setItem(KEY, '1'); } catch (e) { /* mode privat */ }
    if (box) { box.close(); box.remove(); box = null; }
  }

  function render() {
    if (done) return;
    if (!box) {
      box = document.createElement('dialog');
      box.id = 'pwa';
      box.setAttribute('aria-labelledby', 'pwaTitle');
      box.addEventListener('cancel', close);
      document.body.appendChild(box);
    }
    const how = installer ? 'Buka langsung dari layar utama, seperti aplikasi lain.'
      : ios ? 'Di Safari, tekan tombol Bagikan (kotak dengan panah ke atas), lalu pilih \u201cTambahkan ke Layar Utama\u201d.'
      : 'Buka menu browser (\u22ee), lalu pilih \u201cInstal aplikasi\u201d atau \u201cTambahkan ke layar utama\u201d.';
    box.innerHTML = '<style>#pwa{margin:auto;width:min(360px,calc(100vw - 32px));padding:24px;border:1px solid var(--b,var(--line,#dbe0ea));border-radius:20px;background:var(--panel,#fff);color:var(--text,var(--ink,#1f2937));text-align:center;box-shadow:0 8px 30px rgba(45,30,77,.18);font:14px/1.55 "Plus Jakarta Sans",system-ui,sans-serif}'
      + '#pwa::backdrop{background:rgba(17,24,39,.45)}#pwa img{width:64px;height:64px;border-radius:14px}#pwa h2{margin:12px 0 6px;font-size:18px;font-weight:700;color:var(--heading,#2d1e4d)}#pwa p{margin:0 0 16px}'
      + '#pwa button{display:block;width:100%;min-height:44px;margin-top:8px;border-radius:10px;border:0;font:inherit;font-weight:700;cursor:pointer}'
      + '#pwaYes{background:#6d44b8;color:#fff}#pwaNo{background:transparent;color:inherit}</style>'
      + '<img src="/ikon-192.png" alt=""><h2 id="pwaTitle"></h2><p></p>'
      + (installer ? '<button type="button" id="pwaYes">Pasang aplikasi</button>' : '')
      + '<button type="button" id="pwaNo">' + (installer ? 'Nanti saja' : 'Mengerti') + '</button>';
    box.querySelector('h2').textContent = 'Pasang ' + name;
    box.querySelector('p').textContent = how;
    box.querySelector('#pwaNo').onclick = close;
    const yes = box.querySelector('#pwaYes');
    if (yes) yes.onclick = () => { const event = installer; close(); event.prompt(); };
    if (!box.open) box.showModal();
  }

  addEventListener('beforeinstallprompt', (event) => {
    event.preventDefault();
    installer = event;
    render();
  });
  addEventListener('appinstalled', close);
  // iPhone dan browser tanpa beforeinstallprompt: tampilkan petunjuk manual
  setTimeout(() => { if (!box && !installer) render(); }, 2500);
})();
