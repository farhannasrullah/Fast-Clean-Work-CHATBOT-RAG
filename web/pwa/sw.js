// Halaman tidak di-cache (butuh login dan harus selalu baru); hanya pesan jelas saat tidak ada internet.
self.addEventListener('fetch', (event) => {
  if (event.request.mode !== 'navigate') return;
  event.respondWith(fetch(event.request).catch(() => new Response(
    '<!doctype html><html lang="id"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' +
    '<title>Tidak ada internet</title><body style="font:15px/1.6 system-ui;background:#eef0f5;color:#1f2937;text-align:center;padding:20vh 24px">' +
    '<h1 style="color:#2d1e4d;font-size:22px">Tidak ada internet</h1><p>Sambungkan ke internet, lalu coba lagi.</p>' +
    '<p><a href="/" style="color:#6d44b8;font-weight:700">Coba lagi</a></p>',
    { headers: { 'Content-Type': 'text/html; charset=utf-8' } })));
});
