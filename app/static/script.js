// `app/static/script.js`

async function predict(text, top_k){
    const r = await fetch('/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ text, top_k: Number(top_k)||3 })
    });
    if(!r.ok){ throw new Error('Error en la solicitud'); }
    return r.json();
}


const textEl = document.getElementById('text');
const topkEl = document.getElementById('topk');
const goEl = document.getElementById('go');
const statusEl = document.getElementById('status');
const resultsEl = document.getElementById('results');


goEl.addEventListener('click', async () => {
    const txt = (textEl.value||'').trim();
    if(!txt){ textEl.focus(); return; }
    statusEl.textContent = 'Consultando…';
    resultsEl.innerHTML = '';
    try{
        const data = await predict(txt, topkEl.value);
        statusEl.textContent = '';
        if(!data.predictions || !data.predictions.length){
            resultsEl.innerHTML = '<div class="card">No se encontraron resultados.</div>';
            return;
        }
        data.predictions.forEach(p => {
            const div = document.createElement('div');
            div.className = 'card';
            div.innerHTML = `<div class="code">${p.postal_code}</div>`+
                            `<div class="score">confianza: ${p.score}</div>`;
            resultsEl.appendChild(div);
        });
    }catch(e){
    statusEl.textContent = 'Ocurrió un error. Intenta de nuevo.';
    }
});