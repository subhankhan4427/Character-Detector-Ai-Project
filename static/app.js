const canvas = document.getElementById('drawing');
const ctx = canvas.getContext('2d');
const hint = document.getElementById('canvasHint');
const message = document.getElementById('message');
const result = document.getElementById('result');
const emptyResult = document.getElementById('emptyResult');
const alternativesButton = document.getElementById('alternativesBtn');
const alternativesList = document.getElementById('alternativesList');
const categorySelect = document.getElementById('category');
let drawing = false;
let hasInk = false;
let uploadFile = null;

function resetCanvas() {
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 24;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  hasInk = false;
  uploadFile = null;
  hint.hidden = false;
  message.textContent = '';
  result.hidden = true;
  emptyResult.hidden = false;
  alternativesButton.hidden = true;
  alternativesList.hidden = true;
  document.getElementById('uploadInput').value = '';
}

function point(event) {
  const rect = canvas.getBoundingClientRect();
  return { x: (event.clientX - rect.left) * canvas.width / rect.width,
           y: (event.clientY - rect.top) * canvas.height / rect.height };
}
canvas.addEventListener('pointerdown', event => {
  event.preventDefault();
  canvas.setPointerCapture(event.pointerId);
  const p = point(event);
  ctx.beginPath();
  ctx.moveTo(p.x, p.y);
  ctx.lineTo(p.x + .01, p.y + .01);
  ctx.stroke();
  drawing = true;
  hasInk = true;
  uploadFile = null;
  hint.hidden = true;
});
canvas.addEventListener('pointermove', event => {
  if (!drawing) return;
  const p = point(event);
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
});
['pointerup', 'pointercancel'].forEach(name => canvas.addEventListener(name, () => drawing = false));
document.getElementById('clearBtn').addEventListener('click', resetCanvas);
document.getElementById('uploadInput').addEventListener('change', event => {
  uploadFile = event.target.files[0] || null;
  if (uploadFile) {
    hint.hidden = true;
    message.textContent = `Selected: ${uploadFile.name}`;
  }
});
categorySelect.addEventListener('change', () => {
  if (hasInk || uploadFile) document.getElementById('predictBtn').click();
});
function predictionRow(item) {
  return `<div class="prediction-row"><b>${item.character}</b><div class="bar"><i style="width:${item.confidence}%"></i></div><span>${item.confidence}%</span></div>`;
}
alternativesButton.addEventListener('click', () => {
  alternativesList.hidden = !alternativesList.hidden;
  alternativesButton.textContent = alternativesList.hidden ? 'Show other guesses' : 'Hide other guesses';
});
document.getElementById('predictBtn').addEventListener('click', async () => {
  if (!hasInk && !uploadFile) {
    message.textContent = 'Draw one character or upload an image first.';
    return;
  }
  const button = document.getElementById('predictBtn');
  button.disabled = true;
  message.textContent = 'Recognizing…';
  try {
    let options;
    if (uploadFile) {
      const form = new FormData();
      form.append('image', uploadFile);
      form.append('category', categorySelect.value);
      options = { method: 'POST', body: form };
    } else {
      options = { method: 'POST', headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ image: canvas.toDataURL('image/png'), category: categorySelect.value }) };
    }
    const response = await fetch('/api/predict', options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Prediction failed.');
    document.getElementById('bestCharacter').textContent = data.predictions[0].character;
    document.getElementById('bestConfidence').textContent = `${data.predictions[0].confidence}% confidence`;
    document.getElementById('processedImage').src = data.processed_image;
    document.getElementById('predictionList').innerHTML = data.predictions.length > 1
      ? `<p class="alternative-label">Another possibility</p>${predictionRow(data.predictions[1])}`
      : '';
    alternativesList.innerHTML = data.other_guesses.map(predictionRow).join('');
    alternativesList.hidden = true;
    alternativesButton.hidden = data.other_guesses.length === 0;
    alternativesButton.textContent = 'Show other guesses';
    document.querySelector('.result-note').textContent = data.category === 'all'
      ? 'Letters and digits can look alike. Choose Digits only or Letters only if you know the type.'
      : `Scores compare ${data.category === 'digit' ? 'digits' : 'letters'} only. The preview shows the image used by the model.`;
    emptyResult.hidden = true;
    result.hidden = false;
    message.textContent = '';
  } catch (error) {
    message.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
resetCanvas();
