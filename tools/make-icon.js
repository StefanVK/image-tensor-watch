// Generates media/icon-marketplace.svg; render it to media/icon.png (256x256) with any browser, e.g.
// msedge --headless --default-background-color=00000000 --window-size=256,256 --screenshot=media/icon.png page-with-the-svg.html
// Usage: node tools/make-icon.js media/icon-marketplace.svg
const fs = require('fs');
const out = process.argv[2];

const viridis = [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]];
function cmap(t) {
  t = Math.max(0, Math.min(1, t));
  const f = t * (viridis.length - 1), k = Math.min(Math.floor(f), viridis.length - 2), r = f - k;
  return viridis[k].map((c, i) => Math.round(c + (viridis[k + 1][i] - c) * r));
}
const hex = c => '#' + c.map(v => v.toString(16).padStart(2, '0')).join('');
const val = (x, y) => Math.exp(-((x - 1.6) ** 2 + (y - 1.6) ** 2) / 7); // soft blob, bright toward top-left

const N = 6, cell = 26, gap = 3, x0 = 38, y0 = 38;
let tiles = '';
for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
  tiles += `<rect x="${x0 + x * (cell + gap)}" y="${y0 + y * (cell + gap)}" width="${cell}" height="${cell}" rx="3" fill="${hex(cmap(val(x, y)))}"/>`;
}

// Magnifier over the lower right: enlarged 2x2 pixels with a value.
const cx = 160, cy = 160, r = 54;
const big = 54;
const px = [[3, 3], [4, 3], [3, 4], [4, 4]];
let lens = '';
px.forEach(([x, y], k) => {
  const bx = cx - big + (k % 2) * big, by = cy - big + Math.floor(k / 2) * big;
  lens += `<rect x="${bx}" y="${by}" width="${big}" height="${big}" fill="${hex(cmap(val(x, y)))}"/>`;
});
const v = String(Math.round(val(3, 3) * 255));
lens += `<line x1="${cx}" y1="${cy - big}" x2="${cx}" y2="${cy + big}" stroke="#000" stroke-opacity="0.35" stroke-width="2"/>`;
lens += `<line x1="${cx - big}" y1="${cy}" x2="${cx + big}" y2="${cy}" stroke="#000" stroke-opacity="0.35" stroke-width="2"/>`;
lens += `<text x="${cx - big / 2}" y="${cy - big / 2 + 7}" font-family="Consolas, 'DejaVu Sans Mono', monospace" font-size="23" font-weight="700" text-anchor="middle" fill="#fff">${v}</text>`;

const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#2f3142"/>
      <stop offset="1" stop-color="#16171f"/>
    </linearGradient>
    <clipPath id="lens"><circle cx="${cx}" cy="${cy}" r="${r}"/></clipPath>
  </defs>
  <rect x="8" y="8" width="240" height="240" rx="44" fill="url(#bg)"/>
  ${tiles}
  <line x1="${cx + r * 0.72}" y1="${cy + r * 0.72}" x2="226" y2="226" stroke="#c9ccd6" stroke-width="20" stroke-linecap="round"/>
  <circle cx="${cx}" cy="${cy}" r="${r + 4}" fill="#16171f"/>
  <g clip-path="url(#lens)">${lens}</g>
  <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#e8eaf0" stroke-width="9"/>
</svg>
`;
fs.writeFileSync(out, svg);
console.log('wrote', out);
