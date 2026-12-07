import { actions, terrain, width } from './microduck.mjs';

const halfWidth = 96;
const halfHeight = 53;
const palette = {
  start: ['#51465f', '#353047', '#5f526c'],
  safe: ['#51465f', '#353047', '#5f526c'],
  ice: ['#a46cf0', '#664192', '#d6adff'],
  pit: ['#251e37', '#181326', '#5f526c'],
  goal: ['#594444', '#392d38', '#98754f'],
};

function polygon(ctx, points, fill, stroke) {
  ctx.beginPath();
  points.forEach(([x, y], index) => {
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.closePath();
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.stroke();
  }
}

function diamond(w, h, y = 0) {
  return [[0, y - h], [w, y], [0, y + h], [-w, y]];
}

function tileSurface(ctx, type) {
  const w = halfWidth - 2;
  const h = halfHeight - 2;
  const depth = 24;

  polygon(ctx, [[-w, 0], [0, h], [0, h + depth], [-w, depth]], '#272037', '#463a57');
  polygon(ctx, [[0, h], [w, 0], [w, depth], [0, h + depth]], '#181426', '#463a57');
  const [light, dark, edge] = palette[type];
  const gradient = ctx.createLinearGradient(-w, -h, w, h);
  gradient.addColorStop(0, light);
  gradient.addColorStop(1, dark);
  polygon(ctx, diamond(w, h), gradient, edge);

  if (type === 'pit') {
    const [top, right, bottom, left] = diamond(w - 15, h - 9);
    const floor = [0, 15];
    polygon(ctx, [top, right, bottom, left], '#0c0915');
    polygon(ctx, [left, top, floor, [left[0] + 16, 14]], '#3b304c');
    polygon(ctx, [top, right, [right[0] - 16, 14], floor], '#21182f');
    polygon(ctx, [left, top, right, bottom], null, '#7c6b90');
    return;
  }

  if (type === 'start' || type === 'goal') {
    ctx.save();
    ctx.lineWidth = 3;
    if (type === 'start') ctx.setLineDash([13, 6]);
    polygon(ctx, diamond(w - 12, h - 7), null, '#f5b74d');
    ctx.restore();
  } else {
    polygon(ctx, diamond(w - 7, h - 5), null, edge);
  }

  if (type === 'ice') {
    polygon(ctx, [[-40, -5], [7, -30], [30, -18], [-17, 7]], '#ffffff23');
    polygon(ctx, [[-18, 12], [38, -17], [48, -12], [-8, 17]], '#ffffff1c');
  } else {
    for (const [x, y] of diamond(w - 12, h - 8)) {
      ctx.fillStyle = '#1d172a';
      ctx.beginPath();
      ctx.ellipse(x, y, 3.5, 2, 0, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
}

function beacon(ctx) {
  ctx.save();
  ctx.shadowColor = '#ffb23f';
  ctx.shadowBlur = 28;
  polygon(ctx, diamond(25, 13), '#f5b74d');
  ctx.restore();
  polygon(ctx, diamond(23, 12, -7), '#574659', '#261d32');
  prism(ctx, 0, -8, 14, 8, 38, ['#ffe19b', '#f7a932', '#c77824']);
  polygon(ctx, [[0, -22], [8, -26], [8, -41], [0, -37]], '#fff0b2');
}

function prism(ctx, x, y, w, h, depth, [top, left, right]) {
  const upper = diamond(w, h, y - depth).map(([dx, dy]) => [x + dx, dy]);
  const lower = diamond(w, h, y).map(([dx, dy]) => [x + dx, dy]);
  polygon(ctx, [upper[3], upper[2], lower[2], lower[3]], left, '#231c2c');
  polygon(ctx, [upper[2], upper[1], lower[1], lower[2]], right, '#231c2c');
  polygon(ctx, upper, top, '#231c2c');
}

function robot(ctx, sunk) {
  ctx.save();
  if (sunk) {
    ctx.translate(0, 12);
    ctx.globalAlpha = 0.5;
    ctx.scale(0.7, 0.7);
  }
  ctx.beginPath();
  ctx.ellipse(2, 7, 36, 15, 0, 0, 2 * Math.PI);
  ctx.fillStyle = '#100b1b99';
  ctx.fill();
  for (const [x, y] of [[13, -8], [-13, 5]]) {
    prism(ctx, x + 5, y, 15, 8, 6, ['#8f849c', '#61576f', '#473e54']);
    prism(ctx, x, y - 6, 7, 5, 24, ['#777085', '#51485e', '#30293c']);
    ctx.beginPath();
    ctx.arc(x - 3, y - 17, 4, 0, 2 * Math.PI);
    ctx.fillStyle = '#272033';
    ctx.fill();
  }
  prism(ctx, -21, -30, 10, 7, 12, ['#d6c9e8', '#857792', '#54475e']);
  prism(ctx, 0, -25, 24, 14, 27, ['#716582', '#3d354c', '#514762']);
  polygon(ctx, [[12, -32], [19, -36], [19, -42], [12, -38]], '#ffbe56');
  prism(ctx, 4, -55, 20, 12, 24, ['#f2e8ff', '#b1a4bd', '#d3c6e0']);
  polygon(ctx, [[-2, -67], [3, -64], [3, -55], [-2, -57]], '#20172c');
  polygon(ctx, [[16, -68], [20, -70], [20, -61], [16, -59]], '#20172c');
  prism(ctx, 18, -55, 14, 7, 5, ['#ffd27b', '#d99327', '#a7601e']);
  ctx.restore();
}

function policyArrow(ctx, action, center) {
  const [row, col] = actions[action];
  const angle = Math.atan2((col - row) * halfHeight, (row + col) * halfWidth);
  ctx.save();
  ctx.translate(...center);
  ctx.rotate(angle);
  polygon(ctx, [[-11, -3], [0, -3], [0, -7], [11, 0], [0, 7], [0, 3], [-11, 3]],
    '#f6e9ff', '#241536');
  ctx.restore();
}

const cells = terrain.flatMap((row, r) => row.map((type, c) => ({
  state: r * width + c,
  type,
  x: 162 + (r + c) * halfWidth,
  y: 302 + (c - r) * halfHeight,
}))).sort((a, b) => a.y - b.y);

export function drawBoard(canvas, state, policy) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.save();
  ctx.shadowBlur = 33;
  ctx.shadowOffsetY = 22;
  ctx.shadowColor = '#0a0615';
  ctx.translate(450, 310);
  polygon(ctx, diamond(390, 214), '#181426');
  ctx.restore();

  for (const cell of cells) {
    ctx.save();
    ctx.translate(cell.x, cell.y);
    tileSurface(ctx, cell.type);
    ctx.restore();
  }

  for (const cell of cells) {
    ctx.save();
    ctx.translate(cell.x, cell.y);
    if (cell.type === 'goal' && state !== cell.state) beacon(ctx);
    if (cell.state === state) robot(ctx, cell.type === 'pit');
    if (policy && cell.type !== 'pit' && cell.type !== 'goal') {
      const offsets = [[-27, 13], [27, 13], [27, -13], [-27, -13]];
      for (const action of policy[cell.state]) {
        const [x, y] = offsets[action];
        policyArrow(ctx, action, [x, y + (cell.state === state ? 7 : 0)]);
      }
    }
    ctx.restore();
  }
}
