import { actions, terrain, width } from './microduck.mjs';

const halfWidth = 96;
const halfHeight = 53;
// Logical east is almost horizontal. Logical south has a shallow cabinet skew.
const east = [172, 5];
const south = [-30, 104];
const projection = [
  (east[0] + south[0]) / (2 * halfWidth),
  (east[1] + south[1]) / (2 * halfWidth),
  (east[0] - south[0]) / (2 * halfHeight),
  (east[1] - south[1]) / (2 * halfHeight),
];

function project(x, y) {
  const [a, b, c, d] = projection;
  return [a * x + c * y, b * x + d * y];
}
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

function robot(ctx, sunk, { lift = 0, stride = 0, lean = 0, facing = 1 } = {}) {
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
  ctx.translate(0, -lift);
  ctx.scale(facing, 1);
  ctx.transform(1, 0, lean * facing, 1, 0, 0);
  for (const [x, baseline] of [[13, -8], [-13, 5]]) {
    const y = baseline + Math.sign(x) * stride;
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
  const angle = Math.atan2(row * south[1] + col * east[1], row * south[0] + col * east[0]);
  ctx.save();
  ctx.translate(...center);
  ctx.rotate(angle);
  polygon(ctx, [[-11, -3], [0, -3], [0, -7], [11, 0], [0, 7], [0, 3], [-11, 3]],
    '#f6e9ff', '#241536');
  ctx.restore();
}

function gridPoint(row, col) {
  return [234 + col * east[0] + row * south[0], 156 + col * east[1] + row * south[1]];
}

const cells = terrain.flatMap((row, r) => row.map((type, c) => {
  const [x, y] = gridPoint(r, c);
  return { type, x, y };
}));

function drawPlatform(ctx) {
  const corners = [
    gridPoint(-0.5, -0.5), gridPoint(-0.5, width - 0.5),
    gridPoint(width - 0.5, width - 0.5), gridPoint(width - 0.5, -0.5),
  ];
  const base = corners.map(([x, y]) => [x, y + 23]);
  ctx.save();
  ctx.shadowBlur = 34;
  ctx.shadowOffsetY = 17;
  ctx.shadowColor = '#090614';
  polygon(ctx, base, '#21192f');
  ctx.restore();
  polygon(ctx, [corners[0], corners[3], base[3], base[0]], '#1c172a', '#4b3e58');
  polygon(ctx, [corners[3], corners[2], base[2], base[3]], '#2e243e', '#534363');
  polygon(ctx, corners, '#2b223c', '#675578');
}

export function drawBoard(canvas, state, policy, motion, facing) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  drawPlatform(ctx);

  cells.forEach(({ x, y, type }, index) => {
    ctx.save();
    ctx.translate(x, y);
    ctx.transform(...projection, 0, 0);
    tileSurface(ctx, type);
    if (index === state) {
      polygon(ctx, diamond(halfWidth - 5, halfHeight - 4), null, '#f5e7ff');
    }
    ctx.restore();
  });

  cells.forEach(({ x, y, type }, index) => {
    ctx.save();
    ctx.translate(x, y);
    if (type === 'goal') {
      ctx.translate(34, -12);
      beacon(ctx);
    } else if (policy && type !== 'pit') {
      const offsets = [[8, -32], [57, 0], [-8, 32], [-57, 0]];
      for (const action of policy[index]) policyArrow(ctx, action, offsets[action]);
    }
    ctx.restore();
  });

  const current = cells[state];
  const previous = motion ? cells[motion.from] : current;
  const t = motion?.progress ?? 1;
  const travel = motion?.slip ? 1 - (1 - t) ** 2 : Math.min(1, t * 1.3);
  const x = previous.x + (current.x - previous.x) * travel;
  const y = previous.y + (current.y - previous.y) * travel;
  const step = !motion?.slip && Math.sin(travel * Math.PI);
  const bounce = current.type === 'goal' && t > 0.77
    ? Math.sin((t - 0.77) / 0.23 * Math.PI) * 19 : 0;
  ctx.save();
  if (motion?.slip && t < 1 && previous !== current) {
    for (const distance of [0.64, 0.45, 0.26]) {
      const trailX = previous.x + (x - previous.x) * distance;
      const trailY = previous.y + (y - previous.y) * distance;
      ctx.beginPath();
      ctx.ellipse(trailX, trailY, 12, 4, 0, 0, 2 * Math.PI);
      ctx.fillStyle = `rgba(220, 181, 255, ${(1 - t) * distance})`;
      ctx.fill();
    }
  }
  ctx.translate(x, y);
  robot(ctx, current.type === 'pit' && travel >= 1, {
    lift: (step || 0) * 12 + bounce,
    stride: (step || 0) * 4,
    lean: motion?.slip ? facing * Math.sin(Math.PI * t) * -0.27 : 0,
    facing,
  });
  ctx.restore();
}
