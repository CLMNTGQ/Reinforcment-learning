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

function tileSurface(ctx, type, theme) {
  const w = halfWidth - 2;
  const h = halfHeight - 2;
  const [light, dark, edge] = (theme[type] ?? theme.safe);
  const gradient = ctx.createLinearGradient(-w, -h, w, h);
  gradient.addColorStop(0, light);
  gradient.addColorStop(1, dark);
  polygon(ctx, diamond(w, h), gradient, edge);

  if (type === 'pit') {
    const [top, right, bottom, left] = diamond(w - 15, h - 9);
    const floor = [0, 15];
    polygon(ctx, [top, right, bottom, left], dark);
    polygon(ctx, [left, top, floor, [left[0] + 16, 14]], light);
    polygon(ctx, [top, right, [right[0] - 16, 14], floor], theme.wall);
    polygon(ctx, [left, top, right, bottom], null, edge);
    return;
  }

  if (type === 'start' || type === 'goal') {
    ctx.save();
    ctx.lineWidth = 3;
    if (type === 'start') ctx.setLineDash([13, 6]);
    polygon(ctx, diamond(w - 12, h - 7), null, theme.mark);
    ctx.restore();
  } else {
    polygon(ctx, diamond(w - 7, h - 5), null, edge);
  }

  if (type === 'ice' && theme.id === 'sim') {
    for (let x = -24; x <= 24; x += 16) {
      polygon(ctx, [[x - 23, 12], [x + 23, -12], [x + 27, -10], [x - 19, 14]], '#5ee4dd66');
    }
  } else if (type === 'ice') {
    polygon(ctx, [[-40, -5], [7, -30], [30, -18], [-17, 7]], '#ffffff23');
    polygon(ctx, [[-18, 12], [38, -17], [48, -12], [-8, 17]], '#ffffff1c');
  } else if (theme.id === 'robotics') {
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

function panel(ctx, x, y, w, h, radius, fill, stroke = '#1c1824') {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, radius);
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.strokeStyle = stroke;
  ctx.stroke();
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
  for (const [x, baseline] of [[15, -8], [-15, 5]]) {
    const y = baseline + Math.sign(x) * stride;
    prism(ctx, x + 7, y, 16, 8, 7, ['#ffb052', '#b56524', '#7652a3']);
    polygon(ctx, [[x - 6, y - 6], [x + 8, y - 8], [x + 1, y - 27],
      [x - 6, y - 36], [x - 17, y - 29]], '#30323b', '#15151b');
    panel(ctx, x - 12, y - 37, 17, 15, 4, '#aeb0b6');
    polygon(ctx, [[x - 20, y - 38], [x - 8, y - 36], [x - 9, y - 28],
      [x - 17, y - 16], [x - 22, y - 19]], '#b58ce0', '#6f5092');
    panel(ctx, x - 4, y - 22, 10, 12, 3, '#4b4d57');
    for (const offset of [-8, 1]) {
      panel(ctx, x + offset, y - 33, 2, 2, 1, '#161820');
    }
  }
  panel(ctx, -24, -53, 44, 25, 10, '#78559c');
  panel(ctx, -22, -50, 37, 17, 7, '#bf9ae8', '#9872bf');
  panel(ctx, 1, -87, 13, 36, 4, '#30313a');
  panel(ctx, -1, -83, 11, 12, 3, '#51535d');
  panel(ctx, 4, -69, 12, 11, 3, '#454751');
  panel(ctx, 6, -66, 3, 3, 1, '#bebdc1');
  ctx.save();
  ctx.translate(9, -80);
  ctx.rotate(-0.15);
  ctx.translate(-9, 80);
  panel(ctx, -23, -110, 59, 33, [19, 16, 5, 8], '#b58cde');
  polygon(ctx, [[-19, -103], [-7, -108], [-2, -105], [-9, -89], [-12, -79], [-22, -80]], '#8b66b2');
  panel(ctx, -9, -106, 45, 27, [13, 12, 4, 4], '#787c80');
  panel(ctx, 8, -99, 16, 16, 8, '#b6d6f1', '#6c8ec0');
  panel(ctx, 12, -95, 8, 8, 4, '#171922');
  panel(ctx, 14, -94, 2, 2, 1, '#e7f2ff');
  panel(ctx, 28, -91, 4, 3, 1, '#1d1b23');
  polygon(ctx, [[-16, -80], [35, -80], [42, -77], [32, -73], [-7, -75]], '#ff9d42', '#713c32');
  polygon(ctx, [[-10, -70], [22, -71], [31, -76], [34, -71], [23, -65], [-4, -65]], '#ed7937', '#713c32');
  polygon(ctx, [[-7, -70], [20, -71], [25, -69], [2, -68]], '#ffb35a');
  ctx.restore();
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

function drawPlatform(ctx, theme) {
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
  polygon(ctx, [corners[3], corners[2], base[2], base[3]], theme.wall, theme.frame);
  polygon(ctx, corners, theme.wall, theme.frame);
}

export function drawBoard(canvas, state, policy, motion, facing, theme, lastMove) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  drawPlatform(ctx, theme);

  cells.forEach(({ x, y, type }, index) => {
    ctx.save();
    ctx.translate(x, y);
    ctx.transform(...projection, 0, 0);
    tileSurface(ctx, type, theme);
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

  if (theme.id === 'sim' && lastMove) {
    const { x, y } = cells[lastMove.from];
    ctx.save();
    ctx.font = 'bold 12px monospace';
    ctx.fillStyle = '#142333';
    ctx.fillRect(x - 70, y - 50, 140, 32);
    ctx.fillStyle = '#b8ffef';
    const labels = ['N', 'E', 'S', 'W'];
    ctx.fillText(`Command  ${labels[lastMove.action]}`, x - 60, y - 37);
    ctx.fillText(`Actual   ${labels[lastMove.actual]}`, x - 60, y - 24);
    ctx.restore();
  }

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
