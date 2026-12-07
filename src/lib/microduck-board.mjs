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
    if (theme.id === 'polar') {
      polygon(ctx, [top, right, [12, 21], left], '#112f4b', '#a8ddf1');
      for (const y of [-5, 6, 15]) {
        polygon(ctx, [[-23, y + 3], [12, y - 3], [28, y], [-8, y + 4]], '#67b6da44');
      }
      return;
    }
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
  } else if (theme.id === 'polar' && type === 'safe') {
    for (const [x, y, w] of [[-25, -7, 24], [17, 15, 17], [13, -20, 15]]) {
      polygon(ctx, [[x-w, y], [x, y-4], [x+w, y], [x, y+5]], '#ffffff50');
    }
  } else if (theme.id === 'model' && type === 'safe') {
    polygon(ctx, diamond(w - 12, h - 8), null, '#fff8ec');
    polygon(ctx, [[-38, -7], [0, -28], [5, -26], [-32, -6]], '#ffffff75');
  } else if (theme.id === 'robotics') {
    for (const [x, y] of diamond(w - 12, h - 8)) {
      ctx.fillStyle = '#1d172a';
      ctx.beginPath();
      ctx.ellipse(x, y, 3.5, 2, 0, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
}

function beacon(ctx, theme, active, pulse) {
  if (theme.id === 'sim') {
    ctx.strokeStyle = theme.mark;
    ctx.lineWidth = 2;
    for (const radius of [10, 22]) {
      ctx.beginPath();
      ctx.arc(0, -8, radius, 0, Math.PI * 2);
      ctx.stroke();
    }
    polygon(ctx, [[0, -38], [6, -29], [0, -31], [-6, -29]], theme.mark);
    return;
  }
  if (active) {
    ctx.save();
    ctx.strokeStyle = '#ffbd59bb';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.ellipse(0, 0, 30 + pulse * 18, 12 + pulse * 6, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }
  ctx.save();
  ctx.shadowColor = '#ffb23f';
  ctx.shadowBlur = active ? 55 : 13;
  polygon(ctx, diamond(25, 13), '#f5b74d');
  ctx.restore();
  polygon(ctx, diamond(23, 12, -7), '#574659', '#261d32');
  prism(ctx, 0, -8, 14, 8, 38, active ? ['#fff8dd', '#ffd777', '#f7a932'] : ['#ffd082', '#c57a2f', '#89501e']);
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

function robot(ctx, sunk, { lift, stride, lean, facing, theme, squash, saluting }) {
  const profile = facing === 1 || facing === 3;
  const rear = facing === 0;
  const mirror = facing === 3 ? -1 : 1;
  const orange = theme.id === 'polar';
  const smooth = theme.id === 'model';
  const shell = orange ? '#ff9c4c' : '#b58cde';
  const shellLight = orange ? '#ffc06e' : '#d1b3f0';
  const shellDark = orange ? '#b65330' : '#78559c';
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
  ctx.scale(mirror * (1 + squash * 0.2), 1 - squash * 0.16);
  ctx.transform(1, 0, lean * mirror, 1, 0, 0);
  const legs = profile ? [[15, -8], [-15, 5]] : [[-15, 2], [15, 2]];
  for (const [x, baseline] of legs) {
    ctx.save();
    ctx.translate(x, -31);
    ctx.rotate(stride * Math.sign(x) * (profile ? 0.034 : 0.012));
    ctx.translate(-x, 31);
    const y = baseline + Math.min(0, Math.sign(x) * stride);
    prism(ctx, x + (profile ? 7 : 0), y, profile ? 16 : 12, 7, 7,
      ['#ffb052', '#b56524', shellDark]);
    polygon(ctx, [[x - 6, y - 6], [x + 8, y - 8], [x + 1, y - 27],
      [x - 6, y - 36], [x - 17, y - 29]], '#30323b', '#15151b');
    panel(ctx, x - 12, y - 37, 17, 15, 4, '#aeb0b6');
    polygon(ctx, [[x - 20, y - 38], [x - 8, y - 36], [x - 9, y - 28],
      [x - 17, y - 16], [x - 22, y - 19]], shell, shellDark);
    panel(ctx, x - 4, y - 22, 10, 12, 3, '#4b4d57');
    if (!smooth) {
      for (const offset of [-8, 1]) panel(ctx, x + offset, y - 33, 2, 2, 1, '#161820');
    }
    ctx.restore();
  }
  panel(ctx, -24, -53, 44, 25, 10, shellDark);
  panel(ctx, -22, -50, 37, 17, 7, shellLight, shellDark);
  panel(ctx, 1, -87, 13, 36, 4, '#30313a');
  panel(ctx, -1, -83, 11, 12, 3, '#51535d');
  panel(ctx, 4, -69, 12, 11, 3, '#454751');
  panel(ctx, 6, -66, 3, 3, 1, '#bebdc1');
  ctx.save();
  ctx.translate(9, -80);
  ctx.rotate(profile ? -0.15 - saluting * 0.24 : 0);
  ctx.scale(1, 1 + (!profile ? saluting * 0.1 : 0));
  ctx.translate(-9, 80);
  if (!profile) {
    panel(ctx, -27, -114, 54, 41, [22, 22, 8, 8], shell, shellDark);
    if (rear) {
      panel(ctx, -19, -106, 38, 22, [14, 14, 6, 6], shellDark);
      for (const y of [-100, -96, -92]) panel(ctx, -10, y, 20, 2, 1, '#4b385e');
    } else {
      panel(ctx, -20, -107, 40, 27, [15, 15, 3, 3], '#787c80');
      panel(ctx, -8, -103, 16, 16, 8, '#b6d6f1', '#6c8ec0');
      panel(ctx, -4, -99, 8, 8, 4, '#171922');
      panel(ctx, -2, -98, 2, 2, 1, '#e7f2ff');
      panel(ctx, 10, -95, 4, 3, 1, '#1d1b23');
      panel(ctx, -27, -81, 54, 5, 2, '#ff9d42', '#713c32');
      panel(ctx, -23, -73, 46, 5, 2, '#ed7937', '#713c32');
    }
    ctx.restore();
    ctx.restore();
    return;
  }
  panel(ctx, -23, -110, 59, 33, [19, 16, 5, 8], shell, shellDark);
  polygon(ctx, [[-19, -103], [-7, -108], [-2, -105], [-9, -89], [-12, -79], [-22, -80]], shellDark);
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
  const base = corners.map(([x, y]) => [x, y + theme.depth]);
  ctx.save();
  ctx.shadowBlur = 34;
  ctx.shadowOffsetY = 17;
  ctx.shadowColor = '#090614';
  polygon(ctx, base, '#21192f');
  ctx.restore();
  polygon(ctx, [corners[0], corners[3], base[3], base[0]], '#1c172a', '#4b3e58');
  polygon(ctx, [corners[3], corners[2], base[2], base[3]], theme.wall, theme.frame);
  polygon(ctx, corners, theme.wall, theme.frame);
  const [left, right] = [corners[3], corners[2]];
  ctx.save();
  if (theme.id === 'robotics') {
    ctx.shadowColor = theme.mark;
    ctx.shadowBlur = 12;
  }
  for (const offset of [.08, .31, .54, .77]) {
    const x = left[0] + (right[0] - left[0]) * offset;
    const y = left[1] + (right[1] - left[1]) * offset + theme.depth / 2;
    panel(ctx, x, y, theme.id === 'model' ? 78 : 32, 3, 1,
      theme.id === 'robotics' ? theme.mark : theme.frame, theme.wall);
  }
  ctx.restore();
}

export function drawBoard(canvas, state, policy, motion, facing, theme, lastMove) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const t = motion?.progress ?? 1;
  const active = cells[state].type === 'goal'
    && (!motion || t >= 0.74);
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
      beacon(ctx, theme, active, t);
    } else if (policy && type !== 'pit') {
      const offsets = [[8, -32], [57, 0], [-8, 32], [-57, 0]];
      for (const action of policy[index]) policyArrow(ctx, action, offsets[action]);
    }
    ctx.restore();
  });

  const current = cells[state];
  const previous = motion ? cells[motion.from] : current;
  const pace = current.type === 'goal' ? Math.min(1, t / 0.74) : t;
  const travel = motion?.slip ? 1 - (1 - pace) ** 2 : pace * pace * (3 - 2 * pace);
  const x = previous.x + (current.x - previous.x) * travel;
  const y = previous.y + (current.y - previous.y) * travel;
  const planted = !motion || pace >= 1;
  const sliding = motion?.slip && !planted;
  const lab = theme.id === 'model';
  const phase = pace * Math.PI * 2;
  const stride = planted ? 0 : sliding ? Math.sin(phase * 2) * 3 : Math.sin(phase) * 8;
  const lift = planted || sliding ? 0 : lab ? Math.sin(Math.PI * pace) * 25 : Math.abs(Math.sin(phase)) * 6;
  const squash = lab && motion ? Math.max(0, 1 - Math.abs(pace - .87) / .12) : 0;

  if (theme.id === 'sim' && lastMove) {
    telemetry(ctx, lastMove, motion ? travel : 1);
  }
  if (sliding && previous !== current && theme.id !== 'sim') {
    for (const distance of [0.75, 0.55, 0.36, 0.21]) {
      const trailX = previous.x + (x - previous.x) * distance;
      const trailY = previous.y + (y - previous.y) * distance;
      ctx.save();
      ctx.globalAlpha = (1 - t) * (0.25 + distance);
      ctx.fillStyle = theme.id === 'polar' ? '#dcf8ff' : theme.ice[2];
      ctx.beginPath();
      ctx.ellipse(trailX, trailY, 8 + distance * 10, 3, 0, 0, 2 * Math.PI);
      ctx.fill();
      ctx.restore();
    }
  }
  ctx.save();
  ctx.translate(x, y);
  robot(ctx, current.type === 'pit' && planted, {
    lift, stride, facing, theme, squash,
    lean: sliding ? Math.sin(Math.PI * t) * -0.24 : 0,
    saluting: active && theme.id === 'robotics' ? Math.min(1, (t - .74) / .26) : 0,
  });
  ctx.restore();
}

function telemetry(ctx, { from, to, action, actual }, progress) {
  const origin = cells[from];
  const destination = cells[to];
  const [dr, dc] = actions[action];
  const nextX = origin.x + dr * south[0] + dc * east[0];
  const nextY = origin.y + dr * south[1] + dc * east[1];
  ctx.save();
  ctx.lineWidth = 3;
  // Offset the command when both vectors share a direction so both stay readable.
  const overlap = from !== to && action === actual;
  const length = Math.hypot(nextX - origin.x, nextY - origin.y);
  const dx = overlap ? (origin.y - nextY) / length * 9 : 0;
  const dy = overlap ? (nextX - origin.x) / length * 9 : 0;
  trace(ctx, { x: origin.x + dx, y: origin.y + dy }, nextX + dx, nextY + dy, 0.48, '#ffd27b', [5, 4]);
  if (from !== to && progress > 0) {
    trace(ctx, origin, destination.x, destination.y, progress, '#99ffed', []);
  } else if (from === to) {
    ctx.strokeStyle = '#99ffed';
    ctx.beginPath();
    ctx.ellipse(origin.x, origin.y + 13, 30, 11, 0, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.restore();
}

function trace(ctx, origin, x, y, fraction, color, dash) {
  const endX = origin.x + (x - origin.x) * fraction;
  const endY = origin.y + (y - origin.y) * fraction;
  ctx.strokeStyle = color;
  ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(origin.x, origin.y);
  ctx.lineTo(endX, endY);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.save();
  ctx.translate(endX, endY);
  ctx.rotate(Math.atan2(y - origin.y, x - origin.x));
  polygon(ctx, [[0, 0], [-9, -5], [-9, 5]], color);
  ctx.restore();
}
