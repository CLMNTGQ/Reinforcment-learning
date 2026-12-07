import { actions, width } from './microduck.mjs';

export const artWidth = 1672;
export const artHeight = 941;
const spriteNames = ['north', 'east', 'south', 'west'];

function loadImage(url) {
  const image = new Image();
  image.src = url;
  return image.decode().then(() => image);
}

export function createArtwork(base) {
  const scenes = new Map();
  const sprites = Promise.all(spriteNames.map(name => loadImage(`${base}/microduck-art/${name}.webp`)));

  return async theme => {
    if (!scenes.has(theme.id)) {
      scenes.set(theme.id, loadImage(`${base}/microduck-art/${theme.id}.webp`));
    }
    const [background, robot] = await Promise.all([scenes.get(theme.id), sprites]);
    return { background, robot };
  };
}

function mix(a, b, t) {
  return a + (b - a) * t;
}

function point(theme, row, column) {
  const index = Math.min(theme.edges.length - 2, Math.floor(row));
  const [y0, left0, right0] = theme.edges[index];
  const [y1, left1, right1] = theme.edges[index + 1];
  const t = row - index;
  return [
    mix(mix(left0, right0, column / width), mix(left1, right1, column / width), t),
    mix(y0, y1, t),
  ];
}

function center(theme, state) {
  return point(theme, Math.floor(state / width) + .5, state % width + .5);
}

function outline(ctx, theme, state, color, pad = .07) {
  const row = Math.floor(state / width);
  const col = state % width;
  const corners = [
    point(theme, row + pad, col + pad), point(theme, row + pad, col + 1 - pad),
    point(theme, row + 1 - pad, col + 1 - pad), point(theme, row + 1 - pad, col + pad),
  ];
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 3;
  ctx.shadowColor = color;
  ctx.shadowBlur = 12;
  ctx.beginPath();
  corners.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
  ctx.closePath();
  ctx.stroke();
  ctx.restore();
}

function arrow(ctx, from, to, color, dash = []) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 5;
  ctx.lineCap = 'round';
  ctx.setLineDash(dash);
  ctx.shadowColor = '#110d1f';
  ctx.shadowBlur = 7;
  ctx.beginPath();
  ctx.moveTo(...from);
  ctx.lineTo(...to);
  ctx.stroke();
  ctx.translate(...to);
  ctx.rotate(Math.atan2(to[1] - from[1], to[0] - from[0]));
  ctx.beginPath();
  ctx.moveTo(2, 0);
  ctx.lineTo(-14, -8);
  ctx.lineTo(-14, 8);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawPolicy(ctx, theme, policy) {
  theme.terrain.flat().forEach((type, state) => {
    if (type === 'goal' || type === 'pit') return;
    const [x, y] = center(theme, state);
    for (const action of policy[state]) {
      const [dr, dc] = actions[action];
      arrow(ctx, [x + dc * 24, y + dr * 22], [x + dc * 55, y + dr * 45], '#fff0f8');
    }
  });
}

function drawTelemetry(ctx, theme, { from, to, action, actual }, travel) {
  const [x, y] = center(theme, from);
  const [endX, endY] = center(theme, to);
  const [dr, dc] = actions[action];
  const offset = from !== to && action === actual ? 12 : 0;
  arrow(ctx, [x + dr * offset, y + dc * offset],
    [x + dc * 90 + dr * offset, y + dr * 65 + dc * offset], '#ffd27b', [10, 8]);
  if (from !== to && travel > 0) {
    arrow(ctx, [x, y], [mix(x, endX, travel), mix(y, endY, travel)], '#99ffed');
  } else if (from === to) {
    ctx.save();
    ctx.strokeStyle = '#99ffed';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.ellipse(x, y, 34, 15, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }
}

function dust(ctx, previous, x, y, t) {
  ctx.save();
  ctx.fillStyle = '#d9b8ff';
  for (const [i, fraction] of [.32, .48, .64, .77, .87].entries()) {
    ctx.globalAlpha = (1 - t) * fraction;
    ctx.beginPath();
    ctx.ellipse(mix(previous[0], x, fraction), mix(previous[1], y, fraction) + i - 2,
      7 + 11 * fraction, 2.5, 0, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

export function drawBoard(canvas, theme, art, { state, policy, motion, facing, lastMove, telemetry }) {
  const ctx = canvas.getContext('2d');
  if (!ctx || !art) return;
  ctx.drawImage(art.background, 0, 0, artWidth, artHeight);
  const type = theme.terrain[Math.floor(state / width)][state % width];
  const t = motion?.progress ?? 1;
  const pace = type === 'goal' ? Math.min(1, t / .75) : t;
  const travel = motion?.slip ? 1 - (1 - pace) ** 2 : pace * pace * (3 - 2 * pace);
  const current = center(theme, state);
  const previous = motion ? center(theme, motion.from) : current;
  const x = mix(previous[0], current[0], travel);
  const y = mix(previous[1], current[1], travel);

  if (type !== 'goal' && type !== 'pit') outline(ctx, theme, state, '#ffdfac');
  if (policy) drawPolicy(ctx, theme, policy);
  if (telemetry && lastMove) drawTelemetry(ctx, theme, lastMove, travel);
  if (motion?.slip && t < 1) dust(ctx, previous, x, y, t);
  if (type === 'goal' && pace >= 1) {
    outline(ctx, theme, state, '#ffe29c', .16);
    ctx.save();
    ctx.globalCompositeOperation = 'screen';
    const glow = ctx.createRadialGradient(x, y, 4, x, y, 115);
    glow.addColorStop(0, '#ffbd4da0');
    glow.addColorStop(1, '#ff943000');
    ctx.fillStyle = glow;
    ctx.fillRect(x - 115, y - 115, 230, 230);
    ctx.restore();
  }

  const scale = mix(.87, 1.16, y / artHeight);
  const stride = motion && !motion.slip && pace < 1 ? Math.sin(pace * Math.PI * 4) : 0;
  const lift = type === 'goal' && pace === 1 ? Math.sin((t - .75) * Math.PI * 4) * 24 : Math.abs(stride) * 9;
  const falling = type === 'pit' ? Math.max(0, (t - .74) / .26) : 0;
  const image = art.robot[facing];
  const height = 201 * scale;
  const spriteWidth = height * image.width / image.height;

  ctx.save();
  ctx.fillStyle = '#10081379';
  ctx.beginPath();
  ctx.ellipse(x, y + 3, 43 * scale, 14 * scale, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.translate(x, y - lift + falling * 53);
  ctx.rotate(motion?.slip ? Math.sin(t * Math.PI) * -.23 : stride * .045);
  ctx.globalAlpha = 1 - falling * .85;
  ctx.scale(1 - falling * .49, 1 - falling * .49);
  ctx.drawImage(image, -spriteWidth / 2, -height, spriteWidth, height);
  ctx.restore();
}
