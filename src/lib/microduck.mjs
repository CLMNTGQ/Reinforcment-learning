// Rows and columns are logical grid coordinates, independent of the camera.
export const terrain = [
  ['start', 'safe', 'ice', 'safe'],
  ['safe', 'pit', 'safe', 'safe'],
  ['safe', 'ice', 'safe', 'ice'],
  ['ice', 'safe', 'pit', 'goal'],
];
export const actions = [[-1, 0], [0, 1], [1, 0], [0, -1]];
export const directions = ['North', 'East', 'South', 'West'];
export const width = terrain.length;
export const episodeLimit = 50;

export function tile(state) {
  return terrain[Math.floor(state / width)][state % width];
}

export function transition(state, action, slip, random = Math.random) {
  const draw = tile(state) === 'ice' && slip > 0 ? random() : 1;
  let actual = action;
  if (draw < slip / 2) actual = (action + 3) % 4;
  else if (draw < slip) actual = (action + 1) % 4;

  const [dr, dc] = actions[actual];
  const row = Math.floor(state / width) + dr;
  const col = state % width + dc;
  const next = row < 0 || row >= width || col < 0 || col >= width
    ? state : row * width + col;
  const reward = Number(tile(next) === 'goal');
  return { next, actual, reward, terminated: reward === 1 || tile(next) === 'pit' };
}

export function greedyActions(values) {
  const best = Math.max(...values);
  return actions.map((_, index) => index).filter(index => values[index] === best);
}

function sample(list, random) {
  return list[Math.floor(random() * list.length)];
}

export function train(slip, episodes = 2000, random = Math.random) {
  const values = Array.from({ length: width ** 2 }, () => actions.map(() => 0));
  for (let episode = 0; episode < episodes; episode += 1) {
    let state = 0;
    const epsilon = Math.max(0.1, 1 - episode / (episodes * 0.8));
    for (let step = 0; step < episodeLimit; step += 1) {
      const choices = random() < epsilon ? [0, 1, 2, 3] : greedyActions(values[state]);
      const action = sample(choices, random);
      const { next, reward, terminated } = transition(state, action, slip, random);
      const target = reward + (terminated ? 0 : 0.95 * Math.max(...values[next]));
      values[state][action] += 0.2 * (target - values[state][action]);
      if (terminated) break;
      state = next;
    }
  }
  return values;
}
