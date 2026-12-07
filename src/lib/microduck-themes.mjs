const tileTypes = { S: 'start', '.': 'safe', I: 'ice', P: 'pit', G: 'goal' };

function scene(id, name, description, rows, edges) {
  return {
    id, name, description, edges,
    terrain: rows.map(row => Array.from(row, code => tileTypes[code])),
  };
}

export const themes = [
  scene('workbench', 'Workshop miniature', 'Violet enamel and amber workshop light',
    ['S.I.', 'IP.I', '.I.P', '..IG'],
    [[197, 405, 1253], [331, 382, 1277], [469, 358, 1305], [611, 330, 1341], [773, 297, 1382]]),
  scene('naval', 'Naval workshop', 'Weathered steel and violet glass at sunset',
    ['S.I.', 'I.PI', '.I.P', '.I.G'],
    [[295, 418, 1256], [397, 377, 1290], [512, 334, 1330], [641, 287, 1380], [801, 230, 1438]]),
  scene('dry-dock', 'Dry dock', 'Rain-slick plates between dock walls',
    ['S.I.', 'I.PI', '.I..', '.PIG'],
    [[246, 366, 1303], [366, 322, 1349], [493, 273, 1399], [640, 210, 1460], [815, 135, 1534]]),
  scene('observatory', 'Ridge observatory', 'Graphite and violet crystal above the clouds',
    ['S.I.', 'IP.I', '..I.', '.IPG'],
    [[292, 408, 1285], [405, 373, 1302], [533, 336, 1337], [673, 302, 1378], [844, 253, 1422]]),
];
