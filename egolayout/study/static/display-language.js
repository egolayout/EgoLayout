export const CONDITION_NAMES = Object.freeze({
  A: 'Multiview images', B: 'Text description',
  C: 'Structured 3D representation', D: '3D Gaussian Splatting'
});
const SCENE_NAMES = Object.freeze({
  F01: 'Bedroom with a wooden bed', F02: 'Kitchenette',
  F03: 'Living room with a guitar', F04: 'Office storage corner',
  F05: 'Hotel bedroom', F06: 'Kitchen countertop',
  F07: 'Sofa and shelving', F08: 'Green meeting area',
  F09: 'Bedroom with a rug', F10: 'Galley kitchen',
  F11: 'Living room with a television', F12: 'Office with two chairs',
  F13: 'Bedroom with bedside lamps', F14: 'Compact kitchen',
  F15: 'Meeting and lounge area', F16: 'Office with a blackboard',
  R01: 'Practice: bedside area', R02: 'Practice: conference table',
  R03: 'Practice: utility room', R04: 'Practice: storage aisle'
});
export const sceneName = scene => SCENE_NAMES[scene.code] || scene.scene_id || scene.code;
