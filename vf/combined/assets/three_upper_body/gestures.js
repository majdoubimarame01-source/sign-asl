// Poses de départ inspirées de l'alphabet manuel ASL.
// Les angles sont en radians; les trois valeurs d'un doigt vont de la base à la pointe.
// Pour le pouce, flex plie les phalanges et z oriente sa base dans le plan de la paume.
const OPEN = [0, 0, 0];
const CURLED = [0.72, 0.9, 0.62];
const CLOSED = [1.15, 1.2, 0.86];
const TIGHT = [1.32, 1.28, 0.92];
const C_CURVE = [0.48, 0.62, 0.42];
const O_CURVE = [0.72, 0.82, 0.62];
const THUMB_TUCKED = { flex: [0.95, 0.78], z: -0.55 };
const THUMB_ACROSS = { flex: [0.58, 0.52], z: -0.28 };

const fingers = (overrides = {}) => ({
  index: CLOSED,
  middle: CLOSED,
  ring: CLOSED,
  little: CLOSED,
  ...overrides,
});

export const REST_POSE = {
  fingers: fingers({
    index: [0.12, 0.16, 0.12],
    middle: [0.12, 0.16, 0.12],
    ring: [0.18, 0.2, 0.14],
    little: [0.24, 0.22, 0.16],
  }),
  thumb: { flex: [0.12, 0.12], z: 0.9 },
};

export const ASL_LETTER_POSES = {
  // A ferme les quatre doigts et garde le pouce visible contre le côté du poing.
  A: { fingers: fingers(), thumb: { flex: [0.3, 0.46], z: 0.68 }, offsets: { thumb: [0.025, 0.025, 0] } },
  B: { fingers: fingers({ index: OPEN, middle: OPEN, ring: OPEN, little: OPEN }), thumb: THUMB_TUCKED, offsets: { thumb: [0.08, 0.2, -0.018] } },
  // C garde une ouverture large entre le pouce et les doigts, avec une courbe graduelle.
  C: {
    fingers: fingers({
      index: C_CURVE,
      middle: [0.44, 0.58, 0.4],
      ring: [0.39, 0.54, 0.37],
      little: [0.34, 0.5, 0.34],
    }),
    thumb: { flex: [0.28, 0.38], z: 0.18 },
    spread: { index: -0.035, middle: -0.01, ring: 0.025, little: 0.055 },
    offsets: { thumb: [0.005, 0.025, 0.025] },
  },
  D: { fingers: fingers({ index: OPEN }), thumb: { flex: [0.65, 0.68], z: -0.42 }, offsets: { thumb: [0.035, 0.16, 0.015] } },
  E: { fingers: fingers({ index: CURLED, middle: CURLED, ring: CURLED, little: CURLED }), thumb: THUMB_ACROSS, offsets: { thumb: [0.07, 0.15, 0.02] } },
  F: { fingers: fingers({ index: [0.38, 0.9, 0.78], middle: OPEN, ring: OPEN, little: OPEN }), thumb: { flex: [0.32, 0.36], z: -0.48 }, offsets: { thumb: [0.055, 0.19, 0.035] } },
  G: { fingers: fingers({ index: OPEN }), thumb: { flex: [0.08, 0.08], z: 0.9 }, handRotation: [0, -Math.PI / 2, -Math.PI / 2] },
  H: { fingers: fingers({ index: OPEN, middle: OPEN }), thumb: THUMB_TUCKED, handRotation: [0, -Math.PI / 2, -Math.PI / 2] },
  I: { fingers: fingers({ little: OPEN }), thumb: THUMB_TUCKED },
  J: { fingers: fingers({ little: OPEN }), thumb: THUMB_TUCKED, motion: 'J' },
  K: { fingers: fingers({ index: OPEN, middle: OPEN }), thumb: { flex: [0.25, 0.32], z: -0.05 }, spread: { index: 0.12, middle: -0.1 }, offsets: { thumb: [0.06, 0.2, 0.025] } },
  L: { fingers: fingers({ index: OPEN }), thumb: { flex: [0.06, 0.06], z: 0.9 } },
  // M et N se distinguent par la profondeur et le déplacement du pouce dans le poing.
  M: {
    fingers: fingers({ index: TIGHT, middle: TIGHT, ring: TIGHT, little: TIGHT }),
    thumb: { flex: [0.62, 0.72], z: -0.62 },
    offsets: { thumb: [0.075, -0.025, -0.16] },
  },
  N: {
    fingers: fingers({
      index: [1.24, 1.2, 0.86],
      middle: [1.24, 1.2, 0.86],
      ring: [1.16, 1.18, 0.82],
      little: [1.1, 1.16, 0.8],
    }),
    thumb: { flex: [0.52, 0.64], z: -0.38 },
    offsets: { thumb: [0.025, -0.035, -0.13] },
  },
  // O ferme davantage la courbe que C et rapproche le pouce du bout des doigts.
  O: {
    fingers: fingers({
      index: O_CURVE,
      middle: [0.78, 0.88, 0.66],
      ring: [0.82, 0.9, 0.67],
      little: [0.88, 0.94, 0.68],
    }),
    thumb: { flex: [0.48, 0.55], z: 0.32 },
    spread: { index: -0.025, middle: -0.01, ring: 0.015, little: 0.035 },
    offsets: { thumb: [0.025, 0.065, 0.035] },
  },
  // P reprend la forme de K, tournée vers le bas depuis le poignet.
  P: {
    fingers: fingers({ index: OPEN, middle: OPEN }),
    thumb: { flex: [0.38, 0.5], z: -0.28 },
    spread: { index: 0.12, middle: -0.1 },
    offsets: { thumb: [-0.03, 0.02, -0.13] },
    handRotation: [Math.PI, 0, 0],
    handOffset: [0, -0.025, 0.015],
  },
  Q: { fingers: fingers({ index: OPEN }), thumb: { flex: [0.08, 0.08], z: 0.9 }, handRotation: [Math.PI, 0, 0] },
  R: { fingers: fingers({ index: OPEN, middle: OPEN }), thumb: THUMB_TUCKED, spread: { index: -0.32, middle: 0.32 } },
  // S garde le pouce devant les doigts fermés; T le place dans l'espace index-majeur.
  S: {
    fingers: fingers({ index: TIGHT, middle: TIGHT, ring: TIGHT, little: TIGHT }),
    thumb: { flex: [0.42, 0.62], z: -0.72 },
    offsets: { thumb: [0.015, 0.015, 0.085] },
  },
  T: {
    fingers: fingers({ index: TIGHT, middle: TIGHT, ring: TIGHT, little: TIGHT }),
    thumb: { flex: [0.46, 0.58], z: -0.28 },
    spread: { index: 0.08, middle: -0.08 },
    offsets: { thumb: [0.065, 0.11, 0.035] },
  },
  U: { fingers: fingers({ index: OPEN, middle: OPEN }), thumb: THUMB_TUCKED, spread: { index: 0.025, middle: -0.025 } },
  V: { fingers: fingers({ index: OPEN, middle: OPEN }), thumb: THUMB_TUCKED, spread: { index: 0.2, middle: -0.18 } },
  W: { fingers: fingers({ index: OPEN, middle: OPEN, ring: OPEN }), thumb: THUMB_TUCKED, spread: { index: 0.12, middle: 0, ring: -0.12 } },
  X: { fingers: fingers({ index: [0.2, 1.08, 0.68] }), thumb: { flex: [0.85, 0.8], z: -0.6 }, offsets: { thumb: [0.04, 0.18, 0.015] } },
  Y: { fingers: fingers({ little: OPEN }), thumb: { flex: [0.05, 0.05], z: 0.9 } },
  Z: { fingers: fingers({ index: OPEN }), thumb: THUMB_TUCKED, motion: 'Z' },
};
