import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { ASL_LETTER_POSES, REST_POSE } from './gestures.js';

// Éléments d'interface utilisés pour le rendu et les messages d'erreur.
const canvas = document.querySelector('#avatar-canvas');
const stage = document.querySelector('#stage');
const loading = document.querySelector('#loading');
const errorPanel = document.querySelector('#stage-error');
const errorDetail = document.querySelector('#error-detail');
const messageInput = document.querySelector('#message');
const currentLetter = document.querySelector('#current-letter');
const statusText = document.querySelector('#status-text');
const progressText = document.querySelector('#progress');
const letterBadge = document.querySelector('#letter-badge');
const stageLabel = document.querySelector('#stage-label');
const letterGrid = document.querySelector('#letter-grid');
const playButton = document.querySelector('#play');
const speedInput = document.querySelector('#speed');
const speedValue = document.querySelector('#speed-value');
const webcamBridgeStatus = document.querySelector('#webcam-bridge-status');
const knownSignCard = document.querySelector('#known-sign-card');
const knownSignWord = document.querySelector('#known-sign-word');
const knownSignStatus = document.querySelector('#known-sign-status');
const voiceToggle = document.querySelector('#voice-toggle');
const voiceButtonLabel = document.querySelector('#voice-button-label');
const voiceStatus = document.querySelector('#voice-status');
const VOICE_SAMPLE_RATE = 16000;
let renderer;
let scene;
let camera;
let controls;
let torso;
let signingHand;
let restingHand;
let headRig;
let playbackGeneration = 0;
let voiceIsListening = false;
let voiceBaseText = '';
let voiceCommittedText = '';
let voiceInterimText = '';
let voiceNoResultTimer = null;
let voiceSocket = null;
let voiceMediaStream = null;
let voiceAudioContext = null;
let voiceAudioSource = null;
let voiceAudioProcessor = null;
let voiceMuteNode = null;
let voiceStopTimer = null;
let voiceSessionId = 0;
let predictionCursor = null;
let pendingPredictedWords = [];
let predictedWordPlaybackActive = false;
let knownSignMotions = new Map();
const knownSignMotionCache = new Map();
let knownSignLoadPromise = Promise.resolve();
const REST_ARM_X = { shoulder: 0.52, elbow: 0.74, wrist: 0.68 };
const DYNAMIC_HAND_SPREAD = 0.22;
const DYNAMIC_DEPTH_SCALE = 0.35;
const HAND_WRIST_BLEND = 0.75;

// Générer une microtexture discrète pour casser l'aspect plastique des surfaces lisses.
function createSkinTextures() {
  const size = 256;
  let seed = 0x51a51;
  const random = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0x100000000;
  };
  const makeCanvas = () => {
    const canvasTexture = document.createElement('canvas');
    canvasTexture.width = size;
    canvasTexture.height = size;
    return canvasTexture;
  };
  const configureTexture = (canvasTexture, colorSpace) => {
    const texture = new THREE.CanvasTexture(canvasTexture);
    texture.wrapS = THREE.RepeatWrapping;
    texture.wrapT = THREE.RepeatWrapping;
    texture.colorSpace = colorSpace;
    texture.anisotropy = 4;
    return texture;
  };

  const colorCanvas = makeCanvas();
  const colorContext = colorCanvas.getContext('2d');
  const colorData = colorContext.createImageData(size, size);
  for (let index = 0; index < colorData.data.length; index += 4) {
    const variation = (random() - 0.5) * 8;
    colorData.data[index] = 250 + variation;
    colorData.data[index + 1] = 247 + variation * 0.8;
    colorData.data[index + 2] = 243 + variation * 0.7;
    colorData.data[index + 3] = 255;
  }
  colorContext.putImageData(colorData, 0, 0);

  const bumpCanvas = makeCanvas();
  const bumpContext = bumpCanvas.getContext('2d');
  const bumpData = bumpContext.createImageData(size, size);
  const roughnessCanvas = makeCanvas();
  const roughnessContext = roughnessCanvas.getContext('2d');
  const roughnessData = roughnessContext.createImageData(size, size);
  for (let index = 0; index < bumpData.data.length; index += 4) {
    let height = 128 + (random() - 0.5) * 5;
    if (random() < 0.0025) height -= 12;
    bumpData.data[index] = height;
    bumpData.data[index + 1] = height;
    bumpData.data[index + 2] = height;
    bumpData.data[index + 3] = 255;

    const roughness = 236 + (random() - 0.5) * 16;
    roughnessData.data[index] = roughness;
    roughnessData.data[index + 1] = roughness;
    roughnessData.data[index + 2] = roughness;
    roughnessData.data[index + 3] = 255;
  }
  bumpContext.putImageData(bumpData, 0, 0);
  roughnessContext.putImageData(roughnessData, 0, 0);

  return {
    color: configureTexture(colorCanvas, THREE.SRGBColorSpace),
    bump: configureTexture(bumpCanvas, THREE.NoColorSpace),
    roughness: configureTexture(roughnessCanvas, THREE.NoColorSpace),
  };
}

const skinTextures = createSkinTextures();

// Couleurs sobres pour distinguer le visage, le vêtement et les mains.
const palette = {
  skin: new THREE.MeshPhysicalMaterial({
    color: '#c99472', roughness: 0.7, clearcoat: 0.025, clearcoatRoughness: 0.9,
    sheen: 0.12, sheenRoughness: 0.82, map: skinTextures.color,
    bumpMap: skinTextures.bump, bumpScale: 0.0022, roughnessMap: skinTextures.roughness,
  }),
  skinLight: new THREE.MeshPhysicalMaterial({
    color: '#d9a884', roughness: 0.66, clearcoat: 0.025, clearcoatRoughness: 0.9,
    sheen: 0.12, sheenRoughness: 0.82, map: skinTextures.color,
    bumpMap: skinTextures.bump, bumpScale: 0.0022, roughnessMap: skinTextures.roughness,
  }),
  shirt: new THREE.MeshStandardMaterial({ color: '#39a98e', roughness: 0.72 }),
  shirtLight: new THREE.MeshStandardMaterial({ color: '#49ba9d', roughness: 0.76 }),
  hair: new THREE.MeshStandardMaterial({ color: '#253345', roughness: 0.88 }),
  hairHighlight: new THREE.MeshStandardMaterial({ color: '#34465b', roughness: 0.92 }),
  brow: new THREE.MeshStandardMaterial({ color: '#44352f', roughness: 0.9 }),
  sclera: new THREE.MeshPhysicalMaterial({ color: '#f2e5dc', roughness: 0.34, clearcoat: 0.12 }),
  iris: new THREE.MeshPhysicalMaterial({ color: '#76513b', roughness: 0.28, clearcoat: 0.35 }),
  eye: new THREE.MeshPhysicalMaterial({ color: '#17151a', roughness: 0.2, clearcoat: 0.45 }),
  eyeLight: new THREE.MeshBasicMaterial({ color: '#fff8ed' }),
  cheek: new THREE.MeshStandardMaterial({ color: '#b97d70', roughness: 0.95, transparent: true, opacity: 0.12, depthWrite: false }),
  lip: new THREE.MeshStandardMaterial({ color: '#986454', roughness: 0.78 }),
  seam: new THREE.MeshStandardMaterial({ color: '#278c76', roughness: 0.94, transparent: true, opacity: 0.7 }),
  crease: new THREE.MeshStandardMaterial({ color: '#9c6652', roughness: 1, transparent: true, opacity: 0.22 }),
  tendon: new THREE.MeshStandardMaterial({ color: '#a87560', roughness: 1, transparent: true, opacity: 0.16, depthWrite: false }),
  nail: new THREE.MeshPhysicalMaterial({ color: '#e8c6b5', roughness: 0.48, clearcoat: 0.12 }),
};
const FINGER_STAGGER = { middle: 0, index: 0.015, ring: 0.025, little: 0.04, thumb: 0.055 };
const PALM_PROFILE = [
  [0.015, 0.065, 0.048, 0.008],
  [0.05, 0.09, 0.058, 0.008],
  [0.12, 0.125, 0.068, 0.008],
  [0.2, 0.15, 0.075, 0.008],
  [0.275, 0.158, 0.071, 0.008],
  [0.34, 0.145, 0.061, 0.008],
  [0.385, 0.12, 0.047, 0.008],
];
// Sections du buste, du tour de taille vers les épaules : largeur, profondeur,
// puis légère projection du thorax. Elles évitent l'effet « ballon » de l'ellipsoïde.
const TORSO_PROFILE = [
  [0.12, 0.34, 0.205, 0.0],
  [0.22, 0.39, 0.225, 0.0],
  [0.44, 0.43, 0.235, 0.0],
  [0.68, 0.46, 0.245, 0.006],
  [0.88, 0.405, 0.225, 0.012],
  [1.08, 0.435, 0.245, 0.018],
  [1.26, 0.505, 0.265, 0.015],
  [1.40, 0.565, 0.245, 0.006],
  [1.50, 0.485, 0.205, 0.0],
  [1.57, 0.245, 0.155, 0.0],
];

function catmullRomValue(p0, p1, p2, p3, t) {
  const t2 = t * t;
  const t3 = t2 * t;
  return 0.5 * (
    2 * p1
    + (-p0 + p2) * t
    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
  );
}

// Lire la largeur, l'épaisseur et la profondeur de la paume à une hauteur donnée.
function samplePalmProfile(y) {
  let section = 0;
  while (section < PALM_PROFILE.length - 2 && y > PALM_PROFILE[section + 1][0]) section += 1;
  const start = PALM_PROFILE[section];
  const end = PALM_PROFILE[section + 1];
  const amount = THREE.MathUtils.clamp((y - start[0]) / (end[0] - start[0]), 0, 1);
  const before = PALM_PROFILE[Math.max(0, section - 1)];
  const after = PALM_PROFILE[Math.min(PALM_PROFILE.length - 1, section + 2)];
  return {
    width: catmullRomValue(before[1], start[1], end[1], after[1], amount),
    depth: catmullRomValue(before[2], start[2], end[2], after[2], amount),
    centerZ: catmullRomValue(before[3], start[3], end[3], after[3], amount),
  };
}

// Interpoler une section anatomique lissée du buste à une hauteur donnée.
function sampleTorsoProfile(y) {
  let section = 0;
  while (section < TORSO_PROFILE.length - 2 && y > TORSO_PROFILE[section + 1][0]) section += 1;
  const start = TORSO_PROFILE[section];
  const end = TORSO_PROFILE[section + 1];
  const amount = THREE.MathUtils.clamp((y - start[0]) / (end[0] - start[0]), 0, 1);
  const before = TORSO_PROFILE[Math.max(0, section - 1)];
  const after = TORSO_PROFILE[Math.min(TORSO_PROFILE.length - 1, section + 2)];
  return {
    y: catmullRomValue(before[0], start[0], end[0], after[0], amount),
    width: Math.max(0.001, catmullRomValue(before[1], start[1], end[1], after[1], amount)),
    depth: Math.max(0.001, catmullRomValue(before[2], start[2], end[2], after[2], amount)),
    centerZ: catmullRomValue(before[3], start[3], end[3], after[3], amount),
  };
}

// Créer un buste effilé avec une taille marquée, une cage thoracique et des épaules.
function createTorsoGeometry() {
  const radialSegments = 56;
  const stepsPerSection = 8;
  const ringCount = (TORSO_PROFILE.length - 1) * stepsPerSection + 1;
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let ring = 0; ring < ringCount; ring += 1) {
    const profilePosition = ring / stepsPerSection;
    const section = Math.min(TORSO_PROFILE.length - 2, Math.floor(profilePosition));
    const amount = profilePosition - section;
    const before = TORSO_PROFILE[Math.max(0, section - 1)];
    const start = TORSO_PROFILE[section];
    const end = TORSO_PROFILE[section + 1];
    const after = TORSO_PROFILE[Math.min(TORSO_PROFILE.length - 1, section + 2)];
    const y = catmullRomValue(before[0], start[0], end[0], after[0], amount);
    const width = Math.max(0.001, catmullRomValue(before[1], start[1], end[1], after[1], amount));
    const depth = Math.max(0.001, catmullRomValue(before[2], start[2], end[2], after[2], amount));
    const centerZ = catmullRomValue(before[3], start[3], end[3], after[3], amount);
    for (let segment = 0; segment < radialSegments; segment += 1) {
      const angle = segment / radialSegments * Math.PI * 2;
      positions.push(width * Math.cos(angle), y, centerZ + depth * Math.sin(angle));
      uvs.push(segment / radialSegments, (y - TORSO_PROFILE[0][0]) / (TORSO_PROFILE.at(-1)[0] - TORSO_PROFILE[0][0]));
    }
  }

  for (let ring = 0; ring < ringCount - 1; ring += 1) {
    for (let segment = 0; segment < radialSegments; segment += 1) {
      const next = (segment + 1) % radialSegments;
      const lower = ring * radialSegments;
      const upper = (ring + 1) * radialSegments;
      indices.push(lower + segment, upper + segment, lower + next);
      indices.push(lower + next, upper + segment, upper + next);
    }
  }

  const bottomCenter = positions.length / 3;
  positions.push(0, TORSO_PROFILE[0][0], TORSO_PROFILE[0][3]);
  uvs.push(0.5, 0);
  const topCenter = positions.length / 3;
  positions.push(0, TORSO_PROFILE.at(-1)[0], TORSO_PROFILE.at(-1)[3]);
  uvs.push(0.5, 1);
  for (let segment = 0; segment < radialSegments; segment += 1) {
    const next = (segment + 1) % radialSegments;
    indices.push(bottomCenter, segment, next);
    const topRing = (ringCount - 1) * radialSegments;
    indices.push(topCenter, topRing + next, topRing + segment);
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return geometry;
}

// Créer une paume en volume avec des sections elliptiques lissées de l'avant-bras aux doigts.
function createPalmGeometry() {
  const radialSegments = 48;
  const stepsPerSection = 10;
  const ringCount = (PALM_PROFILE.length - 1) * stepsPerSection + 1;
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let ring = 0; ring < ringCount; ring += 1) {
    const y = THREE.MathUtils.lerp(
      PALM_PROFILE[0][0],
      PALM_PROFILE.at(-1)[0],
      ring / (ringCount - 1),
    );
    const { width, depth, centerZ } = samplePalmProfile(y);
    for (let segment = 0; segment < radialSegments; segment += 1) {
      const angle = segment / radialSegments * Math.PI * 2;
      positions.push(
        width * Math.cos(angle),
        y,
        centerZ + depth * Math.sin(angle),
      );
      uvs.push(segment / radialSegments, (y - PALM_PROFILE[0][0]) / (PALM_PROFILE.at(-1)[0] - PALM_PROFILE[0][0]));
    }
  }

  for (let ring = 0; ring < ringCount - 1; ring += 1) {
    for (let segment = 0; segment < radialSegments; segment += 1) {
      const next = (segment + 1) % radialSegments;
      const lower = ring * radialSegments;
      const upper = (ring + 1) * radialSegments;
      const a = lower + segment;
      const b = lower + next;
      const c = upper + segment;
      const d = upper + next;
      indices.push(a, c, b, b, c, d);
    }
  }

  const bottomCenter = positions.length / 3;
  positions.push(0, PALM_PROFILE[0][0], PALM_PROFILE[0][3]);
  uvs.push(0.5, 0);
  const topCenter = positions.length / 3;
  positions.push(0, PALM_PROFILE.at(-1)[0], PALM_PROFILE.at(-1)[3]);
  uvs.push(0.5, 1);
  for (let segment = 0; segment < radialSegments; segment += 1) {
    const next = (segment + 1) % radialSegments;
    indices.push(bottomCenter, next, segment);
    const topRing = (ringCount - 1) * radialSegments;
    indices.push(topCenter, topRing + segment, topRing + next);
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return geometry;
}

// Façonner une phalange légèrement effilée au lieu d'empiler des capsules cylindriques.
function createPhalanxGeometry(length, radius) {
  const radialSegments = 32;
  const profile = [
    [0, 0.58], [0.08, 0.82], [0.2, 0.96], [0.38, 1],
    [0.56, 0.97], [0.7, 0.9], [0.84, 0.8], [0.94, 0.65], [1, 0.34],
  ];
  const profileSteps = 20;
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let ring = 0; ring <= profileSteps; ring += 1) {
    const along = ring / profileSteps;
    const profilePosition = along * (profile.length - 1);
    const profileIndex = Math.min(profile.length - 2, Math.floor(profilePosition));
    const profileAmount = profilePosition - profileIndex;
    const before = profile[Math.max(0, profileIndex - 1)][1];
    const start = profile[profileIndex][1];
    const end = profile[profileIndex + 1][1];
    const after = profile[Math.min(profile.length - 1, profileIndex + 2)][1];
    const radiusScale = catmullRomValue(before, start, end, after, profileAmount);
    for (let segment = 0; segment < radialSegments; segment += 1) {
      const angle = segment / radialSegments * Math.PI * 2;
      positions.push(
        Math.cos(angle) * radius * radiusScale,
        length * along,
        Math.sin(angle) * radius * radiusScale * 0.82,
      );
      uvs.push(segment / radialSegments, along);
    }
  }

  for (let ring = 0; ring < profileSteps; ring += 1) {
    for (let segment = 0; segment < radialSegments; segment += 1) {
      const next = (segment + 1) % radialSegments;
      const lower = ring * radialSegments;
      const upper = (ring + 1) * radialSegments;
      indices.push(lower + segment, upper + segment, lower + next);
      indices.push(lower + next, upper + segment, upper + next);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  geometry.computeBoundingSphere();
  return geometry;
}

// Donner aux bras une forme qui s'affine progressivement du coude vers le poignet.
function createTaperedLimbGeometry(length, startRadius, endRadius) {
  const radialSegments = 28;
  const profile = [
    [0, 0.58], [0.055, 0.88], [0.17, 1], [0.4, 0.98],
    [0.65, 0.92], [0.84, 0.84], [0.95, 0.68], [1, 0.42],
  ];
  const positions = [];
  const uvs = [];
  const indices = [];

  for (const [along, radiusScale] of profile) {
    const radius = THREE.MathUtils.lerp(startRadius, endRadius, along) * radiusScale;
    for (let segment = 0; segment < radialSegments; segment += 1) {
      const angle = segment / radialSegments * Math.PI * 2;
      positions.push(
        Math.cos(angle) * radius,
        (along - 0.5) * length,
        Math.sin(angle) * radius * 0.92,
      );
      uvs.push(segment / radialSegments, along);
    }
  }

  for (let ring = 0; ring < profile.length - 1; ring += 1) {
    for (let segment = 0; segment < radialSegments; segment += 1) {
      const next = (segment + 1) % radialSegments;
      const lower = ring * radialSegments;
      const upper = (ring + 1) * radialSegments;
      indices.push(lower + segment, upper + segment, lower + next);
      indices.push(lower + next, upper + segment, upper + next);
    }
  }

  const bottomCenter = positions.length / 3;
  positions.push(0, -length / 2, 0);
  uvs.push(0.5, 0);
  const topCenter = positions.length / 3;
  positions.push(0, length / 2, 0);
  uvs.push(0.5, 1);
  for (let segment = 0; segment < radialSegments; segment += 1) {
    const next = (segment + 1) % radialSegments;
    indices.push(bottomCenter, next, segment);
    const topRing = (profile.length - 1) * radialSegments;
    indices.push(topCenter, topRing + segment, topRing + next);
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  geometry.computeBoundingSphere();
  return geometry;
}

// Créer une forme arrondie réutilisable sans modèle externe.
function addEllipsoid(parent, material, position, scale) {
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 28, 20), material);
  mesh.position.set(...position);
  mesh.scale.set(...scale);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

// Placer une capsule entre deux points pour former un bras ou un doigt.
function addCapsuleBetween(parent, start, end, radius, material, endRadius = radius) {
  const from = new THREE.Vector3(...start);
  const to = new THREE.Vector3(...end);
  const direction = new THREE.Vector3().subVectors(to, from);
  const length = direction.length();
  const mesh = new THREE.Mesh(createTaperedLimbGeometry(length, radius, endRadius), material);
  mesh.position.copy(from).add(to).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction.normalize());
  mesh.userData.segmentLength = length;
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

// Recalculer l'avant-bras quand le poignet trace J ou Z.
function moveCapsuleBetween(mesh, start, end) {
  const from = new THREE.Vector3(...start);
  const to = new THREE.Vector3(...end);
  const direction = new THREE.Vector3().subVectors(to, from);
  const length = direction.length();
  mesh.position.copy(from).add(to).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction.normalize());
  mesh.scale.y = length / mesh.userData.segmentLength;
}

// Garder des longueurs de bras plausibles quand le poignet bouge pour Z.
function solveElbowPosition(handData, wrist) {
  const shoulder = new THREE.Vector3(...handData.shoulder);
  const wristPoint = new THREE.Vector3(...wrist);
  const direction = wristPoint.clone().sub(shoulder);
  const distance = direction.length();
  direction.normalize();

  const upperLength = handData.upperArmLength;
  const forearmLength = handData.forearmLength;
  const reach = THREE.MathUtils.clamp(
    distance,
    Math.abs(upperLength - forearmLength) + 0.001,
    upperLength + forearmLength - 0.001,
  );
  const alongArm = (upperLength ** 2 - forearmLength ** 2 + reach ** 2) / (2 * reach);
  const bend = handData.bendDirection.clone()
    .addScaledVector(direction, -handData.bendDirection.dot(direction));
  if (bend.lengthSq() < 1e-6) bend.set(0, 0, 1).cross(direction);
  bend.normalize();
  const height = Math.sqrt(Math.max(0, upperLength ** 2 - alongArm ** 2));
  return shoulder.addScaledVector(direction, alongArm).addScaledVector(bend, height);
}

// Garder le poignet à l'intérieur de l'espace atteignable par le bras du modèle.
function clampWristToArmReach(handData, wrist) {
  const shoulder = new THREE.Vector3(...handData.shoulder);
  const offset = wrist.clone().sub(shoulder);
  const distance = offset.length();
  const minimum = Math.abs(handData.upperArmLength - handData.forearmLength) + 0.01;
  const maximum = handData.upperArmLength + handData.forearmLength - 0.02;
  if (distance < 1e-8) return shoulder.add(new THREE.Vector3(0, minimum, 0));
  const reachableDistance = THREE.MathUtils.clamp(distance, minimum, maximum);
  return shoulder.add(offset.multiplyScalar(reachableDistance / distance));
}

// Tracer un pli discret sur la paume, côté caméra.
function addPalmCrease(hand, side, points) {
  const curve = new THREE.CatmullRomCurve3(
    points.map(([x, y]) => {
      const profile = samplePalmProfile(y);
      const sideDepth = Math.sqrt(Math.max(0.08, 1 - (x / profile.width) ** 2));
      return new THREE.Vector3(side * x, y, profile.centerZ + profile.depth * sideDepth + 0.0015);
    }),
  );
  const crease = new THREE.Mesh(new THREE.TubeGeometry(curve, 20, 0.0024, 5, false), palette.crease);
  crease.renderOrder = 2;
  hand.add(crease);
}

// Dessiner les tendons du dos de la main sur sa surface, avec un contraste discret.
function addDorsalTendon(hand, points) {
  const curve = new THREE.CatmullRomCurve3(
    points.map(([x, y]) => {
      const profile = samplePalmProfile(y);
      const sideDepth = Math.sqrt(Math.max(0.08, 1 - (x / profile.width) ** 2));
      return new THREE.Vector3(x, y, profile.centerZ - profile.depth * sideDepth - 0.0015);
    }),
  );
  const tendon = new THREE.Mesh(new THREE.TubeGeometry(curve, 16, 0.0022, 5, false), palette.tendon);
  tendon.renderOrder = 2;
  hand.add(tendon);
}

// Tracer une courbe fine pour les sourcils et les traits discrets du visage.
function addCurve(parent, points, radius, material) {
  const curve = new THREE.CatmullRomCurve3(points.map(point => new THREE.Vector3(...point)));
  const mesh = new THREE.Mesh(new THREE.TubeGeometry(curve, 20, radius, 6, false), material);
  mesh.castShadow = false;
  mesh.renderOrder = 2;
  parent.add(mesh);
  return mesh;
}

// Ajouter un pli fin qui suit la surface arrondie d'une articulation.
function addFingerCrease(joint, radius) {
  const curve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(-radius * 0.72, 0, radius * 0.64),
    new THREE.Vector3(0, -radius * 0.08, radius * 0.91),
    new THREE.Vector3(radius * 0.72, 0, radius * 0.64),
  ]);
  const crease = new THREE.Mesh(new THREE.TubeGeometry(curve, 10, 0.0012, 5, false), palette.crease);
  crease.renderOrder = 2;
  joint.add(crease);
}

// Construire un doigt effilé avec trois phalanges, des articulations et un ongle.
function addFinger(hand, {
  name, x, baseY, length, spread = 0, radius = 0.034, side = 1,
  segmentRatios = [0.39, 0.34, 0.27],
}) {
  const root = new THREE.Group();
  root.name = `${name}_base`;
  root.position.set(side * x, baseY, 0.018);
  root.rotation.z = side * spread;
  root.userData.baseRotationZ = side * spread;
  root.userData.handSide = side;
  root.userData.jointIndex = 0;
  root.userData.basePosition = root.position.clone();
  hand.add(root);

  const joints = [root];
  const segmentLengths = segmentRatios.map(ratio => length * ratio);
  let pivot = root;

  segmentLengths.forEach((segmentLength, index) => {
    const segmentRadius = radius * [1, 0.92, 0.76][index];
    const segment = new THREE.Mesh(createPhalanxGeometry(segmentLength, segmentRadius), palette.skin);
    segment.castShadow = true;
    segment.receiveShadow = true;
    pivot.add(segment);

    if (index < segmentLengths.length - 1) {
      const next = new THREE.Group();
      next.name = `${name}_joint_${index + 1}`;
      next.position.y = segmentLength;
      next.userData.handSide = side;
      next.userData.jointIndex = index + 1;
      pivot.add(next);
      addEllipsoid(next, palette.skin, [0, 0, 0], [segmentRadius * 0.9, segmentRadius * 0.96, segmentRadius * 0.86]);
      addFingerCrease(next, segmentRadius);
      joints.push(next);
      pivot = next;
    } else {
      // Le bout arrondi masque l'arête plate du dernier segment.
      addEllipsoid(pivot, palette.skin, [0, segmentLength, 0], [segmentRadius * 0.82, segmentRadius * 0.9, segmentRadius * 0.8]);
      // Un coussinet discret donne du volume à la pulpe sans la séparer de la peau.
      addEllipsoid(
        pivot,
        palette.skin,
        [0, segmentLength * 0.69, segmentRadius * 0.63],
        [segmentRadius * 0.48, segmentLength * 0.14, segmentRadius * 0.16],
      );

      // L'ongle se trouve au dos du doigt; il apparaît en tournant la main.
      const nail = new THREE.Mesh(new THREE.SphereGeometry(1, 12, 8), palette.nail);
      nail.position.set(0, segmentLength * 0.68, -segmentRadius * 0.78);
      nail.scale.set(segmentRadius * 0.46, segmentLength * 0.16, segmentRadius * 0.1);
      pivot.add(nail);
    }
  });

  return joints;
}

// Construire une paume et les articulations de ses doigts.
function createHand(side) {
  const hand = new THREE.Group();
  hand.name = side < 0 ? 'main_gauche' : 'main_droite';
  hand.scale.setScalar(1.12);
  hand.userData.side = side;

  // La paume est une surface organique en volume, plus large aux métacarpiens qu'au poignet.
  const palm = new THREE.Mesh(createPalmGeometry(), palette.skin);
  palm.castShadow = true;
  palm.receiveShadow = true;
  hand.add(palm);

  // Relief charnu du pouce, intégré dans le volume de la paume.
  const thumbSide = -side;
  addEllipsoid(hand, palette.skin, [thumbSide * 0.085, 0.15, 0.025], [0.068, 0.125, 0.052]);
  addPalmCrease(hand, side, [[-0.12, 0.13], [-0.055, 0.09], [0.025, 0.085], [0.105, 0.12]]);
  addPalmCrease(hand, side, [[-0.12, 0.25], [-0.055, 0.22], [0.035, 0.22], [0.12, 0.25]]);
  for (const x of [-0.095, -0.032, 0.032, 0.095]) {
    addDorsalTendon(hand, [[side * x * 0.45, 0.11], [side * x * 0.7, 0.22], [side * x, 0.325]]);
  }

  const fingerJoints = {};
  const fingers = [
    { name: 'index', x: -0.115, baseY: 0.355, length: 0.29, spread: 0.055, radius: 0.029 },
    { name: 'middle', x: -0.04, baseY: 0.38, length: 0.34, spread: 0.02, radius: 0.031 },
    { name: 'ring', x: 0.04, baseY: 0.38, length: 0.315, spread: -0.02, radius: 0.03 },
    { name: 'little', x: 0.115, baseY: 0.35, length: 0.255, spread: -0.09, radius: 0.026 },
  ];

  for (const finger of fingers) {
    // Les articulations au sommet de la paume lient visuellement les doigts.
    addEllipsoid(
      hand,
      palette.skin,
      [side * finger.x, finger.baseY + 0.012, 0.018],
      [finger.radius * 1.12, finger.radius * 1.2, finger.radius * 0.92],
    );
    fingerJoints[finger.name] = addFinger(hand, { ...finger, side });
  }

  // Le pouce a deux articulations et part du côté intérieur de la paume.
  fingerJoints.thumb = addFinger(hand, {
    name: 'thumb',
    x: 0.135,
    baseY: 0.105,
    length: 0.29,
    spread: -0.9,
    radius: 0.04,
    side: thumbSide,
    segmentRatios: [0.56, 0.44],
  });

  return { group: hand, fingerJoints, side, basePosition: null, forearm: null, elbow: null };
}

// Fabriquer le buste et placer les paumes devant le torse, face caméra.
function createUpperBody() {
  const avatar = new THREE.Group();
  avatar.name = 'avatar_haut_du_corps';

  torso = new THREE.Mesh(createTorsoGeometry(), palette.shirt);
  torso.name = 'buste_anatomique';
  torso.castShadow = true;
  torso.receiveShadow = true;
  avatar.add(torso);

  // Le cou se prolonge sous la mâchoire et s'élargit doucement vers les épaules.
  addCapsuleBetween(avatar, [0, 1.48, 0.0], [0, 1.91, 0.0], 0.145, palette.skin, 0.125);

  // Regrouper la tête autour de son pivot pour lui donner une animation de repos naturelle.
  const head = new THREE.Group();
  head.name = 'tete_animee';
  head.position.set(0, 2.04, 0.02);
  head.scale.set(0.85, 0.94, 0.94);
  avatar.add(head);
  const toHeadSpace = ([x, y, z]) => [x, y - 2.04, z - 0.02];
  const addHeadEllipsoid = (material, position, scale) => (
    addEllipsoid(head, material, toHeadSpace(position), scale)
  );
  const addHeadCurve = (points, radius, material) => (
    addCurve(head, points.map(toHeadSpace), radius, material)
  );
  const addHairStrand = points => addCurve(
    head,
    points.map(([x, y]) => {
      const radial = 1 - (x / 0.335) ** 2 - ((y - 2.22) / 0.25) ** 2;
      const z = -0.08 + 0.3 * Math.sqrt(Math.max(0.04, radial)) + 0.0015;
      return toHeadSpace([x, y, z]);
    }),
    0.0022,
    palette.hairHighlight,
  );

  // Visage, cuir chevelu, oreilles et petites mèches suivent tous le même pivot.
  addHeadEllipsoid(palette.skinLight, [0, 2.04, 0.02], [0.31, 0.39, 0.28]);
  addHeadEllipsoid(palette.hair, [0, 2.22, -0.08], [0.335, 0.25, 0.3]);
  addHeadEllipsoid(palette.hair, [-0.27, 2.02, -0.12], [0.075, 0.31, 0.11]);
  addHeadEllipsoid(palette.hair, [0.27, 2.02, -0.12], [0.075, 0.31, 0.11]);
  addHairStrand([[-0.22, 2.12], [-0.15, 2.2], [-0.08, 2.29], [-0.025, 2.38]]);
  addHairStrand([[-0.18, 2.1], [-0.11, 2.18], [-0.04, 2.27], [0.005, 2.36]]);
  addHairStrand([[0.22, 2.12], [0.15, 2.2], [0.08, 2.29], [0.025, 2.38]]);
  addHairStrand([[0.18, 2.1], [0.11, 2.18], [0.04, 2.27], [-0.005, 2.36]]);

  const eyeGroups = [];
  for (const side of [-1, 1]) {
    addHeadEllipsoid(palette.skin, [side * 0.3, 2.02, 0.015], [0.052, 0.09, 0.062]);
    addHeadEllipsoid(palette.crease, [side * 0.326, 2.02, 0.047], [0.016, 0.045, 0.027]);
    addHeadEllipsoid(palette.cheek, [side * 0.17, 1.97, 0.235], [0.055, 0.025, 0.012]);

    const eyeGroup = new THREE.Group();
    eyeGroup.name = side < 0 ? 'oeil_gauche' : 'oeil_droit';
    eyeGroup.position.set(...toHeadSpace([side * 0.105, 2.07, 0.266]));
    head.add(eyeGroup);
    eyeGroups.push(eyeGroup);
    addEllipsoid(eyeGroup, palette.sclera, [0, 0, 0], [0.043, 0.031, 0.022]);
    addEllipsoid(eyeGroup, palette.iris, [0, 0, 0.02], [0.019, 0.022, 0.009]);
    addEllipsoid(eyeGroup, palette.eye, [0, 0, 0.027], [0.009, 0.014, 0.005]);
    addEllipsoid(eyeGroup, palette.eyeLight, [-0.006, 0.008, 0.032], [0.004, 0.005, 0.002]);
    addCurve(eyeGroup, [
      [-0.043, 0, 0.006], [-0.03, 0.027, 0.012], [0, 0.032, 0.014], [0.03, 0.027, 0.012], [0.043, 0, 0.006],
    ], 0.0022, palette.skinLight);
    addCurve(eyeGroup, [
      [-0.04, 0, 0.006], [-0.02, -0.023, 0.012], [0, -0.027, 0.014], [0.02, -0.023, 0.012], [0.04, 0, 0.006],
    ], 0.0015, palette.skin);
    addHeadCurve([
      [side * 0.16, 2.13, 0.235], [side * 0.11, 2.145, 0.255], [side * 0.055, 2.13, 0.263],
    ], 0.005, palette.brow);
  }

  addHeadEllipsoid(palette.skinLight, [0, 1.99, 0.285], [0.042, 0.09, 0.045]);
  addHeadEllipsoid(palette.skinLight, [0, 1.944, 0.315], [0.054, 0.038, 0.047]);
  addHeadCurve([[-0.07, 1.875, 0.265], [0, 1.863, 0.273], [0.07, 1.875, 0.265]], 0.004, palette.lip);
  headRig = { group: head, eyes: eyeGroups, nextBlinkAt: 2.1, blinkStartedAt: null };
  avatar.userData.headRig = headRig;

  // Suivre la surface du tissu avec la couture du col pour éviter un trait flottant.
  const collar = [-0.15, -0.09, 0, 0.09, 0.15].map(x => {
    const y = x === 0 ? 1.49 : (Math.abs(x) > 0.1 ? 1.55 : 1.51);
    const profile = sampleTorsoProfile(y);
    const radial = Math.sqrt(Math.max(0.08, 1 - (x / profile.width) ** 2));
    return [x, y, profile.centerZ + profile.depth * radial + 0.002];
  });
  addCurve(avatar, collar, 0.004, palette.seam);

  // Les bras avancent pour que les mains restent visibles devant le buste.
  for (const side of [-1, 1]) {
    // Écarter les coudes et les poignets ouvre l'espace entre les deux mains
    // et rend les formes des lettres plus lisibles dans la vue de face.
    const shoulder = [side * REST_ARM_X.shoulder, 1.38, 0.0];
    const elbow = [side * REST_ARM_X.elbow, 0.95, 0.27];
    const wrist = [side * REST_ARM_X.wrist, 1.17, 0.67];
    // Deltoïde plus intégré au thorax et bras qui s'affinent jusqu'au poignet.
    addEllipsoid(avatar, palette.shirt, shoulder, [0.19, 0.21, 0.205]);
    const upperArm = addCapsuleBetween(avatar, shoulder, elbow, 0.135, palette.shirt, 0.105);
    const elbowJoint = addEllipsoid(avatar, palette.skin, elbow, [0.082, 0.088, 0.082]);
    const forearm = addCapsuleBetween(avatar, elbow, wrist, 0.103, palette.skin, 0.067);
    const wristJoint = addEllipsoid(avatar, palette.skin, wrist, [0.068, 0.063, 0.067]);

    const hand = createHand(side);
    hand.group.position.set(wrist[0], wrist[1], wrist[2] + 0.035);
    hand.basePosition = hand.group.position.clone();
    hand.shoulder = shoulder;
    const shoulderPoint = new THREE.Vector3(...shoulder);
    const elbowPoint = new THREE.Vector3(...elbow);
    const wristPoint = new THREE.Vector3(...wrist);
    const shoulderToWrist = wristPoint.clone().sub(shoulderPoint);
    hand.bendDirection = elbowPoint.clone().sub(shoulderPoint)
      .addScaledVector(shoulderToWrist, -elbowPoint.clone().sub(shoulderPoint).dot(shoulderToWrist) / shoulderToWrist.lengthSq())
      .normalize();
    hand.upperArmLength = upperArm.userData.segmentLength;
    hand.forearmLength = forearm.userData.segmentLength;
    hand.wristOffsetZ = 0.035;
    hand.restBendDirection = hand.bendDirection.clone();
    hand.upperArm = upperArm;
    hand.forearm = forearm;
    hand.wristJoint = wristJoint;
    hand.elbow = elbow;
    hand.elbowJoint = elbowJoint;
    avatar.add(hand.group);
    avatar.userData[hand.group.name] = hand;
    if (side > 0) signingHand = hand;
    else restingHand = hand;
  }

  return avatar;
}

// Préparer le moteur 3D, la caméra, les lumières et la rotation souris.
function initializeScene() {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  scene = new THREE.Scene();
  scene.background = new THREE.Color('#0d1723');
  camera = new THREE.PerspectiveCamera(31, 1, 0.05, 40);
  camera.position.set(0, 1.45, 4.55);

  scene.add(new THREE.HemisphereLight(0xfff3e8, 0x4d4038, 1.8));
  const key = new THREE.DirectionalLight(0xffe8d4, 2.7);
  key.position.set(-2.7, 4.5, 4.2);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xd8e1ef, 0.78);
  fill.position.set(3.2, 2.1, 2.0);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0xc6d0e8, 0.82);
  rim.position.set(0.0, 2.8, -3.0);
  scene.add(rim);

  scene.add(createUpperBody());

  controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.enablePan = false;
  controls.minDistance = 3.55;
  controls.maxDistance = 7.5;
  controls.minPolarAngle = Math.PI * 0.34;
  controls.maxPolarAngle = Math.PI * 0.62;
  controls.target.set(0, 1.26, 0.18);
  controls.update();

  // La main active prend une pose de repos douce; l'autre reste détendue.
  for (const target of poseTargets(signingHand, REST_POSE)) {
    target.object.rotation.set(...target.rotation);
  }
  for (const target of poseTargets(restingHand, REST_POSE)) {
    target.object.rotation.set(...target.rotation);
  }
  connectControls();
  statusText.textContent = 'Avatar prêt. Choisis une lettre ou écris une phrase.';
  progressText.textContent = '26 gestes de démonstration disponibles.';

  resizeRenderer();
  window.addEventListener('resize', resizeRenderer);
}

// Garder les proportions du canvas quand la fenêtre change de taille.
function resizeRenderer() {
  if (!renderer || !camera) return;
  const width = Math.max(1, stage.clientWidth);
  const height = Math.max(1, stage.clientHeight);
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}

// Construire les rotations à atteindre pour une pose de lettre.
function poseTargets(handData, pose) {
  const targets = [{
    object: handData.group,
    rotation: pose.handRotation ?? [0, 0, 0],
    position: [
      handData.basePosition.x + (pose.handOffset?.[0] ?? 0) * handData.side,
      handData.basePosition.y + (pose.handOffset?.[1] ?? 0),
      handData.basePosition.z + (pose.handOffset?.[2] ?? 0),
    ],
  }];

  for (const [fingerName, joints] of Object.entries(handData.fingerJoints)) {
    const isThumb = fingerName === 'thumb';
    const flex = isThumb ? (pose.thumb?.flex ?? [0.1, 0.1]) : (pose.fingers[fingerName] ?? [0, 0, 0]);
    joints.forEach((joint, index) => {
      const jointSide = joint.userData.handSide ?? handData.side;
      const rotationSide = isThumb ? handData.side : jointSide;
      const spread = isThumb
        ? (pose.thumb?.z ?? -0.9)
        : (joints[0].userData.baseRotationZ / jointSide) + (pose.spread?.[fingerName] ?? 0);
      const jointFlex = flex[index] ?? flex.at(-1) ?? 0;
      const twist = pose.twist?.[fingerName]?.[index] ?? [0, 0, 0];
      const offset = pose.offsets?.[fingerName] ?? [0, 0, 0];
      const fingerDelay = FINGER_STAGGER[fingerName] ?? 0;
      targets.push({
        object: joint,
        delay: fingerDelay + (joint.userData.jointIndex ?? index) * 0.035,
        // Flexion ferme le doigt vers la paume (axe X); l'axe Z sert à l'écartement.
        rotation: [twist[0] + jointFlex, twist[1], twist[2] + (index === 0 ? rotationSide * spread : 0)],
        position: index === 0
          ? [
            joint.userData.basePosition.x + offset[0] * handData.side,
            joint.userData.basePosition.y + offset[1],
            joint.userData.basePosition.z + offset[2],
          ]
          : null,
      });
    });
  }
  return targets;
}

// Interpoler les os pour éviter que les doigts changent de forme d'un coup.
function transitionHandPose(handData, pose, durationMs, generation) {
  if (handData.restBendDirection) handData.bendDirection.copy(handData.restBendDirection);
  const targets = poseTargets(handData, pose).map(target => ({
    ...target,
    start: [target.object.rotation.x, target.object.rotation.y, target.object.rotation.z],
    startPosition: target.position
      ? [target.object.position.x, target.object.position.y, target.object.position.z]
      : null,
  }));

  return new Promise(resolve => {
    const startedAt = performance.now();
    function update(now) {
      if (generation !== playbackGeneration) {
        resolve(false);
        return;
      }
      const raw = Math.min(1, (now - startedAt) / Math.max(1, durationMs));
      for (const target of targets) {
        // La base part en premier, puis les deux phalanges suivent avec un léger décalage.
        const targetRaw = THREE.MathUtils.clamp((raw - (target.delay ?? 0)) / (1 - (target.delay ?? 0)), 0, 1);
        const amount = targetRaw * targetRaw * (3 - 2 * targetRaw);
        target.object.rotation.set(
          THREE.MathUtils.lerp(target.start[0], target.rotation[0], amount),
          THREE.MathUtils.lerp(target.start[1], target.rotation[1], amount),
          THREE.MathUtils.lerp(target.start[2], target.rotation[2], amount),
        );
        if (target.position) {
          target.object.position.set(
            THREE.MathUtils.lerp(target.startPosition[0], target.position[0], amount),
            THREE.MathUtils.lerp(target.startPosition[1], target.position[1], amount),
            THREE.MathUtils.lerp(target.startPosition[2], target.position[2], amount),
          );
        }
      }
      updateArm(handData);
      if (raw < 1) requestAnimationFrame(update);
      else resolve(true);
    }
    requestAnimationFrame(update);
  });
}

// Replacer le coude et ses deux segments pendant le tracé de Z.
function updateArm(handData) {
  const wrist = [
    handData.group.position.x,
    handData.group.position.y,
    handData.group.position.z - handData.wristOffsetZ,
  ];
  if (handData.wristJoint) handData.wristJoint.position.set(...wrist);
  const elbow = solveElbowPosition(handData, wrist);
  const elbowArray = elbow.toArray();
  handData.elbowJoint.position.copy(elbow);
  handData.elbow = elbowArray;
  moveCapsuleBetween(handData.upperArm, handData.shoulder, elbowArray);
  moveCapsuleBetween(handData.forearm, elbowArray, wrist);
}

function setHandPosition(handData, offsetX = 0, offsetY = 0, offsetZ = 0, origin = handData.basePosition) {
  const base = origin;
  handData.group.position.set(
    base.x + offsetX * handData.side,
    base.y + offsetY,
    base.z + offsetZ,
  );
  updateArm(handData);
}

// Faire tracer J par l'auriculaire; Z est tracé par le déplacement du poignet.
function animateLetterPath(handData, letter, durationMs, generation) {
  if (letter === 'J') {
    return animateJFinger(handData, durationMs, generation);
  }

  const path = [[0, 0], [0.16, 0], [-0.15, -0.15], [0.16, -0.15]];
  const initialRotationZ = handData.group.rotation.z;
  const origin = handData.group.position.clone();

  return new Promise(resolve => {
    const startedAt = performance.now();
    function update(now) {
      if (generation !== playbackGeneration) {
        setHandPosition(handData);
        resolve(false);
        return;
      }

      const progress = Math.min(1, (now - startedAt) / Math.max(1, durationMs));
      const scaled = progress * (path.length - 1);
      const segment = Math.min(path.length - 2, Math.floor(scaled));
      const local = scaled - segment;
      const eased = local * local * (3 - 2 * local);
      const x = THREE.MathUtils.lerp(path[segment][0], path[segment + 1][0], eased);
      const y = THREE.MathUtils.lerp(path[segment][1], path[segment + 1][1], eased);
      setHandPosition(handData, x, y, 0, origin);

      // Le poignet tourne légèrement pendant le tracé pour accompagner le geste.
      const arc = letter === 'J' ? Math.sin(progress * Math.PI) * 0.18 : 0;
      handData.group.rotation.z = initialRotationZ + handData.side * arc;

      if (progress < 1) requestAnimationFrame(update);
      else {
        setHandPosition(handData, 0, 0, 0, origin);
        handData.group.rotation.z = initialRotationZ;
        resolve(true);
      }
    }
    requestAnimationFrame(update);
  });
}

// L'auriculaire dessine J sans déplacer toute la main ni étirer l'avant-bras.
function animateJFinger(handData, durationMs, generation) {
  const joints = handData.fingerJoints.little;
  const frames = [
    { t: 0, spread: 0, flex: [0, 0, 0] },
    { t: 0.28, spread: 0.04, flex: [0.04, 0.02, 0] },
    { t: 0.56, spread: 0.12, flex: [0.2, 0.08, 0.02] },
    { t: 0.82, spread: 0.22, flex: [0.58, 0.28, 0.1] },
    { t: 1, spread: 0.26, flex: [0.78, 0.48, 0.18] },
  ];
  const starts = joints.map(joint => ({ x: joint.rotation.x, z: joint.rotation.z }));

  return new Promise(resolve => {
    const startedAt = performance.now();
    function update(now) {
      if (generation !== playbackGeneration) {
        resolve(false);
        return;
      }

      const progress = Math.min(1, (now - startedAt) / Math.max(1, durationMs));
      let frameIndex = frames.findIndex((frame, index) =>
        index < frames.length - 1 && progress <= frames[index + 1].t,
      );
      if (frameIndex < 0) frameIndex = frames.length - 2;
      const from = frames[frameIndex];
      const to = frames[frameIndex + 1];
      const local = THREE.MathUtils.clamp((progress - from.t) / (to.t - from.t), 0, 1);
      const eased = local * local * (3 - 2 * local);

      joints.forEach((joint, index) => {
        const flex = THREE.MathUtils.lerp(from.flex[index], to.flex[index], eased);
        const spread = index === 0
          ? THREE.MathUtils.lerp(from.spread, to.spread, eased)
          : 0;
        joint.rotation.x = starts[index].x + flex;
        if (index === 0) joint.rotation.z = starts[index].z + handData.side * spread;
      });

      if (progress < 1) requestAnimationFrame(update);
      else resolve(true);
    }
    requestAnimationFrame(update);
  });
}

function waitFor(ms, generation) {
  return new Promise(resolve => {
    window.setTimeout(() => resolve(generation === playbackGeneration), ms);
  });
}

function normalizeMessage(text) {
  return text.normalize('NFKD').replace(/\p{M}/gu, '').toUpperCase()
    .replace(/[’'`]/g, '').replace(/[^A-Z]+/g, ' ').trim().replace(/\s+/g, ' ');
}

async function loadKnownSignMotions() {
  try {
    const response = await fetch('./dtw_reference_words.json', { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const payload = await response.json();
    knownSignMotions = new Map((payload.references ?? []).map(item => [
      normalizeMessage(item.word), String(item.video_id),
    ]));
    webcamBridgeStatus.textContent = `${knownSignMotions.size} signes complets disponibles pour le personnage 3D ; les autres mots seront épelés.`;
  } catch (error) {
    knownSignMotions = new Map();
    webcamBridgeStatus.classList.add('is-error');
    webcamBridgeStatus.textContent = `Vidéos de signes indisponibles : ${error.message}. L’épellation A–Z reste disponible.`;
  }
}

function queuePredictedWord(word) {
  const normalized = normalizeMessage(String(word ?? ''));
  if (!normalized || normalized.includes(' ')) return;

  const phrase = normalizeMessage(messageInput.value);
  const updatedPhrase = phrase ? `${phrase} ${normalized}` : normalized;
  if (updatedPhrase.length > messageInput.maxLength) {
    webcamBridgeStatus.classList.add('is-error');
    webcamBridgeStatus.textContent = 'Texte plein : efface le champ pour continuer à recevoir les signes.';
    return;
  }

  messageInput.value = updatedPhrase;
  pendingPredictedWords.push(normalized);
  webcamBridgeStatus.classList.remove('is-error');
  webcamBridgeStatus.classList.add('is-active');
  webcamBridgeStatus.textContent = `Signe reconnu : ${normalized.toLowerCase()} · mouvement direct ou épellation en attente.`;
  playNextPredictedWord();
}

async function playNextPredictedWord() {
  if (predictedWordPlaybackActive || playButton.disabled || voiceIsListening || !pendingPredictedWords.length) return;

  predictedWordPlaybackActive = true;
  const word = pendingPredictedWords.shift();
  webcamBridgeStatus.textContent = knownSignMotions.has(word)
    ? `Le personnage 3D fait le signe « ${word.toLowerCase()} »…`
    : `L’avatar épelle « ${word.toLowerCase()} »…`;
  try {
    await playMessage(word);
  } finally {
    predictedWordPlaybackActive = false;
    if (pendingPredictedWords.length) window.setTimeout(playNextPredictedWord, 0);
  }
}

async function pollRecognizedWords() {
  try {
    const query = predictionCursor === null ? '' : `?after=${predictionCursor}`;
    const response = await fetch(`/api/recognized-word${query}`, { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const payload = await response.json();

    if (predictionCursor === null) {
      // Ignorer les événements émis avant l’ouverture de cette page.
      predictionCursor = Number(payload.cursor) || 0;
    } else {
      for (const event of payload.events ?? []) {
        const eventId = Number(event.id) || 0;
        if (eventId <= predictionCursor) continue;
        predictionCursor = eventId;
        queuePredictedWord(event.word);
      }
      predictionCursor = Math.max(predictionCursor, Number(payload.cursor) || 0);
    }

    webcamBridgeStatus.classList.remove('is-error');
    if (!pendingPredictedWords.length && !predictedWordPlaybackActive) {
      webcamBridgeStatus.classList.add('is-active');
      webcamBridgeStatus.textContent = 'Pont DTW connecté · prêt à recevoir un signe.';
    }
  } catch (error) {
    webcamBridgeStatus.classList.remove('is-active');
    webcamBridgeStatus.classList.add('is-error');
    webcamBridgeStatus.textContent = 'En attente du serveur webcam DTW sur ce PC.';
  } finally {
    window.setTimeout(pollRecognizedWords, 500);
  }
}

function flatPoint(values, index) {
  const offset = index * 3;
  if (!Array.isArray(values) || values.length < offset + 3) return null;
  const point = values.slice(offset, offset + 3).map(Number);
  if (!point.every(Number.isFinite) || point.every(value => Math.abs(value) < 1e-8)) return null;
  return new THREE.Vector3(...point);
}

function validMotionArray(values, expectedLength) {
  return Array.isArray(values)
    && values.length >= expectedLength
    && values.some(value => Math.abs(Number(value) || 0) > 1e-8);
}

function fillMissingMotionFrames(frames, key, expectedLength) {
  const pointCount = Math.floor(expectedLength / 3);
  const values = frames.map(frame => {
    const source = Array.isArray(frame[key]) ? frame[key] : [];
    const row = Array(expectedLength).fill(0);
    for (let pointIndex = 0; pointIndex < pointCount; pointIndex += 1) {
      const offset = pointIndex * 3;
      const point = source.slice(offset, offset + 3).map(Number);
      const present = point.length === 3
        && point.every(Number.isFinite)
        && !point.every(value => Math.abs(value) < 1e-8);
      if (present) row.splice(offset, 3, ...point);
    }
    return row;
  });

  // Réparer chaque point séparément : copie aux extrémités, interpolation
  // linéaire entre le dernier point détecté avant le trou et le premier après.
  for (let pointIndex = 0; pointIndex < pointCount; pointIndex += 1) {
    const offset = pointIndex * 3;
    const validIndices = [];
    values.forEach((row, frameIndex) => {
      const point = row.slice(offset, offset + 3);
      if (!point.every(value => Math.abs(value) < 1e-8)) validIndices.push(frameIndex);
    });
    if (!validIndices.length) continue;

    const first = validIndices[0];
    for (let frameIndex = 0; frameIndex < first; frameIndex += 1) {
      values[frameIndex].splice(offset, 3, ...values[first].slice(offset, offset + 3));
    }

    for (let pairIndex = 0; pairIndex < validIndices.length - 1; pairIndex += 1) {
      const before = validIndices[pairIndex];
      const after = validIndices[pairIndex + 1];
      const start = values[before].slice(offset, offset + 3);
      const end = values[after].slice(offset, offset + 3);
      for (let frameIndex = before + 1; frameIndex < after; frameIndex += 1) {
        const amount = (frameIndex - before) / (after - before);
        values[frameIndex].splice(offset, 3, ...start.map((value, axis) => (
          THREE.MathUtils.lerp(value, end[axis], amount)
        )));
      }
    }

    const last = validIndices.at(-1);
    for (let frameIndex = last + 1; frameIndex < values.length; frameIndex += 1) {
      values[frameIndex].splice(offset, 3, ...values[last].slice(offset, offset + 3));
    }
  }
  return values;
}

function prepareMotionFrames(payload) {
  if (!Array.isArray(payload.frames) || !payload.frames.length) return [];
  const frames = payload.frames;
  const pose = fillMissingMotionFrames(frames, 'pose', 99);
  const left = fillMissingMotionFrames(frames, 'left_hand', 63);
  const right = fillMissingMotionFrames(frames, 'right_hand', 63);
  return frames.map((_, index) => ({ pose: pose[index], left_hand: left[index], right_hand: right[index] }));
}

function motionReachScale(frames) {
  const reaches = [];
  for (const frame of frames) {
    const leftShoulder = flatPoint(frame.pose, 11);
    const rightShoulder = flatPoint(frame.pose, 12);
    const leftWrist = flatPoint(frame.pose, 15);
    const rightWrist = flatPoint(frame.pose, 16);
    if (!leftShoulder || !rightShoulder) continue;
    const center = leftShoulder.clone().add(rightShoulder).multiplyScalar(0.5);
    for (const wrist of [leftWrist, rightWrist]) {
      if (!wrist) continue;
      const distance = wrist.distanceTo(center);
      if (distance > 0.05) reaches.push(distance);
    }
  }
  if (!reaches.length) return 1.1;
  reaches.sort((a, b) => a - b);
  const referenceReach = reaches[Math.floor((reaches.length - 1) * 0.8)];
  return THREE.MathUtils.clamp(0.82 / referenceReach, 0.65, 2.6);
}

function jointFlexion(previous, joint, next) {
  if (!previous || !joint || !next) return 0;
  const a = previous.clone().sub(joint);
  const b = next.clone().sub(joint);
  if (a.lengthSq() < 1e-8 || b.lengthSq() < 1e-8) return 0;
  const angle = Math.acos(THREE.MathUtils.clamp(a.normalize().dot(b.normalize()), -1, 1));
  return THREE.MathUtils.clamp(Math.PI - angle, 0, 1.55);
}

const FINGER_LANDMARK_CHAINS = {
  index: [5, 6, 7, 8],
  middle: [9, 10, 11, 12],
  ring: [13, 14, 15, 16],
  little: [17, 18, 19, 20],
  thumb: [1, 2, 3, 4],
};

function mediapipeToScene(point) {
  return new THREE.Vector3(-point.x, -point.y, -point.z);
}

function aimBoneAtLandmark(joint, sceneDirection, palmNormal) {
  if (sceneDirection.lengthSq() < 1e-8) return;
  const parentRotation = new THREE.Quaternion();
  joint.parent.updateWorldMatrix(true, false);
  joint.parent.getWorldQuaternion(parentRotation).invert();
  const localY = sceneDirection.clone().applyQuaternion(parentRotation).normalize();
  const localPalm = palmNormal.clone().applyQuaternion(parentRotation);
  localPalm.addScaledVector(localY, -localPalm.dot(localY));
  if (localPalm.lengthSq() < 1e-8) localPalm.set(0, 0, 1);
  localPalm.normalize();
  const localX = new THREE.Vector3().crossVectors(localY, localPalm).normalize();
  const localZ = new THREE.Vector3().crossVectors(localX, localY).normalize();
  joint.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(localX, localY, localZ));
  joint.updateWorldMatrix(true);
}

function applyLandmarkFingerChain(handData, handPoints, palmNormal) {
  for (const [name, indices] of Object.entries(FINGER_LANDMARK_CHAINS)) {
    const joints = handData.fingerJoints[name];
    const points = indices.map(index => {
      const point = flatPoint(handPoints, index);
      return point ? mediapipeToScene(point) : null;
    });
    if (!joints || points.some(point => !point)) continue;
    const bones = joints.length === points.length - 1
      ? points.slice(0, -1).map((point, index) => point.clone().sub(points[index + 1]).negate())
      : [points[1].clone().sub(points[0]), points[3].clone().sub(points[2])];
    joints.forEach((joint, index) => {
      if (bones[index]) aimBoneAtLandmark(joint, bones[index], palmNormal);
    });
  }
}

function applyRecordedHandMotion(handData, handPoints, posePoints, scale) {
  if (!validMotionArray(handPoints, 63)) return;
  const side = handData.side;
  const shoulderIndex = side > 0 ? 12 : 11;
  const wristIndex = side > 0 ? 16 : 15;
  const shoulder = flatPoint(posePoints, shoulderIndex);
  const oppositeShoulder = flatPoint(posePoints, side > 0 ? 11 : 12);
  const poseWrist = flatPoint(posePoints, wristIndex);
  const handWrist = flatPoint(handPoints, 0);
  const wrist = poseWrist && handWrist
    ? new THREE.Vector3(
      THREE.MathUtils.lerp(poseWrist.x, handWrist.x, HAND_WRIST_BLEND),
      THREE.MathUtils.lerp(poseWrist.y, handWrist.y, HAND_WRIST_BLEND),
      poseWrist.z,
    )
    : poseWrist ?? handWrist;
  const palmCenter = shoulder && oppositeShoulder
    ? shoulder.clone().add(oppositeShoulder).multiplyScalar(0.5)
    : new THREE.Vector3(0.5, 0.5, 0);

  if (wrist) {
    const delta = wrist.clone().sub(palmCenter);
    const target = new THREE.Vector3(
      THREE.MathUtils.clamp(-delta.x * scale + side * DYNAMIC_HAND_SPREAD, -0.9, 0.9),
      THREE.MathUtils.clamp(1.38 - delta.y * scale, 0.62, 2.16),
      THREE.MathUtils.clamp(0.38 - delta.z * scale * DYNAMIC_DEPTH_SCALE, 0.16, 0.78),
    );
    const wristTarget = clampWristToArmReach(
      handData,
      new THREE.Vector3(target.x, target.y, target.z - handData.wristOffsetZ),
    );
    handData.group.position.set(
      wristTarget.x,
      wristTarget.y,
      wristTarget.z + handData.wristOffsetZ,
    );
    const elbowIndex = side > 0 ? 14 : 13;
    const elbowLandmark = flatPoint(posePoints, elbowIndex);
    if (elbowLandmark) {
      const elbowDelta = elbowLandmark.clone().sub(palmCenter);
      const elbowTarget = new THREE.Vector3(
        -elbowDelta.x * scale + side * DYNAMIC_HAND_SPREAD * 0.55,
        1.38 - elbowDelta.y * scale,
        0.38 - elbowDelta.z * scale * DYNAMIC_DEPTH_SCALE,
      );
      const shoulderPoint = new THREE.Vector3(...handData.shoulder);
      const wristPoint = wristTarget.clone();
      const armDirection = wristPoint.sub(shoulderPoint);
      const bend = elbowTarget.sub(shoulderPoint);
      bend.addScaledVector(armDirection, -bend.dot(armDirection) / Math.max(armDirection.lengthSq(), 1e-6));
      if (bend.lengthSq() > 1e-6) handData.bendDirection.copy(bend.normalize());
    }
    updateArm(handData);
  }

  const wristLandmark = flatPoint(handPoints, 0);
  const indexMcp = flatPoint(handPoints, 5);
  const middleMcp = flatPoint(handPoints, 9);
  const littleMcp = flatPoint(handPoints, 17);
  const toAvatar = vector => new THREE.Vector3(-vector.x, -vector.y, -vector.z);
  if (wristLandmark && indexMcp && middleMcp && littleMcp) {
    const yAxis = toAvatar(middleMcp.clone().sub(wristLandmark)).normalize();
    const xAxis = toAvatar(littleMcp.clone().sub(indexMcp));
    if (side < 0) xAxis.negate();
    xAxis.addScaledVector(yAxis, -xAxis.dot(yAxis));
    if (xAxis.lengthSq() > 1e-8 && yAxis.lengthSq() > 1e-8) {
      xAxis.normalize();
      const zAxis = xAxis.clone().cross(yAxis).normalize();
      if (zAxis.z < 0) {
        xAxis.negate();
        zAxis.negate();
      }
      const basis = new THREE.Matrix4().makeBasis(xAxis, yAxis, zAxis);
      handData.group.quaternion.setFromRotationMatrix(basis);
    }
  }

  handData.group.updateMatrixWorld(true);
  const palmNormal = new THREE.Vector3(0, 0, 1).applyQuaternion(handData.group.quaternion);
  applyLandmarkFingerChain(handData, handPoints, palmNormal);
}

function blendMotionFrame(first, second, amount) {
  const blend = key => first[key].map((value, index) => (
    THREE.MathUtils.lerp(value, second[key][index], amount)
  ));
  return { pose: blend('pose'), left_hand: blend('left_hand'), right_hand: blend('right_hand') };
}

async function playKnownSignMotion(word, generation, speed) {
  if (!knownSignMotions.has(word)) return false;
  let payload = knownSignMotionCache.get(word);
  if (!payload) {
    try {
      const response = await fetch(`/api/sign-motion/${encodeURIComponent(word.toLowerCase())}`, { cache: 'no-store' });
      if (!response.ok) return false;
      payload = await response.json();
      knownSignMotionCache.set(word, payload);
    } catch (_error) {
      knownSignStatus.textContent = 'Repères du signe indisponibles ; le mot sera épelé avec les gestes A–Z.';
      return false;
    }
  }
  if (generation !== playbackGeneration) return false;
  const frames = prepareMotionFrames(payload);
  if (frames.length < 2) return false;
  const scale = motionReachScale(frames);

  knownSignCard.hidden = false;
  knownSignWord.textContent = word;
  const clipMs = Number(payload.duration_ms);
  knownSignStatus.textContent = `Le personnage rejoue les repères MediaPipe de « ${word.toLowerCase()} » (${frames.length} images${payload.video_id ? `, clip ${payload.video_id}` : ''}).`;

  return new Promise(resolve => {
    const startedAt = performance.now();
    const duration = (Number.isFinite(clipMs) && clipMs > 200 ? clipMs : 1650) / speed;
    function update(now) {
      if (generation !== playbackGeneration) {
        resolve(false);
        return;
      }
      const progress = Math.min(1, (now - startedAt) / duration);
      const framePosition = progress * (frames.length - 1);
      const frameIndex = Math.min(frames.length - 2, Math.floor(framePosition));
      const frame = blendMotionFrame(frames[frameIndex], frames[frameIndex + 1], framePosition - frameIndex);
      try {
        applyRecordedHandMotion(signingHand, frame.right_hand, frame.pose, scale);
        applyRecordedHandMotion(restingHand, frame.left_hand, frame.pose, scale);
      } catch (error) {
        console.error(`Échec du retargeting du signe « ${word} »`, error);
        knownSignStatus.textContent = `Erreur de lecture du signe : ${error.message ?? 'repères invalides'}`;
        resolve(false);
        return;
      }
      if (progress < 1) requestAnimationFrame(update);
      else resolve(true);
    }
    requestAnimationFrame(update);
  });
}

async function spellWordLetters(word, generation, speed) {
  for (let index = 0; index < word.length; index += 1) {
    if (generation !== playbackGeneration) return false;
    const letter = word[index];
    const pose = ASL_LETTER_POSES[letter];
    showLetter(letter, `Geste ${letter}`);
    const travelPose = {
      ...pose,
      handOffset: pose.handOffset ?? [
        Math.sin(index * 1.31) * 0.014,
        Math.cos(index * 0.91) * 0.012,
        Math.sin(index * 1.73) * 0.012,
      ],
    };
    if (!await transitionHandPose(signingHand, travelPose, 320 / speed, generation)) return false;
    if (pose.motion) {
      if (!await animateLetterPath(signingHand, pose.motion, 850 / speed, generation)) return false;
    } else if (!await waitFor(440 / speed, generation)) {
      return false;
    }
    if (!await waitFor(120 / speed, generation)) return false;
  }
  return true;
}

// Mettre à jour le champ avec les mots définitifs et le résultat provisoire en cours.
function renderVoiceTranscript() {
  const liveText = [voiceCommittedText, voiceInterimText]
    .map(part => part.trim()).filter(Boolean).join(' ');
  messageInput.value = [voiceBaseText, liveText].filter(Boolean).join(' ').slice(0, messageInput.maxLength);
  messageInput.setSelectionRange(messageInput.value.length, messageInput.value.length);
}

function updateVoiceControls() {
  voiceToggle.classList.toggle('is-listening', voiceIsListening);
  voiceToggle.setAttribute('aria-pressed', String(voiceIsListening));
  voiceButtonLabel.textContent = voiceIsListening ? 'Arrêter la dictée' : 'Dicter à la voix';
  messageInput.readOnly = voiceIsListening;
  playButton.disabled = voiceIsListening;
  voiceStatus.classList.toggle('is-active', voiceIsListening);
  if (!voiceIsListening) window.setTimeout(playNextPredictedWord, 0);
}

function stopVoiceCapture() {
  if (voiceAudioProcessor) {
    voiceAudioProcessor.onaudioprocess = null;
    try { voiceAudioProcessor.disconnect(); } catch { /* Déjà déconnecté. */ }
    voiceAudioProcessor = null;
  }
  if (voiceAudioSource) {
    try { voiceAudioSource.disconnect(); } catch { /* Déjà déconnecté. */ }
    voiceAudioSource = null;
  }
  if (voiceMuteNode) {
    try { voiceMuteNode.disconnect(); } catch { /* Déjà déconnecté. */ }
    voiceMuteNode = null;
  }
  if (voiceMediaStream) {
    voiceMediaStream.getTracks().forEach(track => track.stop());
    voiceMediaStream = null;
  }
  if (voiceAudioContext) {
    const context = voiceAudioContext;
    voiceAudioContext = null;
    context.close().catch(() => {});
  }
}

function resampleAudio(input, sourceRate, targetRate = VOICE_SAMPLE_RATE) {
  if (sourceRate === targetRate) return input;
  const ratio = sourceRate / targetRate;
  const output = new Float32Array(Math.floor(input.length / ratio));
  for (let index = 0; index < output.length; index += 1) {
    const start = Math.floor(index * ratio);
    const end = Math.min(Math.floor((index + 1) * ratio), input.length);
    let sum = 0;
    for (let sample = start; sample < end; sample += 1) sum += input[sample];
    output[index] = sum / Math.max(1, end - start);
  }
  return output;
}

function sendMicrophoneChunk(input) {
  if (!voiceSocket || voiceSocket.readyState !== WebSocket.OPEN) return;
  const samples = resampleAudio(input, voiceAudioContext.sampleRate);
  if (!samples.length) return;
  const pcm = new Int16Array(samples.length);
  for (let index = 0; index < samples.length; index += 1) {
    const value = Math.max(-1, Math.min(1, samples[index]));
    pcm[index] = value < 0 ? value * 0x8000 : value * 0x7fff;
  }
  const bytes = new Uint8Array(pcm.buffer);
  let binary = '';
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(offset, Math.min(offset + 0x8000, bytes.length)));
  }
  voiceSocket.send(JSON.stringify({ type: 'audio', data: btoa(binary) }));
}

function startMicrophoneProcessing() {
  voiceAudioContext = new AudioContext();
  voiceAudioSource = voiceAudioContext.createMediaStreamSource(voiceMediaStream);
  voiceAudioProcessor = voiceAudioContext.createScriptProcessor(4096, 1, 1);
  voiceMuteNode = voiceAudioContext.createGain();
  voiceMuteNode.gain.value = 0;
  voiceAudioProcessor.onaudioprocess = event => sendMicrophoneChunk(event.inputBuffer.getChannelData(0));
  voiceAudioSource.connect(voiceAudioProcessor);
  voiceAudioProcessor.connect(voiceMuteNode);
  voiceMuteNode.connect(voiceAudioContext.destination);
}

function handleGoogleSpeechMessage(event, socket, session) {
  if (socket !== voiceSocket || session !== voiceSessionId) return;
  let payload;
  try { payload = JSON.parse(event.data); } catch { return; }
  if (payload.type === 'status') {
    voiceStatus.textContent = payload.message || 'Connexion à Google Speech-to-Text…';
    return;
  }
  if (payload.type === 'ready') {
    voiceStatus.classList.remove('is-error');
    voiceStatus.textContent = `Google Speech-to-Text prêt (${payload.language || 'en-US'}). Parle près du microphone.`;
    window.clearTimeout(voiceNoResultTimer);
    voiceNoResultTimer = window.setTimeout(() => {
      if (voiceIsListening && socket === voiceSocket && !voiceCommittedText && !voiceInterimText) {
        voiceStatus.classList.add('is-error');
        voiceStatus.textContent = 'Aucun texte reçu. Vérifie le micro, la langue parlée et la connexion Google.';
      }
    }, 10000);
    return;
  }
  if (payload.type === 'interim') {
    window.clearTimeout(voiceNoResultTimer);
    voiceStatus.classList.remove('is-error');
    voiceInterimText = payload.transcript || '';
    renderVoiceTranscript();
    voiceStatus.textContent = voiceInterimText ? `En cours : ${voiceInterimText}` : 'Écoute en cours…';
    return;
  }
  if (payload.type === 'final') {
    window.clearTimeout(voiceNoResultTimer);
    voiceStatus.classList.remove('is-error');
    const transcript = (payload.transcript || '').trim();
    if (transcript) voiceCommittedText = [voiceCommittedText, transcript].filter(Boolean).join(' ');
    voiceInterimText = '';
    renderVoiceTranscript();
    voiceStatus.textContent = transcript ? `Reconnu : ${transcript}` : 'Écoute en cours…';
    return;
  }
  if (payload.type === 'error') {
    window.clearTimeout(voiceNoResultTimer);
    voiceIsListening = false;
    stopVoiceCapture();
    updateVoiceControls();
    voiceStatus.classList.add('is-error');
    voiceStatus.textContent = payload.message || 'Google Speech-to-Text a renvoyé une erreur.';
    socket.close();
    return;
  }
  if (payload.type === 'stopped') {
    window.clearTimeout(voiceStopTimer);
    if (voiceInterimText) voiceInterimText = '';
    renderVoiceTranscript();
    voiceStatus.textContent = 'Dictée arrêtée. Relis le texte, puis clique sur « Lire la phrase ». ';
    socket.close();
  }
}

function failVoiceSession(message, socket = voiceSocket) {
  if (socket && socket !== voiceSocket) return;
  window.clearTimeout(voiceNoResultTimer);
  voiceIsListening = false;
  stopVoiceCapture();
  updateVoiceControls();
  voiceStatus.classList.add('is-error');
  voiceStatus.textContent = message;
  if (voiceSocket) {
    const activeSocket = voiceSocket;
    voiceSocket = null;
    try { activeSocket.close(); } catch { /* Connexion déjà fermée. */ }
  }
}

async function startVoiceDictation() {
  if (playButton.disabled) {
    voiceStatus.textContent = 'Arrête l’épellation en cours avant de lancer la dictée.';
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext || !window.WebSocket) {
    voiceStatus.classList.add('is-error');
    voiceStatus.textContent = 'Microphone/Web Audio non disponible. Ouvre la page sur localhost dans Chrome ou Edge.';
    return;
  }

  const session = ++voiceSessionId;
  voiceBaseText = messageInput.value.trim();
  voiceCommittedText = '';
  voiceInterimText = '';
  voiceStatus.classList.remove('is-error');
  voiceIsListening = true;
  updateVoiceControls();
  voiceStatus.textContent = 'Demande d’accès au microphone…';

  try {
    const configResponse = await fetch('/api/config', { cache: 'no-store' });
    if (!configResponse.ok) throw new Error('Configuration du serveur vocal introuvable. Relance avatar_demo.py.');
    const config = await configResponse.json();
    voiceMediaStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    if (session !== voiceSessionId || !voiceIsListening) {
      stopVoiceCapture();
      return;
    }

    const scheme = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const socket = new WebSocket(`${scheme}//${window.location.hostname}:${config.speech_websocket_port}/speech`);
    voiceSocket = socket;
    socket.onmessage = event => handleGoogleSpeechMessage(event, socket, session);
    socket.onclose = () => {
      if (socket !== voiceSocket || session !== voiceSessionId) return;
      const expectedStop = !voiceIsListening;
      voiceSocket = null;
      stopVoiceCapture();
      if (!expectedStop) failVoiceSession('Connexion au serveur vocal interrompue. Relance la dictée.');
    };
    socket.onerror = () => {
      if (socket === voiceSocket && voiceIsListening) {
        failVoiceSession('Impossible de joindre le serveur vocal local. Vérifie que le terminal de avatar_demo.py est toujours ouvert.');
      }
    };
    socket.onopen = () => {
      if (session !== voiceSessionId || !voiceIsListening) {
        socket.close();
        return;
      }
      try {
        startMicrophoneProcessing();
        voiceStatus.classList.remove('is-error');
        voiceStatus.textContent = 'Micro actif. Connexion à Google Speech-to-Text…';
      } catch (error) {
        failVoiceSession(`Impossible de traiter le son du microphone : ${error.message}`, socket);
      }
    };
  } catch (error) {
    if (session !== voiceSessionId) return;
    failVoiceSession(`Démarrage vocal impossible : ${error.message}`, null);
  }
}

function stopVoiceDictation() {
  voiceIsListening = false;
  window.clearTimeout(voiceNoResultTimer);
  stopVoiceCapture();
  updateVoiceControls();
  voiceStatus.classList.remove('is-error');
  voiceStatus.textContent = 'Finalisation de la dictée…';
  if (voiceSocket?.readyState === WebSocket.OPEN) {
    voiceSocket.send(JSON.stringify({ type: 'stop' }));
    window.clearTimeout(voiceStopTimer);
    voiceStopTimer = window.setTimeout(() => {
      if (voiceSocket?.readyState === WebSocket.OPEN) voiceSocket.close();
    }, 12000);
  } else {
    voiceStatus.textContent = 'Dictée arrêtée. Relis le texte, puis clique sur « Lire la phrase ». ';
  }
}

function cancelVoiceDictation() {
  voiceSessionId += 1;
  voiceIsListening = false;
  window.clearTimeout(voiceNoResultTimer);
  window.clearTimeout(voiceStopTimer);
  stopVoiceCapture();
  const activeSocket = voiceSocket;
  voiceSocket = null;
  if (activeSocket) {
    try {
      if (activeSocket.readyState === WebSocket.OPEN) activeSocket.send(JSON.stringify({ type: 'stop' }));
      activeSocket.close();
    } catch {
      // L’effacement local reste prioritaire si le serveur est déjà déconnecté.
    }
  }
  voiceBaseText = '';
  voiceCommittedText = '';
  voiceInterimText = '';
  updateVoiceControls();
}

function toggleVoiceDictation() {
  if (voiceIsListening) stopVoiceDictation();
  else startVoiceDictation();
}

function showLetter(letter, state = 'Lettre affichée') {
  currentLetter.textContent = letter;
  letterBadge.textContent = letter;
  stageLabel.textContent = `GESTE ${letter}`;
  statusText.textContent = state;
  document.querySelectorAll('.letter-button').forEach(button => {
    button.classList.toggle('is-active', button.dataset.letter === letter);
  });
}

// Afficher une pose depuis la grille sans lancer la phrase complète.
async function previewLetter(letter) {
  playbackGeneration += 1;
  const generation = playbackGeneration;
  playButton.disabled = false;
  const pose = ASL_LETTER_POSES[letter];
  setHandPosition(signingHand);
  if (!await transitionHandPose(signingHand, pose, 260, generation)) return;
  if (generation !== playbackGeneration) return;
  if (pose.motion && !await animateLetterPath(signingHand, pose.motion, 850, generation)) return;
  if (generation !== playbackGeneration) return;
  showLetter(letter, 'Pose de démonstration');
  progressText.textContent = pose.motion
    ? `${letter} : la main trace le mouvement du doigt.`
    : `${letter} : pose statique affichée.`;
}

// Animer les signes connus sur le personnage 3D et épeler les autres mots.
async function playMessage(textToSpell = messageInput.value) {
  if (voiceIsListening) return;
  await knownSignLoadPromise;
  const sequence = normalizeMessage(textToSpell);
  if (!sequence) {
    statusText.textContent = 'Écris au moins une lettre de A à Z.';
    return;
  }

  playbackGeneration += 1;
  const generation = playbackGeneration;
  const speed = Number(speedInput.value);
  playButton.disabled = true;
  const words = sequence.split(' ');
  progressText.textContent = `Séquence : ${sequence}`;
  statusText.textContent = 'Préparation du geste…';
  stageLabel.textContent = 'GESTE EN COURS';
  currentLetter.textContent = '…';
  await transitionHandPose(signingHand, REST_POSE, 180, generation);
  await transitionHandPose(restingHand, REST_POSE, 180, generation);

  for (let index = 0; index < words.length; index += 1) {
    if (generation !== playbackGeneration) break;
    const word = words[index];
    const isKnownSign = knownSignMotions.has(word);

    if (isKnownSign) {
      stageLabel.textContent = 'SIGNE 3D DIRECT';
      currentLetter.textContent = '3D';
      letterBadge.textContent = 'MOT';
      statusText.textContent = `Mouvement 3D direct : ${word.toLowerCase()}`;
      progressText.textContent = `Animation du signe « ${word.toLowerCase()} » à partir des repères du clip.`;
      let motionPlayed = await playKnownSignMotion(word, generation, speed);
      if (!motionPlayed && generation === playbackGeneration) {
        stageLabel.textContent = 'ÉPELLATION DE SECOURS';
        statusText.textContent = `Repères 3D indisponibles : épellation de ${word.toLowerCase()}`;
        motionPlayed = await spellWordLetters(word, generation, speed);
      }
      if (motionPlayed && generation === playbackGeneration) {
        await transitionHandPose(signingHand, REST_POSE, 140, generation);
        await transitionHandPose(restingHand, REST_POSE, 140, generation);
      }
      if (!motionPlayed && generation !== playbackGeneration) break;
    } else {
      stageLabel.textContent = 'ÉPELLATION A–Z';
      currentLetter.textContent = '…';
      statusText.textContent = `Mot hors vocabulaire : ${word.toLowerCase()} sera épelé.`;
      progressText.textContent = `Épellation lettre par lettre : ${word}`;
      if (!await spellWordLetters(word, generation, speed)) break;
    }

    if (index < words.length - 1) {
      currentLetter.textContent = '·';
      letterBadge.textContent = '·';
      statusText.textContent = 'Pause entre les mots';
      await transitionHandPose(signingHand, REST_POSE, 150, generation);
      if (!await waitFor(520 / speed, generation)) break;
    }
  }

  if (generation === playbackGeneration) {
    currentLetter.textContent = '✓';
    letterBadge.textContent = '✓';
    stageLabel.textContent = 'TERMINÉ';
    statusText.textContent = 'Séquence de signes terminée';
    progressText.textContent = `Séquence terminée : ${words.length} mot(s).`;
    await transitionHandPose(signingHand, REST_POSE, 160, generation);
  }
  playButton.disabled = false;
  if (!predictedWordPlaybackActive) window.setTimeout(playNextPredictedWord, 0);
}

function stopPlayback() {
  playbackGeneration += 1;
  pendingPredictedWords = [];
  playButton.disabled = voiceIsListening;
  if (signingHand?.restBendDirection) signingHand.bendDirection.copy(signingHand.restBendDirection);
  if (restingHand?.restBendDirection) restingHand.bendDirection.copy(restingHand.restBendDirection);
  setHandPosition(signingHand);
  if (signingHand) {
    for (const target of poseTargets(signingHand, REST_POSE)) {
      target.object.rotation.set(...target.rotation);
      if (target.position) target.object.position.set(...target.position);
    }
  }
  currentLetter.textContent = '—';
  letterBadge.textContent = 'PRÊT';
  stageLabel.textContent = 'AVATAR PRÊT';
  statusText.textContent = 'Épellation arrêtée';
  progressText.textContent = 'Tu peux écrire une phrase ou choisir une lettre.';
  webcamBridgeStatus.textContent = 'Lecture arrêtée · les prochains signes DTW seront ajoutés normalement.';
}

function buildLetterGrid() {
  for (const letter of 'ABCDEFGHIJKLMNOPQRSTUVWXYZ') {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'letter-button';
    button.dataset.letter = letter;
    button.textContent = letter;
    button.setAttribute('aria-label', `Afficher le geste ${letter}`);
    button.addEventListener('click', () => previewLetter(letter));
    letterGrid.append(button);
  }
}

function connectControls() {
  buildLetterGrid();
  knownSignLoadPromise = loadKnownSignMotions();
  pollRecognizedWords();
  playButton.addEventListener('click', () => playMessage());
  voiceToggle.addEventListener('click', toggleVoiceDictation);
  document.querySelector('#stop').addEventListener('click', stopPlayback);
  document.querySelector('#clear').addEventListener('click', () => {
    cancelVoiceDictation();
    stopPlayback();
    messageInput.value = '';
    knownSignCard.hidden = true;
    currentLetter.textContent = '—';
    statusText.textContent = 'Écris un message pour commencer.';
    progressText.textContent = 'Champ effacé.';
    messageInput.focus();
  });
  speedInput.addEventListener('input', () => {
    speedValue.value = `${Number(speedInput.value).toFixed(2).replace('.', ',')}×`;
    speedValue.textContent = speedValue.value;
  });
  messageInput.addEventListener('keydown', event => {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
      event.preventDefault();
      playMessage();
    } else if (event.key === 'Escape') {
      stopPlayback();
    }
  });

  voiceStatus.textContent = 'Google Speech-to-Text : configure le projet Google Cloud, puis autorise le microphone.';
}

// Ajouter une respiration, de petits mouvements de tête et des clignements naturels.
function updateIdleMotion(elapsed) {
  if (!headRig) return;

  headRig.group.rotation.y = Math.sin(elapsed * 0.42) * 0.018;
  headRig.group.rotation.x = Math.sin(elapsed * 0.68) * 0.006;

  if (elapsed >= headRig.nextBlinkAt) {
    headRig.blinkStartedAt = elapsed;
    const interval = 3.8 + (0.5 + Math.sin(elapsed * 0.81) * 0.5) * 1.8;
    headRig.nextBlinkAt = elapsed + interval;
  }

  let blink = 0;
  if (headRig.blinkStartedAt !== null) {
    const blinkProgress = (elapsed - headRig.blinkStartedAt) / 0.18;
    if (blinkProgress <= 1) blink = Math.sin(blinkProgress * Math.PI);
    else headRig.blinkStartedAt = null;
  }
  for (const eye of headRig.eyes) eye.scale.y = 1 - blink * 0.92;
}

// Dessiner chaque image et faire vivre le buste sans perturber les gestes.
function startRendering() {
  const clock = new THREE.Clock();
  renderer.setAnimationLoop(() => {
    const elapsed = clock.getElapsedTime();
    if (torso) {
      const breathing = 1 + Math.sin(elapsed * 1.4) * 0.0025;
      torso.scale.y = breathing;
      torso.position.y = 0.85 * (1 - breathing);
    }
    updateIdleMotion(elapsed);
    controls.update();
    renderer.render(scene, camera);
  });
}

try {
  initializeScene();
  startRendering();
  loading.classList.add('is-hidden');
} catch (error) {
  console.error('Upper-body avatar rendering failed:', error);
  loading.classList.add('is-hidden');
  errorPanel.hidden = false;
  errorDetail.textContent = error instanceof Error ? error.message : String(error);
}
