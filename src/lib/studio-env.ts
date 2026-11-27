import * as THREE from 'three';

/**
 * Builds a high-contrast architectural studio + iridescent horizon environment texture
 * via PMREMGenerator so liquid-chrome and dichroic glass materials reflect
 * crisp dark/bright studio ribbons, cerulean sky, and vibrant coral/cyan highlights.
 */
export function createStudioEnvironment(
  renderer: THREE.WebGLRenderer,
  darkMode: boolean
): { envMap: THREE.Texture; skyTexture: THREE.Texture } {
  const width = 1024;
  const height = 512;

  // 1. Equirectangular reflection map (high contrast for rich metallic liquid chrome)
  const envCanvas = document.createElement('canvas');
  envCanvas.width = width;
  envCanvas.height = height;
  const ectx = envCanvas.getContext('2d')!;

  const envGrad = ectx.createLinearGradient(0, 0, 0, height);
  if (darkMode) {
    envGrad.addColorStop(0.0, '#071436');
    envGrad.addColorStop(0.28, '#1a4ba0');
    envGrad.addColorStop(0.49, '#5aeaff');
    envGrad.addColorStop(0.52, '#ff7bc4');
    envGrad.addColorStop(0.72, '#10285a');
    envGrad.addColorStop(1.0, '#040a1c');
  } else {
    envGrad.addColorStop(0.0, '#3ab8ff');
    envGrad.addColorStop(0.26, '#c2ecff');
    envGrad.addColorStop(0.48, '#fffaf2');
    envGrad.addColorStop(0.52, '#ffb899');
    envGrad.addColorStop(0.66, '#76cbff');
    envGrad.addColorStop(1.0, '#2a588c');
  }
  ectx.fillStyle = envGrad;
  ectx.fillRect(0, 0, width, height);

  // Dark studio negative-space flags so chrome shows crisp metallic depth
  ectx.fillStyle = darkMode ? 'rgba(4, 10, 28, 0.85)' : 'rgba(28, 56, 98, 0.55)';
  ectx.fillRect(40, 80, 75, 290);
  ectx.fillRect(480, 90, 65, 280);
  ectx.fillRect(830, 70, 80, 300);

  // Bright studio softbox ribbons & neon accents
  const ribbons: Array<[number, number, number, number, string]> = darkMode
    ? [
        [140, 30, 150, 200, 'rgba(75, 245, 255, 0.96)'],
        [330, 18, 120, 180, 'rgba(255, 255, 255, 0.98)'],
        [590, 45, 190, 190, 'rgba(255, 110, 200, 0.95)'],
        [930, 60, 75, 175, 'rgba(255, 235, 140, 0.92)'],
      ]
    : [
        [145, 28, 155, 195, 'rgba(255, 255, 255, 0.98)'],
        [335, 16, 125, 175, 'rgba(255, 248, 235, 0.98)'],
        [585, 42, 185, 185, 'rgba(95, 228, 255, 0.92)'],
        [930, 65, 75, 170, 'rgba(255, 155, 185, 0.90)'],
      ];

  for (const [x, y, w, h, color] of ribbons) {
    ectx.save();
    ectx.filter = 'blur(8px)';
    ectx.fillStyle = color;
    ectx.fillRect(x, y, w, h);
    ectx.restore();
  }

  const equirect = new THREE.CanvasTexture(envCanvas);
  equirect.mapping = THREE.EquirectangularReflectionMapping;
  equirect.colorSpace = THREE.SRGBColorSpace;

  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const envRT = pmrem.fromEquirectangular(equirect);
  pmrem.dispose();
  equirect.dispose();

  // 2. Clean radiant sky backdrop texture (soft & seamless without dark bounce rectangles)
  const skyCanvas = document.createElement('canvas');
  skyCanvas.width = 512;
  skyCanvas.height = 512;
  const sctx = skyCanvas.getContext('2d')!;
  const sgrad = sctx.createLinearGradient(0, 0, 0, 512);
  if (darkMode) {
    sgrad.addColorStop(0.0, '#102458');
    sgrad.addColorStop(0.38, '#2864b8');
    sgrad.addColorStop(0.50, '#5aeaff');
    sgrad.addColorStop(0.55, '#ff88c8');
    sgrad.addColorStop(0.75, '#19356e');
    sgrad.addColorStop(1.0, '#0a1533');
  } else {
    sgrad.addColorStop(0.0, '#6cd8ff');
    sgrad.addColorStop(0.34, '#e6f7ff');
    sgrad.addColorStop(0.49, '#fff9f0');
    sgrad.addColorStop(0.55, '#ffd0b8');
    sgrad.addColorStop(0.74, '#cbeeff');
    sgrad.addColorStop(1.0, '#d8ecfa');
  }
  sctx.fillStyle = sgrad;
  sctx.fillRect(0, 0, 512, 512);

  const skyTexture = new THREE.CanvasTexture(skyCanvas);
  skyTexture.mapping = THREE.EquirectangularReflectionMapping;
  skyTexture.colorSpace = THREE.SRGBColorSpace;

  return { envMap: envRT.texture, skyTexture };
}
