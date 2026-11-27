import * as THREE from 'three';
import { FilesetResolver, FaceLandmarker, type FaceLandmarkerResult } from '@mediapipe/tasks-vision';
import { buildFaceTriangulation } from './face-triangulation';
import { createStudioEnvironment } from './studio-env';

export type MirrorMode = 'chrome' | 'glass' | 'prism';
export type MirrorStatus = 'idle' | 'loading' | 'live' | 'denied';

export interface MirrorController {
  enableCamera(): Promise<void>;
  disableCamera(): void;
  setMode(mode: MirrorMode): void;
  setTheme(dark: boolean): void;
  dispose(): void;
}

const WASM_CDN = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm';
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

export function mountMirrorScene(
  container: HTMLElement,
  callbacks: {
    onStatus?: (status: MirrorStatus) => void;
    onFaceDetected?: (detected: boolean) => void;
  } = {}
): MirrorController {
  let darkMode = window.matchMedia?.('(prefers-color-scheme: dark)').matches ?? false;
  let currentMode: MirrorMode = 'chrome';
  let disposed = false;

  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(container.clientWidth, container.clientHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(
    38,
    container.clientWidth / Math.max(container.clientHeight, 1),
    0.1,
    100
  );
  camera.position.set(0, 0.16, 5.45);

  // Studio environment
  let envBundle = createStudioEnvironment(renderer, darkMode);
  scene.environment = envBundle.envMap;
  scene.background = envBundle.skyTexture;

  // Lighting
  const hemiLight = new THREE.HemisphereLight(0xffffff, 0x99d8ff, 1.35);
  scene.add(hemiLight);

  const keyLight = new THREE.DirectionalLight(0xffffff, 2.8);
  keyLight.position.set(2.5, 4.2, 4.5);
  scene.add(keyLight);

  const rimLightA = new THREE.PointLight(0x4deeea, 6.0, 18);
  rimLightA.position.set(-3.2, 1.5, 2.0);
  scene.add(rimLightA);

  const rimLightB = new THREE.PointLight(0xff77c8, 5.5, 18);
  rimLightB.position.set(3.2, -0.5, 2.2);
  scene.add(rimLightB);

  // Reflective liquid-chrome & iridescent materials
  const chromeMat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    metalness: 1.0,
    roughness: 0.035,
    iridescence: 1.0,
    iridescenceIOR: 1.48,
    iridescenceThicknessRange: [180, 620],
    clearcoat: 1.0,
    clearcoatRoughness: 0.03,
    envMapIntensity: 2.1,
    side: THREE.DoubleSide,
  });

  const glassMat = new THREE.MeshPhysicalMaterial({
    color: 0xeefbff,
    metalness: 0.12,
    roughness: 0.03,
    transmission: 0.88,
    thickness: 1.2,
    ior: 1.48,
    iridescence: 1.0,
    iridescenceIOR: 1.52,
    iridescenceThicknessRange: [260, 740],
    clearcoat: 1.0,
    envMapIntensity: 2.4,
    side: THREE.DoubleSide,
  });

  const prismWireMat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    metalness: 0.95,
    roughness: 0.08,
    iridescence: 1.0,
    iridescenceIOR: 1.75,
    iridescenceThicknessRange: [200, 800],
    wireframe: true,
    envMapIntensity: 2.6,
    side: THREE.DoubleSide,
  });

  // 1. Mirror Portal Architecture
  const portalGroup = new THREE.Group();
  portalGroup.position.y = 0.24;
  scene.add(portalGroup);

  const outerRim = new THREE.Mesh(new THREE.TorusGeometry(1.06, 0.085, 36, 128), chromeMat);
  outerRim.scale.set(1.0, 1.42, 1.0);
  portalGroup.add(outerRim);

  const haloRing = new THREE.Mesh(new THREE.TorusGeometry(1.56, 0.028, 24, 128), chromeMat);
  haloRing.rotation.set(0.85, 0.35, 0.25);
  portalGroup.add(haloRing);

  // Orbiting liquid-chrome droplets
  const droplets: Array<{ mesh: THREE.Mesh; radius: number; speed: number; phase: number; ampY: number }> = [];
  const dropGeo = new THREE.SphereGeometry(1, 32, 32);
  const dropConfigs = [
    { size: 0.12, radius: 1.68, speed: 0.7, phase: 0.0, ampY: 0.35 },
    { size: 0.085, radius: 1.48, speed: -0.9, phase: 2.1, ampY: 0.45 },
    { size: 0.065, radius: 1.85, speed: 0.55, phase: 4.0, ampY: 0.25 },
    { size: 0.095, radius: 1.32, speed: 1.05, phase: 1.1, ampY: 0.52 },
  ];
  for (const cfg of dropConfigs) {
    const m = new THREE.Mesh(dropGeo, chromeMat);
    m.scale.setScalar(cfg.size);
    portalGroup.add(m);
    droplets.push({ mesh: m, ...cfg });
  }

  // Backing refractive live-video / mirror membrane inside the portal arch
  const videoEl = document.createElement('video');
  videoEl.playsInline = true;
  videoEl.muted = true;
  videoEl.autoplay = true;

  const videoTexture = new THREE.VideoTexture(videoEl);
  videoTexture.colorSpace = THREE.SRGBColorSpace;
  videoTexture.minFilter = THREE.LinearFilter;
  videoTexture.magFilter = THREE.LinearFilter;

  const membraneUniforms = {
    uTime: { value: 0 },
    uVideo: { value: videoTexture },
    uHasVideo: { value: 0.0 },
    uDark: { value: darkMode ? 1.0 : 0.0 },
    uShowFeed: { value: 0.0 },
    uHead: { value: new THREE.Vector2(0, 0) },
  };

  const membraneMat = new THREE.ShaderMaterial({
    transparent: true,
    side: THREE.DoubleSide,
    uniforms: membraneUniforms,
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vNormal;
      uniform float uTime;
      uniform vec2 uHead;
      void main() {
        vUv = uv;
        vec3 p = position;
        float dist = length(uv - 0.5);
        p.z += sin(dist * 14.0 - uTime * 2.4) * 0.035;
        p.z += sin(p.x * 3.5 + uTime * 1.4 + uHead.x * 2.0) * 0.025;
        vNormal = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
      }
    `,
    fragmentShader: `
      varying vec2 vUv;
      varying vec3 vNormal;
      uniform float uTime;
      uniform sampler2D uVideo;
      uniform float uHasVideo;
      uniform float uDark;
      uniform float uShowFeed;
      uniform vec2 uHead;

      vec3 thinFilm(float t) {
        return 0.55 + 0.45 * cos(6.28318 * (t + vec3(0.0, 0.33, 0.67)));
      }

      void main() {
        vec2 centered = vUv - 0.5;
        float r = length(centered);
        float ripple = sin(r * 16.0 - uTime * 2.4) * 0.015;
        vec2 dir = r > 0.001 ? centered / r : vec2(0.0);

        // Mirror horizontally so left looks left
        vec2 vidUv = vec2(1.0 - vUv.x, vUv.y) + dir * ripple + uHead * 0.03;

        vec3 base = uDark > 0.5
          ? mix(vec3(0.08, 0.25, 0.65), vec3(0.22, 0.85, 0.98), 0.5 + 0.5 * sin(r * 6.0 - uTime))
          : mix(vec3(0.76, 0.94, 1.0), vec3(1.0, 0.84, 0.78), 0.5 + 0.5 * cos(r * 6.0 - uTime));

        vec3 irid = thinFilm(r * 1.3 - uTime * 0.14 + uHead.x * 0.25);

        if (uHasVideo > 0.5 && uShowFeed > 0.5) {
          // Chromatic dispersion around edges of the visitor's mirrored face
          float disp = 0.008 + 0.02 * smoothstep(0.15, 0.5, r);
          float camR = texture2D(uVideo, clamp(vidUv + dir * disp, 0.01, 0.99)).r;
          float camG = texture2D(uVideo, clamp(vidUv, 0.01, 0.99)).g;
          float camB = texture2D(uVideo, clamp(vidUv - dir * disp, 0.01, 0.99)).b;
          vec3 cam = vec3(camR, camG, camB);
          // Blend live mirrored reflection with iridescent glass shimmer
          base = mix(cam * mix(vec3(1.0), irid * 1.15, 0.26), base * irid, smoothstep(0.32, 0.5, r) * 0.65);
        } else {
          base = mix(base, irid, 0.58);
        }

        float edgeFade = 1.0 - smoothstep(0.45, 0.5, r);
        gl_FragColor = vec4(base, edgeFade * (uShowFeed > 0.5 ? 0.92 : 0.42));
      }
    `,
  });

  const membrane = new THREE.Mesh(new THREE.CircleGeometry(1.02, 72), membraneMat);
  membrane.scale.set(1.0, 1.42, 1.0);
  membrane.position.z = -0.18;
  portalGroup.add(membrane);

  // Reflective liquid floor plane
  const floorMat = new THREE.MeshPhysicalMaterial({
    color: darkMode ? 0x163875 : 0xdaf1ff,
    metalness: 0.78,
    roughness: 0.08,
    iridescence: 0.9,
    iridescenceIOR: 1.35,
    envMapIntensity: 1.5,
  });
  const floor = new THREE.Mesh(new THREE.CircleGeometry(14, 64), floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -1.68;
  scene.add(floor);

  // 2. Idle Morphing Liquid-Chrome Sculpture (indexed smooth sphere so normals stay glossy)
  const idleGeo = new THREE.SphereGeometry(0.66, 96, 96);
  const idleBasePos = new Float32Array(idleGeo.attributes.position.array);
  const idleSculpt = new THREE.Mesh(idleGeo, chromeMat);
  idleSculpt.position.set(0, 0.02, 0.08);
  portalGroup.add(idleSculpt);

  // 3. Live 468-Vertex MediaPipe 3D Face Mesh
  const faceGeo = new THREE.BufferGeometry();
  const facePositions = new Float32Array(468 * 3);
  const faceTargetPositions = new Float32Array(468 * 3);
  const faceUvs = new Float32Array(468 * 2);

  faceGeo.setAttribute('position', new THREE.BufferAttribute(facePositions, 3));
  faceGeo.setAttribute('uv', new THREE.BufferAttribute(faceUvs, 2));
  faceGeo.setIndex(new THREE.BufferAttribute(buildFaceTriangulation(), 1));

  const faceMesh = new THREE.Mesh(faceGeo, chromeMat);
  faceMesh.visible = false;
  portalGroup.add(faceMesh);

  // Secondary holographic wireframe overlay for PRISM mode
  const faceWireMesh = new THREE.Mesh(faceGeo, prismWireMat);
  faceWireMesh.visible = false;
  faceWireMesh.scale.setScalar(1.015);
  portalGroup.add(faceWireMesh);

  // Tracking & Parallax State
  const pointer = { x: 0, y: 0 };
  const targetParallax = { x: 0, y: 0, z: 0 };
  const smoothParallax = { x: 0, y: 0, z: 0 };
  let smoothJawOpen = 0;

  let stream: MediaStream | null = null;
  let faceLandmarker: FaceLandmarker | null = null;
  let cameraActive = false;
  let faceActive = false;
  let lastVideoTime = -1;

  function onPointerMove(e: PointerEvent) {
    const nx = (e.clientX / Math.max(window.innerWidth, 1)) * 2 - 1;
    const ny = (e.clientY / Math.max(window.innerHeight, 1)) * 2 - 1;
    pointer.x = THREE.MathUtils.clamp(nx, -1, 1);
    pointer.y = THREE.MathUtils.clamp(ny, -1, 1);
  }
  window.addEventListener('pointermove', onPointerMove, { passive: true });

  function onResize() {
    if (disposed) return;
    const w = container.clientWidth;
    const h = Math.max(container.clientHeight, 1);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  }
  window.addEventListener('resize', onResize);

  function applyModeMaterials() {
    if (currentMode === 'chrome') {
      faceMesh.material = chromeMat;
      idleSculpt.material = chromeMat;
      faceWireMesh.visible = false;
      membraneUniforms.uShowFeed.value = 0.0;
    } else if (currentMode === 'glass') {
      faceMesh.material = glassMat;
      idleSculpt.material = glassMat;
      faceWireMesh.visible = false;
      membraneUniforms.uShowFeed.value = cameraActive ? 1.0 : 0.0;
    } else {
      faceMesh.material = glassMat;
      idleSculpt.material = prismWireMat;
      faceWireMesh.visible = faceMesh.visible;
      membraneUniforms.uShowFeed.value = cameraActive ? 0.65 : 0.0;
    }
  }

  function updateFaceGeometry(res: FaceLandmarkerResult) {
    const landmarks = res.faceLandmarks?.[0];
    if (!landmarks || landmarks.length < 468) {
      if (faceActive) {
        faceActive = false;
        callbacks.onFaceDetected?.(false);
      }
      faceMesh.visible = false;
      faceWireMesh.visible = false;
      idleSculpt.visible = true;
      return;
    }

    if (!faceActive) {
      faceActive = true;
      callbacks.onFaceDetected?.(true);
    }

    // Compute centroid & face span for stable centering + head parallax
    let cx = 0, cy = 0, cz = 0;
    let minX = 1, maxX = 0;
    for (let i = 0; i < 468; i++) {
      const lm = landmarks[i];
      cx += lm.x;
      cy += lm.y;
      cz += lm.z;
      if (lm.x < minX) minX = lm.x;
      if (lm.x > maxX) maxX = lm.x;
    }
    cx /= 468;
    cy /= 468;
    cz /= 468;
    const spanX = Math.max(maxX - minX, 0.08);

    // Head-tracked 3D window parallax (mirrored X so leaning left peeks right)
    targetParallax.x = THREE.MathUtils.clamp((0.5 - cx) * 2.6, -1.35, 1.35);
    targetParallax.y = THREE.MathUtils.clamp((0.5 - cy) * 1.9, -0.95, 0.95);
    targetParallax.z = THREE.MathUtils.clamp((spanX - 0.25) * 2.2, -0.55, 0.75);

    // Scale face uniformly to fit the floating mirror portal
    const scale = 1.65 / spanX;
    const aspect = videoEl.videoHeight > 0 ? videoEl.videoHeight / videoEl.videoWidth : 0.75;

    const uvAttr = faceGeo.attributes.uv as THREE.BufferAttribute;
    for (let i = 0; i < 468; i++) {
      const lm = landmarks[i];
      // Mirror X horizontally like a real mirror
      const vx = -(lm.x - cx) * scale;
      const vy = -(lm.y - cy) * scale * aspect;
      const vz = -(lm.z - cz) * scale * 1.25 + 0.16;

      const idx = i * 3;
      faceTargetPositions[idx] = vx;
      faceTargetPositions[idx + 1] = vy;
      faceTargetPositions[idx + 2] = vz;

      uvAttr.setXY(i, 1.0 - lm.x, 1.0 - lm.y);
    }
    uvAttr.needsUpdate = true;

    // Smooth vertex positions for buttery 60fps sculpting without webcam jitter
    const posAttr = faceGeo.attributes.position as THREE.BufferAttribute;
    const arr = posAttr.array as Float32Array;
    const lerpFactor = faceMesh.visible ? 0.42 : 1.0;
    for (let i = 0; i < arr.length; i++) {
      arr[i] += (faceTargetPositions[i] - arr[i]) * lerpFactor;
    }
    posAttr.needsUpdate = true;
    faceGeo.computeVertexNormals();

    // Read jawOpen blendshape to pulse orbiting droplets with expression
    const blend = res.faceBlendshapes?.[0]?.categories;
    const jaw = blend?.find((c) => c.categoryName === 'jawOpen')?.score ?? 0;
    smoothJawOpen += (jaw - smoothJawOpen) * 0.25;

    faceMesh.visible = true;
    faceWireMesh.visible = currentMode === 'prism';
    idleSculpt.visible = false;
  }

  const clock = new THREE.Clock();
  let rafId = 0;

  function animate() {
    if (disposed) return;
    rafId = requestAnimationFrame(animate);

    const t = clock.getElapsedTime();
    membraneUniforms.uTime.value = t;

    // Run MediaPipe FaceLandmarker when video has a fresh frame
    if (cameraActive && faceLandmarker && videoEl.readyState >= 2) {
      if (videoEl.currentTime !== lastVideoTime) {
        lastVideoTime = videoEl.currentTime;
        const result = faceLandmarker.detectForVideo(videoEl, performance.now());
        updateFaceGeometry(result);
      }
    }

    // Mouse/touch parallax fallback when no face is tracked
    if (!faceActive) {
      targetParallax.x = pointer.x * 0.95;
      targetParallax.y = -pointer.y * 0.65;
      targetParallax.z = 0;
      smoothJawOpen *= 0.92;
    }

    smoothParallax.x += (targetParallax.x - smoothParallax.x) * 0.08;
    smoothParallax.y += (targetParallax.y - smoothParallax.y) * 0.08;
    smoothParallax.z += (targetParallax.z - smoothParallax.z) * 0.08;

    membraneUniforms.uHead.value.set(smoothParallax.x, smoothParallax.y);

    // Off-axis window parallax camera motion
    camera.position.set(
      smoothParallax.x * 1.15,
      0.16 + smoothParallax.y * 0.85,
      5.45 - smoothParallax.z * 0.85
    );
    camera.lookAt(0, 0.12, 0);

    // Subtle portal & halo motion
    haloRing.rotation.z = 0.25 + t * 0.18 + smoothParallax.x * 0.15;
    haloRing.rotation.x = 0.85 + Math.sin(t * 0.6) * 0.12 + smoothParallax.y * 0.15;

    // Orbit droplets + react to expression (jawOpen)
    const expScale = 1.0 + smoothJawOpen * 0.45;
    for (const d of droplets) {
      const a = t * d.speed + d.phase;
      const r = d.radius * expScale;
      d.mesh.position.set(
        Math.cos(a) * r,
        Math.sin(t * 1.3 + d.phase) * d.ampY,
        Math.sin(a) * r * 0.58
      );
    }

    // Morph idle sculpture smoothly when visible
    if (idleSculpt.visible) {
      const posAttr = idleGeo.attributes.position as THREE.BufferAttribute;
      const arr = posAttr.array as Float32Array;
      for (let i = 0; i < arr.length; i += 3) {
        const bx = idleBasePos[i];
        const by = idleBasePos[i + 1];
        const bz = idleBasePos[i + 2];
        const wave =
          1.0 +
          0.16 * Math.sin(bx * 3.8 + t * 1.8) * Math.cos(by * 3.4 - t * 1.4) +
          0.08 * Math.sin(bz * 5.0 + t * 2.5);
        arr[i] = bx * wave;
        arr[i + 1] = by * 1.28 * wave;
        arr[i + 2] = bz * wave;
      }
      posAttr.needsUpdate = true;
      idleGeo.computeVertexNormals();
      idleSculpt.rotation.y = smoothParallax.x * 0.55 + Math.sin(t * 0.45) * 0.2;
      idleSculpt.rotation.x = -smoothParallax.y * 0.45;
    }

    renderer.render(scene, camera);
  }

  animate();

  return {
    async enableCamera() {
      if (cameraActive) return;
      callbacks.onStatus?.('loading');
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        videoEl.srcObject = stream;
        await videoEl.play();

        if (!faceLandmarker) {
          const vision = await FilesetResolver.forVisionTasks(WASM_CDN);
          faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: MODEL_URL, delegate: 'GPU' },
            runningMode: 'VIDEO',
            numFaces: 1,
            outputFaceBlendshapes: true,
            outputFacialTransformationMatrixes: true,
          });
        }

        cameraActive = true;
        membraneUniforms.uHasVideo.value = 1.0;
        applyModeMaterials();
        callbacks.onStatus?.('live');
      } catch {
        this.disableCamera();
        callbacks.onStatus?.('denied');
      }
    },

    disableCamera() {
      cameraActive = false;
      faceActive = false;
      lastVideoTime = -1;
      if (stream) {
        for (const track of stream.getTracks()) track.stop();
        stream = null;
      }
      videoEl.srcObject = null;
      membraneUniforms.uHasVideo.value = 0.0;
      faceMesh.visible = false;
      faceWireMesh.visible = false;
      idleSculpt.visible = true;
      applyModeMaterials();
      callbacks.onFaceDetected?.(false);
      callbacks.onStatus?.('idle');
    },

    setMode(mode: MirrorMode) {
      currentMode = mode;
      applyModeMaterials();
    },

    setTheme(dark: boolean) {
      darkMode = dark;
      membraneUniforms.uDark.value = dark ? 1.0 : 0.0;
      envBundle.envMap.dispose();
      envBundle.skyTexture.dispose();
      envBundle = createStudioEnvironment(renderer, darkMode);
      scene.environment = envBundle.envMap;
      scene.background = envBundle.skyTexture;
      floorMat.color.setHex(dark ? 0x163875 : 0xdaf1ff);
    },

    dispose() {
      disposed = true;
      cancelAnimationFrame(rafId);
      this.disableCamera();
      faceLandmarker?.close();
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('resize', onResize);
      envBundle.envMap.dispose();
      envBundle.skyTexture.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}
