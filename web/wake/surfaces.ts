import * as THREE from "three";

export function scalarAttribute(geometry: THREE.BufferGeometry, name: string) {
  const values = new Uint16Array(geometry.getAttribute("position").count);
  const attribute = new THREE.Uint16BufferAttribute(values, 1, true).setUsage(THREE.DynamicDrawUsage);
  geometry.setAttribute(name, attribute);
  return attribute;
}

// Each texel is a panel center. Storing high and low bytes in separate channels
// permits linear interpolation of 16-bit pressure on any WebGL 2 implementation.
export function panelTexture(rows: number, cols: number) {
  const pixels = new Uint8Array(rows*cols*2);
  const texture = new THREE.DataTexture(pixels, cols, rows, THREE.RGFormat);
  texture.magFilter = texture.minFilter = THREE.LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

export function loadMaterial(panel?: THREE.DataTexture, veins?: THREE.Texture) {
  return new THREE.ShaderMaterial({
    defines: {...(panel && {WING: 1}), ...(veins && {VEIN_ATLAS: 1})},
    side: THREE.DoubleSide, transparent: !!panel, depthWrite: !panel, forceSinglePass: true,
    uniforms: {panel: {value: panel ?? null}, atlas: {value: veins ?? null}},
    vertexShader: `
      varying vec3 eyeNormal, lightDir;
      varying float field;
      #ifdef WING
        attribute float bend;
        varying vec2 materialUV;
      #else
        attribute float pressure;
      #endif
      void main() {
        eyeNormal = normalMatrix * normal;
        lightDir = mat3(viewMatrix) * normalize(vec3(3.,5.,8.));
        #ifdef WING
          materialUV = uv;
          field = bend;
        #else
          field = pressure;
        #endif
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
      }`,
    fragmentShader: `
      varying vec3 eyeNormal, lightDir;
      varying float field;
      #ifdef WING
        uniform sampler2D panel, atlas;
        varying vec2 materialUV;
      #endif
      void main() {
        vec3 n = eyeNormal / max(length(eyeNormal), 1e-7);
        float matte = .62 + .38*max(0.,dot(gl_FrontFacing ? n : -n, lightDir));
        float p = field, d = 0.;
        vec4 tissue = vec4(0., 0., 0., 1.);
        #ifdef WING
          vec2 bytes = texture2D(panel, vec2(1.-materialUV.y, materialUV.x)).rg;
          p = dot(bytes, vec2(256.,1.))/257.;
          d = field;
          #ifdef VEIN_ATLAS
            tissue = texture2D(atlas, materialUV);
          #else
            tissue.a = .40;
          #endif
        #endif
        float uncolored = (1.-p)*(1.-d);
        vec3 color = vec3(p,0.,d) + vec3(uncolored*matte);
        gl_FragColor = vec4(mix(color, vec3(matte), tissue.r), tissue.a);
      }`,
  });
}
