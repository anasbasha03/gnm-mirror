// Shared by the local renderer and the TouchDesigner network. No version line, no uniforms:
// the host declares samplers through the macros MESH_P, MESH_N, MESH_OLD, BIND_A, BIND_B, BIND_C, STATE, MOTION.
// Units: metres. +x image right, +y up, +z toward the viewer.

const int MESH_W = 256;
const int SKIN = 0, FEATURE = 1, IRIS = 2, SCLERA = 3, TEETH = 4, SHOULDER = 5;
const vec3 HEAD_C = vec3(0.0, 0.285, 0.02);

float hash1(float n) { return fract(sin(n * 12.9898) * 43758.5453); }
vec3 hash3(float n) { return fract(sin(vec3(n, n + 1.31, n + 2.77) * vec3(12.9898, 78.233, 37.719)) * 43758.5453); }
ivec2 meshTexel(float index) { int i = int(index + 0.5); return ivec2(i % MESH_W, i / MESH_W); }
float ease(float t) { t = clamp(t, 0.0, 1.0); return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }

// Divergence-free drift: every component depends only on the other axes.
vec3 drift(vec3 p, float t) {
    vec3 a = sin(p.yzx * 17.0 + vec3(0.0, 2.1, 4.2) + t * vec3(0.53, 0.41, 0.47));
    vec3 b = cos(p.zxy * 31.0 + vec3(1.3, 3.7, 0.4) - t * vec3(0.71, 0.63, 0.59));
    vec3 c = sin(p.yzx * 67.0 + vec3(5.1, 0.9, 2.6) + t * vec3(1.1, 0.9, 1.3));
    return a * 0.55 + b * 0.35 + c * 0.16;
}

// Folded translucent sheets: flat ribbons pushed through a chain of smooth warps. Where a fold
// turns over, particles pile up into the bright creases of the reference cloud.
vec3 cloudPoint(float seed, float t, float side, out float heat) {
    vec3 h = hash3(seed * 917.0 + 3.0);
    vec3 g = hash3(seed * 331.0 + 71.0);
    float sheet = floor(g.x * 7.0);
    float u = h.x * 2.0 - 1.0, v = h.y * 2.0 - 1.0;
    vec3 p;
    if (sheet < 3.0) {                 // heavy lobe, low on the left
        float a = u * 2.4 + 0.6 * sheet;
        p = vec3(-0.070 + 0.125 * sin(a) + 0.03 * v, 0.170 + 0.100 * v - 0.035 * cos(a * 1.3), 0.085 * cos(a) + 0.02 * sheet);
        heat = 0.95 - 0.35 * abs(v);
    } else if (sheet < 5.0) {          // ribbon climbing to the right
        p = vec3(0.02 + 0.21 * u, 0.235 + 0.10 * u + 0.075 * v, 0.07 * sin(u * 3.0 + sheet));
        heat = 0.52 - 0.22 * u;
    } else if (sheet < 6.0) {          // faint upper wisps
        p = vec3(0.075 + 0.17 * u, 0.375 + 0.055 * v + 0.03 * sin(u * 5.0), 0.09 * v);
        heat = 0.14 + 0.12 * h.z;
    } else {                           // loose haze over the whole frame
        p = vec3(0.30 * u, 0.235 + 0.21 * v, 0.16 * (h.z * 2.0 - 1.0));
        heat = 0.30 + 0.25 * h.z;
    }
    float s = t * 0.42;
    p += 0.050 * sin(p.yzx * 13.0 + vec3(0.3, 1.9, 4.0) + s * vec3(0.60, 0.47, 0.53));
    p += 0.027 * sin(p.zxy * 27.0 + vec3(2.2, 0.7, 3.1) - s * vec3(0.83, 0.71, 0.92));
    p += 0.013 * sin(p.yzx * 55.0 + vec3(1.1, 4.4, 0.2) + s * vec3(1.20, 1.05, 1.31));
    vec3 grain = hash3(seed * 53.0 + 9.0) + hash3(seed * 97.0 + 5.0) - 1.0;
    p += grain * mix(0.003, 0.050, g.y * g.y * g.y);
    p.x *= side;                       // the heavy lobe stays on screen left when the picture is mirrored
    return p;
}

// Tiny fixed offset along the normal; almost none on lips, lids and teeth.
float skinLift(int material, float seed) {
    return (material == SKIN || material == SHOULDER ? 0.0005 : 0.00008) * (hash1(seed * 211.0) - 0.3);
}

struct Surface { vec3 p; vec3 n; vec3 old; };
vec3 meshLerp(sampler2D m, vec4 a, vec4 b) {
    return (1.0 - b.x - b.y) * texelFetch(m, meshTexel(a.x), 0).xyz + b.x * texelFetch(m, meshTexel(a.y), 0).xyz
         + b.y * texelFetch(m, meshTexel(a.z), 0).xyz;
}
vec3 normalAt(vec4 a, vec4 b) { return normalize(meshLerp(MESH_N, a, b) + vec3(0.0, 0.0, 1e-6)); }
Surface surfaceAt(vec4 a, vec4 b) {
    Surface s;
    s.p = meshLerp(MESH_P, a, b);
    s.old = meshLerp(MESH_OLD, a, b);
    s.n = normalAt(a, b);
    return s;
}

// Palette, already linear light. The local renderer takes it from mirror/look.py, where it can be changed while it runs.
#ifdef LOOK
uniform vec3 uBlue, uAzure, uCyan, uViolet, uOrchid, uPale, uIris, uPupil;
uniform vec4 uFace;             // brightness of the face, of its outline, strength of the skin marks, brightness of neck and shoulders
uniform vec4 uEyes;             // brightness of the iris and of the white, radius of the pupil, brightness of the teeth
#define BLUE uBlue
#define AZURE uAzure
#define CYAN uCyan
#define VIOLET uViolet
#define ORCHID uOrchid
#define PALE uPale
#define IRIS_TINT uIris
#define PUPIL uPupil
#define FACE uFace
#define EYES uEyes
#else
const vec3 BLUE   = vec3(0.0176, 0.1221, 1.0000);
const vec3 CYAN   = vec3(0.0000, 0.7305, 1.0000);
const vec3 VIOLET = vec3(0.3005, 0.0865, 1.0000);
const vec3 ORCHID = vec3(0.7835, 0.1559, 1.0000);
const vec3 AZURE  = vec3(0.0060, 0.5000, 1.0000);
const vec3 PALE   = vec3(0.7011, 0.9387, 1.0000);
const vec3 IRIS_TINT = vec3(0.0045, 0.557625, 1.0000);
const vec3 PUPIL  = vec3(0.0);
const vec4 FACE = vec4(1.0), EYES = vec4(1.0, 1.0, 0.46, 1.0);
#endif

// Slowly wandering axis that separates the cyan side from the magenta side.
vec3 lightAxis(float t) {
    float a = 0.95 + 0.85 * sin(t * 0.30) + 0.25 * sin(t * 0.117);
    return normalize(vec3(cos(a) * 0.95, sin(a), 0.25));
}

vec3 cloudColour(float heat, vec3 p) {
    vec3 c = mix(BLUE * 0.55, VIOLET * 0.75, smoothstep(0.10, 0.42, heat));
    c = mix(c, ORCHID, smoothstep(0.45, 0.95, heat));
    return c * mix(0.30, 0.80, smoothstep(0.1, 0.95, heat));
}

float bodyFade(vec3 p) { return smoothstep(0.185, 0.055, abs(p.x)) * smoothstep(0.02, 0.105, p.y); }

// `mark` is the light and dark of the participant's own skin: 4 + stops, or 0 when nothing is known.
vec3 surfaceColour(vec3 p, vec3 n, vec3 v, float cavity, float accent, float mark, int material, float seed, float t) {
    vec3 axis = lightAxis(t);
    float ndv = clamp(dot(n, v), 0.0, 1.0);
    float rim = pow(1.0 - ndv, 2.3);
    vec3 d = normalize(p - HEAD_C);
    float side = dot(normalize(d * 0.75 + n * 0.55), axis);
    vec3 cool = mix(BLUE, AZURE, smoothstep(0.05, 0.80, side));
    vec3 warm = mix(VIOLET, ORCHID, smoothstep(0.05, 0.80, -side));
    vec3 tint = mix(warm, cool, smoothstep(-0.10, 0.52, side));

    float ridge = clamp(-cavity, 0.0, 1.0), hollow = clamp(cavity, 0.0, 1.0);
    vec3 key = normalize(vec3(-axis.x * 0.30 + 0.05, 0.42, 0.78));
    vec3 graze = normalize(vec3(axis.x * 0.9, axis.y * 0.35 + 0.1, 0.32));
    float diffuse = clamp(dot(n, key), 0.0, 1.0);
    float skim = pow(clamp(dot(n, graze), 0.0, 1.0), 2.5);
    float gloss = pow(clamp(dot(n, normalize(key + v)), 0.0, 1.0), 26.0);

    vec3 deep = mix(tint, mix(VIOLET, BLUE, 0.45) * 0.8, 0.50);
    vec3 c = deep * (0.036 + 0.105 * diffuse * diffuse);
    c += tint * skim * 0.135;
    c += tint * rim * 0.62 * FACE.y;
    c += mix(tint, PALE, 0.16) * smoothstep(0.12, 0.95, ridge) * (0.05 + 0.52 * max(diffuse * diffuse, skim));
    c += mix(tint, PALE, 0.22) * gloss * 0.32 * smoothstep(0.35, 0.75, seed);
    c *= 1.0 - 0.60 * smoothstep(0.12, 0.95, hollow) * (1.0 - 0.6 * rim);
    float known = step(0.5, mark), stops = (mark - 4.0) * known * FACE.z;
    if (known > 0.5) {                                      // the participant's own skin: softly and evenly lit, so its darks can be read
        float soft_light = 0.5 + 0.5 * dot(n, key), face = smoothstep(-0.02, 0.05, p.z);
        vec3 lit = mix(tint, PALE, 0.14) * (0.10 + 0.90 * soft_light * soft_light) * (1.0 - 0.18 * hollow) * 0.660;
        lit += tint * skim * 0.10 + mix(tint, PALE, 0.30) * gloss * 0.16;
        lit += mix(tint, PALE, 0.16) * smoothstep(0.12, 0.95, ridge) * 0.14 * max(diffuse * diffuse, skim);
        lit *= exp2(clamp(1.35 * stops + 0.10, -2.2, 0.9));
        c = mix(c, lit + tint * rim * 0.62 * FACE.y, face);
    }
    if (material == FEATURE) c += mix(tint, PALE, 0.25) * accent * accent * mix(0.30, 0.10, known);        // eyelid margins

    if (material == IRIS) {                                 // dark pupil, bright ring, dark edge: the direction of the look reads at a glance
        float inner = smoothstep(EYES.z - 0.06, EYES.z + 0.06, accent);
        float ring = inner * (1.0 - 0.75 * smoothstep(0.84, 0.97, accent));
        c = IRIS_TINT * (0.015 + 0.42 * ring * (0.55 + 0.45 * smoothstep(0.5, 0.8, accent))) * EYES.x;
        c += PUPIL * 0.50 * (1.0 - inner);
        c += PALE * pow(clamp(dot(n, normalize(vec3(-0.22, 0.30, 1.0))), 0.0, 1.0), 260.0) * 1.6;            // the glint that makes an eye look alive
    }
    else if (material == SCLERA) c = mix(tint, PALE, 0.45) * (0.32 + 0.30 * diffuse) * (1.0 - 0.55 * smoothstep(0.0, 0.55, n.y)) * EYES.y;    // shaded by the upper lid
    else if (material == TEETH) {
        // accent: 0 middle of the tooth ... 1 its side. cavity: 0 biting edge ... 1 root, + 2 in the lower row.
        float lower = step(1.5, cavity), up = cavity - 2.0 * lower;
        float corner = accent + 0.20 * smoothstep(0.22, 0.0, up) + 0.10 * smoothstep(0.55, 1.0, up);           // rounded corners
        float shape = (1.0 - 0.32 * accent * accent) * (1.0 - 0.95 * smoothstep(0.64, 0.92, corner));
        shape *= mix(smoothstep(0.02, 0.12, up), 0.80 * smoothstep(0.14, 0.40, up), lower);                    // upper edge; its shadow on the lower row
        c = mix(tint, PALE, 0.42) * (0.32 + 1.00 * diffuse) * shape;
        c = mix(c, mix(VIOLET, ORCHID, 0.55) * (0.05 + 0.16 * diffuse), step(accent, -0.5));                   // gums
        c *= EYES.w;
    }
    // Neck base and shoulders are one dim surface: only their upper edge catches light, fading into dust.
    float body = material == IRIS || material == TEETH ? 0.0 : smoothstep(0.185, 0.135, p.y);
    float fade = bodyFade(p);
    vec3 slope = tint * (0.010 + 0.62 * rim * rim) * fade * (0.55 + 0.9 * step(0.6, seed));
    c = mix(c * FACE.x, slope * mix(FACE.y, 1.0, 0.5) * FACE.w, body);
    return c;
}
