// Look of one particle, shared by every host. Returns false when nothing should be drawn.
// `at` is the world position, `clip` the clip position with the presentation mirror applied.
uniform sampler2D uDepth;       // view depth of the posed head, metres
uniform mat4 uView, uProj;
uniform vec4 uTime;             // time, gather seconds (<0 none), point size in pixels, brightness
uniform vec4 uScreen;           // width, height, mirror (-1 or 1), surface particle count
uniform vec2 uLiveMesh;         // has mesh, settled (surface particles sit exactly on the skin)
uniform vec3 uEye;              // viewer position
uniform float uHold;            // see simulate.glsl
#ifdef LOOK
uniform vec4 uGrain;            // particle size, avatar size, brightness of the dust, and of the skin particles when only a share of them is drawn
uniform float uShare;           // share of the skin particles that is drawn
uniform float uDrift;           // clock of the wandering colours
#define COLOUR_CLOCK uDrift
#else
#define COLOUR_CLOCK uTime.x
#endif

float energy(float size) { return size * size * (size < 1.6 ? 1.0 : 0.42); }       // light of one particle, see points.frag

bool particle(int id, out vec3 world, out vec4 clip, out vec3 colour, out float size) {
    ivec2 at = ivec2(id % PARTICLE_W, id / PARTICLE_W);
    world = vec3(0.0); clip = vec4(0.0); colour = vec3(0.0); size = 1.0;
    bool resting = (id & 1) == 1 && id < int(uScreen.w);
    if (resting && uHold >= 1.0) return false;
#ifdef LOOK
    if (id < int(uScreen.w) && float(uint(id) * 2654435769u) * 2.3283064e-10 > uShare) return false;                  // evenly thinned out
#endif
    vec4 a = texelFetch(BIND_A, at, 0), b = texelFetch(BIND_B, at, 0);
    bool dust = id >= int(uScreen.w), settled = !dust && uLiveMesh.y > 0.5;
    vec3 n = vec3(0.0, 0.0, 1.0);
    if (!dust && uLiveMesh.x > 0.5) n = normalAt(a, b);
    if (settled && n.z < -0.30) return false;                           // far side of the head
    vec4 s = settled ? vec4(meshLerp(MESH_P, a, b) + n * skinLift(int(a.w), b.w), 1.0) : texelFetch(STATE, at, 0);
    if (settled && dot(n, uEye - s.xyz) < 0.0) return false;
    vec4 m = settled ? vec4(0.0) : texelFetch(MOTION, at, 0), extra = texelFetch(BIND_C, at, 0);
    float seed = b.w, t = uTime.x;
    int material = int(a.w);

    world = s.xyz;
    vec4 eye = uView * vec4(s.xyz, 1.0);
    clip = uProj * eye;
    clip.x *= uScreen.z;
    size = uTime.z;
    float lock = dust ? 0.0 : s.w;
    vec2 uv = clip.xy / max(clip.w, 1e-4) * 0.5 + 0.5;
    float front = texelFetch(uDepth, ivec2(clamp(uv, 0.0, 0.9999) * vec2(textureSize(uDepth, 0))), 0).r;
    if (front <= 0.0) front = 100.0;                                    // empty background

    if (!dust) {
        vec3 cloud = cloudColour(m.w, s.xyz) * 0.55 * min(b.z, 1.2);
        if (lock > 0.0 && uLiveMesh.x > 0.5) {
            vec3 v = normalize(uEye - s.xyz);
            vec3 skin = surfaceColour(s.xyz * vec3(uScreen.z, 1.0, 1.0), n * vec3(uScreen.z, 1.0, 1.0), v * vec3(uScreen.z, 1.0, 1.0), extra.x, extra.y, extra.w, material, seed, COLOUR_CLOCK) * b.z;
            float haze = uTime.y < 0.0 ? smoothstep(0.0, 0.5, -uTime.y) : 1.0 - smoothstep(0.45, 1.10, uTime.y);
            vec3 mist = mix(ORCHID, mix(VIOLET, BLUE, 0.35), smoothstep(-0.05, 0.07, s.x * uScreen.z + 0.25 * (s.y - 0.29))) * 0.20 * b.z;
            skin = mix(skin, mist * mix(1.0, bodyFade(s.xyz), smoothstep(0.17, 0.12, s.y) * lock) + skin * 0.55, haze);
            cloud *= mix(1.0, bodyFade(s.xyz), smoothstep(0.17, 0.12, s.y) * smoothstep(0.0, 0.4, lock));
            float tolerance = material == SKIN || material == SHOULDER ? 0.0045 : (material == FEATURE ? 0.0030 : 0.0011);
            float hidden = max(smoothstep(tolerance, tolerance * 2.0, -eye.z - front), smoothstep(0.08, -0.06, dot(n, v)));
            skin *= 1.0 - hidden * (uTime.y < 0.0 ? smoothstep(0.02, 0.25, lock) : smoothstep(0.35, 0.92, lock));
            colour = mix(cloud, skin, smoothstep(0.15, 0.95, lock));
        } else colour = cloud;
        size *= material == TEETH || material == SCLERA || material == IRIS ? 0.92 : 0.85 + 0.45 * seed;
    } else {
        float kind = hash3(seed * 613.0 + 17.0).x;
        if (kind < 0.12) {
            colour = mix(VIOLET, PALE, seed) * 0.42 * (0.55 + 0.45 * sin(t * (0.5 + seed) + seed * 40.0));
            size *= 1.0 + 0.8 * step(0.86, seed);
        } else if (s.w > 0.0) {
            float side = dot(normalize((s.xyz - HEAD_C) * vec3(uScreen.z, 1.0, 1.0)), lightAxis(COLOUR_CLOCK));
            colour = mix(mix(VIOLET, ORCHID, 0.45), mix(BLUE, CYAN, 0.45), smoothstep(-0.25, 0.35, side));
            float age = clamp(s.w / max(m.w, 1e-3), 0.0, 1.0);
            colour *= 0.85 * smoothstep(0.0, 0.45, age) * smoothstep(1.0, 0.9, age);
            colour *= 1.0 - smoothstep(0.004, 0.012, -eye.z - front);
        } else colour = cloudColour(m.w, s.xyz) * 0.62;
        size *= 0.8 + 0.7 * seed * seed;
    }
    colour *= uTime.w * (dust ? 1.0 : resting ? 1.0 - uHold : 1.0 + 0.8 * uHold);
    size = size * uScreen.y / 1080.0 * 1.09 / max(-eye.z, 0.2);
#ifdef LOOK
    colour *= dust ? uGrain.z : uGrain.w;
    float usual = max(size, 1.0);
    size *= uGrain.x * uGrain.y;
    if (uGrain.x * uGrain.y != 1.0) colour *= energy(usual) * uGrain.y * uGrain.y / energy(max(size, 1.0));          // larger, not brighter
#endif
    size = max(size, 1.0);
    return max(colour.r, max(colour.g, colour.b)) >= 0.0008 && s.y > -1.0;
}
