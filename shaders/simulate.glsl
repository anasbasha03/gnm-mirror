// One step for one particle. STATE = xyz, lock (surface) or life (dust). MOTION = velocity, heat.
// uClock: time, dt, seconds since gathering began (<0 = not gathering), seconds since release (<0 = never)
// uDrive: screen side of the cloud (-1 mirrored, 1 not), has mesh, surface particle count, soft release (1 = tracking lost)
// uHold: 1 = every second skin particle rests, unseen, while there is only a cloud; 0 = all of them work
uniform vec4 uClock, uDrive;
uniform float uHold;

void simulate(int id, ivec2 at, out vec4 state, out vec4 motion) {
    vec4 s = texelFetch(STATE, at, 0), m = texelFetch(MOTION, at, 0);
    if (uHold >= 1.0 && uClock.y > 0.0 && (id & 1) == 1 && id < int(uDrive.z)) { state = s; motion = m; return; }
    vec4 a = texelFetch(BIND_A, at, 0), b = texelFetch(BIND_B, at, 0), extra = texelFetch(BIND_C, at, 0);
    float t = uClock.x, dt = uClock.y, gather = uClock.z, release = uClock.w;
    float seed = b.w, heat;
    vec3 r = hash3(seed * 613.0 + 17.0);
    bool dust = id >= int(uDrive.z);
    bool mesh = uDrive.y > 0.5;
    if (!dust && mesh && gather >= 0.0 && s.w >= 0.9999 && dt > 0.0) {      // settled on the skin: nothing else to work out
        Surface f = surfaceAt(a, b);
        state = vec4(f.p + f.n * skinLift(int(a.w), seed), 1.0);
        motion = vec4((f.p - f.old) / max(dt, 1e-3), m.w);
        return;
    }
    vec3 home = cloudPoint(seed, t, uDrive.x, heat);
    if (dt <= 0.0) { state = vec4(home, 0.0); motion = vec4(0.0, 0.0, 0.0, heat); return; }

    Surface f;
    f.p = home; f.n = vec3(0.0, 0.0, 1.0); f.old = home;
    if (mesh) f = surfaceAt(a, b);
    vec3 skinMove = (f.p - f.old) / max(dt, 1e-3);
    vec3 p = s.xyz, vel = m.xyz;

    if (!dust) {
        float lock = s.w;
        if (gather >= 0.0 && mesh) {
            // Loose folds -> bright oval -> nose and jaw -> eyes, lips, ears -> neck and shoulders.
            float late = extra.z;                                       // 0 centre of the face ... 1 shoulders
            float begin = late * 0.20 + 0.30 * r.x * r.x * r.x;
            float e = max(ease((gather - begin) / (0.40 + 0.26 * r.y)), lock);
            float pull = lock >= 0.9999 ? 1.0 : clamp((e - lock) / (1.0 - lock), 0.0, 1.0);
            vec3 q = f.p - HEAD_C;
            vec3 oval = HEAD_C + normalize(q + 1e-5) * mix(length(q), 1.0 / length(normalize(q + 1e-5) / vec3(0.080, 0.122, 0.098)), 0.85);
            float detail = smoothstep(0.22, 0.66, gather - 0.10 * late);
            vec3 goal = mix(int(a.w) == SHOULDER ? f.p : oval, f.p, detail);
            goal += f.n * skinLift(int(a.w), seed);
            p += (drift(p, t) * 0.055 + vel) * dt * (1.0 - e);
            vel *= exp(-3.0 * dt);
            p += cross(goal - p, vec3(0.0, 1.0, 0.25)) * (r.x - 0.35) * 5.0 * dt * 4.0 * e * (1.0 - e);
            p = mix(p, goal, pull);
            lock = e;
            if (e >= 0.9999) { p = goal; vel = skinMove; }
        } else {
            float since = max(release, 0.0) * (uDrive.w > 0.5 ? 0.62 : 1.0);
            float wait = (0.16 * r.x + 0.10 * extra.z) * (int(a.w) == SKIN || int(a.w) == SHOULDER ? 1.0 : 0.1);   // features go first
            float go = smoothstep(wait, wait + 0.10, since);
            if (lock > 0.0) {
                if (go < 1.0 && mesh) p += skinMove * dt * (1.0 - go);  // stay with the head until let go
                vel = mix(vel, f.n * (0.05 + 0.13 * r.y) + drift(f.p * 1.6, t) * 0.12, clamp(go * dt * 14.0, 0.0, 1.0));
                lock = max(lock - go * dt * (3.2 + 2.0 * r.z), 0.0);
            }
            float home_rate = 3.4 * smoothstep(0.15, 1.5, since) * go;
            p += (vel + drift(p, t) * 0.07 * go) * dt;
            vel *= exp(-2.2 * dt * go);
            p += (home - p) * (1.0 - exp(-home_rate * dt));
        }
        state = vec4(p, lock);
        motion = vec4(vel, heat);
        return;
    }

    // ---- free dust: a = binding of the spot it can break away from
    float kind = r.x;                                                   // <0.12 sky flecks, else halo and trails
    float life = s.w;
    if (kind < 0.12) {
        vec3 rest = vec3((r.y * 2.0 - 1.0) * 0.40, fract(r.z - t * (0.004 + 0.012 * seed)) * 0.46 + 0.02, (hash1(seed * 77.0) - 0.5) * 0.35);
        state = vec4(rest + drift(rest, t) * 0.012, 1.0);
        motion = vec4(0.0, 0.0, 0.0, 0.35 + 0.5 * r.y);
        return;
    }
    bool live = gather > 0.35 && mesh;
    if (life <= 0.0) {
        float roll = hash1(seed * 1713.0 + floor(t * 60.0) * 0.6180339);
        float speed = length(skinMove);
        vec3 away = live ? f.p - HEAD_C : vec3(0.0);
        // The trailing side is where the surface moves against its own normal.
        float trailing = smoothstep(0.0, 0.6, -dot(f.n, normalize(skinMove + 1e-6)) + 0.35);
        float shed = 6.0 * smoothstep(0.05, 0.55, speed) * trailing;
        float edge = pow(1.0 - abs(f.n.z), 1.5) * step(0.13, f.p.y);
        float chance = (edge * (0.55 + shed)) * dt * (gather < 1.3 ? 3.0 : 1.0);
        if (live && roll < chance) {
            vec3 k = hash3(seed * 91.0 + t);
            p = f.p + f.n * 0.002;
            float fast = smoothstep(0.05, 0.5, speed);
            vel = f.n * mix(0.010, 0.03, k.x) + skinMove * mix(0.05, 0.42, k.y) + (k - 0.5) * 0.030;
            life = mix(1.6 + 2.6 * k.z, 0.35 + 0.65 * k.z, fast * 0.8);
            motion = vec4(vel, life);
            state = vec4(p, life);
            return;
        }
        state = live || gather >= 0.0 ? vec4(0.0, -9.0, 0.0, 0.0) : vec4(home, 0.0);
        if (gather < 0.0) state = vec4(home, -1.0);
        motion = vec4(0.0, 0.0, 0.0, heat);
        return;
    }
    vel += (drift(p * 1.3, t) * 0.05 + vec3(0.0, -0.006, 0.0)) * dt * 2.0;
    vel *= exp(-1.6 * dt);
    p += (vel + drift(p * 1.5 + seed, t) * 0.012) * dt;
    state = vec4(p, life - dt);
    motion = vec4(vel, m.w);
}
