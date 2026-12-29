uniform sampler2D uSharp, uBloom;
uniform vec2 uGrade;            // exposure, bloom amount
uniform vec4 uFrame;            // hologram box: margins that fade to nothing at the sides and at top and bottom, loose cloud 0..1, on
#ifdef LOOK
uniform sampler2D uDepth;       // view depth of the posed head, metres
uniform vec3 uBack, uHalo;      // background colour, light behind the head: linear, as they should look on the screen
uniform vec4 uRay;              // half the picture's width and height at one metre, height and distance of the viewer
uniform float uRise, uBody;     // how far the avatar was moved up, 1 = a head stands before the background

// Where the head hides the background. Neck and shoulders fade away.
float headCover() {
    vec2 step1 = 0.5 / vec2(textureSize(uDepth, 0));
    float cover = 0.0;
    for (int i = 0; i < 4; i++) {
        vec2 at = UV + step1 * vec2((i & 1) * 2 - 1, (i & 2) - 1);
        float d = texture(uDepth, at).r;
        if (d <= 0.0 || d > 50.0) continue;
        vec2 p = vec2(at.x * 2.0 - 1.0, at.y * 2.0 - 1.0 - uRise) * uRay.xy * d + vec2(0.0, uRay.z);
        float below = length(vec2(p.x / 0.23, max(0.165 - p.y, 0.0) / 0.14));
        cover += 0.25 * mix(1.0, 1.0 - smoothstep(0.22, 1.0, below), smoothstep(0.18, 0.15, p.y));
    }
    return cover * uBody;
}
#endif
void main() {
    vec3 c = texture(uSharp, UV).rgb * uGrade.x + texture(uBloom, UV).rgb * uGrade.y * uGrade.x;
#ifndef LOOK
    c += vec3(0.00061, 0.00091, 0.00243);                       // #020308
#endif
    float peak = max(c.r, max(c.g, c.b));
    vec3 mapped = 1.0 - exp(-c * 1.25);
    mapped = mix(mapped, vec3(dot(mapped, vec3(0.3333))), 0.30 * smoothstep(0.9, 3.5, peak));   // hottest cores go pale
    vec2 size = vec2(textureSize(uSharp, 0)), edge = min(UV, 1.0 - UV);
    float keep = smoothstep(0.0, uFrame.x, edge.x) * smoothstep(0.0, uFrame.y, edge.y);
    vec2 q = (UV - vec2(0.5, 0.48)) / vec2(0.5 * min(size.x, size.y * 0.9) / size.x, 0.40);
    float loose = min(keep, smoothstep(1.0, 0.35, length(q)));
    keep = mix(keep, loose, uFrame.z);
    bool black = uFrame.w > 0.5;                                // a hologram box: there black is empty air, so nothing may touch the edge of the screen
#ifdef LOOK
    if (black && max(uBack.r, max(uBack.g, uBack.b)) > 0.004) { black = false; mapped *= keep; }        // a chosen colour fills the screen
    vec3 back = uBack;
    if (max(uHalo.r, max(uHalo.g, uHalo.b)) > 0.0) {
        vec2 there = vec2(UV.x * 2.0 - 1.0, UV.y * 2.0 - 1.0 - uRise) * uRay.xy * uRay.w + vec2(0.0, uRay.z - 0.285);
        there /= vec2(0.150, 0.180);
        back = 1.0 - (1.0 - uBack) * (1.0 - uHalo * exp(-dot(there, there)) * (uFrame.w > 0.5 ? loose : 1.0));
    }
    float bright = smoothstep(0.0035, 0.03, max(back.r, max(back.g, back.b)));                          // nobody sees what covers a black background
    if (bright > 0.0) back *= 1.0 - bright * max(max(mapped.r, max(mapped.g, mapped.b)), headCover() * (uFrame.w > 0.5 ? keep : 1.0));
    mapped = 1.0 - (1.0 - mapped) * (1.0 - back);
#endif
    vec3 srgb = mix(mapped * 12.92, 1.055 * pow(max(mapped, 1e-5), vec3(1.0 / 2.4)) - 0.055, step(0.0031308, mapped));
    float n = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5;
    if (black) {
        srgb = max(srgb - 5.0 / 255.0, 0.0) * (255.0 / 250.0) * keep;
        n *= step(0.002, max(srgb.r, max(srgb.g, srgb.b)));
    }
    fragColour = vec4(srgb + n / 255.0, 1.0);
}
