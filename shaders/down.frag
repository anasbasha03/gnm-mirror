uniform sampler2D uSource; uniform float uFirst;
void main() {
    vec2 p = 1.0 / vec2(textureSize(uSource, 0));
    vec3 c = texture(uSource, UV).rgb * 4.0;
    c += texture(uSource, UV + p * vec2(1, 1)).rgb + texture(uSource, UV + p * vec2(-1, 1)).rgb
       + texture(uSource, UV + p * vec2(1, -1)).rgb + texture(uSource, UV + p * vec2(-1, -1)).rgb;
    c /= 8.0;
    if (uFirst > 0.5) { float l = max(c.r, max(c.g, c.b)); c *= smoothstep(0.03, 0.45, l); c = min(c, vec3(3.0)); }
    fragColour = vec4(c, 1.0);
}
