uniform sampler2D uSource; uniform float uWeight;
void main() {
    vec2 p = 1.0 / vec2(textureSize(uSource, 0));
    vec3 c = vec3(0.0);
    c += texture(uSource, UV + p * vec2(-1, 0)).rgb + texture(uSource, UV + p * vec2(1, 0)).rgb
       + texture(uSource, UV + p * vec2(0, -1)).rgb + texture(uSource, UV + p * vec2(0, 1)).rgb;
    c += 2.0 * (texture(uSource, UV + p * vec2(-.5, .5)).rgb + texture(uSource, UV + p * vec2(.5, .5)).rgb
       + texture(uSource, UV + p * vec2(-.5, -.5)).rgb + texture(uSource, UV + p * vec2(.5, -.5)).rgb);
    fragColour = vec4(c / 12.0 * uWeight, 1.0);
}
