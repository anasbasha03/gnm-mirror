// Diagnostic view: plain shaded GNM surface.
in float vDepth;
out vec4 fragColour;
uniform vec4 uEyeScale;
void main() {
    vec3 p = vec3((gl_FragCoord.xy * uEyeScale.xy - 1.0) * uEyeScale.zw * vDepth, -vDepth);
    vec3 n = normalize(cross(dFdx(p), dFdy(p)));
    fragColour = vec4(vec3(0.05 + 0.8 * max(dot(n, normalize(vec3(-0.4, 0.5, 0.8))), 0.0)), 1.0);
}
