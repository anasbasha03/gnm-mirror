in vec4 vColour;
out vec4 fragColour;
void main() {
    vec2 d = gl_PointCoord * 2.0 - 1.0;
    float r = dot(d, d);
    float a = vColour.w < 1.6 ? 1.0 : exp(-2.2 * r) * smoothstep(1.0, 0.72, r);
    fragColour = vec4(vColour.rgb * a, 1.0);
}
