uniform sampler2D uSource; uniform vec4 uCrop;                  // offset, scale
uniform int uTurn;              // quarter turns clockwise, for a screen that is mounted on its side
void main() {
    vec2 p = uTurn == 1 ? vec2(1.0 - UV.y, UV.x) : uTurn == 2 ? 1.0 - UV : uTurn == 3 ? vec2(UV.y, 1.0 - UV.x) : UV;
    fragColour = vec4(texture(uSource, p * uCrop.zw + uCrop.xy).rgb, 1.0);
}
