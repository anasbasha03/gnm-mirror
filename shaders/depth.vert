// Invisible prepass of the posed triangles; the index buffer supplies gl_VertexID.
uniform mat4 uView, uProj;
uniform float uMirror;
out float vDepth;
void main() {
    vec4 eye = uView * vec4(texelFetch(MESH_P, ivec2(gl_VertexID % MESH_W, gl_VertexID / MESH_W), 0).xyz, 1.0);
    vDepth = -eye.z;
    gl_Position = uProj * eye;
    gl_Position.x *= uMirror;
}
