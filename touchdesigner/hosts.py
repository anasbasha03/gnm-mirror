"""Shader text for TouchDesigner, assembled from ../shaders so both renderers run the same particle maths."""
from __future__ import annotations

from pathlib import Path

SHADERS = Path(__file__).resolve().parent.parent / "shaders"
PARTICLE_W = 1024
MATRICES = ""          # filled by set_camera()


def read(name: str) -> str:
    return (SHADERS / name).read_text(encoding="utf-8")


def set_camera(view, proj) -> None:
    """The camera never moves, so both matrices are compiled in (column major)."""
    global MATRICES
    text = lambda m: "mat4(" + ", ".join(f"{float(v):.8f}" for v in m.T.ravel()) + ")"
    MATRICES = f"const mat4 uView = {text(view)};\nconst mat4 uProj = {text(proj)};\n"


def top_inputs(names) -> str:
    return "".join(f"#define {n} sTD2DInputs[{i}]\n" for i, n in enumerate(names)) + f"#define PARTICLE_W {PARTICLE_W}\n"


SIM_INPUTS = ("MESH_P", "MESH_N", "MESH_OLD", "BIND_A", "BIND_B", "BIND_C", "STATE", "MOTION")


def simulate() -> str:
    return (top_inputs(SIM_INPUTS) + read("core.glsl") + read("simulate.glsl") + """
layout(location = 0) out vec4 outState;
layout(location = 1) out vec4 outMotion;
void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    simulate(at.y * PARTICLE_W + at.x, at, outState, outMotion);
}
""")


def _mat_samplers() -> str:
    return "".join(f"uniform sampler2D {n};\n" for n in SIM_INPUTS) + f"#define PARTICLE_W {PARTICLE_W}\n"


def points_vertex(position: str = "P") -> str:
    """One small rectangle per instance. `position` is P, or TDPos() from build 2025 on."""
    body = read("particle.glsl").replace("uniform mat4 uView, uProj;", MATRICES)
    return (_mat_samplers() + read("core.glsl") + body + f"""
out vec4 vColour;
out vec2 vCorner;
void main() {{
    vec3 world, colour; vec4 clip; float size;
    bool shown = particle(TDInstanceID(), world, clip, colour, size);
    vec4 c = TDWorldToProj(vec4(world.x * uScreen.z, world.yz, 1.0));
    vec2 corner = {position}.xy * 2.0;
    c.xy += corner * size / uScreen.xy * c.w;
    gl_Position = shown ? c : vec4(2.0, 2.0, 2.0, 1.0);
    vColour = vec4(colour, size);
    vCorner = corner;
}}
""")


def points_pixel() -> str:
    return """
in vec4 vColour;
in vec2 vCorner;
layout(location = 0) out vec4 fragColour;
void main() {
    TDCheckDiscard();
    float r = dot(vCorner, vCorner);
    float a = vColour.w < 1.6 ? 1.0 : exp(-2.2 * r) * smoothstep(1.0, 0.72, r);
    fragColour = TDOutputSwizzle(vec4(vColour.rgb * a, 1.0));
}
"""


def depth_vertex(position: str = "P") -> str:
    """The static mesh stores its vertex number in P.x; the real position comes from the bridge texture."""
    return (_mat_samplers() + read("core.glsl") + MATRICES + f"""
uniform vec4 uScreen;
out float vDepth;
void main() {{
    vec3 p = texelFetch(MESH_P, meshTexel({position}.x), 0).xyz;
    vDepth = -(uView * vec4(p, 1.0)).z;
    gl_Position = TDWorldToProj(vec4(p.x * uScreen.z, p.yz, 1.0));
}}
""")


def depth_pixel() -> str:
    return """
in float vDepth;
layout(location = 0) out vec4 fragColour;
void main() { TDCheckDiscard(); fragColour = TDOutputSwizzle(vec4(vDepth, 0.0, 0.0, 1.0)); }
"""


def post(name: str) -> str:
    head = "layout(location = 0) out vec4 fragColour;\n#define UV vUV.st\n"
    text = read(name + ".frag")
    if name == "final":
        text = text.replace("uniform sampler2D uSharp, uBloom;", "#define uSharp sTD2DInputs[0]\n#define uBloom sTD2DInputs[1]")
    elif name == "up":            # TouchDesigner adds the wider level here instead of blending into it
        text = text.replace("uniform sampler2D uSource;", "#define uSource sTD2DInputs[0]\n")
        text = text.replace("vec4(c / 12.0 * uWeight, 1.0)", "vec4(c / 12.0 * uWeight + texture(sTD2DInputs[1], UV).rgb, 1.0)")
    else:
        text = text.replace("uniform sampler2D uSource;", "#define uSource sTD2DInputs[0]\n")
    return head + text
