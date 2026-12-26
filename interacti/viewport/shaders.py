"""GLSL 3.30 sources."""

# Per-body data: 6 texels = matrix columns (3), pad, colour, flags(hover, selected, -, -)
_BODY = """#version 330 core
uniform samplerBuffer u_bodies;
uniform int u_base;
mat4 body_matrix(int i) { return mat4(texelFetch(u_bodies, i), texelFetch(u_bodies, i+1), texelFetch(u_bodies, i+2), texelFetch(u_bodies, i+3)); }
"""
BODY_VS = _BODY + """
layout(location=0) in vec3 a_pos;
layout(location=1) in vec3 a_normal;
uniform mat4 u_vp;
centroid out vec3 v_pos; centroid out vec3 v_normal; flat out vec4 v_color; flat out vec4 v_flags;
void main() {
    int i = (u_base + gl_InstanceID) * 6;
    mat4 m = body_matrix(i);
    vec4 w = m * vec4(a_pos, 1.0);
    v_pos = w.xyz;
    v_normal = mat3(cross(m[1].xyz, m[2].xyz), cross(m[2].xyz, m[0].xyz), cross(m[0].xyz, m[1].xyz)) * a_normal;
    v_color = texelFetch(u_bodies, i+4);
    v_flags = texelFetch(u_bodies, i+5);
    gl_Position = u_vp * w;
}"""
_SHADOW = """
uniform sampler2DShadow u_shadow;
uniform mat4 u_light_vp;
uniform float u_shadow_texel;
uniform float u_shadow_on;
float lit_fraction(vec3 p) {
    if (u_shadow_on < 0.5) return 1.0;
    vec3 s = (u_light_vp * vec4(p, 1.0)).xyz * 0.5 + 0.5;
    if (any(lessThan(s.xy, vec2(0.0))) || any(greaterThan(s.xy, vec2(1.0))) || s.z > 1.0) return 1.0;
    float sum = 0.0, total = 0.0;
    for (int x = -3; x <= 3; ++x) for (int y = -3; y <= 3; ++y) {
        float w = exp(-0.16 * float(x*x + y*y));
        sum += w * texture(u_shadow, vec3(s.xy + vec2(x, y) * u_shadow_texel * 1.5, s.z));
        total += w;
    }
    vec2 e = min(s.xy, 1.0 - s.xy);
    return mix(1.0, sum / total, smoothstep(0.0, 0.05, min(e.x, e.y)));
}
"""
BODY_FS = """#version 330 core
centroid in vec3 v_pos; centroid in vec3 v_normal; flat in vec4 v_color; flat in vec4 v_flags;
uniform vec3 u_eye, u_view_dir, u_light, u_fill, u_sky, u_earth, u_select;
uniform float u_ortho, u_alpha, u_xray, u_bias;
out vec4 o_color;
""" + _SHADOW + """
vec3 linear(vec3 c) { return pow(c, vec3(2.2)); }
void main() {
    vec3 n = normalize(v_normal);
    vec3 v = u_ortho > 0.5 ? -u_view_dir : normalize(u_eye - v_pos);
    if (dot(n, v) < 0.0 && !gl_FrontFacing) n = -n;
    vec3 albedo = linear(v_color.rgb);
    albedo = mix(albedo, linear(u_select), v_flags.y * 0.16);
    float ndl = dot(n, u_light);
    float sun = max(ndl, 0.0);
    if (sun > 0.0) sun *= lit_fraction(v_pos + n * u_bias);
    vec3 ambient = mix(linear(u_earth) * 0.42, linear(u_sky) * 0.50, n.z * 0.5 + 0.5);
    float fill = max(dot(n, u_fill) * 0.6 + 0.4, 0.0);
    vec3 light = ambient + vec3(1.0, 0.965, 0.91) * sun * 0.78 + vec3(0.72, 0.84, 1.0) * fill * fill * 0.24;
    vec3 h = normalize(u_light + v);
    vec3 h2 = normalize(u_fill + v);
    float fres = pow(1.0 - max(dot(n, v), 0.0), 4.0);
    float spec = pow(max(dot(n, h), 0.0), 60.0) * 0.20 * min(sun * 2.0, 1.0) + pow(max(dot(n, h2), 0.0), 30.0) * 0.035;
    vec3 c = albedo * light + spec + fres * linear(u_sky) * 0.085;
    c += v_flags.x * (0.035 + albedo * 0.16);
    float a = v_color.a * u_alpha;
    if (u_xray > 0.5) a = clamp(a * (0.75 + 1.5 * pow(1.0 - abs(dot(n, v)), 2.0)), 0.0, 1.0);
    o_color = vec4(pow(c, vec3(1.0 / 2.2)), a);
}"""
FLAT_FS = """#version 330 core
flat in vec4 v_color; flat in vec4 v_flags;
uniform vec4 u_color;
uniform int u_mode;      // 0 constant, 1 selection mask, 2 body colour
out vec4 o_color;
void main() {
    if (u_mode == 1) o_color = vec4(v_flags.y, v_flags.x, 0.0, 1.0);
    else if (u_mode == 2) o_color = vec4(mix(v_color.rgb, vec3(1.0), 0.12 + 0.3 * v_flags.x), u_color.a);
    else o_color = u_color;
}"""

SCREEN_VS = """#version 330 core
out vec2 v_ndc;
void main() {
    v_ndc = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
    gl_Position = vec4(v_ndc, 0.0, 1.0);
}"""
BACKGROUND_FS = """#version 330 core
in vec2 v_ndc;
uniform vec3 u_top, u_bottom;
out vec4 o_color;
void main() {
    float t = smoothstep(-1.1, 1.0, v_ndc.y - 0.10 * dot(v_ndc, v_ndc));
    float noise = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
    o_color = vec4(mix(u_bottom, u_top, t) + noise / 255.0, 1.0);
}"""
GRID_FS = """#version 330 core
in vec2 v_ndc;
uniform vec3 u_eye, u_dir, u_right, u_up;    // right/up already scaled to the half extents
uniform float u_axes, u_ortho, u_pixel, u_reach, u_grid_alpha, u_ground_alpha, u_shadow_alpha;
uniform vec3 u_grid, u_ground, u_axis_x, u_axis_y;
uniform mat4 u_vp;
out vec4 o_color;
""" + _SHADOW + """
float line(vec2 p, vec2 w, float spacing, float px) {    // anti-aliased grid of px-wide lines
    vec2 d = abs(fract(p / spacing - 0.5) - 0.5) * spacing / w;
    vec2 a = clamp(px * 0.5 + 0.5 - d, 0.0, 1.0);
    return max(a.x, a.y);
}
void main() {
    vec3 o = u_eye, d = u_dir + v_ndc.x * u_right + v_ndc.y * u_up;
    if (u_ortho > 0.5) { o = u_eye + v_ndc.x * u_right + v_ndc.y * u_up; d = u_dir; }
    float t = -o.z / (abs(d.z) < 1e-9 ? 1e-9 : d.z);
    vec2 p = o.xy + d.xy * t;
    vec2 w = max(vec2(length(vec2(dFdx(p.x), dFdy(p.x))), length(vec2(dFdx(p.y), dFdy(p.y)))), vec2(1e-9));
    if (t <= 0.0 && u_ortho < 0.5) discard;
    vec3 dir = normalize(d);
    float graze = smoothstep(0.015, 0.16, abs(dir.z));
    float reach = u_ortho > 0.5 ? 1.0 : 1.0 - smoothstep(0.25, 1.0, length(p - u_eye.xy) / u_reach);
    float fade = graze * reach;

    // Three decades; spacing follows the local pixel footprint and levels cross-fade
    float level = log(max(max(w.x, w.y), u_pixel) * 9.0) / log(10.0);
    float base = pow(10.0, floor(level) + 1.0);
    float f = 1.0 - fract(level);
    float fine = line(p, w, base, 1.0) * f * 0.42;
    float mid = line(p, w, base * 10.0, 1.0) * mix(0.42, 1.0, f);
    float coarse = line(p, w, base * 100.0, 1.0);
    float g = max(max(fine, mid), coarse) * u_grid_alpha * fade;

    vec3 col = u_ground; float a = u_ground_alpha * fade;
    float shade = 0.0;
    if (u_shadow_alpha > 0.0 && dir.z < 0.0) shade = (1.0 - lit_fraction(vec3(p, 0.0))) * u_shadow_alpha * graze;
    // over-compositing, premultiplied
    vec4 c = vec4(col * a, a);
    c = vec4(0.0, 0.0, 0.0, shade) + c * (1.0 - shade);
    c = vec4(u_grid * g, g) + c * (1.0 - g);
    vec2 ax = clamp(1.25 - abs(p.yx) / w.yx, 0.0, 1.0) * 0.85 * fade * u_axes;
    c = vec4(u_axis_y * ax.y, ax.y) + c * (1.0 - ax.y);
    c = vec4(u_axis_x * ax.x, ax.x) + c * (1.0 - ax.x);
    if (c.a < 0.002) discard;
    vec4 clip = u_vp * vec4(p, 0.0, 1.0);
    gl_FragDepth = clamp(clip.z / clip.w * 0.5 + 0.5, 0.0, 0.9999999);
    o_color = c;
}"""
OUTLINE_FS = """#version 330 core
uniform sampler2D u_mask;
uniform float u_width;
uniform vec3 u_select, u_hover;
out vec4 o_color;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy), size = textureSize(u_mask, 0) - 1;
    vec2 inside = texelFetch(u_mask, p, 0).rg;
    int r = int(ceil(u_width));
    vec2 a = vec2(0.0);
    for (int x = -r; x <= r; ++x) for (int y = -r; y <= r; ++y) {
        float w = clamp(u_width + 0.5 - length(vec2(x, y)), 0.0, 1.0);
        a = max(a, w * texelFetch(u_mask, clamp(p + ivec2(x, y), ivec2(0), size), 0).rg);
    }
    a *= 1.0 - inside;
    float s = a.r, h = a.g * 0.75 * (1.0 - inside.r) * (1.0 - s);
    if (s + h < 0.004) discard;
    o_color = vec4((u_select * s + u_hover * h) / (s + h), s + h);
}"""

# Glyph parts: 6 texels = matrix columns (4), tint(rgb, mix), style(alpha, dash, pixels per unit, occluded alpha)
_PART = """#version 330 core
uniform samplerBuffer u_parts;
uniform mat4 u_vp;
uniform float u_hidden;
struct Part { mat4 m; vec4 tint; vec4 style; };
Part part(float index) {
    int i = int(index + 0.5) * 6;
    return Part(mat4(texelFetch(u_parts, i), texelFetch(u_parts, i+1), texelFetch(u_parts, i+2), texelFetch(u_parts, i+3)),
                texelFetch(u_parts, i+4), texelFetch(u_parts, i+5));
}
vec4 styled(vec4 c, Part p) {
    return vec4(mix(c.rgb, p.tint.rgb, p.tint.a), c.a * p.style.x * mix(1.0, p.style.w, u_hidden));
}
"""
GLYPH_VS = _PART + """
layout(location=0) in vec3 a_pos;
layout(location=1) in vec3 a_normal;
layout(location=2) in vec4 a_color;
layout(location=3) in float a_part;
out vec4 v_color; out vec3 v_normal; out vec3 v_pos;
void main() {
    Part p = part(a_part);
    vec4 w = p.m * vec4(a_pos, 1.0);
    mat3 m = mat3(p.m);
    v_normal = dot(a_normal, a_normal) > 0.0 ? mat3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])) * a_normal * 1e6 : vec3(0.0);
    v_pos = w.xyz;
    v_color = styled(a_color, p);
    gl_Position = p.style.x > 0.0 ? u_vp * w : vec4(2.0, 2.0, 2.0, 1.0);
}"""
GLYPH_FS = """#version 330 core
in vec4 v_color; in vec3 v_normal; in vec3 v_pos;
uniform vec3 u_lamp, u_eye;
out vec4 o_color;
void main() {
    vec3 c = v_color.rgb;
    float len = length(v_normal);
    if (len > 0.0) {
        vec3 n = v_normal / len;
        float l = max(dot(n, u_lamp) * 0.5 + 0.5, 0.0);
        c = c * (0.42 + 0.68 * l) + pow(l, 24.0) * 0.18;
    }
    o_color = vec4(c, v_color.a);
}"""
LINE_VS = _PART + """
layout(location=0) in vec3 a_from;
layout(location=1) in vec3 a_to;
layout(location=2) in vec3 a_shape;      // width px, dash coordinate at both ends
layout(location=3) in vec4 a_color;
layout(location=4) in float a_part;
uniform vec2 u_size;                     // framebuffer pixels
uniform float u_dpr, u_halo_width;
noperspective out float v_side; noperspective out float v_dash;
flat out vec4 v_color; flat out float v_half; flat out float v_dashed;
void main() {
    Part p = part(a_part);
    vec4 a = u_vp * (p.m * vec4(a_from, 1.0)), b = u_vp * (p.m * vec4(a_to, 1.0));
    const float e = 1e-5;
    v_color = styled(a_color, p);
    v_half = a_shape.x * 0.5 * u_dpr;
    v_dashed = p.style.y;
    if ((a.w < e && b.w < e) || v_color.a <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    if (a.w < e) a = mix(a, b, (e - a.w) / (b.w - a.w));
    if (b.w < e) b = mix(b, a, (e - b.w) / (a.w - b.w));
    vec2 d = (b.xy / b.w - a.xy / a.w) * u_size;
    float len = length(d);
    vec2 n = len > 1e-6 ? vec2(-d.y, d.x) / len : vec2(0.0, 1.0);
    bool end = gl_VertexID >= 2;
    float side = (gl_VertexID & 1) == 0 ? -1.0 : 1.0;
    float reach = v_half + u_halo_width * u_dpr + 0.5;
    vec4 c = end ? b : a;
    c.xy += n * side * reach * 2.0 / u_size * c.w;
    v_side = side * reach;
    v_dash = (end ? a_shape.z : a_shape.y) * p.style.z;
    gl_Position = c;
}"""
LINE_FS = """#version 330 core
noperspective in float v_side; noperspective in float v_dash;
flat in vec4 v_color; flat in float v_half; flat in float v_dashed;
uniform vec3 u_halo;
uniform float u_dpr, u_halo_width;
out vec4 o_color;
void main() {
    float d = abs(v_side);
    float core = clamp(v_half + 0.5 - d, 0.0, 1.0);
    float rim = clamp(v_half + u_halo_width * u_dpr + 0.5 - d, 0.0, 1.0) * 0.55 * step(0.001, u_halo_width);
    if (v_dashed > 0.5 && fract(v_dash / 9.0) > 0.58) discard;
    float a = max(core, rim);
    if (a < 0.01) discard;
    o_color = vec4(mix(u_halo, v_color.rgb, core / a), v_color.a * a);
}"""
