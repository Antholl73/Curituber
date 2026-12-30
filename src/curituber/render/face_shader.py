"""Shaders GLSL 330 de skinning 3D + animación de cara en GPU (Hito 4).

Anima en tiempo real con costo mínimo (0 asignaciones por frame, 0 pasadas extra):
- Apertura de boca / lip-sync con la mandíbula (bajada 3D del mentón + labios y hueco oscuro).
- Sonrisa (elevación suave de comisuras, cada una con lo suyo) y gestos de la boca: morritos,
  estirada, comisuras abajo y de lado (`face_glsl_mouth.py`).
- Parpadeo de cada ojo: el párpado del propio modelo baja (`face_glsl_eyes.py`).
Labios y párpados se mueven leyendo la textura desde otro punto de la cara, con el mapa de
`face_uv_map.py` (`u_rest_uv`), así la imagen no se rompe en trozos donde la malla tiene relieve.
Cada rasgo solo actúa si el personaje lo tiene (`u_mouth.z > 0`, `u_eye_l.z > 0`, `u_eye_r.z > 0`).
"""

from __future__ import annotations

from curituber.render.face_glsl_eyes import EYES_GLSL
from curituber.render.face_glsl_mouth import MOUTH_GLSL

MAX_JOINTS = 64

SKIN_VERT_SHADER = f"""
#version 330 core
in vec3 in_pos;
in vec3 in_normal;
in vec4 in_color;
in vec2 in_uv;
in ivec4 in_joints;
in vec4 in_weights;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat4 u_joints[{MAX_JOINTS}];
uniform vec4 u_mouth;
uniform float u_chin_y;
uniform float u_mouth_open;
uniform vec4 u_mouth_shape;  // morritos, estirada, comisuras abajo, de lado

out vec3 v_normal;
out vec4 v_color;
out vec2 v_uv;
out vec3 v_rest_pos;
out vec3 v_rest_nrm;

void main() {{
    vec3 pos = in_pos;
    // Mandíbula: baja el mentón como una bisagra (mucho en el centro, nada hacia las orejas). La
    // parte de abajo del mentón baja con él y el cuello se estira: así no queda un escalón.
    if (u_mouth.z > 0.001 && u_mouth_open > 0.001 && in_normal.z > -0.2) {{
        float dx = abs(in_pos.x - u_mouth.x) / max(0.012, u_mouth.z * 1.7);
        float hx = 1.0 - smoothstep(0.45, 1.0, dx);
        float below_lip = smoothstep(u_mouth.y + u_mouth.w * 0.35, u_mouth.y - u_mouth.w * 0.60, in_pos.y);
        float above_neck = smoothstep(u_chin_y - 0.030, u_chin_y + 0.004, in_pos.y);
        float jaw_w = hx * below_lip * above_neck * smoothstep(-0.2, 0.3, in_normal.z);
        float drop = u_mouth_open * clamp(0.8 * u_mouth.w, 0.004, 0.012);
        pos.y -= drop * jaw_w;
        pos.z -= 0.3 * drop * jaw_w;
    }}
    // Morritos: los labios salen un poco hacia delante (la textura no cambia: `v_rest_pos`).
    if (u_mouth.z > 0.001 && u_mouth_shape.x > 0.001 && in_normal.z > -0.2) {{
        vec2 q = (in_pos.xy - u_mouth.xy) / max(vec2(0.004), u_mouth.zw * vec2(1.5, 2.2));
        float lips_w = (1.0 - smoothstep(0.3, 1.0, length(q))) * smoothstep(-0.2, 0.3, in_normal.z);
        pos.z += u_mouth_shape.x * clamp(0.6 * u_mouth.w, 0.002, 0.007) * lips_w;
    }}

    mat4 skin =
        in_weights.x * u_joints[in_joints.x] +
        in_weights.y * u_joints[in_joints.y] +
        in_weights.z * u_joints[in_joints.z] +
        in_weights.w * u_joints[in_joints.w];

    vec4 world_pos = skin * vec4(pos, 1.0);
    mat3 normal_mat = mat3(skin);
    v_normal = normalize(normal_mat * in_normal);
    v_color = in_color;
    v_uv = in_uv;
    v_rest_pos = in_pos;
    v_rest_nrm = in_normal;
    gl_Position = u_proj * u_view * world_pos;
}}
"""

SKIN_FRAG_SHADER = (
    """
#version 330 core
uniform vec4 u_base_color;
uniform int u_has_tex;
uniform sampler2D u_tex;

uniform vec4 u_mouth;
uniform vec3 u_cavity_rgb;
uniform float u_mouth_open;
uniform float u_smile;
uniform float u_smile_tilt;
uniform vec4 u_mouth_shape;
uniform float u_chin_y;

uniform vec4 u_eye_l;
uniform vec4 u_eye_r;
uniform vec2 u_blink;

uniform sampler2D u_rest_uv;
uniform vec4 u_uv_region;  // x0, y0, ancho, alto del mapa; ancho 0 = sin mapa

in vec3 v_normal;
in vec4 v_color;
in vec2 v_uv;
in vec3 v_rest_pos;
in vec3 v_rest_nrm;

out vec4 frag_color;

// UV (xy) que hay en el punto `rest` de la cara vista de frente; z = 1 si ahí hay cara.
vec3 rest_uv_at(vec2 rest) {
    vec2 t = (rest - u_uv_region.xy) / u_uv_region.zw;
    if (t.x <= 0.0 || t.y <= 0.0 || t.x >= 1.0 || t.y >= 1.0) {
        return vec3(0.0);
    }
    return textureLod(u_rest_uv, t, 0.0).xyz;
}

// Cuánto cambia la UV al leer la textura en `src` en lugar de en `dst` (0 si cae fuera de la cara).
vec2 uv_shift(vec2 dst, vec2 src) {
    if (distance(dst, src) < 1e-7) {
        return vec2(0.0);
    }
    vec3 a = rest_uv_at(dst);
    vec3 b = rest_uv_at(src);
    return (b.xy - a.xy) * smoothstep(0.97, 1.0, min(a.z, b.z));
}

"""
    + MOUTH_GLSL
    + EYES_GLSL
    + """
void main() {
    vec2 sample_uv = v_uv;
    float cav_alpha = 0.0;
    vec3 cav_color = u_cavity_rgb;

    if (u_has_tex == 1 && v_rest_nrm.z > 0.25 && u_uv_region.z > 0.0) {
        vec2 rest = v_rest_pos.xy;
        vec2 src = mouth_source(
            u_mouth, u_mouth_open, u_smile, u_smile_tilt, u_mouth_shape, u_chin_y, rest,
            cav_alpha, cav_color
        );
        src = eyelid_source(u_eye_l, u_blink.x, src);
        src = eyelid_source(u_eye_r, u_blink.y, src);
        // Donde la cara empieza a girar hacia los lados el efecto se apaga poco a poco, sin corte.
        sample_uv += uv_shift(rest, src) * smoothstep(0.25, 0.45, v_rest_nrm.z);
    }

    vec3 n = normalize(v_normal);
    vec3 key_dir = normalize(vec3(0.45, 0.70, 0.65));
    vec3 rim_dir = normalize(vec3(-0.55, 0.35, -0.70));

    float key_diff = max(dot(n, key_dir), 0.0);
    float rim_diff = max(dot(n, rim_dir), 0.0) * 0.35;
    float hemi = 0.5 + 0.5 * n.y;
    vec3 light = vec3(0.32, 0.35, 0.40) * hemi + vec3(0.78, 0.76, 0.74) * key_diff + vec3(0.35, 0.55, 0.85) * rim_diff;

    vec4 albedo = v_color * u_base_color;
    if (u_has_tex == 1) {
        vec4 tex_col = texture(u_tex, clamp(sample_uv, vec2(0.0), vec2(1.0)));
        tex_col.rgb = mix(tex_col.rgb, cav_color, cav_alpha);
        albedo *= tex_col;
        light = max(light, vec3(0.74));
    }
    if (albedo.a < 0.05) {
        discard;
    }
    frag_color = vec4(albedo.rgb * min(light, vec3(1.12)), albedo.a);
}
"""
)
