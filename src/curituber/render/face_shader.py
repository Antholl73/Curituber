"""Shaders GLSL 330 de skinning 3D + animación de boca en GPU (Hito 4).

Anima en tiempo real con costo mínimo (0 asignaciones por frame, 0 pasadas extra):
- Apertura de boca / lip-sync (bajada 3D de mentón en vértices + cavidad bucal y labios nítidos).
- Sonrisa (elevación suave de comisuras).
Solo actúa si el personaje tiene boca (`u_mouth.z > 0`), dejando intactos ojos y rostros sin boca.
"""

from __future__ import annotations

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

out vec3 v_normal;
out vec4 v_color;
out vec2 v_uv;
out vec3 v_rest_pos;
out vec3 v_rest_nrm;

void main() {{
    vec3 pos = in_pos;
    if (u_mouth.z > 0.001 && u_mouth_open > 0.001 && in_normal.z > 0.25) {{
        float dx = abs(in_pos.x - u_mouth.x) / max(0.015, u_mouth.z * 2.4);
        float hx = 1.0 - smoothstep(0.35, 1.0, dx);
        float below_lip = smoothstep(u_mouth.y + u_mouth.w * 0.35, u_mouth.y - u_mouth.w * 0.60, in_pos.y);
        float above_neck = smoothstep(u_chin_y - 0.025, u_chin_y + 0.006, in_pos.y);
        float jaw_w = hx * below_lip * above_neck * smoothstep(0.25, 0.60, in_normal.z);
        pos.y -= u_mouth_open * 0.015 * jaw_w;
        pos.z -= u_mouth_open * 0.004 * jaw_w;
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

SKIN_FRAG_SHADER = """
#version 330 core
uniform vec4 u_base_color;
uniform int u_has_tex;
uniform sampler2D u_tex;

uniform vec4 u_mouth;
uniform vec3 u_cavity_rgb;
uniform float u_mouth_open;
uniform float u_smile;

in vec3 v_normal;
in vec4 v_color;
in vec2 v_uv;
in vec3 v_rest_pos;
in vec3 v_rest_nrm;

out vec4 frag_color;

vec2 clamp_duv(vec2 duv) {
    return clamp(duv, vec2(-0.035), vec2(0.035));
}

void eval_mouth(
    vec4 box,
    float mouth_open,
    float smile,
    vec2 rest_xy,
    mat2 J_uv,
    float has_jac,
    inout vec2 sample_uv,
    inout float cav_alpha,
    inout vec3 cav_color
) {
    if (box.z <= 0.001) {
        return;
    }
    vec2 mp = (rest_xy - box.xy) / box.zw;
    float env_r = length(mp * vec2(0.68, 0.72));
    if (env_r > 1.95) {
        return;
    }

    float open_a = clamp(mouth_open, 0.0, 1.0);
    float sm = clamp(smile, 0.0, 1.0);
    float env = 1.0 - smoothstep(0.85, 1.90, env_r);

    // 1) Sonrisa: eleva las comisuras suavemente.
    if (has_jac > 0.5 && sm > 0.01) {
        float lift = 0.30 * sm * clamp(mp.x * mp.x, 0.0, 1.35) * env;
        sample_uv -= clamp_duv(J_uv * vec2(0.0, lift * box.w));
    }

    // 2) Apertura / lip-sync: desplaza labios y descubre cavidad bucal sombreada.
    if (open_a > 0.02) {
        float open_h = open_a * 0.95;
        float cy_off = -0.18 * open_h;
        float smile_curve = 0.16 * sm * mp.x * mp.x;
        vec2 q = vec2(
            mp.x / (0.86 + 0.12 * sm),
            (mp.y - cy_off - smile_curve) / max(0.06, open_h)
        );
        float q2 = dot(q, q);
        float mask = (1.0 - smoothstep(0.74, 1.04, q2)) * smoothstep(0.02, 0.15, open_a);

        if (has_jac > 0.5 && mask < 0.95) {
            float lip_w = (1.0 - smoothstep(0.85, 1.75, abs(mp.x))) * env;
            if (mp.y < cy_off + smile_curve) {
                sample_uv += clamp_duv(J_uv * vec2(0.0, open_h * 0.52 * box.w * lip_w));
            } else {
                sample_uv -= clamp_duv(J_uv * vec2(0.0, open_h * 0.16 * box.w * lip_w));
            }
        }

        if (mask > 0.005) {
            float depth_shade = mix(0.62, 1.0, smoothstep(0.85, -0.55, q.y));
            float tongue = smoothstep(-0.05, -0.78, q.y) * (1.0 - smoothstep(0.35, 0.92, abs(q.x)));
            vec3 base_cav = u_cavity_rgb * depth_shade;
            vec3 tongue_col = min(vec3(0.42, 0.16, 0.18), u_cavity_rgb * vec3(1.8, 1.25, 1.30) + vec3(0.10, 0.03, 0.04));
            float rim_dark = smoothstep(0.55, 0.98, q2);
            cav_color = mix(mix(base_cav, tongue_col, tongue * 0.45), u_cavity_rgb * 0.45, rim_dark * 0.45);
            cav_alpha = mask;
        }
    }
}

void main() {
    // Derivadas en flujo uniforme (requisito estricto de GLSL para dFdx/dFdy).
    vec2 duv_dx = dFdx(v_uv);
    vec2 duv_dy = dFdy(v_uv);
    vec2 dpos_dx = dFdx(v_rest_pos.xy);
    vec2 dpos_dy = dFdy(v_rest_pos.xy);
    float det = dpos_dx.x * dpos_dy.y - dpos_dy.x * dpos_dx.y;
    mat2 J_uv = mat2(0.0);
    float has_jac = 0.0;
    if (abs(det) > 1e-10) {
        mat2 inv_pos = mat2(dpos_dy.y, -dpos_dx.y, -dpos_dy.x, dpos_dx.x) / det;
        J_uv = mat2(duv_dx, duv_dy) * inv_pos;
        float j_len = max(length(J_uv[0]), length(J_uv[1]));
        has_jac = step(j_len, 12.0);
    }

    vec2 sample_uv = v_uv;
    float cav_alpha = 0.0;
    vec3 cav_color = u_cavity_rgb;

    if (u_has_tex == 1 && v_rest_nrm.z > 0.25) {
        eval_mouth(u_mouth, u_mouth_open, u_smile, v_rest_pos.xy, J_uv, has_jac, sample_uv, cav_alpha, cav_color);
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
