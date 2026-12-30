"""GLSL de la boca: habla con la mandíbula, como los personajes de Half-Life.

Todo se calcula en el espacio de reposo de la cara, normalizado por la caja de la boca `box`
(cx, cy, rx, ry en metros): `mp = (x, y) / (rx, ry)`. No hay geometría nueva:
- Al abrir, el labio de abajo baja entero con la mandíbula y el de arriba apenas sube; los dos
  conservan su forma porque se mueve de dónde se lee la textura (`mouth_source`), no se pintan.
- El hueco es oscuro, más hacia arriba y hacia el fondo, con la lengua apenas insinuada abajo y
  los dientes de arriba en sombra: se adivinan, no brillan.
- La sonrisa sube y abre las comisuras; cada comisura puede sonreír distinto (`tilt`).
- Gestos (`shape` = morritos, estirada, comisuras abajo, de lado): mueven la textura de los labios
  dentro del mismo entorno que la sonrisa, y el hueco de la boca abierta los sigue (se estrecha,
  se ensancha, se curva o se desplaza con ellos). Todo a 0 deja la boca exactamente como antes.
La mandíbula y el mentón bajan además en 3D, y con morritos los labios salen un poco hacia delante
(vertex shader).
"""

from __future__ import annotations

MOUTH_GLSL = """
// Lo que se ve dentro de la boca abierta: `v` va de 0 (labio de abajo) a 1 (labio de arriba) y
// `ux` de -1 a 1 entre comisuras; `open_a` es lo abierta que está.
vec3 mouth_inside(float v, float ux, float open_a) {
    vec3 base = u_cavity_rgb * 0.8;
    // Más oscuro bajo el labio de arriba (le da sombra) que abajo, donde asoma la lengua.
    vec3 col = base * mix(1.0, 0.45, smoothstep(0.30, 1.0, v));
    vec3 tongue = base * vec3(1.55, 1.12, 1.12) + vec3(0.035, 0.010, 0.010);
    float tongue_m = smoothstep(0.45, 0.05, v) * (1.0 - smoothstep(0.30, 0.75, abs(ux)));
    col = mix(col, tongue, tongue_m * 0.55 * smoothstep(0.25, 0.70, open_a));

    // Dientes de arriba en sombra: franja apagada pegada al labio, solo en el centro de la boca y
    // cada vez más oscura hacia los lados (se curvan hacia dentro). Aparecen al abrir bastante.
    float teeth_h = 0.24 * smoothstep(0.30, 0.80, open_a);
    float teeth_m = smoothstep(1.0 - teeth_h - 0.03, 1.0 - teeth_h + 0.03, v)
                  * (1.0 - smoothstep(0.30, 0.62, abs(ux)));
    vec3 teeth = vec3(0.66, 0.62, 0.56) * mix(1.0, 0.50, smoothstep(0.0, 0.62, abs(ux)));
    col = mix(col, teeth, teeth_m * 0.85);

    // Sombra en todo el borde, donde los labios se meten hacia dentro.
    float rim = smoothstep(0.0, 0.28, min(v, 1.0 - v)) * (1.0 - smoothstep(0.70, 1.0, abs(ux)));
    return col * mix(0.35, 1.0, rim);
}

// Punto de la cara (espacio de reposo) cuya textura se ve en `rest_xy` con la boca abierta en
// `mouth_open` y sonriendo en `smile`. Dentro del hueco pinta `cav_color` con `cav_alpha`.
// `tilt` es la sonrisa de más de la comisura izquierda del personaje (x > 0; la derecha, de menos)
// y `shape` = (morritos, estirada, comisuras abajo, de lado: + hacia la izquierda).
// `chin_y` es la altura del mentón: el labio de abajo deja de moverse antes de llegar a él.
vec2 mouth_source(
    vec4 box,
    float mouth_open,
    float smile,
    float tilt,
    vec4 shape,
    float chin_y,
    vec2 rest_xy,
    inout float cav_alpha,
    inout vec3 cav_color
) {
    if (box.z <= 0.001) {
        return rest_xy;
    }
    vec2 mp = (rest_xy - box.xy) / box.zw;
    if (abs(mp.x) > 3.0 || mp.y > 3.0 || mp.y < -12.0) {
        return rest_xy;
    }
    float open_a = clamp(mouth_open, 0.0, 1.0);
    // Cada comisura sonríe lo suyo: `smile + tilt` la izquierda y `smile - tilt` la derecha.
    float sm = clamp(smile + tilt * clamp(mp.x, -1.0, 1.0), 0.0, 1.0);
    float pk = clamp(shape.x, 0.0, 1.0);
    float st = clamp(shape.y, 0.0, 1.0);
    float fr = clamp(shape.z, 0.0, 1.0);
    float sd = clamp(shape.w, -1.0, 1.0);
    vec2 move = vec2(0.0);  // Cuánto se mueve el contenido de la textura, en radios (+y = arriba)

    // 1) Sonrisa: las comisuras suben y se abren hacia fuera, solo alrededor de los labios.
    float env_r = length(mp * vec2(0.68, 0.72));
    float smile_env = 1.0 - smoothstep(0.45, 1.20, env_r);
    float corner = clamp(mp.x * mp.x, 0.0, 1.5);
    move += vec2(mp.x * 0.10 * sm * smile_env, 0.55 * sm * corner * smile_env);

    // 2) Gestos, en el mismo entorno de los labios que la sonrisa:
    // - comisuras abajo: como la sonrisa pero hacia abajo y sin abrirlas;
    // - estirada («E», «I»): las comisuras se van hacia fuera y los labios se afinan;
    // - morritos («O», «U»): la boca se estrecha hacia el centro y los labios engordan un poco;
    // - de lado: toda la boca se desplaza, más en el centro que hacia las mejillas.
    move.y -= 0.45 * fr * corner * smile_env;
    move += vec2(0.16 * st * mp.x, -0.12 * st * mp.y) * smile_env;
    move += vec2(-0.32 * pk * mp.x, 0.10 * pk * mp.y) * smile_env;
    float side_env = 1.0 - smoothstep(0.55, 1.35, length(mp * vec2(0.55, 0.75)));
    move.x += 0.40 * sd * side_env;

    // 3) Apertura: la mandíbula baja. El hueco es ovalado, con las comisuras cerradas, y se abre
    // casi todo hacia abajo; la boca se estrecha un poco al abrir mucho. El hueco sigue a los
    // gestos: se desplaza con la boca de lado y se estrecha (morritos) o ensancha (estirada).
    float shape_w = (1.0 - 0.32 * pk) * (1.0 + 0.16 * st);
    float mx = (mp.x - 0.40 * sd) / shape_w;
    float ux = (mp.x - 0.40 * sd) / ((1.0 - 0.12 * open_a) * shape_w);
    float prof = pow(max(0.0, 1.0 - ux * ux), 0.6);
    // La sonrisa curva el hueco hacia arriba con las comisuras; las comisuras abajo, al revés.
    float centre = (0.55 * sm - 0.45 * fr) * ux * ux * 0.5;
    float height = open_a * 1.3;
    float top = centre + 0.34 * height * prof;
    float bottom = centre - 0.66 * height * prof;
    if (open_a > 0.01) {
        float lip_w = 1.0 - smoothstep(0.85, 1.6, abs(mx));
        // El labio de arriba sube con su borde; el de abajo baja entero y lo que hay debajo vuelve
        // poco a poco a su sitio antes del mentón (el mentón ya lo baja la mandíbula en 3D). Si
        // el mentón está muy cerca se alarga la vuelta para que la piel no se doble.
        float up = top * (1.0 - smoothstep(0.0, 1.4, mp.y - top)) * step(top, mp.y);
        float chin_gap = bottom - 0.5 - ((chin_y - box.y) / box.w + 0.3);
        float fade = max(chin_gap, 1.8 * abs(bottom) + 0.2);
        float down = bottom * (1.0 - smoothstep(0.5, 0.5 + fade, bottom - mp.y)) * step(mp.y, bottom);
        move += vec2(0.0, (up + down) * lip_w);
    }

    if (open_a > 0.02 && top > bottom + 0.02) {
        float aa = 0.07;
        float inside = smoothstep(bottom - aa, bottom + aa, mp.y)
                     * (1.0 - smoothstep(top - aa, top + aa, mp.y));
        inside *= smoothstep(0.02, 0.15, open_a) * (1.0 - smoothstep(0.93, 1.0, abs(ux)));
        if (inside > 0.005) {
            float v = clamp((mp.y - bottom) / (top - bottom), 0.0, 1.0);
            cav_color = mouth_inside(v, ux, open_a);
            cav_alpha = inside;
        }
    }
    // La textura se lee desde donde estaba el contenido: al revés del movimiento.
    return rest_xy - move * box.zw;
}
"""
