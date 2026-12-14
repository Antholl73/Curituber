"""GLSL de los ojos: los párpados del propio modelo se juntan al parpadear.

No se pinta nada nuevo: la piel que hay sobre el ojo en la textura, con su línea de pestañas, se
estira hacia abajo, y la de debajo sube un poco, hasta que los dos bordes se juntan un poco por
debajo del centro, como al cerrar un ojo de verdad. El ojo que queda entre los dos bordes no se
mueve (los párpados lo van tapando, no lo aplastan).

Todo se mide dentro del recuadro del ojo `box` (cx, cy, rx, ry en metros), que es la abertura del
ojo, con `q` en [-1, 1]:
- El contorno es un arco que vale 1 en el centro y 0 algo más allá de las comisuras
  (`EYE_WIDTH`, para tapar también los rincones del ojo); los bordes de los párpados empiezan en
  `EYE_MARGIN` de ese arco y se juntan en `EYE_SHUT`.
- Se estira la piel hasta `EYE_UPPER_H` radios por encima del ojo y `EYE_LOWER_H` por debajo; más
  lejos (cejas, mejillas) nada cambia. Se estira sobre todo el centro de esa piel: el borde con
  las pestañas y el extremo lejano casi no cambian de tamaño, así la línea del ojo cerrado sigue
  siendo fina.
"""

from __future__ import annotations

EYES_GLSL = """
const float EYE_MARGIN = 0.92;
const float EYE_SHUT = -0.55;
const float EYE_UPPER_H = 1.8;
const float EYE_LOWER_H = 0.9;
const float EYE_WIDTH = 1.12;

// Altura del contorno del ojo a la distancia `a` del centro (1 en medio, 0 en las comisuras), con
// forma de almendra y sin picos en las comisuras (ahí se notaría un corte en la piel).
float eye_arch(float a) {
    float t = a / EYE_WIDTH;
    float t2 = min(t * t, 1.0);
    return (1.0 - t2) * (1.0 + 0.35 * t2);
}

// Coordenada de origen al estirar la piel entre `margin` (su borde, junto al ojo) y `far` (donde
// deja de moverse) para que ese borde quede en `edge`. `y` está entre `edge` y `far`.
float stretch_lid(float y, float margin, float far, float edge) {
    float src_len = far - margin;
    float dst_len = far - edge;
    float r = dst_len / src_len;
    float k = clamp(0.6 * (r - 1.0), 0.0, 0.85);
    float t = (far - y) / dst_len;
    return far - src_len * (t + k * sin(6.2831853 * t) / 6.2831853);
}

// Punto de la cara (espacio de reposo) cuya textura se ve en `rest_xy` con el ojo `box` cerrado
// en `blink` [0, 1]. Fuera de los párpados devuelve el mismo punto.
vec2 eyelid_source(vec4 box, float blink, vec2 rest_xy) {
    if (box.z <= 0.001 || blink <= 0.002) {
        return rest_xy;
    }
    vec2 q = (rest_xy - box.xy) / box.zw;
    if (abs(q.x) >= EYE_WIDTH || q.y > 1.0 + EYE_UPPER_H || q.y < -1.0 - EYE_LOWER_H) {
        return rest_xy;
    }
    float arch = eye_arch(abs(q.x));
    float close_t = blink * blink * (3.0 - 2.0 * blink);
    float shut = EYE_SHUT * arch;
    float up_margin = EYE_MARGIN * arch;
    float up_edge = mix(up_margin, shut, close_t);
    float lo_edge = mix(-up_margin, shut, close_t);
    float up_far = arch + EYE_UPPER_H;
    float lo_far = -arch - EYE_LOWER_H;

    float y;
    if (q.y >= up_edge && q.y <= up_far) {
        y = stretch_lid(q.y, up_margin, up_far, up_edge);
    } else if (q.y <= lo_edge && q.y >= lo_far && lo_edge > lo_far) {
        y = stretch_lid(q.y, -up_margin, lo_far, lo_edge);
    } else {
        return rest_xy;  // El ojo entre los dos bordes, o lejos de los párpados
    }
    return box.xy + vec2(q.x, y) * box.zw;
}
"""
