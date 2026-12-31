"""Ventana GLFW multiplataforma (Linux Wayland/X11, Windows, macOS) con contexto ModernGL."""

from __future__ import annotations

import sys
from typing import Self

import glfw
import moderngl


class _GlfwGlLoader:
    """Da a ModernGL las funciones OpenGL de la ventana a través de GLFW.

    `moderngl.create_context()` adivina el sistema de ventanas, y en cuanto otro contexto de
    ModernGL sigue vivo en el proceso usa GLX (X11) aunque la ventana sea EGL (Wayland): entonces
    falla con «glXGetCurrentContext: cannot detect OpenGL context». GLFW sabe qué contexto creó,
    así que sirve igual en Wayland, X11, Windows y macOS.
    """

    def load_opengl_function(self, name: str) -> int:
        return glfw.get_proc_address(name) or 0

    def release(self) -> None:
        """Nada que liberar: las funciones pertenecen a la ventana de GLFW."""


class GlfwWindow:
    """Administra una ventana GLFW multiplataforma y su contexto ModernGL."""

    def __init__(
        self,
        width: int,
        height: int,
        title: str = "Curituber",
        transparent: bool = False,
        vsync: bool = False,
        *,
        app_id: str = "curituber",
        decorated: bool = True,
        resizable: bool = True,
    ) -> None:
        if not glfw.init():
            raise RuntimeError("No se pudo inicializar GLFW (¿sesión gráfica activa?)")

        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        if hasattr(glfw, "RESIZABLE"):
            glfw.window_hint(glfw.RESIZABLE, glfw.TRUE if resizable else glfw.FALSE)
        if sys.platform == "darwin" and hasattr(glfw, "OPENGL_FORWARD_COMPAT"):
            glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
        if transparent:
            glfw.window_hint(glfw.TRANSPARENT_FRAMEBUFFER, glfw.TRUE)
        if not decorated and hasattr(glfw, "DECORATED"):
            glfw.window_hint(glfw.DECORATED, glfw.FALSE)
        if sys.platform.startswith("linux") and app_id:
            if hasattr(glfw, "WAYLAND_APP_ID"):
                glfw.window_hint_string(glfw.WAYLAND_APP_ID, app_id)
            if hasattr(glfw, "X11_CLASS_NAME"):
                glfw.window_hint_string(glfw.X11_CLASS_NAME, app_id)

        window = glfw.create_window(width, height, title, None, None)
        if not window:
            glfw.terminate()
            raise RuntimeError("No se pudo crear la ventana GLFW")

        glfw.make_context_current(window)
        glfw.swap_interval(1 if vsync else 0)
        try:
            moderngl.init_context(_GlfwGlLoader())
            ctx = moderngl.get_context()
        except Exception:
            # Sin contexto no hay ventana: se cierra para no dejarla colgada en pantalla.
            glfw.destroy_window(window)
            glfw.terminate()
            raise

        self._window = window
        self._prev_keys: dict[int, bool] = {}
        self._scroll_y: float = 0.0
        glfw.set_scroll_callback(window, self._on_scroll)
        self.ctx: moderngl.Context = ctx

    def _on_scroll(self, _window: object, _xoff: float, yoff: float) -> None:
        self._scroll_y += float(yoff)

    def consume_scroll(self) -> float:
        """Devuelve el desplazamiento vertical acumulado de rueda y lo reinicia."""
        val = self._scroll_y
        self._scroll_y = 0.0
        return val

    def window_size(self) -> tuple[int, int]:
        w, h = glfw.get_window_size(self._window)
        return max(1, int(w)), max(1, int(h))

    def framebuffer_size(self) -> tuple[int, int]:
        w, h = glfw.get_framebuffer_size(self._window)
        return max(1, int(w)), max(1, int(h))

    def key_down(self, key: int) -> bool:
        return glfw.get_key(self._window, key) == glfw.PRESS

    def should_close(self) -> bool:
        if glfw.window_should_close(self._window):
            return True
        return (
            glfw.get_key(self._window, glfw.KEY_ESCAPE) == glfw.PRESS
            or glfw.get_key(self._window, glfw.KEY_Q) == glfw.PRESS
        )

    def close_requested(self) -> bool:
        """Solo el cierre pedido por el sistema (botón ✕ de la ventana), sin mirar teclas."""
        return bool(glfw.window_should_close(self._window))

    def cancel_close(self) -> None:
        """Anula un cierre pedido con el botón ✕ (para preguntar antes de cerrar)."""
        glfw.set_window_should_close(self._window, False)

    def calibrate_pressed(self) -> bool:
        return self.key_just_pressed(glfw.KEY_C)

    def key_just_pressed(self, key: int) -> bool:
        """Devuelve True una sola vez en el flanco de subida al presionar `key`."""
        pressed = glfw.get_key(self._window, key) == glfw.PRESS
        was_pressed = self._prev_keys.get(key, False)
        self._prev_keys[key] = pressed
        return pressed and not was_pressed

    def cursor_fraction(self) -> tuple[float, float]:
        """Posición del ratón en [0..1] de la ventana, con (0, 0) arriba a la izquierda."""
        x, y = glfw.get_cursor_pos(self._window)
        w, h = glfw.get_window_size(self._window)
        return x / max(1, w), y / max(1, h)

    def mouse_down(self, button: int) -> bool:
        return glfw.get_mouse_button(self._window, button) == glfw.PRESS

    def begin_frame(
        self,
        clear_rgba: tuple[float, float, float, float] = (0.05, 0.05, 0.07, 1.0),
    ) -> tuple[int, int]:
        fb_w, fb_h = glfw.get_framebuffer_size(self._window)
        w, h = max(1, fb_w), max(1, fb_h)
        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, w, h)
        self.ctx.clear(*clear_rgba)
        return w, h

    def end_frame(self) -> None:
        glfw.swap_buffers(self._window)
        glfw.poll_events()

    def poll_events(self) -> None:
        """Atiende la ventana (teclas, cerrar) aunque no se dibuje nada nuevo."""
        glfw.poll_events()

    def close(self) -> None:
        self.ctx.release()
        glfw.destroy_window(self._window)
        glfw.terminate()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
