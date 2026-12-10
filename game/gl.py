"""Thin OpenGL wrappers: shader programs, meshes (VAO/VBO), framebuffers, textures and text."""
import ctypes
import numpy as np
import pygame
from OpenGL import GL as gl

FLOAT = 4


class Shader:
    def __init__(self, vs_src, fs_src):
        self.prog = gl.glCreateProgram()
        shaders = []
        for src, kind in ((vs_src, gl.GL_VERTEX_SHADER), (fs_src, gl.GL_FRAGMENT_SHADER)):
            s = gl.glCreateShader(kind)
            gl.glShaderSource(s, src)
            gl.glCompileShader(s)
            if not gl.glGetShaderiv(s, gl.GL_COMPILE_STATUS):
                raise RuntimeError("Shader compile error:\n" + gl.glGetShaderInfoLog(s).decode())
            gl.glAttachShader(self.prog, s)
            shaders.append(s)
        gl.glLinkProgram(self.prog)
        if not gl.glGetProgramiv(self.prog, gl.GL_LINK_STATUS):
            raise RuntimeError("Shader link error:\n" + gl.glGetProgramInfoLog(self.prog).decode())
        for s in shaders:
            gl.glDeleteShader(s)
        self._loc = {}

    def use(self):
        gl.glUseProgram(self.prog)

    def loc(self, name):
        l = self._loc.get(name)
        if l is None:
            l = gl.glGetUniformLocation(self.prog, name)
            self._loc[name] = l
        return l

    def mat4(self, name, m):
        gl.glUniformMatrix4fv(self.loc(name), 1, gl.GL_TRUE, np.ascontiguousarray(m, dtype=np.float32))

    def f(self, name, v):
        gl.glUniform1f(self.loc(name), float(v))

    def i(self, name, v):
        gl.glUniform1i(self.loc(name), int(v))

    def v2(self, name, v):
        gl.glUniform2f(self.loc(name), float(v[0]), float(v[1]))

    def v3(self, name, v):
        gl.glUniform3f(self.loc(name), float(v[0]), float(v[1]), float(v[2]))

    def v4(self, name, v):
        gl.glUniform4f(self.loc(name), float(v[0]), float(v[1]), float(v[2]), float(v[3]))

    def v3array(self, name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if len(arr):
            gl.glUniform3fv(self.loc(name), len(arr), arr)


class Mesh:
    """Interleaved vertex buffer. layout = list of attribute sizes, e.g. [3,3,3,1]."""

    def __init__(self, data, layout, mode=gl.GL_TRIANGLES, dynamic=False):
        data = np.ascontiguousarray(data, dtype=np.float32)
        self.layout = layout
        self.stride = sum(layout)
        self.count = len(data) // self.stride if data.ndim == 1 else len(data)
        self.mode = mode
        self.vao = gl.glGenVertexArrays(1)
        self.vbo = gl.glGenBuffers(1)
        gl.glBindVertexArray(self.vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, data.nbytes, data,
                        gl.GL_DYNAMIC_DRAW if dynamic else gl.GL_STATIC_DRAW)
        off = 0
        for idx, size in enumerate(layout):
            gl.glEnableVertexAttribArray(idx)
            gl.glVertexAttribPointer(idx, size, gl.GL_FLOAT, gl.GL_FALSE, self.stride * FLOAT,
                                     ctypes.c_void_p(off * FLOAT))
            off += size
        gl.glBindVertexArray(0)

    def update(self, data):
        data = np.ascontiguousarray(data, dtype=np.float32)
        self.count = data.size // self.stride
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, data.nbytes, data, gl.GL_DYNAMIC_DRAW)

    def draw(self):
        if self.count:
            gl.glBindVertexArray(self.vao)
            gl.glDrawArrays(self.mode, 0, self.count)


class Framebuffer:
    """Off-screen render target (colour texture + depth) used for post-processing."""

    def __init__(self, w, h, hdr=False):
        self.w, self.h = w, h
        try:
            self._make(w, h, hdr)
        except Exception:
            if not hdr:
                raise
            self._make(w, h, False)      # no float targets on this GPU: fall back to 8-bit
        self.hdr = hdr

    def _make(self, w, h, hdr):
        self.fbo = gl.glGenFramebuffers(1)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        self.tex = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex)
        if hdr:
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA16F, w, h, 0, gl.GL_RGBA, gl.GL_FLOAT, None)
        else:
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, w, h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self.tex, 0)
        self.rbo = gl.glGenRenderbuffers(1)
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, self.rbo)
        gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, gl.GL_DEPTH_COMPONENT24, w, h)
        gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_RENDERBUFFER, self.rbo)
        status = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER)
        if status != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Framebuffer incomplete: %s" % status)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)

    def bind(self):
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        gl.glViewport(0, 0, self.w, self.h)


def texture_from_surface(surf, nearest=False):
    data = pygame.image.tostring(surf, "RGBA", True)
    w, h = surf.get_size()
    tex = gl.glGenTextures(1)
    gl.glBindTexture(gl.GL_TEXTURE_2D, tex)
    filt = gl.GL_NEAREST if nearest else gl.GL_LINEAR
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, filt)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, filt)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
    gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA, w, h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, data)
    return tex, w, h


class TextCache:
    """Renders strings with pygame.font into GL textures and caches them."""

    def __init__(self):
        pygame.font.init()
        self.fonts = {}
        self.cache = {}

    # old-style lettering: a blackletter for titles when Windows/Office has one, else book serifs
    TITLE_FONTS = "oldenglishtextmt,blackadderitc,engravers mt,palatinolinotype,bookantiqua,garamond,georgia,serif"
    BODY_FONTS = "palatinolinotype,bookantiqua,garamond,constantia,georgia,timesnewroman,serif"

    def font(self, size, bold=False, style="body", italic=False):
        key = (size, bold, style, italic)
        if key not in self.fonts:
            names = self.TITLE_FONTS if style == "title" else self.BODY_FONTS
            self.fonts[key] = pygame.font.SysFont(names, size, bold=bold, italic=italic)
        return self.fonts[key]

    def get(self, text, size=24, color=(230, 220, 200), bold=False, style="body", italic=False):
        key = (text, size, color, bold, style, italic)
        hit = self.cache.get(key)
        if hit:
            return hit
        if len(self.cache) > 400:
            for k, (tex, _, _) in list(self.cache.items())[:200]:
                gl.glDeleteTextures([tex])
                del self.cache[k]
        surf = self.font(size, bold, style, italic).render(text, True, color)
        res = texture_from_surface(surf)
        self.cache[key] = res
        return res
