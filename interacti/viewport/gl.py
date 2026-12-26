"""Thin OpenGL wrappers: programs, buffers and the two-primitive geometry batch used by all glyphs."""
from __future__ import annotations

import ctypes
import os

import OpenGL

# Per-call glGetError would dominate the frame time. INTERACTI_GL_DEBUG=1 turns it back on.
OpenGL.ERROR_CHECKING = OpenGL.ERROR_LOGGING = os.environ.get("INTERACTI_GL_DEBUG") == "1"
from OpenGL import GL  # noqa: E402
import numpy as np  # noqa: E402


class Program:
    def __init__(self, vs: str, fs: str):
        self.id = GL.glCreateProgram()
        for kind, src in ((GL.GL_VERTEX_SHADER, vs), (GL.GL_FRAGMENT_SHADER, fs)):
            s = GL.glCreateShader(kind)
            GL.glShaderSource(s, src)
            GL.glCompileShader(s)
            if not GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS):
                raise RuntimeError(f"Shader failed to compile: {GL.glGetShaderInfoLog(s)}")
            GL.glAttachShader(self.id, s)
            GL.glDeleteShader(s)
        GL.glLinkProgram(self.id)
        if not GL.glGetProgramiv(self.id, GL.GL_LINK_STATUS):
            raise RuntimeError(f"Shader failed to link: {GL.glGetProgramInfoLog(self.id)}")
        self._where: dict[str, int] = {}

    def use(self, **uniforms) -> None:
        GL.glUseProgram(self.id)
        for k, v in uniforms.items():
            self.set(k, v)

    def set(self, name: str, v) -> None:
        name = "u_" + name
        at = self._where.get(name)
        if at is None:
            at = self._where[name] = GL.glGetUniformLocation(self.id, name)
        if at < 0:
            return
        if isinstance(v, (bool, int)):
            GL.glUniform1i(at, v)
        elif isinstance(v, (float, np.floating)):
            GL.glUniform1f(at, float(v))
        elif len(v) == 2:
            GL.glUniform2f(at, *map(float, v))
        elif len(v) == 3:
            GL.glUniform3f(at, *map(float, v))
        elif np.ndim(v) == 2:
            GL.glUniformMatrix4fv(at, 1, GL.GL_TRUE, np.ascontiguousarray(v, np.float32))
        else:
            GL.glUniform4f(at, *map(float, v))

    def release(self) -> None:
        GL.glDeleteProgram(self.id)


class TextureBuffer:
    """float RGBA array readable by index in shaders; re-filled every frame."""

    def __init__(self):
        self.buffer, self.texture, self.size = GL.glGenBuffers(1), GL.glGenTextures(1), 0

    def upload(self, data: np.ndarray) -> None:
        data = np.ascontiguousarray(data, np.float32)
        GL.glBindBuffer(GL.GL_TEXTURE_BUFFER, self.buffer)
        self.size = max(self.size, data.nbytes, 96)
        GL.glBufferData(GL.GL_TEXTURE_BUFFER, self.size, None, GL.GL_STREAM_DRAW)   # orphan, never stall
        if data.nbytes:
            GL.glBufferSubData(GL.GL_TEXTURE_BUFFER, 0, data.nbytes, data)
        GL.glBindBuffer(GL.GL_TEXTURE_BUFFER, 0)

    def bind(self, unit: int) -> None:
        GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
        GL.glBindTexture(GL.GL_TEXTURE_BUFFER, self.texture)
        GL.glTexBuffer(GL.GL_TEXTURE_BUFFER, GL.GL_RGBA32F, self.buffer)

    def release(self) -> None:
        GL.glDeleteBuffers(1, [self.buffer])
        GL.glDeleteTextures(1, [self.texture])


def vertex_array(data: np.ndarray, layout, divisor=0, indices=None, usage=GL.GL_STATIC_DRAW):
    """Interleaved float32 VAO. Returns (vao, [buffers])."""
    vao = GL.glGenVertexArrays(1)
    GL.glBindVertexArray(vao)
    buffers = [GL.glGenBuffers(1)]
    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buffers[0])
    data = np.ascontiguousarray(data, np.float32)
    GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, usage)
    stride, offset = sum(layout) * 4, 0
    for i, n in enumerate(layout):
        GL.glEnableVertexAttribArray(i)
        GL.glVertexAttribPointer(i, n, GL.GL_FLOAT, False, stride, ctypes.c_void_p(offset))
        if divisor:
            GL.glVertexAttribDivisor(i, divisor)
        offset += n * 4
    if indices is not None:
        buffers.append(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, buffers[1])
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, usage)
    GL.glBindVertexArray(0)
    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
    return vao, buffers


TRI, LINE = (3, 3, 4, 1), (3, 3, 3, 4, 1)


class GpuBatch:
    """GPU mirror of a glyphs.Batch: geometry is uploaded when it changes, parts every draw."""

    def __init__(self):
        self.revision = None
        self.parts = TextureBuffer()
        self.vaos: list = []

    def _drop(self) -> None:
        for vao, buffers, _ in self.vaos:
            GL.glDeleteVertexArrays(1, [vao])
            GL.glDeleteBuffers(len(buffers), buffers)
        self.vaos = []

    def sync(self, batch) -> None:
        if self.revision != batch.revision:
            self._drop()
            for data, layout in ((batch.solid, TRI), (batch.sheer, TRI), (batch.lines, LINE)):
                self.vaos.append((*vertex_array(data, layout, int(layout is LINE)), len(data)))
            self.revision = batch.revision
        self.parts.upload(batch.parts.reshape(-1, 4))

    def draw(self, tri: Program, line: Program, hidden: bool, write_depth=True) -> None:
        """Expects blending on, and the depth function set by the caller."""
        self.parts.bind(2)
        solid, sheer, lines = self.vaos
        tri.use(hidden=float(hidden))
        GL.glDepthMask(write_depth and not hidden)
        if solid[2]:
            GL.glEnable(GL.GL_CULL_FACE)
            GL.glBindVertexArray(solid[0])
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, solid[2])
            GL.glDisable(GL.GL_CULL_FACE)
        GL.glDepthMask(False)
        if sheer[2]:
            GL.glBindVertexArray(sheer[0])
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, sheer[2])
        if lines[2]:
            line.use(hidden=float(hidden))
            GL.glBindVertexArray(lines[0])
            GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, lines[2])
        GL.glDepthMask(True)

    def release(self) -> None:
        self._drop()
        self.parts.release()
