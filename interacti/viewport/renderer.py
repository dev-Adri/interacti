"""Draws a Viewport's state. Everything here needs a current GL context."""
from __future__ import annotations

import numpy as np

from . import shaders as S
from .gl import GL, GpuBatch, Program, TextureBuffer, vertex_array
from .theme import AXES

LIGHT = np.array([-0.46, -0.40, 0.86]) / np.linalg.norm([-0.46, -0.40, 0.86])
SHADOW_SIZE = 2048
SAMPLES = 4


class Renderer:
    def __init__(self):
        self.body = Program(S.BODY_VS, S.BODY_FS)
        self.flat = Program(S.BODY_VS, S.FLAT_FS)
        self.background = Program(S.SCREEN_VS, S.BACKGROUND_FS)
        self.grid = Program(S.SCREEN_VS, S.GRID_FS)
        self.outline = Program(S.SCREEN_VS, S.OUTLINE_FS)
        self.glyph = Program(S.GLYPH_VS, S.GLYPH_FS)
        self.line = Program(S.LINE_VS, S.LINE_FS)
        self.bodies_data = TextureBuffer()
        self.empty_vao = GL.glGenVertexArrays(1)
        self.meshes: dict = {}          # key -> (fill vao, count, edge vao, count, buffers)
        self.batches: dict = {}         # name -> GpuBatch
        # Own multisampled targets: QOpenGLWidget drops its samples when its context is recreated
        # (first show on some platforms, re-docking), which would silently lose anti-aliasing.
        self.samples = min(SAMPLES, int(GL.glGetIntegerv(GL.GL_MAX_SAMPLES)))
        self.size = None
        self.scene_fbo, self.mask_ms_fbo, self.mask_fbo = (int(x) for x in GL.glGenFramebuffers(3))
        self.scene_color, self.scene_depth, self.mask_ms = (int(x) for x in GL.glGenRenderbuffers(3))
        self.mask = GL.glGenTextures(1)
        self.shadow_dirty = True
        self.light_vp, self.shadow_radius, self._shadow_fit = np.eye(4), 1.0, None
        self._make_shadow_map()

    # -- resources ------------------------------------------------------------
    def _make_shadow_map(self):
        self.shadow = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.shadow)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT24, SHADOW_SIZE, SHADOW_SIZE, 0,
                        GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, None)
        for k, v in ((GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR), (GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR),
                     (GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE), (GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE),
                     (GL.GL_TEXTURE_COMPARE_MODE, GL.GL_COMPARE_REF_TO_TEXTURE), (GL.GL_TEXTURE_COMPARE_FUNC, GL.GL_LEQUAL)):
            GL.glTexParameteri(GL.GL_TEXTURE_2D, k, v)
        self.shadow_fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.shadow_fbo)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self.shadow, 0)
        GL.glDrawBuffer(GL.GL_NONE)
        GL.glReadBuffer(GL.GL_NONE)

    def _resize(self, w, h):
        if self.size == (w, h):
            return
        self.size = (w, h)
        for rb, kind in ((self.scene_color, GL.GL_RGBA8), (self.scene_depth, GL.GL_DEPTH24_STENCIL8), (self.mask_ms, GL.GL_RGBA8)):
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, rb)
            GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, self.samples, kind, w, h)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.scene_fbo)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, self.scene_color)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_STENCIL_ATTACHMENT, GL.GL_RENDERBUFFER, self.scene_depth)
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("The graphics driver rejected the viewport's framebuffer")
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.mask_ms_fbo)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, self.mask_ms)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.mask)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.mask_fbo)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.mask, 0)

    def _resolve(self, source, target):
        w, h = self.size
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, source)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, target)
        GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, target)

    def present(self, target):
        """Resolve the finished picture into the widget's framebuffer."""
        GL.glDisable(GL.GL_SCISSOR_TEST)
        self._resolve(self.scene_fbo, target)

    def _mesh(self, key, data):
        m = self.meshes.get(key)
        if m is None:
            fill, b1 = vertex_array(np.hstack([data.positions, data.normals]), (3, 3), indices=data.indices)
            edge, b2 = vertex_array(data.edges.reshape(-1, 3), (3,))
            m = self.meshes[key] = (fill, len(data.indices), edge, len(data.edges) * 2, b1 + b2)
        return m

    def _prune(self, alive):
        for k in [k for k in self.meshes if k not in alive]:
            fill, _, edge, _, buffers = self.meshes.pop(k)
            GL.glDeleteVertexArrays(2, [fill, edge])
            GL.glDeleteBuffers(len(buffers), buffers)

    def release(self):
        self._prune(())
        for b in self.batches.values():
            b.release()
        for p in (self.body, self.flat, self.background, self.grid, self.outline, self.glyph, self.line, self.bodies_data):
            p.release()
        GL.glDeleteVertexArrays(1, [self.empty_vao])
        GL.glDeleteTextures([self.shadow, self.mask])
        GL.glDeleteFramebuffers(4, [self.shadow_fbo, self.scene_fbo, self.mask_ms_fbo, self.mask_fbo])
        GL.glDeleteRenderbuffers(3, [self.scene_color, self.scene_depth, self.mask_ms])

    # -- drawing ------------------------------------------------------------------
    def _draw_runs(self, program, bodies, runs, edges=False):
        for first, count in runs:
            fill, n, edge, ne, _ = self._mesh(bodies.keys[first], bodies.meshes[first])
            if edges and not ne:
                continue
            program.set("base", first)
            GL.glBindVertexArray(edge if edges else fill)
            if edges:
                GL.glDrawArraysInstanced(GL.GL_LINES, 0, ne, count)
            else:
                GL.glDrawElementsInstanced(GL.GL_TRIANGLES, n, GL.GL_UNSIGNED_INT, None, count)

    def _screen(self):
        GL.glBindVertexArray(self.empty_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)

    def _draw_shadows(self, cam, bodies):
        lo = (bodies.centers - bodies.radii[:, None])[bodies.visible].min(axis=0)
        hi = (bodies.centers + bodies.radii[:, None])[bodies.visible].max(axis=0)
        center, radius = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2 + 1e-6
        whole = radius
        if radius > cam.distance * 2.2:         # large scene, close view: spend the texels where we look
            center, radius = cam.target.copy(), cam.distance * 2.2
            whole = radius + float(np.linalg.norm(np.maximum(np.abs(hi - center), np.abs(lo - center))))
        radius = 1.12 ** np.ceil(np.log(radius * 1.08) / np.log(1.12))      # steps avoid shimmering
        x = np.cross([0, 1.0, 0], LIGHT)
        x /= np.linalg.norm(x)
        basis = np.array([x, np.cross(LIGHT, x), LIGHT])
        texel = 2 * radius / SHADOW_SIZE
        c = basis @ center
        c[:2] = np.round(c[:2] / texel) * texel
        fit = (radius, *c, whole)
        if not self.shadow_dirty and self._shadow_fit is not None and np.allclose(fit, self._shadow_fit, rtol=1e-9):
            return
        self.shadow_dirty, self._shadow_fit = False, fit
        m = np.eye(4)
        m[:3, :3] = basis / np.array([radius, radius, -whole * 1.1])[:, None]
        m[:3, 3] = -c / np.array([radius, radius, -whole * 1.1])
        self.light_vp, self.shadow_radius = m, radius
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.shadow_fbo)
        GL.glViewport(0, 0, SHADOW_SIZE, SHADOW_SIZE)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(1.5, 3.0)
        self.flat.use(vp=m, bodies=0, mode=0, color=(0, 0, 0, 1))
        self._draw_runs(self.flat, bodies, bodies.runs(bodies.visible))
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)

    def draw(self, vp, w, h, dpr):
        """Render into the multisampled framebuffer and leave it bound, so overlays can be painted
        before `present`. `vp` is the Viewport; w, h are framebuffer pixels."""
        self._resize(w, h)
        GL.glEnable(GL.GL_MULTISAMPLE)      # QPainter may have switched it off
        cam, theme, bodies, flags = vp.camera, vp.theme, vp.bodies, vp.flags
        self._prune(vp.meshes.items)
        GL.glDisable(GL.GL_SCISSOR_TEST)
        GL.glDisable(GL.GL_STENCIL_TEST)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glDisable(GL.GL_BLEND)
        GL.glColorMask(True, True, True, True)
        GL.glDepthMask(True)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LEQUAL)
        GL.glClearDepth(1.0)
        GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)

        shown = bodies.visible if len(bodies) else np.zeros(0, bool)
        shadows = flags["shadows"] and shown.any() and not flags["wireframe"] and not flags["xray"]
        outlined = shown & (bodies.texels[:, 5, :2].max(axis=1) > 0) if len(bodies) else shown
        if len(bodies):
            self.bodies_data.upload(bodies.texels.reshape(-1, 4))
            self.bodies_data.bind(0)
        if shadows:
            self._draw_shadows(cam, bodies)
        if outlined.any():
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.mask_ms_fbo)
            GL.glViewport(0, 0, w, h)
            GL.glClearColor(0, 0, 0, 0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT)
            GL.glDisable(GL.GL_DEPTH_TEST)
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE)
            self.flat.use(vp=cam.vp, bodies=0, mode=1)
            self._draw_runs(self.flat, bodies, bodies.runs(outlined))
            self._resolve(self.mask_ms_fbo, self.mask_fbo)
            GL.glDisable(GL.GL_BLEND)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.scene_fbo)
        GL.glViewport(0, 0, w, h)
        GL.glClearColor(*theme.bottom, 1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT | GL.GL_STENCIL_BUFFER_BIT)
        GL.glDepthMask(False)
        GL.glDisable(GL.GL_DEPTH_TEST)
        self.background.use(top=theme.top, bottom=theme.bottom)
        self._screen()
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(True)

        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.shadow)
        shade = dict(shadow=1, light_vp=self.light_vp, shadow_texel=1.0 / SHADOW_SIZE, shadow_on=float(shadows))
        ortho = float(not cam.perspective)
        solid = shown & (bodies.colors[:, 3] > 0.995) & (not flags["xray"]) if len(bodies) else shown
        sheer = shown & ~solid
        if len(bodies) and flags["wireframe"]:
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
            GL.glEnable(GL.GL_BLEND)
            self.flat.use(vp=cam.vp, bodies=0, mode=2, color=(0, 0, 0, 0.8))
            self._draw_runs(self.flat, bodies, bodies.runs(shown))
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
            GL.glDisable(GL.GL_BLEND)
        elif len(bodies):
            fill = cam.back * 0.55 - cam.right * 0.65 + cam.up * 0.35
            self.body.use(vp=cam.vp, bodies=0, eye=cam.eye, view_dir=cam.forward, light=LIGHT, fill=fill / np.linalg.norm(fill),
                          sky=theme.sky, earth=theme.earth, select=theme.select, ortho=ortho, alpha=1.0, xray=0.0,
                          bias=self.shadow_radius * 2 / SHADOW_SIZE * 2.5, **shade)
            GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
            GL.glPolygonOffset(1.0, 1.0)
            self._draw_runs(self.body, bodies, bodies.runs(solid))
            GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
            GL.glEnable(GL.GL_BLEND)
            GL.glDepthMask(False)
            self.flat.use(vp=cam.vp, bodies=0, mode=0, color=(*theme.edge, theme.edge_alpha))
            self._draw_runs(self.flat, bodies, bodies.runs(solid), edges=True)
            GL.glDepthMask(True)

        GL.glEnable(GL.GL_BLEND)
        if flags["grid"] or (shadows and vp.has_ground):
            k = cam.distance if not cam.perspective else 1.0
            GL.glDepthMask(False)
            GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)        # premultiplied
            on = float(flags["grid"])
            self.grid.use(vp=cam.vp, eye=cam.eye, dir=cam.forward, right=cam.right * cam.tan_x * k, up=cam.up * cam.tan_y * k,
                          ortho=ortho, pixel=float(cam.world_per_pixel(cam.target[None])[0]) * 0.25 / dpr,
                          reach=max(cam.distance * 14, abs(cam.eye[2]) * 14), grid_alpha=theme.grid_alpha * on,
                          ground_alpha=theme.ground_alpha * on * vp.has_ground,
                          shadow_alpha=theme.shadow_alpha if shadows and vp.has_ground else 0.0,
                          grid=theme.grid, ground=theme.ground, axis_x=AXES[0],
                          axis_y=AXES[1], axes=on, **shade)
            self._screen()
            GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(True)

        if sheer.any() and not flags["wireframe"]:
            rows = np.flatnonzero(sheer)
            rows = rows[np.argsort(-((bodies.centers[rows] - cam.eye) @ cam.forward))]
            GL.glDepthMask(False)
            for i in rows:
                run = [(int(i), 1)]
                self.body.use(alpha=0.30 if flags["xray"] else 1.0, xray=float(flags["xray"]))
                GL.glEnable(GL.GL_CULL_FACE)
                for face in (GL.GL_FRONT, GL.GL_BACK):      # inside first, then outside
                    GL.glCullFace(face)
                    self._draw_runs(self.body, bodies, run)
                GL.glDisable(GL.GL_CULL_FACE)
                self.flat.use(vp=cam.vp, mode=0, color=(*theme.edge, theme.edge_alpha * 0.7))
                self._draw_runs(self.flat, bodies, run, edges=True)
            GL.glDepthMask(True)

        lamp = cam.back * 0.7 - cam.right * 0.35 + cam.up * 0.62
        self.glyph.use(vp=cam.vp, parts=2, lamp=lamp / np.linalg.norm(lamp))
        self.line.use(vp=cam.vp, parts=2, size=(w, h), dpr=float(dpr), halo=theme.halo, halo_width=1.0)
        for name, batch in vp.annotation_batches():
            self._annotate(name, batch)

        if outlined.any():
            GL.glDisable(GL.GL_DEPTH_TEST)
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.mask)
            self.outline.use(mask=1, width=2.6 * dpr, select=theme.select, hover=theme.hover)
            self._screen()
            GL.glEnable(GL.GL_DEPTH_TEST)

        gizmo = vp.gizmo_batch()
        if gizmo is not None:
            GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
            if vp.gizmo.tool.value == "rotate":         # invisible ball hides the far half of the rings
                self._occluder(vp)
            self._annotate("gizmo", gizmo, see_through=False)

        # Leave a clean state for QPainter
        GL.glDepthMask(True)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glCullFace(GL.GL_BACK)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        for unit in (2, 1, 0):
            GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
            GL.glBindTexture(GL.GL_TEXTURE_BUFFER, 0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

    def _annotate(self, name, batch, see_through=True):
        if batch.empty:
            return
        gpu = self.batches.get(name)
        if gpu is None:
            gpu = self.batches[name] = GpuBatch()
        gpu.sync(batch)
        if see_through:
            GL.glDepthFunc(GL.GL_GREATER)
            gpu.draw(self.glyph, self.line, hidden=True)
            GL.glDepthFunc(GL.GL_LEQUAL)
        gpu.draw(self.glyph, self.line, hidden=False)

    def _occluder(self, vp):
        batch = vp.occluder_batch()
        gpu = self.batches.setdefault("occluder", GpuBatch())
        gpu.sync(batch)
        GL.glColorMask(False, False, False, False)
        gpu.draw(self.glyph, self.line, hidden=False)
        GL.glColorMask(True, True, True, True)
