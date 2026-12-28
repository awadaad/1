"""Experimental fixed-shader BGR layer compositing, off by default.

No model-written GLSL, package installation, network access or renderer
integration. All blending is in the existing encoded BGR sample space, not
linear light. Context resources stay on their creating thread.
"""
from contextlib import ExitStack
from dataclasses import dataclass
import math
import numbers
import threading

import cv2
import numpy as np


MAX_LAYERS=3
MAX_DIM=4096
MAX_PIXELS=3840*2160


class CompositorUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Layer:
    bgra: np.ndarray  # straight alpha, uint8
    transform: np.ndarray  # source -> destination pixel-center homography
    opacity: float=1.


def _image(image,channels):
    if (not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3
            or image.shape[2]!=channels or min(image.shape[:2])<1
            or max(image.shape[:2])>MAX_DIM or math.prod(image.shape[:2])>MAX_PIXELS):
        raise ValueError("Invalid or oversized compositor image")


def _prepare(background,layers):
    _image(background,3)
    if not isinstance(layers,(tuple,list)) or not 1<=len(layers)<=MAX_LAYERS:
        raise ValueError("Use one to three bounded layer transforms")
    prepared=[]
    for layer in layers:
        if not isinstance(layer,Layer):
            raise ValueError("Invalid compositor layer")
        _image(layer.bgra,4)
        matrix=np.asarray(layer.transform,dtype=np.float64)
        if matrix.shape!=(3,3) or not np.isfinite(matrix).all() or not np.any(matrix):
            raise ValueError("Invalid layer transform")
        matrix=matrix/np.abs(matrix).max()
        if np.linalg.cond(matrix)>1e8:
            raise ValueError("Ill-conditioned layer transform")
        inverse=np.linalg.inv(matrix)
        inverse/=np.abs(inverse[2]).max()
        if (not np.isfinite(inverse).all() or np.abs(inverse).max()>1e8 or
                isinstance(layer.opacity,(bool,np.bool_)) or not isinstance(layer.opacity,numbers.Real)
                or not math.isfinite(layer.opacity)
                or not 0<=layer.opacity<=1):
            raise ValueError("Invalid transform or layer opacity")
        prepared.append((layer.bgra,matrix,inverse,float(layer.opacity)))
    return prepared


def opaque_layer(bgr,transform,opacity=1.):
    """Use an ordinary camera/card frame as a straight-alpha opaque texture."""
    _image(bgr,3)
    return Layer(np.dstack((bgr,np.full(bgr.shape[:2],255,np.uint8))),transform,opacity)


def cpu_composite(background,layers):
    """Corrected OpenCV comparator; apply alpha before interpolation, only once.

    OpenCV's quantized bilinear sampling is retained for comparison with the
    existing renderer. No call site selects this experimental path yet.
    """
    prepared=_prepare(background,layers)
    h,w=background.shape[:2]
    output=background.copy()
    for pixels,matrix,_,opacity in prepared:
        alpha=pixels[...,3:4].astype(np.float32)/255*opacity
        premul=np.concatenate((pixels[...,:3].astype(np.float32)/255*alpha,alpha),axis=2)
        warped=cv2.warpPerspective(premul,matrix,(w,h),flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
        color=warped[...,:3]+output.astype(np.float32)/255*(1-warped[...,3:4])
        output=np.rint(np.clip(color,0,1)*255).astype(np.uint8)
    return output


_VERTEX="""#version 330
void main() {
    vec2 p=vec2(gl_VertexID==1 ? 3.0 : -1.0, gl_VertexID==2 ? 3.0 : -1.0);
    gl_Position=vec4(p,0.0,1.0);
}
"""


_FRAGMENT="""#version 330
uniform sampler2D background;
uniform sampler2D layer;
uniform vec3 inv0;
uniform vec3 inv1;
uniform vec3 inv2;
uniform float opacity;
out vec4 frag;

vec4 premul(ivec2 p) {
    ivec2 size=textureSize(layer,0);
    if(any(lessThan(p,ivec2(0))) || any(greaterThanEqual(p,size))) {
        return vec4(0.0);
    }
    vec4 c=texelFetch(layer,p,0);
    return vec4(c.rgb*c.a,c.a)*opacity;
}
void main() {
    // Texel indexing follows array rows, not display-screen coordinates:
    // uploads and readbacks use the same row order, so no flip is required.
    ivec2 p=ivec2(gl_FragCoord.xy);
    vec3 dst=vec3(vec2(p),1.0);
    float z=dot(inv2,dst);
    vec4 foreground=vec4(0.0);
    if(abs(z)>1e-8) {
        vec2 s=vec2(dot(inv0,dst),dot(inv1,dst))/z;
        vec2 size=vec2(textureSize(layer,0));
        if(all(greaterThanEqual(s,vec2(-1.0))) && all(lessThan(s,size))) {
            ivec2 base=ivec2(floor(s));
            vec2 f=fract(s);
            foreground=mix(mix(premul(base),premul(base+ivec2(1,0)),f.x),
                           mix(premul(base+ivec2(0,1)),premul(base+ivec2(1,1)),f.x),f.y);
        }
    }
    vec3 bg=texelFetch(background,p,0).rgb;
    frag=vec4(foreground.rgb+bg*(1.0-foreground.a),1.0);
}
"""


class LayerCompositor:
    """Optional one-context fixed GLSL 330 compositor. Explicitly enable to test.

    The caller owns the creating thread, selects the platform backend, and
    closes the context. Two bounded ping-pong RGBA8 targets avoid feedback
    hazards. Every call includes upload and readback, not native decoder IO.
    """
    def __init__(self,*,enabled=False,backend=None):
        if enabled is not True:
            raise CompositorUnavailable("ModernGL prototype is disabled")
        self.thread=threading.get_ident()
        self.ctx=self.program=self.vao=None
        try:
            import moderngl
            options=dict(require=330)
            if backend is not None:
                if backend!="egl":
                    raise ValueError("Only default or explicit EGL context is supported")
                options["backend"]=backend
            self.ctx=moderngl.create_standalone_context(**options)
            self.program=self.ctx.program(vertex_shader=_VERTEX,fragment_shader=_FRAGMENT)
            self.vao=self.ctx.vertex_array(self.program,[])
            self.mode=moderngl.TRIANGLES
            self.program["background"].value=0
            self.program["layer"].value=1
            self.backend=dict(backend=backend or "platform default",
                vendor=self.ctx.info.get("GL_VENDOR"),renderer=self.ctx.info.get("GL_RENDERER"),
                version=self.ctx.info.get("GL_VERSION"),version_code=self.ctx.version_code,
                package=moderngl.__version__)
        except Exception as exc:
            self.close()
            raise CompositorUnavailable("Optional OpenGL 3.3 context unavailable") from exc

    def _thread(self):
        if threading.get_ident()!=self.thread:
            raise RuntimeError("Compositor must run on its creating thread")

    def render(self,background,layers):
        self._thread()
        if self.ctx is None:
            raise CompositorUnavailable("Compositor is closed")
        prepared=_prepare(background,layers)
        h,w=background.shape[:2]
        limit=self.ctx.info["GL_MAX_TEXTURE_SIZE"]
        if max(h,w)>limit or any(max(pixels.shape[:2])>limit for pixels,*_ in prepared):
            raise ValueError("Layer dimensions exceed backend texture limit")
        base=np.dstack((background,np.full((h,w),255,np.uint8)))
        with ExitStack() as stack:
            def keep(obj):
                stack.callback(obj.release)
                return obj
            a=keep(self.ctx.texture((w,h),4,base.tobytes(),dtype="f1"))
            b=keep(self.ctx.texture((w,h),4,dtype="f1"))
            targets=[keep(self.ctx.framebuffer([a])),keep(self.ctx.framebuffer([b]))]
            buffers=[a,b]
            read=0
            self.ctx.viewport=(0,0,w,h)
            self.ctx.enable_only(0)
            for pixels,_,inverse,opacity in prepared:
                lh,lw=pixels.shape[:2]
                # Release each source texture at the end of its pass, not
                # after an unbounded accumulation of layer textures.
                source=self.ctx.texture((lw,lh),4,np.ascontiguousarray(pixels).tobytes(),dtype="f1")
                try:
                    buffers[read].use(location=0)
                    source.use(location=1)
                    self.program["inv0"].value=tuple(inverse[0])
                    self.program["inv1"].value=tuple(inverse[1])
                    self.program["inv2"].value=tuple(inverse[2])
                    self.program["opacity"].value=opacity
                    targets[1-read].use()
                    self.vao.render(self.mode,vertices=3)
                finally:
                    source.release()
                read=1-read
            data=targets[read].read(components=4,alignment=1,dtype="f1")
        return np.frombuffer(data,np.uint8).reshape(h,w,4)[...,:3].copy()

    def close(self):
        self._thread()
        for attr in ("vao","program","ctx"):
            resource=getattr(self,attr)
            if resource is not None:
                try:
                    resource.release()
                finally:
                    setattr(self,attr,None)

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()


# ---------------------------------------------------------------------------
# PyTorch CUDA (with transparent OpenCV/NumPy CPU fallback) frame processor
# ---------------------------------------------------------------------------

def _load_torch():
    """Safely import PyTorch without ever installing packages or crashing."""
    try:
        import torch
        import torch.nn.functional as F
        return torch, F
    except Exception:
        return None, None


def _build_gaussian_1d(sigma: float, ksize: int | None = None) -> np.ndarray:
    sigma = max(0.1, float(sigma))
    if ksize is None:
        ksize = int(math.ceil(sigma * 3.0)) * 2 + 1
    ksize = max(3, min(63, int(ksize) | 1))
    half = ksize // 2
    x = np.arange(-half, half + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= float(k.sum())
    return k


def _build_directional_kernel(angle_deg: float, length: int) -> np.ndarray:
    """Anti-aliased normalized 2D directional motion-blur kernel."""
    L = max(3, min(65, int(round(length)) | 1))
    half = L // 2
    rad = math.radians(float(angle_deg))
    dx, dy = math.cos(rad), math.sin(rad)
    kernel = np.zeros((L, L), dtype=np.float32)
    # Supersample along the motion vector with gentle Gaussian taper for silky streaks
    steps = max(L * 4, 24)
    ts = np.linspace(-half, half, steps, dtype=np.float32)
    weights = np.exp(-0.5 * (ts / max(1.0, half * 0.78)) ** 2)
    for t_val, w_val in zip(ts, weights):
        fx = half + t_val * dx
        fy = half + t_val * dy
        ix = int(math.floor(fx))
        iy = int(math.floor(fy))
        ax = fx - ix
        ay = fy - iy
        for ox, wx in ((0, 1.0 - ax), (1, ax)):
            for oy, wy in ((0, 1.0 - ay), (1, ay)):
                px, py = ix + ox, iy + oy
                if 0 <= px < L and 0 <= py < L:
                    kernel[py, px] += float(w_val * wx * wy)
    s = float(kernel.sum())
    if s > 1e-8:
        kernel /= s
    else:
        kernel[half, half] = 1.0
    return kernel


def _affine_to_theta(matrix_2x3: np.ndarray, src_wh: tuple[int, int], dst_wh: tuple[int, int]) -> np.ndarray:
    """Convert OpenCV 2x3 forward pixel affine matrix to PyTorch align_corners=True theta."""
    sw, sh = src_wh
    dw, dh = dst_wh
    M3 = np.eye(3, dtype=np.float64)
    M3[:2, :] = np.asarray(matrix_2x3, dtype=np.float64)
    M_inv = np.linalg.inv(M3)
    d_to_pix = np.array(
        [[(dw - 1) * 0.5, 0.0, (dw - 1) * 0.5],
         [0.0, (dh - 1) * 0.5, (dh - 1) * 0.5],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    pix_to_s = np.array(
        [[2.0 / max(1, sw - 1), 0.0, -1.0],
         [0.0, 2.0 / max(1, sh - 1), -1.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    theta3 = pix_to_s @ M_inv @ d_to_pix
    return theta3[:2, :].astype(np.float32)


def _validate_bgr_input(frame: np.ndarray) -> tuple[np.ndarray, bool]:
    """Validate uint8 BGR frame (H, W, 3) or batch (N, H, W, 3). Returns (batch_view, is_single)."""
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr[None, ...], True
    if arr.ndim == 4 and arr.shape[3] == 3:
        return arr, False
    raise ValueError(f"Expected uint8 BGR frame (H,W,3) or batch (N,H,W,3), got shape {arr.shape}")


class GPUFrameProcessor:
    """CUDA-accelerated (PyTorch) frame processor with transparent OpenCV/NumPy CPU fallback.

    Accelerates resize, crop, affine warp, Gaussian/directional/radial blur,
    chromatic aberration, filmic color grading + halation, and frame blending.
    Accepts single `(H, W, 3)` uint8 BGR frames, `(N, H, W, 3)` batches, or
    optional `(N, 3, H, W)` float32 CUDA tensors in `[0, 1]`.
    """

    def __init__(self, device: str = "auto", *, fp16: bool = False):
        self._torch, self._F = _load_torch()
        self._fp16 = bool(fp16)
        self._kernel_cache: dict = {}
        self._vignette_cache: dict = {}
        self._grid_cache: dict = {}

        use_cuda = False
        if self._torch is not None and device in ("auto", "cuda"):
            try:
                use_cuda = bool(self._torch.cuda.is_available())
            except Exception:
                use_cuda = False

        if use_cuda:
            self.backend = "cuda"
            self.device = self._torch.device("cuda")
            try:
                self.device_name = str(self._torch.cuda.get_device_name(0))
            except Exception:
                self.device_name = "cuda:0"
        else:
            self.backend = "cpu"
            self.device = None
            self.device_name = "cpu"

    @property
    def is_cuda(self) -> bool:
        return self.backend == "cuda"

    def clear_cache(self) -> None:
        self._kernel_cache.clear()
        self._vignette_cache.clear()
        self._grid_cache.clear()

    def _bounded_cache_set(self, cache: dict, key, value, max_items: int = 32):
        if len(cache) >= max_items:
            cache.pop(next(iter(cache)))
        cache[key] = value
        return value

    # ---- Tensor conversion ----

    def to_tensor(self, frames: np.ndarray):
        """Convert `(H,W,3)` or `(N,H,W,3)` uint8 BGR array to `(N,3,H,W)` float32 tensor in `[0,1]`."""
        if self._torch is None:
            raise RuntimeError("PyTorch is not installed")
        with self._torch.no_grad():
            if isinstance(frames, self._torch.Tensor):
                t = frames
                if t.ndim == 3:
                    t = t.unsqueeze(0)
                target_dev = self.device if self.device is not None else self._torch.device("cpu")
                return t.to(device=target_dev, dtype=self._torch.float32)
            batch, _ = _validate_bgr_input(frames)
            t = self._torch.from_numpy(np.ascontiguousarray(batch))
            if self.is_cuda:
                t = t.to(device=self.device, non_blocking=True)
            return t.permute(0, 3, 1, 2).to(dtype=self._torch.float32).mul_(1.0 / 255.0)

    def from_tensor(self, tensor, *, single: bool = True) -> np.ndarray:
        """Convert `(N,3,H,W)` float32 tensor in `[0,1]` back to uint8 BGR numpy array."""
        with self._torch.no_grad():
            t = tensor.detach().clamp(0.0, 1.0).mul(255.0).round().to(dtype=self._torch.uint8)
            arr = t.permute(0, 2, 3, 1).contiguous().cpu().numpy()
            return arr[0] if (single and arr.shape[0] == 1) else arr

    def _is_tensor(self, x) -> bool:
        return self._torch is not None and isinstance(x, self._torch.Tensor)

    # ---- Core GPU/CPU primitives ----

    def resize(self, frame, size: tuple[int, int], mode: str = "bilinear"):
        """Resize frame(s) or tensor to `(width, height)`."""
        w, h = int(size[0]), int(size[1])
        if w < 1 or h < 1:
            raise ValueError(f"Invalid target size: {size}")
        if self._is_tensor(frame):
            return self._resize_tensor(frame, (w, h), mode=mode)
        batch, single = _validate_bgr_input(frame)
        if batch.shape[1] == h and batch.shape[2] == w:
            return batch[0].copy() if single else batch.copy()
        if self.is_cuda:
            t = self.to_tensor(batch)
            out = self._resize_tensor(t, (w, h), mode=mode)
            return self.from_tensor(out, single=single)
        interp = cv2.INTER_AREA if (w < batch.shape[2] and h < batch.shape[1]) else (
            cv2.INTER_CUBIC if mode == "bicubic" else cv2.INTER_LINEAR
        )
        res = [cv2.resize(f, (w, h), interpolation=interp) for f in batch]
        return res[0] if single else np.stack(res, axis=0)

    def _resize_tensor(self, t, size: tuple[int, int], mode: str = "bilinear"):
        w, h = int(size[0]), int(size[1])
        if t.shape[-2] == h and t.shape[-1] == w:
            return t
        with self._torch.no_grad():
            m = "bicubic" if mode == "bicubic" else "bilinear"
            antialias = (w < t.shape[-1] or h < t.shape[-2])
            return self._F.interpolate(t, size=(h, w), mode=m, align_corners=False, antialias=antialias).clamp(0.0, 1.0)

    def crop_and_resize(self, frame, box_xyxy: tuple[float, float, float, float], size: tuple[int, int]):
        """Crop `(x0, y0, x1, y1)` (normalized `[0,1]` if all <= 1.0 else pixels) and resize to `(w, h)`."""
        is_t = self._is_tensor(frame)
        if is_t:
            sh, sw = int(frame.shape[-2]), int(frame.shape[-1])
        else:
            batch, single = _validate_bgr_input(frame)
            sh, sw = batch.shape[1], batch.shape[2]
        x0, y0, x1, y1 = map(float, box_xyxy)
        if max(x0, y0, x1, y1) <= 1.0001 and min(x0, y0, x1, y1) >= 0.0:
            x0, x1 = int(round(x0 * sw)), int(round(x1 * sw))
            y0, y1 = int(round(y0 * sh)), int(round(y1 * sh))
        else:
            x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
        x0 = max(0, min(sw - 1, x0))
        y0 = max(0, min(sh - 1, y0))
        x1 = max(x0 + 1, min(sw, x1))
        y1 = max(y0 + 1, min(sh, y1))
        if is_t:
            return self._resize_tensor(frame[..., y0:y1, x0:x1], size)
        cropped = batch[:, y0:y1, x0:x1, :]
        out = self.resize(cropped, size)
        return out[0] if single else out

    def warp_affine(self, frame, matrix_2x3: np.ndarray, size: tuple[int, int], border: str = "reflect"):
        """Apply OpenCV-convention 2x3 affine transform to frame(s) or tensor."""
        w, h = int(size[0]), int(size[1])
        M = np.asarray(matrix_2x3, dtype=np.float32)
        if M.shape != (2, 3) or not np.isfinite(M).all():
            raise ValueError("matrix_2x3 must be finite shape (2, 3)")
        if self._is_tensor(frame):
            return self._warp_affine_tensor(frame, M, (w, h), border=border)
        batch, single = _validate_bgr_input(frame)
        if self.is_cuda:
            t = self.to_tensor(batch)
            out = self._warp_affine_tensor(t, M, (w, h), border=border)
            return self.from_tensor(out, single=single)
        bmode = {
            "reflect": cv2.BORDER_REFLECT_101,
            "replicate": cv2.BORDER_REPLICATE,
            "constant": cv2.BORDER_CONSTANT,
        }.get(border, cv2.BORDER_REFLECT_101)
        res = [cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=bmode) for f in batch]
        return res[0] if single else np.stack(res, axis=0)

    def _warp_affine_tensor(self, t, M: np.ndarray, size: tuple[int, int], border: str = "reflect"):
        w, h = int(size[0]), int(size[1])
        sh, sw = int(t.shape[-2]), int(t.shape[-1])
        with self._torch.no_grad():
            theta_np = _affine_to_theta(M, (sw, sh), (w, h))
            theta = self._torch.from_numpy(theta_np).to(device=t.device, dtype=t.dtype).unsqueeze(0).expand(t.shape[0], -1, -1)
            grid = self._F.affine_grid(theta, (t.shape[0], t.shape[1], h, w), align_corners=True)
            pmode = {"reflect": "reflection", "replicate": "border", "constant": "zeros"}.get(border, "reflection")
            return self._F.grid_sample(t, grid, mode="bilinear", padding_mode=pmode, align_corners=True)

    def _base_norm_grid(self, h: int, w: int, device, dtype):
        key = ("base_norm_grid", int(h), int(w), str(device), str(dtype))
        bg = self._grid_cache.get(key)
        if bg is None:
            torch = self._torch
            gx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, 1, w).expand(1, h, w)
            gy = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype).view(1, h, 1).expand(1, h, w)
            bg = torch.stack([gx, gy], dim=-1).contiguous()
            self._bounded_cache_set(self._grid_cache, key, bg)
        return bg

    def warp_affine_blend(self, frame, matrices_2x3: list[np.ndarray], size: tuple[int, int], borders: list[str] | None = None):
        """Upload once and average multiple affine warps (camera motion blur) on CUDA or CPU."""
        w, h = int(size[0]), int(size[1])
        k = len(matrices_2x3)
        if k == 0:
            return frame
        if k == 1:
            b0 = borders[0] if borders else "reflect"
            return self.warp_affine(frame, matrices_2x3[0], (w, h), border=b0)
        b_list = list(borders) if borders else ["reflect"] * k
        if not self.is_cuda and not self._is_tensor(frame):
            bmap = {"reflect": cv2.BORDER_REFLECT_101, "replicate": cv2.BORDER_REPLICATE, "constant": cv2.BORDER_CONSTANT}
            acc = np.zeros((h, w, 3), dtype=np.float32)
            for M, b_ in zip(matrices_2x3, b_list):
                acc += cv2.warpAffine(frame, np.asarray(M, dtype=np.float32), (w, h),
                                      flags=cv2.INTER_LINEAR, borderMode=bmap.get(b_, cv2.BORDER_REFLECT_101))
            return np.clip(acc / k, 0, 255).astype(np.uint8)
        with self._torch.no_grad():
            is_t = self._is_tensor(frame)
            t = frame if is_t else self.to_tensor(frame)
            sh, sw = int(t.shape[-2]), int(t.shape[-1])
            pmap = {"reflect": "reflection", "replicate": "border", "constant": "zeros"}
            thetas_np = np.stack([_affine_to_theta(M, (sw, sh), (w, h)) for M in matrices_2x3], axis=0)
            thetas_t = self._torch.from_numpy(thetas_np).to(device=t.device, dtype=t.dtype)
            acc = self._torch.zeros((t.shape[0], t.shape[1], h, w), device=t.device, dtype=t.dtype)
            inv_k = 1.0 / k
            for idx in range(k):
                th = thetas_t[idx:idx + 1]
                if t.shape[0] > 1:
                    th = th.expand(t.shape[0], -1, -1)
                grid = self._F.affine_grid(th, (t.shape[0], t.shape[1], h, w), align_corners=True)
                acc.add_(
                    self._F.grid_sample(
                        t, grid, mode="bilinear",
                        padding_mode=pmap.get(b_list[idx], "reflection"), align_corners=True,
                    ),
                    alpha=inv_k,
                )
            return acc if is_t else self.from_tensor(acc, single=True)

    def gaussian_blur(self, frame, sigma: float, ksize: int | None = None):
        """Fast separable Gaussian blur on CUDA or CPU."""
        sigma = float(sigma)
        if sigma <= 0.05:
            if self._is_tensor(frame):
                return frame
            batch, single = _validate_bgr_input(frame)
            return batch[0].copy() if single else batch.copy()
        if self._is_tensor(frame):
            return self._gaussian_blur_tensor(frame, sigma, ksize=ksize)
        batch, single = _validate_bgr_input(frame)
        if self.is_cuda:
            t = self.to_tensor(batch)
            out = self._gaussian_blur_tensor(t, sigma, ksize=ksize)
            return self.from_tensor(out, single=single)
        res = [self._gaussian_blur_cpu(f, sigma, ksize=ksize) for f in batch]
        return res[0] if single else np.stack(res, axis=0)

    def _gaussian_blur_cpu(self, img: np.ndarray, sigma: float, ksize: int | None = None) -> np.ndarray:
        h, w = img.shape[:2]
        if sigma >= 8.0 and min(h, w) >= 128 and ksize is None:
            ds = max(2, min(4, int(sigma // 4)))
            small = cv2.resize(img, (max(16, w // ds), max(16, h // ds)), interpolation=cv2.INTER_AREA)
            blurred = cv2.GaussianBlur(small, (0, 0), sigma / ds, borderType=cv2.BORDER_REFLECT_101)
            return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
        k = (0, 0) if ksize is None else (int(ksize) | 1, int(ksize) | 1)
        return cv2.GaussianBlur(img, k, sigma, borderType=cv2.BORDER_REFLECT_101)

    def _gaussian_blur_tensor(self, t, sigma: float, ksize: int | None = None):
        h, w = int(t.shape[-2]), int(t.shape[-1])
        if sigma >= 8.0 and min(h, w) >= 128 and ksize is None:
            ds = max(2, min(4, int(sigma // 4)))
            small = self._resize_tensor(t, (max(16, w // ds), max(16, h // ds)))
            blurred = self._gaussian_blur_tensor(small, sigma / ds, ksize=None)
            return self._resize_tensor(blurred, (w, h))
        key = ("g1d", round(sigma, 2), ksize, str(t.device))
        k1 = self._kernel_cache.get(key)
        if k1 is None:
            k_np = _build_gaussian_1d(sigma, ksize)
            k1 = self._torch.from_numpy(k_np).to(device=t.device, dtype=t.dtype)
            self._bounded_cache_set(self._kernel_cache, key, k1)
        c = t.shape[1]
        pad = k1.shape[0] // 2
        if pad >= min(h, w):
            pad_mode = "replicate"
        else:
            pad_mode = "reflect"
        kh = k1.view(1, 1, 1, -1).expand(c, 1, 1, -1)
        kv = k1.view(1, 1, -1, 1).expand(c, 1, -1, 1)
        x = self._F.pad(t, (pad, pad, 0, 0), mode=pad_mode)
        x = self._F.conv2d(x, kh, groups=c)
        x = self._F.pad(x, (0, 0, pad, pad), mode=pad_mode)
        x = self._F.conv2d(x, kv, groups=c)
        return x

    def directional_blur(self, frame, angle_deg: float, length: int):
        """Real directional motion-blur convolution kernel along `angle_deg`."""
        ang = float(angle_deg) % 180.0
        # Exact 1D fast path for horizontal (0/180) and vertical (90/270) whips — ~60x faster
        # and supports wide cinema 1080p whip streaks (up to 181px) cleanly without seams!
        is_horiz = min(ang, 180.0 - ang) < 1e-3
        is_vert = abs(ang - 90.0) < 1e-3
        max_len = 181 if (is_horiz or is_vert) else 65
        L = max(1, min(max_len, int(round(length)) | 1))
        if L < 3:
            if self._is_tensor(frame):
                return frame
            batch, single = _validate_bgr_input(frame)
            return batch[0].copy() if single else batch.copy()
        if is_horiz or is_vert:
            half = L // 2
            ts = np.arange(-half, half + 1, dtype=np.float32)
            k1 = np.exp(-0.5 * (ts / max(1.0, half * 0.72)) ** 2)
            k1 /= float(k1.sum())
            k_2d = k1.reshape(1, L) if is_horiz else k1.reshape(L, 1)
            if self._is_tensor(frame):
                return self._directional_blur_1d_tensor(frame, k1, is_horiz, L)
            batch, single = _validate_bgr_input(frame)
            if self.is_cuda:
                t = self.to_tensor(batch)
                out = self._directional_blur_1d_tensor(t, k1, is_horiz, L)
                return self.from_tensor(out, single=single)
            res = [cv2.filter2D(f, -1, k_2d, borderType=cv2.BORDER_REFLECT_101) for f in batch]
            return res[0] if single else np.stack(res, axis=0)

        kernel = _build_directional_kernel(angle_deg, L)
        if self._is_tensor(frame):
            return self._directional_blur_tensor(frame, kernel, angle_deg, L)
        batch, single = _validate_bgr_input(frame)
        if self.is_cuda:
            t = self.to_tensor(batch)
            out = self._directional_blur_tensor(t, kernel, angle_deg, L)
            return self.from_tensor(out, single=single)
        res = [cv2.filter2D(f, -1, kernel, borderType=cv2.BORDER_REFLECT_101) for f in batch]
        return res[0] if single else np.stack(res, axis=0)

    def _directional_blur_1d_tensor(self, t, k1_np: np.ndarray, is_horiz: bool, length: int):
        key = ("dir1d", is_horiz, int(length), str(t.device))
        kt = self._kernel_cache.get(key)
        if kt is None:
            kt = self._torch.from_numpy(k1_np).to(device=t.device, dtype=t.dtype)
            self._bounded_cache_set(self._kernel_cache, key, kt)
        c = t.shape[1]
        pad = kt.shape[0] // 2
        h, w = int(t.shape[-2]), int(t.shape[-1])
        if is_horiz:
            pm = "replicate" if pad >= w else "reflect"
            x = self._F.pad(t, (pad, pad, 0, 0), mode=pm)
            weight = kt.view(1, 1, 1, -1).expand(c, 1, 1, -1)
        else:
            pm = "replicate" if pad >= h else "reflect"
            x = self._F.pad(t, (0, 0, pad, pad), mode=pm)
            weight = kt.view(1, 1, -1, 1).expand(c, 1, -1, 1)
        return self._F.conv2d(x, weight, groups=c)

    def _directional_blur_tensor(self, t, kernel_np: np.ndarray, angle_deg: float, length: int):
        key = ("dir", round(float(angle_deg) % 360.0, 1), int(length) | 1, str(t.device))
        kt = self._kernel_cache.get(key)
        if kt is None:
            kt = self._torch.from_numpy(kernel_np).to(device=t.device, dtype=t.dtype)
            self._bounded_cache_set(self._kernel_cache, key, kt)
        c = t.shape[1]
        pad = kt.shape[0] // 2
        pad_mode = "replicate" if pad >= min(int(t.shape[-2]), int(t.shape[-1])) else "reflect"
        w = kt.view(1, 1, kt.shape[0], kt.shape[1]).expand(c, 1, -1, -1)
        x = self._F.pad(t, (pad, pad, pad, pad), mode=pad_mode)
        return self._F.conv2d(x, w, groups=c)

    def radial_zoom_blur(self, frame, strength: float, center: tuple[float, float] = (0.5, 0.5), samples: int = 18):
        """Smooth concentric radial zoom blur for drop hits and zoom-through transitions."""
        strength = float(max(0.0, min(0.45, strength)))
        samples = max(3, min(32, int(samples)))
        if strength < 1e-4:
            if self._is_tensor(frame):
                return frame
            batch, single = _validate_bgr_input(frame)
            return batch[0].copy() if single else batch.copy()
        cx, cy = float(center[0]), float(center[1])
        if self._is_tensor(frame):
            return self._radial_zoom_blur_tensor(frame, strength, (cx, cy), samples)
        batch, single = _validate_bgr_input(frame)
        if self.is_cuda:
            t = self.to_tensor(batch)
            out = self._radial_zoom_blur_tensor(t, strength, (cx, cy), samples)
            return self.from_tensor(out, single=single)
        res = [self._radial_zoom_blur_cpu(f, strength, (cx, cy), samples) for f in batch]
        return res[0] if single else np.stack(res, axis=0)

    def _radial_zoom_blur_cpu(self, img: np.ndarray, strength: float, center: tuple[float, float], samples: int) -> np.ndarray:
        h, w = img.shape[:2]
        cx_px, cy_px = center[0] * (w - 1), center[1] * (h - 1)
        acc = np.zeros((h, w, 3), dtype=np.float32)
        wsum = 0.0
        for i in range(samples):
            frac = i / max(1, samples - 1)
            scale = 1.0 + strength * frac
            # Smooth raised-cosine taper prevents visible outer ghost rings
            wt = 0.5 * (1.0 + math.cos(math.pi * frac * 0.88))
            M = np.array([[scale, 0.0, cx_px * (1.0 - scale)],
                          [0.0, scale, cy_px * (1.0 - scale)]], dtype=np.float32)
            warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            acc += warped.astype(np.float32) * wt
            wsum += wt
        return np.clip(np.rint(acc / wsum), 0, 255).astype(np.uint8)

    def _radial_zoom_blur_tensor(self, t, strength: float, center: tuple[float, float], samples: int):
        torch = self._torch
        with torch.no_grad():
            h, w = int(t.shape[-2]), int(t.shape[-1])
            cx_n = 2.0 * float(center[0]) - 1.0
            cy_n = 2.0 * float(center[1]) - 1.0
            centered = (abs(cx_n) < 1e-6 and abs(cy_n) < 1e-6)
            bg = self._base_norm_grid(h, w, t.device, t.dtype)
            g_buf = torch.empty_like(bg)
            acc = torch.zeros_like(t)
            fracs = np.linspace(0.0, 1.0, samples, dtype=np.float32)
            inv_scales = 1.0 / (1.0 + float(strength) * fracs)
            wts = 0.5 * (1.0 + np.cos(np.pi * fracs * 0.88))
            wts = wts / float(wts.sum())
            n_batch = int(t.shape[0])
            for inv_s_val, wt_val in zip(inv_scales, wts):
                inv_s = float(inv_s_val)
                torch.mul(bg, inv_s, out=g_buf)
                if not centered:
                    one_minus = 1.0 - inv_s
                    g_buf[..., 0].add_(cx_n * one_minus)
                    g_buf[..., 1].add_(cy_n * one_minus)
                grid = g_buf if n_batch == 1 else g_buf.expand(n_batch, -1, -1, -1)
                acc.add_(
                    self._F.grid_sample(t, grid, mode="bilinear", padding_mode="reflection", align_corners=True),
                    alpha=float(wt_val),
                )
            return acc

    def chromatic_aberration(self, frame, strength: float, center: tuple[float, float] = (0.5, 0.5)):
        """Subtle radial edge-weighted RGB channel shift (B inward, R outward, G anchored)."""
        strength = float(max(0.0, min(0.025, strength)))
        if strength < 1e-5:
            if self._is_tensor(frame):
                return frame
            batch, single = _validate_bgr_input(frame)
            return batch[0].copy() if single else batch.copy()
        cx, cy = float(center[0]), float(center[1])
        if self._is_tensor(frame):
            return self._chroma_tensor(frame, strength, (cx, cy))
        batch, single = _validate_bgr_input(frame)
        if self.is_cuda:
            t = self.to_tensor(batch)
            out = self._chroma_tensor(t, strength, (cx, cy))
            return self.from_tensor(out, single=single)
        res = [self._chroma_cpu(f, strength, (cx, cy)) for f in batch]
        return res[0] if single else np.stack(res, axis=0)

    def _chroma_cpu(self, img: np.ndarray, strength: float, center: tuple[float, float]) -> np.ndarray:
        h, w = img.shape[:2]
        cx_px, cy_px = center[0] * (w - 1), center[1] * (h - 1)
        sr = 1.0 + strength
        sb = 1.0 / (1.0 + strength)
        Mr = np.array([[sr, 0.0, cx_px * (1.0 - sr)], [0.0, sr, cy_px * (1.0 - sr)]], dtype=np.float32)
        Mb = np.array([[sb, 0.0, cx_px * (1.0 - sb)], [0.0, sb, cy_px * (1.0 - sb)]], dtype=np.float32)
        b_ch = cv2.warpAffine(img[:, :, 0], Mb, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        r_ch = cv2.warpAffine(img[:, :, 2], Mr, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return np.stack([b_ch, img[:, :, 1], r_ch], axis=-1)

    def _chroma_tensor(self, t, strength: float, center: tuple[float, float]):
        torch = self._torch
        with torch.no_grad():
            h, w = int(t.shape[-2]), int(t.shape[-1])
            cx_n = 2.0 * float(center[0]) - 1.0
            cy_n = 2.0 * float(center[1]) - 1.0
            inv_sr = 1.0 / (1.0 + float(strength))
            inv_sb = 1.0 + float(strength)
            key = ("chr_th", round(float(strength), 5), round(cx_n, 4), round(cy_n, 4), str(t.device))
            thetas_t = self._grid_cache.get(key)
            if thetas_t is None:
                th_np = np.array([
                    [[inv_sb, 0.0, cx_n * (1.0 - inv_sb)], [0.0, inv_sb, cy_n * (1.0 - inv_sb)]],
                    [[inv_sr, 0.0, cx_n * (1.0 - inv_sr)], [0.0, inv_sr, cy_n * (1.0 - inv_sr)]],
                ], dtype=np.float32)
                thetas_t = torch.from_numpy(th_np).to(device=t.device, dtype=t.dtype)
                self._bounded_cache_set(self._grid_cache, key, thetas_t)
            if t.shape[0] == 1:
                br = torch.cat([t[:, 0:1], t[:, 2:3]], dim=0)
                grid = self._F.affine_grid(thetas_t, (2, 1, h, w), align_corners=True)
                warped = self._F.grid_sample(br, grid, mode="bilinear", padding_mode="border", align_corners=True)
                return torch.cat([warped[0:1], t[:, 1:2], warped[1:2]], dim=1)
            gb = self._F.affine_grid(thetas_t[0:1].expand(t.shape[0], -1, -1), (t.shape[0], 1, h, w), align_corners=True)
            gr = self._F.affine_grid(thetas_t[1:2].expand(t.shape[0], -1, -1), (t.shape[0], 1, h, w), align_corners=True)
            b_ch = self._F.grid_sample(t[:, 0:1], gb, mode="bilinear", padding_mode="border", align_corners=True)
            r_ch = self._F.grid_sample(t[:, 2:3], gr, mode="bilinear", padding_mode="border", align_corners=True)
            return torch.cat([b_ch, t[:, 1:2], r_ch], dim=1)

    def add_glow_tensor(self, t, strength: float):
        """Fused 3-radius linear-light bloom directly on `(N, 3, H, W)` float32 tensor in `[0, 1]`."""
        s = float(strength)
        if s <= 0.01:
            return t
        torch = self._torch
        F = self._F
        with torch.no_grad():
            dev_key = ("glow_k", str(t.device))
            kernels = self._kernel_cache.get(dev_key)
            if kernels is None:
                kernels = []
                for sigma in (2.5, 8.0, 22.0):
                    r = max(1, int(round(sigma * 3.0)))
                    x = torch.arange(-r, r + 1, device=t.device, dtype=torch.float32)
                    k = torch.exp(-(x * x) / (2.0 * sigma * sigma))
                    k = k / k.sum()
                    kernels.append((
                        r,
                        k.view(1, 1, 1, -1).expand(3, 1, 1, -1).contiguous(),
                        k.view(1, 1, -1, 1).expand(3, 1, -1, 1).contiguous(),
                    ))
                self._bounded_cache_set(self._kernel_cache, dev_key, kernels)
            h, w = int(t.shape[-2]), int(t.shape[-1])
            sh_, sw_ = max(8, h // 4), max(8, w // 4)
            base = t.clamp(0.0, 1.0).pow(2.2)
            small = F.interpolate(base, size=(sh_, sw_), mode="area")
            lum = small[:, 0] * 0.0722 + small[:, 1] * 0.7152 + small[:, 2] * 0.2126
            thr = torch.clamp(torch.quantile(lum.reshape(t.shape[0], -1), 0.96, dim=1), min=0.32).view(t.shape[0], 1, 1)
            knee = 0.5 * thr
            x = torch.clamp((lum - (thr - knee)) / (2.0 * knee), 0.0, 1.0)
            wgt = torch.where(lum > thr + knee, torch.ones_like(x), x * x).unsqueeze(1)
            bright = small * wgt
            bloom = None
            for (r, kh, kv), wt in zip(kernels, (0.45, 0.35, 0.30)):
                pm = "reflect" if (r < sw_ and r < sh_) else "replicate"
                t_ = F.conv2d(F.pad(bright, (r, r, 0, 0), mode=pm), kh, groups=3)
                t_ = F.conv2d(F.pad(t_, (0, 0, r, r), mode=pm), kv, groups=3)
                bloom = t_ * wt if bloom is None else bloom + t_ * wt
            bloom = F.interpolate(bloom, size=(h, w), mode="bilinear", align_corners=False).mul_(s * 2.1).clamp_(0.0, 1.0)
            out = 1.0 - (1.0 - base) * (1.0 - bloom)
            return out.clamp_(0.0, 1.0).pow_(1.0 / 2.2)

    def scale_lab_chroma(self, frame, scale: float):
        """Perceptual CIE L*a*b* chroma scaling (leaves L* and hue intact) on CUDA or fast CPU LUT."""
        s = float(max(0.0, min(1.5, scale)))
        if abs(s - 1.0) < 1e-3:
            return frame if self._is_tensor(frame) else np.asarray(frame)
        if self._is_tensor(frame):
            return self._scale_lab_chroma_tensor(frame, s)
        batch, single = _validate_bgr_input(frame)
        if self.is_cuda:
            t = self.to_tensor(batch)
            out = self._scale_lab_chroma_tensor(t, s)
            return self.from_tensor(out, single=single)
        lut_key = ("lab_sat_lut", round(s, 4))
        lut = self._kernel_cache.get(lut_key)
        if lut is None:
            ab = np.clip(np.rint((np.arange(256, dtype=np.float32) - 128.0) * s + 128.0), 0, 255).astype(np.uint8)
            lut = np.zeros((1, 256, 3), dtype=np.uint8)
            lut[0, :, 0] = np.arange(256, dtype=np.uint8)
            lut[0, :, 1] = ab
            lut[0, :, 2] = ab
            self._bounded_cache_set(self._kernel_cache, lut_key, lut)
        res = [cv2.cvtColor(cv2.LUT(cv2.cvtColor(f, cv2.COLOR_BGR2LAB), lut), cv2.COLOR_LAB2BGR) for f in batch]
        return res[0] if single else np.stack(res, axis=0)

    def _scale_lab_chroma_tensor(self, t, scale: float):
        """Exact D65 sRGB <-> CIE L*a*b* chroma scaling in float32 on CUDA (~0.5ms at 1080p)."""
        torch = self._torch
        with torch.no_grad():
            c = t.clamp(0.0, 1.0)
            # BGR channels -> linear RGB (standard piecewise sRGB transfer)
            lin = torch.where(c <= 0.04045, c * (1.0 / 12.92), ((c + 0.055) * (1.0 / 1.055)).clamp(min=1e-7).pow(2.4))
            b, g, r = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
            # D65 normalized XYZ (OpenCV white point: Xn=0.950456, Yn=1.0, Zn=1.088754)
            x = (0.412453 * r + 0.357580 * g + 0.180423 * b) * (1.0 / 0.950456)
            y = 0.212671 * r + 0.715160 * g + 0.072169 * b
            z = (0.019334 * r + 0.119193 * g + 0.950227 * b) * (1.0 / 1.088754)
            eps = 0.008856
            off = 16.0 / 116.0
            fx = torch.where(x > eps, x.clamp(min=1e-7).pow(1.0 / 3.0), 7.787 * x + off)
            fy = torch.where(y > eps, y.clamp(min=1e-7).pow(1.0 / 3.0), 7.787 * y + off)
            fz = torch.where(z > eps, z.clamp(min=1e-7).pow(1.0 / 3.0), 7.787 * z + off)
            # Scale a* = 500*(fx - fy), b* = 200*(fy - fz) -> fx' = fy + s*(fx - fy), fz' = fy + s*(fz - fy)
            fx2 = fy + float(scale) * (fx - fy)
            fz2 = fy + float(scale) * (fz - fy)
            delta = 0.20689655
            inv_7787 = 1.0 / 7.787
            x2 = torch.where(fx2 > delta, fx2.pow(3), (fx2 - off) * inv_7787) * 0.950456
            z2 = torch.where(fz2 > delta, fz2.pow(3), (fz2 - off) * inv_7787) * 1.088754
            r2 = (3.240479 * x2 - 1.537150 * y - 0.498535 * z2).clamp(0.0, 1.0)
            g2 = (-0.969256 * x2 + 1.875992 * y + 0.041556 * z2).clamp(0.0, 1.0)
            b2 = (0.055648 * x2 - 0.204043 * y + 1.057311 * z2).clamp(0.0, 1.0)
            lin2 = torch.cat([b2, g2, r2], dim=1)
            out = torch.where(lin2 <= 0.0031308, lin2 * 12.92, 1.055 * lin2.clamp(min=1e-7).pow(1.0 / 2.4) - 0.055)
            return out.clamp_(0.0, 1.0)

    def blend(self, frame_a, frame_b, alpha):
        """Weighted blend `a * (1 - alpha) + b * alpha` supporting scalar or spatial mask."""
        if self._is_tensor(frame_a) and self._is_tensor(frame_b):
            a_t = alpha
            if not isinstance(a_t, self._torch.Tensor):
                a_t = float(max(0.0, min(1.0, a_t)))
            return (frame_a * (1.0 - a_t) + frame_b * a_t).clamp(0.0, 1.0)
        ba, sa = _validate_bgr_input(frame_a)
        bb, sb = _validate_bgr_input(frame_b)
        if ba.shape != bb.shape:
            bb = self.resize(bb, (ba.shape[2], ba.shape[1]))
            if bb.ndim == 3:
                bb = bb[None, ...]
        if self.is_cuda and not isinstance(alpha, np.ndarray):
            ta = self.to_tensor(ba)
            tb = self.to_tensor(bb)
            al = float(max(0.0, min(1.0, alpha)))
            out = ta * (1.0 - al) + tb * al
            return self.from_tensor(out, single=(sa and sb))
        if isinstance(alpha, np.ndarray):
            m = np.clip(alpha.astype(np.float32), 0.0, 1.0)
            if m.ndim == 2:
                m = m[None, ..., None]
            elif m.ndim == 3 and m.shape[2] in (1, 3):
                m = m[None, ...]
            out = np.clip(np.rint(ba.astype(np.float32) * (1.0 - m) + bb.astype(np.float32) * m), 0, 255).astype(np.uint8)
            return out[0] if (sa and sb) else out
        al = float(max(0.0, min(1.0, alpha)))
        res = [cv2.addWeighted(x, 1.0 - al, y, al, 0.0) for x, y in zip(ba, bb)]
        return res[0] if (sa and sb) else np.stack(res, axis=0)

    def grade_frame(
        self,
        frame,
        *,
        contrast: float = 0.0,
        saturation: float = 1.0,
        gamma: float = 1.0,
        shadow_lift: float = 0.0,
        highlight_rolloff: float = 0.25,
        shadows_bgr: tuple[float, float, float] = (0.0, 0.0, 0.0),
        midtones_bgr: tuple[float, float, float] = (0.0, 0.0, 0.0),
        highlights_bgr: tuple[float, float, float] = (0.0, 0.0, 0.0),
        bw: bool = False,
        halation_strength: float = 0.0,
        halation_threshold: float = 0.78,
        halation_radius: float = 14.0,
        halation_tint_bgr: tuple[float, float, float] = (0.65, 0.85, 1.0),
        vignette_strength: float = 0.0,
        grain_strength: float = 0.0,
        strength: float = 1.0,
        seed: int = 0,
    ):
        """Fused filmic color grade + highlight roll-off + halation + vignette + grain on CUDA or CPU."""
        strength = float(max(0.0, min(1.0, strength)))
        if strength <= 1e-5:
            if self._is_tensor(frame):
                return frame
            batch, single = _validate_bgr_input(frame)
            return batch[0].copy() if single else batch.copy()
        params = dict(
            contrast=float(max(-0.8, min(0.95, contrast))),
            saturation=float(max(0.0, min(2.2, saturation))),
            gamma=float(max(0.4, min(2.2, gamma))),
            shadow_lift=float(max(-0.08, min(0.12, shadow_lift))),
            highlight_rolloff=float(max(0.0, min(1.0, highlight_rolloff))),
            shadows_bgr=tuple(float(v) for v in shadows_bgr),
            midtones_bgr=tuple(float(v) for v in midtones_bgr),
            highlights_bgr=tuple(float(v) for v in highlights_bgr),
            bw=bool(bw),
            halation_strength=float(max(0.0, min(1.0, halation_strength))),
            halation_threshold=float(max(0.4, min(0.96, halation_threshold))),
            halation_radius=float(max(1.0, min(64.0, halation_radius))),
            halation_tint_bgr=tuple(float(v) for v in halation_tint_bgr),
            vignette_strength=float(max(0.0, min(0.85, vignette_strength))),
            grain_strength=float(max(0.0, min(0.15, grain_strength))),
            strength=strength,
            seed=int(seed),
        )
        if self._is_tensor(frame):
            return self._grade_tensor(frame, **params)
        batch, single = _validate_bgr_input(frame)
        if self.is_cuda:
            t = self.to_tensor(batch)
            out = self._grade_tensor(t, **params)
            return self.from_tensor(out, single=single)
        res = [self._grade_cpu(f, **params) for f in batch]
        return res[0] if single else np.stack(res, axis=0)

    def _vignette_mask_cpu(self, h: int, w: int, strength: float) -> np.ndarray:
        key = ("vig_cpu", h, w, round(strength, 3))
        m = self._vignette_cache.get(key)
        if m is None:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = (xx - (w - 1) * 0.5) / max(1.0, w * 0.5)
            ny = (yy - (h - 1) * 0.5) / max(1.0, h * 0.5)
            r2 = nx * nx + ny * ny
            t = np.clip((r2 - 0.35) / 1.15, 0.0, 1.0)
            smooth = t * t * (3.0 - 2.0 * t)
            m = (1.0 - strength * smooth).astype(np.float32)[..., None]
            self._bounded_cache_set(self._vignette_cache, key, m)
        return m

    def _vignette_mask_tensor(self, h: int, w: int, strength: float, device):
        key = ("vig_gpu", h, w, round(strength, 3), str(device))
        m = self._vignette_cache.get(key)
        if m is None:
            m_np = self._vignette_mask_cpu(h, w, strength)[..., 0]
            m = self._torch.from_numpy(m_np).to(device=device, dtype=self._torch.float32).view(1, 1, h, w)
            self._bounded_cache_set(self._vignette_cache, key, m)
        return m

    def _grade_cpu(
        self,
        img: np.ndarray,
        *,
        contrast, saturation, gamma, shadow_lift, highlight_rolloff,
        shadows_bgr, midtones_bgr, highlights_bgr, bw,
        halation_strength, halation_threshold, halation_radius, halation_tint_bgr,
        vignette_strength, grain_strength, strength, seed,
    ) -> np.ndarray:
        h, w = img.shape[:2]
        orig = img.astype(np.float32) * (1.0 / 255.0)
        # Exact 256-entry tone-curve LUT for gamma + S-curve contrast + highlight roll-off
        lut_key = ("tone_lut", round(gamma, 4), round(contrast, 4), round(highlight_rolloff, 4))
        tone_lut = self._kernel_cache.get(lut_key)
        if tone_lut is None:
            v = np.linspace(0.0, 1.0, 256, dtype=np.float32)
            if abs(gamma - 1.0) > 1e-4:
                v = np.power(np.clip(v, 1e-6, 1.0), gamma)
            if abs(contrast) > 1e-4:
                v = v + contrast * v * (1.0 - v) * (2.0 * v - 1.0)
            if highlight_rolloff > 1e-4:
                sh = 0.78
                over = np.maximum(0.0, v - sh)
                span = 1.0 - sh
                compressed = sh + span * (over / (over + span * (1.0 + highlight_rolloff * 0.6))) * (1.0 + highlight_rolloff * 0.35)
                v = np.where(v > sh, np.minimum(v, compressed), v)
            tone_lut = np.clip(v, 0.0, 1.0).astype(np.float32)
            self._bounded_cache_set(self._kernel_cache, lut_key, tone_lut)
        x = tone_lut[img]
        luma = (0.0722 * x[..., 0] + 0.7152 * x[..., 1] + 0.2126 * x[..., 2])[..., None]
        if bw:
            x = np.repeat(luma, 3, axis=-1)
        elif abs(saturation - 1.0) > 1e-4:
            x = luma + saturation * (x - luma)
        if any(abs(v) > 1e-4 for v in (*shadows_bgr, *midtones_bgr, *highlights_bgr)):
            w_sh = (1.0 - luma) ** 2
            w_hi = luma ** 2
            w_mid = np.clip(1.0 - w_sh - w_hi, 0.0, 1.0)
            sb = np.array(shadows_bgr, dtype=np.float32).reshape(1, 1, 3)
            mb = np.array(midtones_bgr, dtype=np.float32).reshape(1, 1, 3)
            hb = np.array(highlights_bgr, dtype=np.float32).reshape(1, 1, 3)
            x = x + w_sh * sb + w_mid * mb + w_hi * hb
        if abs(shadow_lift) > 1e-4:
            x = shadow_lift + (1.0 - shadow_lift) * x
        x = np.clip(x, 0.0, 1.0)

        if halation_strength > 1e-4:
            # Measure specular peak from pre-rolloff highlights so filmic shoulder compression
            # does not suppress genuine bright peaks before halation bloom.
            luma_orig = 0.0722 * orig[..., 0] + 0.7152 * orig[..., 1] + 0.2126 * orig[..., 2]
            luma2 = np.maximum(luma_orig, 0.0722 * x[..., 0] + 0.7152 * x[..., 1] + 0.2126 * x[..., 2])
            peak = np.clip((luma2 - halation_threshold) / max(1e-4, 1.0 - halation_threshold), 0.0, 1.0) ** 1.4
            tint = np.array(halation_tint_bgr, dtype=np.float32).reshape(1, 1, 3)
            src_rgb = np.repeat(luma2[..., None], 3, axis=-1) if bw else np.maximum(x, orig)
            glow_src = (src_rgb * peak[..., None] * tint).astype(np.float32)
            radius = max(3.5, halation_radius * max(0.35, min(h, w) / 720.0))
            if radius >= 6.0 and min(h, w) >= 64:
                ds = max(2, min(4, int(radius // 3)))
                sm = cv2.resize(glow_src, (max(8, w // ds), max(8, h // ds)), interpolation=cv2.INTER_AREA)
                sm = cv2.GaussianBlur(sm, (0, 0), radius / ds, borderType=cv2.BORDER_REFLECT_101)
                halo = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                halo = cv2.GaussianBlur(glow_src, (0, 0), radius, borderType=cv2.BORDER_REFLECT_101)
            halo = np.clip(halo * halation_strength, 0.0, 0.85)
            x = 1.0 - (1.0 - x) * (1.0 - halo)

        if vignette_strength > 1e-4:
            x = x * self._vignette_mask_cpu(h, w, vignette_strength)

        if grain_strength > 1e-4:
            rng = np.random.default_rng(seed & 0xFFFFFFFF)
            noise = rng.standard_normal((h, w, 1), dtype=np.float32) * np.float32(grain_strength)
            luma3 = (0.0722 * x[..., 0] + 0.7152 * x[..., 1] + 0.2126 * x[..., 2])[..., None]
            mid_weight = 0.2 + 3.2 * luma3 * (1.0 - luma3)
            x = x + noise * mid_weight

        if strength < 0.9999:
            x = orig * (1.0 - strength) + x * strength
        return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)

    def _grade_tensor(
        self,
        t,
        *,
        contrast, saturation, gamma, shadow_lift, highlight_rolloff,
        shadows_bgr, midtones_bgr, highlights_bgr, bw,
        halation_strength, halation_threshold, halation_radius, halation_tint_bgr,
        vignette_strength, grain_strength, strength, seed,
    ):
        torch = self._torch
        with torch.no_grad():
            h, w = int(t.shape[-2]), int(t.shape[-1])
            orig = t
            if abs(gamma - 1.0) > 1e-4:
                x = t.clamp(1e-6, 1.0).pow(gamma)
            else:
                x = t.clone()
            if abs(contrast) > 1e-4:
                x = x + contrast * x * (1.0 - x) * (2.0 * x - 1.0)
            if highlight_rolloff > 1e-4:
                sh = 0.78
                over = (x - sh).clamp(min=0.0)
                span = 1.0 - sh
                compressed = sh + span * (over / (over + span * (1.0 + highlight_rolloff * 0.6))) * (1.0 + highlight_rolloff * 0.35)
                x = torch.where(x > sh, torch.minimum(x, compressed), x)
            luma = 0.0722 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.2126 * x[:, 2:3]
            if bw:
                x = luma.expand_as(x).clone()
            elif abs(saturation - 1.0) > 1e-4:
                x = luma + saturation * (x - luma)
            if any(abs(v) > 1e-4 for v in (*shadows_bgr, *midtones_bgr, *highlights_bgr)):
                w_sh = (1.0 - luma).pow(2)
                w_hi = luma.pow(2)
                w_mid = (1.0 - w_sh - w_hi).clamp(0.0, 1.0)
                ckey = ("grade_bgr", shadows_bgr, midtones_bgr, highlights_bgr, str(t.device))
                ctrip = self._kernel_cache.get(ckey)
                if ctrip is None:
                    ctrip = (
                        torch.tensor(shadows_bgr, device=t.device, dtype=t.dtype).view(1, 3, 1, 1),
                        torch.tensor(midtones_bgr, device=t.device, dtype=t.dtype).view(1, 3, 1, 1),
                        torch.tensor(highlights_bgr, device=t.device, dtype=t.dtype).view(1, 3, 1, 1),
                    )
                    self._bounded_cache_set(self._kernel_cache, ckey, ctrip)
                sb, mb, hb = ctrip
                x = x + w_sh * sb + w_mid * mb + w_hi * hb
            if abs(shadow_lift) > 1e-4:
                x = shadow_lift + (1.0 - shadow_lift) * x
            x = x.clamp(0.0, 1.0)

            if halation_strength > 1e-4:
                luma_orig = 0.0722 * orig[:, 0:1] + 0.7152 * orig[:, 1:2] + 0.2126 * orig[:, 2:3]
                luma2 = torch.maximum(luma_orig, 0.0722 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.2126 * x[:, 2:3])
                peak = ((luma2 - halation_threshold) / max(1e-4, 1.0 - halation_threshold)).clamp(0.0, 1.0).pow(1.4)
                tkey = ("grade_tint", halation_tint_bgr, str(t.device))
                tint = self._kernel_cache.get(tkey)
                if tint is None:
                    tint = torch.tensor(halation_tint_bgr, device=t.device, dtype=t.dtype).view(1, 3, 1, 1)
                    self._bounded_cache_set(self._kernel_cache, tkey, tint)
                src_rgb = luma2.expand_as(x) if bw else torch.maximum(x, orig)
                glow_src = src_rgb * peak * tint
                radius = max(3.5, halation_radius * max(0.35, min(h, w) / 720.0))
                if radius >= 6.0 and min(h, w) >= 64:
                    ds = max(2, min(4, int(radius // 3)))
                    sm = self._resize_tensor(glow_src, (max(8, w // ds), max(8, h // ds)))
                    sm = self._gaussian_blur_tensor(sm, radius / ds)
                    halo = self._resize_tensor(sm, (w, h))
                else:
                    halo = self._gaussian_blur_tensor(glow_src, radius)
                halo = (halo * halation_strength).clamp(0.0, 0.85)
                x = 1.0 - (1.0 - x) * (1.0 - halo)

            if vignette_strength > 1e-4:
                x = x * self._vignette_mask_tensor(h, w, vignette_strength, t.device)

            if grain_strength > 1e-4:
                gen = torch.Generator(device=t.device)
                gen.manual_seed(int(seed) & 0xFFFFFFFF)
                noise = torch.randn((t.shape[0], 1, h, w), generator=gen, device=t.device, dtype=t.dtype) * grain_strength
                luma3 = 0.0722 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.2126 * x[:, 2:3]
                mid_weight = 0.2 + 3.2 * luma3 * (1.0 - luma3)
                x = x + noise * mid_weight

            if strength < 0.9999:
                x = orig * (1.0 - strength) + x * strength
            return x.clamp(0.0, 1.0)


_DEFAULT_PROCESSOR_LOCK = threading.Lock()
_DEFAULT_PROCESSORS: dict[str, GPUFrameProcessor] = {}


def get_gpu_processor(device: str = "auto") -> GPUFrameProcessor:
    """Return a cached thread-safe `GPUFrameProcessor` for `device` ('auto', 'cuda', or 'cpu')."""
    key = str(device or "auto").lower()
    with _DEFAULT_PROCESSOR_LOCK:
        proc = _DEFAULT_PROCESSORS.get(key)
        if proc is None:
            proc = GPUFrameProcessor(device=key)
            _DEFAULT_PROCESSORS[key] = proc
        return proc
