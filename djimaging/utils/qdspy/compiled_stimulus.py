"""Time-averaged light map of a compiled QDSpy stimulus (`<name>.pickle`), without QDSpy or OpenGL.

QDSpy compiles a stimulus script into a pickle with the objects (boxes, ellipses, sectors), movies (image montages),
videos and the scene list (render, clear, color changes, movie and video starts, loops). `compiled_light_map` walks
the scene list and accumulates the time-weighted R, G, B levels (0..255) on a pixel grid of the screen in um around
the stimulus center, in the frame of the QDSpy exports: rows along screen -y, columns along screen +x.

Approximations: shaders are not rendered (an object with a shader gets its own color); colors by vertex are averaged;
object alpha blends with the background only; movies and videos are drawn above all objects, each with its mean frame
over the shown frames; sprites (movies, videos) are scaled by `magXY[0]` in both axes, as in QDSpy. Durations are
rounded to display frames.
"""
from __future__ import annotations

import os
import pickle
import warnings
from collections.abc import Sequence

import numpy as np

FILE_VERSION = 8  # QDSpy_fileVersionID the format below was written for
_HEADER = ('version', 'name', 'description', 'freq_hz', 'use_lcr', 'duration_s', 'max_shader_objects',
           'objects', 'object_index', 'shaders', 'shader_index', 'movies', 'movie_index', 'videos', 'video_index',
           'scenes')

# QDSpy_stim.StimObjType / StimSceType
OBJ_BOX, OBJ_ELLIPSE, OBJ_SECTOR = 101, 102, 103
SCE_OBJ_COLOR, SCE_BKG_COLOR = 201, 202
SCE_CLEAR, SCE_RENDER, SCE_MOVIE, SCE_VIDEO = 211, 212, 213, 214
SCE_LOOP_BEGIN, SCE_LOOP_END = 220, 221


def load_compiled_stimulus(pickle_file: str) -> dict:
    """The parts of a compiled QDSpy stimulus needed here (objects, movies, videos, scenes)."""
    with open(pickle_file, 'rb') as f:
        unpickler = pickle.Unpickler(f)
        out = {}
        for key in _HEADER:
            out[key] = unpickler.load()
            if key == 'version' and out[key] != FILE_VERSION:
                warnings.warn(f"{pickle_file}: QDSpy file version {out[key]}, written for {FILE_VERSION}")
    return out


def compiled_light_map(pickle_file: str, stim_roots: Sequence[str] = (), size_um: float = 1200., px_um: float = 10.,
                       bin_um: float | None = 50., refresh_hz: float | None = None,
                       video_step: int = 1) -> tuple[np.ndarray, float]:
    """Time-averaged R, G, B map (0..255) of a compiled QDSpy stimulus and its duration in s.

    Parameters
    ----------
    pickle_file : str
        The compiled stimulus (`<name>.pickle`).
    stim_roots : Sequence[str]
        Folders in which movie and video files are looked up (QDSpy names them relative to its stimulus folder); the
        folder of `pickle_file` and its parent are always tried.
    size_um, px_um : float
        Size of the square window around the stimulus center and its pixel size.
    bin_um : float | None
        Bin size of the returned map (mean over pixels); None: pixels.
    refresh_hz : float | None
        Display refresh rate; default: the one the stimulus was compiled for.
    video_step : int
        Use every `video_step`-th video frame for the mean frame.
    """
    stim = load_compiled_stimulus(pickle_file)
    refresh_hz = float(refresh_hz or stim['freq_hz'] or 60.)
    roots = list(stim_roots) + [os.path.dirname(pickle_file), os.path.dirname(os.path.dirname(pickle_file))]
    grid = _Grid(size_um, px_um)
    objects = {o[1]: o for o in stim['objects']}
    colors = {ID: _object_color(o[3], o[4], o[5]) for ID, o in objects.items()}
    movies = {m[1]: m for m in stim['movies']}
    videos = {v[1]: v for v in stim['videos']}
    bkg = np.zeros(3)
    layouts: dict = {}  # layout key -> [label map, accumulated palette (n_objects + 1, 3)]
    explicit = np.zeros(grid.shape + (3,))  # time-weighted frames while a movie or video plays
    playing: list[dict] = []  # {'img', 'cover', 'left_s'}
    sprite_cache: dict = {}
    total_s = 0.

    for sc in _expand_loops(stim['scenes']):
        kind = sc[0]
        if kind == SCE_OBJ_COLOR:
            by_vertex = sc[7] if len(sc) > 7 else [0] * len(sc[4])
            for ID, rgb, alpha, by_vert in zip(sc[4], sc[5], sc[6], by_vertex):
                colors[ID] = _object_color(rgb, alpha, by_vert)
        elif kind == SCE_BKG_COLOR:
            bkg = np.asarray(sc[4][:3], float)
        elif kind in (SCE_MOVIE, SCE_VIDEO):
            ID = sc[4][0]
            if kind == SCE_MOVIE:
                fr0, fr1, frreps, sqreps = sc[8]
                n_shown = (abs(fr1 - fr0) + 1) * max(frreps, 1) * max(sqreps, 1)
                key = ('movie', ID, min(fr0, fr1), max(fr0, fr1))
                if key not in sprite_cache:
                    sprite_cache[key] = _movie_mean(movies[ID], min(fr0, fr1), max(fr0, fr1), roots)
                frame, trans = sprite_cache[key], sc[9]
            else:
                key = ('video', ID)
                if key not in sprite_cache:
                    sprite_cache[key] = _video_mean(videos[ID], roots, video_step)
                frame, n_shown = sprite_cache[key]
                trans = sc[8]
            img, cover = grid.place_sprite(frame, sc[5], sc[6][0], sc[7])
            playing.append(dict(img=img, cover=cover * trans / 255., left_s=n_shown / refresh_hz))
        elif kind in (SCE_CLEAR, SCE_RENDER):
            dur_s = round(max(float(sc[1]), 0.) * refresh_hz) / refresh_hz
            if dur_s <= 0:
                continue
            ids = sc[4] if kind == SCE_RENDER else []
            key = tuple((ID, tuple(p), tuple(m), float(r)) for ID, p, m, r in
                        zip(ids, sc[5], sc[6], sc[7])) if ids else ()
            if key not in layouts:
                labels = np.full(grid.shape, -1, dtype=np.int32)
                for i, (ID, pos, mag, rot) in enumerate(key):
                    labels[grid.object_mask(objects[ID], pos, mag, rot)] = i
                layouts[key] = [labels, np.zeros((len(key) + 1, 3))]
            palette = np.vstack([bkg] + [a * rgb + (1 - a) * bkg for rgb, a in (colors[k[0]] for k in key)])
            left = dur_s
            while left > 0:
                active = [p for p in playing if p['left_s'] > 0]
                step = min([left] + [p['left_s'] for p in active])
                if active:
                    frame = palette[layouts[key][0] + 1]
                    for p in active:
                        frame = frame * (1 - p['cover'][..., None]) + p['img'] * p['cover'][..., None]
                        p['left_s'] -= step
                    explicit += step * frame
                else:
                    layouts[key][1] += step * palette
                left -= step
            playing = [p for p in playing if p['left_s'] > 1e-9]
            total_s += dur_s
    if total_s <= 0:
        raise ValueError(f"{pickle_file}: no scene with a duration")
    acc = explicit
    for labels, weights in layouts.values():
        acc = acc + weights[labels + 1]
    light = acc / total_s
    if bin_um is not None:
        light = grid.bin(light, bin_um)
    return light, total_s


# ----------------------------------------------------------------------------------------------------------------------
class _Grid:
    """Pixel centers of the window (um): x along columns (screen +x), y along rows (row 0 at the top, screen +y)."""

    def __init__(self, size_um: float, px_um: float):
        self.n = int(round(size_um / px_um))
        self.px_um = px_um
        c = (np.arange(self.n) - (self.n - 1) / 2) * px_um
        self.y, self.x = np.meshgrid(-c, c, indexing='ij')
        self.shape = (self.n, self.n)

    def _local(self, pos, rot_deg: float) -> tuple[np.ndarray, np.ndarray]:
        """Grid coordinates in the frame of an object at `pos` rotated clockwise by `rot_deg`, as QDSpy rotates
        objects (`QDSpy_stim_support.rotateTranslate`) and pyglet rotates sprites."""
        th = np.deg2rad(rot_deg)
        dx, dy = self.x - pos[0], self.y - pos[1]
        return dx * np.cos(th) - dy * np.sin(th), dx * np.sin(th) + dy * np.cos(th)

    def object_mask(self, obj, pos, mag, rot_deg) -> np.ndarray:
        u, v = self._local(pos, rot_deg)
        kind, size = obj[0], obj[2]
        if kind == OBJ_BOX:
            return (np.abs(u) <= size[0] * mag[0] / 2) & (np.abs(v) <= size[1] * mag[1] / 2)
        if kind == OBJ_ELLIPSE:
            return (u / (size[0] * mag[0] / 2)) ** 2 + (v / (size[1] * mag[1] / 2)) ** 2 <= 1
        if kind == OBJ_SECTOR:  # QDSpy_stim_draw.sct2vert: center angle clockwise from screen +y
            r, offs, angle, width = size[:4]
            rho = np.hypot(u, v)
            phi = np.rad2deg(np.arctan2(u, v))
            return (rho >= offs) & (rho <= r) & (np.abs(np.mod(phi - angle + 180., 360.) - 180.) <= width / 2)
        raise NotImplementedError(f"QDSpy object type {kind}")

    def place_sprite(self, frame: np.ndarray, pos, scale: float, rot_deg: float) -> tuple[np.ndarray, np.ndarray]:
        """A frame (rows top to bottom) centered at `pos`, scaled by `scale` um per frame pixel and rotated clockwise
        by `rot_deg` (pyglet sprites), sampled on the grid: image and coverage (0..1)."""
        h, w = frame.shape[:2]
        sub = 2  # sub-pixel samples per axis
        img = np.zeros(self.shape + (3,))
        cover = np.zeros(self.shape)
        for oy in (np.arange(sub) + 0.5) / sub - 0.5:
            for ox in (np.arange(sub) + 0.5) / sub - 0.5:
                u, v = self._local((pos[0] - ox * self.px_um, pos[1] + oy * self.px_um), rot_deg)
                col = np.floor(u / scale + w / 2).astype(int)
                row = np.floor(h / 2 - v / scale).astype(int)
                inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
                img[inside] += frame[row[inside], col[inside]]
                cover += inside
        with np.errstate(invalid='ignore', divide='ignore'):
            img = np.where(cover[..., None] > 0, img / cover[..., None], 0.)
        return img, cover / sub ** 2

    def bin(self, light: np.ndarray, bin_um: float) -> np.ndarray:
        f = int(round(bin_um / self.px_um))
        if self.n % f:
            raise ValueError(f"{bin_um} um bins do not divide {self.n} pixels of {self.px_um} um")
        return light.reshape(self.n // f, f, self.n // f, f, 3).mean(axis=(1, 3))


def _object_color(rgb, alpha, by_vertex) -> tuple[np.ndarray, float]:
    if by_vertex:  # one RGBA per vertex
        arr = np.asarray(rgb, float)
        return arr[:, :3].mean(axis=0), float(arr[:, 3].mean()) / 255.
    return np.asarray(rgb[:3], float), float(alpha) / 255.


def _expand_loops(scenes: list) -> list:
    out, loop, n_trials = [], None, 1
    for sc in scenes:
        if sc[0] == SCE_LOOP_BEGIN:
            loop, n_trials = [], max(int(sc[4]), 1)
        elif sc[0] == SCE_LOOP_END and loop is not None:
            out.extend(loop * n_trials)
            loop = None
        elif loop is not None:
            loop.append(sc)
        else:
            out.append(sc)
    return out + (loop or [])


def _find(name: str, roots: Sequence[str]) -> str:
    rel = name.replace('\\', '/').lstrip('/')
    for root in roots:
        for cand in (os.path.join(root, rel), os.path.join(root, os.path.basename(rel))):
            if os.path.isfile(cand):
                return cand
    raise FileNotFoundError(f"{name} not found in {list(roots)}")


_MONTAGES: dict = {}


def _movie_mean(movie, fr0: int, fr1: int, roots: Sequence[str]) -> np.ndarray:
    """Mean of frames fr0..fr1 of a QDSpy movie (image montage, first frame bottom left, rows of frames upwards)."""
    from PIL import Image
    _, _, fname, n_fr, dx, dy = movie[:6]
    path = _find(fname, roots)
    if path not in _MONTAGES:
        old = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = None  # montages can be large
        try:
            with Image.open(path) as im:
                _MONTAGES.clear()  # keep one montage in memory
                _MONTAGES[path] = np.asarray(im.convert('RGB'))
        finally:
            Image.MAX_IMAGE_PIXELS = old
    img = _MONTAGES[path]
    n_x, n_y = img.shape[1] // dx, img.shape[0] // dy
    acc = np.zeros((dy, dx, 3))
    for k in range(fr0, fr1 + 1):
        r, c = divmod(k, n_x)
        top = (n_y - 1 - r) * dy
        acc += img[top:top + dy, c * dx:(c + 1) * dx]
    return acc / (fr1 - fr0 + 1)


def _video_mean(video, roots: Sequence[str], step: int = 1) -> tuple[np.ndarray, int]:
    """Mean frame (RGB) of a video and its number of frames (QDSpy shows one per display frame)."""
    import cv2
    path = _find(video[2], roots)
    cap = cv2.VideoCapture(path)
    acc, n_read, n_total = None, 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if n_total % step == 0:
                acc = frame.astype(np.float64) if acc is None else acc + frame
                n_read += 1
            n_total += 1
    finally:
        cap.release()
    if not n_read:
        raise ValueError(f"{path}: no frames")
    return (acc / n_read)[..., ::-1], n_total
