"""Use the documented Steam Audio 4.x C API as a directional filter provider.

Call the local library in place. Its default binaural effect is evaluated only at
startup. The streaming mixer still handles motion, attenuation and occlusion.
"""
import ctypes as c
from contextlib import ExitStack
import math
import numpy as np


class Context(c.Structure):
    _fields_ = [('version', c.c_uint32), ('log', c.c_void_p), ('allocate', c.c_void_p),
                ('free', c.c_void_p), ('simd', c.c_int), ('flags', c.c_int)]


class Hrtf(c.Structure):
    _fields_ = [('kind', c.c_int), ('file', c.c_void_p), ('data', c.c_void_p),
                ('size', c.c_int), ('volume', c.c_float), ('norm', c.c_int)]


class Direction(c.Structure):
    _fields_ = [('xyz', c.c_float*3), ('interpolation', c.c_int), ('blend', c.c_float),
                ('hrtf', c.c_void_p), ('delays', c.c_void_p)]


class Buffer(c.Structure):
    _fields_ = [('channels', c.c_int), ('samples', c.c_int), ('data', c.POINTER(c.c_void_p))]

    @classmethod
    def wrap(cls, x):
        pointers = (c.c_void_p*len(x))(*(row.ctypes.data for row in x))
        return cls(*x.shape, pointers)


def filters(rate=24000):
    """Same direction grid, tap budget and global gain convention as KEMAR."""
    lib = c.CDLL('/steam/libphonon.so')
    with ExitStack() as stack:
        def create(name, *args):
            obj = c.c_void_p()
            make = getattr(lib, 'ipl'+name+'Create')
            make.argtypes = [c.c_void_p]*(len(args)+1)
            code = make(*args, c.byref(obj))
            if code or not obj:
                raise RuntimeError(f'Steam Audio {name} failed ({code})')
            release = getattr(lib, 'ipl'+name+'Release')
            release.restype = None
            stack.callback(release, c.byref(obj))
            return obj

        # Core API shared by Steam Audio 4.x. No engine-specific interfaces.
        ctx = create('Context', c.byref(Context(4<<16, None, None, None, 3, 0)))
        n = 512
        audio = (c.c_int*2)(rate, n)
        h = create('HRTF', ctx, audio, c.byref(Hrtf(0, None, None, 0, 1, 0)))
        fx = create('BinauralEffect', ctx, audio, c.byref(h))
        lib.iplBinauralEffectReset.restype = None
        lib.iplBinauralEffectReset.argtypes = [c.c_void_p]
        lib.iplBinauralEffectApply.argtypes = [c.c_void_p, c.POINTER(Direction),
                                              c.POINTER(Buffer), c.POINTER(Buffer)]
        x = np.zeros((1,n), 'f')
        x[0,0] = 1.
        y = np.zeros((2,n), 'f')
        src, dst = Buffer.wrap(x), Buffer.wrap(y)
        response = np.empty((19,72,2,n), 'f')
        for i,j in np.ndindex(19,72):
            el, az = math.radians(10*i-90), math.radians(5*j)
            flat = math.cos(el)
            # Steam Audio axes are right, up, backward. Our positive azimuth is left.
            xyz = (-flat*math.sin(az), math.sin(el), -flat*math.cos(az))
            params = Direction((c.c_float*3)(*xyz), 1, 1, h, None)
            lib.iplBinauralEffectReset(fx)
            lib.iplBinauralEffectApply(fx,c.byref(params),c.byref(src),c.byref(dst))
            response[i,j] = y
        # Remove only the shared processing latency. Preserve differences
        # between ears and across directions when turning the head.
        start = max(0, int(np.abs(response).argmax(-1).min())-16)
        out = np.ascontiguousarray(response[...,start:start+96])
        peaks = np.abs(out[9,18]).argmax(-1)
        if (out.shape[-1]!=96 or not np.isfinite(out).all() or np.linalg.norm(out,axis=-1).min()<.005
                or not 1<=peaks[1]-peaks[0]<=30):
            raise ValueError(f'bad Steam Audio response, left-source peaks {peaks}')
        out /= np.sqrt(np.mean(np.sum(out*out,axis=-1)))
        out[..., -12:] *= np.linspace(1.,0.,12)
        return out


if __name__ == '__main__':
    from time import perf_counter
    t = perf_counter()
    table = filters()
    print('Steam Audio startup seconds', perf_counter()-t, 'left-source L/R peaks',
          np.abs(table[9,18]).argmax(-1), 'shape', table.shape)
