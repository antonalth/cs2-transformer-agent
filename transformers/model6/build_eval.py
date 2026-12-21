"""Use pinned system memory for large read-only arrays in the eval-only loader."""
from pathlib import Path

path = Path('src/engine/map_loader.cu')
src = path.read_text()


def replace(before, after):
    global src
    if src.count(before) != 1:
        raise RuntimeError(f'unexpected map loader: {before}')
    src = src.replace(before, after)


replace('static void free_tex(', '''
// The same pointer is valid on host and device on the UVA machines used here.
// The original input mappings are released immediately after upload.
template <class T>
static cudaError_t mapped_copy(const T* src, size_t count, const T** dst) {
    *dst = nullptr;
    if (!count) return cudaSuccess;
    void *host = nullptr, *device = nullptr;
    cudaError_t rc = cudaHostAlloc(&host, count*sizeof(T), cudaHostAllocMapped);
    if (rc != cudaSuccess) return rc;
    rc = cudaHostGetDevicePointer(&device, host, 0);
    if (rc != cudaSuccess || device != host) {
        cudaFreeHost(host);
        return rc == cudaSuccess ? cudaErrorNotSupported : rc;
    }
    memcpy(host, src, count*sizeof(T));
    *dst = (const T*)device;
    return cudaSuccess;
}

static void free_tex(''')

for field in ('nodes', 'tris', 'attrs'):
    replace(f'upload(h->{field},', f'mapped_copy(h->{field},')
replace('UP(vis_nodes, H.num_vis_nodes)',
        'if (e == cudaSuccess) e = mapped_copy(h->vis_nodes, H.num_vis_nodes, &d->vis_nodes);')
for field in ('nodes', 'tris', 'attrs', 'vis_nodes'):
    replace(f'cudaFree((void*)d->{field});',
            f'if (d->{field}) cudaFreeHost((void*)d->{field});')
path.write_text(src)
