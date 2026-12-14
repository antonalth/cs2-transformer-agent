# cs2.c source review

Reviewed on 14 December 2026. Scope is the [Infatoshi/cs2.c snapshot](https://github.com/Infatoshi/cs2.c/tree/f871e709705d9fcb00e20cd5d5b0d9c443504396) at commit `f871e709705d9fcb00e20cd5d5b0d9c443504396`, tree `a64949221f00787abab841484ba0e5fe399d53b4`.

**No intentional backdoor or malware was identified in this snapshot.** The review found no source-level signs of credential collection, outbound telemetry, a remote command handler, a hidden downloader, persistence, or cryptocurrency mining. Static review cannot guarantee safety. The review took place before the first local build. Its scope excludes the later Model6 adapter additions.

## What to address before running it

| Area | Finding | Recommendation |
|---|---|---|
| Optional Vulkan script | [vk_reference.py lines 886 and 1463](https://github.com/Infatoshi/cs2.c/blob/f871e709705d9fcb00e20cd5d5b0d9c443504396/scripts/vk_reference.py#L886) allow pickle when loading an external skeleton archive. The archive is absent from the checkout. [NumPy documents the code execution risk](https://numpy.org/doc/stable/reference/generated/numpy.load.html). | Skip this script or disable pickle and verify that the input contains only numeric arrays. The default build does not invoke it. |
| Lighting exporter | [export_lighting.py lines 17–18 and 65–66](https://github.com/Infatoshi/cs2.c/blob/f871e709705d9fcb00e20cd5d5b0d9c443504396/scripts/export_lighting.py#L65) incorporate JSON keys into filenames without checking that the final path stays under the output directory. | Only use trusted profiles. Validate names and enforce directory containment before accepting third-party input. |
| Dependencies and GPU modules | [SETUP.md line 13](https://github.com/Infatoshi/cs2.c/blob/f871e709705d9fcb00e20cd5d5b0d9c443504396/docs/SETUP.md#L13) fetches an unpinned OptiX header repository. [optix.cu lines 313–338 and 470–495](https://github.com/Infatoshi/cs2.c/blob/f871e709705d9fcb00e20cd5d5b0d9c443504396/src/renderer/optix.cu#L313) compile GPU modules from supplied files. | Pin and review external headers. Build the IR locally from trusted source and keep configuration and output directories private. |
| Optional server | [play_server.cu lines 679 and 733–758](https://github.com/Infatoshi/cs2.c/blob/f871e709705d9fcb00e20cd5d5b0d9c443504396/src/server/play_server.cu#L733) listen on loopback TCP port 17777 by default without authentication. [Input processing](https://github.com/Infatoshi/cs2.c/blob/f871e709705d9fcb00e20cd5d5b0d9c443504396/src/server/play_server.cu#L470) and [output](https://github.com/Infatoshi/cs2.c/blob/f871e709705d9fcb00e20cd5d5b0d9c443504396/src/server/play_server.cu#L659) cover game controls, state and JPEG data. | Keep the port private. The default build does not start a listener. |
| Assets and test output | [skinning.cuh](https://github.com/Infatoshi/cs2.c/blob/f871e709705d9fcb00e20cd5d5b0d9c443504396/src/renderer/skinning.cuh#L175) consumes binary assets. [Renderer tests](https://github.com/Infatoshi/cs2.c/blob/f871e709705d9fcb00e20cd5d5b0d9c443504396/src/tests/test_renderer.cu#L805) write predictable paths in `/tmp`. | Use trusted local assets, a private temporary directory and a non-root container with restricted mounts and no network for the first build and tests. |

The [setup instructions](https://github.com/Infatoshi/cs2.c/blob/f871e709705d9fcb00e20cd5d5b0d9c443504396/docs/SETUP.md#L40) also differ from the actual [map compiler](https://github.com/Infatoshi/cs2.c/blob/f871e709705d9fcb00e20cd5d5b0d9c443504396/src/tools/map_compiler.cpp#L578) and [model compiler](https://github.com/Infatoshi/cs2.c/blob/f871e709705d9fcb00e20cd5d5b0d9c443504396/src/tools/model_compiler.cpp#L511). Scripts such as [export_skeleton.py](https://github.com/Infatoshi/cs2.c/blob/f871e709705d9fcb00e20cd5d5b0d9c443504396/scripts/export_skeleton.py#L9) use hardcoded paths under `/scratch/cs2sim`. The documented `scripts/certify_100pct.py` is absent. Treat the advertised verification procedure as incomplete.

## Coverage and integrity

The local clone was fetched with hooks disabled and without submodule recursion, then checked out at the fixed commit. The commit is unsigned. Git integrity and matching file contents do not authenticate the author's identity.

- Git object and pack integrity checks passed. All 54 tracked files matched their expected blobs. All were regular files with no executable bit. No active hooks, submodules, symlinks or compiled binaries were present.
- Two agents divided the 53 text files between them. They reviewed the source in consecutive ranges, including all 46,475 nonblank lines. I checked the [coverage ledger](coverage.tsv) against the checkout for gaps across all 51,591 lines, including whitespace. The host reviewer covered 28,328 lines across 30 files. The GPU reviewer covered 23,263 lines across 23 files.
- Additional static checks covered process execution, networking, credentials, persistence, file access, unusual character encodings, encoded payloads, Python calls, preprocessor directives and GPU code loading.
- The only binary, [the README demo GIF](https://github.com/Infatoshi/cs2.c/blob/f871e709705d9fcb00e20cd5d5b0d9c443504396/docs/assets/cs2_demo.gif), was inspected structurally without rendering. Its 90 image blocks, graphics controls and loop extension ended at the GIF trailer with zero trailing bytes. No program reference was found. Compressed pixels were not analyzed for hidden content.
- The scope excludes future revisions, downloaded SDKs, installed Python packages, game assets, compilers, drivers, runtime behavior and generated binaries. This was a targeted source review for malicious behavior, not a comprehensive vulnerability assessment.

### Third-party source provenance

All five files were compared byte for byte with separate upstream Git checkouts.

| Vendored files | Exact upstream source |
|---|---|
| `stb_image.h`, `stb_image_write.h` | [nothings/stb at 21866938](https://github.com/nothings/stb/tree/21866938dc8288aec83f31bb02e655a0d3847cd7) |
| `tinyexr.h` | [TinyEXR v1.0.9](https://github.com/syoyo/tinyexr/blob/5fcb4dcb6e3abf96214b67e5c54db1ceec6a455c/tinyexr.h) |
| `miniz.h`, `miniz.c` | [TinyEXR's bundled miniz](https://github.com/syoyo/tinyexr/tree/1b7d1388e0b29f971d88fbacfd8570348aa7a532/deps/miniz) |

### Recheck the local copy

From the parent workspace, run these read-only checks against the saved [SHA-256 manifest](SHA256SUMS). Check the commit ID and confirm that the status output is empty. The manifest checks listed files only.

```sh
cd cs2.c
git rev-parse HEAD
git status --porcelain --ignored --untracked-files=all
sha256sum --check ../cs2.c-audit-f871e70/SHA256SUMS
```
