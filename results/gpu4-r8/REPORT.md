# R8 GPU4 build blocked

- Candidate source commit `108afc204c3ced264b2b5095b64d7a74dabdf3bb`; baseline R7 `64cf95dd079787e47143561cfb0f173c6ea6a6bd` mode `r7_keep`, baseline source/binary hash verified against prior build.
- GPU4 NVIDIA partition was UP when checked. Package roundtrip check passed and parser / R8 runner self-tests passed; neither is GPU correctness.
- CUDA 13.3 `make -B hw4a` failed, exit 2. At packaged `gemm.cu` lines 4400 and 4401, calls `map2d<true>(ma,p.a,...)` and `map2d<true>(mb,p.b,...)` pass `v2::Temp` to a parameter `const void*`; nvcc reports no matching function template. Full compiler output is in `build/nvcc.log`; exact source hashes in `build/source.sha256`.
- No valid R8 binary was built. Independent, engine, profile, regression, screen and stability were not run; no SASS or GPU measurement exists. An existing starter binary must not be used as candidate.
- User forbade modifying kernels; no kernel was changed. A corrected source commit is needed before meaningful evaluation. No Judge or main merge.
