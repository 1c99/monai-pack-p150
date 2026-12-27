# source dev/canonical.sh after dev/env.sh: the canonical v2 CPU environment (ports/GATES_V2_PREREG.md section 5).
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
