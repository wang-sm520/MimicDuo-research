// Single translation unit for libg1cuda.so — avoids -rdc=true overhead and enables optimal inlining.
#define G1_SINGLE_TU 1
#include "g1_forward.cu"
#include "g1_adjoint.cu"
