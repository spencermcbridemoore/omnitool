/* Rodas5P on an affine-linear system y' = A(t, p) y + c(t, p), one thread per
 * member (docs/PHASE1_SPEC.md sections 3-4): the building blocks of the
 * kernel, the driver that integrates a member in one launch or in several
 * bounded ones (ADR 0016), and the test entry points of the building blocks.
 *
 * Plain C apart from the CUDA qualifiers. This file is a template body: the
 * Python templater (omnitool.kernels.render_rodas5p) puts a generated prelude
 * in front of it that supplies
 *
 *   typedef <float|double> real_t;
 *   #define N_STATE        <number of state components>
 *   #define N_PARAMS       <number of parameters per member, may be 0>
 *   #define N_COEFF        <number of coefficient functions, may be 0>
 *   #define N_OBS          <number of observables, may be 0>
 *   #define TIME_DEPENDENT <1 when the coefficients depend on t, else 0>
 *   #define REAL_EPS       <machine epsilon of real_t>
 *   #define REAL(x)        ((real_t)(x))   a floating constant in real_t
 *   #define RODAS5P_ORDER 5
 *   #define RODAS5P_ORDER_EMBEDDED 4
 *   OMNITOOL_STATUS_*            (src/omnitool/status.h, verbatim)
 *   RODAS5P_N_STAGES, RODAS5P_N_DENSE, RODAS5P_GAMMA, RODAS5P_A, RODAS5P_C,
 *   RODAS5P_C_NODES, RODAS5P_D, RODAS5P_H
 *                                (rendered from omnitool/tableaus/rodas5p.py)
 *   ASM_NNZ, ASM_ROW, ASM_COL, ASM_VAL, ASM_FORCE
 *                                (the tables of spec section 4.2: the union
 *                                pattern in row-major order, the values
 *                                [a0; b[0..]] on it and the forcing
 *                                [c0; d[0..]]; with ASM_NNZ == 0 the first
 *                                three have one unused entry)
 *   OBS_W                        (the observables W of spec section 4.4,
 *                                [N_OBS][N_STATE]; only when N_OBS > 0)
 *   static __device__ void coeff(real_t t, const real_t* p, real_t* g,
 *                                real_t* dg) { <problem body> }
 *                                (only when N_COEFF > 0)
 *
 * To compile it by hand, write that prelude to a file and pass it to nvcc
 * with -include. It is built as C++ (NVRTC has no C mode), so sqrt, pow and
 * fabs resolve to the real_t overloads; nothing here promotes to double in
 * an FP32 build.
 *
 * Written from docs/PHASE1_SPEC.md and Hairer & Wanner, "Solving ODEs II"
 * (the transformed Rosenbrock form of eq. IV.7.25, the predictive controller
 * of section IV.8); the LU is the textbook row-pivoted elimination that spec
 * section 3.8 describes; the initial step is Phase 0's hinit (Hairer, Norsett
 * & Wanner, "Solving ODEs I", section II.4) and the driver has the shape of
 * dopri5.cu. It shares the tableau and nothing else with
 * omnitool/reference/rodas5p_numpy.py, and was written without reading it.
 *
 * Device arrays are member-fastest: element (i, m) of an [n_i, n_members]
 * array is at i * n_members + m, so neighbouring threads touch neighbouring
 * addresses. A matrix is stored row-major: entry (i, j) is element
 * i * N_STATE + j.
 */

/* ---- Template header: the only floating literals in this file -----------
 * Every one is written REAL(...), as in coefficient bodies. */

#define R_ZERO REAL(0)
#define R_ONE  REAL(1)

/* Predictive controller of Gustafsson (spec section 3.4): the exponent is
 * 1 / CTRL_Q, the step ratio h / h_new is kept in [CTRL_FAC_MIN, CTRL_FAC_MAX]. */
#define CTRL_SAFE          REAL(0.9)
#define CTRL_FAC_MIN       (R_ONE / REAL(6))
#define CTRL_FAC_MAX       REAL(5)
#define CTRL_ERR_ACC_FLOOR REAL(1e-2)

/* |h| < STEP_FLOOR_EPS * eps * max(|t|, 1) stops with STEP_TOO_SMALL (spec
 * section 3.4); an automatic first step is at least FIRST_STEP_FLOORS such
 * floors (section 3.5). */
#define STEP_FLOOR_EPS    REAL(16)
#define FIRST_STEP_FLOORS REAL(100)
/* A step is adjusted to a save time, or to t_end, once t + STEP_STRETCH h
 * reaches it (spec section 3.6). */
#define STEP_STRETCH REAL(1.01)

/* hinit (Phase 0 spec section 3; HNW I, section II.4, eq. 4.14). */
#define HINIT_TINY_NORM REAL(1e-10)
#define HINIT_TINY_STEP REAL(1e-6)
#define HINIT_FRACTION  REAL(0.01)
#define HINIT_TINY_DER  REAL(1e-15)
#define HINIT_SHRINK    REAL(1e-3)
#define HINIT_GROWTH    REAL(100)

/* ---- End of template header --------------------------------------------- */

/* How the driver chooses its step sizes, and how it meets the save times
 * (spec section 3.6). Defined once, here; the Python layer reads these lines
 * (omnitool.kernels.rodas5p_modes). */
#define STEP_MODE_AUTO  0 /* hinit, then the controller */
#define STEP_MODE_H0    1 /* given first step, then the controller */
#define STEP_MODE_FIXED 2 /* every step has the given size; nothing is rejected */
#define SAVE_MODE_CLIP  0 /* a step lands on every save time */
#define SAVE_MODE_DENSE 1 /* the continuous extension; steps land on t_end only */

/* The member's flags that cross launches, as bits of one int. */
#define FLAG_HAS_ACC      1 /* an earlier step of this member was accepted */
#define FLAG_AFTER_REJECT 2 /* the member's previous attempt was a rejection */

/* q of spec section 3.4: the embedded order plus one. */
#define CTRL_Q (RODAS5P_ORDER_EMBEDDED + 1)

/* 1 when A, c and f_t change with t inside a step; 0 when the member's
 * assembly is made once and df/dt = 0 (TIME_DEPENDENT == 0, or no
 * coefficient functions at all). */
#define COEFF_VARY (TIME_DEPENDENT && N_COEFF > 0)

/* A zero-length array is not C; a problem without parameters, coefficients
 * or matrix entries gets one unused slot. */
#define P_STORAGE   (N_PARAMS > 0 ? N_PARAMS : 1)
#define G_STORAGE   (N_COEFF > 0 ? N_COEFF : 1)
#define VAL_STORAGE (ASM_NNZ > 0 ? ASM_NNZ : 1)

#define IDX2(i, m, n_members) ((long long)(i) * (n_members) + (m))

/* min and max that return the first argument unless the second is strictly
 * beyond it, so a NaN in the first argument survives (fmin/fmax drop it). */
static __device__ real_t r_min(real_t a, real_t b) { return (b < a) ? b : a; }
static __device__ real_t r_max(real_t a, real_t b) { return (b > a) ? b : a; }

/* Assembly of one member at time t (spec section 4.2):
 *   val[e]   = V[0][e] + sum_k g_k V[k+1][e]   the entries of A(t, p) on the pattern,
 *   force[s] = F[0][s] + sum_k g_k F[k+1][s]   the forcing c(t, p),
 * each accumulated in k order. dg receives the time derivatives of the
 * coefficients at t; with N_COEFF == 0 coeff is never called and dg is not
 * written. */
static __device__ void assemble(real_t t, const real_t* p, real_t* val, real_t* force, real_t* dg)
{
    real_t g[G_STORAGE];
#if N_COEFF > 0
    coeff(t, p, g, dg);
#endif
    for (int e = 0; e < ASM_NNZ; ++e) {
        real_t acc = ASM_VAL[0][e];
        for (int k = 0; k < N_COEFF; ++k) {
            acc += g[k] * ASM_VAL[k + 1][e];
        }
        val[e] = acc;
    }
    for (int s = 0; s < N_STATE; ++s) {
        real_t acc = ASM_FORCE[0][s];
        for (int k = 0; k < N_COEFF; ++k) {
            acc += g[k] * ASM_FORCE[k + 1][s];
        }
        force[s] = acc;
    }
}

/* out = A x + c from the assembled values: the second use of val (spec
 * section 4.2). One evaluation of the right-hand side. */
static __device__ void affine_rhs(const real_t* val, const real_t* force, const real_t* x,
                                  real_t* out)
{
    for (int s = 0; s < N_STATE; ++s) {
        out[s] = R_ZERO;
    }
    for (int e = 0; e < ASM_NNZ; ++e) {
        out[ASM_ROW[e]] += val[e] * x[ASM_COL[e]];
    }
    for (int s = 0; s < N_STATE; ++s) {
        out[s] += force[s];
    }
}

/* f_t = sum_k dg_k (b[k] y + d[k]) (spec section 3.2, step 1). */
static __device__ void time_derivative(const real_t* dg, const real_t* y, real_t* f_t)
{
    for (int s = 0; s < N_STATE; ++s) {
        real_t acc = R_ZERO;
        for (int k = 0; k < N_COEFF; ++k) {
            acc += dg[k] * ASM_FORCE[k + 1][s];
        }
        f_t[s] = acc;
    }
    for (int e = 0; e < ASM_NNZ; ++e) {
        real_t w = R_ZERO;
        for (int k = 0; k < N_COEFF; ++k) {
            w += dg[k] * ASM_VAL[k + 1][e];
        }
        f_t[ASM_ROW[e]] += w * y[ASM_COL[e]];
    }
}

/* The step matrix M = I * (1 / (h gamma)) - A, dense: the first use of val
 * (spec section 3.2, step 2). The shift is one multiplication and one
 * division in real_t, as the spec writes it. */
static __device__ void step_matrix(real_t h, const real_t* val, real_t* mat)
{
    const real_t shift = R_ONE / (h * RODAS5P_GAMMA);
    for (int e = 0; e < N_STATE * N_STATE; ++e) {
        mat[e] = R_ZERO;
    }
    for (int s = 0; s < N_STATE; ++s) {
        mat[s * N_STATE + s] = shift;
    }
    for (int e = 0; e < ASM_NNZ; ++e) {
        mat[ASM_ROW[e] * N_STATE + ASM_COL[e]] -= val[e];
    }
}

/* Dense LU with partial pivoting by rows, in place (spec section 3.8). At
 * column k the pivot is the entry of largest magnitude in rows k..n-1, the
 * first such row on a tie; piv[k] is its row. On return the strict lower
 * triangle holds the multipliers of the unit-lower factor and the rest the
 * upper factor, both of the row-permuted matrix. Returns
 * OMNITOOL_STATUS_SUCCESS, or NON_FINITE for a pivot that is not finite, or
 * SINGULAR_MATRIX for a pivot equal to zero; the factors are then unusable.
 * No scaling, no refinement. */
static __device__ int lu_factor(real_t* mat, int* piv)
{
    for (int k = 0; k < N_STATE; ++k) {
        int r = k;
        real_t largest = fabs(mat[k * N_STATE + k]);
        for (int i = k + 1; i < N_STATE; ++i) {
            const real_t magnitude = fabs(mat[i * N_STATE + k]);
            if (magnitude > largest) {
                largest = magnitude;
                r = i;
            }
        }
        piv[k] = r;
        const real_t pivot = mat[r * N_STATE + k];
        if (!isfinite(pivot)) {
            return OMNITOOL_STATUS_NON_FINITE;
        }
        if (pivot == R_ZERO) {
            return OMNITOOL_STATUS_SINGULAR_MATRIX;
        }
        if (r != k) {
            for (int j = 0; j < N_STATE; ++j) {
                const real_t held = mat[k * N_STATE + j];
                mat[k * N_STATE + j] = mat[r * N_STATE + j];
                mat[r * N_STATE + j] = held;
            }
        }
        for (int i = k + 1; i < N_STATE; ++i) {
            const real_t l = mat[i * N_STATE + k] / pivot;
            mat[i * N_STATE + k] = l;
            for (int j = k + 1; j < N_STATE; ++j) {
                mat[i * N_STATE + j] -= l * mat[k * N_STATE + j];
            }
        }
    }
    return OMNITOOL_STATUS_SUCCESS;
}

/* Solve M x = r in place with the factors of lu_factor: the row
 * permutation, a unit-lower forward substitution, an upper back
 * substitution (spec section 3.8). x holds r on entry. */
static __device__ void lu_solve(const real_t* mat, const int* piv, real_t* x)
{
    for (int k = 0; k < N_STATE; ++k) {
        const int r = piv[k];
        if (r != k) {
            const real_t held = x[k];
            x[k] = x[r];
            x[r] = held;
        }
    }
    for (int i = 1; i < N_STATE; ++i) {
        real_t acc = x[i];
        for (int j = 0; j < i; ++j) {
            acc -= mat[i * N_STATE + j] * x[j];
        }
        x[i] = acc;
    }
    for (int i = N_STATE - 1; i >= 0; --i) {
        real_t acc = x[i];
        for (int j = i + 1; j < N_STATE; ++j) {
            acc -= mat[i * N_STATE + j] * x[j];
        }
        x[i] = acc / mat[i * N_STATE + i];
    }
}

/* One step attempt from (t, y) of size h (spec section 3.2):
 *
 *   M = I / (h gamma) - A(t, p), factorised once;
 *   for i = 1..8:  Y_i = y + sum_{j<i} a[i][j] U_j,
 *                  M U_i = A(t + c_i h, p) Y_i + c(t + c_i h, p)
 *                          + sum_{j<i} (C[i][j] / h) U_j + h d_i f_t;
 *   y_new = Y_8 + U_8.
 *
 * u receives the eight U_i; u[7] is the error vector, Y_8 being the embedded
 * solution. One factorisation, eight solves, eight right-hand-side
 * evaluations.
 *
 * val and force are the member's assembly. When COEFF_VARY is 0 they must
 * hold it on entry and are not changed. Otherwise their content on entry is
 * ignored: the step assembles at t, which serves the matrix, f_t and every
 * stage whose node is 0, and again whenever the node of a stage differs from
 * the node of the stage before it, so the coefficient function is called at
 * the six distinct times of the tableau; on return they hold the assembly of
 * the last stage.
 *
 * Returns the status of the factorisation. Unless it is
 * OMNITOOL_STATUS_SUCCESS, u and y_new are not written. */
static __device__ int step(real_t t, const real_t* y, real_t h, const real_t* p, real_t* val,
                           real_t* force, real_t u[RODAS5P_N_STAGES][N_STATE], real_t* y_new)
{
    real_t mat[N_STATE * N_STATE];
    int piv[N_STATE];
    real_t y_stage[N_STATE];
#if COEFF_VARY
    real_t dg[G_STORAGE];
    real_t f_t[N_STATE];
    real_t node = R_ZERO; /* val and force are those of t + node * h */
    assemble(t, p, val, force, dg);
    time_derivative(dg, y, f_t);
#endif

    step_matrix(h, val, mat);
    const int status = lu_factor(mat, piv);
    if (status != OMNITOOL_STATUS_SUCCESS) {
        return status;
    }

    for (int i = 0; i < RODAS5P_N_STAGES; ++i) {
        for (int s = 0; s < N_STATE; ++s) {
            y_stage[s] = y[s];
        }
        for (int j = 0; j < i; ++j) {
            const real_t a = RODAS5P_A[i][j];
            for (int s = 0; s < N_STATE; ++s) {
                y_stage[s] += a * u[j][s];
            }
        }
#if COEFF_VARY
        if (RODAS5P_C_NODES[i] != node) {
            node = RODAS5P_C_NODES[i];
            assemble(t + node * h, p, val, force, dg);
        }
#endif
        /* the right-hand side is built in u[i] and solved in place */
        affine_rhs(val, force, y_stage, u[i]);
        for (int j = 0; j < i; ++j) {
            const real_t c_over_h = RODAS5P_C[i][j] / h;
            for (int s = 0; s < N_STATE; ++s) {
                u[i][s] += c_over_h * u[j][s];
            }
        }
#if COEFF_VARY
        {
            const real_t h_d = h * RODAS5P_D[i];
            for (int s = 0; s < N_STATE; ++s) {
                u[i][s] += h_d * f_t[s];
            }
        }
#endif
        lu_solve(mat, piv, u[i]);
    }
    for (int s = 0; s < N_STATE; ++s) {
        y_new[s] = y_stage[s] + u[RODAS5P_N_STAGES - 1][s];
    }
    return OMNITOOL_STATUS_SUCCESS;
}

/* err = sqrt(mean_i((err_vec_i / sc_i)^2)), sc_i = atol + rtol max(|y_i|, |y_new_i|)
 * (spec section 3.3). */
static __device__ real_t error_norm(const real_t* err_vec, const real_t* y, const real_t* y_new,
                                    real_t rtol, real_t atol)
{
    real_t sum = R_ZERO;
    for (int s = 0; s < N_STATE; ++s) {
        const real_t sc = atol + rtol * r_max(fabs(y[s]), fabs(y_new[s]));
        const real_t q = err_vec[s] / sc;
        sum += q * q;
    }
    return sqrt(sum / (real_t)N_STATE);
}

static __device__ real_t clamp_factor(real_t fac)
{
    return r_min(r_max(fac, CTRL_FAC_MIN), CTRL_FAC_MAX);
}

/* The step-size controller (spec section 3.4), one function for accepted and
 * rejected attempts alike. Returns accept = (err <= 1) and writes the next
 * step size to *h_new.
 *
 *   err           error norm of the attempt of size h, the step actually taken
 *   after_reject  the previous attempt of this member was a rejection
 *   adjusted      the step was adjusted to a save time (spec section 3.6);
 *                 h_before is then the step the controller had proposed,
 *                 and is not read otherwise
 *   has_acc, h_acc, err_acc
 *                 the controller's state: whether an earlier step of this
 *                 member was accepted, and the step size and (floored) error
 *                 norm of the most recent one
 *
 *   fac = clamp(err^(1/q) / safe); on an accepted step with has_acc,
 *   fac = max(fac, clamp((h_acc / h) (err^2 / err_acc)^(1/q) / safe));
 *   h_new = h / fac.
 *   After an accepted step: no growth if after_reject, else no shrinking
 *   below h_before if adjusted; then h_acc = h, err_acc = max(err, floor).
 *   A rejection changes no state. */
static __device__ int controller(real_t err, real_t h, int after_reject, int adjusted,
                                 real_t h_before, int* has_acc, real_t* h_acc, real_t* err_acc,
                                 real_t* h_new)
{
    const real_t exponent = R_ONE / (real_t)CTRL_Q;
    const int accept = (err <= R_ONE);
    real_t fac = clamp_factor(pow(err, exponent) / CTRL_SAFE);
    if (accept && *has_acc) {
        const real_t fac_gus =
            clamp_factor((*h_acc / h) * pow(err * err / *err_acc, exponent) / CTRL_SAFE);
        fac = r_max(fac, fac_gus);
    }
    real_t h_next = h / fac;
    if (accept) {
        if (after_reject) {
            h_next = r_min(h_next, h);
        } else if (adjusted) {
            h_next = r_max(h_next, h_before);
        }
        *has_acc = 1;
        *h_acc = h;
        *err_acc = r_max(err, CTRL_ERR_ACC_FLOOR);
    }
    *h_new = h_next;
    return accept;
}

/* K_m = sum_i H[m][i] U_i, m = 1, 2, 3, of the step that produced u (spec
 * section 3.6). */
static __device__ void dense_coefficients(real_t u[RODAS5P_N_STAGES][N_STATE],
                                          real_t k[RODAS5P_N_DENSE][N_STATE])
{
    for (int m = 0; m < RODAS5P_N_DENSE; ++m) {
        for (int s = 0; s < N_STATE; ++s) {
            real_t acc = R_ZERO;
            for (int i = 0; i < RODAS5P_N_STAGES; ++i) {
                acc += RODAS5P_H[m][i] * u[i][s];
            }
            k[m][s] = acc;
        }
    }
}

/* The quartic continuous extension at theta in [0, 1] (spec section 3.6),
 *   y(theta) = (1 - theta) y + theta (y_new + (1 - theta) (K_1 + theta (K_2 + theta K_3))),
 * written to out[s * stride] for s < N_STATE. theta == 0 and theta == 1
 * return y and y_new themselves, so the endpoints are bitwise those of the
 * step. */
static __device__ void dense(real_t theta, const real_t* y, const real_t* y_new,
                             real_t k[RODAS5P_N_DENSE][N_STATE], real_t* out, long long stride)
{
    if (theta == R_ZERO) {
        for (int s = 0; s < N_STATE; ++s) {
            out[s * stride] = y[s];
        }
    } else if (theta == R_ONE) {
        for (int s = 0; s < N_STATE; ++s) {
            out[s * stride] = y_new[s];
        }
    } else {
        const real_t th1 = R_ONE - theta;
        for (int s = 0; s < N_STATE; ++s) {
            out[s * stride] =
                th1 * y[s]
                + theta * (y_new[s] + th1 * (k[0][s] + theta * (k[1][s] + theta * k[2][s])));
        }
    }
}

static __device__ void load_state(int m, int n_members, const real_t* y_d, real_t* y)
{
    for (int s = 0; s < N_STATE; ++s) {
        y[s] = y_d[IDX2(s, m, n_members)];
    }
}

static __device__ void load_params(int m, int n_members, const real_t* params_d, real_t* p)
{
    for (int j = 0; j < N_PARAMS; ++j) {
        p[j] = params_d[IDX2(j, m, n_members)];
    }
}

static __device__ int all_finite(const real_t* y)
{
    int ok = 1;
    for (int s = 0; s < N_STATE; ++s) {
        ok = ok && isfinite(y[s]);
    }
    return ok;
}

/* The solution at save index k: the state, when it is saved, and the
 * observables W y, each summed over the states in order (spec section 4.4).
 *
 *   out_d  [n_save, N_STATE, n_members]
 *   obs_d  [n_save, N_OBS, n_members]
 */
static __device__ void save_point(int k, int m, int n_members, int save_state, const real_t* y,
                                  real_t* out_d, real_t* obs_d)
{
    if (save_state) {
        for (int s = 0; s < N_STATE; ++s) {
            out_d[IDX2((long long)k * N_STATE + s, m, n_members)] = y[s];
        }
    }
#if N_OBS > 0
    for (int o = 0; o < N_OBS; ++o) {
        real_t acc = R_ZERO;
        for (int s = 0; s < N_STATE; ++s) {
            acc += OBS_W[o][s] * y[s];
        }
        obs_d[IDX2((long long)k * N_OBS + o, m, n_members)] = acc;
    }
#endif
}

/* Hairer's initial step guess (spec section 3.5: Phase 0's hinit applied to
 * f(t, y) = A y + c, with the exponent 1 / 5, the order of the method) from
 * y0 and f0 = f(t0, y0). One more evaluation of the right-hand side.
 *
 * val and force are the member's assembly at t0 on entry; when COEFF_VARY
 * they are assembled again at the trial point and hold that on return. sk,
 * y1 and f1 are scratch of N_STATE entries each. */
static __device__ real_t hinit(real_t t0, const real_t* y0, const real_t* f0, const real_t* p,
                               real_t t_end, real_t rtol, real_t atol, real_t* val,
                               real_t* force, real_t* sk, real_t* y1, real_t* f1)
{
    const real_t hmax = fabs(t_end - t0);
    real_t dnf = R_ZERO;
    real_t dny = R_ZERO;
    for (int s = 0; s < N_STATE; ++s) {
        sk[s] = atol + rtol * fabs(y0[s]);
        const real_t qf = f0[s] / sk[s];
        const real_t qy = y0[s] / sk[s];
        dnf += qf * qf;
        dny += qy * qy;
    }
    real_t h;
    if (dnf <= HINIT_TINY_NORM || dny <= HINIT_TINY_NORM) {
        h = HINIT_TINY_STEP;
    } else {
        h = sqrt(dny / dnf) * HINIT_FRACTION;
    }
    h = r_min(h, hmax);
    for (int s = 0; s < N_STATE; ++s) {
        y1[s] = y0[s] + h * f0[s];
    }
#if COEFF_VARY
    {
        real_t dg[G_STORAGE];
        assemble(t0 + h, p, val, force, dg);
    }
#endif
    affine_rhs(val, force, y1, f1);
    real_t d2 = R_ZERO;
    for (int s = 0; s < N_STATE; ++s) {
        const real_t q = (f1[s] - f0[s]) / sk[s];
        d2 += q * q;
    }
    const real_t der2 = sqrt(d2) / h;
    const real_t der12 = r_max(fabs(der2), sqrt(dnf));
    real_t h1;
    if (der12 <= HINIT_TINY_DER) {
        h1 = r_max(HINIT_TINY_STEP, fabs(h) * HINIT_SHRINK);
    } else {
        h1 = pow(HINIT_FRACTION / der12, R_ONE / (real_t)RODAS5P_ORDER);
    }
    return r_min(r_min(HINIT_GROWTH * fabs(h), h1), hmax);
}

/* The driver: integrates member m from t0 towards t_end and writes the
 * solution at the shared save times (spec sections 3.4 to 3.6, 4.3, 4.4).
 *
 * A launch makes at most max_launch_steps step attempts per member (ADR
 * 0016). A member that has not finished leaves status NOT_RUN and its state
 * in the device arrays below; the host launches again with resume != 0, and
 * the member continues from that state. A member that has finished returns
 * at once. There is one loop: a run without a bound passes a bound that
 * max_steps keeps out of reach, so both do the same arithmetic.
 *
 * Before each attempt, in this order: t >= t_end is SUCCESS; max_steps
 * attempts made is MAX_STEPS; a controller step below the floor is
 * STEP_TOO_SMALL; the launch's bound reached leaves the member unfinished.
 * The attempt in which a member fails is counted in n_rejected.
 *
 *   t_save    [n_save]                       strictly increasing, t_save[0] == t0,
 *                                            t_save[n_save - 1] == t_end
 *   params_d  [N_PARAMS, n_members]
 *   y_d       [N_STATE, n_members]           y0 on the first launch; the member's
 *                                            state after every launch
 *   t_d, h_d  [n_members]                    the member's time and the controller's
 *                                            next step size
 *   h_acc_d, err_acc_d, flags_d  [n_members] the controller's state of spec section
 *                                            3.4 with FLAG_HAS_ACC, and
 *                                            FLAG_AFTER_REJECT
 *   save_idx_d  [n_members]                  index of the next save time
 *   status_d, n_accepted_d, n_rejected_d, n_fev_d, n_lu_d, n_solve_d, h_last_d
 *             [n_members]                    the status and the counters; h_last is
 *                                            the last accepted step
 *   out_d     [n_save, N_STATE, n_members]   solution; the host fills it with NaN
 *                                            and the kernel writes only the save
 *                                            times it reaches; not touched when
 *                                            save_state == 0
 *   obs_d     [n_save, N_OBS, n_members]     W y at the save times, likewise; not
 *                                            touched when N_OBS == 0
 *
 * On the first launch (resume == 0) nothing but y_d and params_d is read.
 */
extern "C" __global__ void rodas5p_solve(int n_members, int n_save, int resume,
                                         int max_launch_steps, real_t t0, real_t t_end,
                                         const real_t* t_save, real_t rtol, real_t atol,
                                         int max_steps, int step_mode, real_t h_given,
                                         int save_mode, int save_state, const real_t* params_d,
                                         real_t* y_d, real_t* t_d, real_t* h_d, real_t* h_acc_d,
                                         real_t* err_acc_d, int* flags_d, int* save_idx_d,
                                         int* status_d, int* n_accepted_d, int* n_rejected_d,
                                         int* n_fev_d, int* n_lu_d, int* n_solve_d,
                                         real_t* h_last_d, real_t* out_d, real_t* obs_d)
{
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n_members) {
        return;
    }
    if (resume && status_d[m] != OMNITOOL_STATUS_NOT_RUN) {
        return;
    }
    const int fixed = (step_mode == STEP_MODE_FIXED);

    real_t y[N_STATE];
    real_t y_new[N_STATE];
    real_t y_save[N_STATE];
    real_t u[RODAS5P_N_STAGES][N_STATE];
    real_t k[RODAS5P_N_DENSE][N_STATE];
    real_t p[P_STORAGE];
    real_t val[VAL_STORAGE];
    real_t force[N_STATE];
    load_state(m, n_members, y_d, y);
    load_params(m, n_members, params_d, p);
#if !COEFF_VARY
    {
        /* the coefficients are evaluated at t0 (spec section 2), in every launch alike */
        real_t dg[G_STORAGE];
        assemble(t0, p, val, force, dg);
    }
#endif

    real_t t;
    real_t h;
    real_t h_acc;
    real_t err_acc;
    real_t h_last;
    int has_acc;
    int after_reject;
    int save_idx;
    int n_accepted;
    int n_rejected;
    int n_fev;
    int n_lu;
    int n_solve;
    int status = OMNITOOL_STATUS_NOT_RUN;

    if (resume) {
        t = t_d[m];
        h = h_d[m];
        h_acc = h_acc_d[m];
        err_acc = err_acc_d[m];
        h_last = h_last_d[m];
        has_acc = (flags_d[m] & FLAG_HAS_ACC) != 0;
        after_reject = (flags_d[m] & FLAG_AFTER_REJECT) != 0;
        save_idx = save_idx_d[m];
        n_accepted = n_accepted_d[m];
        n_rejected = n_rejected_d[m];
        n_fev = n_fev_d[m];
        n_lu = n_lu_d[m];
        n_solve = n_solve_d[m];
    } else {
        t = t0;
        h = R_ZERO;
        h_acc = R_ZERO;
        err_acc = R_ZERO;
        h_last = R_ZERO;
        has_acc = 0;
        after_reject = 0;
        save_idx = 0;
        n_accepted = 0;
        n_rejected = 0;
        n_fev = 0;
        n_lu = 0;
        n_solve = 0;
        while (save_idx < n_save && t_save[save_idx] <= t) {
            save_point(save_idx, m, n_members, save_state, y, out_d, obs_d);
            ++save_idx;
        }
        if (!all_finite(y)) {
            status = OMNITOOL_STATUS_NON_FINITE;
        } else if (step_mode == STEP_MODE_AUTO) {
            /* u is free until the first step: its rows hold f0 and hinit's scratch */
#if COEFF_VARY
            {
                real_t dg[G_STORAGE];
                assemble(t0, p, val, force, dg);
            }
#endif
            affine_rhs(val, force, y, u[0]);
            h = hinit(t0, y, u[0], p, t_end, rtol, atol, val, force, u[1], u[2], u[3]);
            n_fev += 2;
            h = r_max(h, FIRST_STEP_FLOORS * STEP_FLOOR_EPS * REAL_EPS * r_max(fabs(t0), R_ONE));
        } else {
            h = h_given;
        }
    }

    int launch_attempts = 0;
    while (status == OMNITOOL_STATUS_NOT_RUN) {
        if (t >= t_end) {
            status = OMNITOOL_STATUS_SUCCESS;
            break;
        }
        if (n_accepted + n_rejected >= max_steps) {
            status = OMNITOOL_STATUS_MAX_STEPS;
            break;
        }
        /* the floor is tested on the controller's step, before any adjustment */
        if (fabs(h) < STEP_FLOOR_EPS * REAL_EPS * r_max(fabs(t), R_ONE)) {
            status = OMNITOOL_STATUS_STEP_TOO_SMALL;
            break;
        }
        if (launch_attempts >= max_launch_steps) {
            break; /* unfinished: the next launch continues here */
        }
        ++launch_attempts;

        /* The step actually taken. In "clip" mode it is adjusted to the next
         * unreached save time, in "dense" mode to t_end only. */
        real_t h_try = h;
        real_t t_new = t + h;
        int adjusted = 0;
        if (save_mode == SAVE_MODE_CLIP) {
            const real_t ts = t_save[save_idx];
            if (t + STEP_STRETCH * h >= ts) {
                h_try = ts - t;
                t_new = ts;
                adjusted = 1;
            }
        } else if (t + STEP_STRETCH * h >= t_end) {
            h_try = t_end - t;
            t_new = t_end;
        }

        const int step_status = step(t, y, h_try, p, val, force, u, y_new);
        n_lu += 1;
        if (step_status != OMNITOOL_STATUS_SUCCESS) {
            n_rejected += 1;
            status = step_status;
            break;
        }
        n_solve += RODAS5P_N_STAGES;
        n_fev += RODAS5P_N_STAGES;
        const real_t err = error_norm(u[RODAS5P_N_STAGES - 1], y, y_new, rtol, atol);
        if (!isfinite(err) || !all_finite(y_new)) {
            n_rejected += 1;
            status = OMNITOOL_STATUS_NON_FINITE;
            break;
        }

        int accept = 1;
        real_t h_next = h_given; /* fixed_step: the controller is bypassed */
        if (!fixed) {
            accept = controller(err, h_try, after_reject, adjusted, h, &has_acc, &h_acc, &err_acc,
                                &h_next);
        }
        if (accept) {
            n_accepted += 1;
            if (save_mode == SAVE_MODE_CLIP) {
                if (adjusted) {
                    /* Every saved value is a step endpoint. The step landed on
                     * t_save[save_idx]; save times that coincide with it in
                     * real_t are reached with it and get the same value. */
                    while (save_idx < n_save && t_save[save_idx] <= t_new) {
                        save_point(save_idx, m, n_members, save_state, y_new, out_d, obs_d);
                        ++save_idx;
                    }
                }
            } else if (save_idx < n_save && t_save[save_idx] <= t_new) {
                dense_coefficients(u, k);
                while (save_idx < n_save && t_save[save_idx] <= t_new) {
                    const real_t ts = t_save[save_idx];
                    /* a save time on the step end gets y_new itself */
                    const real_t theta = (ts == t_new) ? R_ONE : (ts - t) / h_try;
                    dense(theta, y, y_new, k, y_save, 1);
                    save_point(save_idx, m, n_members, save_state, y_save, out_d, obs_d);
                    ++save_idx;
                }
            }
            h_last = h_try;
            t = t_new;
            for (int s = 0; s < N_STATE; ++s) {
                y[s] = y_new[s];
            }
            after_reject = 0;
        } else {
            n_rejected += 1;
            after_reject = 1;
        }
        h = h_next;
    }

    for (int s = 0; s < N_STATE; ++s) {
        y_d[IDX2(s, m, n_members)] = y[s];
    }
    t_d[m] = t;
    h_d[m] = h;
    h_acc_d[m] = h_acc;
    err_acc_d[m] = err_acc;
    h_last_d[m] = h_last;
    flags_d[m] = (has_acc ? FLAG_HAS_ACC : 0) | (after_reject ? FLAG_AFTER_REJECT : 0);
    save_idx_d[m] = save_idx;
    status_d[m] = status;
    n_accepted_d[m] = n_accepted;
    n_rejected_d[m] = n_rejected;
    n_fev_d[m] = n_fev;
    n_lu_d[m] = n_lu;
    n_solve_d[m] = n_solve;
}

/* ---- Test entry points (spec section 4.1) -------------------------------- */

/* Test entry point for assemble() (spec T23): A(t, p) and c(t, p) of every
 * member, the matrix scattered from the pattern into a dense one.
 *
 *   params_d  [N_PARAMS, n_members]
 *   a_d       [N_STATE * N_STATE, n_members]   row-major
 *   c_d       [N_STATE, n_members]
 */
extern "C" __global__ void rodas5p_assemble_once(int n_members, real_t t, const real_t* params_d,
                                                 real_t* a_d, real_t* c_d)
{
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n_members) {
        return;
    }
    real_t p[P_STORAGE];
    real_t val[VAL_STORAGE];
    real_t force[N_STATE];
    real_t dg[G_STORAGE];
    load_params(m, n_members, params_d, p);

    assemble(t, p, val, force, dg);
    for (int e = 0; e < N_STATE * N_STATE; ++e) {
        a_d[IDX2(e, m, n_members)] = R_ZERO;
    }
    for (int e = 0; e < ASM_NNZ; ++e) {
        a_d[IDX2(ASM_ROW[e] * N_STATE + ASM_COL[e], m, n_members)] = val[e];
    }
    for (int s = 0; s < N_STATE; ++s) {
        c_d[IDX2(s, m, n_members)] = force[s];
    }
}

/* Test entry point for lu_factor() and lu_solve() (spec T20): one
 * factorisation of a given matrix and one solve of a given right-hand side
 * per member. x_d is written only for a member whose factorisation succeeds.
 *
 *   mat_d     [N_STATE * N_STATE, n_members]   row-major
 *   rhs_d     [N_STATE, n_members]
 *   x_d       [N_STATE, n_members]
 *   status_d  [n_members]
 */
extern "C" __global__ void rodas5p_factor_solve_once(int n_members, const real_t* mat_d,
                                                     const real_t* rhs_d, real_t* x_d,
                                                     int* status_d)
{
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n_members) {
        return;
    }
    real_t mat[N_STATE * N_STATE];
    int piv[N_STATE];
    real_t x[N_STATE];
    for (int e = 0; e < N_STATE * N_STATE; ++e) {
        mat[e] = mat_d[IDX2(e, m, n_members)];
    }
    load_state(m, n_members, rhs_d, x);

    const int status = lu_factor(mat, piv);
    if (status == OMNITOOL_STATUS_SUCCESS) {
        lu_solve(mat, piv, x);
        for (int s = 0; s < N_STATE; ++s) {
            x_d[IDX2(s, m, n_members)] = x[s];
        }
    }
    status_d[m] = status;
}

/* Test entry point for step() and the error norm (spec T12, T13): one step
 * of size h from (t, y) for every member. The outputs other than status_d
 * are written only for a member whose factorisation succeeds.
 *
 *   y_d, y_new_d  [N_STATE, n_members]
 *   params_d      [N_PARAMS, n_members]
 *   u_d           [RODAS5P_N_STAGES, N_STATE, n_members]   the eight U_i
 *   err_d         [n_members]   the error norm of spec section 3.3
 *   status_d      [n_members]
 */
extern "C" __global__ void rodas5p_step_once(int n_members, real_t t, real_t h, real_t rtol,
                                             real_t atol, const real_t* y_d,
                                             const real_t* params_d, real_t* y_new_d,
                                             real_t* u_d, real_t* err_d, int* status_d)
{
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n_members) {
        return;
    }
    real_t y[N_STATE];
    real_t y_new[N_STATE];
    real_t u[RODAS5P_N_STAGES][N_STATE];
    real_t p[P_STORAGE];
    real_t val[VAL_STORAGE];
    real_t force[N_STATE];
    load_state(m, n_members, y_d, y);
    load_params(m, n_members, params_d, p);
#if !COEFF_VARY
    {
        real_t dg[G_STORAGE];
        assemble(t, p, val, force, dg);
    }
#endif

    const int status = step(t, y, h, p, val, force, u, y_new);
    if (status == OMNITOOL_STATUS_SUCCESS) {
        for (int s = 0; s < N_STATE; ++s) {
            y_new_d[IDX2(s, m, n_members)] = y_new[s];
        }
        for (int i = 0; i < RODAS5P_N_STAGES; ++i) {
            for (int s = 0; s < N_STATE; ++s) {
                u_d[IDX2((long long)i * N_STATE + s, m, n_members)] = u[i][s];
            }
        }
        err_d[m] = error_norm(u[RODAS5P_N_STAGES - 1], y, y_new, rtol, atol);
    }
    status_d[m] = status;
}

/* Test entry point for dense() (spec T15): one step of size h from (t, y),
 * then the continuous extension at each of the n_theta values. The outputs
 * other than status_d are written only for a member whose factorisation
 * succeeds.
 *
 *   theta_d    [n_theta]
 *   y_new_d    [N_STATE, n_members]
 *   dense_d    [n_theta, N_STATE, n_members]
 *   status_d   [n_members]
 */
extern "C" __global__ void rodas5p_dense_once(int n_members, int n_theta, real_t t, real_t h,
                                              const real_t* theta_d, const real_t* y_d,
                                              const real_t* params_d, real_t* y_new_d,
                                              real_t* dense_d, int* status_d)
{
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n_members) {
        return;
    }
    real_t y[N_STATE];
    real_t y_new[N_STATE];
    real_t u[RODAS5P_N_STAGES][N_STATE];
    real_t k[RODAS5P_N_DENSE][N_STATE];
    real_t p[P_STORAGE];
    real_t val[VAL_STORAGE];
    real_t force[N_STATE];
    load_state(m, n_members, y_d, y);
    load_params(m, n_members, params_d, p);
#if !COEFF_VARY
    {
        real_t dg[G_STORAGE];
        assemble(t, p, val, force, dg);
    }
#endif

    const int status = step(t, y, h, p, val, force, u, y_new);
    if (status == OMNITOOL_STATUS_SUCCESS) {
        dense_coefficients(u, k);
        for (int s = 0; s < N_STATE; ++s) {
            y_new_d[IDX2(s, m, n_members)] = y_new[s];
        }
        for (int i = 0; i < n_theta; ++i) {
            dense(theta_d[i], y, y_new, k, dense_d + IDX2((long long)i * N_STATE, m, n_members),
                  (long long)n_members);
        }
    }
    status_d[m] = status;
}

/* Test entry point for controller() (spec T24): one evaluation per member.
 * has_acc_d, h_acc_d and err_acc_d hold the controller's state on entry and
 * its state after the call on return.
 *
 *   err_d, h_d, h_before_d, h_acc_d, err_acc_d, h_new_d   [n_members] real
 *   after_reject_d, adjusted_d, has_acc_d, accept_d       [n_members] int
 */
extern "C" __global__ void rodas5p_controller_once(int n_members, const real_t* err_d,
                                                   const real_t* h_d, const int* after_reject_d,
                                                   const int* adjusted_d,
                                                   const real_t* h_before_d, int* has_acc_d,
                                                   real_t* h_acc_d, real_t* err_acc_d,
                                                   int* accept_d, real_t* h_new_d)
{
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n_members) {
        return;
    }
    int has_acc = has_acc_d[m];
    real_t h_acc = h_acc_d[m];
    real_t err_acc = err_acc_d[m];
    real_t h_new;
    accept_d[m] = controller(err_d[m], h_d[m], after_reject_d[m], adjusted_d[m], h_before_d[m],
                             &has_acc, &h_acc, &err_acc, &h_new);
    has_acc_d[m] = has_acc;
    h_acc_d[m] = h_acc;
    err_acc_d[m] = err_acc;
    h_new_d[m] = h_new;
}
