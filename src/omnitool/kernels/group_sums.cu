/* Weighted group sums of the per-member observables, one thread per output
 * element (docs/PHASE1_SPEC.md section 4.4, ADR 0012):
 *
 *   out[g, k, o] = sum over the members m of group g of weights[m] * obs[m, k, o]
 *
 * accumulated sequentially, in increasing caller index of the members. The
 * order of the sum is therefore the caller's, never the launch order, and a
 * result is bitwise independent of sort_key, chunk_size and max_launch_steps.
 * There are no atomics: every output element has one thread and one
 * accumulator.
 *
 * Plain C apart from the CUDA qualifiers. This file is a template body: the
 * Python templater (omnitool.kernels.render_group_sums) puts a generated
 * prelude in front of it that supplies
 *
 *   typedef <float|double> real_t;
 *   #define REAL(x) ((real_t)(x))   a floating constant in real_t
 *
 * To compile it by hand, write that prelude to a file and pass it to nvcc
 * with -include. Nothing here promotes to double in an FP32 build.
 *
 * Written from docs/PHASE1_SPEC.md section 4.4 and ADR 0012; the sum is the
 * plain left-to-right loop that the spec describes.
 *
 * The host hands each group its member list, so a thread never looks at a
 * member outside its group. The lists lie one after another in member_base,
 * member_stride and weights (the listed arrays): group g owns the entries
 * group_start[g] .. group_start[g + 1] - 1, its members in increasing caller
 * index.
 *
 * The observables of the whole batch are in one device array, obs_d, in the
 * blocks the driver wrote: each chunk of the launch order is a block
 * [n_save, n_obs, n_chunk], member-fastest, addressed by rodas5p_solve with
 * the chunk's own member count. So the host gives every listed member the
 * position of its first element and the stride between its elements:
 * observable row r = k * n_obs + o of listed member j is
 * obs_d[member_base[j] + r * member_stride[j]].
 *
 * The output is group-fastest, as the per-member arrays are member-fastest:
 * element (r, g) of out_d is at r * n_groups + g, and thread e computes
 * element e.
 */

/* ---- Template header: the only floating literal in this file ------------- */

#define R_ZERO REAL(0)

/* ---- End of template header ---------------------------------------------- */

/* One launch computes every group sum of the batch.
 *
 *   n_groups       number of groups, at least 1
 *   n_rows         n_save * n_obs, at least 1
 *   group_start    [n_groups + 1]   first listed entry of each group; the last
 *                                   element is the number of listed members
 *   member_base    [n_listed]       index in obs_d of the member's row 0
 *   member_stride  [n_listed]       distance in obs_d between the member's rows
 *   weights        [n_listed]       the member's weight
 *   obs_d                           the observables of the batch, read only
 *   out_d          [n_rows, n_groups]
 *
 * A group without members gives zero. A member that did not finish SUCCESS
 * has NaN at the save times it did not reach, and that NaN is summed like
 * any other value: nothing here reads a status.
 */
extern "C" __global__ void group_sums(int n_groups, long long n_rows,
                                      const long long* group_start,
                                      const long long* member_base, const int* member_stride,
                                      const real_t* weights, const real_t* obs_d, real_t* out_d)
{
    const long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_rows * n_groups) {
        return;
    }
    const int g = (int)(e % n_groups);
    const long long row = e / n_groups;
    const long long last = group_start[g + 1];

    real_t acc = R_ZERO;
    for (long long j = group_start[g]; j < last; ++j) {
        acc += weights[j] * obs_d[member_base[j] + row * member_stride[j]];
    }
    out_d[e] = acc;
}
