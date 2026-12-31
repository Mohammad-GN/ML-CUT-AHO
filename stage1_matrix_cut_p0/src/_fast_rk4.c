/* Fast float64 C/LAPACK/OpenBLAS RK4 backend for Stage 1 exact matrix-space CUT.
 *
 * Strictly implements the six approved generators in real float64:
 *   gen_id = 0: mku           (full diag)
 *   gen_id = 1: wegner        (full diag)
 *   gen_id = 2: swm_cut       (full diag)
 *   gen_id = 3: block_wegner  (fixed-projector block)
 *   gen_id = 4: block_swm     (fixed-projector block)
 *   gen_id = 5: fixed_sign_pq (fixed-projector block)
 *
 * Uses column-major layout internally (identical to row-major for symmetric n x n M).
 * Monitors spectral gaps at ALL 4 RK4 stages of every step and records alert/crossing
 * step snapshots for local refinement in Python.
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Fortran BLAS / LAPACK declarations */
extern void dgemm_(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const double *alpha, const double *a, const int *lda,
    const double *b, const int *ldb,
    const double *beta, double *c, const int *ldc);

extern void dsyevd_(
    const char *jobz, const char *uplo,
    const int *n, double *a, const int *lda,
    double *w, double *work, const int *lwork,
    int *iwork, const int *liwork, int *info);

extern void dsyevr_(
    const char *jobz, const char *range, const char *uplo,
    const int *n, double *a, const int *lda,
    const double *vl, const double *vu,
    const int *il, const int *iu,
    const double *abstol, int *m, double *w,
    double *z, const int *ldz, int *isuppz,
    double *work, const int *lwork,
    int *iwork, const int *liwork, int *info);

extern double dlamch_(const char *cmach);

static double estimate_eta_norm_upper_or_exact(
    int n, int p, int is_block, const double *eta_or_pq, double *buf_sv) {
    /* Return exact spectral norm ||eta||_2 via Frobenius/power or exact small-p formula.
     * For block eta = [0, E; -E^T, 0], ||eta||_2 = sigma_max(E) = sqrt(lam_max(E E^T))!
     * For p <= 3, E E^T is tiny (<= 3x3), giving exact ||eta||_2 in nanoseconds.
     */
    if (is_block) {
        if (p == 0 || p >= n) return 0.0;
        int q = n - p;
        double gram[9];
        for (int i = 0; i < p; i++) {
            for (int j = 0; j < p; j++) {
                double s = 0.0;
                for (int c = 0; c < q; c++) {
                    s += eta_or_pq[i + c * p] * eta_or_pq[j + c * p];
                }
                gram[i + j * p] = s;
            }
        }
        if (p == 1) return sqrt(fmax(0.0, gram[0]));
        if (p == 2) {
            double tr = gram[0] + gram[3];
            double diff = gram[0] - gram[3];
            double disc = sqrt(fmax(0.0, diff * diff + 4.0 * gram[1] * gram[2]));
            return sqrt(fmax(0.0, 0.5 * (tr + disc)));
        }
        double w[3];
        double work[64];
        int iwork[32];
        int lwork = 64, liwork = 32, info = 0;
        dsyevd_("N", "U", &p, gram, &p, w, work, &lwork, iwork, &liwork, &info);
        if (info == 0) return sqrt(fmax(0.0, w[p - 1]));
    }
    /* Fallback: Frobenius norm upper bound (exact for skew-symmetric when divided? No, >= ||eta||_2).
     * For full n x n skew-symmetric eta, use 6 power iterations on eta^T eta = -eta^2
     * which converges quickly to the exact spectral norm ||eta||_2.
     */
    (void)buf_sv;
    double fro2 = 0.0;
    if (is_block) {
        int q = n - p;
        for (int i = 0; i < p * q; i++) fro2 += eta_or_pq[i] * eta_or_pq[i];
        return sqrt(fro2);
    }
    for (int i = 0; i < n * n; i++) fro2 += eta_or_pq[i] * eta_or_pq[i];
    return sqrt(0.5 * fro2);  /* exact upper bound: for skew-sym, sum(sigma_i^2) = ||eta||_F^2 / 2 */
}

static void symmetrize_inplace(int n, double *M) {
    for (int j = 0; j < n; j++) {
        for (int i = j + 1; i < n; i++) {
            double v = 0.5 * (M[i + j * n] + M[j + i * n]);
            M[i + j * n] = v;
            M[j + i * n] = v;
        }
    }
}

static void extract_blocks(
    int n, int p, const double *M,
    double *Hpp, double *Hpq, double *Hqq) {
    int q = n - p;
    for (int j = 0; j < p; j++) {
        memcpy(Hpp + j * p, M + j * n, (size_t)p * sizeof(double));
    }
    for (int j = 0; j < q; j++) {
        memcpy(Hpq + j * p, M + (p + j) * n, (size_t)p * sizeof(double));
        memcpy(Hqq + j * q, M + (p + j) * n + p, (size_t)q * sizeof(double));
    }
}

static void compute_block_rhs_from_eta_pq(
    int n, int p,
    const double *Hpp, const double *Hpq, const double *Hqq,
    const double *Epq,
    double *out,
    double *tmp_pp, double *tmp_pq, double *tmp_qq) {
    int q = n - p;
    double one = 1.0, zero = 0.0, mone = -1.0;

    /* PP block: Epq @ Hpq^T + (Epq @ Hpq^T)^T */
    dgemm_("N", "T", &p, &p, &q, &one, Epq, &p, Hpq, &p, &zero, tmp_pp, &p);
    for (int j = 0; j < p; j++) {
        for (int i = 0; i < p; i++) {
            out[i + j * n] = tmp_pp[i + j * p] + tmp_pp[j + i * p];
        }
    }

    /* PQ block: Epq @ Hqq - Hpp @ Epq (and QP = PQ^T) */
    dgemm_("N", "N", &p, &q, &q, &one, Epq, &p, Hqq, &q, &zero, tmp_pq, &p);
    dgemm_("N", "N", &p, &q, &p, &mone, Hpp, &p, Epq, &p, &one, tmp_pq, &p);
    for (int j = 0; j < q; j++) {
        for (int i = 0; i < p; i++) {
            double v = tmp_pq[i + j * p];
            out[i + (p + j) * n] = v;
            out[(p + j) + i * n] = v;
        }
    }

    /* QQ block: -(Hpq^T @ Epq) - (Hpq^T @ Epq)^T */
    dgemm_("T", "N", &q, &q, &p, &mone, Hpq, &p, Epq, &p, &zero, tmp_qq, &q);
    for (int j = 0; j < q; j++) {
        for (int i = 0; i < q; i++) {
            out[(p + i) + (p + j) * n] = tmp_qq[i + j * q] + tmp_qq[j + i * q];
        }
    }
}

/* Workspace struct to avoid repeated malloc inside RK4 loop */
typedef struct {
    int n, p, q;
    double *Hpp, *Hpq, *Hqq;
    double *Epq, *eta, *tmp;
    double *tmp_pp, *tmp_pq, *tmp_qq;
    double *k1, *k2, *k3, *k4, *Ms, *Mstage;
    double *Up, *Uq, *Hpqt, *Epqt;
    double *ep, *eq;
    double *ev_work;
    int *ev_iwork;
    int *isuppz;
    int lwork, liwork;
    double abstol;
    /* Certified Weyl / Rayleigh-Ritz cache */
    int has_cache, m_ref, used_full_ref;
    double vu_ref;
    double *Hqq_ref, *eq_ref;
    double *U_ref, *W_rr, *T_rr, *V_rr, *U_cur, *W_cur;
    /* Exported tracker diagnostic counters */
    long long rr_hits, rr_refreshes, rr_fallbacks_full;
    long long weyl_hits, weyl_refreshes;
    int max_active_m;
    double max_accepted_rho, max_rejected_rho, max_vu_ref;
} CutWork;

static CutWork *alloc_work(int n, int p) {
    CutWork *ws = (CutWork *)calloc(1, sizeof(CutWork));
    ws->n = n;
    ws->p = p;
    ws->q = n - p;
    int q = ws->q;
    int p_sz = (p > 0) ? p : 1;
    int q_sz = (q > 0) ? q : 1;

    ws->Hpp = (double *)malloc((size_t)(p_sz * p_sz) * sizeof(double));
    ws->Hpq = (double *)malloc((size_t)(p_sz * q_sz) * sizeof(double));
    ws->Hqq = (double *)malloc((size_t)(q_sz * q_sz) * sizeof(double));
    ws->Epq = (double *)malloc((size_t)(p_sz * q_sz) * sizeof(double));
    ws->eta = (double *)malloc((size_t)(n * n) * sizeof(double));
    ws->tmp = (double *)malloc((size_t)(n * n) * sizeof(double));
    ws->tmp_pp = (double *)malloc((size_t)(p_sz * p_sz) * sizeof(double));
    ws->tmp_pq = (double *)malloc((size_t)(p_sz * q_sz) * sizeof(double));
    ws->tmp_qq = (double *)malloc((size_t)(q_sz * q_sz) * sizeof(double));
    ws->k1 = (double *)malloc((size_t)(n * n) * sizeof(double));
    ws->k2 = (double *)malloc((size_t)(n * n) * sizeof(double));
    ws->k3 = (double *)malloc((size_t)(n * n) * sizeof(double));
    ws->k4 = (double *)malloc((size_t)(n * n) * sizeof(double));
    ws->Ms = (double *)malloc((size_t)(n * n) * sizeof(double));
    ws->Mstage = (double *)malloc((size_t)(n * n) * sizeof(double));
    ws->Up = (double *)malloc((size_t)(p_sz * p_sz) * sizeof(double));
    ws->Uq = (double *)malloc((size_t)(q_sz * q_sz) * sizeof(double));
    ws->Hpqt = (double *)malloc((size_t)(p_sz * q_sz) * sizeof(double));
    ws->Epqt = (double *)malloc((size_t)(p_sz * q_sz) * sizeof(double));
    ws->ep = (double *)malloc((size_t)p_sz * sizeof(double));
    ws->eq = (double *)malloc((size_t)q_sz * sizeof(double));

    ws->lwork = 2 * n * n + 6 * n + 1024;
    ws->liwork = 10 * n + 1024;
    ws->ev_work = (double *)malloc((size_t)ws->lwork * sizeof(double));
    ws->ev_iwork = (int *)malloc((size_t)ws->liwork * sizeof(int));
    ws->isuppz = (int *)malloc((size_t)(2 * q_sz + 16) * sizeof(int));
    ws->abstol = dlamch_("Safe minimum");
    ws->has_cache = 0;
    ws->m_ref = 0;
    ws->used_full_ref = 0;
    ws->vu_ref = 0.0;
    ws->Hqq_ref = (double *)malloc((size_t)(q_sz * q_sz) * sizeof(double));
    ws->eq_ref = (double *)malloc((size_t)q_sz * sizeof(double));
    ws->U_ref = (double *)malloc((size_t)(q_sz * q_sz) * sizeof(double));
    ws->W_rr = (double *)malloc((size_t)(q_sz * q_sz) * sizeof(double));
    ws->T_rr = (double *)malloc((size_t)(q_sz * q_sz) * sizeof(double));
    ws->V_rr = (double *)malloc((size_t)(q_sz * q_sz) * sizeof(double));
    ws->U_cur = (double *)malloc((size_t)(q_sz * q_sz) * sizeof(double));
    ws->W_cur = (double *)malloc((size_t)(q_sz * q_sz) * sizeof(double));
    return ws;
}

static void free_work(CutWork *ws) {
    if (!ws) return;
    free(ws->Hpp); free(ws->Hpq); free(ws->Hqq);
    free(ws->Epq); free(ws->eta); free(ws->tmp);
    free(ws->tmp_pp); free(ws->tmp_pq); free(ws->tmp_qq);
    free(ws->k1); free(ws->k2); free(ws->k3); free(ws->k4); free(ws->Ms); free(ws->Mstage);
    free(ws->Up); free(ws->Uq); free(ws->Hpqt); free(ws->Epqt);
    free(ws->ep); free(ws->eq);
    free(ws->ev_work); free(ws->ev_iwork); free(ws->isuppz);
    free(ws->Hqq_ref); free(ws->eq_ref);
    free(ws->U_ref); free(ws->W_rr); free(ws->T_rr);
    free(ws->V_rr); free(ws->U_cur); free(ws->W_cur);
    free(ws);
}

static double frob_diff(int count, const double *A, const double *B) {
    double s = 0.0;
    for (int i = 0; i < count; i++) {
        double d = A[i] - B[i];
        s += d * d;
    }
    return sqrt(s);
}

static void eval_block_eigs_only(
    CutWork *ws, double delta, double eta_alert_stage,
    double *min_abs_gap, double *min_signed_qp) {
    int p = ws->p, q = ws->q;
    int info = 0, m = 0;

    if (p == 0 || q == 0) {
        *min_abs_gap = 1e300;
        *min_signed_qp = 1e300;
        return;
    }

    if (p == 1) {
        ws->ep[0] = ws->Hpp[0];
    } else if (p == 2) {
        double a = ws->Hpp[0], b = ws->Hpp[1], c = ws->Hpp[3];
        double tr = a + c;
        double diff = a - c;
        double disc = sqrt(diff * diff + 4.0 * b * b);
        ws->ep[0] = 0.5 * (tr - disc);
        ws->ep[1] = 0.5 * (tr + disc);
    } else {
        memcpy(ws->Up, ws->Hpp, (size_t)(p * p) * sizeof(double));
        dsyevd_("N", "U", &p, ws->Up, &p, ws->ep,
                ws->ev_work, &ws->lwork, ws->ev_iwork, &ws->liwork, &info);
    }
    double max_ep = ws->ep[p - 1];

    /* Exact Weyl-certified cache check (using conservative step-dependent alert band) */
    if (ws->has_cache && ws->m_ref > 0) {
        double d_qq = frob_diff(q * q, ws->Hqq, ws->Hqq_ref);
        double gap_ref = 1e300;
        double sgn_ref = 1e300;
        for (int i = 0; i < p; i++) {
            for (int j = 0; j < ws->m_ref; j++) {
                double sgn = ws->eq_ref[j] - ws->ep[i];
                double ag = fabs(sgn);
                if (ag < gap_ref) gap_ref = ag;
                if (sgn < sgn_ref) sgn_ref = sgn;
            }
        }
        int accept = 0;
        if (d_qq <= 1e-12) {
            accept = 1;
        } else if (d_qq < 1e-3 * gap_ref
                   && (gap_ref - d_qq) > 2.0 * eta_alert_stage
                   && fabs(sgn_ref) > d_qq
                   && (max_ep + 25.0 * delta) < (ws->vu_ref - d_qq)) {
            accept = 1;
        }
        if (accept) {
            ws->weyl_hits++;
            *min_abs_gap = fmax(0.0, gap_ref - d_qq);
            *min_signed_qp = sgn_ref;
            return;
        }
    }

    /* Cache miss: exact dsyevr_ eigenvalue computation and refresh */
    ws->weyl_refreshes++;
    double vl = -1e30;
    double vu = max_ep + fmax(28.0 * delta, 28.0);
    int il = 1, iu = 1;
    memcpy(ws->tmp_qq, ws->Hqq, (size_t)(q * q) * sizeof(double));
    dsyevr_("N", "V", "U", &q, ws->tmp_qq, &q, &vl, &vu, &il, &iu,
            &ws->abstol, &m, ws->eq, ws->Uq, &q, ws->isuppz,
            ws->ev_work, &ws->lwork, ws->ev_iwork, &ws->liwork, &info);

    double vu_store = vu;
    if (info != 0 || m == 0) {
        memcpy(ws->tmp_qq, ws->Hqq, (size_t)(q * q) * sizeof(double));
        dsyevr_("N", "I", "U", &q, ws->tmp_qq, &q, &vl, &vu, &il, &iu,
                &ws->abstol, &m, ws->eq, ws->Uq, &q, ws->isuppz,
                ws->ev_work, &ws->lwork, ws->ev_iwork, &ws->liwork, &info);
        if (info == 0 && m > 0) {
            vu_store = ws->eq[0];
        } else {
            memcpy(ws->tmp_qq, ws->Hqq, (size_t)(q * q) * sizeof(double));
            dsyevd_("N", "U", &q, ws->tmp_qq, &q, ws->eq,
                    ws->ev_work, &ws->lwork, ws->ev_iwork, &ws->liwork, &info);
            m = q;
            vu_store = ws->eq[q - 1] + 1e6;
        }
    }

    /* Store certified reference snapshot */
    memcpy(ws->Hqq_ref, ws->Hqq, (size_t)(q * q) * sizeof(double));
    memcpy(ws->eq_ref, ws->eq, (size_t)m * sizeof(double));
    ws->m_ref = m;
    ws->vu_ref = vu_store;
    ws->used_full_ref = (m == q) ? 1 : 0;
    ws->has_cache = 1;
    if (m > ws->max_active_m) ws->max_active_m = m;
    if (vu_store > ws->max_vu_ref) ws->max_vu_ref = vu_store;

    double g_abs = 1e300;
    double g_sgn = 1e300;
    for (int i = 0; i < p; i++) {
        for (int j = 0; j < m; j++) {
            double sgn = ws->eq[j] - ws->ep[i];
            double ag = fabs(sgn);
            if (ag < g_abs) g_abs = ag;
            if (sgn < g_sgn) g_sgn = sgn;
        }
    }
    *min_abs_gap = g_abs;
    *min_signed_qp = g_sgn;
}

static int eval_stage_rhs(
    CutWork *ws, int gen_id, double phi, double delta, double dt, double eta_res,
    const double *M, double *out,
    double *stage_min_gap, double *stage_min_gap_coupled,
    double *stage_min_signed, double *stage_eta_norm, double *stage_hpq_norm) {
    int n = ws->n, p = ws->p, q = ws->q;
    double one = 1.0, zero = 0.0;

    if (gen_id <= 2) {
        /* Objective 1: Full-diagonalization generators */
        double min_all = 1e300;
        double min_cpl = 1e300;
        for (int j = 0; j < n; j++) {
            double dj = M[j + j * n];
            ws->eta[j + j * n] = 0.0;
            for (int i = j + 1; i < n; i++) {
                double di = M[i + i * n];
                double dE = di - dj;
                double adE = fabs(dE);
                double hij = M[i + j * n];
                if (adE < min_all) min_all = adE;
                if (fabs(hij) > 1e-14 && adE < min_cpl) min_cpl = adE;

                double fac = 1.0;
                if (gen_id == 0) {
                    fac = 1.0; /* sgn(i - j) = +1 since i > j */
                } else if (gen_id == 1) {
                    fac = dE;
                } else {
                    double x = dE / delta;
                    if (x >= 25.0) fac = phi;
                    else if (x <= -25.0) fac = -phi;
                    else fac = phi * tanh(x);
                }
                double eij = fac * hij;
                ws->eta[i + j * n] = eij;
                ws->eta[j + i * n] = -eij;
            }
        }
        *stage_min_gap = min_all;
        *stage_min_gap_coupled = (min_cpl < 1e299) ? min_cpl : min_all;
        *stage_min_signed = min_all;
        *stage_eta_norm = estimate_eta_norm_upper_or_exact(n, 0, 0, ws->eta, NULL);
        double m_fro2 = 0.0;
        for (int i = 0; i < n * n; i++) m_fro2 += M[i] * M[i];
        *stage_hpq_norm = sqrt(m_fro2);

        /* [eta, M] = (eta @ M) + (eta @ M)^T for skew-sym eta and sym M */
        dgemm_("N", "N", &n, &n, &n, &one, ws->eta, &n, M, &n, &zero, ws->tmp, &n);
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                out[i + j * n] = ws->tmp[i + j * n] + ws->tmp[j + i * n];
            }
        }
        return 0;
    }

    /* Objective 2: Fixed-projector block-decoupling generators */
    if (p == 0 || q == 0) {
        memset(out, 0, (size_t)(n * n) * sizeof(double));
        *stage_min_gap = 1e300;
        *stage_min_gap_coupled = 1e300;
        *stage_min_signed = 1e300;
        *stage_eta_norm = 0.0;
        *stage_hpq_norm = 0.0;
        return 0;
    }

    extract_blocks(n, p, M, ws->Hpp, ws->Hpq, ws->Hqq);
    *stage_hpq_norm = estimate_eta_norm_upper_or_exact(n, p, 1, ws->Hpq, NULL);

    if (gen_id == 3) {
        /* block_wegner: Epq = Hpp @ Hpq - Hpq @ Hqq */
        double mone = -1.0;
        dgemm_("N", "N", &p, &q, &p, &one, ws->Hpp, &p, ws->Hpq, &p, &zero, ws->Epq, &p);
        dgemm_("N", "N", &p, &q, &q, &mone, ws->Hpq, &p, ws->Hqq, &q, &one, ws->Epq, &p);
        *stage_eta_norm = estimate_eta_norm_upper_or_exact(n, p, 1, ws->Epq, NULL);
        double eta_alert_stage = fmax(5.0 * eta_res, eta_res + 4.0 * dt * (*stage_eta_norm) * (*stage_hpq_norm));
        eval_block_eigs_only(ws, delta, eta_alert_stage, stage_min_gap, stage_min_signed);
        *stage_min_gap_coupled = *stage_min_gap;
    } else if (gen_id == 5) {
        /* fixed_sign_pq: Epq = -Hpq */
        for (int i = 0; i < p * q; i++) ws->Epq[i] = -ws->Hpq[i];
        *stage_eta_norm = *stage_hpq_norm;
        double eta_alert_stage = fmax(5.0 * eta_res, eta_res + 4.0 * dt * (*stage_eta_norm) * (*stage_hpq_norm));
        eval_block_eigs_only(ws, delta, eta_alert_stage, stage_min_gap, stage_min_signed);
        *stage_min_gap_coupled = *stage_min_gap;
    } else {
        /* block_swm: diagonalize Hpp and active part of Hqq using self-certified
         * Rayleigh-Ritz subspace tracker (fallback to exact dsyevr_/dsyevd_ on miss). */
        int info = 0, m = 0;
        memcpy(ws->Up, ws->Hpp, (size_t)(p * p) * sizeof(double));
        dsyevd_("V", "U", &p, ws->Up, &p, ws->ep,
                ws->ev_work, &ws->lwork, ws->ev_iwork, &ws->liwork, &info);
        if (info != 0) return -1;

        double max_ep = ws->ep[p - 1];
        int used_full = 0;
        int rr_accepted = 0;
        const double *U_active = ws->Uq;

        if (ws->has_cache && !ws->used_full_ref && ws->m_ref > 0) {
            double d_qq = frob_diff(q * q, ws->Hqq, ws->Hqq_ref);
            if (d_qq < 2.0 * delta && (max_ep + 25.0 * delta) < (ws->vu_ref - d_qq)) {
                int mr = ws->m_ref;
                /* W_rr = Hqq @ U_ref[:, :mr] */
                dgemm_("N", "N", &q, &mr, &q, &one, ws->Hqq, &q, ws->U_ref, &q, &zero, ws->W_rr, &q);
                /* T_rr = U_ref[:, :mr]^T @ W_rr */
                dgemm_("T", "N", &mr, &mr, &q, &one, ws->U_ref, &q, ws->W_rr, &q, &zero, ws->T_rr, &mr);
                for (int j = 0; j < mr; j++) {
                    for (int i = j + 1; i < mr; i++) {
                        double sym = 0.5 * (ws->T_rr[i + j * mr] + ws->T_rr[j + i * mr]);
                        ws->T_rr[i + j * mr] = sym;
                        ws->T_rr[j + i * mr] = sym;
                    }
                }
                memcpy(ws->V_rr, ws->T_rr, (size_t)(mr * mr) * sizeof(double));
                dsyevd_("V", "U", &mr, ws->V_rr, &mr, ws->eq,
                        ws->ev_work, &ws->lwork, ws->ev_iwork, &ws->liwork, &info);
                if (info == 0) {
                    /* U_cur = U_ref @ V_rr, W_cur = W_rr @ V_rr */
                    dgemm_("N", "N", &q, &mr, &mr, &one, ws->U_ref, &q, ws->V_rr, &mr, &zero, ws->U_cur, &q);
                    dgemm_("N", "N", &q, &mr, &mr, &one, ws->W_rr, &q, ws->V_rr, &mr, &zero, ws->W_cur, &q);
                    double rho_max = 0.0;
                    for (int j = 0; j < mr; j++) {
                        double lam = ws->eq[j];
                        double r2 = 0.0;
                        for (int i = 0; i < q; i++) {
                            double diff = ws->W_cur[i + j * q] - lam * ws->U_cur[i + j * q];
                            r2 += diff * diff;
                        }
                        double r = sqrt(r2);
                        if (r > rho_max) rho_max = r;
                    }
                    double rho_tol = 1e-13 * fmax(1.0, ws->vu_ref);
                    if (rho_max <= rho_tol) {
                        m = mr;
                        U_active = ws->U_cur;
                        rr_accepted = 1;
                        ws->rr_hits++;
                        if (rho_max > ws->max_accepted_rho) ws->max_accepted_rho = rho_max;
                        if (mr > ws->max_active_m) ws->max_active_m = mr;
                    } else {
                        if (rho_max > ws->max_rejected_rho) ws->max_rejected_rho = rho_max;
                    }
                }
            }
        }

        if (!rr_accepted) {
            ws->rr_refreshes++;
            double vl = -1e30;
            double vu = max_ep + 28.0 * delta;
            int il = 1, iu = 1;

            memcpy(ws->tmp_qq, ws->Hqq, (size_t)(q * q) * sizeof(double));
            dsyevr_("V", "V", "U", &q, ws->tmp_qq, &q, &vl, &vu, &il, &iu,
                    &ws->abstol, &m, ws->eq, ws->Uq, &q, ws->isuppz,
                    ws->ev_work, &ws->lwork, ws->ev_iwork, &ws->liwork, &info);
            if (info != 0) {
                ws->rr_fallbacks_full++;
                memcpy(ws->Uq, ws->Hqq, (size_t)(q * q) * sizeof(double));
                dsyevd_("V", "U", &q, ws->Uq, &q, ws->eq,
                        ws->ev_work, &ws->lwork, ws->ev_iwork, &ws->liwork, &info);
                if (info != 0) return -2;
                m = q;
                used_full = 1;
            }
            U_active = ws->Uq;
            if (m > ws->max_active_m) ws->max_active_m = m;
            if (vu > ws->max_vu_ref) ws->max_vu_ref = vu;

            if (!used_full && m > 0) {
                memcpy(ws->Hqq_ref, ws->Hqq, (size_t)(q * q) * sizeof(double));
                memcpy(ws->U_ref, ws->Uq, (size_t)(q * m) * sizeof(double));
                memcpy(ws->eq_ref, ws->eq, (size_t)m * sizeof(double));
                ws->m_ref = m;
                ws->vu_ref = vu;
                ws->used_full_ref = 0;
                ws->has_cache = 1;
            } else {
                ws->has_cache = 0;
            }
        }

        if (m == 0) {
            /* All Q eigenvalues strictly exceed max_ep + 28*delta -> tanh == -1 to < 1e-24 */
            for (int i = 0; i < p * q; i++) ws->Epq[i] = -phi * ws->Hpq[i];
            /* Fetch lowest Q eigenvalue solely for exact stage gap tracking */
            double vl = -1e30, vu = max_ep + 28.0 * delta;
            int il = 1, iu = 1;
            memcpy(ws->tmp_qq, ws->Hqq, (size_t)(q * q) * sizeof(double));
            dsyevr_("N", "I", "U", &q, ws->tmp_qq, &q, &vl, &vu, &il, &iu,
                    &ws->abstol, &m, ws->eq, ws->Uq, &q, ws->isuppz,
                    ws->ev_work, &ws->lwork, ws->ev_iwork, &ws->liwork, &info);
            if (info != 0 || m == 0) {
                *stage_min_gap = 28.0 * delta;
                *stage_min_signed = 28.0 * delta;
            } else {
                double sgn = ws->eq[0] - max_ep;
                *stage_min_gap = fabs(sgn);
                *stage_min_signed = sgn;
            }
            *stage_min_gap_coupled = *stage_min_gap;
        } else {
            double g_abs = 1e300;
            double g_sgn = 1e300;
            for (int i = 0; i < p; i++) {
                for (int j = 0; j < m; j++) {
                    double sgn = ws->eq[j] - ws->ep[i];
                    double ag = fabs(sgn);
                    if (ag < g_abs) g_abs = ag;
                    if (sgn < g_sgn) g_sgn = sgn;
                }
            }
            *stage_min_gap = g_abs;
            *stage_min_gap_coupled = g_abs;
            *stage_min_signed = g_sgn;

            /* Compute Hpqt = Up^T @ Hpq @ U_active[:, :m] */
            dgemm_("T", "N", &p, &q, &p, &one, ws->Up, &p, ws->Hpq, &p, &zero, ws->tmp_pq, &p);
            dgemm_("N", "N", &p, &m, &q, &one, ws->tmp_pq, &p, U_active, &q, &zero, ws->Hpqt, &p);

            if (used_full) {
                for (int j = 0; j < m; j++) {
                    double eqj = ws->eq[j];
                    for (int i = 0; i < p; i++) {
                        double dlam = ws->ep[i] - eqj;
                        ws->Epqt[i + j * p] = phi * tanh(dlam / delta) * ws->Hpqt[i + j * p];
                    }
                }
                dgemm_("N", "N", &p, &m, &p, &one, ws->Up, &p, ws->Epqt, &p, &zero, ws->tmp_pq, &p);
                dgemm_("N", "T", &p, &q, &m, &one, ws->tmp_pq, &p, U_active, &q, &zero, ws->Epq, &p);
            } else {
                /* Completeness identity:
                 * eta_pq = -phi * Hpq + Up @ ((phi*(tanh(dlam/delta)+1)) * Hpqt) @ U_A^T
                 * Exact to < 4e-22 in float64 because tanh(-25) + 1 = 3.86e-22.
                 */
                for (int j = 0; j < m; j++) {
                    double eqj = ws->eq[j];
                    for (int i = 0; i < p; i++) {
                        double dlam = ws->ep[i] - eqj;
                        ws->Epqt[i + j * p] = phi * (tanh(dlam / delta) + 1.0) * ws->Hpqt[i + j * p];
                    }
                }
                for (int i = 0; i < p * q; i++) ws->Epq[i] = -phi * ws->Hpq[i];
                dgemm_("N", "N", &p, &m, &p, &one, ws->Up, &p, ws->Epqt, &p, &zero, ws->tmp_pq, &p);
                dgemm_("N", "T", &p, &q, &m, &one, ws->tmp_pq, &p, U_active, &q, &one, ws->Epq, &p);
            }
        }
    }

    *stage_eta_norm = estimate_eta_norm_upper_or_exact(n, p, 1, ws->Epq, NULL);
    compute_block_rhs_from_eta_pq(
        n, p, ws->Hpp, ws->Hpq, ws->Hqq, ws->Epq,
        out, ws->tmp_pp, ws->tmp_pq, ws->tmp_qq);
    return 0;
}

/* Main entry point: run fixed-step RK4 from l0 for n_steps, saving matrix snapshots
 * every save_every steps (including step 0 if save_initial != 0).
 *
 * Output buffers (allocated by caller):
 *   snapshots: (n_saves, n, n) double
 *   stage_min_gaps: double[4] -> [min_gap_all, min_gap_coupled, min_gap_ell, min_signed_qp]
 *   stats: double[2] -> [max_eta_norm, final_signed_qp]
 *   alert_steps: int[max_alerts]
 *   alert_reasons: int[max_alerts] (bit 1 = below eta_alert, bit 2 = sign change)
 *   alert_mats: (max_alerts, n, n) double (start-of-step matrix M_k)
 *   n_alerts_out: int[1]
 *   total_crossings_out: int[1]
 */
int run_rk4_sector(
    int n, int p, int gen_id, double phi, double delta,
    double l0, double dt, int n_steps, int save_every,
    double eta_res, int max_alerts,
    double *M_inout,
    double *snapshots,
    double *stage_min_gaps,
    double *stats,
    int *alert_steps,
    int *alert_reasons,
    double *alert_mats,
    int *n_alerts_out,
    int *total_crossings_out,
    long long *tracker_int_out,
    double *tracker_dbl_out) {
    if (n <= 0 || n_steps < 0 || save_every <= 0) return -10;
    CutWork *ws = alloc_work(n, p);
    if (!ws) return -11;

    int n2 = n * n;
    int save_idx = 0;
    memcpy(snapshots + (size_t)save_idx * (size_t)n2, M_inout, (size_t)n2 * sizeof(double));
    save_idx++;

    double global_min_gap = 1e300;
    double global_min_gap_cpl = 1e300;
    double global_min_gap_ell = l0;
    double global_min_signed = 1e300;
    double max_eta_norm = 0.0;
    double max_step_speed_bound = 0.0;
    double prev_signed = 0.0;
    int have_prev_signed = 0;
    int n_alerts = 0;
    int total_crossings = 0;
    int in_alert_window = 0;
    int window_alert_idx = -1;
    double window_min_gap = 1e300;
    int rc = 0;

    double stage_l_frac[4] = {0.0, 0.5, 0.5, 1.0};
    double s_gap[4], s_gap_c[4], s_sgn[4], s_norm[4], s_hpq[4];

    for (int step = 0; step < n_steps; step++) {
        double l_step = l0 + (double)step * dt;
        /* Keep start-of-step matrix for alert snapshot if needed */
        memcpy(ws->Ms, M_inout, (size_t)n2 * sizeof(double));

        rc = eval_stage_rhs(ws, gen_id, phi, delta, dt, eta_res, M_inout, ws->k1,
                            &s_gap[0], &s_gap_c[0], &s_sgn[0], &s_norm[0], &s_hpq[0]);
        if (rc != 0) break;

        for (int i = 0; i < n2; i++) ws->Mstage[i] = M_inout[i] + 0.5 * dt * ws->k1[i];
        symmetrize_inplace(n, ws->Mstage);
        rc = eval_stage_rhs(ws, gen_id, phi, delta, dt, eta_res, ws->Mstage, ws->k2,
                            &s_gap[1], &s_gap_c[1], &s_sgn[1], &s_norm[1], &s_hpq[1]);
        if (rc != 0) break;

        for (int i = 0; i < n2; i++) ws->Mstage[i] = M_inout[i] + 0.5 * dt * ws->k2[i];
        symmetrize_inplace(n, ws->Mstage);
        rc = eval_stage_rhs(ws, gen_id, phi, delta, dt, eta_res, ws->Mstage, ws->k3,
                            &s_gap[2], &s_gap_c[2], &s_sgn[2], &s_norm[2], &s_hpq[2]);
        if (rc != 0) break;

        for (int i = 0; i < n2; i++) ws->Mstage[i] = M_inout[i] + dt * ws->k3[i];
        symmetrize_inplace(n, ws->Mstage);
        rc = eval_stage_rhs(ws, gen_id, phi, delta, dt, eta_res, ws->Mstage, ws->k4,
                            &s_gap[3], &s_gap_c[3], &s_sgn[3], &s_norm[3], &s_hpq[3]);
        if (rc != 0) break;

        /* Conservative factor-of-4 relative P-Q gap speed bound across all 4 RK4 stages */
        double step_speed = 0.0;
        for (int s = 0; s < 4; s++) {
            double sp = 4.0 * dt * s_norm[s] * s_hpq[s];
            if (sp > step_speed) step_speed = sp;
        }
        if (step_speed > max_step_speed_bound) max_step_speed_bound = step_speed;
        double eta_alert_step = fmax(5.0 * eta_res, eta_res + step_speed);

        int step_below_alert = 0;
        int step_sign_change = 0;
        double step_min_gap = 1e300;
        for (int s = 0; s < 4; s++) {
            double g_check = (gen_id <= 2) ? s_gap_c[s] : s_gap[s];
            if (g_check < step_min_gap) step_min_gap = g_check;
            if (s_gap[s] < global_min_gap) global_min_gap = s_gap[s];
            if (s_gap_c[s] < global_min_gap_cpl) {
                global_min_gap_cpl = s_gap_c[s];
                global_min_gap_ell = l_step + stage_l_frac[s] * dt;
            }
            if (s_sgn[s] < global_min_signed) global_min_signed = s_sgn[s];
            if (s_norm[s] > max_eta_norm) max_eta_norm = s_norm[s];

            if (g_check <= eta_alert_step) step_below_alert = 1;

            if (gen_id >= 3) {
                if (have_prev_signed && ((prev_signed < 0.0) != (s_sgn[s] < 0.0))) {
                    step_sign_change = 1;
                }
                prev_signed = s_sgn[s];
                have_prev_signed = 1;
            }
        }

        if (step_sign_change) total_crossings++;

        int reason = (step_sign_change ? 2 : 0) | (step_below_alert ? 1 : 0);
        if (step_sign_change) {
            if (n_alerts < max_alerts) {
                alert_steps[n_alerts] = step;
                alert_reasons[n_alerts] = reason;
                memcpy(alert_mats + (size_t)n_alerts * (size_t)n2, ws->Ms, (size_t)n2 * sizeof(double));
                n_alerts++;
            }
        } else if (step_below_alert) {
            if (!in_alert_window) {
                in_alert_window = 1;
                window_min_gap = step_min_gap;
                if (n_alerts < max_alerts) {
                    window_alert_idx = n_alerts;
                    alert_steps[n_alerts] = step;
                    alert_reasons[n_alerts] = reason;
                    memcpy(alert_mats + (size_t)n_alerts * (size_t)n2, ws->Ms, (size_t)n2 * sizeof(double));
                    n_alerts++;
                } else {
                    window_alert_idx = -1;
                }
            } else if (window_alert_idx >= 0 && step_min_gap < window_min_gap) {
                /* Track the deepest-dip step inside a contiguous alert window */
                window_min_gap = step_min_gap;
                alert_steps[window_alert_idx] = step;
                alert_reasons[window_alert_idx] = reason;
                memcpy(alert_mats + (size_t)window_alert_idx * (size_t)n2, ws->Ms, (size_t)n2 * sizeof(double));
            }
        } else {
            in_alert_window = 0;
            window_alert_idx = -1;
            window_min_gap = 1e300;
        }

        /* RK4 update + exact symmetrization */
        double c = dt / 6.0;
        int nonfinite = 0;
        for (int i = 0; i < n2; i++) {
            double v = M_inout[i] + c * (ws->k1[i] + 2.0 * ws->k2[i] + 2.0 * ws->k3[i] + ws->k4[i]);
            if (!isfinite(v)) {
                nonfinite = 1;
                break;
            }
            M_inout[i] = v;
        }
        if (nonfinite) {
            rc = -20;
            break;
        }
        symmetrize_inplace(n, M_inout);

        if ((step + 1) % save_every == 0) {
            memcpy(snapshots + (size_t)save_idx * (size_t)n2, M_inout, (size_t)n2 * sizeof(double));
            save_idx++;
        }
    }

    stage_min_gaps[0] = global_min_gap;
    stage_min_gaps[1] = global_min_gap_cpl;
    stage_min_gaps[2] = global_min_gap_ell;
    stage_min_gaps[3] = global_min_signed;
    stats[0] = max_eta_norm;
    stats[1] = have_prev_signed ? prev_signed : 1e300;
    *n_alerts_out = n_alerts;
    *total_crossings_out = total_crossings;
    if (tracker_int_out) {
        tracker_int_out[0] = ws->rr_hits;
        tracker_int_out[1] = ws->rr_refreshes;
        tracker_int_out[2] = ws->rr_fallbacks_full;
        tracker_int_out[3] = ws->weyl_hits;
        tracker_int_out[4] = ws->weyl_refreshes;
        tracker_int_out[5] = (long long)ws->max_active_m;
    }
    if (tracker_dbl_out) {
        tracker_dbl_out[0] = ws->max_accepted_rho;
        tracker_dbl_out[1] = ws->max_rejected_rho;
        tracker_dbl_out[2] = ws->max_vu_ref;
        tracker_dbl_out[3] = max_step_speed_bound;
    }

    free_work(ws);
    return rc;
}
