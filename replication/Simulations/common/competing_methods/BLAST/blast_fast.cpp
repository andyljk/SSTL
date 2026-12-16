// Fast BLAST sampler: C++ (RcppArmadillo) version of BLASTreg::blast_select at
// github.com/TelescaLab/BLASTreg commit a2b4fb9. Compiled by blast_fast.R with Rcpp::sourceCpp
// and -ffp-contract=off; see that file for what changed and why.
//
// The horseshoe Gibbs step repeats the original R code operation by operation, with the same
// BLAS/LAPACK calls R makes (dgemv, dgemm, dsyrk, dgesv, dpotrf) and the local scales drawn by
// Mhorseshoe's own compiled rejection_sampler, so its draws are bit-identical to the original's.
// This matters: the chain amplifies rounding differences (about 2x per step), so any other
// algebra here gives a different sample path after a few dozen iterations.
// The gamma update's log marginal likelihood only sets a Bernoulli probability, so there the
// algebra is rearranged for speed; it differs from the original by rounding only.
#include <RcppArmadillo.h>
// [[Rcpp::depends(RcppArmadillo)]]
using namespace Rcpp;
typedef arma::blas_int bint;

// R's  A %*% x  for an m x n matrix A and a vector x (R calls dgemv "N", lda = m)
void r_mv(const double* A, bint m, bint n, const double* x, double* z) {
  const char tr = 'N'; const bint one = 1; const double a1 = 1.0, b0 = 0.0;
  arma::blas::gemv(&tr, &m, &n, &a1, A, &m, x, &one, &b0, z, &one);
}

// R's  t(x) %*% Y  for a vector x of length N and an N x p matrix Y (R calls dgemv "T" on Y)
void r_vm(const double* x, const double* Y, bint N, bint p, double* z) {
  const char tr = 'T'; const bint one = 1; const double a1 = 1.0, b0 = 0.0;
  arma::blas::gemv(&tr, &N, &p, &a1, Y, &N, x, &one, &b0, z, &one);
}

// R's  solve(A, b)  (La_solve: dgesv on a copy, then the dgecon singularity check)
arma::vec r_solve(const arma::mat& A, const arma::vec& b) {
  bint n = A.n_rows, nrhs = 1, info = 0;
  arma::mat LU = A;
  arma::vec x = b;
  std::vector<bint> ipiv(n), iwork(n);
  arma::lapack::gesv(&n, &nrhs, LU.memptr(), &n, ipiv.data(), x.memptr(), &n, &info);
  if (info != 0) Rcpp::stop("dgesv: system is exactly singular (info = %d)", (int) info);
  char one = '1';
  double anorm = arma::lapack::lange(&one, &n, &n, const_cast<double*>(A.memptr()), &n, (double*) nullptr);
  arma::vec work(4 * n);
  double rcond;
  arma::lapack::gecon(&one, &n, LU.memptr(), &n, &anorm, &rcond, work.memptr(), iwork.data(), &info);
  if (rcond < DBL_EPSILON) Rcpp::stop("system is computationally singular: reciprocal condition number = %g", rcond);
  return x;
}

// diag(chol(A)) as R computes it (La_chol: dpotrf "U")
arma::vec r_chol_diag(const arma::mat& A) {
  bint n = A.n_rows, info = 0;
  arma::mat R = A;
  char up = 'U';
  arma::lapack::potrf(&up, &n, R.memptr(), &n, &info);
  if (info != 0) Rcpp::stop("chol: the leading minor of order %d is not positive", (int) info);
  return R.diag();
}

// R's  crossprod(X)  (symcrossprod: dsyrk "U","T", then the upper triangle copied to the lower)
arma::mat r_crossprod(const arma::mat& X) {
  bint nr = X.n_rows, nc = X.n_cols;
  arma::mat Z(nc, nc);
  const char up = 'U', tr = 'T'; const double a1 = 1.0, b0 = 0.0;
  arma::blas::syrk(&up, &tr, &nc, &nr, &a1, X.memptr(), &nr, &b0, Z.memptr(), &nc);
  for (bint i = 1; i < nc; ++i) for (bint j = 0; j < i; ++j) Z(i, j) = Z(j, i);
  return Z;
}

// One exact_horseshoe_gibbs_step (truncated_global_update = FALSE, p_star = NULL), following
// the original line by line. tX = t(X). Q = crossprod(X), used only when p < N.
// Updates eta, xi, sigma2 in place and returns the new beta.
arma::vec hs_step(const arma::mat& X, const arma::mat& tX, const arma::vec& y, const arma::mat& Q,
                  arma::vec& eta, double& xi, double& sigma2, double w, double s, double a, double b,
                  double kappa, bool EB, Function& rejection_sampler) {
  const bint N = X.n_rows, p = X.n_cols;
  double log_xi = R::rnorm(std::log(xi), std::sqrt(s));
  double new_xi = std::exp(log_xi);
  arma::vec etac = eta;
  etac.transform([](double e) { return 1e6 < e ? 1e6 : e; });       // pmin(eta, eta_cap)
  if (1e6 < xi) xi = 1e6;
  if (1e6 < new_xi) new_xi = 1e6;
  double psi = EB ? std::exp(kappa) * std::sqrt(1.0 / N) : 1.0;

  arma::mat A_cur, XDX;   // Q_star (p < N) or M (p >= N) for the current xi
  double ymy;
  if (p < N) {
    arma::vec Xy(p), yX(p);
    double y_square, tmp;
    r_mv(tX.memptr(), p, N, y.memptr(), Xy.memptr());               // t(X) %*% y
    r_mv(y.memptr(), 1, N, y.memptr(), &y_square);                  // t(y) %*% y
    r_vm(y.memptr(), X.memptr(), N, p, yX.memptr());                 // t(y) %*% X
    A_cur = Q;
    for (bint j = 0; j < p; ++j) A_cur(j, j) = xi * etac[j] + Q(j, j);   // xi * diag(eta) + Q
    arma::vec m = r_solve(A_cur, Xy);
    r_mv(yX.memptr(), 1, p, m.memptr(), &tmp);
    ymy = y_square - tmp;
    if (s != 0) {
      arma::mat A_new = Q;
      for (bint j = 0; j < p; ++j) A_new(j, j) = new_xi * etac[j] + Q(j, j);
      arma::vec new_m = r_solve(A_new, Xy);
      r_mv(yX.memptr(), 1, p, new_m.memptr(), &tmp);
      double new_ymy = y_square - tmp;
      arma::vec cd = r_chol_diag(A_cur), ncd = r_chol_diag(A_new);
      long double sl = 0, nsl = 0;                                   // R's sum() accumulates in long double
      for (bint j = 0; j < p; ++j) { sl += std::log((cd[j] * cd[j]) / xi); nsl += std::log((ncd[j] * ncd[j]) / new_xi); }
      double curr_ratio = -((double) sl) / 2 - ((N + w) / 2) * std::log(w + ymy) - std::log(std::sqrt(xi) / psi * (1 + xi * (psi * psi)));
      double new_ratio = -((double) nsl) / 2 - ((N + w) / 2) * std::log(w + new_ymy) - std::log(std::sqrt(new_xi) / psi * (1 + new_xi * (psi * psi)));
      double acc = std::exp(new_ratio - curr_ratio + std::log(new_xi) - std::log(xi));
      if (std::isnan(acc)) Rcpp::stop("xi acceptance probability is NaN");
      if (R::runif(0, 1) < acc) { xi = new_xi; ymy = new_ymy; A_cur = A_new; }
    }
  } else {
    arma::vec inv_eta = 1 / etac;
    arma::mat DX(p, N);
    for (bint i = 0; i < N; ++i) for (bint j = 0; j < p; ++j) DX(j, i) = inv_eta[j] * tX(j, i);   // (1/eta) * t(X)
    XDX.set_size(N, N);
    const char nt = 'N'; const double a1 = 1.0, b0 = 0.0;
    arma::blas::gemm(&nt, &nt, &N, &N, &p, &a1, X.memptr(), &N, DX.memptr(), &p, &b0, XDX.memptr(), &N);  // X %*% DX
    A_cur.set_size(N, N);
    for (bint k = 0; k < N * N; ++k) A_cur[k] = XDX[k] / xi;          // diag(N) + XDX/xi
    for (bint j = 0; j < N; ++j) A_cur(j, j) = 1 + A_cur(j, j);
    arma::vec m = r_solve(A_cur, y);
    r_mv(y.memptr(), 1, N, m.memptr(), &ymy);                        // t(y) %*% m
    if (s != 0) {
      arma::mat A_new(N, N);
      for (bint k = 0; k < N * N; ++k) A_new[k] = XDX[k] / new_xi;
      for (bint j = 0; j < N; ++j) A_new(j, j) = 1 + A_new(j, j);
      arma::vec new_m = r_solve(A_new, y);
      double new_ymy;
      r_mv(y.memptr(), 1, N, new_m.memptr(), &new_ymy);
      arma::vec cd = r_chol_diag(A_cur), ncd = r_chol_diag(A_new);
      long double sl = 0, nsl = 0;
      for (bint j = 0; j < N; ++j) { sl += std::log(cd[j] * cd[j]); nsl += std::log(ncd[j] * ncd[j]); }
      double curr_ratio = -((double) sl) / 2 - ((N + w) / 2) * std::log(w + ymy) - std::log((std::sqrt(xi) / psi) * (1 + xi * (psi * psi)));
      double new_ratio = -((double) nsl) / 2 - ((N + w) / 2) * std::log(w + new_ymy) - std::log((std::sqrt(new_xi) / psi) * (1 + new_xi * (psi * psi)));
      double acc = std::exp(new_ratio - curr_ratio + std::log(new_xi) - std::log(xi));
      if (std::isnan(acc)) Rcpp::stop("xi acceptance probability is NaN");
      if (R::runif(0, 1) < acc) { xi = new_xi; ymy = new_ymy; A_cur = A_new; }
    }
  }

  sigma2 = 1 / R::rgamma((w + N) / 2, 1 / ((w + ymy) / 2));

  arma::vec diag_D(p);
  for (bint j = 0; j < p; ++j) diag_D[j] = 1 / (etac[j] * xi);
  arma::vec u(p), f(N), Xu(N), Um(p);
  for (bint j = 0; j < p; ++j) u[j] = R::rnorm(0, std::sqrt(diag_D[j]));
  for (bint j = 0; j < N; ++j) f[j] = R::rnorm(0, 1);
  r_mv(X.memptr(), N, p, u.memptr(), Xu.memptr());
  arma::vec v(N);
  for (bint j = 0; j < N; ++j) v[j] = Xu[j] + f[j];                // X %*% u + f
  arma::mat U(p, N);
  for (bint i = 0; i < N; ++i) for (bint j = 0; j < p; ++j) U(j, i) = diag_D[j] * tX(j, i);   // diag_D * t(X)
  const double sd_s = std::sqrt(sigma2);
  arma::vec yv(N);
  for (bint j = 0; j < N; ++j) yv[j] = y[j] / sd_s - v[j];         // y / sqrt(sigma2) - v
  arma::vec m_st;
  if (p < N) {
    arma::vec Xyv(p), Xm(N);
    r_mv(tX.memptr(), p, N, yv.memptr(), Xyv.memptr());
    arma::vec m = r_solve(A_cur, Xyv);
    r_mv(X.memptr(), N, p, m.memptr(), Xm.memptr());
    m_st.set_size(N);
    for (bint j = 0; j < N; ++j) m_st[j] = yv[j] - Xm[j];
  } else {
    m_st = r_solve(A_cur, yv);
  }
  r_mv(U.memptr(), p, N, m_st.memptr(), Um.memptr());
  arma::vec new_beta(p);
  for (bint j = 0; j < p; ++j) new_beta[j] = sd_s * (u[j] + Um[j]);   // sqrt(sigma2) * (u + U %*% m_st)

  NumericVector eps(p);
  for (bint j = 0; j < p; ++j) eps[j] = (new_beta[j] * new_beta[j]) * xi / (2 * sigma2);   // (new_beta^2) * xi / (2 * sigma2)
  // Mhorseshoe's compiled sampler reads .Random.seed itself, so hand it the current RNG state and
  // take back the state it leaves.
  PutRNGstate();
  NumericVector eta_new = rejection_sampler(eps, a, b);
  GetRNGstate();
  for (bint j = 0; j < p; ++j) eta[j] = eta_new[j] <= DBL_EPSILON ? DBL_EPSILON : eta_new[j];
  return new_beta;
}

// EB warm-up chain on the target data only (EB = FALSE inside the step, as in the original).
// Returns the xi and sigma2 draws, first element = starting value.
// [[Rcpp::export]]
List blast_eb_chain(const arma::mat& X0, const arma::vec& y0, int n_steps, double xi_init,
                    double kappa, double w, double s, double a, double b) {
  Function rejection_sampler = Environment::namespace_env("Mhorseshoe")["rejection_sampler"];
  int p = X0.n_cols;
  arma::mat tX0 = X0.t(), Q0;   // Q0 is not used: n0 <= p
  if ((int) X0.n_rows > p) Q0 = r_crossprod(X0);
  arma::vec eta(p, arma::fill::ones);
  double xi = xi_init, sigma2 = 1;
  arma::vec xi_out(n_steps + 1), sigma2_out(n_steps + 1);
  xi_out[0] = xi; sigma2_out[0] = sigma2;
  for (int j = 1; j <= n_steps; ++j) {
    hs_step(X0, tX0, y0, Q0, eta, xi, sigma2, w, s, a, b, kappa, false, rejection_sampler);
    xi_out[j] = xi; sigma2_out[j] = sigma2;
  }
  return List::create(_["xi"] = xi_out, _["sigma2"] = sigma2_out);
}

// Main MCMC loop of blast_select (enforce_delta_stronger_shrinkage = FALSE).
// [[Rcpp::export]]
List blast_mcmc(const arma::mat& X, const arma::vec& y, const IntegerVector& n_vec, IntegerVector gamma_init,
                int nmc, double xi_init, double kappa, bool EB, double temp_scale, bool adapt_temp_scale,
                double w, double s, double a, double b) {
  Function rejection_sampler = Environment::namespace_env("Mhorseshoe")["rejection_sampler"];
  const int p = X.n_cols, N = X.n_rows, K = n_vec.size() - 1, n0 = n_vec[0], N_k = N - n0;
  const double log2pi = std::log(2.0 * M_PI), jitter = 1e-8;

  // Fixed quantities: target block; per-source X_k'X_k, X_k'y_k, y_k'y_k (gamma update only).
  arma::mat X0 = X.rows(0, n0 - 1), tX0 = X0.t(), Q0;
  if (n0 > p) Q0 = r_crossprod(X0);
  arma::vec y0 = y.subvec(0, n0 - 1);
  std::vector<arma::mat> G(K);
  std::vector<arma::vec> Xty(K);
  std::vector<double> yy(K);
  std::vector<int> start(K), len(K);
  int off = n0;
  for (int k = 0; k < K; ++k) {
    start[k] = off; len[k] = n_vec[k + 1];
    arma::mat Xk = X.rows(off, off + len[k] - 1);
    arma::vec yk = y.subvec(off, off + len[k] - 1);
    G[k] = r_crossprod(Xk);
    Xty[k] = Xk.t() * yk;
    yy[k] = arma::dot(yk, yk);
    off += len[k];
  }

  std::vector<int> gamma(gamma_init.begin(), gamma_init.end());
  int accepted_count = 0, total_gamma_proposals = 0;
  const double target_acceptance_rate = 0.3;

  arma::vec eta_0(p, arma::fill::ones), etaA(p, arma::fill::ones), eta_A_bar(p, arma::fill::ones);
  double xi_0 = xi_init, xiA = xi_init, xi_A_bar = xi_init;
  double sigma2_0 = 1, sigma2_A = 1, sigma2_A_bar = 1;
  arma::vec wA_new(p, arma::fill::zeros);

  arma::mat betaout(nmc, p), wAout(nmc, p), w0out(nmc, p), etaout(nmc, p);
  IntegerMatrix gammaout(nmc, K);
  arma::vec xi_0out(nmc), sigma2_0out(nmc);

  // Stacked designs of the wA and w0 steps, rebuilt when gamma changes. crossprod of a stacked
  // design depends only on gamma, so it is computed once per configuration and kept.
  arma::mat XA, tXA, XAb, tXAb;
  arma::vec yA_src, yAb_src;
  std::vector<int> gamma_built;
  std::map<unsigned, arma::mat> QA_cache, QAb_cache;
  const arma::mat empty_Q;

  for (int i = 0; i < nmc; ++i) {
    bool informative = false, noninformative = false;
    unsigned key = 0;
    for (int k = 0; k < K; ++k) {
      if (gamma[k] == 1) { informative = true; key |= (1u << k); } else noninformative = true;
    }
    if (gamma != gamma_built) {
      std::vector<arma::uword> rA, rS, rAb;
      for (int r = 0; r < n0; ++r) rA.push_back(r);
      for (int k = 0; k < K; ++k)
        for (int r = start[k]; r < start[k] + len[k]; ++r) {
          if (gamma[k] == 1) { rA.push_back(r); rS.push_back(r); } else rAb.push_back(r);
        }
      XA = X.rows(arma::uvec(rA)); tXA = XA.t();
      if (informative) yA_src = y.elem(arma::uvec(rS));
      if (noninformative) { XAb = X.rows(arma::uvec(rAb)); tXAb = XAb.t(); yAb_src = y.elem(arma::uvec(rAb)); }
      gamma_built = gamma;
    }
    if ((int) XA.n_rows > p && !QA_cache.count(key)) QA_cache[key] = r_crossprod(XA);
    if (noninformative && (int) XAb.n_rows > p && !QAb_cache.count(key)) QAb_cache[key] = r_crossprod(XAb);

    // (2) target delta given current wA
    arma::vec Xw(n0);
    r_mv(X0.memptr(), n0, p, wA_new.memptr(), Xw.memptr());
    arma::vec delta_new = hs_step(X0, tX0, y0 - Xw, Q0, eta_0, xi_0, sigma2_0, w, s, a, b, kappa, EB, rejection_sampler);

    // (3) wA on the target residual stacked with the informative sources
    arma::vec Xd(n0);
    r_mv(X0.memptr(), n0, p, delta_new.memptr(), Xd.memptr());
    arma::vec newy = y0 - Xd;
    if (informative) newy = arma::join_cols(newy, yA_src);
    wA_new = hs_step(XA, tXA, newy, (int) XA.n_rows > p ? QA_cache[key] : empty_Q, etaA, xiA, sigma2_A,
                     w, s, a, b, kappa, EB, rejection_sampler);
    wAout.row(i) = wA_new.t();

    // (4) w0 on the non-informative sources, or on a 3% pseudo sample of source rows
    arma::vec w0_new;
    if (noninformative) {
      w0_new = hs_step(XAb, tXAb, yAb_src, (int) XAb.n_rows > p ? QAb_cache[key] : empty_Q, eta_A_bar, xi_A_bar,
                       sigma2_A_bar, w, s, a, b, kappa, EB, rejection_sampler);
    } else {
      // sample((n0 + 1):N, size = floor(0.03 * N_k)), then y[sample(pseudo_inds)]: R's do_sample
      // without replacement, with R_unif_index, as R does it.
      int k_ps = (int) std::floor(0.03 * N_k);
      std::vector<int> pool(N_k);
      for (int j = 0; j < N_k; ++j) pool[j] = j;
      int nn = N_k;
      arma::uvec pseudo(k_ps);
      for (int j = 0; j < k_ps; ++j) { int jj = (int) R_unif_index(nn); pseudo[j] = n0 + pool[jj]; pool[jj] = pool[--nn]; }
      std::vector<int> pool2(k_ps);
      for (int j = 0; j < k_ps; ++j) pool2[j] = j;
      nn = k_ps;
      arma::vec y_ps(k_ps);
      for (int j = 0; j < k_ps; ++j) { int jj = (int) R_unif_index(nn); y_ps[j] = y[pseudo[pool2[jj]]]; pool2[jj] = pool2[--nn]; }
      arma::mat X_ps = X.rows(pseudo);
      arma::mat Q_ps;
      if ((int) X_ps.n_rows > p) Q_ps = r_crossprod(X_ps);
      w0_new = hs_step(X_ps, X_ps.t(), y_ps, Q_ps, eta_A_bar, xi_A_bar, sigma2_A_bar, w, s, a, b, kappa, EB, rejection_sampler);
    }
    w0out.row(i) = w0_new.t();
    betaout.row(i) = (wA_new + delta_new).t();

    // (6)-(7) gamma update. The log marginal likelihood of a configuration S (informative set) is
    // the original's loglik_Ab + term1 + loglik_A. The original eliminates wA first (M_A, then
    // M_delta = A + P_delta - A M_A^{-1} A, with A = X0'X0); here delta is eliminated first, which
    // gives the same determinant and quadratic form:
    //   det(M_A) det(M_delta) = det(A + P_delta) det(M'),   M' = E + S_A + P_A,
    //   E = A - A (A + P_delta)^{-1} A = X0' W^{-1} X0,    W = I + X0 P_delta^{-1} X0'   (n0 x n0),
    //   det(A + P_delta) = det(P_delta) det(W),
    //   quad_A_bMb = yA'yA + y0' W^{-1} y0 - r' M'^{-1} r,   r = XA'yA + X0' W^{-1} y0.
    // W, E and X0' W^{-1} y0 depend only on P_delta, so they are computed once per iteration.
    arma::vec d_A = (1 / xiA) * (1 / etaA), d_Ab = (1 / xi_A_bar) * (1 / eta_A_bar), d_delta = (1 / xi_0) * (1 / eta_0);
    arma::vec P_A = 1 / (d_A + jitter), P_Ab = 1 / (d_Ab + jitter);
    double sld_A = arma::sum(arma::log(d_A + jitter)), sld_Ab = arma::sum(arma::log(d_Ab + jitter));
    arma::mat X0s = X0.each_row() % arma::sqrt(d_delta + jitter).t();
    arma::mat W = X0s * X0s.t(); W.diag() += 1;
    arma::mat LW = arma::chol(arma::symmatu(W), "lower");
    double logdet_W = 2 * arma::sum(arma::log(LW.diag()));
    arma::mat V = arma::solve(arma::trimatl(LW), X0, arma::solve_opts::fast);
    arma::mat E = arma::symmatu(V.t() * V);
    arma::vec tW = arma::solve(arma::trimatl(LW), y0, arma::solve_opts::fast);
    double y0Wy0 = arma::dot(tW, tW);
    arma::vec e0 = V.t() * tW;

    auto log_ml = [&](const std::vector<int>& g) {
      bool inf = false, ninf = false;
      for (int k = 0; k < K; ++k) { if (g[k] == 1) inf = true; else ninf = true; }
      // non-informative block (a single zero row when empty, as in the original)
      double nAb = 1, yyAb = 0;
      arma::vec XtyAb(p, arma::fill::zeros);
      arma::mat MAb(p, p, arma::fill::zeros);
      if (ninf) {
        nAb = 0;
        for (int k = 0; k < K; ++k) if (g[k] == 0) { MAb += G[k]; XtyAb += Xty[k]; yyAb += yy[k]; nAb += len[k]; }
      }
      MAb.diag() += P_Ab;
      arma::mat LAb = arma::chol(MAb, "lower");
      arma::vec zAb = arma::solve(arma::trimatl(LAb), XtyAb, arma::solve_opts::fast);
      double quad_Ab = yyAb - arma::dot(zAb, zAb);
      double loglik_Ab = -0.5 * nAb * log2pi + std::lgamma(0.5 * (nAb + p - 1)) - 0.5 * sld_Ab
        - arma::sum(arma::log(LAb.diag())) - 0.5 * (nAb + p - 1) * std::log(0.5 * (quad_Ab + 1));
      // informative block plus target (a single zero row when empty)
      double nA = 1, yyA = 0;
      arma::vec r = e0;
      arma::mat MA = E;
      if (inf) {
        nA = 0;
        for (int k = 0; k < K; ++k) if (g[k] == 1) { MA += G[k]; r += Xty[k]; yyA += yy[k]; nA += len[k]; }
      }
      MA.diag() += P_A;
      arma::mat LA = arma::chol(MA, "lower");
      arma::vec zA = arma::solve(arma::trimatl(LA), r, arma::solve_opts::fast);
      double term1 = -0.5 * nA * log2pi - 0.5 * sld_A - 0.5 * logdet_W - arma::sum(arma::log(LA.diag()));
      double quad_A_bMb = yyA + y0Wy0 - arma::dot(zA, zA);
      double loglik_A = std::lgamma(0.5 * (n0 + nA + 4 * p - 1)) - 0.5 * (n0 + nA + 4 * p - 1) * std::log(0.5 * (quad_A_bMb + 1));
      return loglik_Ab + term1 + loglik_A;
    };

    // The configuration equal to the current gamma was already evaluated at the previous k
    // (same d's within an iteration), so it is reused: K + 1 evaluations instead of 2K.
    bool have_cur = false;
    double cur_val = 0;
    for (int k = 0; k < K; ++k) {
      std::vector<int> g = gamma;
      g[k] = 1;
      double log_p1 = (have_cur && gamma[k] == 1) ? cur_val : log_ml(g);
      g[k] = 0;
      double log_p0 = (have_cur && gamma[k] == 0) ? cur_val : log_ml(g);
      double l1 = temp_scale * log_p1, l0 = temp_scale * log_p0;
      double mx = std::max(l1, l0);
      double e1 = std::exp(l1 - mx), e0p = std::exp(l0 - mx);
      double p1 = e1 / (e1 + e0p);
      if (std::isnan(p1)) Rcpp::stop("gamma inclusion probability is NaN");
      int gamma_old = gamma[k];
      gamma[k] = (int) R::rbinom(1, p1);
      cur_val = gamma[k] == 1 ? log_p1 : log_p0;
      have_cur = true;
      if (adapt_temp_scale) {
        total_gamma_proposals += 1;
        if (gamma[k] != gamma_old) accepted_count += 1;
      }
    }

    for (int k = 0; k < K; ++k) gammaout(i, k) = gamma[k];
    etaout.row(i) = eta_0.t();
    xi_0out[i] = xi_0;
    sigma2_0out[i] = sigma2_0;

    if (adapt_temp_scale && total_gamma_proposals > 0) {
      double acceptance_prob = (double) accepted_count / total_gamma_proposals;
      double step_size = 0.1 / std::sqrt((double) (i + 1));
      temp_scale = temp_scale + step_size * (acceptance_prob - target_acceptance_rate);
      temp_scale = std::min(std::max(temp_scale, 1 / std::pow((double) p, 2)), 10.0);
    }
  }

  return List::create(_["betaout"] = betaout, _["wAout"] = wAout, _["w0out"] = w0out, _["etaout"] = etaout,
                      _["gammaout"] = gammaout, _["xi_0out"] = xi_0out, _["sigma2_0out"] = sigma2_0out);
}
