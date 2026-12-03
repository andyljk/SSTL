#pragma once
#include <RcppArmadillo.h>

namespace sstl {

// keep these inline to avoid duplicate symbol linker issues
inline double qnorm_custom(double p) { return R::qnorm(p, 0.0, 1.0, 1, 0); }
inline double pnorm_custom(double x) { return R::pnorm(x, 0.0, 1.0, 1, 0); }

inline arma::vec T_n1_cpp(arma::vec x) {
  arma::uword n = x.n_elem;
  arma::vec out(n);
  for(arma::uword i = 0; i < n; ++i) {out[i] = (x[i] > 0.0);}
  return out;
}

inline arma::vec T_log_cpp(arma::vec x, double k=10.0) {
  arma::uword n = x.n_elem;
  arma::vec out(n);
  double* out_ptr = out.memptr();
  const double* x_ptr = x.memptr();
  for(arma::uword i = 0; i < n; ++i) {out_ptr[i] = 1.0 / (1.0 + std::exp(-k * x_ptr[i]));}
  return out;
}

// NLP slab: H(w) = phi * sign(w) * (exp(d * w^2) - 1)^(1 / (2 * d)).
inline arma::vec H_n1_cpp(arma::vec w, double phi=2.0, double d=2.0) {
  return phi * arma::sign(w) % arma::pow(arma::expm1(d * arma::square(w)), 0.5/d);
}

inline arma::vec T_n2_cpp(arma::vec x) {
  arma::uword n = x.n_elem;
  arma::vec out(n);
  for(arma::uword i = 0; i < n; ++i) {out[i] = (x[i] > 0.0);}
  return out;
}

// NLP2 slab: H(w) = phi * sign(w) * sqrt(abs(w)) * exp(w^2 / 2).
inline arma::vec H_n2_cpp(arma::vec w, double phi=2.0) {
  return phi * arma::sign(w) % arma::sqrt(arma::abs(w)) % arma::exp(0.5 * arma::square(w));
}

inline arma::vec T_c_cpp(arma::vec x) {
  return arma::max(x, zeros(size(x)));
}

// Polynomial-tail slab: H(w) = sign(w) * exp(w^2 / 2).
inline arma::vec H_c_cpp(arma::vec w) {
  return arma::sign(w) % arma::exp(0.5 * arma::square(w));
}

inline arma::vec T_l_cpp(arma::vec x) {
  return arma::max(x, zeros(size(x)));
}

// Identity weight transform H(w) = w for the exponential-tail and Gaussian slabs.
inline arma::vec H_l_cpp(arma::vec w) {
  return w;
}

inline double threshold_from_a0(double a0, double lambda) {
  if (!std::isfinite(a0) || !std::isfinite(lambda) || lambda <= 0.0) {
    return R_NaN;
  }
  double log_thresh_prob = R::pnorm(a0, 0.0, 1.0, 1, 1) / lambda;
  return R::qnorm(log_thresh_prob, 0.0, 1.0, 1, 1);
}


inline double activation_scalar(double a_val, double thresh,
                                int slab_code,
                                bool approx = false,
                                double k_apx = 10.0) {
  double centered = a_val - thresh;
  if (slab_code == 1 || slab_code == 2) {
    return centered > 0.0 ? centered : 0.0;
  }
  if (slab_code == 3) {
    return approx ? 1.0 / (1.0 + std::exp(-k_apx * centered))
      : (centered > 0.0 ? 1.0 : 0.0);
  }
  return centered > 0.0 ? 1.0 : 0.0;
}

inline arma::vec slab_weight_vec(const arma::vec& w, int slab_code) {
  if (slab_code == 1) {
    return H_l_cpp(w);
  }
  if (slab_code == 2) {
    return H_c_cpp(w);
  }
  if (slab_code == 3) {
    return H_n1_cpp(w);
  }
  if (slab_code == 5) {
    return H_l_cpp(w);
  }
  return H_n2_cpp(w);
}

// 3. Helper: Calculate Beta from latent vectors w, a, a0
inline arma::vec get_beta(const arma::vec& w, const arma::vec& a, double tau,
                          double a0, double lambda, int slab_code, bool approx=false, double k_apx=10.0) {
  double threshold = threshold_from_a0(a0, lambda);

  // beta = tau * H(w) * T(a - threshold), element-wise.
  if (slab_code==1){
    return tau * H_l_cpp(w) % T_l_cpp(a - threshold);
  }else if (slab_code==2){
    return tau * H_c_cpp(w) % T_c_cpp(a - threshold);
  }else if (slab_code == 3){
    arma::vec act = approx ? T_log_cpp(a - threshold, k_apx) : T_n1_cpp(a - threshold);
    return tau * H_n1_cpp(w) % act;
  }else if (slab_code == 5){
    return tau * H_l_cpp(w) % T_n1_cpp(a - threshold);
  }else {
    return tau * H_n2_cpp(w) % T_n2_cpp(a - threshold);
  }
}

inline arma::vec get_beta_group(const arma::vec& w, const arma::vec& a_group,
                                const Rcpp::IntegerVector& group_map,
                                double tau, double a0, double lambda,
                                int slab_code, bool approx = false,
                                double k_apx = 10.0) {
  int p = w.n_elem;
  arma::vec a_expanded(p);
  for (int j = 0; j < p; ++j) {
    a_expanded(j) = a_group(group_map[j] - 1);
  }
  return get_beta(w, a_expanded, tau, a0, lambda, slab_code, approx, k_apx);
}

// Scalar coefficient: tau_s * H(w_val) * T(a_val - thresh).
inline double calc_scalar_beta(double w_val, double a_val, double thresh,
                               double tau_s, int slab_code,
                               bool approx = false, double k_apx = 10.0) {
  double act, h_w;
  if (slab_code == 1){
    act = (a_val > thresh) ? (a_val - thresh) : 0.0;
    h_w = w_val;
  } else if (slab_code == 2) {
    act = (a_val > thresh) ? (a_val - thresh) : 0.0;
    h_w = (w_val > 0 ? 1.0 : -1.0) * std::exp(0.5 * w_val * w_val);
  } else if (slab_code == 3){
    act = approx ? 1.0 / (1.0 + std::exp(-k_apx * (a_val-thresh))) : (a_val > thresh) ? 1.0 : 0.0;
    h_w = 2.0 * (w_val > 0 ? 1.0 : -1.0) * std::pow(std::expm1(2.0 * w_val * w_val), 0.25);
  } else if (slab_code == 5) {
    act = (a_val > thresh) ? 1.0 : 0.0;
    h_w = w_val;
  } else {
    act = (a_val > thresh) ? 1.0 : 0.0;
    h_w = 2.0 * (w_val > 0 ? 1.0 : -1.0) * std::sqrt(std::abs(w_val)) * std::exp(0.5 * w_val * w_val);
  }
  return tau_s * h_w * act;
};

inline double log_lik_resid(const arma::vec& resid, const arma::vec& Y, double sd_y) {
  double n = resid.n_elem;
  double rss = sum(square(resid));
  return -0.5 * n * log(2 * M_PI) - n * log(sd_y) - 0.5 * rss / (sd_y * sd_y);
}

inline double log_lik_general(const arma::vec& resid, const arma::vec& Y, double sd_y, int fam_code, double df = 4.0) {
  double ll = 0.0;
  int n = resid.n_elem;
  const double* r_ptr = resid.memptr();
  const double* y_ptr = Y.memptr();

  if (fam_code == 1) { // --- Gaussian ---
    return log_lik_resid(resid, Y, sd_y);

  } else if (fam_code == 2) { // --- Bernoulli Logistic (Y = 0 or 1) ---
    for(int i = 0; i < n; ++i) {
      double eta = y_ptr[i] - r_ptr[i];
      double zi = (1.0 - 2.0 * y_ptr[i]) * eta;
      ll -= std::max(zi, 0.0) + std::log1p(std::exp(-std::abs(zi)));
    }

  } else if (fam_code == 3) { // --- Student-t (sd_y is the scale) ---
    double inv_sd = 1.0 / sd_y;
    double log_sd = std::log(sd_y);
    for(int i = 0; i < n; ++i) {
      double zi = r_ptr[i] * inv_sd;
      ll += R::dt(zi, df, 1) - log_sd;
    }

  } else if (fam_code == 4) { // --- Poisson (log link) ---
    for(int i = 0; i < n; ++i) {
      double eta = y_ptr[i] - r_ptr[i];
      ll += y_ptr[i] * eta - std::exp(eta) - std::lgamma(y_ptr[i] + 1.0);
    }

  } else if (fam_code == 5) { // --- Negative Binomial (log link, sd_y is the shape) ---
    for(int i = 0; i < n; ++i) {
      double eta = y_ptr[i] - r_ptr[i];
      ll += R::dnbinom_mu(y_ptr[i], sd_y, std::exp(eta), 1);
    }

  } else if (fam_code == 6) { // --- Gamma (log link, sd_y is the shape) ---
    for(int i = 0; i < n; ++i) {
      double eta = y_ptr[i] - r_ptr[i];
      ll += R::dgamma(y_ptr[i], sd_y, std::exp(eta) / sd_y, 1);
    }

  } else if (fam_code == 7) { // --- Beta (logit link, sd_y is the precision) ---
    for(int i = 0; i < n; ++i) {
      double eta = y_ptr[i] - r_ptr[i];
      double mu = R::plogis(eta, 0.0, 1.0, 1, 0);
      double one_minus_mu = R::plogis(eta, 0.0, 1.0, 0, 0);
      ll += R::dbeta(y_ptr[i], mu * sd_y, one_minus_mu * sd_y, 1);
    }

  } else if (fam_code == 8) { // --- Quantile: asymmetric Laplace at level df, sd_y is the scale ---
    // log f = log(df (1 - df)) - log(sd_y) - rho_df(r / sd_y), rho_q(u) = u (q - 1{u < 0})
    double inv_sd = 1.0 / sd_y;
    double c0 = std::log(df * (1.0 - df)) - std::log(sd_y);
    for(int i = 0; i < n; ++i) {
      double zi = r_ptr[i] * inv_sd;
      ll += c0 - zi * (df - (zi < 0.0 ? 1.0 : 0.0));
    }
  }

  return ll;
}

// log_lik_general up to terms that do not depend on the linear predictor.
// Valid only for comparing values at the same sd_y and df (slice tests for
// coefficients, intercepts and slab scales); sd_y updates use log_lik_general.
inline double log_lik_general_kernel(const arma::vec& resid, const arma::vec& Y, double sd_y, int fam_code, double df = 4.0) {
  double ll = 0.0;
  int n = resid.n_elem;
  const double* r_ptr = resid.memptr();
  const double* y_ptr = Y.memptr();

  if (fam_code == 3) { // --- Student-t: drops lgamma terms and -n * log(sd_y) ---
    double inv_sd = 1.0 / sd_y;
    for(int i = 0; i < n; ++i) {
      double zi = r_ptr[i] * inv_sd;
      ll += std::log1p(zi * zi / df);
    }
    return -0.5 * (df + 1.0) * ll;

  } else if (fam_code == 4) { // --- Poisson: drops lgamma(y + 1) ---
    for(int i = 0; i < n; ++i) {
      double eta = y_ptr[i] - r_ptr[i];
      ll += y_ptr[i] * eta - std::exp(eta);
    }
    return ll;

  } else if (fam_code == 5) { // --- Negative binomial: y * eta - (y + size) * log(size + exp(eta)) ---
    double log_size = std::log(sd_y);
    for(int i = 0; i < n; ++i) {
      double eta = y_ptr[i] - r_ptr[i];
      double hi = std::max(eta, log_size);
      double log_size_plus_mu = hi + std::log1p(std::exp(-std::abs(eta - log_size)));
      ll += y_ptr[i] * eta - (y_ptr[i] + sd_y) * log_size_plus_mu;
    }
    return ll;

  } else if (fam_code == 6) { // --- Gamma: -shape * (eta + y * exp(-eta)) ---
    for(int i = 0; i < n; ++i) {
      double eta = y_ptr[i] - r_ptr[i];
      ll += eta + y_ptr[i] * std::exp(-eta);
    }
    return -sd_y * ll;

  } else if (fam_code == 7) { // --- Beta: drops lgamma(precision) and -log(y) - log(1 - y) ---
    for(int i = 0; i < n; ++i) {
      double eta = y_ptr[i] - r_ptr[i];
      double a = R::plogis(eta, 0.0, 1.0, 1, 0) * sd_y;
      double b = R::plogis(eta, 0.0, 1.0, 0, 0) * sd_y;
      ll += a * std::log(y_ptr[i]) + b * std::log1p(-y_ptr[i]) - std::lgamma(a) - std::lgamma(b);
    }
    return ll;

  } else if (fam_code == 8) { // --- Quantile: -sum rho_df(r) / sd_y, drops n * (log(df (1 - df)) - log(sd_y)) ---
    for(int i = 0; i < n; ++i) {
      ll += r_ptr[i] * (df - (r_ptr[i] < 0.0 ? 1.0 : 0.0));
    }
    return -ll / sd_y;
  }

  return log_lik_general(resid, Y, sd_y, fam_code, df); // Gaussian and logistic are already cheap.
}

inline double log_lik_aft(const arma::vec& resid, const arma::vec& Y, const arma::vec& C, double sd_y, int fam_code) {
  double ll = 0.0;
  double inv_sd = 1.0 / sd_y;
  double log_sd = std::log(sd_y);
  int n = resid.n_elem;
  const double* r_ptr = resid.memptr();
  const double* c_ptr = C.memptr();

  if (fam_code == 1) { // --- Weibull ---
    for(int i = 0; i < n; i++) {
      double zi = r_ptr[i] * inv_sd;
      double ci = c_ptr[i];
      ll += ci * zi - std::exp(zi) - ci * log_sd;
    }

  } else if (fam_code == 2) { // --- Log-Logistic ---
    for(int i = 0; i < n; ++i) {
      double zi = r_ptr[i] * inv_sd;
      double ci = c_ptr[i];
      ll += ci * (zi - log_sd) - (1.0 + ci) * std::log1p(std::exp(zi));
    }

  } else if (fam_code == 3) { // --- Log-Normal (Gaussian Errors) ---
    for(int i = 0; i < n; ++i) {
      double zi = r_ptr[i] * inv_sd;
      if(c_ptr[i] == 1.0) {
        ll += -(M_LN_SQRT_2PI + 0.5 * zi * zi) - log_sd; // R::dnorm(zi, 0, 1, log = TRUE), inlined
      } else {
        ll += R::pnorm(-zi, 0.0, 1.0, 1, 1);
      }
    }
  }

  return ll;
}

// Non-owning views of the double matrices / vectors in an R list, so per-call
// setup does not copy the source data. The list must outlive the views.
inline std::vector<arma::mat> mat_views(const Rcpp::List& x_list) {
  std::vector<arma::mat> out;
  out.reserve(x_list.size());
  for (int s = 0; s < x_list.size(); ++s) {
    SEXP x = x_list[s];
    if (TYPEOF(x) != REALSXP || !Rf_isMatrix(x)) Rcpp::stop("Source design matrices must be double matrices.");
    out.emplace_back(REAL(x), Rf_nrows(x), Rf_ncols(x), false, true);
  }
  return out;
}

inline std::vector<arma::vec> vec_views(const Rcpp::List& x_list) {
  std::vector<arma::vec> out;
  out.reserve(x_list.size());
  for (int s = 0; s < x_list.size(); ++s) {
    SEXP x = x_list[s];
    if (TYPEOF(x) != REALSXP) Rcpp::stop("Source responses and indicators must be double vectors.");
    out.emplace_back(REAL(x), Rf_xlength(x), false, true);
  }
  return out;
}

inline arma::vec calc_bias_vec(const arma::vec& bs_col, double tau_s, int p,
                               double lambda, int slab_code,
                               bool approx = false, double k_apx = 10.0) {
  arma::vec w = bs_col.subvec(0, p-1);
  arma::vec a = bs_col.subvec(p, 2*p-1);
  double a0 = bs_col(2*p);
  return get_beta(w, a, tau_s, a0, lambda, slab_code, approx, k_apx);
}

inline arma::vec calc_bias_vec_group(const arma::vec& bs_col, double tau_s,
                                     const Rcpp::IntegerVector& group_map,
                                     double lambda, int slab_code,
                                     bool approx = false,
                                     double k_apx = 10.0) {
  int p = group_map.size();
  int G = Rcpp::max(group_map);
  arma::vec w = bs_col.subvec(0, p - 1);
  arma::vec a = bs_col.subvec(p, p + G - 1);
  double a0 = bs_col(p + G);
  return get_beta_group(w, a, group_map, tau_s, a0, lambda, slab_code, approx, k_apx);
}

} // namespace sstl
