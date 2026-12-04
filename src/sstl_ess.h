#pragma once
// ESS-within-Gibbs updates of the chain state, in place; the chains in SSTL_fit.cpp call them once
// per iteration. Every update takes the study log likelihoods as functions of the residual:
// ll_T(r) for the target and ll_S(s, r) for source s (the AFT or general kernel, see SSTL_fit.cpp),
// or ll(r) for a single study.
#include "sstl_helpers.h"

namespace sstl {

// Target-only latent blocks: (w_j, a_j) blocks, then a0, each an ESS update under N(0, 1) priors.
template <class LL>
void update_blocks(arma::vec& b_c, arma::vec& resid, const arma::mat& X, const std::vector<arma::uvec>& id,
                   double lambda, double tau, int S_max, int slab_code, LL& ll, arma::vec& N_s) {
  using namespace arma;
  int p = X.n_cols;
  int K = id.size();

  // Current slope effects; the threshold only changes in the final (a0) block
  double threshold = threshold_from_a0(b_c(2*p), lambda);
  vec beta = get_beta(b_c.subvec(0, p-1), b_c.subvec(p, 2*p-1), tau, b_c(2*p), lambda, slab_code);
  double current_ll = ll(resid);

  N_s.zeros(K);
  vec resid_prop;

  for(int k = 0; k < K; k++) {
    const uvec& idx = id[k];
    bool is_a0 = (k == K - 1);

    vec f_curr = b_c.elem(idx);
    vec nu(idx.n_elem);
    for(uword j=0; j<idx.n_elem; j++) nu(j) = R::rnorm(0, 1);

    double u_uni = R::runif(0, 1);
    double log_y_threshold = current_ll + log(u_uni);

    double theta = R::runif(0, 2 * M_PI);
    double theta_min = theta - 2 * M_PI;
    double theta_max = theta;

    int n_s = 0;

    // Standard blocks hold w (first half) and a (second half) for columns start..start+half-1
    int half = idx.n_elem / 2;
    uword start = is_a0 ? 0 : idx(0);
    vec beta_prop, delta_beta, tau_h;
    uvec nz;
    if (is_a0) tau_h = tau * slab_weight_vec(b_c.subvec(0, p-1), slab_code);

    while(n_s < S_max) {
      n_s++;
      vec f_prop = f_curr * cos(theta) + nu * sin(theta);

      // Coefficient change implied by the proposal (only the block's columns, or all for a0)
      bool changed = false;
      if (!is_a0) {
        beta_prop.set_size(half);
        delta_beta.set_size(half);
        for (int j = 0; j < half; j++) {
          beta_prop(j) = calc_scalar_beta(f_prop(j), f_prop(half + j), threshold, tau, slab_code);
          delta_beta(j) = beta_prop(j) - beta(start + j);
          if (delta_beta(j) != 0.0) changed = true;
        }
      } else {
        double threshold_prop = threshold_from_a0(f_prop(0), lambda);
        const double* a_ptr = b_c.memptr() + p;
        beta_prop.set_size(p);
        for (int j = 0; j < p; j++) {
          beta_prop(j) = tau_h(j) * activation_scalar(a_ptr[j], threshold_prop, slab_code);
        }
        delta_beta = beta_prop - beta;
        nz = find(delta_beta != 0.0);
        changed = nz.n_elem > 0;
      }

      // An unchanged beta leaves the likelihood unchanged, so ESS accepts without evaluating it.
      double ll_prop = current_ll;
      if (changed) {
        resid_prop = resid;
        if (is_a0) resid_prop -= X.cols(nz) * delta_beta.elem(nz);
        else       resid_prop -= X.cols(start, start + half - 1) * delta_beta;
        ll_prop = ll(resid_prop);
      }

      if (!changed || ll_prop > log_y_threshold) {
        b_c.elem(idx) = f_prop;
        if (changed) {
          if (is_a0) {
            beta = beta_prop;
            threshold = threshold_from_a0(f_prop(0), lambda);
          } else {
            beta.subvec(start, start + half - 1) = beta_prop;
          }
          resid.swap(resid_prop);
          current_ll = ll_prop;
        }
        break;
      } else {
        if(theta < 0) theta_min = theta;
        else theta_max = theta;
        theta = R::runif(theta_min, theta_max);
      }
    }
    N_s(k) = n_s;
  }
}

// Transfer target latent blocks; beta_T enters the target's and every source's likelihood.
template <class LLT, class LLS>
void update_target(arma::vec& bt_c, arma::vec& resid_T, std::vector<arma::vec>& resid_S,
                   const arma::mat& X_T, const std::vector<arma::mat>& X_s_cpp, const std::vector<arma::uvec>& id,
                   double lambda_T, double tau, int S_max, int slab_code, LLT& ll_T, LLS& ll_S, arma::vec& N_t) {
  using namespace arma;
  int p = X_T.n_cols;
  int S = X_s_cpp.size();
  int K = id.size();

  std::vector<arma::vec> resid_S_prop(S);

  // Current Beta_T; the threshold only changes in the final (a0) block
  double a0_T = bt_c(2*p);
  double threshold = threshold_from_a0(a0_T, lambda_T);
  vec beta_T = get_beta(bt_c.subvec(0, p-1), bt_c.subvec(p, 2*p-1), tau, a0_T, lambda_T, slab_code);

  double ll_T_curr = ll_T(resid_T);
  double ll_S_total = 0;
  for (int s = 0; s < S; s++) {
    ll_S_total += ll_S(s, resid_S[s]);
  }

  double current_ll_global = ll_T_curr + ll_S_total;
  N_t.zeros(K);
  vec resid_T_prop;

  for (int k = 0; k < K; k++) {
    const uvec& idx = id[k];
    bool is_a0 = (k == K - 1);

    vec f_curr = bt_c.elem(idx);
    vec nu(idx.n_elem);
    for (uword j = 0; j < idx.n_elem; j++) nu(j) = R::rnorm(0, 1);

    double u_uni = R::runif(0, 1);
    double log_y_threshold = current_ll_global + log(u_uni);

    double theta = R::runif(0, 2 * M_PI);
    double theta_min = theta - 2 * M_PI;
    double theta_max = theta;

    int n_s = 0;

    // Standard blocks hold w (first half) and a (second half) for columns start..start+half-1
    int half = idx.n_elem / 2;
    uword start = is_a0 ? 0 : idx(0);
    vec beta_prop, delta_beta, tau_h;
    uvec nz;
    if (is_a0) tau_h = tau * slab_weight_vec(bt_c.subvec(0, p-1), slab_code);

    while (n_s < S_max) {
      n_s++;
      vec f_prop = f_curr * cos(theta) + nu * sin(theta);

      // Coefficient change implied by the proposal (only the block's columns, or all for a0)
      bool changed = false;
      if (!is_a0) {
        beta_prop.set_size(half);
        delta_beta.set_size(half);
        for (int j = 0; j < half; j++) {
          beta_prop(j) = calc_scalar_beta(f_prop(j), f_prop(half + j), threshold, tau, slab_code);
          delta_beta(j) = beta_prop(j) - beta_T(start + j);
          if (delta_beta(j) != 0.0) changed = true;
        }
      } else {
        double threshold_prop = threshold_from_a0(f_prop(0), lambda_T);
        const double* a_ptr = bt_c.memptr() + p;
        beta_prop.set_size(p);
        for (int j = 0; j < p; j++) {
          beta_prop(j) = tau_h(j) * activation_scalar(a_ptr[j], threshold_prop, slab_code);
        }
        delta_beta = beta_prop - beta_T;
        nz = find(delta_beta != 0.0);
        changed = nz.n_elem > 0;
      }

      // An unchanged beta leaves every likelihood unchanged, so ESS accepts without evaluating it.
      double prop_ll_global = current_ll_global;
      if (changed) {
        if (is_a0) resid_T_prop = resid_T - X_T.cols(nz) * delta_beta.elem(nz);
        else       resid_T_prop = resid_T - X_T.cols(start, start + half - 1) * delta_beta;
        double ll_T_prop = ll_T(resid_T_prop);

        double ll_S_prop_total = 0;
        for (int s = 0; s < S; s++) {
          if (is_a0) resid_S_prop[s] = resid_S[s] - X_s_cpp[s].cols(nz) * delta_beta.elem(nz);
          else       resid_S_prop[s] = resid_S[s] - X_s_cpp[s].cols(start, start + half - 1) * delta_beta;
          ll_S_prop_total += ll_S(s, resid_S_prop[s]);
        }
        prop_ll_global = ll_T_prop + ll_S_prop_total;
      }

      if (!changed || prop_ll_global > log_y_threshold) {
        bt_c.elem(idx) = f_prop;
        if (changed) {
          if (is_a0) {
            beta_T = beta_prop;
            threshold = threshold_from_a0(f_prop(0), lambda_T);
          } else {
            beta_T.subvec(start, start + half - 1) = beta_prop;
          }
          resid_T.swap(resid_T_prop);
          for (int s = 0; s < S; s++) resid_S[s].swap(resid_S_prop[s]);
          current_ll_global = prop_ll_global;
        }
        break;
      } else {
        if(theta < 0) theta_min = theta;
        else theta_max = theta;
        theta = R::runif(theta_min, theta_max);
      }
    }
    N_t(k) = n_s;
  }
}

// Source biases: sources are conditionally independent given the target, so each source's latent
// coordinates are updated in turn by one-dimensional ESS steps on that source's likelihood. With
// direct_inactive, a weight whose gate is inactive leaves the likelihood unchanged and is drawn from
// its N(0, 1) conditional instead.
template <class LLS>
void update_sources(arma::mat& bs_c, std::vector<arma::vec>& resid_S, const std::vector<arma::mat>& X_s_cpp,
                    const arma::vec& lambda_S, const arma::vec& tau_S, int S_max, int slab_code, bool direct_inactive,
                    LLS& ll_S, arma::vec& N_s) {
  using namespace arma;
  int p = (bs_c.n_rows - 1) / 2;
  int S = bs_c.n_cols;
  int n_params = bs_c.n_rows; // 2p + 1

  N_s.zeros(n_params); // slice iterations per row, summed over sources
  vec resid_prop;

  for (int s = 0; s < S; s++) {
    vec& resid = resid_S[s];
    const mat& X = X_s_cpp[s];
    double tau_s = tau_S(s);
    double lambda_s = lambda_S(s);
    double ll_curr = ll_S(s, resid);
    // a0 is the last row, so the threshold is fixed while w and a are updated
    double threshold = threshold_from_a0(bs_c(2*p, s), lambda_s);

    for (int j = 0; j < n_params; j++) {
      bool is_a0 = (j == 2*p);
      int k = j % p;
      if (direct_inactive && j < p && !(bs_c(k + p, s) > threshold)) {
        bs_c(j, s) = R::rnorm(0, 1);
        N_s(j) += 1;
        continue;
      }

      double f_curr = bs_c(j, s);
      double nu = R::rnorm(0, 1);
      double log_y_threshold = ll_curr + log(R::runif(0, 1));
      double theta = R::runif(0, 2 * M_PI);
      double theta_min = theta - 2 * M_PI;
      double theta_max = theta;
      int n_s = 0;

      double beta_old = 0.0;
      vec w_s, a_s, bias_old, bias_prop, delta, tau_h;
      uvec nz;
      if (is_a0) {
        w_s = bs_c.col(s).subvec(0, p-1);
        a_s = bs_c.col(s).subvec(p, 2*p-1);
        bias_old = get_beta(w_s, a_s, tau_s, f_curr, lambda_s, slab_code);
        tau_h = tau_s * slab_weight_vec(w_s, slab_code);
        bias_prop.set_size(p);
      } else {
        beta_old = calc_scalar_beta(bs_c(k, s), bs_c(k+p, s), threshold, tau_s, slab_code);
      }

      while (n_s < S_max) {
        n_s++;
        double f_prop = f_curr * cos(theta) + nu * sin(theta);

        bool changed;
        if (is_a0) {
          double threshold_prop = threshold_from_a0(f_prop, lambda_s);
          for (int i = 0; i < p; i++) bias_prop(i) = tau_h(i) * activation_scalar(a_s(i), threshold_prop, slab_code);
          delta = bias_prop - bias_old;
          nz = find(delta != 0.0);
          changed = nz.n_elem > 0;
          if (changed) resid_prop = resid - X.cols(nz) * delta.elem(nz);
        } else {
          double beta_new = (j < p)
            ? calc_scalar_beta(f_prop, bs_c(k+p, s), threshold, tau_s, slab_code)
            : calc_scalar_beta(bs_c(k, s), f_prop, threshold, tau_s, slab_code);
          double d_val = beta_new - beta_old;
          changed = (d_val != 0.0);
          if (changed) resid_prop = resid - X.col(k) * d_val;
        }

        // An unchanged bias leaves the likelihood unchanged, so ESS accepts without evaluating it.
        double ll_prop = changed ? ll_S(s, resid_prop) : ll_curr;
        if (!changed || ll_prop > log_y_threshold) {
          bs_c(j, s) = f_prop;
          if (changed) {
            resid.swap(resid_prop);
            ll_curr = ll_prop;
          }
          break;
        } else {
          if(theta < 0) theta_min = theta;
          else theta_max = theta;
          theta = R::runif(theta_min, theta_max);
        }
      }
      N_s(j) += n_s;
    }
  }
}

// Target slab-scale shadow xi (tau = |xi|, prior N(0, sd_0^2)): ESS with at most 20 proposals
// before keeping the current value. Every coefficient is tau times its unit-scale value, so each
// residual is evaluated as Y_adj - tau' z from the unit-scale prediction z (Y_adj: the response less
// the intercept and, in sources, the bias) rather than as Y_adj - (Y_adj - r) tau' / tau from the
// cached residual r, which would amplify any rounding in r by tau' / tau.
template <class Chain, class LLT, class LLS>
double update_target_scale(Chain& ch, double sd_0, LLT& ll_T, LLS& ll_S) {
  int S = ch.S();
  arma::vec c1 = ch.coef(ch.bt, ch.lambda_T, 1.0);
  arma::uvec nz = arma::find(c1 != 0.0);
  arma::vec cz = c1.elem(nz);
  arma::vec zT = ch.X_T.cols(nz) * cz, YT = ch.Y_T - ch.b0_T;
  std::vector<arma::vec> zS(S), YS(S);
  for (int s = 0; s < S; ++s) {
    zS[s] = ch.X_s[s].cols(nz) * cz;
    arma::vec cs = ch.coef(ch.bs.col(s), ch.lambda_s(s), std::abs(ch.xi_s(s)));
    arma::uvec nzs = arma::find(cs != 0.0);
    YS[s] = ch.Y_s[s] - ch.b0_s(s) - ch.X_s[s].cols(nzs) * cs.elem(nzs);
  }
  double xi = ch.xi;
  ch.resid_T = YT - std::abs(xi) * zT;
  double ll = ll_T(ch.resid_T);
  for (int s = 0; s < S; ++s) {
    ch.resid_S[s] = YS[s] - std::abs(xi) * zS[s];
    ll += ll_S(s, ch.resid_S[s]);
  }
  double nu = R::rnorm(0.0, sd_0);
  double log_y = ll + std::log(R::runif(0.0, 1.0));
  double theta = R::runif(0.0, 2.0 * M_PI), theta_min = theta - 2.0 * M_PI, theta_max = theta;
  arma::vec rT;
  std::vector<arma::vec> rS(S);
  for (int iter = 0; iter < 20; ++iter) {
    double xi_prop = xi * std::cos(theta) + nu * std::sin(theta), tau_prop = std::abs(xi_prop);
    rT = YT - tau_prop * zT;
    double ll_prop = ll_T(rT);
    for (int s = 0; s < S; ++s) {
      rS[s] = YS[s] - tau_prop * zS[s];
      ll_prop += ll_S(s, rS[s]);
    }
    if (ll_prop > log_y) {
      ch.resid_T.swap(rT);
      for (int s = 0; s < S; ++s) ch.resid_S[s].swap(rS[s]);
      return xi_prop;
    }
    if (theta < 0) theta_min = theta;
    else theta_max = theta;
    theta = R::runif(theta_min, theta_max);
  }
  return xi;
}

// Joint ESS update of the source slab-scale shadows xi_s (prior N(0, sd_0^2) each), at most 21
// proposals, with residuals from the unit-scale bias predictions as in update_target_scale.
template <class Chain, class LLS>
arma::vec update_source_scales(Chain& ch, double sd_0, LLS& ll_S) {
  int S = ch.S();
  std::vector<arma::vec> zS(S), YS(S);
  arma::vec xi = ch.xi_s;
  double ll = 0.0;
  arma::uvec nzT = arma::find(ch.beta_T != 0.0);
  arma::vec bT = ch.beta_T.elem(nzT);
  for (int s = 0; s < S; ++s) {
    arma::vec c1 = ch.coef(ch.bs.col(s), ch.lambda_s(s), 1.0);
    arma::uvec nz = arma::find(c1 != 0.0);
    zS[s] = ch.X_s[s].cols(nz) * c1.elem(nz);
    YS[s] = ch.Y_s[s] - ch.b0_s(s) - ch.X_s[s].cols(nzT) * bT;
    ch.resid_S[s] = YS[s] - std::abs(xi(s)) * zS[s];
    ll += ll_S(s, ch.resid_S[s]);
  }
  arma::vec nu(S);
  for (int s = 0; s < S; ++s) nu(s) = R::rnorm(0.0, sd_0);
  double log_y = ll + std::log(R::runif(0.0, 1.0));
  double theta = R::runif(0.0, 2.0 * M_PI), theta_min = theta - 2.0 * M_PI, theta_max = theta;
  std::vector<arma::vec> rS(S);
  for (int iter = 0; iter <= 20; ++iter) {
    arma::vec xi_prop = xi * std::cos(theta) + nu * std::sin(theta);
    double ll_prop = 0.0;
    for (int s = 0; s < S; ++s) {
      rS[s] = YS[s] - std::abs(xi_prop(s)) * zS[s];
      ll_prop += ll_S(s, rS[s]);
    }
    if (ll_prop > log_y) {
      for (int s = 0; s < S; ++s) ch.resid_S[s].swap(rS[s]);
      return xi_prop;
    }
    if (theta < 0) theta_min = theta;
    else theta_max = theta;
    theta = R::runif(theta_min, theta_max);
  }
  return xi;
}

// Target-only slab-scale shadow xi (prior N(0, sd_0^2), at most 20 proposals before keeping the
// current value), with residuals from the unit-scale prediction as in update_target_scale.
template <class Chain, class LL>
double update_to_scale(Chain& ch, double sd_0, LL& ll) {
  int p = ch.p();
  arma::vec c1 = get_beta(ch.b.subvec(0, p - 1), ch.b.subvec(p, 2 * p - 1), 1.0, ch.b(2 * p), ch.lambda, ch.slab);
  arma::uvec nz = arma::find(c1 != 0.0);
  arma::vec z = ch.X.cols(nz) * c1.elem(nz), Yb = ch.Y - ch.b0;
  double xi = ch.xi;
  ch.resid = Yb - ch.tau() * z;
  double nu = R::rnorm(0.0, sd_0);
  double log_y = ll(ch.resid) + std::log(R::runif(0.0, 1.0));
  double theta = R::runif(0.0, 2.0 * M_PI), theta_min = theta - 2.0 * M_PI, theta_max = theta;
  arma::vec r;
  for (int iter = 0; iter < 20; ++iter) {
    double xi_prop = xi * std::cos(theta) + nu * std::sin(theta);
    r = Yb - std::abs(xi_prop) * z;
    if (ll(r) > log_y) {
      ch.resid.swap(r);
      return xi_prop;
    }
    if (theta < 0) theta_min = theta;
    else theta_max = theta;
    theta = R::runif(theta_min, theta_max);
  }
  return xi;
}

// One study's intercept under its N(0, sd_prior^2) prior, at most 20 proposals; the residual shifts
// by the change in the intercept.
template <class LL>
double update_intercept(double b0_curr, arma::vec& resid, double sd_prior, LL ll) {
  using namespace arma;
  double nu = R::rnorm(0, sd_prior);
  double current_ll = ll(resid);

  double u = R::runif(0, 1);
  double log_y_thresh = current_ll + log(u);

  double theta = R::runif(0, 2 * M_PI);
  double theta_min = theta - 2 * M_PI;
  double theta_max = theta;

  double b0_prop = b0_curr;
  vec resid_prop(resid.n_elem);

  int iter = 0;
  while(true) {
    b0_prop = b0_curr * cos(theta) + nu * sin(theta);
    resid_prop = resid - (b0_prop - b0_curr);
    double prop_ll = ll(resid_prop);

    if(prop_ll > log_y_thresh) {
      resid.swap(resid_prop);
      break;
    } else {
      iter++;
      if (iter >= 20) {
        b0_prop = b0_curr; // keep the current value
        break;
      }
      if(theta < 0) theta_min = theta;
      else theta_max = theta;
      theta = R::runif(theta_min, theta_max);
    }
  }

  return b0_prop;
}

// Log-scale random-walk Metropolis-Hastings update of an outcome scale, shape or precision under the
// historical priors: p(sigma) proportional to 1 / sigma (the log-scale Jacobian cancels it), an
// inverse-gamma(0.4, 0.3) prior for the negative-binomial shape (prior_code 5) and Gamma(0.01, 0.01)
// priors for the gamma shape and beta precision (6, 7). ll(sigma) is the full log likelihood.
template <class LL>
double update_sigma_mh(double current_sigma, double step_size, int prior_code, LL ll) {
  double log_sigma_curr = log(current_sigma);
  double log_sigma_prop = R::rnorm(log_sigma_curr, step_size);
  double sigma_prop     = exp(log_sigma_prop);

  double ll_curr = ll(current_sigma);
  double ll_prop = ll(sigma_prop);

  double log_prior_ratio = 0.0;
  if (prior_code == 5) {
    log_prior_ratio = -0.4 * (log_sigma_prop - log_sigma_curr) - 0.3 * (1.0 / sigma_prop - 1.0 / current_sigma);
  } else if (prior_code == 6 || prior_code == 7) {
    log_prior_ratio = 0.01 * (log_sigma_prop - log_sigma_curr) - 0.01 * (sigma_prop - current_sigma);
  }

  if (log(R::runif(0, 1)) < (ll_prop - ll_curr + log_prior_ratio)) {
    return sigma_prop;
  } else {
    return current_sigma;
  }
}

// Grouped target: per group, the gate and then each weight; the global threshold last.
template <class LLT, class LLS>
void update_target_group(arma::vec& bt_c, arma::vec& resid_T, std::vector<arma::vec>& resid_S,
                         const arma::mat& X_T, const std::vector<arma::mat>& X_s_cpp,
                         const std::vector<arma::uvec>& group_cols, const Rcpp::IntegerVector& group_map,
                         double lambda_T, double tau, int S_max, int slab_code, LLT& ll_T, LLS& ll_S, arma::vec& N_t) {
  using namespace arma;
  int p = X_T.n_cols;
  int S = X_s_cpp.size();
  int G = group_cols.size();

  vec w_T = bt_c.subvec(0, p - 1);
  vec a_T = bt_c.subvec(p, p + G - 1);
  double a0_T = bt_c(p + G);
  double threshold_T = threshold_from_a0(a0_T, lambda_T);
  vec beta_T = get_beta_group(w_T, a_T, group_map, tau, a0_T, lambda_T, slab_code);

  double current_ll_global = ll_T(resid_T);
  for (int s = 0; s < S; ++s) {
    current_ll_global += ll_S(s, resid_S[s]);
  }

  N_t.zeros(p + G + 1);
  vec resid_T_prop;
  std::vector<vec> resid_S_prop(S);

  for (int g = 0; g < G; ++g) {
    const uvec& affected_cols = group_cols[g];
    int idx_a = p + g;

    // Group gate update first.
    double f_curr = bt_c(idx_a);
    double nu = R::rnorm(0.0, 1.0);
    double log_y_threshold = current_ll_global + std::log(R::runif(0.0, 1.0));
    double theta = R::runif(0.0, 2.0 * M_PI);
    double theta_min = theta - 2.0 * M_PI;
    double theta_max = theta;
    int n_s = 0;

    double act_old = activation_scalar(f_curr, threshold_T, slab_code);
    vec h_group = slab_weight_vec(w_T.elem(affected_cols), slab_code);

    while (n_s < S_max) {
      ++n_s;
      double f_prop = f_curr * std::cos(theta) + nu * std::sin(theta);
      double act_new = activation_scalar(f_prop, threshold_T, slab_code);
      if (act_new == act_old) { // group stays inactive (or unchanged): ESS accepts
        bt_c(idx_a) = f_prop;
        a_T(g) = f_prop;
        break;
      }
      vec delta_beta = tau * h_group * (act_new - act_old);

      resid_T_prop = resid_T - X_T.cols(affected_cols) * delta_beta;
      double ll_T_prop = ll_T(resid_T_prop);

      double ll_S_prop_total = 0.0;
      for (int s = 0; s < S; ++s) {
        resid_S_prop[s] = resid_S[s] - X_s_cpp[s].cols(affected_cols) * delta_beta;
        ll_S_prop_total += ll_S(s, resid_S_prop[s]);
      }

      double prop_ll_global = ll_T_prop + ll_S_prop_total;
      if (prop_ll_global > log_y_threshold) {
        bt_c(idx_a) = f_prop;
        a_T(g) = f_prop;
        beta_T.elem(affected_cols) += delta_beta;
        resid_T.swap(resid_T_prop);
        for (int s = 0; s < S; ++s) resid_S[s].swap(resid_S_prop[s]);
        current_ll_global = prop_ll_global;
        break;
      }

      if (theta < 0.0) theta_min = theta;
      else theta_max = theta;
      theta = R::runif(theta_min, theta_max);
    }
    N_t(idx_a) = n_s;

    // Then update the group-specific weights one by one.
    for (uword pos = 0; pos < affected_cols.n_elem; ++pos) {
      uword j = affected_cols(pos);

      double w_curr = bt_c(j);
      double nu_w = R::rnorm(0.0, 1.0);
      double log_y_threshold_w = current_ll_global + std::log(R::runif(0.0, 1.0));
      double theta_w = R::runif(0.0, 2.0 * M_PI);
      double theta_min_w = theta_w - 2.0 * M_PI;
      double theta_max_w = theta_w;
      int n_w = 0;
      double beta_old = calc_scalar_beta(w_curr, a_T(g), threshold_T, tau, slab_code);

      while (n_w < S_max) {
        ++n_w;
        double w_prop = w_curr * std::cos(theta_w) + nu_w * std::sin(theta_w);

        double beta_new = calc_scalar_beta(w_prop, a_T(g), threshold_T, tau, slab_code);
        double delta_beta = beta_new - beta_old;
        if (delta_beta == 0.0) { // unchanged likelihood: ESS accepts
          bt_c(j) = w_prop;
          w_T(j) = w_prop;
          beta_T(j) = beta_new;
          break;
        }

        resid_T_prop = resid_T - X_T.col(j) * delta_beta;
        double ll_T_prop = ll_T(resid_T_prop);

        double ll_S_prop_total = 0.0;
        for (int s = 0; s < S; ++s) {
          resid_S_prop[s] = resid_S[s] - X_s_cpp[s].col(j) * delta_beta;
          ll_S_prop_total += ll_S(s, resid_S_prop[s]);
        }

        double prop_ll_global = ll_T_prop + ll_S_prop_total;
        if (prop_ll_global > log_y_threshold_w) {
          bt_c(j) = w_prop;
          w_T(j) = w_prop;
          beta_T(j) = beta_new;
          resid_T.swap(resid_T_prop);
          for (int s = 0; s < S; ++s) resid_S[s].swap(resid_S_prop[s]);
          current_ll_global = prop_ll_global;
          break;
        }

        if (theta_w < 0.0) theta_min_w = theta_w;
        else theta_max_w = theta_w;
        theta_w = R::runif(theta_min_w, theta_max_w);
      }
      N_t(j) = n_w;
    }
  }

  // Global threshold update last.
  int idx_a0 = p + G;
  double f_curr = bt_c(idx_a0);
  double nu = R::rnorm(0.0, 1.0);
  double log_y_threshold = current_ll_global + std::log(R::runif(0.0, 1.0));
  double theta = R::runif(0.0, 2.0 * M_PI);
  double theta_min = theta - 2.0 * M_PI;
  double theta_max = theta;
  int n_s = 0;
  vec tau_h = tau * slab_weight_vec(w_T, slab_code);
  vec beta_T_prop(p);

  while (n_s < S_max) {
    ++n_s;
    double f_prop = f_curr * std::cos(theta) + nu * std::sin(theta);
    double threshold_prop = threshold_from_a0(f_prop, lambda_T);
    for (int j = 0; j < p; ++j) {
      beta_T_prop(j) = tau_h(j) * activation_scalar(a_T(group_map[j] - 1), threshold_prop, slab_code);
    }
    vec delta_beta = beta_T_prop - beta_T;
    uvec nz = find(delta_beta != 0.0);
    if (nz.n_elem == 0) { // unchanged likelihood: ESS accepts
      bt_c(idx_a0) = f_prop;
      a0_T = f_prop;
      threshold_T = threshold_from_a0(a0_T, lambda_T);
      beta_T = beta_T_prop;
      break;
    }

    resid_T_prop = resid_T - X_T.cols(nz) * delta_beta.elem(nz);
    double ll_T_prop = ll_T(resid_T_prop);

    double ll_S_prop_total = 0.0;
    for (int s = 0; s < S; ++s) {
      resid_S_prop[s] = resid_S[s] - X_s_cpp[s].cols(nz) * delta_beta.elem(nz);
      ll_S_prop_total += ll_S(s, resid_S_prop[s]);
    }

    double prop_ll_global = ll_T_prop + ll_S_prop_total;
    if (prop_ll_global > log_y_threshold) {
      bt_c(idx_a0) = f_prop;
      a0_T = f_prop;
      threshold_T = threshold_from_a0(a0_T, lambda_T);
      beta_T = beta_T_prop;
      resid_T.swap(resid_T_prop);
      for (int s = 0; s < S; ++s) resid_S[s].swap(resid_S_prop[s]);
      current_ll_global = prop_ll_global;
      break;
    }

    if (theta < 0.0) theta_min = theta;
    else theta_max = theta;
    theta = R::runif(theta_min, theta_max);
  }
  N_t(idx_a0) = n_s;
}

// Grouped sources, each in turn: per group, the gate and then each weight; the source's threshold last.
template <class LLS>
void update_sources_group(arma::mat& bs_c, std::vector<arma::vec>& resid_S, const std::vector<arma::mat>& X_s_cpp,
                          const std::vector<arma::uvec>& group_cols, const Rcpp::IntegerVector& group_map,
                          const arma::vec& lambda_S, const arma::vec& tau_S, int S_max, int slab_code,
                          LLS& ll_S, arma::vec& N_s) {
  using namespace arma;
  int p = group_map.size();
  int S = bs_c.n_cols;
  int G = group_cols.size();
  int idx_a0 = p + G;

  N_s.zeros(p + G + 1); // slice iterations per row, summed over sources
  vec resid_prop;

  for (int s = 0; s < S; ++s) {
    vec& resid = resid_S[s];
    const mat& X = X_s_cpp[s];
    double tau_s = tau_S(s);
    double ll_curr = ll_S(s, resid);
    // a0 is updated last, so the threshold is fixed for the gates and weights
    double thresh_s = threshold_from_a0(bs_c(idx_a0, s), lambda_S(s));

    for (int g = 0; g < G; ++g) {
      const uvec& affected_cols = group_cols[g];
      int idx_a = p + g;

      // Group gate first.
      double f_curr = bs_c(idx_a, s);
      double nu = R::rnorm(0.0, 1.0);
      double log_y_threshold = ll_curr + std::log(R::runif(0.0, 1.0));
      double theta = R::runif(0.0, 2.0 * M_PI);
      double theta_min = theta - 2.0 * M_PI;
      double theta_max = theta;
      int n_s = 0;

      double act_old = activation_scalar(f_curr, thresh_s, slab_code);
      vec w_group(affected_cols.n_elem);
      for (uword pos = 0; pos < affected_cols.n_elem; ++pos) w_group(pos) = bs_c(affected_cols(pos), s);
      vec h_group = slab_weight_vec(w_group, slab_code);

      while (n_s < S_max) {
        ++n_s;
        double f_prop = f_curr * std::cos(theta) + nu * std::sin(theta);
        double act_new = activation_scalar(f_prop, thresh_s, slab_code);
        if (act_new == act_old) { // unchanged likelihood: ESS accepts
          bs_c(idx_a, s) = f_prop;
          break;
        }
        vec delta_beta = tau_s * h_group * (act_new - act_old);
        resid_prop = resid - X.cols(affected_cols) * delta_beta;
        double ll_prop = ll_S(s, resid_prop);
        if (ll_prop > log_y_threshold) {
          bs_c(idx_a, s) = f_prop;
          resid.swap(resid_prop);
          ll_curr = ll_prop;
          break;
        }
        if (theta < 0.0) theta_min = theta;
        else theta_max = theta;
        theta = R::runif(theta_min, theta_max);
      }
      N_s(idx_a) += n_s;

      // Then the group's feature-level weights.
      double a_val = bs_c(idx_a, s);
      for (uword pos = 0; pos < affected_cols.n_elem; ++pos) {
        uword j = affected_cols(pos);

        double w_curr = bs_c(j, s);
        double nu_w = R::rnorm(0.0, 1.0);
        double log_y_threshold_w = ll_curr + std::log(R::runif(0.0, 1.0));
        double theta_w = R::runif(0.0, 2.0 * M_PI);
        double theta_min_w = theta_w - 2.0 * M_PI;
        double theta_max_w = theta_w;
        int n_w = 0;
        double beta_old = calc_scalar_beta(w_curr, a_val, thresh_s, tau_s, slab_code);

        while (n_w < S_max) {
          ++n_w;
          double w_prop = w_curr * std::cos(theta_w) + nu_w * std::sin(theta_w);
          double beta_new = calc_scalar_beta(w_prop, a_val, thresh_s, tau_s, slab_code);
          double delta_beta = beta_new - beta_old;
          if (delta_beta == 0.0) { // inactive group: ESS accepts
            bs_c(j, s) = w_prop;
            break;
          }
          resid_prop = resid - X.col(j) * delta_beta;
          double ll_prop = ll_S(s, resid_prop);
          if (ll_prop > log_y_threshold_w) {
            bs_c(j, s) = w_prop;
            resid.swap(resid_prop);
            ll_curr = ll_prop;
            break;
          }
          if (theta_w < 0.0) theta_min_w = theta_w;
          else theta_max_w = theta_w;
          theta_w = R::runif(theta_min_w, theta_max_w);
        }
        N_s(j) += n_w;
      }
    }

    // Global threshold for this source last.
    double f_curr = bs_c(idx_a0, s);
    double nu = R::rnorm(0.0, 1.0);
    double log_y_threshold = ll_curr + std::log(R::runif(0.0, 1.0));
    double theta = R::runif(0.0, 2.0 * M_PI);
    double theta_min = theta - 2.0 * M_PI;
    double theta_max = theta;
    int n_s = 0;

    vec bs_col = bs_c.col(s);
    vec bias_old = calc_bias_vec_group(bs_col, tau_s, group_map, lambda_S(s), slab_code);
    vec tau_h = tau_s * slab_weight_vec(bs_col.subvec(0, p - 1), slab_code);
    vec bias_prop(p);

    while (n_s < S_max) {
      ++n_s;
      double f_prop = f_curr * std::cos(theta) + nu * std::sin(theta);
      double thresh_prop = threshold_from_a0(f_prop, lambda_S(s));
      for (int j = 0; j < p; ++j) {
        bias_prop(j) = tau_h(j) * activation_scalar(bs_col(p + group_map[j] - 1), thresh_prop, slab_code);
      }
      vec delta = bias_prop - bias_old;
      uvec nz = find(delta != 0.0);
      if (nz.n_elem == 0) { // unchanged likelihood: ESS accepts
        bs_c(idx_a0, s) = f_prop;
        break;
      }
      resid_prop = resid - X.cols(nz) * delta.elem(nz);
      double ll_prop = ll_S(s, resid_prop);
      if (ll_prop > log_y_threshold) {
        bs_c(idx_a0, s) = f_prop;
        resid.swap(resid_prop);
        ll_curr = ll_prop;
        break;
      }
      if (theta < 0.0) theta_min = theta;
      else theta_max = theta;
      theta = R::runif(theta_min, theta_max);
    }
    N_s(idx_a0) += n_s;
  }
}

} // namespace sstl
