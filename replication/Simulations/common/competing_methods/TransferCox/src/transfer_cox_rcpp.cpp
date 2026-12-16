#include <RcppArmadillo.h>
// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

using namespace Rcpp;

class CoxData {
public:
  int n;
  int p_all;
  int p;
  arma::mat x_all;
  arma::mat x;
  arma::vec time;
  arma::vec status;
  arma::uvec active_idx;
  arma::mat event_sum_all;
  arma::mat event_sum;
  std::vector<double> fail_times;
  std::vector<std::vector<unsigned int> > risk_updates;
  std::vector<std::vector<unsigned int> > event_groups;

  CoxData() {}

  CoxData(const arma::mat& x_in, const arma::vec& time_in, const arma::vec& status_in) {
    x_all = x_in;
    time = time_in;
    status = status_in;
    n = x_all.n_rows;
    p_all = x_all.n_cols;

    if (n == 0 || p_all == 0) {
      Rcpp::stop("Cox data must have at least one row and one feature.");
    }
    if ((int)time.n_elem != n || (int)status.n_elem != n) {
      Rcpp::stop("time and status lengths must match nrow(x).");
    }
    if (!x_all.is_finite() || !time.is_finite() || !status.is_finite()) {
      Rcpp::stop("x, time, and status must be finite.");
    }
    for (int i = 0; i < n; ++i) {
      if (time(i) <= 0.0) {
        Rcpp::stop("Cox survival times must be positive.");
      }
      if (!(status(i) == 0.0 || status(i) == 1.0)) {
        Rcpp::stop("status must be coded as 0/1.");
      }
    }

    prepare();
  }

  void prepare() {
    fail_times.clear();
    for (int i = 0; i < n; ++i) {
      if (status(i) == 1.0) {
        fail_times.push_back(time(i));
      }
    }
    if (fail_times.empty()) {
      Rcpp::stop("Cox data must contain at least one event.");
    }

    std::sort(fail_times.begin(), fail_times.end());
    fail_times.erase(std::unique(fail_times.begin(), fail_times.end()), fail_times.end());

    int m = fail_times.size();
    risk_updates.assign(m, std::vector<unsigned int>());
    event_groups.assign(m, std::vector<unsigned int>());
    event_sum_all.zeros(m, p_all);

    for (int k = 0; k < m; ++k) {
      double t = fail_times[k];
      double t_prev = (k == 0) ? t : fail_times[k - 1];

      for (int i = 0; i < n; ++i) {
        if (k == 0) {
          if (time(i) >= t) {
            risk_updates[k].push_back((unsigned int)i);
          }
        } else {
          if (time(i) < t && time(i) >= t_prev) {
            risk_updates[k].push_back((unsigned int)i);
          }
        }

        if (status(i) == 1.0 && time(i) == t) {
          event_groups[k].push_back((unsigned int)i);
          event_sum_all.row(k) += x_all.row(i);
        }
      }
    }

    arma::vec indicator(p_all, arma::fill::ones);
    update_features(indicator);
  }

  void update_features(const arma::vec& indicator) {
    if ((int)indicator.n_elem != p_all) {
      Rcpp::stop("Feature indicator length does not match ncol(x).");
    }

    active_idx = arma::find(indicator > 0.5);
    p = active_idx.n_elem;

    if (p > 0) {
      x = x_all.cols(active_idx);
      event_sum = event_sum_all.cols(active_idx);
    } else {
      x.set_size(n, 0);
      event_sum.set_size(fail_times.size(), 0);
    }
  }

  double log_likelihood(const arma::vec& beta) const {
    if ((int)beta.n_elem != p) {
      Rcpp::stop("beta length does not match the active feature count.");
    }

    double risk_sum = 0.0;
    for (unsigned int idx : risk_updates[0]) {
      double eta = (p == 0) ? 0.0 : arma::dot(x.row(idx), beta.t());
      risk_sum += std::exp(eta);
    }

    double out = 0.0;
    for (int k = 0; k < (int)fail_times.size(); ++k) {
      if (k > 0) {
        for (unsigned int idx : risk_updates[k]) {
          double eta = (p == 0) ? 0.0 : arma::dot(x.row(idx), beta.t());
          risk_sum -= std::exp(eta);
        }
      }

      if (risk_sum <= 0.0 || !std::isfinite(risk_sum)) {
        Rcpp::stop("Cox risk set sum became non-positive or non-finite.");
      }

      double event_dot = (p == 0) ? 0.0 : arma::as_scalar(event_sum.row(k) * beta);
      out += event_dot - ((double)event_groups[k].size()) * std::log(risk_sum);
    }

    return out / (double)n;
  }

  arma::vec gradient(const arma::vec& beta, double rho2, double weight) const {
    return gradient_for_design(x, event_sum, beta, rho2, weight);
  }

  arma::vec gradient_all_features(const arma::vec& beta, double rho2, double weight) const {
    if ((int)beta.n_elem != p_all) {
      Rcpp::stop("Full beta length does not match ncol(x).");
    }
    return gradient_for_design(x_all, event_sum_all, beta, rho2, weight);
  }

  arma::vec predict_all_features(const arma::vec& beta) const {
    if ((int)beta.n_elem != p_all) {
      Rcpp::stop("Prediction beta length does not match ncol(x).");
    }
    return x_all * beta;
  }

private:
  arma::vec gradient_for_design(const arma::mat& design,
                                const arma::mat& grouped_events,
                                const arma::vec& beta,
                                double rho2,
                                double weight) const {
    int p_current = design.n_cols;
    if ((int)beta.n_elem != p_current) {
      Rcpp::stop("beta length does not match the design matrix.");
    }

    arma::vec grad(p_current, arma::fill::zeros);
    arma::vec risk_x(p_current, arma::fill::zeros);
    double risk_sum = 0.0;

    for (unsigned int idx : risk_updates[0]) {
      double eta = (p_current == 0) ? 0.0 : arma::dot(design.row(idx), beta.t());
      double exp_eta = std::exp(eta);
      risk_sum += exp_eta;
      if (p_current > 0) {
        risk_x += design.row(idx).t() * exp_eta;
      }
    }

    for (int k = 0; k < (int)fail_times.size(); ++k) {
      if (k > 0) {
        for (unsigned int idx : risk_updates[k]) {
          double eta = (p_current == 0) ? 0.0 : arma::dot(design.row(idx), beta.t());
          double exp_eta = std::exp(eta);
          risk_sum -= exp_eta;
          if (p_current > 0) {
            risk_x -= design.row(idx).t() * exp_eta;
          }
        }
      }

      if (risk_sum <= 0.0 || !std::isfinite(risk_sum)) {
        Rcpp::stop("Cox risk set sum became non-positive or non-finite.");
      }

      if (p_current > 0) {
        grad += -grouped_events.row(k).t() +
          (((double)event_groups[k].size()) / risk_sum) * risk_x;
      }
    }

    return grad / (double)n * weight + 2.0 * rho2 * beta;
  }
};

class TransferCoxOptimizer {
public:
  CoxData source;
  CoxData target;
  int p_all;
  int p;
  arma::vec indicator;
  double obj;
  double smooth_obj;
  int featureleft;

  TransferCoxOptimizer(const CoxData& source_in, const CoxData& target_in) {
    source = source_in;
    target = target_in;
    p_all = source.p_all;
    if (target.p_all != p_all) {
      Rcpp::stop("Source and target matrices must have the same number of features.");
    }
    indicator.ones(p_all);
    p = p_all;
    obj = 0.0;
    smooth_obj = 0.0;
    featureleft = p_all;
  }

  double find_lambda_max(double rho2, double target_weight) {
    arma::vec zero(p_all, arma::fill::zeros);
    arma::vec g_source = source.gradient_all_features(zero, rho2, 1.0);
    arma::vec g_target = target.gradient_all_features(zero, rho2, target_weight);

    double lambda_max = 0.0;
    for (int j = 0; j < p_all; ++j) {
      double val = std::sqrt(g_source(j) * g_source(j) + g_target(j) * g_target(j));
      if (val > lambda_max) {
        lambda_max = val;
      }
    }

    return lambda_max;
  }

  arma::mat fit_strong(const arma::vec& beta_source,
                       const arma::vec& beta_target,
                       double rho2,
                       double lambda,
                       double lambda_old,
                       int max_iter,
                       double eps,
                       double target_weight) {
    strong_rule(beta_source, beta_target, rho2, lambda, lambda_old, target_weight);

    arma::vec beta_source_all = beta_source;
    arma::vec beta_target_all = beta_target;
    arma::mat output(p_all, 2, arma::fill::zeros);

    bool done = false;
    while (!done) {
      if (p > 0) {
        arma::vec beta_source_active = beta_source_all.elem(source.active_idx);
        arma::vec beta_target_active = beta_target_all.elem(target.active_idx);
        arma::mat sub_fit = main_loop(beta_source_active, beta_target_active,
                                      rho2, lambda, max_iter, eps, target_weight);

        beta_source_all.zeros();
        beta_target_all.zeros();
        beta_source_all.elem(source.active_idx) = sub_fit.col(0);
        beta_target_all.elem(target.active_idx) = sub_fit.col(1);
      } else {
        beta_source_all.zeros();
        beta_target_all.zeros();
        arma::mat zero_fit(0, 2);
        smooth_obj = smooth_value(zero_fit, rho2, target_weight);
        obj = smooth_obj;
      }

      done = strong_rule_check(beta_source_all, beta_target_all, rho2, lambda, target_weight);
    }

    output.col(0) = beta_source_all;
    output.col(1) = beta_target_all;
    featureleft = p;

    return output;
  }

private:
  arma::mat project_rows(const arma::mat& w, double lambda) const {
    arma::mat out(w.n_rows, w.n_cols, arma::fill::zeros);

    for (unsigned int i = 0; i < w.n_rows; ++i) {
      double nm = arma::norm(w.row(i), 2);
      if (nm != 0.0) {
        double scale = std::max(nm - lambda, 0.0) / nm;
        out.row(i) = w.row(i) * scale;
      }
    }

    return out;
  }

  double nonsmooth_value(const arma::mat& w, double lambda) const {
    double out = 0.0;
    for (unsigned int i = 0; i < w.n_rows; ++i) {
      out += lambda * arma::norm(w.row(i), 2);
    }
    return out;
  }

  double smooth_value(const arma::mat& w, double rho2, double target_weight) const {
    arma::vec beta_source_active = w.col(0);
    arma::vec beta_target_active = w.col(1);

    return rho2 * arma::accu(w % w) -
      source.log_likelihood(beta_source_active) -
      target_weight * target.log_likelihood(beta_target_active);
  }

  void strong_rule(const arma::vec& beta_source,
                   const arma::vec& beta_target,
                   double rho2,
                   double lambda,
                   double lambda_old,
                   double target_weight) {
    arma::vec g_source = source.gradient_all_features(beta_source, rho2, 1.0);
    arma::vec g_target = target.gradient_all_features(beta_target, rho2, target_weight);

    indicator.ones(p_all);
    double cutoff = 2.0 * lambda - lambda_old;
    for (int j = 0; j < p_all; ++j) {
      double val = std::sqrt(g_source(j) * g_source(j) + g_target(j) * g_target(j));
      if (val < cutoff) {
        indicator(j) = 0.0;
      }
    }

    source.update_features(indicator);
    target.update_features(indicator);
    p = arma::accu(indicator);
  }

  bool strong_rule_check(const arma::vec& beta_source,
                         const arma::vec& beta_target,
                         double rho2,
                         double lambda,
                         double target_weight) {
    arma::vec g_source = source.gradient_all_features(beta_source, rho2, 1.0);
    arma::vec g_target = target.gradient_all_features(beta_target, rho2, target_weight);

    bool done = true;
    for (int j = 0; j < p_all; ++j) {
      if (indicator(j) == 0.0) {
        double val = std::sqrt(g_source(j) * g_source(j) + g_target(j) * g_target(j));
        if (val > lambda) {
          indicator(j) = 1.0;
          done = false;
        }
      }
    }

    if (!done) {
      source.update_features(indicator);
      target.update_features(indicator);
      p = arma::accu(indicator);
    }

    return done;
  }

  arma::mat main_loop(const arma::vec& beta_source,
                      const arma::vec& beta_target,
                      double rho2,
                      double lambda,
                      int max_iter,
                      double eps,
                      double target_weight) {
    int p_active = beta_source.n_elem;
    if (p_active == 0) {
      arma::mat out(0, 2);
      smooth_obj = smooth_value(out, rho2, target_weight);
      obj = smooth_obj;
      return out;
    }

    double t = 1.0;
    double t_old = 0.0;
    double step_lipschitz = 1.0;
    double step_increase = 2.0;
    double objective_old = 0.0;
    bool stop_for_tiny_step = false;

    arma::vec w_source = beta_source;
    arma::vec w_source_old = beta_source;
    arma::vec w_target = beta_target;
    arma::vec w_target_old = beta_target;
    arma::mat proposal = arma::join_rows(w_source, w_target);
    smooth_obj = smooth_value(proposal, rho2, target_weight);
    obj = smooth_obj + nonsmooth_value(proposal, lambda);

    for (int iter = 0; iter < max_iter; ++iter) {
      double alpha = (t_old - 1.0) / t;
      arma::vec search_source = (1.0 + alpha) * w_source - alpha * w_source_old;
      arma::vec search_target = (1.0 + alpha) * w_target - alpha * w_target_old;

      arma::vec grad_source = source.gradient(search_source, rho2, 1.0);
      arma::vec grad_target = target.gradient(search_target, rho2, target_weight);
      arma::mat grad = arma::join_rows(grad_source, grad_target);
      arma::mat search = arma::join_rows(search_source, search_target);
      double smooth_at_search = smooth_value(search, rho2, target_weight);

      while (true) {
        proposal = project_rows(search - grad / step_lipschitz, lambda / step_lipschitz);
        smooth_obj = smooth_value(proposal, rho2, target_weight);
        arma::mat delta = proposal - search;
        double delta_norm = arma::accu(delta % delta);
        double quadratic_bound = smooth_at_search +
          0.5 * step_lipschitz * delta_norm +
          arma::accu(delta % grad);

        if (delta_norm <= 1e-21) {
          stop_for_tiny_step = true;
          break;
        }
        if (smooth_obj <= quadratic_bound) {
          break;
        }
        step_lipschitz *= step_increase;
      }

      w_source_old = w_source;
      w_target_old = w_target;
      w_source = proposal.col(0);
      w_target = proposal.col(1);

      objective_old = obj;
      obj = smooth_obj + nonsmooth_value(proposal, lambda);

      if (stop_for_tiny_step) {
        break;
      }
      if (iter >= 2 && std::abs(objective_old - obj) <= eps) {
        break;
      }

      t_old = t;
      t = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t * t));
    }

    return proposal;
  }
};

// [[Rcpp::export]]
Rcpp::List transfer_cox_fit_cpp(const arma::mat& x_source,
                                const arma::vec& time_source,
                                const arma::vec& status_source,
                                const arma::mat& x_target,
                                const arma::vec& time_target,
                                const arma::vec& status_target,
                                const arma::mat& x_test,
                                int max_iter = 100,
                                double rho2 = 0.0,
                                double eps = 1e-6,
                                int num_lambda = 50,
                                double step = 0.1,
                                double target_weight = 1.0) {
  if (x_source.n_cols != x_target.n_cols) {
    Rcpp::stop("x_source and x_target must have the same number of columns.");
  }
  if (x_test.n_rows > 0 && x_test.n_cols != x_target.n_cols) {
    Rcpp::stop("x_test must have the same number of columns as x_target.");
  }
  if (max_iter < 1) {
    Rcpp::stop("max_iter must be positive.");
  }
  if (num_lambda < 1) {
    Rcpp::stop("num_lambda must be positive.");
  }
  if (!(step > 0.0 && step < 1.0)) {
    Rcpp::stop("step must be between 0 and 1.");
  }
  if (target_weight <= 0.0) {
    Rcpp::stop("target_weight must be positive.");
  }

  CoxData source_data(x_source, time_source, status_source);
  CoxData target_data(x_target, time_target, status_target);
  TransferCoxOptimizer optimizer(source_data, target_data);

  int p = x_target.n_cols;
  int n_target = x_target.n_rows;
  int n_test = x_test.n_rows;

  arma::vec beta_source_init(p, arma::fill::zeros);
  arma::vec beta_target_init(p, arma::fill::zeros);

  arma::mat beta_source_path(p, num_lambda, arma::fill::zeros);
  arma::mat beta_target_path(p, num_lambda, arma::fill::zeros);
  arma::vec lambda_path(num_lambda, arma::fill::zeros);
  arma::vec objective_path(num_lambda, arma::fill::zeros);
  arma::vec smooth_path(num_lambda, arma::fill::zeros);
  arma::ivec active_path(num_lambda, arma::fill::zeros);

  double lambda_max = optimizer.find_lambda_max(rho2, target_weight);
  double lambda_old = lambda_max;

  for (int i = 0; i < num_lambda; ++i) {
    double lambda = lambda_max * std::pow(step, ((double)i + 1.0) / (double)num_lambda);
    lambda_path(i) = lambda;

    arma::mat fit = optimizer.fit_strong(beta_source_init, beta_target_init,
                                         rho2, lambda, lambda_old,
                                         max_iter, eps, target_weight);
    beta_source_init = fit.col(0);
    beta_target_init = fit.col(1);
    beta_source_path.col(i) = beta_source_init;
    beta_target_path.col(i) = beta_target_init;
    objective_path(i) = optimizer.obj;
    smooth_path(i) = optimizer.smooth_obj;
    active_path(i) = optimizer.featureleft;

    lambda_old = lambda;
  }

  arma::mat target_train_risk(n_target, num_lambda, arma::fill::zeros);
  arma::mat test_risk(n_test, num_lambda, arma::fill::zeros);

  for (int i = 0; i < num_lambda; ++i) {
    target_train_risk.col(i) = x_target * beta_target_path.col(i);
    if (n_test > 0) {
      test_risk.col(i) = x_test * beta_target_path.col(i);
    }
  }

  return Rcpp::List::create(
    Rcpp::Named("beta_source") = beta_source_path,
    Rcpp::Named("beta_target") = beta_target_path,
    Rcpp::Named("lambda") = lambda_path,
    Rcpp::Named("lambda_max") = lambda_max,
    Rcpp::Named("objective") = objective_path,
    Rcpp::Named("smooth_objective") = smooth_path,
    Rcpp::Named("n_active") = active_path,
    Rcpp::Named("target_train_risk") = target_train_risk,
    Rcpp::Named("test_risk") = test_risk,
    Rcpp::Named("rho2") = rho2,
    Rcpp::Named("target_weight") = target_weight
  );
}

// [[Rcpp::export]]
Rcpp::List Transfer_Cox_cpp(const arma::mat& X_T,
                            const arma::vec& Y_T,
                            const arma::vec& C_T,
                            const arma::mat& X_s,
                            const arma::vec& Y_s,
                            const arma::vec& C_s,
                            Rcpp::Nullable<Rcpp::NumericMatrix> X_test = R_NilValue,
                            int max_iter = 100,
                            double rho2 = 0.0,
                            double eps = 1e-6,
                            int num_lambda = 50,
                            double step = 0.1,
                            double target_weight = 1.0) {
  arma::mat x_test_mat;
  if (X_test.isNotNull()) {
    Rcpp::NumericMatrix x_test_r(X_test);
    x_test_mat = Rcpp::as<arma::mat>(x_test_r);
  } else {
    x_test_mat.set_size(0, X_T.n_cols);
  }

  return transfer_cox_fit_cpp(
    X_s,
    Y_s,
    C_s,
    X_T,
    Y_T,
    C_T,
    x_test_mat,
    max_iter,
    rho2,
    eps,
    num_lambda,
    step,
    target_weight
  );
}
