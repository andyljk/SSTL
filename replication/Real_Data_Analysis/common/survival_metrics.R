cox_c_index <- function(time, event, risk) {
  concordant <- 0
  comparable <- 0

  for (i in seq_len(length(time) - 1L)) {
    for (j in (i + 1L):length(time)) {
      if (time[i] < time[j] && event[i] == 1L) {
        comparable <- comparable + 1L
        concordant <- concordant + as.numeric(risk[i] > risk[j])
      }
      if (time[j] < time[i] && event[j] == 1L) {
        comparable <- comparable + 1L
        concordant <- concordant + as.numeric(risk[j] > risk[i])
      }
    }
  }

  if (comparable == 0L) {
    return(NA)
  }
  concordant / comparable
}

km_surv_at <- function(fit, times, min_surv = 1e-6) {
  idx <- findInterval(times, fit$time)
  surv <- c(1, fit$surv)[idx + 1L]
  pmax(surv, min_surv)
}

breslow_survival <- function(train_time, train_event, train_risk, test_risk, eval_times) {
  event_times <- sort(unique(train_time[train_event == 1L]))
  haz_inc <- numeric(length(event_times))

  for (ii in seq_along(event_times)) {
    tt <- event_times[ii]
    d_tt <- sum(train_time == tt & train_event == 1L)
    risk_sum <- sum(exp(train_risk[train_time >= tt]))
    haz_inc[ii] <- d_tt / risk_sum
  }

  h0_cum <- cumsum(haz_inc)
  h0_idx <- findInterval(eval_times, event_times)
  h0_eval <- numeric(length(eval_times))
  h0_eval[h0_idx > 0L] <- h0_cum[h0_idx[h0_idx > 0L]]
  outer(exp(test_risk), h0_eval, function(rr, hh) exp(-hh * rr))
}

ipcw_brier_score <- function(test_time, test_event, surv_prob, eval_times, censor_fit) {
  brier <- numeric(length(eval_times))

  for (jj in seq_along(eval_times)) {
    tt <- eval_times[jj]
    s_tt <- surv_prob[, jj]

    event_before_tt <- test_time <= tt & test_event == 1L
    known_surviving_tt <- test_time > tt

    weights <- numeric(length(test_time))
    squared_error <- numeric(length(test_time))

    if (any(event_before_tt)) {
      weights[event_before_tt] <- 1 / km_surv_at(censor_fit, test_time[event_before_tt])
      squared_error[event_before_tt] <- s_tt[event_before_tt]^2
    }
    if (any(known_surviving_tt)) {
      weights[known_surviving_tt] <- 1 / km_surv_at(censor_fit, rep(tt, sum(known_surviving_tt)))
      squared_error[known_surviving_tt] <- (1 - s_tt[known_surviving_tt])^2
    }

    brier[jj] <- mean(weights * squared_error)
  }

  brier
}

weibull_aft_survival <- function(eval_times, pred_log_time, sigma) {
  sigma <- max(as.numeric(sigma), 1e-6)
  z <- outer(log(eval_times), pred_log_time, "-") / sigma
  t(exp(-exp(z)))
}
