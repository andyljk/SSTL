# Preserve the archived design gen_61 covariates, signs and latent error ranks.
rep_seeds <- rngtools::RNGseq(100, 714)
gaussian_inform <- function(s0, h, r, K=10L) {
  RNGkind("L'Ecuyer-CMRG")
  assign(".Random.seed", rep_seeds[[r]], envir=globalenv())
  p <- 500L
  Sigma <- toeplitz(0.7^(0:(p-1L)))
  beta <- c(0.5*(2*rbinom(s0,1,0.5)-1),numeric(p-s0))
  b_s <- matrix(beta,p,K)
  m <- s0 %/% 2L
  block <- (m+1L):(m+2L*s0)
  X <- Y <- vector("list", K+1L)
  for (i in seq_along(X)) {
    k <- i-1L
    if (k>h) b_s[block,k] <- 0.5*(2*rbinom(2L*s0,1,0.5)-1)
    n <- if (k==0L) 100L else 200L
    X[[i]] <- MASS::mvrnorm(n,numeric(p),Sigma)
    slopes <- if (k==0L) beta else b_s[,k]
    z <- rexp(n)
    # archived design's minus-Gumbel error is log(z); the following is exactly N(0,1).
    Y[[i]] <- drop(X[[i]] %*% slopes) + qnorm(-expm1(-z))
    # Advance through the random draws used for censoring in archived design so the next
    # cohort is identical. All Gaussian responses above are observed in full.
    invisible(rexp(n))
  }
  list(X=X,Y=Y,beta=beta,b_s=b_s)
}
balanced_data <- function(s0,h,r,pct) {
  d <- gaussian_inform(s0,10L,r,10L)
  seed <- .Random.seed
  A <- seq_len(s0)
  Z <- (s0+1L):500L
  # Preserve the assignment and random streams across settings.
  set.seed(8940000L+1000L*s0+(r-1L)%/%4L,kind="L'Ecuyer-CMRG")
  n_active <- switch(as.character(s0),
    "5"=4L-((sample(0:9)+r)%%4L==0L),
    "10"=7L+((sample(0:9)+r)%%2L),
    "20"=rep(15L,10))
  # Use a nested subset of the original 75% shifts, retaining the null mask and signs.
  n75 <- n_active
  if(pct!=75L) n_active <- rep(as.integer(s0*pct/100),10L)
  if(s0==5L && pct==50L) n_active <- 2L+((seq_len(10L)+r)%%2L)
  n_null <- if(s0==5L) 7L+((sample(0:9)+r)%%2L) else rep((3L*s0)%/%2L,10)
  set.seed(8800000L+1000L*s0+r,kind="L'Ecuyer-CMRG")
  candidates <- sample(Z,4L*s0)
  mask <- matrix(FALSE,4L*s0,10L)
  if(s0==20L) null <- matrix(0L,30L,10L)
  for(k in 1:10){
    idx <- sample.int(4L*s0,n_null[k])
    mask[idx,k] <- TRUE
    if(s0==20L) null[,k] <- candidates[idx]
  }
  freq <- rowSums(mask)
  while(max(freq)-min(freq)>1L){
    high <- which(freq==max(freq))
    low <- which(freq==min(freq))
    i <- high[sample.int(length(high),1)]
    j <- low[sample.int(length(low),1)]
    cols <- which(mask[i,] & !mask[j,])
    k <- cols[sample.int(length(cols),1)]
    mask[c(i,j),k] <- c(FALSE,TRUE)
    if(s0==20L) null[null[,k]==candidates[i],k] <- candidates[j]
    freq[c(i,j)] <- freq[c(i,j)]+c(-1L,1L)
  }
  stopifnot(sum(freq==3)==s0,sum(freq==4)==3*s0,all(colSums(mask)==n_null))
  if(s0==20L) extra_order <- replicate(10,sample.int(20L))
  set.seed(8710000L+1000L*s0+r,kind="L'Ecuyer-CMRG")
  shift <- sample(c(-.5,.5),500L,replace=TRUE)
  shift[Z] <- 2*shift[Z]
  for(k in 1:10){
    if(s0==20L){
      active <- sample.int(20L,10L)
      invisible(sample.int(480L,30L))
      active <- c(active,head(setdiff(extra_order[,k],active),5L))
    } else active <- sample.int(s0,n75[k])
    active <- head(active,n_active[k])
    if(k<=h) next
    j <- c(active,if(s0==20L) null[,k] else candidates[mask[,k]])
    d$b_s[j,k] <- d$beta[j]+shift[j]
    d$Y[[k+1L]] <- d$Y[[k+1L]]+drop(d$X[[k+1L]][,j] %*% shift[j])
  }
  delta <- d$b_s-d$beta
  stopifnot(all(colSums(abs(delta[A,])==.5)==n_active*(1:10>h)),
            all(colSums(abs(delta[Z,])==1)==n_null*(1:10>h)),
            all(delta==0 | delta==shift),all(rowSums(delta[Z,]!=0)<=4),
            all(abs(d$beta[A])==.5),all(d$beta[Z]==0))
  assign(".Random.seed",seed,envir=globalenv())
  d
}
