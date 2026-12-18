# Recompute statistics directly with base R. Run Rscript check.R build data
args <- commandArgs(trailingOnly=TRUE)
out <- if (length(args)>0) args[1] else "build"
dat <- if (length(args)>1) args[2] else "data"
read <- function(file) read.delim(file.path(out, file), check.names=FALSE, stringsAsFactors=FALSE, quote="")
a <- read("a_public_scores.tsv")
b <- read("b_antigen_omissions.tsv")
cc <- read("c_AbELA_Q_ranks.tsv")
stored <- read("resampled_correlations.tsv")
models <- read("model_scores_for_R.tsv")
s <- read("4b_settings.tsv")
x <- read.delim(gzfile(file.path(dat, "bootstrap_means.tsv.gz")), check.names=FALSE, quote="")
g <- read.delim(file.path(dat, "omitted_means.tsv"), check.names=FALSE, quote="")
nm <- colnames(x)[-1]
ok <- complete.cases(x)
stopifnot(nrow(x)==2000, sum(ok)==1998, all(x$draw[ok]==stored$draw),
          identical(nm,colnames(g)[-1]), identical(nm,colnames(models)[-1]),
          all(g$omitted_group==b$omitted_group[-1]), b$omitted_group[1]=="None",
          nrow(a)==7, nrow(b)==15, nrow(cc)==42, nrow(s)==336)
# Derive ranks anew from the fold means, including any ties.
get_setting <- function(label) {
  r <- s[s$setting==label,]
  stopifnot(nrow(r)==42, !anyDuplicated(r$display_name))
  unname(r$mean_rho[match(nm,r$display_name)])
}
r <- sapply(c("HER2","SAbDab","PPB","SKEMPI","AbDesign_cluster","AlphaSeq_full","AlphaSeq_1k"),
            function(k) 42-rank(-get_setting(k),ties.method="average"))
obs <- get_setting("AbELA-Q")
m <- r[,1:4]
p <- cbind(rowSums(m)/(41*4),(rowSums(r[,1:5])+rowMeans(r[,6:7]))/(41*6),
           (m[,1]+rowMeans(m[,2:3])+m[,4])/(41*3),
           sapply(1:4,function(j) rowSums(m[,-j])/(41*3)))
stopifnot(identical(models$score[-1],a$id),identical(a$id,names(stored)[-1]))
check <- function(x,y) {
  stopifnot(length(x)==length(y), identical(dim(x),dim(y)))
  err <- max(abs(x-y))
  stopifnot(is.finite(err), err<1e-12)
  err
}
boots <- as.matrix(x[ok,-1])
c0 <- as.vector(cor(p,obs,method="spearman"))
reps <- cor(t(boots),p,method="spearman")
qt <- function(v) quantile(v,probs=c(.025,.975),type=7,names=FALSE)
cis <- apply(reps,2,qt)
rank_ci <- apply(apply(-boots,1,rank,ties.method="average"),1,qt)
order0 <- order(obs,decreasing=TRUE)
omissions <- cor(t(as.matrix(g[,-1])),p[,1:2],method="spearman")
stopifnot(all(nm[order0]==cc$entry),all(rank(-obs)[order0]==cc$rank))
err <- c(check(as.matrix(models[,-1]),rbind(obs,t(p))),check(as.matrix(stored[,-1]),reps),
         check(a$rho,c0),check(a$p025,cis[1,]),check(a$p975,cis[2,]),
         check(as.matrix(b[,4:5]),rbind(c0[1:2],omissions)),
         check(cc$p025,rank_ci[1,order0]),check(cc$p975,rank_ci[2,order0]),
         check(cc$mean_test_fold_rho,obs[order0]))
cat("Cross-checks passed for 7 schemes, 13986 draw-level correlations, 14 paired omissions and 42 ranks with intervals.\n")
cat("Maximum absolute error",max(err),"\n")
cat("Individual intervals including rank 1:",sum(rank_ci[1,]==1),"\n")
cat(R.version.string,"\n")
