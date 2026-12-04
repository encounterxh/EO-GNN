# R2-3 (part 1): WGCNA baseline network inference.
# Build a gene co-expression network with WGCNA, then export the top edges at a
# matched density to compare with EO-GNN.
#
# Usage: Rscript R2-3_WGCNA.R <expr.txt> <out_edges.txt> <topN>
#   expr.txt    : gene x sample expression matrix (tab-separated, genes as rows)
#   out_edges.txt: output edge list (geneA  geneB  weight)
#   topN        : number of top edges to keep (to match EO-GNN edge count)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop('usage: Rscript R2-3_WGCNA.R <expr.txt> <out_edges.txt> <topN>')

expr_file <- args[1]
out_file  <- args[2]
topN      <- as.integer(args[3])

suppressMessages(library(WGCNA))
allowWGCNAThreads()

# WGCNA expects genes as columns, samples as rows -> transpose
expr <- read.delim(expr_file, header = TRUE, row.names = 1, check.names = FALSE)
datExpr <- as.data.frame(t(expr))

# soft-thresholding power (heuristic)
powers <- c(seq(1, 10, by = 1), seq(12, 20, by = 2))
sft <- pickSoftThreshold(datExpr, powerVector = powers, verbose = 0)
power <- sft$powerEstimate
if (is.na(power)) power <- 6

# adjacency + TOM + dissimilarity
adj <- adjacency(datExpr, power = power, type = 'unsigned')
TOM <- TOMsimilarity(adj)
genes <- colnames(datExpr)
n <- length(genes)

# efficient upper-triangle TOM -> edge list (vectorized, avoids slow rbind loop)
TOM_up <- TOM
TOM_up[lower.tri(TOM_up, diag = TRUE)] <- NA
idx <- which(!is.na(TOM_up), arr.ind = TRUE)
edges <- data.frame(
  geneA = genes[idx[, 1]],
  geneB = genes[idx[, 2]],
  weight = TOM_up[idx],
  stringsAsFactors = FALSE
)
edges <- edges[order(-edges$weight), ]
edges <- head(edges, topN)

write.table(edges, out_file, sep = '\t', row.names = FALSE, col.names = TRUE, quote = FALSE)
cat('WGCNA wrote', nrow(edges), 'edges to', out_file, ' (power =', power, ')\n')
