# R2-3 (part 2): GENIE3 baseline network inference.
# Build a gene regulatory network with GENIE3 (random-forest importance), then
# export the top edges at a matched density.
#
# Usage: Rscript R2-3_GENIE3.R <expr.txt> <out_edges.txt> <topN>
#   expr.txt    : gene x sample expression matrix (tab-separated, genes as rows)
#   out_edges.txt: output edge list (regulator  target  weight)
#   topN        : number of top edges to keep

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop('usage: Rscript R2-3_GENIE3.R <expr.txt> <out_edges.txt> <topN>')

expr_file <- args[1]
out_file  <- args[2]
topN      <- as.integer(args[3])

suppressMessages(library(GENIE3))

# GENIE3 expects genes as rows, samples as columns (the default)
expr <- read.delim(expr_file, header = TRUE, row.names = 1, check.names = FALSE)
expr <- as.matrix(expr)

weightMat <- GENIE3(expr, nTrees = 500, nCores = 1, verbose = FALSE)

# convert to edge list
genes <- rownames(expr)
edges <- data.frame(
  regulator = rep(genes, times = length(genes)),
  target    = rep(genes, each  = length(genes)),
  weight    = as.vector(weightMat),
  stringsAsFactors = FALSE
)
edges <- edges[edges$regulator != edges$target, ]
edges <- edges[order(-edges$weight), ]
edges <- head(edges, topN)

write.table(edges, out_file, sep = '\t', row.names = FALSE, col.names = TRUE, quote = FALSE)
cat('GENIE3 wrote', nrow(edges), 'edges to', out_file, '\n')
