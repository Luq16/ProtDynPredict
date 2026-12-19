#!/usr/bin/env Rscript
# Recompute only the UCEC topology values for the sensitivity analysis.
# Input and output filenames are supplied by python/17_ucec_feature_sensitivity.py.
suppressPackageStartupMessages(library(igraph))
args <- commandArgs(trailingOnly = TRUE)
metadata <- readRDS(args[1])
edges <- metadata$ppi_interactions
mapping <- unique(metadata$string_mapping[c("UniProt_ID", "STRING_id")])
stopifnot(!anyDuplicated(mapping$UniProt_ID))

# The archived UCEC data contain two identical rows per undirected pair.
# Stop if a new input has conflicting scores or a different duplication pattern.
pairs <- paste(pmin(edges$from, edges$to), pmax(edges$from, edges$to))
stopifnot(all(table(pairs) == 2), nrow(unique(edges)) == length(unique(pairs)))

topology <- function(rows) {
  g <- graph_from_data_frame(rows[c("from", "to")], directed = FALSE,
                             vertices = unique(c(rows$from, rows$to)))
  E(g)$weight <- rows$combined_score / 1000
  idx <- match(mapping$STRING_id, V(g)$name)
  data.frame(degree = degree(g)[idx],
             clustering = transitivity(g, type = "local")[idx],
             betweenness = betweenness(g, normalized = TRUE)[idx],
             row.names = NULL)
}
original <- topology(edges)
dedup <- topology(unique(edges))
stopifnot(isTRUE(all.equal(original$degree, 2 * dedup$degree)),
          isTRUE(all.equal(original$clustering, dedup$clustering)))
write.csv(data.frame(UniProt_ID = mapping$UniProt_ID,
                     original = original$betweenness,
                     dedup = dedup$betweenness), args[2], row.names = FALSE)
