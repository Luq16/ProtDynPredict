# From the project root, reconstruct and validate the archived cohort mappings.
suppressPackageStartupMessages({
  library(dplyr)
  library(org.Hs.eg.db)
})
out <- "results/cross_dataset/alignment_audit"
print(packageVersion("org.Hs.eg.db"))
for (cohort in c("ucec", "coad", "luad")) {
  path <- file.path("data", cohort, "processed")
  metadata_file <- file.path(path, "protein_metadata.rds")
  metadata <- readRDS(metadata_file)
  lookup <- metadata$entrez_map %>%
    filter(!is.na(ENTREZID)) %>% distinct(UNIPROT, .keep_all = TRUE)
  ann <- AnnotationDbi::select(org.Hs.eg.db, keys = unique(lookup$ENTREZID),
                               keytype = "ENTREZID", columns = "GO") %>%
    filter(!is.na(GO))
  top <- ann %>% count(GO, ONTOLOGY, sort = TRUE) %>% head(150)
  slim <- read.csv(file.path(path, "go_slim_matrix.csv"))
  ids <- lookup$ENTREZID[match(slim$UniProt_ID, lookup$UNIPROT)]
  check <- sapply(top$GO, function(go) as.integer(ids %in% ann$ENTREZID[ann$GO == go]))
  stopifnot(identical(names(slim)[-1], paste0("GOslim_", seq_len(150))),
            all(check == as.matrix(slim[, -1])))
  if (cohort == "ucec") {
    stopifnot(all(top$GO == read.csv(file.path(path, "go_slim_mapping.csv"))$GO))
  }
  write.csv(data.frame(idx = seq_len(150), top),
            file.path(out, paste0(cohort, ".csv")), row.names = FALSE)
  stopifnot(system2("Rscript", c("--vanilla", file.path(out, "edges.R"), metadata_file,
                                 file.path(out, paste0(cohort, "-edges.csv")))) == 0)
}
