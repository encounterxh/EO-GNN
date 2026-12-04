# data/ — GEO and TCGA Datasets

## GEO (`data/GEO/`)

| File | Description |
|---|---|
| `GEO_all_887.xlsx` | All 887 candidate GSE accession numbers retrieved through GEO keyword searches. |
| `GEO_screened_103.xlsx` | 103 GSE datasets retained after manual screening. |
| `GEO_retained_23.xlsx` | The final 23 GSE datasets included in the analysis, with sample counts for each phenotype group: Normal (152), Cancer (303), Primary (151), and Metastasis (124). |

## TCGA (`data/TCGA/`)

| File | Description |
|---|---|
| `kirc_RNA.csv` (96 MB) | RNA-seq expression matrix for KIRC (Kidney Renal Clear Cell Carcinoma), organized as genes × samples, including a group-label row indicating cancer, primary, and normal samples. |
| `kirc_clinic.csv` | Clinical information for KIRC, including sample, T, M, N, and stage. The M column is used to distinguish M0 and M1 groups. |
| `kirp_clinic.csv` | Clinical information for KIRP (Kidney Renal Papillary Cell Carcinoma). |
| `kich_clinic.csv` | Clinical information for KICH (Kidney Renal Chromophobe). |

> **Notes:**
> - Only KIRC data (`kirc_RNA.csv` and `kirc_clinic.csv`) were used in the paper. The KIRP and KICH clinical files were retained solely as references for reconstructing the TCGA grouping rules.
> - TCGA grouping criteria:
>   - **Normal:** Sample type code ≥ 10 (including normal tissue code 11).
>   - **Cancer:** Tumor samples (sample type code < 10) with clinical M0 status.
>   - **Primary:** Tumor samples with M1-only clinical status.
> - All M1 tumor specimens were **primary tumor specimens (sample type code 01)**. No metastatic tumor specimens (sample type code 06) were present in the cohort.

## Data Sources

- **GEO:** NCBI Gene Expression Omnibus
- **TCGA:** The Cancer Genome Atlas