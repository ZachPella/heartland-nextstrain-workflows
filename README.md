# Heartland virus Nextstrain workflows

This repository contains segment-specific Nextstrain/Snakemake workflows for Heartland virus (HRTV) phylogenetic visualization and tree building.

The workflows are organized by genome segment:

- `L_segment/`
- `M_segment/`
- `S_segment/`

Each segment directory contains the final `Snakefile` and non-sensitive configuration files used for that segment-specific build.

## Background

These workflows were developed after generating Heartland virus consensus sequences from Oxford Nanopore sequencing data using an ARTIC-style amplicon sequencing workflow.

The upstream consensus-generation workflow used:

- Oxford Nanopore sequencing
- ARTIC-style primer/amplicon processing
- read-depth normalization
- Medaka polishing
- segment-specific Heartland virus consensus FASTA generation

The resulting consensus sequences were then used downstream in Nextstrain builds for the L, M, and S genome segments.

## What is included

This repository includes workflow and configuration files only:

```text
L_segment/
  Snakefile
  config/

M_segment/
  Snakefile
  config/

S_segment/
  Snakefile
  config/
