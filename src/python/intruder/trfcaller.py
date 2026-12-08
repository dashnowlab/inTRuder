from __future__ import annotations

import argparse
import os
import io
import glob
import itertools
import shutil
import subprocess
import sys
import tempfile

from cyvcf2 import VCF
from tqdm import tqdm
import pandas as pd


# Path to the TRF executable (name on PATH or absolute path)
TRF_PATH = "trf-mod"

# Number of insertion variants per TRF call
BATCH_SIZE = 1000


def clean_sequence(reference_allele, sequence):
    """Strip the leading reference allele; return None if there is nothing for TRF to scan."""
    if reference_allele and sequence[:len(reference_allele)] == reference_allele:  # Get the inserted sequence
        sequence = sequence[len(reference_allele):]

    # Symbolic ALTs (e.g. <INS>) and empty sequences have nothing for TRF to scan
    if not sequence or not set(sequence.upper()) <= set("ACGTN"):
        return None

    return sequence


def iter_insertions(args):
    """
    Stream insertion records from the VCF, one per (variant, distinct sequence).

    Each record holds the ALT sequence plus every non-reference (sample, allele)
    call that carries it. Calls with no usable sequence are skipped.
    """
    vcf = VCF(args.input)
    samples = vcf.samples
    skipped_no_sequence = 0

    for variant in vcf:
        if not (variant.is_sv and variant.INFO.get("SVTYPE") == "INS"):
            continue

        if variant.ALT is None or len(variant.ALT) == 0:
            continue

        LEN = variant.INFO.get("SVLEN")  # length of insertion
        if LEN is None or LEN < args.min_sv_length or LEN > args.max_sv_length:
            continue

        try:
            DPTH = variant.format('DV')
        except KeyError:
            DPTH = None

        if DPTH is None:
            raise ValueError(f"no DV FORMAT field at {variant.CHROM}:{variant.POS} in {args.input}")

        calls_by_sequence = {}
        for s, sample in enumerate(samples):
            genotype = variant.genotypes[s]
            for gt in set(genotype[:2]):  # loop over only unique alleles
                if gt == 0 or gt == '.' or gt == -1: continue  # Skip reference alleles

                # Allele gt is ALT[gt - 1]; skip indexes the record does not define
                sequence = None
                if gt - 1 < len(variant.ALT):
                    sequence = clean_sequence(variant.REF, variant.ALT[gt - 1])

                if sequence is None:
                    skipped_no_sequence += 1
                    continue

                calls_by_sequence.setdefault(sequence, []).append({
                    'sample': sample,
                    'allele': gt,
                    'depth': DPTH[s][0],
                })

        # Calls sharing a sequence share one TRF record
        for sequence, calls in calls_by_sequence.items():
            yield {
                'seq': sequence,
                'chrom': variant.CHROM,
                'ins_coord': variant.POS,
                'SVID': variant.ID,
                'insert_size': LEN,
                'calls': calls,
            }

    if skipped_no_sequence:
        tqdm.write(f"[trf] skipped {skipped_no_sequence} sample calls with no usable insertion sequence", file=sys.stderr)


def iter_batches(records, batch_size):
    """Lazily group a record stream into batches. Swap this out to change the batching strategy."""
    iterator = iter(records)
    while batch := list(itertools.islice(iterator, batch_size)):
        yield batch


def parse_trf_dat(dat_path):
    """Parse a TRF .dat file into {sequence name: [repeat dicts]}."""
    repeats_by_name = {}
    current_name = None

    with open(dat_path) as dat_file:
        for line in dat_file:
            fields = line.split()
            if not fields:
                continue

            if fields[0] == "Sequence:":
                if len(fields) < 2:
                    raise ValueError(f"Sequence line with no name in {dat_path}: {line!r}")
                current_name = fields[1]
                repeats_by_name[current_name] = []

            # Repeat lines start with the 1-based start coordinate
            elif fields[0].isdigit() and current_name is not None:
                repeats_by_name[current_name].append({
                    'start': int(fields[0]),
                    'end': int(fields[1]),
                    'period': int(fields[2]),
                    'copies': float(fields[3]),
                    'consensus_length': int(fields[4]),
                    'pct_match': int(fields[5]),
                    'pct_indel': int(fields[6]),
                    'score': int(fields[7]),
                    'motif': fields[13],
                })

    return repeats_by_name


def run_trf_batch(batch, params):
    """Run TRF once on a batch of records. Returns one repeat list per record, in batch order."""
    with tempfile.TemporaryDirectory() as work_dir:
        fasta_path = os.path.join(work_dir, "batch.fa")

        with open(fasta_path, "w") as fasta_file:
            for index, record in enumerate(batch):
                fasta_file.write(f">ins{index}\n{record['seq']}\n")

        # -d: write .dat file, -h: skip HTML output. TRF writes into the working dir
        command = [TRF_PATH, fasta_path, *map(str, params), "-d", "-h"]

        # No check=True: TRF can return a non-zero exit code on success
        result = subprocess.run(command, cwd=work_dir, capture_output=True, text=True)

        # TRF writes a .dat file even when no repeats are found, so none means failure
        dat_paths = glob.glob(os.path.join(work_dir, "batch.fa.*.dat"))
        if not dat_paths:
            raise RuntimeError(
                f"TRF produced no .dat file (exit code {result.returncode}):\n{result.stderr}"
            )

        # On a parse failure, keep the batch files for inspection
        try:
            repeats_by_name = parse_trf_dat(dat_paths[0])
        except Exception:
            shutil.copytree(work_dir, "trf_debug_batch", dirs_exist_ok=True)
            raise

    return [repeats_by_name.get(f"ins{index}", []) for index in range(len(batch))]


def iter_repeat_rows(args):
    """Stream the VCF through TRF and yield one row per detected repeat call."""
    # TRF positional params: match, mismatch, delta, PM, PI, minscore, maxperiod
    trf_params = [args.match, args.mismatch, args.delta, args.pm, args.pi, args.minscore, args.maxperiod]

    with tqdm(ncols=80, smoothing=0.1, unit=' insertions', desc="[trf] ") as progress:
        for batch in iter_batches(iter_insertions(args), BATCH_SIZE):
            repeats_per_record = run_trf_batch(batch, trf_params)
            progress.update(len(batch))

            for record, repeats in zip(batch, repeats_per_record):
                for call in record['calls']:
                    for repeat in repeats:
                        rep_start = repeat['start'] - 1
                        rep_end   = repeat['end'] - 1
                        motif     = repeat['motif']
                        motif_length = len(motif)

                        rep_length = rep_end - rep_start
                        rep_units  = rep_length // motif_length
                        purity     = float(repeat['pct_match'])/100

                        yield {
                            'chrom': record['chrom'],
                            'ins_coord': record['ins_coord'],
                            'SVID': record['SVID'],
                            'depth': call['depth'],
                            'insert_size': record['insert_size'],
                            'sample': call['sample'],
                            'allele': call['allele'],
                            'rep_start': rep_start,
                            'rep_end': rep_end,
                            'motif': motif,
                            'purity': round(purity, 3),
                            'motif_length': motif_length,
                            'rep_length': rep_length,
                            'rep_units': rep_units
                        }


def run_trf_on_insertions(args):
    """
    Run tandem repeat calling on the insertion variants of an input VCF and return the calls.

    Args:
        args: Parsed command-line arguments. Attributes read: `input` (the VCF),
            `min_sv_length` and `max_sv_length`. The VCF is expected to contain
            structural variant records with `SVTYPE=INS`, an `SVLEN` INFO field,
            and a `DV` sample FORMAT field used to report read support.

    Returns:
        A DataFrame with one row per detected repeat call: chromosome, insertion
        coordinate, variant ID, depth, insertion size, sample, allele, repeat
        boundaries, motif, purity, motif length, repeat length, and repeat unit
        count. The frame has no columns when no repeat
        was found.
    """

    rows = list(iter_repeat_rows(args))

    # create & return pandas df of trs
    if not rows:
        raise RuntimeError(f"no tandem repeats found in any insertion in {args.input}")
    return pd.DataFrame(rows)