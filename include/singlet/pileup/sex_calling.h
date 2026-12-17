// SPDX-License-Identifier: MIT
#pragma once
// singlet-pileup: sex_calling.h
// N14: Sex & karyotype calling from gene expression data.
//
// Infers chromosomal sex from expression of sex-chromosome marker genes, against absolute expectations:
//   Female: XIST at the rate of an inactive X, chrY at or under the stray rate of known-female samples
//   Male:   chrY at the rate a Y copy gives, XIST absent
//   Unknown: anything else, with a reason - neither signal (a female sample that has lost XIST looks exactly like a male
//            sample that has lost the Y), a chrY rate between the two, both signals at once, or too few UMIs to tell.
//
// The split of XIST against chrY is NOT used on its own: in a sample with no XIST it turns a handful of stray chrY reads
// into a male call. Thresholds and reasons match singlet.celllabels.sex (the labeller the atlas uses), which is validated
// against a truth panel of public samples; see tests/python/test_sex_truth_panel.py. The rates below are per 10,000 UMIs.
//
// Algorithm:
//   1. Walk GeneModel to find XIST exon rows and chrY marker exon rows
//   2. Sum expression across all cells (sample-level aggregate)
//   3. Form rates per 10,000 total exon UMIs
//   4. Classify against the absolute thresholds, or return unknown with a reason
//
// Usage:
//   auto result = singlet::call_sex(exon_csc, engine.gene_model());
//   singlet::write_sex_call_json(out_prefix + "/sex_call.json", result);

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gene_model.h"

namespace singlet {

/// Result of sample-level sex inference from expression.
struct SexCallResult {
    std::string sex;          ///< "male", "female", or "unknown"
    std::string reason;       ///< why this call: y_present, xist_present_y_absent, no_y_no_xist, y_intermediate, y_and_xist, thin
    double      confidence;   ///< 0–1 score: how clear the signal is
    double      xist_cpm;     ///< XIST expression in CPM
    double      y_cpm;        ///< Combined chrY marker expression in CPM
    double      xist_rate;    ///< XIST UMIs per 10,000 total UMIs
    double      y_rate;       ///< chrY marker UMIs per 10,000 total UMIs (kYMarkerGenes only)
    uint64_t    xist_umis;    ///< Raw XIST UMI count across all cells
    uint64_t    y_umis;       ///< Raw chrY marker UMI count across all cells
    int         n_y_genes_detected; ///< Number of distinct chrY marker genes with >0 UMIs
    uint64_t    total_umis;   ///< Total UMIs in the exon count matrix
};

/// chrY marker gene names whose rate decides whether a Y is present. ZFY is left out on purpose: in female samples its reads
/// are mostly mismapped from its X homologue ZFX, so it inflates the apparent chrY rate where there is no Y.
/// Kept in step with CHRY_RATE in python/singlet/celllabels/sex.py.
static const std::unordered_set<std::string> kYMarkerGenes = {
    "UTY", "DDX3Y", "KDM5D", "EIF1AY", "RPS4Y1", "USP9Y"
};

/// Absolute expectations in UMIs per 10,000, fitted on the truth panel (scripts/sex_truth_panel.py fit) and kept in step with
/// SexThresholds in python/singlet/celllabels/sex.py.
static constexpr double kYMaleMin        = 1.0;   ///< lowest chrY rate a Y copy gives
static constexpr double kYStrayMax       = 0.096; ///< highest stray chrY rate of known-female samples
static constexpr double kXistPresentMin  = 1.1;   ///< XIST rate of an inactive X
static constexpr double kXistAbsentMax   = 0.013; ///< highest stray XIST rate of known-male samples
static constexpr double kMinExpectedY    = 20.0;  ///< a sample can show a Y only if a Y would give this many UMIs
static constexpr uint64_t kMinXistUmis   = 20;    ///< UMIs of XIST needed to call it present
static constexpr uint64_t kMinXistUmisThin = 200; ///< ... to call a sample female without a test for the Y
static constexpr int    kYGeneMin        = 2;     ///< distinct chrY genes a male call needs

/// Returns true if chrom represents chrX (handles "X", "chrX").
inline bool is_chrom_x(const std::string& chrom) {
    return chrom == "X" || chrom == "chrX";
}

/// Returns true if chrom represents chrY (handles "Y", "chrY").
inline bool is_chrom_y(const std::string& chrom) {
    return chrom == "Y" || chrom == "chrY";
}

/// Infer biological sex from an exon count matrix.
///
/// @tparam T        Value type of the CSC matrix (typically uint16_t)
/// @tparam CSCMat   CSC matrix type with indptr, indices, data, nrows, ncols
/// @param  exon_csc Exon count matrix (features × barcodes) in CSC format
/// @param  model    GeneModel loaded from GTF
/// @return          SexCallResult with sex call and confidence
template <typename CSCMat>
SexCallResult call_sex(const CSCMat& exon_csc, const GeneModel& model) {
    SexCallResult result;
    result.sex = "unknown";
    result.reason = "thin";
    result.confidence = 0.0;
    result.xist_rate = 0.0;
    result.y_rate = 0.0;
    result.xist_cpm = 0.0;
    result.y_cpm = 0.0;
    result.xist_umis = 0;
    result.y_umis = 0;
    result.n_y_genes_detected = 0;
    result.total_umis = 0;

    if (!model.has_gene_hierarchy() || exon_csc.nrows == 0 || exon_csc.ncols == 0) {
        return result;
    }

    const auto& genes = model.genes();

    // Build sets of exon row indices for XIST and chrY markers
    std::unordered_set<uint32_t> xist_exon_rows;
    // Y marker: exon_row → gene_name (to count distinct genes detected)
    std::unordered_map<uint32_t, std::string> y_exon_rows;

    for (const auto& gene : genes) {
        if (is_chrom_x(gene.chrom) && gene.gene_name == "XIST") {
            for (uint32_t ei : gene.exon_indices) {
                if (ei < exon_csc.nrows) xist_exon_rows.insert(ei);
            }
        } else if (is_chrom_y(gene.chrom) && kYMarkerGenes.count(gene.gene_name)) {
            for (uint32_t ei : gene.exon_indices) {
                if (ei < exon_csc.nrows) y_exon_rows[ei] = gene.gene_name;
            }
        }
    }

    // Single pass over all nonzero entries: accumulate total, XIST, and Y marker UMIs
    uint64_t xist_umis = 0, y_umis = 0, total_umis = 0;
    std::unordered_map<std::string, uint64_t> y_gene_umis;  // gene_name → UMIs

    const uint32_t ncols = exon_csc.ncols;
    for (uint32_t j = 0; j < ncols; ++j) {
        for (int32_t k = exon_csc.indptr[j]; k < exon_csc.indptr[j + 1]; ++k) {
            uint32_t row = static_cast<uint32_t>(exon_csc.indices[k]);
            uint64_t  val = static_cast<uint64_t>(exon_csc.data[k]);
            total_umis += val;
            if (xist_exon_rows.count(row)) {
                xist_umis += val;
            } else {
                auto yt = y_exon_rows.find(row);
                if (yt != y_exon_rows.end()) {
                    y_umis += val;
                    y_gene_umis[yt->second] += val;
                }
            }
        }
    }

    result.xist_umis  = xist_umis;
    result.y_umis     = y_umis;
    result.total_umis = total_umis;

    // Count distinct chrY marker genes with any expression
    int n_y_genes = 0;
    for (auto& [name, cnt] : y_gene_umis) {
        if (cnt > 0) n_y_genes++;
    }
    result.n_y_genes_detected = n_y_genes;

    if (total_umis == 0) return result;

    // Normalize: CPM (kept for the JSON) and rates per 10,000 UMIs (what the thresholds are in)
    const double cpm_scale = 1e6 / static_cast<double>(total_umis);
    result.xist_cpm = xist_umis * cpm_scale;
    result.y_cpm    = y_umis    * cpm_scale;
    const double expected = static_cast<double>(total_umis) / 1e4;  // UMIs a rate of 1 per 10,000 would give
    result.xist_rate = xist_umis / expected;
    result.y_rate    = y_umis    / expected;

    // chrY: present / absent / intermediate / thin, against the absolute expectations
    std::string y_state;
    if (expected * kYMaleMin < kMinExpectedY) {
        // too few UMIs for a Y to have shown itself; a rate this far above the stray ceiling still counts
        y_state = (y_umis >= kMinExpectedY && result.y_rate >= kYMaleMin && n_y_genes >= kYGeneMin)
                      ? "present" : "thin";
    } else if (result.y_rate >= kYMaleMin && n_y_genes >= kYGeneMin) {
        y_state = "present";
    } else if (result.y_rate <= kYStrayMax) {
        y_state = "absent";
    } else {
        y_state = "intermediate";
    }
    // XIST: present / absent / low / thin
    std::string x_state;
    if (xist_umis >= kMinXistUmis && result.xist_rate >= kXistPresentMin) {
        x_state = "present";
    } else if (expected * kXistPresentMin < static_cast<double>(kMinXistUmis)) {
        x_state = "thin";
    } else {
        x_state = (result.xist_rate <= kXistAbsentMax) ? "absent" : "low";
    }

    auto clamp01 = [](double v) { return std::min(1.0, std::max(0.0, v)); };
    if (y_state == "present" && x_state != "present") {
        result.sex = "male";
        result.reason = "y_present";
        result.confidence = clamp01(result.y_rate / (kYMaleMin * 2.0));
    } else if (y_state == "absent" && x_state == "present") {
        result.sex = "female";
        result.reason = "xist_present_y_absent";
        result.confidence = clamp01(result.xist_rate / (kXistPresentMin * 10.0));
    } else if (y_state == "present" && x_state == "present") {
        // a Y and an inactive X in the same sample: XXY, a male tumour expressing XIST, or two samples mixed
        result.reason = "y_and_xist";
    } else if (y_state == "thin" && x_state == "present" && xist_umis >= kMinXistUmisThin) {
        // too few UMIs to test for a Y, but plenty of XIST: an inactive X is itself the evidence
        result.sex = "female";
        result.reason = "xist_present_y_untested";
        result.confidence = clamp01(static_cast<double>(xist_umis) / (kMinXistUmisThin * 10.0));
    } else if (y_state == "absent" && (x_state == "absent" || x_state == "low")) {
        // the case that made female lines male in label version 2: no XIST is missing evidence, never evidence for a Y
        result.reason = "no_y_no_xist";
    } else if (y_state == "intermediate") {
        result.reason = "y_intermediate";
    } else {
        result.reason = "thin";
    }

    return result;
}

/// Write sex call result to a JSON file.
///
/// @param path   Output file path (e.g. "outdir/sex_call.json")
/// @param result SexCallResult from call_sex()
inline void write_sex_call_json(const std::string& path,
                                 const SexCallResult& result) {
    std::ofstream f(path);
    if (!f) {
        std::cerr << "[sex_calling] Cannot write: " << path << "\n";
        return;
    }
    auto fmt_dbl = [](double v) -> std::string {
        char buf[32];
        snprintf(buf, sizeof(buf), "%.4f", v);
        return buf;
    };
    f << "{\n"
      << "  \"sex\": \""             << result.sex             << "\",\n"
      << "  \"reason\": \""          << result.reason          << "\",\n"
      << "  \"confidence\": "        << fmt_dbl(result.confidence) << ",\n"
      << "  \"xist_cpm\": "          << fmt_dbl(result.xist_cpm) << ",\n"
      << "  \"y_marker_cpm\": "      << fmt_dbl(result.y_cpm)    << ",\n"
      << "  \"xist_rate_per_10k\": " << fmt_dbl(result.xist_rate)<< ",\n"
      << "  \"y_marker_rate_per_10k\": " << fmt_dbl(result.y_rate) << ",\n"
      << "  \"n_y_genes_detected\": "<< result.n_y_genes_detected << ",\n"
      << "  \"xist_umis\": "         << result.xist_umis          << ",\n"
      << "  \"y_marker_umis\": "     << result.y_umis             << ",\n"
      << "  \"total_umis\": "        << result.total_umis         << "\n"
      << "}\n";
}

} // namespace singlet
