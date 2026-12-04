import re
import sys

import numpy as np
import pandas as pd
import pytest

import flank_metaplot as fm


def _track(rows, *, col=4, kind="value"):
    df = pd.DataFrame(rows, columns=["chr", "start", "end", 3])
    return fm.build_track(df, col, kind)["chroms"]["chr1"]


def test_region_vals_value_mode_counts_gaps_as_zero_and_skips_empty_windows():
    chrom = _track(
        [
            ("chr1", 0, 10, 2.0),
            ("chr1", 20, 30, 4.0),
        ],
        kind="value",
    )
    track = {"names": ["cov", "val"]}

    vals, ok = fm.region_vals(
        chrom,
        lo=np.array([0, 5, 10, 15, 20, 5]),
        hi=np.array([10, 15, 20, 25, 30, 5]),
        track=track,
    )

    np.testing.assert_allclose(vals[:5], [2.0, 1.0, 0.0, 2.0, 4.0])
    assert ok.tolist() == [True, True, False, True, True, False]
    assert np.isnan(vals[5])


def test_region_vals_gaps_missing_divides_by_covered_bp():
    chrom = _track(
        [
            ("chr1", 0, 10, 2.0),
            ("chr1", 20, 30, 4.0),
        ],
        kind="value",
    )
    track = {"names": ["cov", "val"], "gaps": "missing"}

    vals, ok = fm.region_vals(
        chrom,
        lo=np.array([0, 5, 10, 5, 20]),
        hi=np.array([10, 15, 20, 25, 30]),
        track=track,
    )

    # [5, 25) covers 5 bp at 2.0 and 5 bp at 4.0 -> 3.0 over the 10 covered bp
    np.testing.assert_allclose(vals[[0, 1, 3, 4]], [2.0, 2.0, 3.0, 4.0])
    assert ok.tolist() == [True, True, False, True, True]
    assert np.isnan(vals[2])


def test_region_vals_event_mode_returns_per_bp_density_over_full_window_width():
    chrom = _track(
        [
            ("chr1", 0, 10, 5.0),
            ("chr1", 20, 30, 10.0),
        ],
        kind="event",
    )
    track = {"names": ["cov", "val"]}

    vals, ok = fm.region_vals(
        chrom,
        lo=np.array([0, 0, 10, 0, 20]),
        hi=np.array([10, 20, 20, 30, 30]),
        track=track,
    )

    np.testing.assert_allclose(vals, [0.5, 0.25, 0.0, 0.5, 1.0])
    assert ok.tolist() == [True, True, False, True, True]


def test_region_vals_uses_overlap_weighted_integrals_for_variable_width_intervals():
    value_chrom = _track(
        [
            ("chr1", 0, 3, 6.0),
            ("chr1", 3, 9, 3.0),
        ],
        kind="value",
    )
    event_chrom = _track(
        [
            ("chr1", 0, 3, 6.0),
            ("chr1", 3, 9, 3.0),
        ],
        kind="event",
    )
    track = {"names": ["cov", "val"]}

    value_vals, value_ok = fm.region_vals(value_chrom, [0], [9], track)
    event_vals, event_ok = fm.region_vals(event_chrom, [0], [9], track)

    np.testing.assert_allclose(value_vals, [4.0])
    np.testing.assert_allclose(event_vals, [1.0])
    assert value_ok.tolist() == [True]
    assert event_ok.tolist() == [True]


def test_build_track_rejects_overlapping_ranges():
    df = pd.DataFrame(
        [
            ("chr1", 0, 10, 1.0),
            ("chr1", 9, 20, 2.0),
        ],
        columns=["chr", "start", "end", 3],
    )

    with pytest.raises(SystemExit, match=r"overlapping ranges.*chr1"):
        fm.build_track(df, 4, "value")


def test_load_bed_df_reads_only_requested_value_columns(tmp_path):
    bed = tmp_path / "signal.bedGraph"
    bed.write_text("track type=bedGraph\nchr1\t0\t10\t1\t2\t3\n")

    df = fm.load_bed_df(bed, {6})

    assert list(df.columns) == ["chr", "start", "end", 5]
    assert df.loc[0, 5] == 3


def test_load_bed_df_reports_missing_requested_column(tmp_path):
    bed = tmp_path / "signal.bedGraph"
    bed.write_text("chr1\t0\t10\t1\n")

    with pytest.raises(SystemExit, match=r"column\(s\) 6 not present"):
        fm.load_bed_df(bed, {6})


def test_load_bed_df_reports_inconsistent_column_count(tmp_path):
    bed = tmp_path / "signal.bedGraph"
    bed.write_text("chr1\t0\t10\t1\nchr1\t20\t30\n")

    with pytest.raises(SystemExit, match=r"inconsistent column count at line 2"):
        fm.load_bed_df(bed, {4})


def test_series_action_binds_columns_to_most_recent_bed_in_command_order(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "flank_metaplot.py",
            "--gff",
            "genes.gff3",
            "--bed",
            "first.bedGraph",
            "--event",
            "4,5",
            "--bed",
            "second.bedGraph",
            "--value",
            "6",
            "--output",
            "out.pdf",
        ],
    )

    args = fm.parse_args()

    assert args.series == [
        {"kind": "event", "col": 4, "bed": 0},
        {"kind": "event", "col": 5, "bed": 0},
        {"kind": "value", "col": 6, "bed": 1},
    ]


def test_main_accumulates_plus_and_minus_strands_in_five_prime_to_three_prime_orientation(
    tmp_path, monkeypatch
):
    gff = tmp_path / "genes.gff3"
    gff.write_text(
        "\n".join(
            [
                "chr1\t.\tgene\t101\t200\t.\t+\t.\tID=plus",
                "chr1\t.\tgene\t301\t400\t.\t-\t.\tID=minus",
            ]
        )
        + "\n"
    )
    bed = tmp_path / "signal.bedGraph"
    bed.write_text(
        "\n".join(
            [
                "chr1\t80\t90\t12",
                "chr1\t90\t100\t11",
                "chr1\t100\t110\t31",
                "chr1\t110\t120\t32",
                "chr1\t180\t190\t42",
                "chr1\t190\t200\t41",
                "chr1\t200\t210\t21",
                "chr1\t210\t220\t22",
                "chr1\t280\t290\t62",
                "chr1\t290\t300\t61",
                "chr1\t300\t310\t81",
                "chr1\t310\t320\t82",
                "chr1\t380\t390\t72",
                "chr1\t390\t400\t71",
                "chr1\t400\t410\t51",
                "chr1\t410\t420\t52",
            ]
        )
        + "\n"
    )
    calls = []
    original_acc_add = fm.acc_add

    def spy_acc_add(acc, idx, val, ok):
        calls.append((np.asarray(idx).copy(), np.asarray(val).copy(), np.asarray(ok).copy()))
        return original_acc_add(acc, idx, val, ok)

    monkeypatch.setattr(fm, "acc_add", spy_acc_add)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "flank_metaplot.py",
            "--gff",
            str(gff),
            "--bed",
            str(bed),
            "--value",
            "4",
            "--win",
            "10",
            "--flank-bp",
            "20",
            "--body-bins",
            "2",
            "--box-dists",
            "--output",
            str(tmp_path / "out.pdf"),
        ],
    )

    assert fm.main() == 0

    got = [tuple(call[1].tolist()) for call in calls]
    assert got == [
        (11.0, 12.0),  # plus upstream: nearest 5' edge first, then farther out
        (21.0, 22.0),  # plus downstream from TTS
        (31.0, 32.0),  # plus body inward from TSS
        (41.0, 42.0),  # plus body inward from TTS
        (51.0, 52.0),  # minus upstream is right of the genomic end
        (61.0, 62.0),  # minus downstream is left of the genomic start
        (71.0, 72.0),  # minus TSS body bins move left from genomic end
        (81.0, 82.0),  # minus TTS body bins move right from genomic start
    ]
    assert all(call[2].tolist() == [True, True] for call in calls)


@pytest.mark.parametrize(
    ("option", "bad_value", "message"),
    [
        ("--win", "0", "win"),
        ("--flank-bp", "-1", "flank"),
        ("--flank-bp", "499", "at least --win"),
        ("--body-bins", "-1", "body"),
        ("--box-halfwidth", "-1", "box"),
        ("--box-halfwidth", "0", "box-halfwidth"),
        ("--box-dists", "-1", "box-dists"),
    ],
)
def test_main_reports_helpful_errors_for_invalid_geometry_options(
    tmp_path, monkeypatch, option, bad_value, message
):
    gff = tmp_path / "genes.gff3"
    gff.write_text("chr1\t.\tgene\t101\t200\t.\t+\t.\tID=g1\n")
    bed = tmp_path / "signal.bedGraph"
    bed.write_text("chr1\t0\t300\t1\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "flank_metaplot.py",
            "--gff",
            str(gff),
            "--bed",
            str(bed),
            "--value",
            "4",
            option,
            bad_value,
            "--output",
            str(tmp_path / "out.pdf"),
        ],
    )

    with pytest.raises(SystemExit, match=re.compile(message, re.IGNORECASE)):
        fm.main()


def _overlapping_inputs(tmp_path):
    """One gene whose flanks overlap a bed track, so a run produces output."""
    gff = tmp_path / "genes.gff3"
    gff.write_text("chr1\t.\tgene\t101\t200\t.\t+\t.\tID=g1\n")
    bed = tmp_path / "signal.bedGraph"
    bed.write_text("chr1\t0\t300\t1\n")
    return gff, bed


def _argv(gff, bed, out, *extra):
    return ["flank_metaplot.py", "--gff", str(gff), "--bed", str(bed),
            "--value", "4", "--output", str(out), *extra]


def test_main_dedupes_duplicate_box_dists_with_warning(tmp_path, monkeypatch, capsys):
    gff, bed = _overlapping_inputs(tmp_path)
    monkeypatch.setattr(sys, "argv", _argv(gff, bed, tmp_path / "out.pdf",
                                           "--box-dists", "1000", "1000", "2000"))

    assert fm.main() == 0
    assert "duplicate --box-dists" in capsys.readouterr().err


def test_main_warns_about_unused_bed(tmp_path, monkeypatch, capsys):
    gff, bed = _overlapping_inputs(tmp_path)
    other = tmp_path / "other.bedGraph"
    other.write_text("chr1\t0\t300\t9\n")
    monkeypatch.setattr(sys, "argv", _argv(gff, bed, tmp_path / "out.pdf",
                                           "--bed", str(other)))

    assert fm.main() == 0
    err = capsys.readouterr().err
    assert "no --value/--event column ignored" in err and "other.bedGraph" in err


def test_main_errors_on_chromosome_name_mismatch(tmp_path, monkeypatch):
    gff = tmp_path / "genes.gff3"
    gff.write_text("10\t.\tgene\t101\t200\t.\t+\t.\tID=g1\n")   # Ensembl-style
    bed = tmp_path / "signal.bedGraph"
    bed.write_text("chr10\t0\t300\t1\n")                        # UCSC-style
    monkeypatch.setattr(sys, "argv", _argv(gff, bed, tmp_path / "out.pdf"))

    with pytest.raises(SystemExit, match=r"No genes share a chromosome"):
        fm.main()


def test_main_errors_when_no_window_has_coverage(tmp_path, monkeypatch):
    gff = tmp_path / "genes.gff3"
    gff.write_text("chr1\t.\tgene\t100001\t100100\t.\t+\t.\tID=g1\n")
    bed = tmp_path / "signal.bedGraph"
    bed.write_text("chr1\t0\t50\t1\n")                          # same chrom, far away
    # "--box-dists" with no values disables far boxes, so nothing reaches the bed.
    monkeypatch.setattr(sys, "argv", _argv(gff, bed, tmp_path / "out.pdf", "--box-dists"))

    with pytest.raises(SystemExit, match=r"No windows had any coverage"):
        fm.main()


def test_stats_uses_sample_standard_error():
    acc = fm.zarr(2)
    for x in (2.0, 4.0, 6.0):                                   # sample sd 2, SE=2/sqrt(3)
        fm.acc_add(acc, np.array([0]), np.array([x]), np.array([True]))
    fm.acc_add(acc, np.array([1]), np.array([5.0]), np.array([True]))  # single obs

    m, se, n = fm.stats(acc)

    np.testing.assert_allclose(m[0], 4.0)
    np.testing.assert_allclose(se[0], 2.0 / np.sqrt(3))
    assert n[0] == 3
    assert n[1] == 1 and np.isnan(se[1])                        # n<2 -> undefined SE


# ------------------------------------------------------------ genetic map ----
def _write_map(tmp_path, rows, name="map.bed"):
    path = tmp_path / name
    path.write_text("\n".join("\t".join(str(v) for v in r) for r in rows) + "\n")
    return path


def test_load_genetic_map_normalizes_chrom_and_merges_abutting_knots(tmp_path):
    path = _write_map(tmp_path, [
        ("Chr1", 0, 100, 0.0, 1.0, 10.0),
        ("Chr1", 100, 200, 1.0, 1.0, 0.0),
        ("Chr1", 300, 400, 2.0, 3.0, 10.0),
    ])
    gmap = fm.load_genetic_map(str(path))

    xs, ys = gmap["chr1"]
    assert xs.tolist() == [0, 100, 200, 300, 400]
    assert ys.tolist() == [0.0, 1.0, 1.0, 2.0, 3.0]


def test_load_genetic_map_rejects_decreasing_cm(tmp_path):
    path = _write_map(tmp_path, [
        ("chr1", 0, 100, 0.0, 1.0),
        ("chr1", 100, 200, 0.5, 2.0),
    ])
    with pytest.raises(SystemExit, match="decreases"):
        fm.load_genetic_map(str(path))


def test_load_genetic_map_requires_cm_columns(tmp_path):
    path = _write_map(tmp_path, [("chr1", 0, 100, 1.0)])
    with pytest.raises(SystemExit, match="at least 5 columns"):
        fm.load_genetic_map(str(path))


def test_bp_and_cm_conversion_handles_flat_stretches_gaps_and_map_ends(tmp_path):
    path = _write_map(tmp_path, [
        ("chr1", 0, 100, 0.0, 1.0),
        ("chr1", 100, 200, 1.0, 1.0),      # zero-rate stretch
        ("chr1", 200, 300, 1.0, 3.0),
        ("chr1", 400, 500, 4.0, 5.0),      # gap 300-400 interpolated 3 -> 4
    ])
    cmap = fm.load_genetic_map(str(path))["chr1"]

    np.testing.assert_allclose(fm.bp_to_cm(cmap, [50, 150, 250, 350]), [0.5, 1.0, 2.0, 3.5])
    assert np.isnan(fm.bp_to_cm(cmap, [-1, 501])).all()
    # a flat stretch resolves toward the gene: nearest bp in the search direction
    np.testing.assert_allclose(fm.cm_to_bp(cmap, [1.0, 2.0, 3.5], "right"), [100, 250, 350])
    np.testing.assert_allclose(fm.cm_to_bp(cmap, [1.0, 0.5, 3.5], "left"), [200, 50, 350])
    # beyond the map in the search direction is undefined
    assert np.isnan(fm.cm_to_bp(cmap, [5.5], "right")).all()
    assert np.isnan(fm.cm_to_bp(cmap, [-0.1], "left")).all()


def test_side_windows_in_cm_clamp_to_edge_inside_a_zero_rate_stretch(tmp_path):
    path = _write_map(tmp_path, [
        ("chr1", 0, 100, 0.0, 1.0),
        ("chr1", 100, 200, 1.0, 1.0),
        ("chr1", 200, 300, 1.0, 3.0),
    ])
    cmap = fm.load_genetic_map(str(path))["chr1"]
    d_in, d_out = np.array([0.0, 0.5]), np.array([0.5, 1.0])
    none = np.array([])

    (fl_lo, fl_hi), _ = fm.side_windows(150, "right", 0.0, np.inf, d_in, d_out, none, none,
                                        cmap=cmap)
    np.testing.assert_allclose(fl_lo, [150, 225])
    np.testing.assert_allclose(fl_hi, [225, 250])

    (fl_lo, fl_hi), _ = fm.side_windows(150, "left", 0.0, np.inf, d_in, d_out, none, none,
                                        cmap=cmap)
    np.testing.assert_allclose(fl_lo, [50, 0])
    np.testing.assert_allclose(fl_hi, [150, 50])


def test_side_windows_in_cm_are_empty_past_the_map_end(tmp_path):
    path = _write_map(tmp_path, [("chr1", 0, 100, 0.0, 1.0)])
    cmap = fm.load_genetic_map(str(path))["chr1"]

    (fl_lo, fl_hi), _ = fm.side_windows(80, "right", 0.0, np.inf,
                                        np.array([0.0, 0.1]), np.array([0.1, 0.3]),
                                        np.array([]), np.array([]), cmap=cmap)
    np.testing.assert_allclose(fl_lo, [80, 0])   # second window ends past the map -> empty
    np.testing.assert_allclose(fl_hi, [90, 0])


def test_main_with_map_places_flank_windows_at_genetic_distances(tmp_path, monkeypatch, capsys):
    gff = tmp_path / "genes.gff3"
    gff.write_text("chr1\t.\tgene\t401\t500\t.\t+\t.\tID=plus\n")
    # 2 cM/kb left of 400 (0.01 cM = 5 bp), 1 cM/kb right of it (0.01 cM = 10 bp)
    gmap = _write_map(tmp_path, [
        ("chr1", 0, 400, 0.0, 0.8),
        ("chr1", 400, 1000, 0.8, 1.4),
    ])
    bed = tmp_path / "signal.bedGraph"
    bed.write_text("\n".join([
        "chr1\t380\t390\t99",
        "chr1\t390\t395\t12",
        "chr1\t395\t400\t11",
        "chr1\t400\t410\t31",
        "chr1\t490\t500\t41",
        "chr1\t500\t510\t21",
        "chr1\t510\t520\t22",
    ]) + "\n")
    calls = []
    original_acc_add = fm.acc_add

    def spy_acc_add(acc, idx, val, ok):
        calls.append((np.asarray(val).copy(), np.asarray(ok).copy()))
        return original_acc_add(acc, idx, val, ok)

    monkeypatch.setattr(fm, "acc_add", spy_acc_add)
    out = tmp_path / "out.png"
    monkeypatch.setattr(sys, "argv", [
        "flank_metaplot.py", "--gff", str(gff), "--bed", str(bed), "--value", "4",
        "--map", str(gmap), "--win-cm", "0.01", "--flank-cm", "0.02", "--box-dists-cm",
        "--win", "10", "--body-bins", "1", "--output", str(out),
    ])

    assert fm.main() == 0
    assert out.exists()
    got = [call[0] for call in calls]
    np.testing.assert_allclose(got[0], [11.0, 12.0])   # upstream: 5 bp windows
    np.testing.assert_allclose(got[1], [21.0, 22.0])   # downstream: 10 bp windows
    np.testing.assert_allclose(got[2], [31.0])          # body bins stay in bp
    np.testing.assert_allclose(got[3], [41.0])
    assert all(call[1].all() for call in calls)


def test_main_warns_when_gene_edges_are_off_the_map(tmp_path, monkeypatch, capsys):
    gff, bed = _overlapping_inputs(tmp_path)
    gmap = _write_map(tmp_path, [("chr1", 150, 300, 0.0, 1.0)])
    monkeypatch.setattr(sys, "argv", _argv(gff, bed, tmp_path / "out.pdf", "--map", str(gmap),
                                           "--win-cm", "0.1", "--flank-cm", "0.2",
                                           "--box-dists-cm"))

    assert fm.main() == 0
    assert "1 gene edge(s) lie outside the --map extent" in capsys.readouterr().err


def test_main_errors_when_map_shares_no_chromosome_with_genes(tmp_path, monkeypatch):
    gff, bed = _overlapping_inputs(tmp_path)
    gmap = _write_map(tmp_path, [("chr2", 0, 300, 0.0, 1.0)])
    monkeypatch.setattr(sys, "argv", _argv(gff, bed, tmp_path / "out.pdf", "--map", str(gmap)))

    with pytest.raises(SystemExit, match="--map genetic map"):
        fm.main()


def test_cm_options_require_map(tmp_path, monkeypatch):
    gff, bed = _overlapping_inputs(tmp_path)
    monkeypatch.setattr(sys, "argv", _argv(gff, bed, tmp_path / "out.pdf", "--flank-cm", "0.1"))

    with pytest.raises(SystemExit, match="require.*--map"):
        fm.main()


def test_bp_flank_options_warn_when_ignored_with_map(tmp_path, monkeypatch, capsys):
    gff, bed = _overlapping_inputs(tmp_path)
    gmap = _write_map(tmp_path, [("chr1", 0, 300, 0.0, 1.0)])
    monkeypatch.setattr(sys, "argv", _argv(gff, bed, tmp_path / "out.pdf", "--map", str(gmap),
                                           "--flank-bp", "100", "--win-cm", "0.1",
                                           "--flank-cm", "0.2", "--box-dists-cm"))

    assert fm.main() == 0
    assert "--flank-bp ignored with --map" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("option", "bad_value", "message"),
    [
        ("--win-cm", "0", "--win-cm"),
        ("--flank-cm", "-1", "--flank-cm"),
        ("--flank-cm", "0.0001", "at least --win-cm"),
        ("--box-halfwidth-cm", "0", "--box-halfwidth-cm"),
        ("--box-dists-cm", "-0.1", "--box-dists-cm"),
    ],
)
def test_main_reports_errors_for_invalid_cm_geometry(tmp_path, monkeypatch, option, bad_value,
                                                     message):
    gff, bed = _overlapping_inputs(tmp_path)
    gmap = _write_map(tmp_path, [("chr1", 0, 300, 0.0, 1.0)])
    monkeypatch.setattr(sys, "argv", _argv(gff, bed, tmp_path / "out.pdf", "--map", str(gmap),
                                           option, bad_value))

    with pytest.raises(SystemExit, match=re.escape(message)):
        fm.main()
