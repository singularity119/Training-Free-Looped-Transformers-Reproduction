import pytest

from tflt.loopscope.phase13_2.data import (
    BBH_TASKS, LOGIQA_EXCLUDED_IDS, SEED, canonical, scalar_macro, select_bbh,
    select_logiqa, split_gpqa, verify_manifests,
)


def row(identity, benchmark="gpqa_main", stratum="gpqa_main"):
    return dict(identity=identity, benchmark=benchmark, stratum=stratum,
                question=identity, user_message="Question: " + identity, fewshot_sample_ids=[])


def test_gpqa_partition_preserves_original_formal_order_and_ignores_input_order_for_draw():
    import numpy as np
    rows = [row(f"gpqa/{i:03d}") for i in range(448)]
    a, b, draws = split_gpqa(rows, np.random.Generator(np.random.PCG64(SEED)))
    a2, _, draws2 = split_gpqa(list(reversed(rows)), np.random.Generator(np.random.PCG64(SEED)))
    assert len(a) == 20 and len(b) == 428
    assert a == a2 and draws == draws2
    assert not ({r["identity"] for r in a} & {r["identity"] for r in b})
    assert b == [r for r in rows if r not in a]


def test_bbh_excludes_formal_and_demo_question_before_sampling():
    import numpy as np
    rows, formal, demos = [], [], {}
    for task in BBH_TASKS:
        source = [dict(row(f"{task}/{i:03d}", "bbh", task), task=task) for i in range(250)]
        rows.extend(source)
        formal.extend(source[:64])
        demos[task] = [{"question": source[64]["question"]}]
    selected, evidence = select_bbh(rows, formal, demos, np.random.Generator(np.random.PCG64(SEED)))
    assert len(selected) == 20
    for task in BBH_TASKS:
        assert evidence[task]["eligible_count"] == 185
        assert f"{task}/064" in evidence[task]["excluded_identities"]
    assert not {r["identity"] for r in selected} & {r["identity"] for r in formal}


def test_verifier_detects_text_overlap_despite_different_ids():
    cal, formal = [row("dev/1")], [row("test/1")]
    verify_manifests(cal, formal, {"gpqa_main": 1}, {"gpqa_main": 1})
    formal[0]["question"] = cal[0]["question"]
    with pytest.raises(ValueError, match="question overlap"):
        verify_manifests(cal, formal, {"gpqa_main": 1}, {"gpqa_main": 1})


def test_macro_is_equal_benchmark_then_equal_stratum_not_pooled():
    rows = [row("m1", "mmlu_pro", "s1"), row("m2", "mmlu_pro", "s2"),
            row("m3", "mmlu_pro", "s2"), row("g", "gpqa_main", "gpqa_main")]
    values = {"m1": 0, "m2": 10, "m3": 10, "g": 20}
    strata = {"mmlu_pro": ["s1", "s2"], "gpqa_main": ["gpqa_main"]}
    benchmarks, merged = scalar_macro(rows, values, strata)
    assert benchmarks == {"mmlu_pro": 5, "gpqa_main": 20}
    assert merged == 12.5
    with pytest.raises(ValueError, match="not estimable"):
        scalar_macro(rows[1:], values, strata)


def test_old_token_ids_or_target_labels_are_rejected():
    cal, formal = [row("dev/1")], [row("test/1")]
    cal[0]["input_ids"] = [123]
    with pytest.raises(ValueError, match="old-tokenizer"):
        verify_manifests(cal, formal, {"gpqa_main": 1}, {"gpqa_main": 1})


def test_logiqa_six_exclusions_and_independent_stream():
    dev = [row(f"dev/{i:04d}", "logiqa2", "logiqa2") for i in range(1563)]
    dev += [row(i, "logiqa2", "logiqa2") for i in sorted(LOGIQA_EXCLUDED_IDS)]
    formal = [row(f"test/{i:04d}", "logiqa2", "logiqa2") for i in range(256)]
    for item, overlap in zip(formal, dev[-6:]):
        item["question"] = overlap["question"]
    selected, evidence = select_logiqa(dev, formal)
    again, other_evidence = select_logiqa(list(reversed(dev)), formal)
    assert len(selected) == 256 and evidence["candidate_count"] == 1563
    assert selected == again and evidence["draw_order"] == other_evidence["draw_order"]
    assert not {r["identity"] for r in selected} & LOGIQA_EXCLUDED_IDS
    assert len(evidence["source_identities"]) == 1569


def test_manifest_reader_preserves_native_unicode_line_separator(tmp_path):
    import json
    from pathlib import Path
    import runpy
    reader = runpy.run_path(str(Path(__file__).resolve().parents[1]
        / "scripts/loopscope/phase13_2/build_manifests.py"))["read_jsonl"]
    record = {"question": "native\u2028question", "identity": "x"}
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n")
    assert reader(path) == [record]
