import json

from rag_eval.data import load_scifact


def make_folder(tmp_path):
    folder = tmp_path / "scifact"
    (folder / "qrels").mkdir(parents=True)
    docs = [
        {"_id": "d1", "title": "Aspirin", "text": "Aspirin lowers fever."},
        {"_id": "d2", "title": "", "text": "Water boils at 100 C."},
    ]
    queries = [
        {"_id": "q1", "text": "Does aspirin reduce fever?"},
        {"_id": "q2", "text": "At what temperature does water boil?"},
        {"_id": "q3", "text": "A query without labels"},
    ]
    (folder / "corpus.jsonl").write_text(
        "\n".join(json.dumps(d) for d in docs), encoding="utf-8")
    (folder / "queries.jsonl").write_text(
        "\n".join(json.dumps(q) for q in queries), encoding="utf-8")
    (folder / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td2\t1\n", encoding="utf-8")
    return folder


def test_corpus_loads_with_titles_and_text(tmp_path):
    corpus, _, _ = load_scifact("test", folder=make_folder(tmp_path))
    assert set(corpus) == {"d1", "d2"}
    assert corpus["d1"]["title"] == "Aspirin"
    assert corpus["d2"]["title"] == ""


def test_queries_without_labels_are_dropped(tmp_path):
    _, queries, _ = load_scifact("test", folder=make_folder(tmp_path))
    assert set(queries) == {"q1", "q2"}


def test_qrels_skip_header_and_use_int_scores(tmp_path):
    _, _, qrels = load_scifact("test", folder=make_folder(tmp_path))
    assert qrels == {"q1": {"d1": 1}, "q2": {"d2": 1}}