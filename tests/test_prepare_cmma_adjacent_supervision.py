from scripts import prepare_cmma_adjacent_supervision as adjacent


def segment(index, label="neutral", speaker="a", offset=0.0):
    return {"id": f"C_1/C_1_U_{index}", "label": label, "speaker": speaker,
            "start": offset, "end": offset + 1., "order": index, "emotion": ""}


def test_author_pairs_keep_polarity_speaker_and_native_time(tmp_path):
    first = segment(1)
    second = segment(2, "negative", offset=1.25)
    third = segment(3, speaker="b", offset=2.3)
    members = {f"CMMA/train/video/{row['id']}.mp4" for row in (first, second, third)}
    registered = {second["id"]: {"author": "train", "label": "negative", "dataset": "frozen/train"}}

    pairs = adjacent.adjacent_pairs(tmp_path, "train", "train", [first, second, third], registered, members)

    assert [r["label_pair"] for r in pairs] == ["neutral->negative", "negative->neutral"]
    assert [r["same_speaker"] for r in pairs] == [True, False]
    assert [r["gap_s"] for r in pairs] == [.25, .05]
    assert pairs[0]["windows"][1]["dataset"] == "frozen/train"
    assert pairs[1]["windows"][1]["dataset"] == "cmma-segment-supervision/train"
    assert all(not w["raw_cached"] for pair in pairs for w in pair["windows"])


def test_invalid_author_row_is_not_bridged(tmp_path):
    first = segment(1)
    middle = {**segment(2, offset=1.25), "order": None}
    last = segment(2, "positive", offset=1.5)
    members = {f"CMMA/train/video/{row['id']}.mp4" for row in (first, last)}
    registered = {first["id"]: {"author": "train", "label": "neutral", "dataset": "frozen/train"}}

    assert adjacent.adjacent_pairs(tmp_path, "train", "train", [first, middle, last], registered, members) == []
