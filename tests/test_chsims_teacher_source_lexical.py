import numpy as np

from scripts import chsims_teacher_source_lexical as lexical


def test_expanded_dialogue_reads_only_authorized_training_conversations(tmp_path):
    path = tmp_path / "train.csv"
    path.write_text("ConversationID,UtteranceID,Utterance,Sentiment\n"
                    "a,1,我很高兴,positive\na,2,他来了,neutral\n"
                    "b,1,我很糟糕,negative\na,3,不清楚,\n", encoding="gb18030")
    assert lexical.author_rows(path, {"a"}) == {"a/1": ("我很高兴", 2), "a/2": ("他来了", 1)}


def test_text_inference_respects_missing_and_empty_observations():
    original = np.tile([.78, .15, .07], (4, 1))
    original[-1] = np.nan
    new = np.tile([.05, .90, .05], (4, 1))
    inputs = ["我来了", "。", "我来了", "我来了"]
    result = lexical.blend({"min_characters": 2, "confidence": .55, "weight": .7},
                           inputs, new, original, [True, True, False, True])
    assert np.argmax(result[0]) == lexical.U
    np.testing.assert_equal(result[1:], original[1:])
    assert lexical.edit_count("今天开心", "今天真开心") == 1
