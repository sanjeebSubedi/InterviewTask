from quizgen.chunking import chunk_document
from quizgen.models import FetchedDocument, SourceSection


def _doc(sections):
    return FetchedDocument(
        url="https://example.com/x",
        title="X",
        sections=[SourceSection(section_path=p, text=t) for p, t in sections],
    )


def test_short_section_passes_through_unsplit():
    doc = _doc([("X > Intro", "This is an introduction." * 5)])
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].section_path == "X > Intro"
    assert chunks[0].position == 0


def test_long_section_splits_on_paragraph_boundaries():
    long_paragraph = "Sentence about topic. " * 200       # ~4400 chars
    extra_paragraph = "More content here. " * 200          # ~3800 chars
    text = long_paragraph + "\n\n" + extra_paragraph
    doc = _doc([("X > Long", text)])
    chunks = chunk_document(doc, max_chars=4000)
    assert len(chunks) >= 2
    for c in chunks:
        assert len(c.text) <= 4000
        assert c.section_path == "X > Long"
    # Positions are dense + sequential.
    assert [c.position for c in chunks] == list(range(len(chunks)))


def test_sections_below_min_chars_are_dropped():
    doc = _doc(
        [
            ("X > Tiny", "too short"),
            ("X > Real", "This is real content. " * 20),
        ]
    )
    chunks = chunk_document(doc)
    assert [c.section_path for c in chunks] == ["X > Real"]


def test_paragraph_larger_than_cap_is_sentence_split():
    sentence = "This is a sentence about photosynthesis. "
    text = sentence * 400  # one big paragraph well over the cap
    doc = _doc([("X > Big", text)])
    chunks = chunk_document(doc, max_chars=1000)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) <= 1000
