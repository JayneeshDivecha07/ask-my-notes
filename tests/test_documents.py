import pytest

from notes_assistant.documents import load_folder, split_into_sections, split_into_windows


def test_windows_overlap_and_cover_every_word():
    words = [f"w{i}" for i in range(25)]
    windows = split_into_windows(" ".join(words), max_words=10, overlap=3)
    assert windows[0].split()[-3:] == windows[1].split()[:3]
    covered = {w for window in windows for w in window.split()}
    assert covered == set(words)


def test_short_text_is_one_window_and_empty_text_none():
    assert split_into_windows("just a few words", max_words=10, overlap=2) == ["just a few words"]
    assert split_into_windows("   ", max_words=10, overlap=2) == []


def test_overlap_must_be_smaller_than_window():
    with pytest.raises(ValueError):
        split_into_windows("a b c", max_words=3, overlap=3)


def test_markdown_and_rst_headings_become_sections():
    text = "intro line\n\n# Hashing\nhash body\n\nTrees\n=====\ntree body\n"
    assert split_into_sections(text) == [("start", "intro line"), ("Hashing", "hash body"), ("Trees", "tree body")]


def test_load_folder_records_sections_and_skips_other_files(tmp_path):
    (tmp_path / "notes.md").write_text("# Big O\nO(n log n) for merge sort\n")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    (chunk,) = load_folder(tmp_path)
    assert chunk.source == "notes.md"
    assert chunk.location == "section 'Big O'"
    assert chunk.text.startswith("Big O: O(n log n)")
    assert chunk.citation() == "notes.md, section 'Big O'"


def test_pdf_chunks_cite_page_numbers(tmp_path):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    for text in ["first page words", "second page words"]:
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    with open(tmp_path / "lecture.pdf", "wb") as f:
        writer.write(f)

    chunks = load_folder(tmp_path)
    assert [(c.location, c.text) for c in chunks] == [
        ("page 1", "first page words"),
        ("page 2", "second page words"),
    ]
