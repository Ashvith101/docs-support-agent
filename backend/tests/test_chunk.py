from app.ingest.chunk import chunk_page, clean_mdx, parse_front_matter

PAGE = """---
title: Voicemail Detection
description: Detect answering machines.
---

import { Tip } from "components"

<Tip>
Only for outbound calls.
</Tip>

## Setup

Add the detector to the pipeline.

```python
# a heading-like line inside code must not split the section
## not a heading
detector = VoicemailDetector()
```

### Parameters

<ParamField path="timeout" type="float">
Seconds to wait before deciding.
</ParamField>
"""


def test_front_matter_is_parsed_and_removed():
    meta, body = parse_front_matter(PAGE)
    assert meta["title"] == "Voicemail Detection"
    assert not body.startswith("---")


def test_mdx_imports_and_bare_tags_are_dropped_but_text_is_kept():
    text = clean_mdx(parse_front_matter(PAGE)[1])
    assert "import {" not in text and "<Tip>" not in text
    assert "Only for outbound calls." in text
    assert "**timeout** (float)" in text


def test_chunks_follow_headings_and_keep_the_heading_path():
    title, chunks = chunk_page(PAGE, fallback_title="x")
    assert title == "Voicemail Detection"
    headings = [c.heading for c in chunks]
    assert "Voicemail Detection > Setup" in headings
    assert "Voicemail Detection > Setup > Parameters" in headings
    setup = next(c for c in chunks if c.heading.endswith("> Setup"))
    assert "## not a heading" in setup.content  # the code block stayed in one piece
    assert setup.text_for_embedding.startswith("Voicemail Detection > Setup")


def test_long_sections_are_split_under_the_limit_with_ordinals_in_order():
    body = "---\ntitle: Long\n---\n\n## Part\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(20))
    _, chunks = chunk_page(body, fallback_title="x", max_chars=800, overlap_chars=100)
    assert len(chunks) > 3
    assert all(len(c.content) <= 1700 for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_missing_title_uses_the_fallback():
    title, chunks = chunk_page(
        "Some text that is long enough to be kept as a chunk of its own.", fallback_title="My Page"
    )
    assert title == "My Page" and len(chunks) == 1
