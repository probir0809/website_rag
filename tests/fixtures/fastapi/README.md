Golden pages from https://fastapi.tiangolo.com (MIT licensed), fetched 2026-12-14.

Each file keeps only the page's `<article class="md-content__inner">` plus its
`<title>`, so tests run offline against real MkDocs-Material markup. The source
URL is in the comment at the top of each file. Expectations live in
`tests/unit/test_golden_pages.py`; they were checked by hand against the live pages.
