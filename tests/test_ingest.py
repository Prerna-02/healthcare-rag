"""Header/footer stripping before chunking."""
from langchain_core.documents import Document

from src.ingest import strip_repeated_lines

TOPICS = ["doxycycline dosing", "stroke risk scores", "sodium intake", "weight loss targets",
          "follow-up visits", "ablation timing", "suicide prevention", "laboratory criteria",
          "pregnancy treatment", "service coverage"]


def _pages(n: int) -> list:
    return [Document(page_content=f"JACC VOL. 83, NO. 1, 2024 Joglar et al\n"
                                  f"This page discusses {TOPICS[i]}.\n"
                                  f"{120 + i}\n"            # a lone table number
                                  f"Page {i} of the 2023 Guideline",
                     metadata={"page": i}) for i in range(n)]


def test_running_header_and_footer_are_removed_but_content_stays():
    text = strip_repeated_lines(_pages(10))[3].page_content
    assert "JACC" not in text
    assert "Page 3 of the 2023 Guideline" not in text    # differs from other pages only in digits
    assert f"This page discusses {TOPICS[3]}." in text
    assert "123" in text                                  # short lines are kept


def test_short_documents_are_left_alone():
    # With only 3 pages a repeated line could be real content, so nothing is removed.
    assert "JACC" in strip_repeated_lines(_pages(3))[0].page_content
