
import re


def is_heading(line):
    """
    Detect likely headings in general-purpose documents.
    This uses formatting patterns, not document-specific names.
    """

    line = line.strip()

    if not line:
        return False

    # Avoid treating very long text as a heading
    if len(line) > 120:
        return False

    # Numbered headings: 1 Introduction, 2.1 Methodology, etc.
    numbered_pattern = (
        r"^\d+(\.\d+)*\.?\s+[A-Z][A-Za-z0-9\s,:()&/-]*$"
    )

    if re.match(numbered_pattern, line):
        return True

    # Roman numeral headings: I. Introduction, II. Results
    roman_pattern = (
        r"^(?=[IVXLCDM]+\.)[IVXLCDM]+\.?\s+.+$"
    )

    if re.match(roman_pattern, line, re.IGNORECASE):
        return True

    # All-uppercase headings
    letters = [char for char in line if char.isalpha()]

    if letters and line.isupper() and len(line.split()) <= 12:
        return True

    return False


def extract_sections(pages):
    """
    Organize extracted page text into sections.
    Headings are detected using general formatting patterns.
    """

    sections = []
    current_heading = "General Content"
    current_text = []
    current_pages = []

    for page_data in pages:

        page_number = page_data["page"]
        lines = page_data["text"].splitlines()

        for line in lines:

            line = line.strip()

            if not line:
                continue

            if is_heading(line):

                # Save the previous section
                if current_text:
                    sections.append({
                        "heading": current_heading,
                        "text": "\n".join(current_text),
                        "pages": sorted(set(current_pages))
                    })

                current_heading = line
                current_text = []
                current_pages = []

            else:
                current_text.append(line)
                current_pages.append(page_number)

    # Save the final section
    if current_text:
        sections.append({
            "heading": current_heading,
            "text": "\n".join(current_text),
            "pages": sorted(set(current_pages))
        })

    return sections


def create_chunks(pages, chunk_size=250, overlap=40):
    """
    Create chunks while preserving detected section information.
    """

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    sections = extract_sections(pages)

    all_chunks = []
    chunk_id = 0

    for section in sections:

        words = section["text"].split()

        if not words:
            continue

        start = 0

        while start < len(words):

            end = min(start + chunk_size, len(words))

            chunk_text = " ".join(words[start:end])

            if chunk_text.strip():

                all_chunks.append({
                    "chunk_id": chunk_id,
                    "heading": section["heading"],
                    "pages": section["pages"],
                    "page": (
                        section["pages"][0]
                        if section["pages"]
                        else None
                    ),
                    "text": chunk_text
                })

                chunk_id += 1

            if end == len(words):
                break

            start += chunk_size - overlap

    return all_chunks
