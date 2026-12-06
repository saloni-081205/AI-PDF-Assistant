
import pymupdf


def extract_text_from_pdf(pdf_path):
    extracted_pages = []

    try:
        document = pymupdf.open(pdf_path)

        for page_number, page in enumerate(document, start=1):

            # Extract text blocks in reading order
            blocks = page.get_text("blocks", sort=True)

            page_text = []

            for block in blocks:
                text = block[4].strip()

                if text:
                    page_text.append(text)

            combined_text = "\n\n".join(page_text)

            if combined_text.strip():
                extracted_pages.append({
                    "page": page_number,
                    "text": combined_text
                })

        document.close()

        if not extracted_pages:
            raise ValueError(
                "No extractable text found. "
                "This PDF may contain scanned images."
            )

        return extracted_pages

    except Exception as error:
        raise Exception(f"PDF extraction failed: {error}")
