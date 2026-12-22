
import re


def split_long_paragraph(paragraph, chunk_size):

    sentences = re.split(r'(?<=[.!?])\s+', paragraph)

    segments = []
    current = ""

    for sentence in sentences:

        if len(sentence) > chunk_size:

            if current:
                segments.append(current)
                current = ""

            words = sentence.split()

            for word in words:

                candidate = f"{current} {word}".strip()

                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        segments.append(current)

                    current = word

            continue

        candidate = f"{current} {sentence}".strip()

        if len(candidate) <= chunk_size:
            current = candidate

        else:
            if current:
                segments.append(current)

            current = sentence

    if current:
        segments.append(current)

    return segments


def create_chunks(pages, chunk_size=500, overlap=100):

    chunks = []

    for page in pages:

        text = page["text"]

        # Extract paragraphs
        paragraphs = [
            p.strip()
            for p in re.split(r'\n\s*\n', text)
            if p.strip()
        ]

        current_chunk = ""

        for paragraph in paragraphs:

            # Split paragraphs that exceed chunk size
            if len(paragraph) > chunk_size:

                if current_chunk:
                    chunks.append({
                        "text": current_chunk,
                        "page_number": page["page_number"]
                    })

                segments = split_long_paragraph(
                    paragraph,
                    chunk_size
                )

                for segment in segments[:-1]:

                    chunks.append({
                        "text": segment,
                        "page_number": page["page_number"]
                    })

                current_chunk = segments[-1] if segments else ""
                continue

            candidate = f"{current_chunk}\n\n{paragraph}".strip()

            if len(candidate) <= chunk_size:

                current_chunk = candidate

            else:

                if current_chunk:

                    chunks.append({
                        "text": current_chunk,
                        "page_number": page["page_number"]
                    })

                    # Preserve overlap from previous chunk
                    overlap_text = (
                        current_chunk[-overlap:]
                        if overlap else ""
                    )

                else:
                    overlap_text = ""

                current_chunk = f"{overlap_text}\n\n{paragraph}".strip()

        if current_chunk:

            chunks.append({
                "text": current_chunk,
                "page_number": page["page_number"]
            })

    # Assign unique IDs to chunks
    for i, chunk in enumerate(chunks):
        chunk["chunk_id"] = i

    return chunks

