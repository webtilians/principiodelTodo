"""Short-lived PDFium worker. Files in, text or a flattened JPEG out, never active PDF content."""
import io
import json
import math
import sys
from contextlib import closing


def main():
    if sys.platform.startswith("linux"):
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (768 << 20, 768 << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (20, 20))

    import pypdfium2 as pdf

    number, edge, *crop = map(int, sys.argv[1:])
    raw = sys.stdin.buffer.read()
    with pdf.PdfDocument(raw) as doc:
        if not 1 <= len(doc) <= 500:
            raise ValueError()
        if number:
            with closing(doc[number - 1]) as page:
                width, height = page.get_size()
                if not all(math.isfinite(x) and 0 < x <= 100000 for x in (width, height)):
                    raise ValueError()
                with closing(page.render(scale=edge / max(width, height))) as bmp:
                    buf = io.BytesIO()
                    image = bmp.to_pil().convert("RGB")
                    if crop:  # left, top, right, bottom as percentages of the page
                        w, h = image.size
                        image = image.crop((w*crop[0]//100, h*crop[1]//100, w*crop[2]//100, h*crop[3]//100))
                    image.save(buf, "JPEG", quality=86)
                    sys.stdout.buffer.write(buf.getvalue())
            return
        pages = []
        total = 0
        for index in range(len(doc)):
            with closing(doc[index]) as page, closing(page.get_textpage()) as layer:
                if layer.count_chars() > 100000:
                    raise ValueError()
                text = layer.get_text_bounded().replace("\r\n", "\n").strip()
                total += len(text)
                if total > 4000000:
                    raise ValueError()
                pages.append(text)
        sys.stdout.buffer.write(json.dumps(pages, ensure_ascii=False).encode())


if __name__ == "__main__":
    main()
