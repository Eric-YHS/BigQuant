"""Normalize saved Playwright JSON captures and record source hashes."""

import hashlib
import json
from pathlib import Path


def decode_capture(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))["result"]
    return json.loads(value)


def archive():
    root = Path(__file__).resolve().parents[1]
    sources = root / "docs/sources"
    competition = "https://bigquant.com/square/competition/92662faf-b674-4bfd-84b9-1940cc7a532c"
    entries = [
        ("intro-browser.json", "2026-10-23-introduction.txt", competition),
        ("rules-browser.json", "2026-10-23-rules.txt", competition + "?activeKey=rules"),
        ("code-browser.json", "2026-10-23-templates-index.txt", competition + "?activeKey=code"),
        ("demo-sql-browser.json", "2026-10-23-official-demo-sql.py", "https://gifp.bigquant.com/codesharev3/368bb3e4-ba5c-46f5-978f-2904834af7c5"),
        ("demo-py-browser.json", "2026-10-23-official-demo-py.py", "https://gifp.bigquant.com/codesharev3/708ee446-f8c4-482e-9883-e9ec7363873b"),
        ("demo-udf-browser.json", "2026-10-23-official-demo-udf.py", "https://gifp.bigquant.com/codesharev3/8603bd16-94d1-48e5-88ee-72e3c0412ad1"),
        ("newcomer-browser.json", "2026-10-23-newcomer.txt", "https://bigquant.com/wiki/doc/jj3xvSc9k2"),
        ("discussion-browser.json", "2026-10-23-discussion-index.txt", "https://gifp.bigquant.com/square/competition/92662faf-b674-4bfd-84b9-1940cc7a532c?activeKey=discussion"),
    ]
    manifest = []
    for source_name, target_name, url in entries:
        capture = root / ".local" / source_name
        if not capture.exists():
            continue
        value = decode_capture(capture)
        if isinstance(value, list):
            value = "\n\n".join(value)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Empty capture: {capture}")
        target = sources / target_name
        target.write_text(value + "\n", encoding="utf-8")
        manifest.append({"file": target_name, "url": url, "captured_date": "2026-10-23", "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    attachment = sources / "2026-10-23-data-page-original.txt"
    manifest.append({"file": attachment.name, "source": "user_supplied_data_page", "captured_date": "2026-10-23", "sha256": hashlib.sha256(attachment.read_bytes()).hexdigest()})
    (sources / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Archived {len(manifest)} sources")


if __name__ == "__main__":
    archive()
