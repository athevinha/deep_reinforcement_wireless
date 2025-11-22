#!/usr/bin/env python3
"""Strip `#` comments from Python files under a target directory.

This script preserves:
- Shebang lines that start with "#!"
- Encoding cookies (lines containing 'coding')

It skips itself to avoid removing its own comments.
"""
import io
import sys
import tokenize
from pathlib import Path


def process_file(path: Path) -> bool:
    try:
        data = path.read_bytes()
    except Exception as e:
        print(f"[skip] cannot read {path}: {e}")
        return False

    try:
        g = tokenize.tokenize(io.BytesIO(data).readline)
    except Exception as e:
        print(f"[skip] tokenize error {path}: {e}")
        return False

    out_tokens = []
    preserved_first_line = False
    for tok in g:
        toknum = tok.type
        tokval = tok.string
        # Preserve encoding token
        if toknum == tokenize.ENCODING:
            out_tokens.append((toknum, tokval))
            continue

        # Handle comment tokens: keep shebangs and encoding cookies
        if toknum == tokenize.COMMENT:
            sval = tokval or ""
            if sval.startswith("#!") or "coding" in sval:
                out_tokens.append((toknum, tokval))
            else:
                # skip the comment token entirely
                continue
            continue

        # keep everything else
        out_tokens.append((toknum, tokval))

    try:
        new_src = tokenize.untokenize(out_tokens)
    except Exception as e:
        print(f"[skip] untokenize error {path}: {e}")
        return False

    # tokenize.untokenize may return bytes in some versions; ensure we have str
    if isinstance(new_src, (bytes, bytearray)):
        try:
            new_src = new_src.decode("utf-8")
        except Exception:
            # fallback: decode with latin-1 to avoid crashes and still write something
            new_src = new_src.decode("latin-1")

    try:
        # Write back with utf-8 encoding
        path.write_text(new_src, encoding="utf-8")
    except Exception as e:
        print(f"[skip] write error {path}: {e}")
        return False

    return True


def main(root: str | Path) -> int:
    root = Path(root)
    py_files = sorted([p for p in root.rglob("*.py")])
    processed = []
    for p in py_files:
        # skip the script itself
        if p.resolve() == Path(__file__).resolve():
            continue
        ok = process_file(p)
        if ok:
            processed.append(p)
    print(f"Processed {len(processed)} files")
    for p in processed:
        print(p)
    return 0


if __name__ == "__main__":
    root_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    raise SystemExit(main(root_dir))
